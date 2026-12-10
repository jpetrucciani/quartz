use std::cell::Cell;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

thread_local! {
    static IN_POOL: Cell<bool> = const { Cell::new(false) };
    static CALLER_PINNED: Cell<bool> = const { Cell::new(false) };
}

struct InPoolGuard;
impl Drop for InPoolGuard {
    fn drop(&mut self) {
        IN_POOL.with(|c| c.set(false));
    }
}

#[repr(align(64))]
struct CachePadded<T>(T);

struct PoolState {
    generation: CachePadded<AtomicU64>,
    next_task: CachePadded<AtomicUsize>,
    active_workers: CachePadded<AtomicUsize>,
    sleeping: CachePadded<AtomicUsize>,
    n_tasks: AtomicUsize,
    static_mode: AtomicUsize, // 0 = dynamic work-steal, >0 = static n_active threads
    fn_ptr: AtomicUsize,
    ctx_ptr: AtomicUsize,
    sleep_lock: Mutex<()>,
    sleep_cv: Condvar,
}

/// Low-latency spin-barrier thread pool for tight transformer inference loops.
/// Workers spin briefly (~2-5ms) between GEMMs to avoid ~1-2ms OS futex wakeup latency
/// across hundreds of short layers, then park cleanly on a Condvar when idle (0% CPU).
pub struct FastPool {
    num_workers: usize,
    caller_cpu: Option<usize>,
    dispatch_lock: Mutex<()>,
    state: Arc<PoolState>,
}

static REQUESTED_THREADS: AtomicUsize = AtomicUsize::new(0);
static GLOBAL_POOL: OnceLock<FastPool> = OnceLock::new();

/// Configure the number of worker threads before the pool is first used.
pub fn set_num_threads(n: usize) {
    REQUESTED_THREADS.store(n.max(1), Ordering::SeqCst);
}

pub fn default_num_threads() -> usize {
    let req = REQUESTED_THREADS.load(Ordering::SeqCst);
    if req > 0 {
        return req;
    }
    if let Ok(v) = std::env::var("QUARTZ_THREADS")
        .or_else(|_| std::env::var("SIFT_THREADS"))
        .or_else(|_| std::env::var("RAYON_NUM_THREADS"))
    {
        if let Ok(n) = v.parse::<usize>() {
            if n > 0 {
                return n;
            }
        }
    }
    let logical = std::thread::available_parallelism().map(|p| p.get()).unwrap_or(4);
    // On SMT CPUs (>= 8 logical cores), default to physical core count to avoid AVX-512 port contention.
    if logical >= 8 {
        (logical / 2).clamp(4, 24)
    } else {
        logical.max(1)
    }
}

#[cfg(target_os = "linux")]
fn discover_physical_cpus() -> Vec<usize> {
    let mut seen = std::collections::BTreeSet::new();
    let max_logical = std::thread::available_parallelism().map(|p| p.get()).unwrap_or(1);
    for cpu in 0..max_logical.min(1024) {
        let path = format!("/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list");
        if let Ok(text) = std::fs::read_to_string(&path) {
            let first = text
                .trim()
                .split(|c| c == ',' || c == '-')
                .next()
                .and_then(|s| s.parse::<usize>().ok());
            if let Some(c0) = first {
                seen.insert(c0);
            }
        }
    }
    if seen.is_empty() {
        (0..max_logical).collect()
    } else {
        seen.into_iter().collect()
    }
}

#[cfg(target_os = "linux")]
fn pin_current_thread_to_cpu(cpu_id: usize) {
    if cpu_id >= 1024 || std::env::var("QUARTZ_NO_PIN").map(|v| v == "1").unwrap_or(false) {
        return;
    }
    unsafe extern "C" {
        fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const usize) -> i32;
    }
    let mut mask = [0usize; 16]; // 1024 bits
    let bits = usize::BITS as usize;
    mask[cpu_id / bits] = 1usize << (cpu_id % bits);
    unsafe {
        let _ = sched_setaffinity(0, std::mem::size_of_val(&mask), mask.as_ptr());
    }
}

#[cfg(not(target_os = "linux"))]
fn discover_physical_cpus() -> Vec<usize> {
    Vec::new()
}

#[cfg(not(target_os = "linux"))]
fn pin_current_thread_to_cpu(_cpu_id: usize) {}

impl FastPool {
    fn new(total_threads: usize) -> Self {
        let num_workers = total_threads.saturating_sub(1);
        let phys_cpus = discover_physical_cpus();
        let state = Arc::new(PoolState {
            generation: CachePadded(AtomicU64::new(0)),
            next_task: CachePadded(AtomicUsize::new(0)),
            active_workers: CachePadded(AtomicUsize::new(0)),
            sleeping: CachePadded(AtomicUsize::new(0)),
            n_tasks: AtomicUsize::new(0),
            static_mode: AtomicUsize::new(0),
            fn_ptr: AtomicUsize::new(0),
            ctx_ptr: AtomicUsize::new(0),
            sleep_lock: Mutex::new(()),
            sleep_cv: Condvar::new(),
        });

        for wid in 0..num_workers {
            let st = Arc::clone(&state);
            let target_cpu = if phys_cpus.len() > 1 {
                Some(phys_cpus[(wid + 1) % phys_cpus.len()])
            } else {
                None
            };
            std::thread::Builder::new()
                .name(format!("sift-worker-{wid}"))
                .spawn(move || {
                    if let Some(c) = target_cpu {
                        pin_current_thread_to_cpu(c);
                    }
                    worker_loop(wid, st)
                })
                .expect("failed to spawn sift worker thread");
        }

        let caller_cpu = if phys_cpus.len() > 1 {
            Some(phys_cpus[0])
        } else {
            None
        };

        Self {
            num_workers,
            caller_cpu,
            dispatch_lock: Mutex::new(()),
            state,
        }
    }

    #[inline]
    fn ensure_caller_pinned(&self) {
        if let Some(c0) = self.caller_cpu {
            CALLER_PINNED.with(|p| {
                if !p.get() {
                    pin_current_thread_to_cpu(c0);
                    p.set(true);
                }
            });
        }
    }

    pub fn num_threads(&self) -> usize {
        self.num_workers + 1
    }

    /// Zero-atomic static dispatch: invokes `f(tid, n_active)` once per active thread (`0..n_active`),
    /// eliminating all `next_task.fetch_add(1)` cache-line bouncing across CCDs and maximizing L2 spatial prefetching!
    #[inline]
    pub fn parallel_for_threads<F>(&self, max_threads: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        let n_active = (self.num_workers + 1).min(max_threads);
        if n_active == 0 {
            return;
        }
        if n_active == 1 || IN_POOL.with(|c| c.get()) {
            f(0, 1);
            return;
        }

        let _dispatch = self.dispatch_lock.lock().unwrap();
        self.ensure_caller_pinned();
        IN_POOL.with(|c| c.set(true));
        let _in_pool_guard = InPoolGuard;

        fn trampoline_static<F: Fn(usize, usize) + Sync>(ctx: usize, tid: usize, n_active: usize) {
            let f_ref = unsafe { &*(ctx as *const F) };
            f_ref(tid, n_active);
        }

        let trampoline_ptr: fn(usize, usize, usize) = trampoline_static::<F>;
        let ctx_ptr = (&f as *const F) as usize;

        self.state.fn_ptr.store(trampoline_ptr as usize, Ordering::Relaxed);
        self.state.ctx_ptr.store(ctx_ptr, Ordering::Relaxed);
        self.state.static_mode.store(n_active, Ordering::Relaxed);
        self.state.active_workers.0.store(self.num_workers, Ordering::Relaxed);

        self.state.generation.0.fetch_add(1, Ordering::SeqCst);
        if self.state.sleeping.0.load(Ordering::SeqCst) > 0 {
            let _g = self.state.sleep_lock.lock().unwrap();
            self.state.sleep_cv.notify_all();
        }

        // Main thread is tid = 0
        f(0, n_active);

        let mut wait_spins = 0u32;
        while self.state.active_workers.0.load(Ordering::Acquire) != 0 {
            wait_spins += 1;
            if wait_spins < 2048 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
    }

    #[inline]
    pub fn parallel_for<F>(&self, n_tasks: usize, f: F)
    where
        F: Fn(usize) + Sync,
    {
        if n_tasks == 0 {
            return;
        }
        if n_tasks == 1 || self.num_workers == 0 || IN_POOL.with(|c| c.get()) {
            for i in 0..n_tasks {
                f(i);
            }
            return;
        }

        let _dispatch = self.dispatch_lock.lock().unwrap();
        self.ensure_caller_pinned();
        IN_POOL.with(|c| c.set(true));
        let _in_pool_guard = InPoolGuard;

        fn trampoline<F: Fn(usize) + Sync>(ctx: usize, idx: usize) {
            let f_ref = unsafe { &*(ctx as *const F) };
            f_ref(idx);
        }

        let trampoline_ptr: fn(usize, usize) = trampoline::<F>;
        let ctx_ptr = (&f as *const F) as usize;

        self.state.fn_ptr.store(trampoline_ptr as usize, Ordering::Relaxed);
        self.state.ctx_ptr.store(ctx_ptr, Ordering::Relaxed);
        self.state.static_mode.store(0, Ordering::Relaxed);
        self.state.n_tasks.store(n_tasks, Ordering::Relaxed);
        self.state.next_task.0.store(0, Ordering::Relaxed);
        self.state.active_workers.0.store(self.num_workers, Ordering::Relaxed);

        // Publish job to workers (SeqCst pairs with worker's Dekker sleeping check).
        self.state.generation.0.fetch_add(1, Ordering::SeqCst);
        if self.state.sleeping.0.load(Ordering::SeqCst) > 0 {
            let _g = self.state.sleep_lock.lock().unwrap();
            self.state.sleep_cv.notify_all();
        }

        // Main thread participates in dynamic work stealing.
        loop {
            let idx = self.state.next_task.0.fetch_add(1, Ordering::Relaxed);
            if idx >= n_tasks {
                break;
            }
            f(idx);
        }

        // Wait for all workers to finish before returning (yields under OS contention instead of livelocking!).
        let mut wait_spins = 0u32;
        while self.state.active_workers.0.load(Ordering::Acquire) != 0 {
            wait_spins += 1;
            if wait_spins < 2048 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
    }
}

fn worker_loop(wid: usize, state: Arc<PoolState>) {
    IN_POOL.with(|c| c.set(true));
    let mut last_gen = 0u64;
    loop {
        let mut spins = 0u32;
        let cur_gen = loop {
            let g = state.generation.0.load(Ordering::Acquire);
            if g != last_gen {
                break g;
            }
            spins += 1;
            if spins < 60_000 {
                std::hint::spin_loop();
            } else if spins < 60_016 {
                std::thread::yield_now();
            } else {
                let mut guard = state.sleep_lock.lock().unwrap();
                state.sleeping.0.fetch_add(1, Ordering::SeqCst);
                while state.generation.0.load(Ordering::SeqCst) == last_gen {
                    guard = state.sleep_cv.wait(guard).unwrap();
                }
                state.sleeping.0.fetch_sub(1, Ordering::SeqCst);
                break state.generation.0.load(Ordering::Acquire);
            }
        };
        if cur_gen == u64::MAX {
            break;
        }
        last_gen = cur_gen;

        let static_n = state.static_mode.load(Ordering::Relaxed);
        let ctx = state.ctx_ptr.load(Ordering::Relaxed);
        if static_n > 0 {
            let tid = wid + 1;
            if tid < static_n {
                let f: fn(usize, usize, usize) = unsafe { std::mem::transmute(state.fn_ptr.load(Ordering::Relaxed)) };
                f(ctx, tid, static_n);
            }
        } else {
            let n_tasks = state.n_tasks.load(Ordering::Relaxed);
            let f: fn(usize, usize) = unsafe { std::mem::transmute(state.fn_ptr.load(Ordering::Relaxed)) };
            loop {
                let idx = state.next_task.0.fetch_add(1, Ordering::Relaxed);
                if idx >= n_tasks {
                    break;
                }
                f(ctx, idx);
            }
        }

        state.active_workers.0.fetch_sub(1, Ordering::Release);
    }
}

#[inline]
pub fn global_pool() -> &'static FastPool {
    GLOBAL_POOL.get_or_init(|| FastPool::new(default_num_threads()))
}

#[inline]
pub fn parallel_for<F: Fn(usize) + Sync>(n_tasks: usize, f: F) {
    global_pool().parallel_for(n_tasks, f);
}

#[inline]
pub fn parallel_for_threads<F: Fn(usize, usize) + Sync>(max_threads: usize, f: F) {
    global_pool().parallel_for_threads(max_threads, f);
}
