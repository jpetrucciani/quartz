//! `quartz-kv`: Two-Tier Paged Block Store, Hot Compressed p-RoPE Index, Cold Pre-RoPE INT8 Slabs,
//! NOSA-Style LRU Decode Cache, Strict 512-Token Local Sliding Ring Buffer, and CoW `ContextHandle`.

use anyhow::{Result, ensure};
use half::f16;
use quartz_media::blocks::BlockMeta;
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, Weak};

pub const COLD_PAGE_TOKENS: usize = 64;

/// Quantized pre-RoPE cold KV slab for one block at one unique global layer.
/// Keys are stored **unrotated** (`pre-RoPE`) so rolling, evicting, or stitching streams
/// never invalidates positional encodings — lazy 25% p-RoPE is applied on-the-fly upon gather!
#[derive(Clone)]
pub struct ColdSlabInt8 {
    pub num_tokens: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// `[num_tokens, kv_heads, head_dim]` quantized to signed int8 per `(tok, kv_head)`.
    pub k_q8: Vec<i8>,
    pub k_scales: Vec<f32>, // `[num_tokens * kv_heads]`
    /// `[num_tokens, kv_heads, head_dim]` quantized to signed int8 per `(tok, kv_head)`.
    pub v_q8: Vec<i8>,
    pub v_scales: Vec<f32>, // `[num_tokens * kv_heads]`
}

impl ColdSlabInt8 {
    /// Quantize FP32 pre-RoPE `k` and `v` (`[num_tokens, kv_heads, head_dim]`) into a compact INT8 slab
    /// (4x smaller than FP32, 2x smaller than FP16).
    pub fn quantize_from_f32(k: &[f32], v: &[f32], num_tokens: usize, kv_heads: usize, head_dim: usize) -> Self {
        let rows = num_tokens * kv_heads;
        debug_assert_eq!(k.len(), rows * head_dim);
        debug_assert_eq!(v.len(), rows * head_dim);

        let mut k_q8 = vec![0i8; rows * head_dim];
        let mut k_scales = vec![0.0f32; rows];
        let mut v_q8 = vec![0i8; rows * head_dim];
        let mut v_scales = vec![0.0f32; rows];

        for r in 0..rows {
            let ks = &k[r * head_dim..(r + 1) * head_dim];
            let vs = &v[r * head_dim..(r + 1) * head_dim];
            let mut kmax = 0.0f32;
            let mut vmax = 0.0f32;
            for i in 0..head_dim {
                kmax = kmax.max(ks[i].abs());
                vmax = vmax.max(vs[i].abs());
            }
            let k_sc = (kmax / 127.0).max(1e-8);
            let v_sc = (vmax / 127.0).max(1e-8);
            let k_inv = 1.0 / k_sc;
            let v_inv = 1.0 / v_sc;
            k_scales[r] = k_sc;
            v_scales[r] = v_sc;
            let kd = &mut k_q8[r * head_dim..(r + 1) * head_dim];
            let vd = &mut v_q8[r * head_dim..(r + 1) * head_dim];
            for i in 0..head_dim {
                kd[i] = (ks[i] * k_inv).round().clamp(-127.0, 127.0) as i8;
                vd[i] = (vs[i] * v_inv).round().clamp(-127.0, 127.0) as i8;
            }
        }

        Self {
            num_tokens,
            kv_heads,
            head_dim,
            k_q8,
            k_scales,
            v_q8,
            v_scales,
        }
    }

    /// Dequantize into contiguous FP32 `(k_pre_rope, v)` buffers.
    pub fn dequantize_to_f32(&self) -> (Vec<f32>, Vec<f32>) {
        let rows = self.num_tokens * self.kv_heads;
        let hd = self.head_dim;
        let mut k = vec![0.0f32; rows * hd];
        let mut v = vec![0.0f32; rows * hd];
        for r in 0..rows {
            let ks = self.k_scales[r];
            let vs = self.v_scales[r];
            let ksrc = &self.k_q8[r * hd..(r + 1) * hd];
            let vsrc = &self.v_q8[r * hd..(r + 1) * hd];
            let kdst = &mut k[r * hd..(r + 1) * hd];
            let vdst = &mut v[r * hd..(r + 1) * hd];
            for i in 0..hd {
                kdst[i] = (ksrc[i] as f32) * ks;
                vdst[i] = (vsrc[i] as f32) * vs;
            }
        }
        (k, v)
    }

    pub fn byte_size(&self) -> usize {
        self.k_q8.len() + self.v_q8.len() + (self.k_scales.len() + self.v_scales.len()) * 4
    }
}

/// Dequantized slab entry held inside the hot NOSA-style LRU decode cache.
#[derive(Clone)]
pub struct HotDecodedSlab {
    pub k_pre_rope: Arc<Vec<f32>>,
    pub v: Arc<Vec<f32>>,
    pub num_tokens: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
}

type SlabKey = (usize, usize, usize); // layer, local block, Arc allocation address

struct CachedSlab {
    // Reserve the address until eviction, even after context deletion, without
    // retaining the cold buffers. Arc::make_mut also detaches from this Weak.
    _source: Weak<ColdSlabInt8>,
    decoded: HotDecodedSlab,
}

/// NOSA-Style LRU Decode Slab Cache (SPEC.md §4.1):
/// Absorbs >80% of cold-tier slab reads across consecutive autoregressive decode steps
/// thanks to high temporal block-selection locality in sparse global attention.
pub struct SlabLruCache {
    capacity: usize,
    map: HashMap<SlabKey, CachedSlab>,
    order: VecDeque<SlabKey>,
    pub hits: u64,
    pub misses: u64,
}

impl SlabLruCache {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            map: HashMap::with_capacity(capacity),
            order: VecDeque::with_capacity(capacity),
            hits: 0,
            misses: 0,
        }
    }

    pub fn get_or_dequant(
        &mut self,
        layer_idx: usize,
        block_id: usize,
        cold: &Arc<ColdSlabInt8>,
    ) -> HotDecodedSlab {
        let key = (layer_idx, block_id, Arc::as_ptr(cold) as usize);
        if let Some(val) = self.map.get(&key) {
            self.hits += 1;
            // Refresh LRU recency
            if let Some(pos) = self.order.iter().position(|&k| k == key) {
                self.order.remove(pos);
            }
            self.order.push_back(key);
            return val.decoded.clone();
        }

        self.misses += 1;
        let (k, v) = cold.dequantize_to_f32();
        let entry = HotDecodedSlab {
            k_pre_rope: Arc::new(k),
            v: Arc::new(v),
            num_tokens: cold.num_tokens,
            kv_heads: cold.kv_heads,
            head_dim: cold.head_dim,
        };
        if self.map.len() >= self.capacity {
            if let Some(evict_key) = self.order.pop_front() {
                self.map.remove(&evict_key);
            }
        }
        self.map.insert(
            key,
            CachedSlab {
                _source: Arc::downgrade(cold),
                decoded: entry.clone(),
            },
        );
        self.order.push_back(key);
        entry
    }

    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            0.0
        } else {
            self.hits as f64 / total as f64
        }
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
}

/// Hot-Tier Compressed p-RoPE Summary Store + Cold-Tier INT8 Slab Store for ONE unique global layer
/// (`5, 11, 17, 23` on Gemma 4 E4B — upper global layers `29, 35, 41` share layer 23's store!).
#[derive(Clone)]
pub struct GlobalLayerBlockStore {
    pub layer_idx: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub content_dim: usize, // 384 for head_dim=512, p=0.25
    /// Contiguous FP16 hot-tier compressed unrotated keys: `[num_blocks, kv_heads, content_dim]`.
    pub k_cmp_f16: Vec<u16>,
    /// Contiguous FP16 hot-tier compressed values: `[num_blocks, kv_heads, head_dim]`.
    pub v_cmp_f16: Vec<u16>,
    /// Cold-tier pre-RoPE INT8 slabs (1 per finalized block).
    pub cold_slabs: Vec<Arc<ColdSlabInt8>>,
    /// Active unfinalized tail tokens (`< 64` tokens appended during incremental System-2 decode),
    /// kept pre-RoPE in FP32 and promoted to a finalized cold INT8 slab every 64 tokens!
    pub tail_k_pre: Vec<f32>,
    pub tail_v: Vec<f32>,
    pub tail_positions: Vec<usize>,
}

impl GlobalLayerBlockStore {
    pub fn new(layer_idx: usize, kv_heads: usize, head_dim: usize, content_dim: usize) -> Self {
        Self {
            layer_idx,
            kv_heads,
            head_dim,
            content_dim,
            k_cmp_f16: Vec::new(),
            v_cmp_f16: Vec::new(),
            cold_slabs: Vec::new(),
            tail_k_pre: Vec::new(),
            tail_v: Vec::new(),
            tail_positions: Vec::new(),
        }
    }

    pub fn push_tail_token(&mut self, k_pre: &[f32], v_raw: &[f32], pos: usize) {
        let stride = self.kv_heads * self.head_dim;
        debug_assert_eq!(k_pre.len(), stride);
        debug_assert_eq!(v_raw.len(), stride);
        self.tail_k_pre.extend_from_slice(k_pre);
        self.tail_v.extend_from_slice(v_raw);
        self.tail_positions.push(pos);
    }

    pub fn rollback_tail(&mut self, n_tokens: usize) {
        let keep = self.tail_positions.len().saturating_sub(n_tokens);
        let stride = self.kv_heads * self.head_dim;
        self.tail_positions.truncate(keep);
        self.tail_k_pre.truncate(keep * stride);
        self.tail_v.truncate(keep * stride);
    }

    pub fn tail_len(&self) -> usize {
        self.tail_positions.len()
    }

    /// Append one finalized block (compressed summary into hot FP16 tier + raw pre-RoPE INT8 into cold tier).
    pub fn append_block(
        &mut self,
        k_cmp: &[f32],       // [kv_heads, content_dim]
        v_cmp: &[f32],       // [kv_heads, head_dim]
        k_pre_rope: &[f32],  // [block_tokens, kv_heads, head_dim]
        v_raw: &[f32],       // [block_tokens, kv_heads, head_dim]
        block_tokens: usize,
    ) -> Result<()> {
        ensure!(k_cmp.len() == self.kv_heads * self.content_dim);
        ensure!(v_cmp.len() == self.kv_heads * self.head_dim);
        self.k_cmp_f16
            .extend(k_cmp.iter().map(|&x| f16::from_f32(x).to_bits()));
        self.v_cmp_f16
            .extend(v_cmp.iter().map(|&x| f16::from_f32(x).to_bits()));
        let slab = ColdSlabInt8::quantize_from_f32(
            k_pre_rope,
            v_raw,
            block_tokens,
            self.kv_heads,
            self.head_dim,
        );
        self.cold_slabs.push(Arc::new(slab));
        Ok(())
    }

    pub fn num_blocks(&self) -> usize {
        self.cold_slabs.len()
    }

    pub fn hot_bytes(&self) -> usize {
        (self.k_cmp_f16.len() + self.v_cmp_f16.len()) * 2
    }

    pub fn cold_bytes(&self) -> usize {
        self.cold_slabs.iter().map(|s| s.byte_size()).sum()
    }

    /// Copy-on-write rollback to `target_blocks` (used after speculative decode verification or fork).
    pub fn truncate_blocks(&mut self, target_blocks: usize) {
        if target_blocks < self.cold_slabs.len() {
            self.cold_slabs.truncate(target_blocks);
            self.k_cmp_f16
                .truncate(target_blocks * self.kv_heads * self.content_dim);
            self.v_cmp_f16
                .truncate(target_blocks * self.kv_heads * self.head_dim);
        }
    }
}

/// Strict O(1)-memory 512-token rolling ring buffer for local sliding-window layers.
/// Evicts tokens older than `window_size` immediately during linear prefill!
#[derive(Clone)]
pub struct SlidingRingKv {
    pub window_size: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Flat ring storage `[window_size, kv_heads, head_dim]`.
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub total_seen: usize,
}

impl SlidingRingKv {
    pub fn new(window_size: usize, kv_heads: usize, head_dim: usize) -> Self {
        let cap = window_size * kv_heads * head_dim;
        Self {
            window_size,
            kv_heads,
            head_dim,
            k: vec![0.0; cap],
            v: vec![0.0; cap],
            total_seen: 0,
        }
    }

    pub fn push_token(&mut self, k_tok: &[f32], v_tok: &[f32]) {
        let stride = self.kv_heads * self.head_dim;
        let slot = self.total_seen % self.window_size;
        self.k[slot * stride..(slot + 1) * stride].copy_from_slice(k_tok);
        self.v[slot * stride..(slot + 1) * stride].copy_from_slice(v_tok);
        self.total_seen += 1;
    }

    pub fn valid_len(&self) -> usize {
        self.total_seen.min(self.window_size)
    }

    /// Chronologically ordered `[valid_len, kv_heads, head_dim]` views for causal sliding attention.
    pub fn ordered_kv(&self) -> (Vec<f32>, Vec<f32>) {
        let stride = self.kv_heads * self.head_dim;
        let n = self.valid_len();
        if self.total_seen <= self.window_size {
            return (self.k[..n * stride].to_vec(), self.v[..n * stride].to_vec());
        }
        let head = self.total_seen % self.window_size;
        let first_len = (self.window_size - head) * stride;
        let mut ko = Vec::with_capacity(n * stride);
        let mut vo = Vec::with_capacity(n * stride);
        ko.extend_from_slice(&self.k[head * stride..head * stride + first_len]);
        ko.extend_from_slice(&self.k[..head * stride]);
        vo.extend_from_slice(&self.v[head * stride..head * stride + first_len]);
        vo.extend_from_slice(&self.v[..head * stride]);
        (ko, vo)
    }

    /// Roll back `n_tokens` from the ring tail (used after speculative MTP draft rejection).
    pub fn rollback(&mut self, n_tokens: usize) {
        self.total_seen = self.total_seen.saturating_sub(n_tokens);
    }

    pub fn byte_size(&self) -> usize {
        (self.k.len() + self.v.len()) * 4
    }
}

/// Immutable, copy-on-write forkable multi-tier KV context (`ContextHandle = Arc<PagedContext>`).
/// Dozens of concurrent `/v1/decide` and `/v1/chat/completions` requests can query the exact same
/// 1M-token stream with zero KV duplication (cold slabs are reference-counted `Arc<ColdSlabInt8>`!).
#[derive(Clone)]
pub struct PagedContext {
    pub context_id: String,
    pub total_tokens: usize,
    pub input_ids: Vec<u32>,
    pub blocks: Vec<BlockMeta>,
    /// Keyed by unique global layer index (`5, 11, 17, 23`).
    pub global_stores: HashMap<usize, GlobalLayerBlockStore>,
    /// Keyed by unique sliding layer index (`0..22` excluding globals).
    pub sliding_rings: HashMap<usize, SlidingRingKv>,
    /// Compact pooled hidden summaries `[num_blocks, hidden_size]` for O(1) System-1 evidence routing!
    pub block_hidden_f16: Vec<u16>,
    /// Compact `[PONDER]` hidden states `[num_ponder, hidden_size]`.
    pub ponder_hidden: Vec<f32>,
    pub hidden_size: usize,
}

pub type ContextHandle = Arc<PagedContext>;

impl PagedContext {
    pub fn new(
        context_id: String,
        hidden_size: usize,
        unique_global_layers: &[usize],
        kv_heads: usize,
        global_head_dim: usize,
        content_dim: usize,
    ) -> Self {
        let mut global_stores = HashMap::with_capacity(unique_global_layers.len());
        for &li in unique_global_layers {
            global_stores.insert(
                li,
                GlobalLayerBlockStore::new(li, kv_heads, global_head_dim, content_dim),
            );
        }
        Self {
            context_id,
            total_tokens: 0,
            input_ids: Vec::new(),
            blocks: Vec::new(),
            global_stores,
            sliding_rings: HashMap::new(),
            block_hidden_f16: Vec::new(),
            ponder_hidden: Vec::new(),
            hidden_size,
        }
    }

    /// Cheap O(N_blocks) copy-on-write fork: shares every `Arc<ColdSlabInt8>` with zero slab copying!
    pub fn fork_cow(&self, new_id: String) -> Self {
        let mut cloned = self.clone();
        cloned.context_id = new_id;
        cloned
    }

    pub fn hot_tier_bytes(&self) -> usize {
        let g: usize = self.global_stores.values().map(|s| s.hot_bytes()).sum();
        g + self.block_hidden_f16.len() * 2 + self.blocks.len() * std::mem::size_of::<BlockMeta>()
    }

    pub fn cold_tier_bytes(&self) -> usize {
        self.global_stores.values().map(|s| s.cold_bytes()).sum()
    }

    pub fn sliding_ring_bytes(&self) -> usize {
        self.sliding_rings.values().map(|r| r.byte_size()).sum()
    }

    /// Roll back `n_tokens` from sliding rings, global active tails, and `input_ids`
    /// (used for lossless KV rollback after MTP speculative draft rejection!).
    pub fn rollback_tokens(&mut self, n_tokens: usize) {
        if n_tokens == 0 {
            return;
        }
        for ring in self.sliding_rings.values_mut() {
            ring.rollback(n_tokens);
        }
        for store in self.global_stores.values_mut() {
            store.rollback_tail(n_tokens);
        }
        let keep_ids = self.input_ids.len().saturating_sub(n_tokens);
        self.input_ids.truncate(keep_ids);
        self.total_tokens = self.total_tokens.saturating_sub(n_tokens);
    }
}

/// Thread-safe registry of persistent `ContextHandle`s + shared NOSA LRU decode slab cache.
pub struct ContextStore {
    contexts: Mutex<HashMap<String, ContextHandle>>,
    pub decode_lru: Mutex<SlabLruCache>,
}

impl ContextStore {
    pub fn new(lru_slab_capacity: usize) -> Self {
        Self {
            contexts: Mutex::new(HashMap::new()),
            decode_lru: Mutex::new(SlabLruCache::new(lru_slab_capacity)),
        }
    }

    pub fn insert(&self, ctx: PagedContext) -> ContextHandle {
        let id = ctx.context_id.clone();
        let handle = Arc::new(ctx);
        if let Ok(mut map) = self.contexts.lock() {
            map.insert(id, Arc::clone(&handle));
        }
        handle
    }

    pub fn get(&self, context_id: &str) -> Option<ContextHandle> {
        self.contexts.lock().ok()?.get(context_id).cloned()
    }

    pub fn remove(&self, context_id: &str) -> bool {
        self.contexts
            .lock()
            .ok()
            .and_then(|mut m| m.remove(context_id))
            .is_some()
    }

    pub fn len(&self) -> usize {
        self.contexts.lock().map(|m| m.len()).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cold_slab_int8_roundtrip_and_lru_locality() {
        let num_tokens = 64;
        let kv_heads = 2;
        let head_dim = 512;
        let n = num_tokens * kv_heads * head_dim;
        let k: Vec<f32> = (0..n).map(|i| ((i % 97) as f32 - 48.0) * 0.03).collect();
        let v: Vec<f32> = (0..n).map(|i| ((i % 83) as f32 - 41.0) * 0.025).collect();

        let slab = ColdSlabInt8::quantize_from_f32(&k, &v, num_tokens, kv_heads, head_dim);
        // 4x compression vs FP32!
        assert!(slab.byte_size() < n * 8 / 3);
        let (k_dq, _v_dq) = slab.dequantize_to_f32();
        let max_err_k = k
            .iter()
            .zip(k_dq.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err_k < 0.02, "max_err_k={max_err_k}");

        // Simulate NOSA decode cache locality (>85% hit rate across 100 steps accessing 16 hot blocks)
        let mut lru = SlabLruCache::new(32);
        let slabs: Vec<Arc<ColdSlabInt8>> = (0..64)
            .map(|_| Arc::new(ColdSlabInt8::quantize_from_f32(&k, &v, num_tokens, kv_heads, head_dim)))
            .collect();
        for step in 0..100usize {
            for k_idx in 0..16usize {
                // 14 persistent hot blocks + 2 drifting blocks
                let bid = if k_idx < 14 { k_idx } else { (step + k_idx) % 64 };
                let _ = lru.get_or_dequant(23, bid, &slabs[bid]);
            }
        }
        assert!(lru.hit_rate() > 0.85, "hit_rate={}", lru.hit_rate());
    }

    fn context_with_block(value: f32) -> PagedContext {
        let mut ctx = PagedContext::new("mounted".into(), 2, &[23], 1, 2, 1);
        ctx.global_stores
            .get_mut(&23)
            .unwrap()
            .append_block(&[value], &[value; 2], &[value; 2], &[-value; 2], 1)
            .unwrap();
        ctx
    }

    fn check_decode(lru: &mut SlabLruCache, ctx: &PagedContext) -> HotDecodedSlab {
        let slab = &ctx.global_stores[&23].cold_slabs[0];
        let (k, v) = slab.dequantize_to_f32();
        let hot = lru.get_or_dequant(23, 0, slab);
        assert_eq!(*hot.k_pre_rope, k);
        assert_eq!(*hot.v, v);
        hot
    }

    #[test]
    fn independent_slabs_at_same_coordinates_have_distinct_lru_entries() {
        let mut lru = SlabLruCache::new(2);
        let a = context_with_block(1.0);
        let b = context_with_block(2.0);
        let c = context_with_block(3.0);
        for ctx in [&a, &b, &a, &b, &a] {
            check_decode(&mut lru, ctx);
        }
        assert_eq!((lru.hits, lru.misses), (3, 2));

        check_decode(&mut lru, &c); // B was least recently used.
        check_decode(&mut lru, &a);
        assert_eq!((lru.hits, lru.misses), (4, 3));
        check_decode(&mut lru, &b);
        assert_eq!((lru.len(), lru.order.len(), lru.misses), (2, 2, 4));
    }

    #[test]
    fn modifying_a_cached_slab_through_make_mut_requires_a_new_decode() {
        let mut lru = SlabLruCache::new(1);
        let mut ctx = context_with_block(1.0);
        check_decode(&mut lru, &ctx);
        let slab = &mut ctx.global_stores.get_mut(&23).unwrap().cold_slabs[0];
        Arc::make_mut(slab).v_q8[0] = 0;
        check_decode(&mut lru, &ctx);
        assert_eq!((lru.len(), lru.misses), (1, 2));
    }

    #[test]
    fn shared_decode_survives_fork_and_isolated_replacement() {
        let store = ContextStore::new(4);
        let original = store.insert(context_with_block(1.0));
        let mut lru = store.decode_lru.lock().unwrap();
        let first = check_decode(&mut lru, &original);
        let fork = store.insert(original.fork_cow(original.context_id.clone()));
        let shared = check_decode(&mut lru, &fork);
        assert!(Arc::ptr_eq(&first.k_pre_rope, &shared.k_pre_rope));
        assert!(Arc::ptr_eq(&first.v, &shared.v));

        let replacement = store.insert(context_with_block(2.0));
        check_decode(&mut lru, &replacement);
        check_decode(&mut lru, &original);
        let weak = Arc::downgrade(&replacement.global_stores[&23].cold_slabs[0]);
        assert!(store.remove("mounted"));
        drop(replacement);
        assert!(weak.upgrade().is_none());
        drop(weak);
        check_decode(&mut lru, &store.insert(context_with_block(3.0)));
        assert_eq!((lru.hits, lru.misses), (2, 3));
    }

    #[test]
    fn test_cow_context_fork_zero_slab_copy() {
        let mut ctx = PagedContext::new("ctx_1".into(), 2560, &[5, 11, 17, 23], 2, 512, 384);
        let kc = vec![0.1f32; 2 * 384];
        let vc = vec![0.2f32; 2 * 512];
        let kp = vec![0.3f32; 64 * 2 * 512];
        let vp = vec![0.4f32; 64 * 2 * 512];
        ctx.global_stores
            .get_mut(&23)
            .unwrap()
            .append_block(&kc, &vc, &kp, &vp, 64)
            .unwrap();
        let forked = ctx.fork_cow("ctx_2".into());
        assert!(Arc::ptr_eq(
            &ctx.global_stores[&23].cold_slabs[0],
            &forked.global_stores[&23].cold_slabs[0]
        ));
    }
}
