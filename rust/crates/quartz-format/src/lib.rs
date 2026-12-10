use anyhow::{Context, Result, anyhow, ensure};
use half::f16;
use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Native Quartz dual-head model binary format (`QTZMD001`).
pub const QUARTZ_MAGIC: &[u8; 8] = b"QTZMD001";
/// Backward-compatible Sift `.gdmodel` format (`GDMOD001`) so `quartz` can directly load `e4b_v1` artifacts!
pub const SIFT_MAGIC: &[u8; 8] = b"GDMOD001";
/// Isolated lazy-mmap LM head shard magic (`QTZLM001`), never opened or faulted on System-1 `/v1/decide` calls.
pub const LM_SHARD_MAGIC: &[u8; 8] = b"QTZLM001";

pub const Q4_0_GROUP_SIZE: usize = 32;
pub const Q4_0_BLOCK_BYTES: usize = 18; // 2 bytes f16 scale + 16 bytes packed nibbles
pub const Q3_0_GROUP_SIZE: usize = 32;
pub const Q3_0_BLOCK_BYTES: usize = 14; // 2 bytes f16 scale + 8 bytes 2-bit low + 4 bytes 1-bit MSB mask (3.5 bpw)

/// Exact IEEE/Blackwell FP4 E2M1 lookup table (nibble `0..15`: bit 3 = sign, bits 2..0 = magnitude).
pub const NVFP4_E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Exact Blackwell UE4M3 unsigned scale byte -> f32 (bias = 7, subnormal `mant / 512`).
#[inline]
pub fn nvfp4_ue4m3_to_f32(s: u8) -> f32 {
    let exp = ((s >> 3) & 0xF) as i32;
    let mant = (s & 0x7) as f32;
    if exp == 0 {
        mant * (1.0 / 512.0)
    } else {
        (1.0 + mant * 0.125) * 2.0f32.powi(exp - 7)
    }
}

fn default_video_token_id() -> u32 {
    258884
}

fn default_loop_core_range() -> (usize, usize) {
    (12, 24)
}

fn default_top_k_blocks() -> usize {
    16
}

fn default_block_size() -> usize {
    64
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpecialTokensConfig {
    pub bos_token_id: u32,
    pub pad_token_id: u32,
    pub eos_token_id: u32,
    pub boi_token_id: u32,
    pub eoi_token_id: u32,
    pub image_token_id: u32,
    #[serde(default = "default_video_token_id")]
    pub video_token_id: u32,
    pub boa_token_id: u32,
    pub eoa_token_id: u32,
    pub audio_token_id: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisionConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub num_attention_heads: usize,
    pub head_dim: usize,
    pub patch_size: usize,
    pub pooling_kernel_size: usize,
    pub position_embedding_size: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    pub use_clipped_linears: bool,
    pub standardize: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioConfig {
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_attention_heads: usize,
    pub subsampling_conv_channels: Vec<usize>,
    pub conv_kernel_size: usize,
    pub residual_weight: f32,
    pub attention_chunk_size: usize,
    pub attention_context_left: usize,
    pub attention_context_right: usize,
    pub attention_logit_cap: f32,
    pub rms_norm_eps: f32,
    pub output_proj_dims: usize,
    pub use_clipped_linears: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Eagle3Config {
    pub tap_layers: Vec<usize>,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rope_theta: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuartzFeaturesConfig {
    /// True if global q_proj/k_proj/q_norm/k_norm rows were permuted at export time into
    /// contiguous `[rot_lo(64), rot_hi(64), unrot(384)]` for zero-gather SIMD/GPU p-RoPE!
    #[serde(default)]
    pub is_prope_permuted: bool,
    /// Block size in tokens for text blocks and cold KV slab alignment (default 64).
    #[serde(default = "default_block_size")]
    pub block_size: usize,
    /// Default top-k selected cold blocks during NSA query/decode execution.
    #[serde(default = "default_top_k_blocks")]
    pub default_top_k_blocks: usize,
    /// Inclusive-start, exclusive-end Looped Core layer range (default `12..24`, below E4B's 24..41 KV sharing).
    #[serde(default = "default_loop_core_range")]
    pub loop_core_range: (usize, usize),
    /// Maximum adaptive reasoning loops T in {1, 2, 3}.
    #[serde(default = "default_max_loops")]
    pub max_loops: usize,
    /// Number of Multi-Token Prediction (MTP) speculative draft heads (`0` if absent, `3` for Quartz-4B).
    #[serde(default)]
    pub mtp_num_steps: usize,
    /// MTP MLP intermediate size (default 2560).
    #[serde(default)]
    pub mtp_intermediate_size: usize,
    /// Optional sibling filename for the isolated lazy-mmap `lm_head` shard (e.g. `quartz_4b.lm_head.qshard`).
    #[serde(default)]
    pub lm_head_shard_filename: Option<String>,
    /// True if `lm_head` is tied to `embed_tokens.weight` (Gemma 4 default when no separate lm_head shard exists).
    #[serde(default)]
    pub tie_word_embeddings: bool,
    /// Optional V3 EAGLE-3 weight-tied recurrent attention + 3-layer feature fusion drafter config.
    #[serde(default)]
    pub eagle3: Option<Eagle3Config>,
    /// Optional post-hoc Dirichlet logit calibration temperature (`1.0` = identity).
    #[serde(default = "default_one_f32")]
    pub decision_temperature: f32,
}

fn default_one_f32() -> f32 {
    1.0
}

fn default_max_loops() -> usize {
    3
}

impl Default for QuartzFeaturesConfig {
    fn default() -> Self {
        Self {
            is_prope_permuted: false,
            block_size: 64,
            default_top_k_blocks: 16,
            loop_core_range: (12, 24),
            max_loops: 3,
            mtp_num_steps: 0,
            mtp_intermediate_size: 2560,
            lm_head_shard_filename: None,
            tie_word_embeddings: true,
            eagle3: None,
            decision_temperature: 1.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelManifest {
    pub format_version: u32,
    pub quant_mode: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub ple_hidden_size: usize,
    pub ple_vocab_size: usize,
    pub num_layers: usize,
    pub sliding_window: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub num_kv_shared_layers: usize,
    pub use_double_wide_mlp: bool,
    pub rms_norm_eps: f32,
    pub layer_types: Vec<String>,
    pub layer_head_dims: Vec<usize>,
    pub layer_kv_heads: Vec<usize>,
    pub kv_sharing_modes: Vec<Option<String>>,
    pub rope_sliding_theta: f32,
    pub rope_full_theta: f32,
    pub rope_full_partial_rotary_factor: f32,
    pub special_tokens: SpecialTokensConfig,
    pub vision_config: Option<VisionConfig>,
    pub audio_config: Option<AudioConfig>,
    pub num_ponder_tokens: usize,
    pub head_layers_evidence: usize,
    pub head_layers_cross_field: usize,
    pub head_num_heads: usize,
    pub head_dtype: String,
    pub tokenizer_offset: u64,
    pub tokenizer_byte_len: u64,
    #[serde(default)]
    pub quartz: QuartzFeaturesConfig,
    pub tensors: Vec<TensorEntry>,
}

impl ModelManifest {
    /// Return the indices of unique (non-KV-shared) global attention layers (for Gemma 4 E4B: `[5, 11, 17, 23]`).
    pub fn unique_global_layers(&self) -> Vec<usize> {
        (0..self.num_layers)
            .filter(|&l| {
                self.layer_types[l] == "full_attention"
                    && self.kv_sharing_modes[l].as_deref() != Some("reuse")
            })
            .collect()
    }

    /// Return all global attention layers (for Gemma 4 E4B: `[5, 11, 17, 23, 29, 35, 41]`).
    pub fn all_global_layers(&self) -> Vec<usize> {
        (0..self.num_layers)
            .filter(|&l| self.layer_types[l] == "full_attention")
            .collect()
    }

    /// Return the donor global layer index reused by upper KV-shared global layers (`23` on E4B).
    pub fn donor_global_layer(&self) -> Option<usize> {
        self.unique_global_layers().into_iter().last()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorEntry {
    pub name: String,
    pub dtype: String, // "q4_0", "int8", "fp16", "fp32"
    pub shape: Vec<usize>,
    pub offset: u64,
    pub byte_len: u64,
}

#[derive(Debug, Clone, Copy)]
pub enum TensorView<'a> {
    F32(&'a [f32]),
    F16(&'a [u16]),
    Int8 { data: &'a [i8], scales: &'a [f32] },
    Q4_0(&'a [u8]),
    Q3_0(&'a [u8]),
    /// Two-level Blackwell NVFP4 (`[N*K/2 E2M1 nibbles | N*K/16 UE4M3 block-16 scales | 4B LE f32 global scale]`)
    NvFp4(&'a [u8]),
}

/// Isolated lazy-`mmap` System-2 `lm_head` shard (`QTZLM001`).
/// Only opened and mapped on the first `/v1/chat/completions` or `/v1/escalate` call —
/// guaranteeing ZERO memory page faults on System-1 `/v1/decide` traffic!
pub struct MappedLmHeadShard {
    pub mmap: Mmap,
    pub entry: TensorEntry,
    pub scale_entry: Option<TensorEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct LmShardHeader {
    pub weight: TensorEntry,
    pub scale: Option<TensorEntry>,
}

#[cfg(target_os = "linux")]
#[inline]
fn advise_hugepage_mmap(mmap: &Mmap) {
    unsafe extern "C" {
        fn madvise(addr: *mut std::ffi::c_void, length: usize, advice: i32) -> i32;
    }
    const MADV_HUGEPAGE: i32 = 14;
    if !mmap.is_empty() && std::env::var("QUARTZ_NO_HUGEPAGE").map(|v| v != "1").unwrap_or(true) {
        unsafe {
            let _ = madvise(mmap.as_ptr() as *mut std::ffi::c_void, mmap.len(), MADV_HUGEPAGE);
        }
    }
}

#[cfg(not(target_os = "linux"))]
#[inline]
fn advise_hugepage_mmap(_mmap: &Mmap) {}

impl MappedLmHeadShard {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let file = File::open(path.as_ref())
            .with_context(|| format!("Failed to open lm_head shard at {}", path.as_ref().display()))?;
        let mmap = unsafe { Mmap::map(&file)? };
        advise_hugepage_mmap(&mmap);
        ensure!(
            mmap.len() >= 16 && &mmap[0..8] == LM_SHARD_MAGIC,
            "Invalid .qshard magic header"
        );
        let hdr_len = u64::from_le_bytes(mmap[8..16].try_into()?) as usize;
        ensure!(16 + hdr_len <= mmap.len(), "Corrupt .qshard header length");
        let hdr: LmShardHeader = serde_json::from_slice(&mmap[16..16 + hdr_len])
            .context("Failed to parse LmShardHeader JSON")?;
        Ok(Self {
            mmap,
            entry: hdr.weight,
            scale_entry: hdr.scale,
        })
    }

    pub fn weight_view(&self) -> Result<(TensorView<'_>, &[usize])> {
        let s = self.entry.offset as usize;
        let e = s + self.entry.byte_len as usize;
        let raw = &self.mmap[s..e];
        let view = match self.entry.dtype.as_str() {
            "fp32" => TensorView::F32(unsafe {
                std::slice::from_raw_parts(raw.as_ptr() as *const f32, raw.len() / 4)
            }),
            "fp16" => TensorView::F16(unsafe {
                std::slice::from_raw_parts(raw.as_ptr() as *const u16, raw.len() / 2)
            }),
            "int8" => {
                let se = self
                    .scale_entry
                    .as_ref()
                    .ok_or_else(|| anyhow!("INT8 lm_head shard missing scale tensor"))?;
                let ss = se.offset as usize;
                let sraw = &self.mmap[ss..ss + se.byte_len as usize];
                let data = unsafe { std::slice::from_raw_parts(raw.as_ptr() as *const i8, raw.len()) };
                let scales =
                    unsafe { std::slice::from_raw_parts(sraw.as_ptr() as *const f32, sraw.len() / 4) };
                TensorView::Int8 { data, scales }
            }
            "q4_0" => TensorView::Q4_0(raw),
            "q3_0" => TensorView::Q3_0(raw),
            "nvfp4" => TensorView::NvFp4(raw),
            other => return Err(anyhow!("Unsupported lm_head shard dtype {other}")),
        };
        Ok((view, &self.entry.shape))
    }
}

pub struct MappedModel {
    pub manifest: ModelManifest,
    pub mmap: Mmap,
    pub is_native_quartz: bool,
    model_dir: PathBuf,
    index: HashMap<String, usize>,
    lm_head_shard: OnceLock<Option<MappedLmHeadShard>>,
}

impl MappedModel {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let p = path.as_ref();
        let file = File::open(p)
            .with_context(|| format!("Failed to open model at {}", p.display()))?;
        let mmap = unsafe { Mmap::map(&file)? };
        advise_hugepage_mmap(&mmap);
        ensure!(mmap.len() >= 16, "Model file too small");
        let magic = &mmap[0..8];
        let (is_native_quartz, manifest) = if magic == QUARTZ_MAGIC {
            let manifest_len = u64::from_le_bytes(mmap[8..16].try_into()?) as usize;
            ensure!(16 + manifest_len <= mmap.len(), "Corrupt .qmodel manifest length");
            let m: ModelManifest = serde_json::from_slice(&mmap[16..16 + manifest_len])
                .context("Failed to parse .qmodel ModelManifest JSON")?;
            (true, m)
        } else if magic == SIFT_MAGIC {
            let manifest_len = u64::from_le_bytes(mmap[8..16].try_into()?) as usize;
            ensure!(16 + manifest_len <= mmap.len(), "Corrupt .gdmodel manifest length");
            let m: ModelManifest = serde_json::from_slice(&mmap[16..16 + manifest_len])
                .context("Failed to parse .gdmodel ModelManifest JSON")?;
            (false, m)
        } else {
            Self::parse_safetensors_manifest(&mmap)
                .with_context(|| format!("Failed to parse .safetensors header in {}", p.display()))?
        };

        let mut index = HashMap::with_capacity(manifest.tensors.len());
        for (i, t) in manifest.tensors.iter().enumerate() {
            let end = (t.offset as usize)
                .checked_add(t.byte_len as usize)
                .ok_or_else(|| anyhow!("Tensor offset overflow for {}", t.name))?;
            ensure!(end <= mmap.len(), "Tensor {} exceeds file length", t.name);
            index.insert(t.name.clone(), i);
        }

        let model_dir = p.parent().unwrap_or_else(|| Path::new(".")).to_path_buf();

        Ok(Self {
            manifest,
            mmap,
            is_native_quartz,
            model_dir,
            index,
            lm_head_shard: OnceLock::new(),
        })
    }

    /// Zero-copy parser for 100% spec-compliant `.safetensors` containers exported by either
    /// `quartz` (`__metadata__.quartz_manifest`) or `sift` (`__metadata__.sift_manifest`).
    fn parse_safetensors_manifest(mmap: &Mmap) -> Result<(bool, ModelManifest)> {
        let header_len = u64::from_le_bytes(mmap[0..8].try_into()?) as usize;
        let data_base = 8usize
            .checked_add(header_len)
            .ok_or_else(|| anyhow!("safetensors header_len overflow"))?;
        ensure!(
            header_len > 0 && header_len <= 100_000_000 && data_base <= mmap.len(),
            "Invalid safetensors header length {header_len}"
        );
        let root: serde_json::Map<String, serde_json::Value> =
            serde_json::from_slice(&mmap[8..data_base]).context("Invalid safetensors JSON header")?;

        let meta = root
            .get("__metadata__")
            .and_then(|v| v.as_object())
            .ok_or_else(|| anyhow!("Missing __metadata__ in .safetensors file"))?;

        let (is_native_quartz, manifest_str) = if let Some(s) = meta.get("quartz_manifest").and_then(|v| v.as_str()) {
            (true, s)
        } else if let Some(s) = meta.get("sift_manifest").and_then(|v| v.as_str()) {
            (false, s)
        } else {
            return Err(anyhow!(
                "Missing __metadata__.quartz_manifest or __metadata__.sift_manifest in .safetensors"
            ));
        };

        let mut manifest: ModelManifest =
            serde_json::from_str(manifest_str).context("Failed to parse safetensors manifest JSON")?;

        let q4_shapes: HashMap<String, Vec<usize>> = meta
            .get("quartz_q4_shapes")
            .or_else(|| meta.get("sift_q4_shapes"))
            .and_then(|v| v.as_str())
            .map(|s| serde_json::from_str(s).unwrap_or_default())
            .unwrap_or_default();
        let q3_shapes: HashMap<String, Vec<usize>> = meta
            .get("quartz_q3_shapes")
            .and_then(|v| v.as_str())
            .map(|s| serde_json::from_str(s).unwrap_or_default())
            .unwrap_or_default();
        let nvfp4_shapes: HashMap<String, Vec<usize>> = meta
            .get("quartz_nvfp4_shapes")
            .and_then(|v| v.as_str())
            .map(|s| serde_json::from_str(s).unwrap_or_default())
            .unwrap_or_default();

        manifest.tensors.clear();
        manifest.tokenizer_offset = 0;
        manifest.tokenizer_byte_len = 0;

        for (name, val) in &root {
            if name == "__metadata__" {
                continue;
            }
            let obj = val
                .as_object()
                .ok_or_else(|| anyhow!("Malformed safetensors entry for {name}"))?;
            let offsets = obj
                .get("data_offsets")
                .and_then(|v| v.as_array())
                .ok_or_else(|| anyhow!("Missing data_offsets for {name}"))?;
            ensure!(offsets.len() == 2, "Expected 2 data_offsets for {name}");
            let rel_start = offsets[0].as_u64().ok_or_else(|| anyhow!("Invalid start offset"))? as usize;
            let rel_end = offsets[1].as_u64().ok_or_else(|| anyhow!("Invalid end offset"))? as usize;
            ensure!(rel_end >= rel_start && data_base + rel_end <= mmap.len(), "Out-of-bounds tensor {name}");
            let abs_off = (data_base + rel_start) as u64;
            let byte_len = (rel_end - rel_start) as u64;

            if name == "__quartz.tokenizer_json" || name == "__sift.tokenizer_json" {
                manifest.tokenizer_offset = abs_off;
                manifest.tokenizer_byte_len = byte_len;
                continue;
            }

            let st_dtype = obj
                .get("dtype")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow!("Missing dtype for {name}"))?;
            let st_shape: Vec<usize> = obj
                .get("shape")
                .and_then(|v| v.as_array())
                .ok_or_else(|| anyhow!("Missing shape for {name}"))?
                .iter()
                .map(|x| x.as_u64().map(|n| n as usize).ok_or_else(|| anyhow!("Invalid dim in {name}")))
                .collect::<Result<Vec<_>>>()?;

            let (dtype, shape) = if let Some(orig_shape) = nvfp4_shapes.get(name) {
                ("nvfp4".to_string(), orig_shape.clone())
            } else if let Some(orig_shape) = q3_shapes.get(name) {
                ("q3_0".to_string(), orig_shape.clone())
            } else if let Some(orig_shape) = q4_shapes.get(name) {
                ("q4_0".to_string(), orig_shape.clone())
            } else {
                let dt = match st_dtype {
                    "F32" => "fp32",
                    "F16" => "fp16",
                    "I8" => "int8",
                    "U8" => "q4_0",
                    other => return Err(anyhow!("Unsupported safetensors dtype {other} for {name}")),
                };
                (dt.to_string(), st_shape)
            };

            manifest.tensors.push(TensorEntry {
                name: name.clone(),
                dtype,
                shape,
                offset: abs_off,
                byte_len,
            });
        }
        Ok((is_native_quartz, manifest))
    }

    /// True if the lazy `lm_head` shard has ALREADY been faulted/mapped into memory.
    /// Used by tests & telemetry to prove System-1 `/v1/decide` touches ZERO LM-head pages!
    pub fn is_lm_head_loaded(&self) -> bool {
        self.lm_head_shard.get().is_some()
    }

    /// Lazily obtain the 262K `lm_head` tensor view:
    /// 1. Isolated sibling `.qshard` file (mapped on first System-2 call only!)
    /// 2. Embedded `lm_head.weight` if present in manifest
    /// 3. Tied `backbone.language_model.embed_tokens.weight` (Gemma 4 tied embeddings!)
    pub fn lm_head_view(&self) -> Result<(TensorView<'_>, &[usize])> {
        if let Some(ref fname) = self.manifest.quartz.lm_head_shard_filename {
            let shard_opt = self.lm_head_shard.get_or_init(|| {
                let full_path = self.model_dir.join(fname);
                MappedLmHeadShard::open(&full_path).ok()
            });
            if let Some(shard) = shard_opt.as_ref() {
                return shard.weight_view();
            }
        }
        if self.has_tensor("lm_head.weight") {
            return self.tensor_view("lm_head.weight");
        }
        self.tensor_view("backbone.language_model.embed_tokens.weight")
    }

    pub fn tokenizer_bytes(&self) -> Option<&[u8]> {
        if self.manifest.tokenizer_byte_len == 0 {
            return None;
        }
        let s = self.manifest.tokenizer_offset as usize;
        let e = s + self.manifest.tokenizer_byte_len as usize;
        self.mmap.get(s..e)
    }

    pub fn entry(&self, name: &str) -> Result<&TensorEntry> {
        let idx = *self
            .index
            .get(name)
            .ok_or_else(|| anyhow!("Missing tensor in model: {name}"))?;
        Ok(&self.manifest.tensors[idx])
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    pub fn raw_bytes(&self, name: &str) -> Result<&[u8]> {
        let e = self.entry(name)?;
        let s = e.offset as usize;
        let len = e.byte_len as usize;
        Ok(&self.mmap[s..s + len])
    }

    pub fn tensor_f32(&self, name: &str) -> Result<&[f32]> {
        let e = self.entry(name)?;
        ensure!(e.dtype == "fp32", "Tensor {name} has dtype {}, expected fp32", e.dtype);
        let raw = self.raw_bytes(name)?;
        ensure!(
            raw.len() % 4 == 0 && (raw.as_ptr() as usize) % 4 == 0,
            "Unaligned fp32 tensor {name}"
        );
        Ok(unsafe { std::slice::from_raw_parts(raw.as_ptr() as *const f32, raw.len() / 4) })
    }

    pub fn tensor_f16(&self, name: &str) -> Result<&[u16]> {
        let e = self.entry(name)?;
        ensure!(e.dtype == "fp16", "Tensor {name} has dtype {}, expected fp16", e.dtype);
        let raw = self.raw_bytes(name)?;
        ensure!(
            raw.len() % 2 == 0 && (raw.as_ptr() as usize) % 2 == 0,
            "Unaligned fp16 tensor {name}"
        );
        Ok(unsafe { std::slice::from_raw_parts(raw.as_ptr() as *const u16, raw.len() / 2) })
    }

    pub fn tensor_i8(&self, name: &str) -> Result<(&[i8], &[f32])> {
        let e = self.entry(name)?;
        ensure!(e.dtype == "int8", "Tensor {name} has dtype {}, expected int8", e.dtype);
        let raw = self.raw_bytes(name)?;
        let data = unsafe { std::slice::from_raw_parts(raw.as_ptr() as *const i8, raw.len()) };
        let scale_name = format!("{name}.__scale");
        let scales = self.tensor_f32(&scale_name)?;
        Ok((data, scales))
    }

    pub fn tensor_view(&self, name: &str) -> Result<(TensorView<'_>, &[usize])> {
        let e = self.entry(name)?;
        let view = match e.dtype.as_str() {
            "fp32" => TensorView::F32(self.tensor_f32(name)?),
            "fp16" => TensorView::F16(self.tensor_f16(name)?),
            "int8" => {
                let (data, scales) = self.tensor_i8(name)?;
                TensorView::Int8 { data, scales }
            }
            "q4_0" => TensorView::Q4_0(self.raw_bytes(name)?),
            "q3_0" => TensorView::Q3_0(self.raw_bytes(name)?),
            "nvfp4" => TensorView::NvFp4(self.raw_bytes(name)?),
            other => return Err(anyhow!("Unsupported tensor dtype {other} for {name}")),
        };
        Ok((view, &e.shape))
    }

    pub fn tensor_to_f32_vec(&self, name: &str) -> Result<Vec<f32>> {
        let (view, shape) = self.tensor_view(name)?;
        let numel: usize = shape.iter().product();
        match view {
            TensorView::F32(s) => Ok(s.to_vec()),
            TensorView::F16(s) => Ok(s.iter().map(|&b| f16::from_bits(b).to_f32()).collect()),
            TensorView::Int8 { data, scales } => {
                let cols = *shape.last().unwrap_or(&1);
                let rows = numel / cols;
                let mut out = vec![0.0f32; numel];
                for r in 0..rows {
                    let s = scales[r];
                    let src = &data[r * cols..(r + 1) * cols];
                    let dst = &mut out[r * cols..(r + 1) * cols];
                    for c in 0..cols {
                        dst[c] = (src[c] as f32) * s;
                    }
                }
                Ok(out)
            }
            TensorView::Q4_0(raw) => {
                let cols = *shape.last().unwrap_or(&1);
                let rows = numel / cols;
                let blocks_per_row = (cols + Q4_0_GROUP_SIZE - 1) / Q4_0_GROUP_SIZE;
                let mut out = vec![0.0f32; numel];
                for r in 0..rows {
                    let dst = &mut out[r * cols..(r + 1) * cols];
                    for b in 0..blocks_per_row {
                        let off = (r * blocks_per_row + b) * Q4_0_BLOCK_BYTES;
                        let scale = f16::from_le_bytes([raw[off], raw[off + 1]]).to_f32();
                        let base_c = b * Q4_0_GROUP_SIZE;
                        for k in 0..16 {
                            let byte = raw[off + 2 + k];
                            let lo = ((byte & 0x0F) as i32 - 8) as f32 * scale;
                            let hi = (((byte >> 4) & 0x0F) as i32 - 8) as f32 * scale;
                            let c0 = base_c + 2 * k;
                            if c0 < cols {
                                dst[c0] = lo;
                            }
                            if c0 + 1 < cols {
                                dst[c0 + 1] = hi;
                            }
                        }
                    }
                }
                Ok(out)
            }
            TensorView::Q3_0(raw) => {
                let cols = *shape.last().unwrap_or(&1);
                let rows = numel / cols;
                let blocks_per_row = (cols + Q3_0_GROUP_SIZE - 1) / Q3_0_GROUP_SIZE;
                let mut out = vec![0.0f32; numel];
                for r in 0..rows {
                    let dst = &mut out[r * cols..(r + 1) * cols];
                    for b in 0..blocks_per_row {
                        let off = (r * blocks_per_row + b) * Q3_0_BLOCK_BYTES;
                        let scale = f16::from_le_bytes([raw[off], raw[off + 1]]).to_f32();
                        let lo_bytes = &raw[off + 2..off + 10];
                        let hi_mask = u32::from_le_bytes([raw[off + 10], raw[off + 11], raw[off + 12], raw[off + 13]]);
                        let base_c = b * Q3_0_GROUP_SIZE;
                        for j in 0..32 {
                            let c = base_c + j;
                            if c < cols {
                                let lo2 = (lo_bytes[j >> 2] >> ((j & 3) * 2)) & 3;
                                let hi1 = ((hi_mask >> j) & 1) as u8;
                                let q = (lo2 | (hi1 << 2)) as i32 - 4;
                                dst[c] = (q as f32) * scale;
                            }
                        }
                    }
                }
                Ok(out)
            }
            TensorView::NvFp4(raw) => {
                let cols = *shape.last().unwrap_or(&1);
                let rows = numel / cols;
                let fp4_bytes = rows * (cols / 2);
                let sc_bytes = rows * (cols / 16);
                ensure!(raw.len() >= fp4_bytes + sc_bytes + 4, "truncated nvfp4 tensor");
                let fp4 = &raw[..fp4_bytes];
                let scs = &raw[fp4_bytes..fp4_bytes + sc_bytes];
                let g_off = fp4_bytes + sc_bytes;
                let alpha = f32::from_le_bytes([raw[g_off], raw[g_off + 1], raw[g_off + 2], raw[g_off + 3]]);
                let mut out = vec![0.0f32; numel];
                let nb16 = cols / 16;
                for r in 0..rows {
                    let dst = &mut out[r * cols..(r + 1) * cols];
                    let r_fp4 = &fp4[r * (cols / 2)..(r + 1) * (cols / 2)];
                    let r_sc = &scs[r * nb16..(r + 1) * nb16];
                    for b in 0..nb16 {
                        let s = nvfp4_ue4m3_to_f32(r_sc[b]) * alpha;
                        let base_c = b * 16;
                        for j in 0..8 {
                            let byte = r_fp4[b * 8 + j];
                            dst[base_c + j * 2] = NVFP4_E2M1_LUT[(byte & 0xF) as usize] * s;
                            dst[base_c + j * 2 + 1] = NVFP4_E2M1_LUT[((byte >> 4) & 0xF) as usize] * s;
                        }
                    }
                }
                Ok(out)
            }
        }
    }

    pub fn gather_row_f32(&self, name: &str, row_idx: usize, scale_mult: f32, out: &mut [f32]) -> Result<()> {
        let (view, shape) = self.tensor_view(name)?;
        ensure!(shape.len() == 2, "gather_row_f32 expects 2D tensor, got {:?}", shape);
        let rows = shape[0];
        let cols = shape[1];
        ensure!(row_idx < rows, "row_idx {row_idx} out of bounds for {name} (rows={rows})");
        ensure!(out.len() == cols, "out len {} != cols {}", out.len(), cols);

        match view {
            TensorView::F32(s) => {
                let src = &s[row_idx * cols..(row_idx + 1) * cols];
                for (d, &v) in out.iter_mut().zip(src.iter()) {
                    *d = v * scale_mult;
                }
            }
            TensorView::F16(s) => {
                let src = &s[row_idx * cols..(row_idx + 1) * cols];
                for (d, &b) in out.iter_mut().zip(src.iter()) {
                    *d = f16::from_bits(b).to_f32() * scale_mult;
                }
            }
            TensorView::Int8 { data, scales } => {
                let s = scales[row_idx] * scale_mult;
                let src = &data[row_idx * cols..(row_idx + 1) * cols];
                for (d, &q) in out.iter_mut().zip(src.iter()) {
                    *d = (q as f32) * s;
                }
            }
            TensorView::Q4_0(raw) => {
                let blocks_per_row = (cols + Q4_0_GROUP_SIZE - 1) / Q4_0_GROUP_SIZE;
                for b in 0..blocks_per_row {
                    let off = (row_idx * blocks_per_row + b) * Q4_0_BLOCK_BYTES;
                    let s = f16::from_le_bytes([raw[off], raw[off + 1]]).to_f32() * scale_mult;
                    let base_c = b * Q4_0_GROUP_SIZE;
                    for k in 0..16 {
                        let byte = raw[off + 2 + k];
                        let c0 = base_c + 2 * k;
                        if c0 < cols {
                            out[c0] = ((byte & 0x0F) as i32 - 8) as f32 * s;
                        }
                        if c0 + 1 < cols {
                            out[c0 + 1] = (((byte >> 4) & 0x0F) as i32 - 8) as f32 * s;
                        }
                    }
                }
            }
            TensorView::Q3_0(raw) => {
                let blocks_per_row = (cols + Q3_0_GROUP_SIZE - 1) / Q3_0_GROUP_SIZE;
                for b in 0..blocks_per_row {
                    let off = (row_idx * blocks_per_row + b) * Q3_0_BLOCK_BYTES;
                    let s = f16::from_le_bytes([raw[off], raw[off + 1]]).to_f32() * scale_mult;
                    let lo_bytes = &raw[off + 2..off + 10];
                    let hi_mask = u32::from_le_bytes([raw[off + 10], raw[off + 11], raw[off + 12], raw[off + 13]]);
                    let base_c = b * Q3_0_GROUP_SIZE;
                    for j in 0..32 {
                        let c = base_c + j;
                        if c < cols {
                            let lo2 = (lo_bytes[j >> 2] >> ((j & 3) * 2)) & 3;
                            let hi1 = ((hi_mask >> j) & 1) as u8;
                            let q = (lo2 | (hi1 << 2)) as i32 - 4;
                            out[c] = (q as f32) * s;
                        }
                    }
                }
            }
            TensorView::NvFp4(raw) => {
                let fp4_bytes = rows * (cols / 2);
                let sc_bytes = rows * (cols / 16);
                ensure!(raw.len() >= fp4_bytes + sc_bytes + 4, "truncated nvfp4 tensor");
                let fp4 = &raw[..fp4_bytes];
                let scs = &raw[fp4_bytes..fp4_bytes + sc_bytes];
                let g_off = fp4_bytes + sc_bytes;
                let alpha = f32::from_le_bytes([raw[g_off], raw[g_off + 1], raw[g_off + 2], raw[g_off + 3]]) * scale_mult;
                let nb16 = cols / 16;
                let r_fp4 = &fp4[row_idx * (cols / 2)..(row_idx + 1) * (cols / 2)];
                let r_sc = &scs[row_idx * nb16..(row_idx + 1) * nb16];
                for b in 0..nb16 {
                    let s = nvfp4_ue4m3_to_f32(r_sc[b]) * alpha;
                    let base_c = b * 16;
                    for j in 0..8 {
                        let byte = r_fp4[b * 8 + j];
                        out[base_c + j * 2] = NVFP4_E2M1_LUT[(byte & 0xF) as usize] * s;
                        out[base_c + j * 2 + 1] = NVFP4_E2M1_LUT[((byte >> 4) & 0xF) as usize] * s;
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sift_gdmodel_compat_and_zero_lm_head_fault() {
        let Ok(base) = std::env::var("QUARTZ_SIFT_TEST_DIR") else {
            return;
        };
        let base_dir = Path::new(&base);
        let p = base_dir.join("gemma4_e4b_v1_int8.gdmodel");
        if !p.exists() {
            return;
        }
        let m = MappedModel::open(&p).expect("open sift e4b_v1 gdmodel");
        assert!(!m.is_native_quartz);
        assert_eq!(m.manifest.num_layers, 42);
        assert_eq!(m.manifest.hidden_size, 2560);
        assert_eq!(m.manifest.unique_global_layers(), vec![5, 11, 17, 23]);
        assert_eq!(m.manifest.all_global_layers(), vec![5, 11, 17, 23, 29, 35, 41]);
        assert_eq!(m.manifest.donor_global_layer(), Some(23));
        assert!(!m.is_lm_head_loaded(), "lm_head must remain unloaded on open / System-1");

        // Also verify zero-copy `.safetensors` container compatibility!
        let st_p = base_dir.join("sift-e2b-v4-int8.safetensors");
        if st_p.exists() {
            let ms = MappedModel::open(&st_p).expect("open sift .safetensors artifact");
            assert_eq!(ms.manifest.num_layers, 35);
            assert!(ms.tokenizer_bytes().is_some());
            assert!(ms.has_tensor("schema_head.box_mlp.1.weight"));
            assert!(ms.has_tensor("schema_head.text_start_proj.weight"));
            assert!(!ms.is_lm_head_loaded());
        }
    }
}
