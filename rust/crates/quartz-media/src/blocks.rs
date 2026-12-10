use serde::{Deserialize, Serialize};

/// 2-bit modality identifier tracked per semantic block (SPEC.md §2.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum Modality {
    Text = 0,
    Vision = 1,
    Audio = 2,
}

/// Lightweight per-block metadata stored alongside the Hot Tier compressed p-RoPE summary keys.
/// Maps semantic multimodal blocks back to 64-token cold KV pages and exact wall-clock timestamps.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlockMeta {
    pub block_id: usize,
    pub modality: Modality,
    pub token_start: usize,
    pub token_end: usize,
    pub cold_page_start: usize,
    pub cold_page_count: usize,
    pub start_ms: f32,
    pub end_ms: f32,
    pub frame_idx: Option<usize>,
}

impl BlockMeta {
    #[inline]
    pub fn num_tokens(&self) -> usize {
        self.token_end.saturating_sub(self.token_start)
    }
}

/// Partition an incoming token sequence `[token_offset .. token_offset + seq_len)` into
/// semantically aligned typed multimodal blocks (1-to-1 parity with `python/src/quartz/blocks.py`).
pub fn build_typed_blocks(
    token_offset: usize,
    seq_len: usize,
    base_block_id: usize,
    base_page: usize,
    text_block_size: usize,
    audio_block_tokens: usize,
    page_size: usize,
    vision_spans: &[(usize, usize, f32, Option<usize>)],
    audio_spans: &[(usize, usize, f32)],
) -> Vec<BlockMeta> {
    let mut reserved: Vec<(usize, usize, Modality, f32, f32, Option<usize>)> = Vec::new();
    for &(s, e, ts_ms, fidx) in vision_spans {
        if e > s {
            reserved.push((s, e, Modality::Vision, ts_ms, ts_ms, fidx));
        }
    }
    for &(s, e, start_ms) in audio_spans {
        let mut cur = s;
        while cur < e {
            let nxt = (cur + audio_block_tokens).min(e);
            let t0 = start_ms + (cur - s) as f32 * 40.0;
            let t1 = start_ms + (nxt - s) as f32 * 40.0;
            reserved.push((cur, nxt, Modality::Audio, t0, t1, None));
            cur = nxt;
        }
    }
    reserved.sort_by_key(|x| x.0);

    let mut raw: Vec<(usize, usize, Modality, f32, f32, Option<usize>)> = Vec::new();
    let mut pos = 0usize;
    for (s, e, mod_, t0, t1, fidx) in reserved {
        while pos < s {
            let nxt = (pos + text_block_size).min(s);
            raw.push((pos, nxt, Modality::Text, 0.0, 0.0, None));
            pos = nxt;
        }
        raw.push((s, e, mod_, t0, t1, fidx));
        pos = pos.max(e);
    }
    while pos < seq_len {
        let nxt = (pos + text_block_size).min(seq_len);
        raw.push((pos, nxt, Modality::Text, 0.0, 0.0, None));
        pos = nxt;
    }

    let mut blocks = Vec::with_capacity(raw.len());
    let mut page_cursor = base_page;
    for (i, (s, e, mod_, t0, t1, fidx)) in raw.into_iter().enumerate() {
        let n_tok = e - s;
        let n_pages = (n_tok + page_size - 1) / page_size;
        blocks.push(BlockMeta {
            block_id: base_block_id + i,
            modality: mod_,
            token_start: token_offset + s,
            token_end: token_offset + e,
            cold_page_start: page_cursor,
            cold_page_count: n_pages,
            start_ms: t0,
            end_ms: t1,
            frame_idx: fidx,
        });
        page_cursor += n_pages;
    }
    blocks
}
