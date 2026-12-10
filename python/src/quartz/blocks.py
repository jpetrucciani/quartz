from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum


class Modality(IntEnum):
    """2-bit modality tag per SPEC.md §2.2."""

    TEXT = 0
    VISION = 1
    AUDIO = 2


@dataclass(frozen=True)
class BlockMeta:
    """
    Semantic block metadata tracked alongside the hot compressed p-RoPE index.
    Maps variable-length multimodal blocks back to cold 64-token memory pages
    and wall-clock timestamps / character offsets for exact grounding.
    """

    block_id: int
    modality: Modality
    token_start: int
    token_end: int
    cold_page_start: int
    cold_page_count: int
    start_ms: float = 0.0
    end_ms: float = 0.0
    frame_idx: int | None = None
    char_start: int | None = None
    char_end: int | None = None
    is_gold: bool = False

    @property
    def num_tokens(self) -> int:
        return self.token_end - self.token_start


def build_typed_blocks(
    seq_len: int,
    text_block_size: int = 64,
    audio_block_tokens: int = 64,  # 64 * 40ms = 2.56s (within SPEC 1.6s-2.56s)
    page_size: int = 64,
    vision_spans: list[tuple[int, int, float, int | None]] | None = None,
    audio_spans: list[tuple[int, int, float]] | None = None,
    gold_token_spans: list[tuple[int, int]] | None = None,
) -> list[BlockMeta]:
    """
    Partition a multimodal token sequence `[0..seq_len)` into semantically aligned blocks:
    - Vision (images / video frames): 1 block per frame/image `(tok_start, tok_end, timestamp_ms, frame_idx)`
    - Audio: contiguous chunks of `audio_block_tokens` (40-64 40ms Conformer tokens = 1.6s-2.56s)
    - Text / control tokens: contiguous chunks of `text_block_size` (64 tokens)

    Cold-store pages are aligned to `page_size` (64 tokens), tracking exact page ranges.
    """
    reserved: list[tuple[int, int, Modality, float, float, int | None]] = []

    if vision_spans:
        for s, e, ts_ms, fidx in vision_spans:
            if e > s:
                reserved.append((s, e, Modality.VISION, ts_ms, ts_ms, fidx))

    if audio_spans:
        for s, e, start_ms in audio_spans:
            cur = s
            while cur < e:
                nxt = min(cur + audio_block_tokens, e)
                t0 = start_ms + (cur - s) * 40.0
                t1 = start_ms + (nxt - s) * 40.0
                reserved.append((cur, nxt, Modality.AUDIO, t0, t1, None))
                cur = nxt

    reserved.sort(key=lambda x: x[0])

    raw_blocks: list[tuple[int, int, Modality, float, float, int | None]] = []
    pos = 0
    for s, e, mod, t0, t1, fidx in reserved:
        while pos < s:
            nxt = min(pos + text_block_size, s)
            raw_blocks.append((pos, nxt, Modality.TEXT, 0.0, 0.0, None))
            pos = nxt
        raw_blocks.append((s, e, mod, t0, t1, fidx))
        pos = max(pos, e)

    while pos < seq_len:
        nxt = min(pos + text_block_size, seq_len)
        raw_blocks.append((pos, nxt, Modality.TEXT, 0.0, 0.0, None))
        pos = nxt

    def _overlaps_gold(a: int, b: int) -> bool:
        if not gold_token_spans:
            return False
        return any(max(a, gs) < min(b, ge) for gs, ge in gold_token_spans)

    blocks: list[BlockMeta] = []
    page_cursor = 0
    for bid, (s, e, mod, t0, t1, fidx) in enumerate(raw_blocks):
        n_tok = e - s
        n_pages = (n_tok + page_size - 1) // page_size
        blocks.append(
            BlockMeta(
                block_id=bid,
                modality=mod,
                token_start=s,
                token_end=e,
                cold_page_start=page_cursor,
                cold_page_count=n_pages,
                start_ms=t0,
                end_ms=t1,
                frame_idx=fidx,
                is_gold=_overlaps_gold(s, e),
            )
        )
        page_cursor += n_pages

    return blocks
