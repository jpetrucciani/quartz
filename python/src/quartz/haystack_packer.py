from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from quartz.blocks import BlockMeta, Modality, build_typed_blocks


@dataclass
class HaystackSample:
    """
    Long-context haystack-wrapped `sift` decision example (SPEC.md §3):
      - `text`: Full long-context text stream with gold evidence injected at 1..3 offsets
      - `blocks`: Typed `BlockMeta` table covering all text / vision / audio blocks
      - `gold_block_ids`: Exact block indices overlapping the injected gold evidence
      - `shifted_text_span_targets`: Exact shifted `(start_char, end_char)` in the haystack text
      - `shifted_time_span_targets`: Exact shifted `(start_sec, end_sec)` in the stitched audio/video stream
      - `target_tokens` / `actual_tokens`: Target & realized token length
    """

    id: str
    source_id: str
    source: str
    target_tokens: int
    actual_tokens: int
    needle_depth_frac: float
    text: str
    gold_char_span: tuple[int, int] | None
    gold_token_span: tuple[int, int] | None
    gold_block_ids: list[int]
    num_blocks: int
    blocks: list[dict[str, Any]]
    schema_fields: list[dict[str, Any]]
    hard_targets: dict[str, int] = field(default_factory=dict)
    multi_targets: dict[str, list[int]] = field(default_factory=dict)
    soft_targets: dict[str, list[float]] = field(default_factory=dict)
    time_span_targets: dict[str, tuple[float, float]] = field(default_factory=dict)
    time_span_present: dict[str, bool] = field(default_factory=dict)
    text_span_targets: dict[str, tuple[int, int]] = field(default_factory=dict)
    text_span_present: dict[str, bool] = field(default_factory=dict)
    box_targets: dict[str, tuple[float, float, float, float]] = field(
        default_factory=dict
    )
    box_present: dict[str, bool] = field(default_factory=dict)
    is_abstention: dict[str, bool] = field(default_factory=dict)
    audio_offset_sec: float = 0.0
    video_offset_sec: float = 0.0
    modalities: list[str] = field(default_factory=list)


def sample_log_uniform_len(rng: random.Random, min_tokens: int, max_tokens: int) -> int:
    """Sample target haystack length log-uniformly in `[min_tokens, max_tokens]` (SPEC.md §3)."""
    if min_tokens >= max_tokens:
        return min_tokens
    log_lo = math.log(min_tokens)
    log_hi = math.log(max_tokens)
    return int(round(math.exp(rng.uniform(log_lo, log_hi))))


class HaystackPacker:
    """
    Deterministic multimodal haystack packer transforming `sift` JSONL examples into
    long-context training/eval samples (`4K -> 256K`) with exact `BlockMeta`, `gold_block_ids`,
    and shifted `text_span` / `time_span` offsets.
    """

    def __init__(
        self,
        distractor_texts: list[str],
        tokenizer: Any,
        block_size: int = 64,
        audio_block_tokens: int = 64,
        seed: int = 42,
    ):
        self.distractor_texts = [
            t.strip() for t in distractor_texts if t and len(t.strip()) > 20
        ]
        if not self.distractor_texts:
            raise ValueError("Need at least one non-empty distractor text")
        self.tokenizer = tokenizer
        self.block_size = block_size
        self.audio_block_tokens = audio_block_tokens
        self.seed = seed

        # Precompute token counts of distractors for fast O(1) packing
        self.distractor_tok_lens: list[int] = [
            len(self.tokenizer.encode(t, add_special_tokens=False))
            for t in self.distractor_texts
        ]

    def _build_filler(
        self, rng: random.Random, target_tokens: int, exclude_text: str | None
    ) -> tuple[str, int]:
        parts: list[str] = []
        tok_total = 0
        sep = "\n\n---\n\n"
        sep_toks = 3
        n_pool = len(self.distractor_texts)
        while tok_total < target_tokens:
            idx = rng.randrange(n_pool)
            cand = self.distractor_texts[idx]
            if exclude_text and cand == exclude_text:
                continue
            parts.append(cand)
            tok_total += self.distractor_tok_lens[idx] + sep_toks
        return sep.join(parts), tok_total

    def wrap_example(
        self,
        ex: dict[str, Any],
        target_tokens: int,
        rng: random.Random,
        fixed_depth: float | None = None,
    ) -> HaystackSample:
        gold_text = (ex.get("text") or "").strip()
        gold_toks = (
            self.tokenizer.encode(gold_text, add_special_tokens=False)
            if gold_text
            else []
        )
        needle_len = len(gold_toks)

        depth = fixed_depth if fixed_depth is not None else rng.uniform(0.05, 0.95)
        filler_budget = max(0, target_tokens - needle_len)
        pre_budget = int(filler_budget * depth)
        post_budget = max(0, filler_budget - pre_budget)

        pre_text, _ = (
            self._build_filler(rng, pre_budget, gold_text)
            if pre_budget > 0
            else ("", 0)
        )
        post_text, _ = (
            self._build_filler(rng, post_budget, gold_text)
            if post_budget > 0
            else ("", 0)
        )

        sep = "\n\n"
        pieces: list[str] = []
        gold_char_start: int | None = None
        gold_char_end: int | None = None

        if pre_text:
            pieces.append(pre_text)
        if gold_text:
            prefix_str = sep.join(pieces) + (sep if pieces else "")
            gold_char_start = len(prefix_str)
            gold_char_end = gold_char_start + len(gold_text)
            pieces.append(gold_text)
        if post_text:
            pieces.append(post_text)

        full_text = sep.join(pieces)

        # Compute exact token span & shifted text_span offsets using tokenizer offsets
        enc = self.tokenizer(
            full_text, add_special_tokens=False, return_offsets_mapping=True
        )
        tok_ids = enc["input_ids"]
        offsets = enc["offset_mapping"]
        actual_tokens = len(tok_ids)

        gold_token_span: tuple[int, int] | None = None
        if gold_char_start is not None and gold_char_end is not None and offsets:
            s_tok, e_tok = None, None
            for ti, (a, b) in enumerate(offsets):
                if b <= a:
                    continue
                if s_tok is None and b > gold_char_start:
                    s_tok = ti
                if a < gold_char_end:
                    e_tok = ti + 1
            if s_tok is not None and e_tok is not None and e_tok > s_tok:
                gold_token_span = (s_tok, e_tok)

        # Shift extractive `text_span_targets` by exact `gold_char_start`
        shifted_text_spans: dict[str, tuple[int, int]] = {}
        raw_text_spans = ex.get("text_span_targets") or {}
        raw_orig = ex.get("text") or ""
        lead_strip = len(raw_orig) - len(raw_orig.lstrip()) if raw_orig else 0
        if gold_char_start is not None:
            for fid, span in raw_text_spans.items():
                sc, ec = int(span[0]), int(span[1])
                nsc = max(gold_char_start, gold_char_start + sc - lead_strip)
                nec = max(
                    nsc, min(gold_char_end or nsc, gold_char_start + ec - lead_strip)
                )
                shifted_text_spans[fid] = (nsc, nec)

        # Shift 1D audio/video `time_span_targets` if media present
        audio_offset_sec = 0.0
        video_offset_sec = 0.0
        shifted_time_spans: dict[str, tuple[float, float]] = {}
        vision_spans: list[tuple[int, int, float, int | None]] = []
        audio_spans: list[tuple[int, int, float]] = []
        mods: list[str] = []
        if gold_text:
            mods.append("text")

        # Synthesize multimodal block framing metadata for audio/video/image fields
        cursor = actual_tokens
        if ex.get("image_path"):
            mods.append("image")
            img_toks = int(ex.get("vision_token_budget", 140))
            vision_spans.append((cursor, cursor + img_toks, 0.0, 0))
            cursor += img_toks

        if ex.get("video_path") or ex.get("video_frames"):
            mods.append("video")
            fps = float(ex.get("video_fps", 1.0))
            n_frames = int(ex.get("video_max_frames", 8))
            v_budget = int(ex.get("video_token_budget", 70))
            # Simulated distractor video prefix (0..180s) for long-video needle shifting
            video_offset_sec = round(depth * 120.0, 2)
            for fi in range(n_frames):
                ts_ms = (video_offset_sec + fi / max(fps, 1e-3)) * 1000.0
                vision_spans.append((cursor, cursor + v_budget, ts_ms, fi))
                cursor += v_budget

        if ex.get("audio_path"):
            mods.append("audio")
            dur = float(ex.get("audio_duration_sec") or 12.0)
            audio_offset_sec = round(depth * 120.0, 2)
            n_aud_toks = max(1, int(round(dur / 0.04)))
            audio_spans.append((cursor, cursor + n_aud_toks, audio_offset_sec * 1000.0))
            cursor += n_aud_toks

        eff_offset = audio_offset_sec if ex.get("audio_path") else video_offset_sec
        for fid, span in (ex.get("time_span_targets") or {}).items():
            shifted_time_spans[fid] = (
                round(float(span[0]) + eff_offset, 3),
                round(float(span[1]) + eff_offset, 3),
            )

        gold_spans_for_blocks: list[tuple[int, int]] = []
        if gold_token_span is not None:
            gold_spans_for_blocks.append(gold_token_span)
        for vs, ve, _, _ in vision_spans:
            gold_spans_for_blocks.append((vs, ve))
        for a_s, a_e, _ in audio_spans:
            gold_spans_for_blocks.append((a_s, a_e))

        blocks: list[BlockMeta] = build_typed_blocks(
            seq_len=cursor,
            text_block_size=self.block_size,
            audio_block_tokens=self.audio_block_tokens,
            vision_spans=vision_spans,
            audio_spans=audio_spans,
            gold_token_spans=gold_spans_for_blocks,
        )
        gold_block_ids = [b.block_id for b in blocks if b.is_gold]

        return HaystackSample(
            id=f"haystack_{ex['id']}_{target_tokens}",
            source_id=str(ex["id"]),
            source=str(ex.get("source", "sift")),
            target_tokens=target_tokens,
            actual_tokens=cursor,
            needle_depth_frac=round(depth, 4),
            text=full_text,
            gold_char_span=(
                (gold_char_start, gold_char_end)
                if gold_char_start is not None
                else None
            ),
            gold_token_span=gold_token_span,
            gold_block_ids=gold_block_ids,
            num_blocks=len(blocks),
            blocks=[
                {
                    "block_id": b.block_id,
                    "modality": int(b.modality),
                    "token_start": b.token_start,
                    "token_end": b.token_end,
                    "cold_page_start": b.cold_page_start,
                    "cold_page_count": b.cold_page_count,
                    "start_ms": b.start_ms,
                    "end_ms": b.end_ms,
                    "frame_idx": b.frame_idx,
                    "is_gold": b.is_gold,
                }
                for b in blocks
            ],
            schema_fields=list(ex.get("schema_fields", [])),
            hard_targets=dict(ex.get("hard_targets", {})),
            multi_targets=dict(ex.get("multi_targets", {})),
            soft_targets=dict(ex.get("soft_targets", {})),
            time_span_targets=shifted_time_spans,
            time_span_present=dict(ex.get("time_span_present", {})),
            text_span_targets=shifted_text_spans,
            text_span_present=dict(ex.get("text_span_present", {})),
            box_targets={k: tuple(v) for k, v in (ex.get("box_targets") or {}).items()},
            box_present=dict(ex.get("box_present", {})),
            is_abstention=dict(ex.get("is_abstention", {})),
            audio_offset_sec=audio_offset_sec,
            video_offset_sec=video_offset_sec,
            modalities=mods,
        )


def save_haystack_jsonl(samples: list[HaystackSample], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(asdict(s)) + "\n")
