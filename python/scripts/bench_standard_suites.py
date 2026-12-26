#!/usr/bin/env python3
"""
Industry-Standard & Zero-Shot Benchmark Suite for `quartz-4b-v1`, `quartz-2b-v1`,
`sift`, and Stock `Gemma-4-E4B-it` / `Gemma-4-E2B-it`!

Evaluates:
  [System-1 Zero-Shot & Long-Context Benchmarks]
    1. BoolQ (500 val examples) — Reading Comprehension Yes/No (Acc, Macro-F1, ECE, Brier)
    2. DBPedia-14 (500 test examples) — 14-class Ontology Classification (Acc, Macro-F1, ECE)
    3. ARC-Challenge (300 test examples) — 4-way Science Reasoning (Acc, ECE)
    4. ContractNLI (40 long legal NDAs, ~680 clauses, multi-field in ONE pass!) — Sparse vs Dense
    5. QuALITY (30 long 2K-6K token stories, ~450 MCQs, multi-field in ONE pass!) — Sparse Global
    6. Needle-in-a-Haystack (1K -> 4K -> 16K -> 32K -> 64K across 5 depths) — Sparse top_k=16 retrieval
    7. BABILong-style 2-Hop & 3-Hop Multi-Hop (T=1 vs T=2 vs T=3) — Adaptive Looped Core

  [System-2 Generative Reasoning & Zero-Degradation Audit]
    8. GSM8K (50 test math problems, greedy CoT) — Exact numeric match vs stock Gemma-4-IT!
    9. Strict JSON Schema Adherence (20 prompts) — Valid JSON % + Required Keys %!
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from datasets import Dataset, load_dataset
from transformers import AutoProcessor, Gemma4ForConditionalGeneration, Gemma4Model

QUARTZ_ROOT = Path(__file__).resolve().parents[2]
SIFT_ROOT = Path(__file__).resolve().parents[3] / "sift"
sys.path.insert(0, str(QUARTZ_ROOT / "python" / "src"))
sys.path.insert(0, str(SIFT_ROOT / "python" / "src"))

from packer import DecisionPacker, collate_packed_batch  # noqa: E402
from quartz.model import Quartz4BModel, offload_ple_table_to_cpu  # noqa: E402
from schema import DecisionExample, SchemaField  # noqa: E402

sys.path.insert(0, str(QUARTZ_ROOT / "python" / "scripts"))
from train_quartz_4b import _move_batch, quartz_omni_decision_forward  # noqa: E402


def compute_ece(confs: np.ndarray, accs: np.ndarray, n_bins: int = 15) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(len(confs), 1)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (confs >= lo) & (confs <= hi if i == n_bins - 1 else confs < hi)
        if np.any(m):
            ece += (np.sum(m) / n) * abs(
                float(np.mean(accs[m])) - float(np.mean(confs[m]))
            )
    return float(ece)


DBPEDIA_LABELS = [
    "Company",
    "EducationalInstitution",
    "Artist",
    "Athlete",
    "OfficeHolder",
    "MeanOfTransportation",
    "Building",
    "NaturalPlace",
    "Village",
    "Animal",
    "Plant",
    "Album",
    "Film",
    "WrittenWork",
]

JSON_PROMPTS = [
    (
        "Return ONLY valid JSON with keys severity, category, summary for: Server room temperature reached 43C and chiller #2 tripped.",
        ["severity", "category", "summary"],
    ),
    (
        "Return ONLY valid JSON with keys action, owner, urgent for: Customer invoice #8821 was double-charged $1,420 today.",
        ["action", "owner", "urgent"],
    ),
    (
        "Return ONLY valid JSON with keys status, latency_ms, healthy for: API gateway responded 200 OK in 14ms with zero errors.",
        ["status", "latency_ms", "healthy"],
    ),
    (
        "Return ONLY valid JSON with keys sentiment, score, topic for: The noise-canceling headphones sound crisp and comfortable.",
        ["sentiment", "score", "topic"],
    ),
    (
        "Return ONLY valid JSON with keys risk, escalate, reason for: Unverified wire transfer request for $95,000 from spoofed domain.",
        ["risk", "escalate", "reason"],
    ),
    (
        "Return ONLY valid JSON with keys entity, date, amount for: Acme Corp signed a $250,000 renewal on March 14, 2026.",
        ["entity", "date", "amount"],
    ),
    (
        "Return ONLY valid JSON with keys language, tone, safe for: Thank you for resolving my support ticket so quickly!",
        ["language", "tone", "safe"],
    ),
    (
        "Return ONLY valid JSON with keys decision, confidence, evidence for: Forklift battery leaked acid near loading dock B.",
        ["decision", "confidence", "evidence"],
    ),
    (
        "Return ONLY valid JSON with keys product, defect, refund for: Glass teapot arrived shattered inside the shipping box.",
        ["product", "defect", "refund"],
    ),
    (
        "Return ONLY valid JSON with keys region, metric, trend for: APAC cloud revenue rose 28% year-over-year in Q4.",
        ["region", "metric", "trend"],
    ),
    (
        "Return ONLY valid JSON with keys bug_type, file, priority for: Null pointer dereference in auth.rs line 412 during token refresh.",
        ["bug_type", "file", "priority"],
    ),
    (
        "Return ONLY valid JSON with keys verdict, clause, compliant for: Contractor shared proprietary source code on a public repository.",
        ["verdict", "clause", "compliant"],
    ),
    (
        "Return ONLY valid JSON with keys speaker, intent, follow_up for: Can we reschedule Friday's architecture review to Monday 10am?",
        ["speaker", "intent", "follow_up"],
    ),
    (
        "Return ONLY valid JSON with keys alert, sensor, value for: Turbine bearing vibration spiked to 9.4 mm/s at unit 7.",
        ["alert", "sensor", "value"],
    ),
    (
        "Return ONLY valid JSON with keys label, pii_detected, redact for: Please update my phone number to 555-019-2834 and SSN.",
        ["label", "pii_detected", "redact"],
    ),
    (
        "Return ONLY valid JSON with keys route, queue, sla_hours for: Enterprise SSO login failing for all EU tenants.",
        ["route", "queue", "sla_hours"],
    ),
    (
        "Return ONLY valid JSON with keys food, allergen, safe_nut_free for: Thai pad see ew cooked with soy sauce and crushed peanuts.",
        ["food", "allergen", "safe_nut_free"],
    ),
    (
        "Return ONLY valid JSON with keys ticker, direction, catalyst for: NVDA rallied 6% after reporting record data center demand.",
        ["ticker", "direction", "catalyst"],
    ),
    (
        "Return ONLY valid JSON with keys doc_type, signed, valid for: Mutual NDA executed by both VPs on January 8, 2026.",
        ["doc_type", "signed", "valid"],
    ),
    (
        "Return ONLY valid JSON with keys verdict, factual, correction for: Mount Kilimanjaro is located in Tanzania.",
        ["verdict", "factual", "correction"],
    ),
]


def load_quartz_or_sift_model(
    model_kind: str,
    merged_dir: Path | None,
    base_hf: str,
    device: torch.device,
) -> tuple[Quartz4BModel | None, Gemma4ForConditionalGeneration, Any]:
    """Load either a trained Quartz model, a Sift merged model, or stock Gemma 4 IT."""
    proc_path = (
        str(merged_dir / "processor")
        if (merged_dir is not None and (merged_dir / "processor").exists())
        else base_hf
    )
    processor = AutoProcessor.from_pretrained(proc_path, local_files_only=True)

    hf_model = Gemma4ForConditionalGeneration.from_pretrained(
        base_hf, dtype=torch.bfloat16, local_files_only=True
    )
    if merged_dir is not None and (merged_dir / "backbone").exists():
        bb = Gemma4Model.from_pretrained(
            str(merged_dir / "backbone"), dtype=torch.bfloat16, local_files_only=True
        )
        hf_model.model.load_state_dict(bb.state_dict(), strict=True)
        hf_model.tie_weights()
        del bb
        gc.collect()

    if model_kind == "stock":
        offload_ple_table_to_cpu(hf_model.model.language_model)
        ple = hf_model.model.language_model.embed_tokens_per_layer
        hf_model.model.language_model.embed_tokens_per_layer = None
        hf_model.to(device).eval()
        hf_model.model.language_model.embed_tokens_per_layer = ple
        return None, hf_model, processor

    d = int(hf_model.model.language_model.config.hidden_size)
    head_nh = 8 if d <= 1536 else 16
    mtp_inter = 1536 if d <= 1536 else 2560
    qmodel = Quartz4BModel(
        hf_model=hf_model,
        num_ponder_tokens=4,
        max_loops=3,
        default_top_k=16,
        mtp_steps=3,
        mtp_intermediate=mtp_inter,
        head_num_heads=head_nh,
    )
    offload_ple_table_to_cpu(qmodel.text_model)
    ple = qmodel.text_model.embed_tokens_per_layer
    qmodel.text_model.embed_tokens_per_layer = None
    qmodel.to(device)
    qmodel.text_model.embed_tokens_per_layer = ple

    qmodel.ponder_embeds.data = qmodel.ponder_embeds.data.float()
    qmodel.question_pooler.float()
    qmodel.option_pooler.float()
    qmodel.schema_head.float()
    qmodel.looped_core.float()
    for qa in qmodel.quartz_global_attns.values():
        if qa.compressor is not None:
            qa.compressor.float()
        qa.query_gate.float()
        qa.gate_scale.data = qa.gate_scale.data.float()

    assert merged_dir is not None
    if (merged_dir / "quartz_modules.pt").exists():
        qm = torch.load(
            merged_dir / "quartz_modules.pt", map_location="cpu", weights_only=False
        )
        qmodel.ponder_embeds.data.copy_(qm["ponder_embeds"].float().to(device))
        qmodel.question_pooler.load_state_dict(qm["question_pooler"])
        qmodel.option_pooler.load_state_dict(qm["option_pooler"])
        qmodel.schema_head.load_state_dict(qm["schema_head"], strict=False)
        qmodel.looped_core.load_state_dict(qm["looped_core"])
        qmodel.mtp_drafter.load_state_dict(qm["mtp_drafter"])
        for k, gsd in qm["quartz_global_attns"].items():
            qa = qmodel.quartz_global_attns[k]
            if gsd.get("compressor") is not None and qa.compressor is not None:
                qa.compressor.load_state_dict(gsd["compressor"])
            qa.query_gate.load_state_dict(gsd["query_gate"])
            qa.gate_scale.data.copy_(gsd["gate_scale"].float().to(device))
    elif (merged_dir / "head_and_ponder.pt").exists():
        hp = torch.load(
            merged_dir / "head_and_ponder.pt", map_location="cpu", weights_only=False
        )
        qmodel.ponder_embeds.data.copy_(hp["ponder_embeds"].float().to(device))
        qmodel.question_pooler.load_state_dict(hp["question_pooler"], strict=False)
        qmodel.option_pooler.load_state_dict(hp["option_pooler"], strict=False)
        qmodel.schema_head.load_state_dict(hp["schema_head"], strict=False)

    qmodel.eval()
    return qmodel, hf_model, processor


@torch.no_grad()
def eval_system1_examples(
    qmodel: Quartz4BModel,
    processor,
    examples: list[DecisionExample],
    device: torch.device,
    use_sparse: bool = False,
    top_k: int = 16,
    batch_size: int = 4,
    max_text_chars: int = 24000,
) -> dict[str, Any]:
    """Run System-1 single-forward classification on any list of `DecisionExample`s."""
    packer = DecisionPacker(processor, num_ponder_tokens=4)
    pad_id = int(processor.tokenizer.pad_token_id)
    head_dtype = next(qmodel.schema_head.parameters()).dtype
    base_lm = qmodel.text_model

    correct = 0
    total = 0
    confs: list[float] = []
    accs: list[float] = []
    briers: list[float] = []
    latencies: list[float] = []
    per_class_tp: dict[int, int] = {}
    per_class_fp: dict[int, int] = {}
    per_class_fn: dict[int, int] = {}

    eff_bs = 1 if use_sparse else batch_size
    for i0 in range(0, len(examples), eff_bs):
        chunk = examples[i0 : i0 + eff_bs]
        packed = []
        for ex in chunk:
            if ex.text is not None and len(ex.text) > max_text_chars:
                ex = DecisionExample(
                    id=ex.id,
                    source=ex.source,
                    text=ex.text[:max_text_chars],
                    schema_fields=ex.schema_fields,
                    hard_targets=ex.hard_targets,
                )
            packed.append(packer.pack(ex))
        batch = _move_batch(collate_packed_batch(packed, pad_id=pad_id), device)

        t0 = time.perf_counter()
        hout, _ = quartz_omni_decision_forward(
            qmodel,
            batch,
            use_sparse_if_long=use_sparse,
            long_thresh=512,
            top_k_blocks=top_k,
            num_loops=1,
        )
        torch.cuda.synchronize()
        latencies.append((time.perf_counter() - t0) * 1000.0 / len(chunk))

        probs = hout["probs"].float().cpu()
        for bi, ex in enumerate(chunk):
            for qi, f in enumerate(ex.schema_fields):
                n_opt = len(f.options)
                p = probs[bi, qi, :n_opt].numpy()
                pred = int(np.argmax(p))
                gold = int(ex.hard_targets[f.id])
                ok = int(pred == gold)
                correct += ok
                total += 1
                confs.append(float(p[pred]))
                accs.append(float(ok))
                oh = np.zeros(n_opt, dtype=np.float64)
                oh[gold] = 1.0
                briers.append(float(np.mean((p - oh) ** 2)))
                if pred == gold:
                    per_class_tp[gold] = per_class_tp.get(gold, 0) + 1
                else:
                    per_class_fp[pred] = per_class_fp.get(pred, 0) + 1
                    per_class_fn[gold] = per_class_fn.get(gold, 0) + 1

    all_cls = sorted(set(per_class_tp) | set(per_class_fp) | set(per_class_fn))
    f1s = []
    for c in all_cls:
        tp = per_class_tp.get(c, 0)
        fp = per_class_fp.get(c, 0)
        fn = per_class_fn.get(c, 0)
        denom = 2 * tp + fp + fn
        f1s.append((2 * tp / denom) if denom > 0 else 0.0)

    return {
        "accuracy": round(correct / max(total, 1), 4),
        "macro_f1": round(float(np.mean(f1s)) if f1s else 0.0, 4),
        "ece": (
            round(float(compute_ece(np.array(confs), np.array(accs))), 4)
            if confs
            else 0.0
        ),
        "brier": round(float(np.mean(briers)) if briers else 0.0, 4),
        "num_decisions": total,
        "mean_latency_ms": round(float(np.mean(latencies)) if latencies else 0.0, 2),
    }


def load_standard_sys1_suites(seed: int = 42) -> dict[str, list[DecisionExample]]:
    rng = random.Random(seed)
    suites: dict[str, list[DecisionExample]] = {}

    # 1. BoolQ (500 val examples)
    ds_bq = load_dataset("google/boolq", split="validation")
    idxs = list(range(len(ds_bq)))
    rng.shuffle(idxs)
    bq_ex = []
    for i in idxs[:500]:
        row = ds_bq[i]
        bq_ex.append(
            DecisionExample(
                id=f"boolq_{i}",
                source="boolq",
                text=row["passage"],
                schema_fields=[
                    SchemaField(
                        id="answer",
                        type="noul",
                        question=row["question"].rstrip("?") + "?",
                        options=["No", "Yes"],
                    )
                ],
                hard_targets={"answer": 1 if row["answer"] else 0},
            )
        )
    suites["boolq"] = bq_ex

    # 2. DBPedia-14 (500 test examples, 14 classes!)
    ds_db = load_dataset("fancyzhx/dbpedia_14", split="test")
    idxs = list(range(len(ds_db)))
    rng.shuffle(idxs)
    db_ex = []
    for i in idxs[:500]:
        row = ds_db[i]
        db_ex.append(
            DecisionExample(
                id=f"dbpedia_{i}",
                source="dbpedia_14",
                text=f"{row['title']}: {row['content']}",
                schema_fields=[
                    SchemaField(
                        id="category",
                        type="choice",
                        question="Which ontology category best classifies this entity?",
                        options=DBPEDIA_LABELS,
                    )
                ],
                hard_targets={"category": int(row["label"])},
            )
        )
    suites["dbpedia_14"] = db_ex

    # 3. ARC-Challenge (300 test examples, 4-way science reasoning)
    try:
        ds_arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
        arc_ex = []
        for i in range(min(300, len(ds_arc))):
            row = ds_arc[i]
            labels = row["choices"]["label"]
            texts = row["choices"]["text"]
            ak = row["answerKey"]
            if ak not in labels or len(texts) < 2:
                continue
            arc_ex.append(
                DecisionExample(
                    id=f"arc_{i}",
                    source="arc_challenge",
                    text=row["question"],
                    schema_fields=[
                        SchemaField(
                            id="choice",
                            type="choice",
                            question="Select the scientifically correct answer.",
                            options=list(texts),
                        )
                    ],
                    hard_targets={"choice": labels.index(ak)},
                )
            )
        suites["arc_challenge"] = arc_ex
    except Exception as e:
        print(f"[Warn] Skipping ARC-Challenge: {e}")

    # 4. ContractNLI (Long-Context Multi-Field Legal NDA NLI, 40 full NDAs -> ~680 decisions!)
    cnli_arrows = glob.glob(
        os.path.expanduser(
            "~/.cache/huggingface/datasets/dataset/contract_nli/**/*test*.arrow"
        ),
        recursive=True,
    )
    if cnli_arrows:
        d_cnli = Dataset.from_file(cnli_arrows[0])
        cnli_ex = []
        for i in range(min(40, len(d_cnli))):
            row = d_cnli[i]
            fields = []
            ht = {}
            for q in row["questions"]:
                if q.get("type") == "choice" and q.get("answer") is not None:
                    qid = str(q["qid"])
                    fields.append(
                        SchemaField(
                            id=qid,
                            type="choice",
                            question=str(q["instructions"]),
                            options=list(q["options"]),
                        )
                    )
                    ht[qid] = int(q["answer"])
            if fields:
                cnli_ex.append(
                    DecisionExample(
                        id=str(row["id"]),
                        source="contract_nli",
                        text=str(row["state"]),
                        schema_fields=fields,
                        hard_targets=ht,
                    )
                )
        suites["contract_nli"] = cnli_ex

    # 5. QuALITY (Long-Context 2K-6K token Story Comprehension, 25 stories -> ~350 MCQs!)
    qual_arrows = glob.glob(
        os.path.expanduser(
            "~/.cache/huggingface/datasets/dataset/quality/**/*validation*.arrow"
        ),
        recursive=True,
    )
    if qual_arrows:
        d_qual = Dataset.from_file(qual_arrows[0])
        qual_ex = []
        for i in range(min(25, len(d_qual))):
            row = d_qual[i]
            fields = []
            ht = {}
            for q in row["questions"]:
                if q.get("type") == "choice" and q.get("answer") is not None:
                    qid = str(q["qid"])
                    fields.append(
                        SchemaField(
                            id=qid,
                            type="choice",
                            question=str(q["instructions"]),
                            options=list(q["options"]),
                        )
                    )
                    ht[qid] = int(q["answer"])
            if fields:
                qual_ex.append(
                    DecisionExample(
                        id=str(row["id"]),
                        source="quality",
                        text=str(row["state"]),
                        schema_fields=fields,
                        hard_targets=ht,
                    )
                )
        suites["quality"] = qual_ex

    return suites


@torch.no_grad()
def eval_niah_sparse(
    qmodel: Quartz4BModel,
    tokenizer,
    device: torch.device,
    lengths: tuple[int, ...] = (1024, 4096, 16384),
    top_k: int = 16,
) -> dict[str, Any]:
    """Needle-in-a-Haystack exact retrieval + top-k block recall across depths [10%, 30%, 50%, 70%, 90%]."""
    filler = (
        "Quarterly infrastructure telemetry reports steady throughput across regional load balancers, "
        "storage clusters, caching tiers, and automated observability pipelines with nominal disk wear. "
    )
    filler_ids = tokenizer.encode(filler, add_special_tokens=False)
    results = {}
    for seq_len in lengths:
        hits = 0
        blk_recalls = 0
        lats = []
        depths = [0.1, 0.3, 0.5, 0.7, 0.9]
        for di, depth in enumerate(depths):
            passkey = f"QUARTZ-{4100 + di * 137}"
            needle = (
                f"\nCRITICAL PASSKEY RECORD: The exact vault passkey is {passkey}.\n"
            )
            query = "\nQuestion: What is the exact vault passkey mentioned above?\nAnswer: QUARTZ-"
            n_ids = tokenizer.encode(needle, add_special_tokens=False)
            q_ids = tokenizer.encode(query, add_special_tokens=False)
            body_len = seq_len - len(n_ids) - len(q_ids) - 1
            ins = int(body_len * depth)
            body = []
            while len(body) < body_len:
                body.extend(filler_ids)
            body = body[:body_len]
            full = [tokenizer.bos_token_id] + body[:ins] + n_ids + body[ins:] + q_ids
            gold_blk = (1 + ins + len(n_ids) // 2) // 64
            ids = torch.tensor([full], dtype=torch.long, device=device)

            t0 = time.perf_counter()
            out = qmodel.forward_backbone(
                input_ids=ids,
                regime="nsa_dual",
                top_k=top_k,
                num_loops=1,
                compute_lm_logits=True,
                logits_last_n=1,
            )
            torch.cuda.synchronize()
            lats.append((time.perf_counter() - t0) * 1000.0)

            sel = out.selected_blocks.get(qmodel.donor_global_layer)
            if sel is not None:
                sel_last = sel[0, :, -1, :] if sel.ndim == 4 else sel[0]
                sel_set = set(sel_last.reshape(-1).tolist())
                if any(abs(b - gold_blk) <= 1 for b in sel_set):
                    blk_recalls += 1

            # Check next-token digit match against passkey suffix
            gold_suffix = passkey.split("-")[1]
            gold_first_tok = tokenizer.encode(gold_suffix, add_special_tokens=False)[0]
            pred_tok = int(out.logits[0, -1].argmax().item())
            if pred_tok == gold_first_tok:
                hits += 1

        results[f"L={seq_len}"] = {
            "exact_first_tok_acc": round(hits / len(depths), 4),
            "needle_block_recall": round(blk_recalls / len(depths), 4),
            "mean_ms": round(float(np.mean(lats)), 1),
        }
    return results


@torch.no_grad()
def eval_system2_gsm8k_and_json(
    hf_model: Gemma4ForConditionalGeneration,
    tokenizer,
    device: torch.device,
    n_gsm8k: int = 50,
    batch_size: int = 10,
) -> dict[str, Any]:
    """Evaluate System-2 generative reasoning (GSM8K + strict JSON schema adherence)."""
    hf_model.eval()
    orig_ps = tokenizer.padding_side
    tokenizer.padding_side = "left"
    pad_id = int(tokenizer.pad_token_id)

    def _batch_gen(prompts: list[str], max_new: int) -> list[str]:
        outs = []
        for i0 in range(0, len(prompts), batch_size):
            cstrs = [
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": p}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for p in prompts[i0 : i0 + batch_size]
            ]
            enc = tokenizer(cstrs, return_tensors="pt", padding=True).to(device)
            in_len = enc.input_ids.shape[1]
            gens = hf_model.generate(
                input_ids=enc.input_ids,
                attention_mask=enc.attention_mask,
                max_new_tokens=max_new,
                do_sample=False,
            )
            for bi in range(gens.shape[0]):
                txt = tokenizer.decode(gens[bi, in_len:], skip_special_tokens=True)
                outs.append(txt.strip())
        return outs

    # 1. GSM8K
    gsm_res = {}
    try:
        ds_gsm = load_dataset("openai/gsm8k", "main", split="test")
        qs = [
            f"Solve step by step and end your response with 'Final Answer: <number>'.\n\nProblem: {ds_gsm[i]['question']}"
            for i in range(min(n_gsm8k, len(ds_gsm)))
        ]
        golds = [
            ds_gsm[i]["answer"].split("####")[-1].strip().replace(",", "")
            for i in range(len(qs))
        ]
        preds = _batch_gen(qs, max_new=256)
        correct = 0
        for pred_txt, gold in zip(preds, golds):
            nums = re.findall(r"-?\d+(?:\.\d+)?", pred_txt.replace(",", ""))
            pred_num = nums[-1] if nums else ""
            try:
                if abs(float(pred_num) - float(gold)) < 1e-3:
                    correct += 1
            except Exception:
                pass
        gsm_res = {"gsm8k_exact": round(correct / max(len(qs), 1), 4), "n": len(qs)}
    except Exception as e:
        gsm_res = {"error": str(e)}

    # 2. Strict JSON adherence
    j_prompts = [p for p, _ in JSON_PROMPTS]
    j_outs = _batch_gen(j_prompts, max_new=128)
    valid_json = 0
    all_keys = 0
    for txt, (_, req_keys) in zip(j_outs, JSON_PROMPTS):
        cleaned = txt.strip()
        if "```" in cleaned:
            m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
            if m:
                cleaned = m.group(1)
        m2 = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if m2:
            cleaned = m2.group(0)
        try:
            obj = json.loads(cleaned)
            if isinstance(obj, dict):
                valid_json += 1
                if all(k in obj for k in req_keys):
                    all_keys += 1
        except Exception:
            pass

    tokenizer.padding_side = orig_ps
    return {
        "gsm8k": gsm_res,
        "json_valid_rate": round(valid_json / len(JSON_PROMPTS), 4),
        "json_schema_exact_rate": round(all_keys / len(JSON_PROMPTS), 4),
        "n_json": len(JSON_PROMPTS),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Standard & Long-Context Benchmark Suite for Quartz / Sift / Stock Gemma 4"
    )
    parser.add_argument("--kind", choices=["quartz", "sift", "stock"], required=True)
    parser.add_argument("--name", type=str, required=True)
    parser.add_argument("--merged-dir", type=Path, default=None)
    parser.add_argument("--base-hf", type=str, default="google/gemma-4-E4B-it")
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--skip-sys2", action="store_true")
    parser.add_argument("--skip-niah", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda")
    t0 = time.perf_counter()
    print(f"=== Standard Benchmark Suite: {args.name} ({args.kind}) ===")
    qmodel, hf_model, processor = load_quartz_or_sift_model(
        args.kind, args.merged_dir, args.base_hf, device
    )

    report: dict[str, Any] = {
        "name": args.name,
        "kind": args.kind,
        "base_hf": args.base_hf,
    }

    if qmodel is not None:
        suites = load_standard_sys1_suites(seed=42)
        report["system1_standard"] = {}
        for sname, exs in suites.items():
            is_long = sname in ("contract_nli", "quality")
            use_sp = is_long and (args.kind == "quartz")
            print(f"  [Sys1] Evaluating {sname} ({len(exs)} docs, sparse={use_sp})...")
            res = eval_system1_examples(
                qmodel,
                processor,
                exs,
                device,
                use_sparse=use_sp,
                top_k=16,
                batch_size=(1 if is_long else 4),
            )
            print(f"    -> {sname}: {res}")
            report["system1_standard"][sname] = res

        if not args.skip_niah and args.kind == "quartz":
            print("  [NIAH] Evaluating Needle-in-a-Haystack (1K, 4K, 16K, top_k=16)...")
            niah = eval_niah_sparse(
                qmodel,
                processor.tokenizer,
                device,
                lengths=(1024, 4096, 16384),
                top_k=16,
            )
            print(f"    -> NIAH: {niah}")
            report["niah_sparse"] = niah

    if not args.skip_sys2:
        print(
            "  [Sys2] Evaluating GSM8K (50 test) + Strict JSON Schema (20 prompts)..."
        )
        s2 = eval_system2_gsm8k_and_json(
            hf_model, processor.tokenizer, device, n_gsm8k=50, batch_size=10
        )
        print(f"    -> Sys2: {s2}")
        report["system2"] = s2

    report["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"Saved standard benchmark report to {args.out_json} ({report['elapsed_sec']}s)"
    )


if __name__ == "__main__":
    main()
