#!/usr/bin/env python3
"""
End-to-End Smoke Test for `quartz serve`:
  1. Launches `./rust/target/release/quartz serve` on a local port using `sift-e2b-v4-int8.safetensors` (AVX-512).
  2. Verifies `/health`, `/v1/models`, `POST /v1/contexts`, `POST /v1/decide` (using `context_id` + `max_loops=2`),
     and drop-in OpenAI/LiteLLM `POST /v1/decisions`.
  3. Asserts `lm_head_faulted == False` on every System-1 call.
"""

from __future__ import annotations

import json
import subprocess
import time
import urllib.request
from pathlib import Path


def req_json(url: str, payload: dict | None = None) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    bin_path = root / "rust/target/release/quartz"
    model_path = Path(
        "../sift/artifacts/sift-e2b-v4-int8.safetensors"
    )
    port = 18089
    base = f"http://127.0.0.1:{port}"

    proc = subprocess.Popen(
        [
            str(bin_path),
            "serve",
            "--model",
            str(model_path),
            "--bind",
            f"127.0.0.1:{port}",
            "--backend",
            "avx512",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        # Wait for server ready
        for _ in range(40):
            try:
                h = req_json(f"{base}/health")
                if h.get("status") == "ok":
                    break
            except Exception:
                time.sleep(0.25)
        else:
            raise RuntimeError("quartz serve did not become ready in time")

        models = req_json(f"{base}/v1/models")
        assert models["data"][0]["capabilities"]["dual_head"] is True

        # 1. Create persistent ContextHandle via /v1/contexts
        ctx = req_json(
            f"{base}/v1/contexts",
            {
                "text": "Customer ticket #8812: The laptop arrived with a cracked screen and bent aluminum chassis. Customer requests immediate replacement."
            },
        )
        cid = ctx["context_id"]
        assert ctx["num_blocks"] >= 1

        # 2. Query /v1/decide against persistent ContextHandle (max_loops=2)
        dec = req_json(
            f"{base}/v1/decide",
            {
                "context_id": cid,
                "max_loops": 2,
                "schema": [
                    {
                        "id": "damaged",
                        "type": "noul",
                        "question": "Is physical damage reported?",
                        "options": ["no", "yes"],
                    },
                    {
                        "id": "queue",
                        "type": "choice",
                        "question": "Routing queue?",
                        "options": ["billing", "returns", "tech_support"],
                    },
                ],
            },
        )
        assert dec["lm_head_faulted"] is False
        assert dec["prefix_cache_hit"] is True

        # 3. Drop-in OpenAI/LiteLLM /v1/decisions
        odec = req_json(
            f"{base}/v1/decisions",
            {
                "input": "Thank you so much, my replacement arrived in perfect condition and works great!",
                "questions": [
                    {
                        "type": "predicate",
                        "name": "is_damaged",
                        "instructions": "Is physical damage reported?",
                    },
                    {
                        "type": "choice",
                        "name": "sentiment",
                        "choices": ["negative", "neutral", "positive"],
                    },
                ],
            },
        )
        assert odec["lm_head_faulted"] is False
        assert odec["decisions"]["is_damaged"]["decision"] == "no"
        assert odec["decisions"]["sentiment"]["decision"] == "positive"

        print(
            json.dumps(
                {
                    "status": "PASS",
                    "health_endpoints": h["endpoints"],
                    "context_created": ctx,
                    "context_decide_ms": round(dec["latency_ms"], 2),
                    "context_decide_selected_blocks": dec["selected_block_ids"],
                    "context_decide_lm_head_faulted": dec["lm_head_faulted"],
                    "openai_decisions_ms": round(odec["latency_ms"], 2),
                    "openai_decisions_result": {
                        k: v["decision"] for k, v in odec["decisions"].items()
                    },
                },
                indent=2,
            )
        )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
