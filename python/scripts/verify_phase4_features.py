#!/usr/bin/env python3
"""Live end-to-end verification of Quartz Phase-4 Engine Features:
1. OpenAI Structured Outputs (`response_format: json_object` & `json_schema` with automatic repair)
2. Incremental Streaming Video into persistent `ContextHandle` (`POST /v1/contexts/{id}/append` + `/v1/decide`)
3. Continuous-Batch HTTP endpoint (`POST /v1/chat/completions/batch`, `B = 4`)
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

QUARTZ_ROOT = Path(__file__).resolve().parents[2]


def http_json(
    url: str, payload: dict[str, Any] | None = None, method: str | None = None
) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    eff_method = method or ("POST" if payload is not None else "GET")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method=eff_method,
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_health(base: str, timeout_s: float = 90.0) -> dict[str, Any]:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            return http_json(f"{base}/health", None, "GET")
        except Exception:
            time.sleep(0.4)
    raise RuntimeError(f"Server at {base} did not become healthy in {timeout_s}s")


def main() -> None:
    model_path = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else (QUARTZ_ROOT / "artifacts" / "quartz-4b-v8-nvfp4.safetensors")
    )
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 8797
    base = f"http://127.0.0.1:{port}"
    bin_path = QUARTZ_ROOT / "rust" / "target" / "release" / "quartz"

    proc = subprocess.Popen(
        [
            str(bin_path),
            "serve",
            "--model",
            str(model_path),
            "--bind",
            f"127.0.0.1:{port}",
            "--backend",
            "cuda",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        health = wait_health(base)
        print(
            f"=== Live Phase-4 Verification on {model_path.name} ({health.get('backend')}/{health.get('quant_mode')}) ==="
        )

        # 1. OpenAI Structured Outputs (`json_object` + 4 `json_schema` specs)
        schema_tests = [
            {
                "name": "json_object_basic",
                "prompt": "Return a JSON object with keys 'language' (string) and 'year' (integer) for Rust.",
                "response_format": {"type": "json_object"},
                "check": lambda obj: isinstance(obj, dict)
                and "language" in obj
                and "year" in obj,
            },
            {
                "name": "schema_incident_triage",
                "prompt": "Triage alert: 'Primary database replication lag reached 45s in us-east-1; read replicas serving stale data.'",
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "incident_triage",
                        "strict": True,
                        "schema": {
                            "type": "object",
                            "properties": {
                                "severity": {
                                    "type": "string",
                                    "enum": ["sev1", "sev2", "sev3"],
                                },
                                "region": {"type": "string"},
                                "requires_page": {"type": "boolean"},
                                "affected_components": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                },
                            },
                            "required": [
                                "severity",
                                "region",
                                "requires_page",
                                "affected_components",
                            ],
                            "additionalProperties": False,
                        },
                    },
                },
                "check": lambda o: (
                    o.get("severity") in ("sev1", "sev2", "sev3")
                    and isinstance(o.get("region"), str)
                    and isinstance(o.get("requires_page"), bool)
                    and isinstance(o.get("affected_components"), list)
                    and set(o.keys())
                    == {"severity", "region", "requires_page", "affected_components"}
                ),
            },
            {
                "name": "schema_math_nested",
                "prompt": "Compute 17 * 24 and classify whether the result is even.",
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "math_result",
                        "strict": True,
                        "schema": {
                            "type": "object",
                            "properties": {
                                "answer": {"type": "integer"},
                                "meta": {
                                    "type": "object",
                                    "properties": {
                                        "is_even": {"type": "boolean"},
                                        "operation": {
                                            "type": "string",
                                            "enum": ["add", "multiply"],
                                        },
                                    },
                                    "required": ["is_even", "operation"],
                                    "additionalProperties": False,
                                },
                            },
                            "required": ["answer", "meta"],
                            "additionalProperties": False,
                        },
                    },
                },
                "check": lambda o: (
                    o.get("answer") == 408
                    and isinstance(o.get("meta"), dict)
                    and o["meta"].get("is_even") is True
                    and o["meta"].get("operation") == "multiply"
                ),
            },
            {
                "name": "schema_entity_extract",
                "prompt": "Extract entities from: 'Alice Chen deployed Quartz v8 in Seattle on 2026-12-07.'",
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "entities",
                        "strict": True,
                        "schema": {
                            "type": "object",
                            "properties": {
                                "person": {"type": "string"},
                                "location": {"type": "string"},
                                "date": {"type": "string"},
                            },
                            "required": ["person", "location", "date"],
                            "additionalProperties": False,
                        },
                    },
                },
                "check": lambda o: all(
                    isinstance(o.get(k), str) and len(o[k]) > 0
                    for k in ("person", "location", "date")
                ),
            },
        ]

        schema_results = []
        for tc in schema_tests:
            t0 = time.perf_counter()
            res = http_json(
                f"{base}/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": tc["prompt"]}],
                    "max_tokens": 128,
                    "response_format": tc["response_format"],
                },
            )
            ms = (time.perf_counter() - t0) * 1000.0
            txt = res["choices"][0]["message"]["content"]
            try:
                parsed = json.loads(txt)
                ok = bool(tc["check"](parsed))
            except Exception as e:
                parsed = {"_parse_error": str(e), "_raw": txt[:300]}
                ok = False
            schema_results.append(
                {"name": tc["name"], "valid": ok, "ms": round(ms, 1), "output": parsed}
            )
            print(
                f"  [json_schema] {tc['name']:24s} valid={ok} ms={ms:.1f} out={json.dumps(parsed)}",
                flush=True,
            )

        # 2. Incremental Streaming Video into persistent ContextHandle
        img_dir = QUARTZ_ROOT / "data" / "quartz_v8_box" / "images"
        sample_frames = sorted(img_dir.rglob("*.jpg"))[:4]
        if len(sample_frames) < 4:
            sample_frames = sorted(img_dir.rglob("*.png"))[:4]
        assert len(sample_frames) >= 4, f"Need >=4 sample images in {img_dir}"

        t0 = time.perf_counter()
        ctx_r = http_json(
            f"{base}/v1/contexts", {"text": "Live security camera stream:"}
        )
        cid = ctx_r["context_id"]
        append_ms = []
        for fi, fp in enumerate(sample_frames):
            ta = time.perf_counter()
            ar = http_json(
                f"{base}/v1/contexts/{cid}/append",
                {
                    "video_frames": [str(fp)],
                    "video_fps": 1.0,
                    "video_token_budget": 70,
                },
            )
            append_ms.append(round((time.perf_counter() - ta) * 1000.0, 1))
        td = time.perf_counter()
        dec = http_json(
            f"{base}/v1/decide",
            {
                "context_id": cid,
                "schema": [
                    {
                        "id": "scene",
                        "type": "categorical",
                        "question": "Does this video stream contain real-world visual frames?",
                        "options": ["Yes, visual frames are present", "No, text only"],
                    }
                ],
            },
        )
        decide_ms = round((time.perf_counter() - td) * 1000.0, 1)
        http_json(f"{base}/v1/contexts/{cid}", None, "DELETE")
        scene_dec = dec["decisions"].get("scene") or (
            next(iter(dec["decisions"].values())) if dec["decisions"] else {}
        )
        stream_out = {
            "frames_appended": len(sample_frames),
            "final_total_tokens": ar.get("total_tokens"),
            "final_num_blocks": ar.get("num_blocks"),
            "per_frame_append_ms": append_ms,
            "stream_fps": round(1000.0 / (sum(append_ms) / len(append_ms)), 1),
            "decide_ms": decide_ms,
            "decision": scene_dec.get("best_option"),
            "confidence": round(float(scene_dec.get("confidence", 0.0)), 4),
        }
        print(f"  [stream_video] {json.dumps(stream_out)}")

        # 3. HTTP Continuous-Batch Endpoint (`POST /v1/chat/completions/batch`, B=4)
        tb = time.perf_counter()
        batch_res = http_json(
            f"{base}/v1/chat/completions/batch",
            {
                "prompts": [
                    "What is the capital of France? Answer in one sentence.",
                    "What is 12 * 12? Answer in one sentence.",
                    "Name the planet closest to the Sun in one sentence.",
                    "Define latency in one concise sentence.",
                ],
                "max_tokens": 32,
            },
        )
        batch_out = {
            "batch_size": batch_res["batch_size"],
            "total_generated_tokens": batch_res["total_generated_tokens"],
            "aggregate_decode_tok_s": round(batch_res["aggregate_decode_tok_s"], 1),
            "http_ms": round((time.perf_counter() - tb) * 1000.0, 1),
            "outputs_preview": [o[:60] for o in batch_res["outputs"]],
        }
        print(f"  [http_batch] {json.dumps(batch_out)}")

        out_path = QUARTZ_ROOT / "research" / "phase4_live_verification.json"
        out_path.write_text(
            json.dumps(
                {
                    "model": model_path.name,
                    "schema_tests": schema_results,
                    "schema_pass_rate": sum(1 for r in schema_results if r["valid"])
                    / len(schema_results),
                    "streaming_video": stream_out,
                    "http_batch": batch_out,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Saved -> {out_path}")
        assert all(r["valid"] for r in schema_results), "Some json_schema tests failed!"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
