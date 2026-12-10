"""Comprehensive pytest suite for `qz` CLI (`python/src/quartz/qz.py` & `bin/qz`).

Uses an in-process `http.server.ThreadingHTTPServer` mock matching the exact
live Quartz Rust server schemas (`/health`, `/v1/models`, `/v1/contexts`,
`/v1/contexts/{id}/append`, `DELETE /v1/contexts/{id}`, `/v1/decide`,
`/v1/escalate`, `/v1/chat/completions` JSON + SSE).
"""

from __future__ import annotations

import http.server
import io
import json
import os
import shutil
import socketserver
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from quartz import qz

REPO_ROOT = Path(__file__).resolve().parents[2]
BIN_QZ = REPO_ROOT / "bin" / "qz"


# ---------------------------------------------------------------------------
# Exact-Schema Mock Quartz HTTP Server
# ---------------------------------------------------------------------------


class MockQuartzState:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.contexts: dict[str, dict[str, Any]] = {}
        self.ctx_seq = 0
        self.req_seq = 0

    def reset_log(self) -> None:
        self.requests.clear()

    def next_ctx_id(self) -> str:
        self.ctx_seq += 1
        return f"ctx_{self.ctx_seq}"

    def next_req_id(self) -> str:
        self.req_seq += 1
        return f"qdec_{self.req_seq}"


def make_mock_handler(state: MockQuartzState):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, obj: Any) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:  # noqa: N802
            state.requests.append({"method": "GET", "path": self.path, "body": None})
            if self.path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "engine": "quartz",
                        "model": "quartz-4b-v2-mock",
                        "backend": "cuda-mock",
                        "quant_mode": "q4_0",
                        "num_layers": 42,
                        "hidden_size": 2560,
                        "mtp_steps": 3,
                        "endpoints": [
                            "/health",
                            "/v1/models",
                            "/v1/contexts",
                            "/v1/contexts/{id}/append",
                            "/v1/decide",
                            "/v1/decisions",
                            "/v1/chat/completions",
                            "/v1/escalate",
                        ],
                    },
                )
                return
            if self.path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": "quartz-4b-v2-mock",
                                "object": "model",
                                "owned_by": "quartz",
                                "capabilities": {
                                    "dual_head": True,
                                    "sparse_prope_global": True,
                                    "looped_core_max_t": 3,
                                    "mtp_speculative_steps": 3,
                                    "persistent_contexts": True,
                                    "preemptive_decide": True,
                                    "modalities": ["text", "image", "audio", "video"],
                                    "question_types": [
                                        "predicate",
                                        "noul",
                                        "choice",
                                        "score",
                                        "multi_choice",
                                        "time_span",
                                        "box",
                                        "text_span",
                                    ],
                                },
                            }
                        ],
                    },
                )
                return
            self._send_json(404, {"error": f"Unknown path {self.path}"})

        def do_DELETE(self) -> None:  # noqa: N802
            state.requests.append({"method": "DELETE", "path": self.path, "body": None})
            if self.path.startswith("/v1/contexts/"):
                cid = self.path.split("/v1/contexts/", 1)[1]
                deleted = cid in state.contexts
                state.contexts.pop(cid, None)
                self._send_json(200, {"context_id": cid, "deleted": deleted})
                return
            self._send_json(404, {"error": f"Unknown DELETE {self.path}"})

        def _eval_field(
            self, field: dict[str, Any], media: dict[str, Any], ctx_text: str
        ) -> dict[str, Any]:
            ftype = field.get("type", "choice")
            question = str(field.get("question", ""))
            options = list(field.get("options") or [])
            combined_text = (media.get("text") or "") + " " + ctx_text
            low = combined_text.lower()
            qlow = question.lower()

            if ftype == "box":
                return {
                    "type": "box",
                    "present_prob": 0.94,
                    "iou_conf": 0.87,
                    "box": [0.15, 0.20, 0.75, 0.80],
                    "needs_escalation": False,
                }

            if ftype == "text_span":
                if "uncertain" in qlow or "ambiguous" in low:
                    return {
                        "type": "text_span",
                        "present_prob": 0.22,
                        "start_char": 0,
                        "end_char": 0,
                        "text": "",
                        "needs_escalation": True,
                    }
                quote = "99.95% uptime SLA"
                if "sla" not in low and combined_text.strip():
                    quote = combined_text.strip()[:32]
                return {
                    "type": "text_span",
                    "present_prob": 0.93,
                    "start_char": 12,
                    "end_char": 12 + len(quote),
                    "text": quote,
                    "needs_escalation": False,
                }

            if ftype == "time_span":
                return {
                    "type": "time_span",
                    "present_prob": 0.89,
                    "start_sec": 0.2,
                    "end_sec": 1.4,
                    "needs_escalation": False,
                }

            if ftype == "score":
                lvls = options or ["1", "2", "3", "4", "5"]
                probs = {}
                cis = {}
                for i, lv in enumerate(lvls):
                    p = 0.65 if i == len(lvls) - 2 else (0.35 / max(1, len(lvls) - 1))
                    probs[lv] = round(p, 4)
                    cis[lv] = [
                        round(max(0.0, p - 0.08), 4),
                        round(min(1.0, p + 0.08), 4),
                    ]
                best = lvls[-2] if len(lvls) >= 2 else lvls[0]
                return {
                    "type": "score",
                    "decision": best,
                    "best_option": best,
                    "expected_score": 4.15,
                    "expected_score_ci_95": [3.82, 4.48],
                    "probs": probs,
                    "credible_intervals_95": cis,
                    "confidence": 0.86,
                    "epistemic_uncertainty": 0.09,
                    "evidence_strength": 14.2,
                    "needs_escalation": False,
                }

            if ftype == "multi_choice":
                probs = {}
                cis = {}
                conf = {}
                ep = {}
                esc = {}
                for i, lbl in enumerate(options):
                    active = (lbl.lower() in low) or (i % 2 == 0 and not low.strip())
                    p = 0.88 if active else 0.14
                    probs[lbl] = p
                    cis[lbl] = [
                        max(0.0, round(p - 0.07, 4)),
                        min(1.0, round(p + 0.07, 4)),
                    ]
                    conf[lbl] = max(p, 1.0 - p)
                    ep[lbl] = 0.08
                    esc[lbl] = False
                return {
                    "type": "multi_choice",
                    "probs": probs,
                    "credible_intervals_95": cis,
                    "confidence": conf,
                    "epistemic_uncertainty": ep,
                    "needs_escalation": esc,
                }

            # Categorical (`choice` / `noul`)
            if "abstain" in low or "abstain" in qlow:
                probs = {o: round(1.0 / max(1, len(options)), 4) for o in options}
                cis = {o: [0.1, 0.9] for o in options}
                return {
                    "type": ftype,
                    "decision": "ABSTAIN",
                    "best_option": options[0] if options else "",
                    "probs": probs,
                    "credible_intervals_95": cis,
                    "confidence": 0.42,
                    "epistemic_uncertainty": 0.61,
                    "evidence_strength": 2.1,
                    "needs_escalation": True,
                }

            if set(o.lower() for o in options) == {"yes", "no"}:
                is_yes = (
                    "secret" in low
                    or "match" in low
                    or "cat" in low
                    or bool(media.get("image_path"))
                    or bool(media.get("image_base64"))
                )
                if "no_match" in low or "clean" in low:
                    is_yes = False
                if "low_conf" in low:
                    # yes with p=0.55 (below default filter --min-conf 0.7)
                    return {
                        "type": ftype,
                        "decision": "yes",
                        "best_option": "yes",
                        "probs": {"yes": 0.55, "no": 0.45},
                        "credible_intervals_95": {
                            "yes": [0.40, 0.70],
                            "no": [0.30, 0.60],
                        },
                        "confidence": 0.55,
                        "epistemic_uncertainty": 0.20,
                        "evidence_strength": 8.0,
                        "needs_escalation": False,
                    }
                winner = "yes" if is_yes else "no"
                loser = "no" if is_yes else "yes"
                return {
                    "type": ftype,
                    "decision": winner,
                    "best_option": winner,
                    "probs": {winner: 0.92, loser: 0.08},
                    "credible_intervals_95": {
                        winner: [0.85, 0.97],
                        loser: [0.03, 0.15],
                    },
                    "confidence": 0.92,
                    "epistemic_uncertainty": 0.05,
                    "evidence_strength": 18.5,
                    "needs_escalation": False,
                }

            winner = options[0] if options else "ok"
            for o in options:
                if o.lower() in low:
                    winner = o
                    break
            probs = {}
            cis = {}
            other_p = (
                round(0.12 / max(1, len(options) - 1), 4) if len(options) > 1 else 0.0
            )
            for o in options:
                p = 0.88 if o == winner else other_p
                probs[o] = p
                cis[o] = [max(0.0, round(p - 0.06, 4)), min(1.0, round(p + 0.06, 4))]
            return {
                "type": ftype,
                "decision": winner,
                "best_option": winner,
                "probs": probs,
                "credible_intervals_95": cis,
                "confidence": 0.88,
                "epistemic_uncertainty": 0.07,
                "evidence_strength": 16.0,
                "needs_escalation": False,
            }

        def _make_decision_resp(self, body: dict[str, Any]) -> dict[str, Any]:
            media = body.get("media") or {}
            cid = body.get("context_id")
            ctx_text = state.contexts.get(cid, {}).get("text", "") if cid else ""
            decisions: dict[str, Any] = {}
            any_esc = False
            for fld in body.get("schema") or []:
                out = self._eval_field(fld, media, ctx_text)
                decisions[fld["id"]] = out
                ne = out.get("needs_escalation")
                if isinstance(ne, bool) and ne:
                    any_esc = True
                elif isinstance(ne, dict) and any(ne.values()):
                    any_esc = True
            return {
                "request_id": body.get("request_id") or state.next_req_id(),
                "backend": "cuda-mock",
                "latency_ms": 6.4,
                "num_prefill_tokens": 128,
                "prefix_cache_hit": bool(cid),
                "abstain_threshold": float(body.get("abstain_threshold", 0.40)),
                "needs_escalation": any_esc,
                "loops_executed": int(body.get("max_loops", 1)),
                "selected_block_ids": [0, 1] if cid else [],
                "lm_head_faulted": False,
                "decisions": decisions,
            }

        def do_POST(self) -> None:  # noqa: N802
            body = self._read_json()
            state.requests.append({"method": "POST", "path": self.path, "body": body})

            if self.path == "/v1/contexts":
                cid = state.next_ctx_id()
                txt = body.get("text") or ""
                tokens = max(64, len(txt.split()) * 2)
                state.contexts[cid] = {"text": txt, "tokens": tokens}
                self._send_json(
                    200,
                    {
                        "context_id": cid,
                        "total_tokens": tokens,
                        "num_blocks": max(1, (tokens + 63) // 64),
                        "hot_tier_bytes": 65536,
                        "cold_tier_bytes": 262144,
                        "sliding_ring_bytes": 131072,
                        "ingest_ms": 14.2,
                    },
                )
                return

            if self.path.startswith("/v1/contexts/") and self.path.endswith("/append"):
                cid = self.path[len("/v1/contexts/") : -len("/append")]
                if cid not in state.contexts:
                    self._send_json(400, {"error": f"Unknown context_id: {cid}"})
                    return
                extra = body.get("text") or ""
                state.contexts[cid]["text"] += "\n" + extra
                state.contexts[cid]["tokens"] += max(32, len(extra.split()) * 2)
                toks = state.contexts[cid]["tokens"]
                self._send_json(
                    200,
                    {
                        "context_id": cid,
                        "total_tokens": toks,
                        "num_blocks": max(1, (toks + 63) // 64),
                        "hot_tier_bytes": 98304,
                        "cold_tier_bytes": 393216,
                        "sliding_ring_bytes": 131072,
                        "ingest_ms": 5.8,
                    },
                )
                return

            if self.path == "/v1/decide":
                self._send_json(200, self._make_decision_resp(body))
                return

            if self.path == "/v1/escalate":
                dec_req = body.get("decision") or {}
                dec_resp = self._make_decision_resp(dec_req)
                self._send_json(
                    200,
                    {
                        "decision": dec_resp,
                        "escalated": True,
                        "rationale": {
                            "text": "System-2 reviewed the ambiguous clauses and recommends manual escalation.",
                            "token_ids": [1, 2, 3, 4],
                            "prompt_tokens": 96,
                            "completion_tokens": 12,
                            "verify_steps": 4,
                            "mtp_draft_accepted": 8,
                            "lru_hit_rate": 0.91,
                            "ttft_ms": 12.0,
                            "decode_tok_s": 145.0,
                            "latency_ms": 95.0,
                        },
                    },
                )
                return

            if self.path == "/v1/chat/completions":
                msgs = body.get("messages") or []
                last_user = msgs[-1]["content"] if msgs else ""
                cid = body.get("context_id")
                reply = f"System-2 answer (ctx={cid or 'none'}): {last_user[:40]}"
                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    mid = len(reply) // 2
                    for idx, piece in enumerate([reply[:mid], reply[mid:]]):
                        chunk = {
                            "id": "chatcmpl-quartz-mock",
                            "object": "chat.completion.chunk",
                            "model": "quartz-4b-v2-mock",
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"role": "assistant", "content": piece},
                                    "finish_reason": None if idx == 0 else "stop",
                                }
                            ],
                            "quartz": {
                                "verify_steps": 6,
                                "mtp_draft_accepted": 10,
                                "lru_hit_rate": 0.88,
                                "latency_ms": 42.5,
                            },
                        }
                        self.wfile.write(
                            f"data: {json.dumps(chunk)}\n\n".encode("utf-8")
                        )
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return

                self._send_json(
                    200,
                    {
                        "id": "chatcmpl-quartz-mock",
                        "object": "chat.completion",
                        "model": "quartz-4b-v2-mock",
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": reply},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 48,
                            "completion_tokens": 16,
                            "total_tokens": 64,
                        },
                        "quartz": {
                            "verify_steps": 6,
                            "mtp_draft_accepted": 10,
                            "lru_hit_rate": 0.88,
                            "latency_ms": 42.5,
                        },
                    },
                )
                return

            self._send_json(404, {"error": f"Unknown POST {self.path}"})

    return Handler


class ReusableTCPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    allow_reuse_address = True
    daemon_threads = True


@pytest.fixture()
def mock_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("QUARTZ_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("QUARTZ_DAEMON_FILE", str(tmp_path / "cache" / "daemon.json"))
    state = MockQuartzState()
    srv = ReusableTCPServer(("127.0.0.1", 0), make_mock_handler(state))
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{port}"
    try:
        yield url, state
    finally:
        srv.shutdown()
        srv.server_close()


def run_qz(argv: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str, str]:
    rc = qz.main(argv)
    out = capsys.readouterr()
    return rc, out.out, out.err


# ---------------------------------------------------------------------------
# 1. Status & Global Flag Placement Tests
# ---------------------------------------------------------------------------


def test_status_online_and_offline(mock_server, capsys: pytest.CaptureFixture[str]):
    url, _ = mock_server

    rc, out, _ = run_qz(["--url", url, "--no-color", "status"], capsys)
    assert rc == 0
    assert "ONLINE" in out
    assert "quartz-4b-v2-mock" in out

    # Global --json flag placed AFTER subcommand works identically
    rc, out, _ = run_qz(["status", "--url", url, "--json"], capsys)
    assert rc == 0
    data = json.loads(out)
    assert data["reachable"] is True
    assert data["health"]["status"] == "ok"
    assert data["models"]["data"][0]["capabilities"]["dual_head"] is True

    # Unreachable port returns exit code 1
    rc_off, out_off, _ = run_qz(
        ["status", "--url", "http://127.0.0.1:1", "--json"], capsys
    )
    assert rc_off == 1
    assert json.loads(out_off)["reachable"] is False


# ---------------------------------------------------------------------------
# 2. Local Daemon Command Construction & State Lifecycle
# ---------------------------------------------------------------------------


def test_daemon_arg_construction_and_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
):
    daemon_file = tmp_path / "daemon.json"
    monkeypatch.setenv("QUARTZ_DAEMON_FILE", str(daemon_file))
    monkeypatch.setenv("QUARTZ_CACHE_DIR", str(tmp_path))

    cmd = qz.build_serve_command(
        model="/models/quartz-4b-v2.safetensors",
        bind="127.0.0.1:9090",
        backend="cuda",
        model_id="q4b",
        tokenizer="/models/tokenizer.json",
        threads=8,
        binary="/opt/quartz",
    )
    assert cmd == [
        "/opt/quartz",
        "--threads",
        "8",
        "serve",
        "--model",
        "/models/quartz-4b-v2.safetensors",
        "--bind",
        "127.0.0.1:9090",
        "--backend",
        "cuda",
        "--model-id",
        "q4b",
        "--tokenizer",
        "/models/tokenizer.json",
    ]
    assert qz.url_to_bind_addr("http://127.0.0.1:8123") == "127.0.0.1:8123"
    assert qz.url_to_bind_addr("http://localhost") == "localhost:8080"

    # No daemon yet
    rc, out, _ = run_qz(["daemon", "status", "--json"], capsys)
    assert rc == 1
    assert json.loads(out)["running"] is False

    # Write stale daemon PID -> stop cleans up cleanly
    qz.write_daemon_state(
        {"pid": 99999999, "url": "http://127.0.0.1:18888", "model": "/tmp/m.qmodel"}
    )
    rc, out, _ = run_qz(["daemon", "stop", "--json"], capsys)
    assert rc == 0
    assert json.loads(out)["stopped"] is False
    assert not daemon_file.exists()

    # Spawn a harmless sleeper process to test real daemon stop (SIGTERM)
    sleeper = subprocess.Popen(["sleep", "30"])
    try:
        qz.write_daemon_state(
            {
                "pid": sleeper.pid,
                "url": "http://127.0.0.1:18889",
                "model": "/tmp/m.qmodel",
            }
        )
        rc, out, _ = run_qz(["daemon", "stop", "--json"], capsys)
        assert rc == 0
        res = json.loads(out)
        assert res["stopped"] is True
        assert res["pid"] == sleeper.pid
        sleeper.wait(timeout=3)
        assert not daemon_file.exists()
    finally:
        if sleeper.poll() is None:
            sleeper.kill()


def test_daemon_start_already_running(mock_server, capsys):
    url, _ = mock_server
    rc, out, _ = run_qz(
        [
            "daemon",
            "start",
            "--model",
            "/does/not/matter.qmodel",
            "--url",
            url,
            "--json",
        ],
        capsys,
    )
    assert rc == 0
    data = json.loads(out)
    assert data["already_running"] is True
    assert data["health"]["status"] == "ok"


# ---------------------------------------------------------------------------
# 3. `qz decide` (Normal + Abstain + `--escalate` + Readout/Loops flags)
# ---------------------------------------------------------------------------


def test_decide_and_auto_escalate(mock_server, tmp_path: Path, capsys):
    url, state = mock_server
    doc = tmp_path / "ticket.txt"
    doc.write_text(
        "Customer requests returns refund for broken screen.", encoding="utf-8"
    )

    # Confident decision
    rc, out, _ = run_qz(
        [
            "--url",
            url,
            "--no-color",
            "--readout",
            "ensemble",
            "--max-loops",
            "2",
            "--abstain-threshold",
            "0.35",
            "decide",
            "Which queue?",
            str(doc),
            "-o",
            "billing,returns,tech_support",
        ],
        capsys,
    )
    assert rc == 0
    assert "DECIDED: returns" in out
    assert "95% CI" in out
    last_req = state.requests[-1]
    assert last_req["path"] == "/v1/decide"
    assert last_req["body"]["readout"] == "ensemble"
    assert last_req["body"]["max_loops"] == 2
    assert last_req["body"]["abstain_threshold"] == pytest.approx(0.35)

    # Abstain + --escalate automatically invokes /v1/escalate
    state.reset_log()
    ambig = tmp_path / "ambig.txt"
    ambig.write_text(
        "Please abstain on this ambiguous policy clause.", encoding="utf-8"
    )
    rc, out, _ = run_qz(
        [
            "decide",
            "Approve?",
            str(ambig),
            "-o",
            "approve,deny",
            "--escalate",
            "--url",
            url,
            "--no-color",
        ],
        capsys,
    )
    assert rc == 0
    assert "ABSTAIN / ESCALATE" in out
    assert "System-2 Escalation Rationale" in out
    assert [r["path"] for r in state.requests] == ["/v1/decide", "/v1/escalate"]


# ---------------------------------------------------------------------------
# 4. `qz check` Exit Codes (0=yes, 1=no, 2=abstain) & `qz filter` Pipelines
# ---------------------------------------------------------------------------


def test_check_exit_codes(mock_server, monkeypatch: pytest.MonkeyPatch, capsys):
    url, _ = mock_server

    # 0 = yes (via stdin `-`)
    monkeypatch.setattr("sys.stdin", io.StringIO("AWS_SECRET_ACCESS_KEY=abcd1234"))
    rc, out, _ = run_qz(
        ["check", "contains secret", "-", "--url", url, "--no-color"], capsys
    )
    assert rc == 0
    assert "YES" in out

    # 1 = no (quiet mode suppresses stdout)
    monkeypatch.setattr("sys.stdin", io.StringIO("totally clean readme update"))
    rc, out, _ = run_qz(["check", "contains secret", "-", "-q", "--url", url], capsys)
    assert rc == 1
    assert out == ""

    # 2 = abstain
    monkeypatch.setattr("sys.stdin", io.StringIO("please abstain here"))
    rc, out, _ = run_qz(
        ["check", "contains secret", "-", "--url", url, "--json"], capsys
    )
    assert rc == 2
    assert json.loads(out)["exit_code"] == 2


def test_filter_files_and_lines(
    mock_server, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
):
    url, _ = mock_server
    from PIL import Image

    f_match = tmp_path / "a_secret.txt"
    f_match.write_text("leaked secret token", encoding="utf-8")
    f_clean = tmp_path / "b_clean.txt"
    f_clean.write_text("clean documentation", encoding="utf-8")
    f_low = tmp_path / "c_low.txt"
    f_low.write_text("low_conf maybe", encoding="utf-8")
    f_img = tmp_path / "d_photo.png"
    Image.new("RGB", (64, 64), (20, 120, 200)).save(f_img)

    # Filter file paths (text + image mixed) with default --min-conf 0.7
    rc, out, _ = run_qz(
        [
            "filter",
            "is relevant?",
            str(f_match),
            str(f_clean),
            str(f_low),
            str(f_img),
            "--url",
            url,
        ],
        capsys,
    )
    assert rc == 0
    lines = [l for l in out.strip().splitlines() if l]
    assert lines == [str(f_match), str(f_img)]

    # Lower --min-conf to 0.5 includes f_low too
    rc, out, _ = run_qz(
        ["filter", "is relevant?", str(f_low), "--min-conf", "0.5", "--url", url],
        capsys,
    )
    assert rc == 0
    assert out.strip() == str(f_low)

    # `--lines` mode reading from stdin
    monkeypatch.setattr(
        "sys.stdin", io.StringIO("line with match\nline is clean\nsecret line\n")
    )
    rc, out, _ = run_qz(["filter", "interesting?", "--lines", "--url", url], capsys)
    assert rc == 0
    assert out.strip().splitlines() == ["line with match", "secret line"]


# ---------------------------------------------------------------------------
# 5. `qz score`, `qz tag`, `qz span` (text_span + time_span)
# ---------------------------------------------------------------------------


def test_score_tag_and_span(mock_server, tmp_path: Path, capsys):
    url, state = mock_server
    doc = tmp_path / "review.txt"
    doc.write_text(
        "Our enterprise plan offers 99.95% uptime SLA with billing and security support.",
        encoding="utf-8",
    )

    # score
    rc, out, _ = run_qz(
        [
            "score",
            "Rate quality",
            str(doc),
            "--scale",
            "1,2,3,4,5",
            "--url",
            url,
            "--no-color",
        ],
        capsys,
    )
    assert rc == 0
    assert "4.15" in out
    assert "[3.82, 4.48]" in out
    assert state.requests[-1]["body"]["schema"][0]["type"] == "score"

    # tag
    rc, out, _ = run_qz(
        [
            "tag",
            "Select topics",
            str(doc),
            "--labels",
            "billing,security,shipping",
            "--threshold",
            "0.5",
            "--url",
            url,
            "--no-color",
        ],
        capsys,
    )
    assert rc == 0
    assert "billing" in out
    assert "security" in out
    assert state.requests[-1]["body"]["schema"][0]["type"] == "multi_choice"

    # text_span (auto-detected from .txt)
    rc, out, _ = run_qz(
        ["span", "What is the SLA?", str(doc), "--url", url, "--no-color"], capsys
    )
    assert rc == 0
    assert "99.95% uptime SLA" in out
    assert "chars=[" in out
    assert state.requests[-1]["body"]["schema"][0]["type"] == "text_span"

    # time_span (auto-detected from .wav)
    wav = tmp_path / "call.wav"
    wav.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")
    rc, out, _ = run_qz(
        ["span", "When is the greeting?", str(wav), "--url", url, "--no-color"], capsys
    )
    assert rc == 0
    assert "00:00.2" in out and "00:01.4" in out
    assert state.requests[-1]["body"]["schema"][0]["type"] == "time_span"


# ---------------------------------------------------------------------------
# 6. `qz box` Image Grounding (PIL Annotation + Crop + Pixel Coords) & Video JSONL
# ---------------------------------------------------------------------------


def test_box_image_draw_and_crop(mock_server, tmp_path: Path, capsys):
    from PIL import Image

    url, state = mock_server
    src_img = tmp_path / "scene.png"
    out_img = tmp_path / "annotated.png"
    crop_img = tmp_path / "crop.png"
    Image.new("RGB", (200, 100), (30, 50, 80)).save(src_img)

    rc, out, _ = run_qz(
        [
            "box",
            str(src_img),
            "red coffee mug",
            "--out",
            str(out_img),
            "--crop",
            str(crop_img),
            "--url",
            url,
            "--json",
        ],
        capsys,
    )
    assert rc == 0
    data = json.loads(out)
    # Default image vision_token_budget is 560
    assert state.requests[-1]["body"]["media"]["vision_token_budget"] == 560
    assert data["box"] == [0.15, 0.20, 0.75, 0.80]
    assert data["pixel_box"] == [30, 20, 150, 80]
    assert data["image_size"] == [200, 100]

    # Verify annotated PNG exists, has same size, and differs from plain input (box + badge drawn!)
    assert out_img.exists()
    with Image.open(src_img) as im_orig, Image.open(out_img) as im_annot:
        assert im_annot.size == (200, 100)
        assert im_annot.tobytes() != im_orig.tobytes()

    # Verify cropped PNG matches exact pixel box dimensions (150-30=120, 80-20=60)
    assert crop_img.exists()
    with Image.open(crop_img) as im_crop:
        assert im_crop.size == (120, 60)


def test_box_video_jsonl_and_out_video(mock_server, tmp_path: Path, capsys):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("ffmpeg not available")

    url, state = mock_server
    vid_path = tmp_path / "clip.mp4"
    out_vid = tmp_path / "tracked.mp4"
    res = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=160x120:d=1.5",
            "-r",
            "4",
            str(vid_path),
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr

    rc, out, _ = run_qz(
        [
            "box",
            str(vid_path),
            "blue object",
            "--fps",
            "2",
            "--max-frames",
            "3",
            "--out-video",
            str(out_vid),
            "--url",
            url,
        ],
        capsys,
    )
    assert rc == 0
    records = [json.loads(line) for line in out.strip().splitlines() if line.strip()]
    assert len(records) == 3
    for idx, rec in enumerate(records):
        assert rec["frame"] == idx
        assert rec["pixel_box"] == [24, 24, 120, 96]
        assert rec["present_prob"] == pytest.approx(0.94)
        assert rec["iou_conf"] == pytest.approx(0.87)
    # Default video frame budget is 140
    assert state.requests[-1]["body"]["media"]["vision_token_budget"] == 140
    assert out_vid.exists() and out_vid.stat().st_size > 0


# ---------------------------------------------------------------------------
# 7. `qz analyze` Single-Pass Multi-Field Schema Parsing
# ---------------------------------------------------------------------------


def test_analyze_single_pass_schema(mock_server, tmp_path: Path, capsys):
    url, state = mock_server
    doc = tmp_path / "contract.txt"
    doc.write_text(
        "Enterprise SaaS agreement: 99.95% uptime SLA, billing & security covered.",
        encoding="utf-8",
    )

    schema_file = tmp_path / "schema.json"
    schema_file.write_text(
        json.dumps(
            {
                "max_loops": 2,
                "schema": [
                    {
                        "id": "tier",
                        "type": "choice",
                        "question": "Plan tier?",
                        "options": ["free", "enterprise"],
                    },
                    {
                        "id": "quality",
                        "type": "score",
                        "question": "Clarity score?",
                        "options": ["1", "2", "3", "4", "5"],
                    },
                    {
                        "id": "topics",
                        "type": "multi_choice",
                        "question": "Topics?",
                        "options": ["billing", "security", "hr"],
                    },
                    {"id": "sla", "type": "text_span", "question": "Exact SLA clause?"},
                ],
            }
        ),
        encoding="utf-8",
    )

    state.reset_log()
    rc, out, _ = run_qz(
        ["analyze", str(doc), "--schema", str(schema_file), "--url", url, "--no-color"],
        capsys,
    )
    assert rc == 0
    assert len(state.requests) == 1
    assert state.requests[0]["path"] == "/v1/decide"
    assert len(state.requests[0]["body"]["schema"]) == 4
    assert "Quartz Analysis" in out
    assert "enterprise" in out
    assert "4.15" in out
    assert "99.95% uptime SLA" in out

    # Also verify OpenAI-style `questions` schema normalization
    oai_schema = tmp_path / "oai_schema.json"
    oai_schema.write_text(
        json.dumps(
            {
                "questions": [
                    {
                        "type": "predicate",
                        "name": "has_sla",
                        "instructions": "Mentions SLA?",
                    },
                    {
                        "type": "choice",
                        "name": "plan",
                        "choices": ["free", "enterprise"],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    fields, _ = qz.load_schema_file(str(oai_schema))
    assert fields[0]["id"] == "has_sla"
    assert fields[0]["type"] == "noul"
    assert fields[0]["options"] == ["no", "yes"]
    assert fields[1]["options"] == ["free", "enterprise"]


# ---------------------------------------------------------------------------
# 8. `qz ctx mount` (Directory + File + Name Alias) / `append` / `rm`
# ---------------------------------------------------------------------------


def test_ctx_mount_dir_query_append_rm(mock_server, tmp_path: Path, capsys):
    url, state = mock_server
    proj = tmp_path / "repo"
    proj.mkdir()
    (proj / "alpha.py").write_text(
        "def sla(): return '99.95% uptime SLA'\n", encoding="utf-8"
    )
    (proj / "beta.md").write_text(
        "# Notes\nAll billing checks pass.\n", encoding="utf-8"
    )
    (proj / ".git").mkdir()
    (proj / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")

    # Mount whole directory with --name alias
    rc, out, _ = run_qz(
        ["ctx", "mount", str(proj), "--name", "myrepo", "--url", url, "--json"], capsys
    )
    assert rc == 0
    mounted = json.loads(out)
    cid = mounted["context_id"]
    assert cid == "ctx_1"
    assert mounted["name"] == "myrepo"
    mounted_text = state.contexts[cid]["text"]
    assert "=== alpha.py ===" in mounted_text
    assert "=== beta.md ===" in mounted_text
    assert ".git/HEAD" not in mounted_text

    # Query using alias name `-c myrepo`
    rc, out, _ = run_qz(
        [
            "decide",
            "Category?",
            "-o",
            "billing,shipping",
            "-c",
            "myrepo",
            "--url",
            url,
            "--json",
        ],
        capsys,
    )
    assert rc == 0
    dec = json.loads(out)
    assert dec["prefix_cache_hit"] is True
    assert dec["decisions"]["decision"]["decision"] == "billing"

    # Append another file
    extra = tmp_path / "extra.txt"
    extra.write_text("Added security addendum.", encoding="utf-8")
    rc, out, _ = run_qz(
        ["ctx", "append", "myrepo", str(extra), "--url", url, "--json"], capsys
    )
    assert rc == 0
    assert json.loads(out)["total_tokens"] > mounted["total_tokens"]

    # Remove context
    rc, out, _ = run_qz(["ctx", "rm", cid, "--url", url, "--json"], capsys)
    assert rc == 0
    assert json.loads(out)["deleted"] is True


# ---------------------------------------------------------------------------
# 9. `qz ask` Smart Q&A & `qz chat` SSE Streaming / Non-Stream
# ---------------------------------------------------------------------------


def test_ask_fast_span_and_fallback_chat(mock_server, tmp_path: Path, capsys):
    url, state = mock_server
    doc = tmp_path / "sla.txt"
    doc.write_text(
        "Contract states 99.95% uptime SLA for all customers.", encoding="utf-8"
    )

    # Confident text_span answers in System-1 without touching /v1/chat/completions
    state.reset_log()
    rc, out, _ = run_qz(
        ["ask", str(doc), "What is the SLA?", "--url", url, "--json"], capsys
    )
    assert rc == 0
    data = json.loads(out)
    assert data["mode"] == "system1_text_span"
    assert data["decision"]["decisions"]["answer"]["text"] == "99.95% uptime SLA"
    assert [r["path"] for r in state.requests] == ["/v1/decide"]

    # Uncertain text_span automatically escalates to /v1/chat/completions
    state.reset_log()
    rc, out, _ = run_qz(
        ["ask", str(doc), "Uncertain deep question?", "--url", url, "--no-color"],
        capsys,
    )
    assert rc == 0
    assert "System-2 answer" in out
    assert [r["path"] for r in state.requests] == ["/v1/decide", "/v1/chat/completions"]

    # Explicit `--chat` goes straight to /v1/chat/completions
    state.reset_log()
    rc, out, _ = run_qz(
        ["ask", str(doc), "Summarize this", "--chat", "--url", url, "--no-color"],
        capsys,
    )
    assert rc == 0
    assert "System-2 answer" in out
    assert [r["path"] for r in state.requests] == ["/v1/chat/completions"]


def test_chat_sse_stream_and_no_stream(mock_server, capsys):
    url, state = mock_server

    # Default SSE streaming
    rc, out, err = run_qz(
        ["chat", "Hello Quartz!", "--max-tokens", "64", "--url", url, "--no-color"],
        capsys,
    )
    assert rc == 0
    assert "System-2 answer (ctx=none): Hello Quartz!" in out
    assert "mtp_accepted=10" in err
    assert state.requests[-1]["body"]["stream"] is True

    # Non-stream + --json
    rc, out, _ = run_qz(
        ["chat", "Hello JSON!", "--no-stream", "--json", "--url", url], capsys
    )
    assert rc == 0
    payload = json.loads(out)
    assert payload["object"] == "chat.completion"
    assert "Hello JSON!" in payload["choices"][0]["message"]["content"]


# ---------------------------------------------------------------------------
# 10. `qz repl` Split-Brain Session
# ---------------------------------------------------------------------------


def test_repl_split_brain_session(mock_server, tmp_path: Path, capsys):
    url, state = mock_server
    doc = tmp_path / "policy.txt"
    doc.write_text(
        "Enterprise billing policy with 99.95% uptime SLA.", encoding="utf-8"
    )

    parser = qz.build_parser()
    args = parser.parse_args(["repl", str(doc), "--url", url, "--no-color"])
    client = qz.QuartzClient(url)

    script = [
        "/ctx",
        '/decide "Department?" -o billing,legal',
        "/check mentions billing?",
        '/score "Clarity" --scale 1,2,3,4,5',
        '/tag "Topics?" --labels billing,shipping',
        "/span What is the SLA?",
        "Explain the policy in one sentence.",
        "/quit",
    ]
    rc = qz.run_repl_session(args, client, input_lines=script)
    captured = capsys.readouterr()
    assert rc == 0
    assert "MOUNTED" in captured.out
    assert "context_id=ctx_1" in captured.out
    assert "DECIDED: billing" in captured.out
    assert "4.15" in captured.out
    assert "99.95% uptime SLA" in captured.out
    assert "System-2 answer (ctx=ctx_1): Explain the policy" in captured.out

    # Verify both System-1 (/v1/decide) and System-2 (/v1/chat/completions) shared the exact same ctx_1!
    decide_ctxs = [
        r["body"].get("context_id") for r in state.requests if r["path"] == "/v1/decide"
    ]
    chat_ctxs = [
        r["body"].get("context_id")
        for r in state.requests
        if r["path"] == "/v1/chat/completions"
    ]
    assert decide_ctxs and all(c == "ctx_1" for c in decide_ctxs)
    assert chat_ctxs == ["ctx_1"]


# ---------------------------------------------------------------------------
# 11. Executable `bin/qz` Launcher End-to-End Check
# ---------------------------------------------------------------------------


def test_bin_qz_executable_smoke(mock_server):
    url, _ = mock_server
    assert BIN_QZ.exists() and os.access(BIN_QZ, os.X_OK)

    res_help = subprocess.run(
        [str(BIN_QZ), "--help"], capture_output=True, text=True, check=False
    )
    assert res_help.returncode == 0
    assert "qz — Fast Unix-composable CLI" in res_help.stdout

    res_status = subprocess.run(
        [str(BIN_QZ), "status", "--url", url, "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_status.returncode == 0
    assert json.loads(res_status.stdout)["health"]["model"] == "quartz-4b-v2-mock"


def test_span_clip_video_and_auto_launch_hook(
    mock_server, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
):
    url, _ = mock_server

    # Verify ensure_client auto-launches daemon when --model is set and server is unreachable
    launched: list[dict[str, Any]] = []

    def fake_start_daemon(**kwargs: Any) -> dict[str, Any]:
        launched.append(kwargs)
        return {
            "already_running": False,
            "url": kwargs["url"],
            "pid": 12345,
            "health": {"status": "ok"},
        }

    monkeypatch.setattr(qz, "start_daemon", fake_start_daemon)
    parser = qz.build_parser()
    args = parser.parse_args(
        [
            "--url",
            "http://127.0.0.1:1",
            "--model",
            "/tmp/fake.qmodel",
            "--backend",
            "cpu",
            "status",
        ]
    )
    qz.ensure_client(args)
    assert len(launched) == 1
    assert launched[0]["model"] == "/tmp/fake.qmodel"
    assert launched[0]["backend"] == "cpu"

    # Verify `qz span --clip` extracts a real video clip when ffmpeg is installed
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        vid = tmp_path / "src.mp4"
        clip = tmp_path / "out_clip.mp4"
        res = subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=c=green:s=96x64:d=2.0",
                "-r",
                "10",
                str(vid),
            ],
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, res.stderr
        rc, out, _ = run_qz(
            [
                "span",
                "green moment",
                str(vid),
                "--clip",
                str(clip),
                "--url",
                url,
                "--json",
            ],
            capsys,
        )
        assert rc == 0
        assert json.loads(out)["clip_path"] == str(clip)
        assert clip.exists() and clip.stat().st_size > 0
