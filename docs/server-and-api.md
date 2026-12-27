# Server Deployment, Security & HTTP API

`quartz serve` exposes the **System-1 Decision API** (`/v1/decide`, `/v1/decisions`, and TypeSafe Jev-compatible `/v1/systemone`), **Persistent `1M`-Token Contexts** (`/v1/contexts`), **Hybrid Escalation** (`/v1/escalate`), and an **OpenAI-compatible System-2 Chat API** (`/v1/chat/completions`, `/v1/models`) over a single HTTP port.

---

## Running `quartz serve`

### Local Development

```bash
quartz serve \
  --model ~/.cache/quartz/models/quartz-4b/quartz-4b-v8-int8.safetensors \
  --backend auto
```

By default `quartz serve`:

- Binds safely to **`127.0.0.1:8080`**
- Auto-discovers `*.lora.safetensors` inside `<model_dir>/loras/` on `4B` models
- Keeps server-side local filesystem path reads **disabled** (`qz` always sends base64 over HTTP)
- Handles `SIGINT` / `SIGTERM` gracefully

### Remote LAN / Tailscale Hosting (e.g. Dedicated RTX 3090 / 5090 Node)

```bash
# Store an API key with 0600 permissions (avoid passing secrets on the CLI)
openssl rand -hex 24 > /run/secrets/quartz_api_key
chmod 600 /run/secrets/quartz_api_key

quartz serve \
  --model /srv/models/quartz-4b/quartz-4b-v8-int8.safetensors \
  --bind 0.0.0.0:8017 \
  --backend cuda \
  --api-key-file /run/secrets/quartz_api_key
```

### Security Controls & Environment Variables

| Flag / Env Var                                       | Default                 | Purpose                                                                                                       |
| ---------------------------------------------------- | ----------------------- | ------------------------------------------------------------------------------------------------------------- |
| `--bind`                                             | `127.0.0.1:8080`        | Bind address; pair `0.0.0.0` with Tailscale/WireGuard or a TLS reverse proxy                                  |
| `QUARTZ_API_KEY` / `--api-key-file`                  | unset                   | Enforces constant-time `Authorization: Bearer <key>` on all `/v1/*` routes (`/health` stays public)           |
| `--allow-local-paths` (`QUARTZ_ALLOW_LOCAL_PATHS=1`) | `false`                 | Opt-in guard against arbitrary server-side file reads                                                         |
| `--tier3-url` (`QUARTZ_TIER3_URL`)                   | unset                   | Server-side Tier-3 escalation URL (client-supplied `cascade_tier3_url` is blocked by default to prevent SSRF) |
| `--lora-dir` / `--no-auto-loras`                     | `<model_dir>/loras`     | Auto-registers zero-drift LoRA sidecars (`box_specialist`, `hard_reason`, `hard_reason_math`)                 |
| `QUARTZ_TEXT_MOE_LORA=1`                             | on (when LoRAs present) | Routes escalated hard text decisions through `hard_reason` + `hard_reason_math` LoRAs                         |

---

## Systemd Unit Example

```ini
[Unit]
Description=Quartz Multimodal Inference Server
After=network-online.target

[Service]
Type=simple
User=quartz
Environment=QUARTZ_API_KEY_FILE=/run/secrets/quartz_api_key
ExecStart=/usr/local/bin/quartz serve \
  --model /srv/models/quartz-4b/quartz-4b-v8-int8.safetensors \
  --bind 0.0.0.0:8017 \
  --backend cuda \
  --api-key-file /run/secrets/quartz_api_key
Restart=on-failure
RestartSec=3

[Install]
WantedBy=multi-user.target
```

---

## HTTP Endpoints

### `GET /health`

Returns server backend, loaded model, quantization mode, available endpoints, and supported auto-escalation headers/levels:

```json
{
  "status": "ok",
  "engine": "quartz",
  "model": "quartz-4b-v8-int8",
  "backend": "cuda-nvrtc-resident",
  "quant_mode": "int8",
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
    "/v1/systemone",
    "/v1/chat/completions",
    "/v1/escalate"
  ],
  "escalation_headers": [
    "X-Quartz-Escalate",
    "X-Quartz-Threshold",
    "X-Quartz-Loops",
    "X-Quartz-Tools",
    "X-Quartz-Reasoning-Effort",
    "X-Quartz-Max-Tokens"
  ],
  "escalation_levels": ["off", "fast", "balanced", "high", "always"]
}
```

### `POST /v1/decide`

Evaluates one or more calibrated System-1 fields (`choice`, `noul`, `score`, `multi_choice`, `box`, `time_span`, `text_span`) in a single forward pass over `media` (`text`, `image_base64`, `audio_base64`, `video_frames_base64`) or an existing `context_id`:

```bash
curl -s http://127.0.0.1:8080/v1/decide \
  -H "Content-Type: application/json" \
  -d '{
    "media": {
      "text": "PR #42: Adds constant-time API key comparison and removes hardcoded fallback credentials."
    },
    "schema": [
      {
        "id": "merge",
        "type": "choice",
        "question": "Ready to merge?",
        "options": ["approve", "request_changes", "needs_review"]
      },
      {
        "id": "quality",
        "type": "score",
        "question": "Code quality",
        "options": ["1", "2", "3", "4", "5"]
      },
      {
        "id": "tags",
        "type": "multi_choice",
        "question": "Categories",
        "options": ["security", "testing", "breaking", "docs"]
      }
    ]
  }' | jq .
```

Optional System-1→System-2 cascade fields:

- `cascade_conf_threshold` (e.g. `0.75`): escalate low-confidence decisions to System-2 on the shared KV cache
- `cascade_reasoning_effort`: `"low"`, `"medium"`, or `"high"` native Gemma 4 `<|think|>`
- `cascade_tools`: `true` to enable deterministic calc/calendar/interval tools
- `box_zoom` / `box_tiled` / `box_cascade`: enable flagship S1→S2 vision grounding with `box_specialist` LoRA

### `POST /v1/systemone` (TypeSafe Jev / System-One Compatible)

Drop-in wire-compatible endpoint for TypeSafe Jev / `system-one` SDKs and gateways. Accepts `model`, `state` (string or JSON object/array, or a persistent `context_id`), and a keyed `questions` map (`noul`, `choice`, `score`, or `multi_choice`), feeding directly into Quartz's preemptive System-1 queue:

```bash
curl -s http://127.0.0.1:8080/v1/systemone \
  -H "Content-Type: application/json" \
  -H "X-Quartz-Escalate: balanced" \
  -d '{
    "model": "jev-latest",
    "state": "I was charged twice for my subscription this month. Please refund the extra charge immediately.",
    "questions": {
      "is_billing": {
        "type": "noul",
        "instructions": "Is this message related to billing or invoices?",
        "criteria": {
          "true": "Mentions charges, invoices, payments, or refunds",
          "false": "Unrelated to billing"
        }
      },
      "department": {
        "type": "choice",
        "instructions": "Which department should handle this request?",
        "criteria": {
          "refunds": "Duplicate charges and refund requests",
          "tech_support": "App bugs, login issues, and errors",
          "general": "General questions or feedback"
        }
      },
      "frustration_level": {
        "type": "score",
        "instructions": "Rate the customer frustration level.",
        "criteria": ["Calm", "Mildly annoyed", "Very angry"]
      }
    }
  }' | jq .
```

Returns `{ "model", "answers", "usage" }` with canonical option keys for `choice` and 0-indexed `score` expectations + `legend`.

### Opt-In HTTP Header Auto-Escalation (`/v1/decide`, `/v1/decisions`, `/v1/systemone`)

Any standard client, SDK, or reverse proxy can opt into Quartz's **System-1 → System-2 Adaptive Cascade** using HTTP headers—keeping the exact JSON request and response wire formats unchanged. Easy, high-confidence inputs still finish in ~23–40 ms pure System-1, while ambiguous or multi-step reasoning inputs automatically escalate and blend calibrated probabilities.

#### `X-Quartz-Escalate` Presets (alias: `X-Quartz-Cascade`)

| Level                               | `max_loops` | `cascade_conf_threshold` | `cascade_reasoning_effort` | `cascade_max_tokens` | `cascade_tools` | Behavior                                                                       |
| ----------------------------------- | ----------: | -----------------------: | -------------------------- | -------------------: | --------------- | ------------------------------------------------------------------------------ |
| `off` (`none`, `s1`)                |         `1` |                    unset | unset                      |                    — | `false`         | Pure System-1 (default)                                                        |
| `fast` (`low`)                      |         `1` |                   `0.65` | unset                      |                `192` | `true`          | Light adaptive cascade, no thinking overhead                                   |
| `balanced` (`medium`, `auto`, `on`) |         `2` |                   `0.75` | `"low"`                    |                `384` | `true`          | Flagship accuracy/latency sweet spot                                           |
| `high` (`max`)                      |         `3` |                   `0.88` | `"high"`                   |                `768` | `true`          | Deep reasoning on non-trivial decisions (+ server `--tier3-url` if configured) |
| `always` (`s2`, `force`)            |         `2` |                   `1.01` | `"medium"`                 |                `512` | `true`          | Always run System-2 verification (routed on `lp_tx` to avoid starving pure S1) |

#### Fine-Grained Override & Telemetry Headers

- **Optional request overrides** (explicit JSON body fields always win over header defaults; invalid values return `400 Bad Request`):
  - `X-Quartz-Threshold`: float in `[0.0, 1.01]`
  - `X-Quartz-Loops`: integer in `1..=3`
  - `X-Quartz-Tools`: `true` | `false`
  - `X-Quartz-Reasoning-Effort`: `none` | `low` | `medium` | `high`
  - `X-Quartz-Max-Tokens`: integer in `1..=4096`. Sets the initial ordinary System-2 chat budget for each escalated inline text field. JSON `cascade_max_tokens` takes precedence over the header, which overrides the preset. Without either override or a preset budget, the default is 384 tokens, or 1024 with reasoning effort set.
- **Response telemetry headers** (returned on `/v1/decide`, `/v1/decisions`, and `/v1/systemone`):
  - `X-Quartz-Escalate-Level`: effective preset (`off`, `fast`, `balanced`, `high`, `always`, or `custom`)
  - `X-Quartz-Escalated`: `true` | `false` (whether System-2 cascade actually triggered)
  - `X-Quartz-Loops`: number of Looped Core passes executed (`1`–`3`)
  - `X-Quartz-Latency-Ms`: server-side latency in milliseconds

The budget applies per call. CUDA DeepConf multi-branch verification clamps it to 32–1024 tokens per branch. Follow-up calls have separate limits of 180 tokens for Python results, 160 for built-in tool results, 24 for final choice extraction, and 420 for reconsideration. Total generation across fields and calls can exceed the override.

### `POST /v1/escalate`

Runs `/v1/decide` first; if `needs_escalation` is `true` or any `Categorical`/`Score` field picks a class in `trigger_classes`, immediately generates a concise System-2 rationale grounded in `decision.media` (or the hot `context_id`), `decision.schema`, and the selected verdict:

```bash
curl -s http://127.0.0.1:8080/v1/escalate \
  -H "Content-Type: application/json" \
  -d '{
    "decision": {
      "media": { "text": "New proposal: Add retry backoff with jitter.\n\nEarlier proposals:\n- T-0513: Implement exponential backoff and jitter for webhook retries." },
      "schema": [
        { "id": "pick", "type": "choice", "options": ["none", "T-0513"], "question": "Is the new proposal a duplicate of an earlier proposal?" }
      ],
      "cascade_conf_threshold": 0.75,
      "cascade_reasoning_effort": "low"
    },
    "trigger_classes": ["T-0513"],
    "max_rationale_tokens": 96,
    "rationale_prompt": "In one concise sentence, explain which change the two proposals have in common."
  }' | jq '{escalated, verdict: .decision.decisions.pick.decision, rationale: .rationale.text}'
```

Rationale generation defaults to **thinking disabled** (`"rationale_reasoning_effort": null`) so short `max_rationale_tokens` budgets produce clean visible answers without leaking internal reasoning traces. Pass `"rationale_reasoning_effort": "low" | "medium" | "high"` to opt into thinking on longer budgets.

### `POST /v1/chat/completions`

Drop-in OpenAI-compatible chat endpoint supporting SSE streaming (`"stream": true`), lossless speculative decoding (`"use_mtp": true`), persistent `"context_id"`, clean `reasoning_content` separation (in both JSON `message.reasoning_content` and SSE `delta.reasoning_content`), and strict `"response_format": { "type": "json_schema", ... }`:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      { "role": "user", "content": "Extract severity and service from: P1 outage on auth-db in us-east-1; Alice paged." }
    ],
    "temperature": 0.0,
    "max_tokens": 128,
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "name": "incident",
        "strict": true,
        "schema": {
          "type": "object",
          "properties": {
            "severity": { "type": "string", "enum": ["P0", "P1", "P2"] },
            "service": { "type": "string" },
            "region": { "type": "string" },
            "owner": { "type": "string" }
          },
          "required": ["severity", "service", "region", "owner"],
          "additionalProperties": false
        }
      }
    }
  }' | jq -r '.choices[0].message.content'
```

### `POST /v1/contexts`, `POST /v1/contexts/{id}/append`, `DELETE /v1/contexts/{id}`

Mount long text documents, codebases, images, audio, or video frames into a persistent `1M`-token KV block store context, then query it repeatedly with `/v1/decide` or `/v1/chat/completions` via `"context_id"` with zero re-prefill.
