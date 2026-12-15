# Server Deployment, Security & HTTP API

`quartz serve` exposes both the **System-1 Decision API** (`/v1/decide`, `/v1/decisions`), **Persistent `1M`-Token Contexts** (`/v1/contexts`), and an **OpenAI-compatible System-2 Chat API** (`/v1/chat/completions`, `/v1/models`) over a single HTTP port.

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

| Flag / Env Var | Default | Purpose |
| --- | --- | --- |
| `--bind` | `127.0.0.1:8080` | Bind address; pair `0.0.0.0` with Tailscale/WireGuard or a TLS reverse proxy |
| `QUARTZ_API_KEY` / `--api-key-file` | unset | Enforces constant-time `Authorization: Bearer <key>` on all `/v1/*` routes (`/health` stays public) |
| `--allow-local-paths` (`QUARTZ_ALLOW_LOCAL_PATHS=1`) | `false` | Opt-in guard against arbitrary server-side file reads |
| `--tier3-url` (`QUARTZ_TIER3_URL`) | unset | Server-side Tier-3 escalation URL (client-supplied `cascade_tier3_url` is blocked by default to prevent SSRF) |
| `--lora-dir` / `--no-auto-loras` | `<model_dir>/loras` | Auto-registers zero-drift LoRA sidecars (`box_specialist`, `hard_reason`, `hard_reason_math`) |
| `QUARTZ_TEXT_MOE_LORA=1` | on (when LoRAs present) | Routes escalated hard text decisions through `hard_reason` + `hard_reason_math` LoRAs |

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

Returns server backend, loaded model, quantization mode, and available endpoints:

```json
{
  "status": "ok",
  "engine": "quartz",
  "model": "quartz-4b-v8-int8",
  "backend": "cuda-nvrtc-resident",
  "quant_mode": "int8",
  "num_layers": 42,
  "hidden_size": 2560,
  "mtp_steps": 3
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

### `POST /v1/chat/completions`

Drop-in OpenAI-compatible chat endpoint supporting SSE streaming (`"stream": true`), lossless speculative decoding (`"use_mtp": true`), persistent `"context_id"`, and strict `"response_format": { "type": "json_schema", ... }`:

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
