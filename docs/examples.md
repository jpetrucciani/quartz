# `qz` Examples & DevTool Cookbook

`qz` turns a hosted `quartz serve` GPU node into a **~40 ms multimodal Unix primitive** for text, code diffs, logs, screenshots, PDFs, audio, and video—with zero Python or CUDA dependencies on your workstation or CI runners.

All terminal outputs below were captured live against **`quartz-4b-v8-int8` running on an NVIDIA RTX 3090 (24 GB)**.

---

## 1. Git, Pre-Commit & Code Review DevTools

### Git Pre-Commit Secret & Debug-Code Gate (`qz check`)

`qz check` exits **`0` = yes**, **`1` = no**, **`2` = abstain/uncertain**—so it drops straight into shell scripts and `.git/hooks/pre-commit`:

```bash
git diff | qz check "Does this diff accidentally commit secrets or debug code?"
```

```text
Does this diff accidentally commit secrets or debug code? → no  unc=0.068
  no    █████████████████░   96.6% [0.88, 1.00]
  yes   █░░░░░░░░░░░░░░░░░    3.4% [0.00, 0.12]
```

Drop this into `.git/hooks/pre-commit` (~40 ms per commit):

```bash
#!/usr/bin/env bash
set -euo pipefail

if git diff --cached | qz check -q "Does this diff leak API keys, private tokens, hardcoded passwords, or leftover debug prints?"; then
  echo "Blocked by qz: possible secret or debug code in staged diff."
  git diff --cached | qz check "Does this diff leak API keys, private tokens, hardcoded passwords, or leftover debug prints?" || true
  exit 1
fi
```

### Automatic GitHub PR Labeling (`qz tag` + `gh`)

Classify a pull request across multiple independent labels in **~40 ms** and apply matching GitHub labels automatically:

```bash
printf 'PR #42: Adds constant-time API key comparison and removes hardcoded fallback credentials from staging config. Includes 4 unit tests.' \
  | qz tag "Which categories apply to this PR?" -l security,testing,breaking,docs
```

```text
Which categories apply to this PR?
  ✓ security  ██████████████████   97.6%
  ✓ testing   ██████████████████   97.5%
  · breaking  █░░░░░░░░░░░░░░░░░    3.1%
  · docs      ░░░░░░░░░░░░░░░░░░    2.1%
  latency=39.6ms
```

Wire it directly to `gh` in a CI step or local alias:

```bash
LABELS=$(gh pr diff 42 \
  | qz tag --json "Which labels apply to this PR?" -l security,testing,breaking,docs,perf \
  | jq -r '.decisions.tags.probs | to_entries | map(select(.value >= 0.65) | .key) | join(",")')

[ -n "$LABELS" ] && gh pr edit 42 --add-label "$LABELS"
```

### Single-Pass 3-Field PR Triage (`qz analyze`)

Evaluate **merge readiness**, **engineering quality (1–5)**, and **risk tags** simultaneously in **one ~47 ms GPU forward pass**:

```json
[
  {
    "id": "merge",
    "type": "choice",
    "question": "Ready to merge?",
    "options": ["approve", "request_changes", "needs_review"]
  },
  { "id": "quality", "type": "score", "question": "Code quality", "options": ["1", "2", "3", "4", "5"] },
  {
    "id": "tags",
    "type": "multi_choice",
    "question": "Categories",
    "options": ["security", "testing", "breaking", "docs"]
  }
]
```

```bash
git show HEAD | qz analyze --schema pr_triage.json \
  | jq '{merge: .decisions.merge.best_option, score: .decisions.quality.expected_score, tags: (.decisions.tags.probs | with_entries(select(.value > 0.5)))}'
```

### Rubric Scoring (`qz score`)

```bash
printf 'Clear root cause, minimal diff, constant-time crypto check, and comprehensive regression tests covering edge cases.' \
  | qz score "Rate the engineering rigor of this change" --scale 1,2,3,4,5
```

```text
Rate the engineering rigor of this change → 3.85 (mode=4)
  1     █░░░░░░░░░░░░░░░░░    7.2%
  2     █░░░░░░░░░░░░░░░░░    7.2%
  3     █░░░░░░░░░░░░░░░░░    7.2%
  4     █████████░░░░░░░░░   50.5%
  5     █████░░░░░░░░░░░░░   28.0%
  latency=39.4ms
```

### Structured Conventional Commit Generator (`qz chat --json-schema`)

Force 100% schema-valid JSON so shell scripts never have to regex-parse LLM prose:

```bash
cat <<'EOF' > /tmp/commit_schema.json
{
  "type": "object",
  "properties": {
    "type":        {"type": "string", "enum": ["feat", "fix", "refactor", "perf", "docs", "chore", "test"]},
    "scope":       {"type": "string"},
    "summary":     {"type": "string"},
    "breaking":    {"type": "boolean"}
  },
  "required": ["type", "scope", "summary", "breaking"],
  "additionalProperties": false
}
EOF

git diff --cached \
  | qz chat --no-stream --json-schema /tmp/commit_schema.json \
      "Generate a conventional commit entry describing this staged diff." \
  | jq -r '"\(.type)(\(.scope)): \(.summary)"'
```

### Mount a Codebase + Architecture Diagram Once (`qz ctx` + `qz ask`)

Keep a repo warm in the server's `1M`-token paged KV block store and query it repeatedly with zero re-prefill:

```bash
# Mount source files + append an architecture diagram into the same context
qz ctx mount ./rust/crates --name quartz-src --ext .rs,.toml
qz ctx append quartz-src docs/architecture.png

# Fast System-1 span lookup with automatic fallback to System-2 chat
qz ask -c quartz-src "Which module implements GPU-VRAM prefix KV caching?"

# Deep System-2 explanation off the already-hot KV blocks
qz chat -c quartz-src --max-tokens 768 "Trace how a /v1/decide request preempts active chat decode steps."

# Jump straight into the interactive REPL on the mounted codebase
qz repl -c quartz-src

# Release server memory when done
qz ctx rm quartz-src
```

---

## 2. Logs, Kubernetes & Incident Triage

### Semantic `grep` Over Live Logs (`qz filter --lines`)

Pipe `kubectl logs`, `journalctl`, or build logs through `qz filter --lines` to keep only genuinely anomalous lines with calibrated probabilities:

```bash
# Surface real operational errors from the last 10 minutes of systemd logs
journalctl -u api-gateway --since "10 min ago" --no-pager \
  | qz filter --lines --show-conf --min-conf 0.75 \
      "indicates a real crash, timeout, memory exhaustion, or auth failure"

# Filter Kubernetes pod logs, inverting (-v) to strip routine healthcheck noise
kubectl logs deploy/payments --tail=200 \
  | qz filter --lines -v "routine healthcheck or normal 200 OK request"
```

### Calibrated Support & Alert Routing (`qz decide`)

```bash
printf 'Customer reports duplicate charge of $49.00 on invoice INV-4821 after switching to annual billing.' \
  | qz decide "Route this support ticket" -o billing,support,security,sales
```

```text
Route this support ticket → billing  unc=0.093
  billing   █████████████████░   93.0% [0.84, 0.99]
  sales     ░░░░░░░░░░░░░░░░░░    2.3% [0.00, 0.08]
  security  ░░░░░░░░░░░░░░░░░░    2.3% [0.00, 0.08]
  support   ░░░░░░░░░░░░░░░░░░    2.3% [0.00, 0.08]
  latency=40.5ms
```

### Unstructured Incident Thread → Strict PagerDuty / Webhook JSON

```bash
cat <<'EOF' > /tmp/incident_schema.json
{
  "type": "object",
  "properties": {
    "severity": {"type": "string", "enum": ["P0", "P1", "P2"]},
    "service":  {"type": "string"},
    "region":   {"type": "string"},
    "owner":    {"type": "string"}
  },
  "required": ["severity", "service", "region", "owner"],
  "additionalProperties": false
}
EOF

qz chat --no-stream --json-schema /tmp/incident_schema.json \
  "Extract incident details: P1 outage on auth-db in us-east-1; owner Alice paged; 12% login failures."
```

```json
{ "owner": "Alice", "region": "us-east-1", "service": "auth-db", "severity": "P1" }
```

### Hard Policy / Math Decisions with Native S1→S2 Thinking & Tools

Keep easy decisions at ~40 ms on System-1, while uncertain ones automatically escalate to Gemma 4 `<|think|>` + pure-Rust deterministic calculator/calendar tools on the shared KV cache:

```bash
qz decide \
  --cascade 0.75 \
  --cascade-think high \
  --cascade-tools \
  "Does section 4 allow termination without cause within 30 days of renewal?" \
  contract.txt -o yes,no,conditional
```

---

## 3. Visual QA, UI Automation & OCR

### Automated Playwright / CI Visual Regression Gate

Run semantic visual sanity checks on CI screenshots without brittle pixel-diff thresholds:

```bash
# Fail CI if a rendered page shows broken layout, overlapping elements, or an uncaught error modal
if qz check -q "Does this webpage screenshot show a broken layout, overlapping text, missing images, or an error banner?" e2e_checkout.png; then
  echo "Visual regression detected in e2e_checkout.png!"
  exit 1
fi
```

### Pure-Rust UI Element Grounding, Annotation & Cropping (`qz box`)

Uses the flagship S1→S2 Zoom + `box_specialist` cascade by default (`--no-cascade` for Pure-S1 speed). Box drawing (`--out`) and cropping (`--crop`) run **100% in pure Rust** inside the static `qz` binary:

```bash
qz box fixtures/box_photo.jpg "the main object" --out boxed.png --crop crop.png
```

```text
the main object → present=97.2%   iou_conf=72.2%
  norm_box: [0.1380, 0.1740, 0.8610, 0.8350]
  pixels (336x336): [46, 58, 289, 281]
  latency=580.0ms  escalated=S2
```

Practical visual automation patterns:

```bash
# Get click coordinates [x1, y1, x2, y2] for a UI button in a browser test
qz box login_page.png "the Sign In with GitHub button" --json \
  | jq '.decisions.target | {present: .present_prob, box: .box}'

# Dense invoices / tables / high-res dashboards with 2x2 overlapping quadrant tiling
qz box invoice.png "total amount due" --tiled --out total.png --crop total_crop.png

# Track an object across a video and render an annotated MP4
qz box dashcam.mp4 "red delivery van" --fps 2 --max-frames 32 --out-video tracked.mp4
```

### Fast Image, Region-Crop & Structured OCR (`qz ocr`)

```bash
# Quick verbatim screenshot / error-modal OCR (use --budget 1120 for dense full pages)
qz ocr stacktrace_screenshot.png
qz ocr dense_contract_page.png --budget 1120

# Crop-first region OCR: locates the region via `qz box`, crops in pure Rust, then OCRs the crop!
qz ocr invoice.png --region "total amount due"

# Batch a folder of receipts into structured JSONL for accounting / jq
for f in ~/receipts/*.png; do
  qz ocr "$f" --json-schema receipt_schema.json --no-stream
done > expenses.jsonl

# Filter downloads for receipts and move them automatically
qz filter "contains a readable receipt or invoice" ~/Downloads/*.png \
  | xargs -I{} mv {} ~/receipts/
```

---

## 4. Audio, Screencasts & Video Workflows

### How `qz` Handles Video

When you pass a video (`.mp4`, `.mov`, `.mkv`, `.webm`) to `qz repl`, `qz ctx mount`, `qz decide`, or `qz check`:

1. `qz` probes the full video duration with `ffprobe` and **uniformly samples 16 frames across the entire video** (unless you override `--fps` / `--max-frames`), tagging each frame with its exact `[t=X.Xs]` timestamp.
2. `qz` **also extracts up to 120 seconds of 16 kHz mono audio** (`--no-audio` to opt out) and sends **both the video frames and the audio track** into Gemma 4's omni-modal context together—so the model both **sees the full timeline** and **hears the narration**.

### Locate Exact Timestamps & Export Clips (`qz span --clip`)

```bash
qz span "when the speaker talks" fixtures/voicemail_12s.wav
```

```text
when the speaker talks → 00:04.2 → 00:08.6  (4.20s..8.64s, present=100.0%)
  latency=236.3ms
```

Export the matching segment directly via `--clip`:

```bash
# Cut the exact moment a bug repro fails out of a long screen recording
qz span "when the 500 error toast appears" bug_repro.mp4 --fps 2 --clip error_moment.mp4

# Extract just the refund discussion from a customer support call
qz span "when the caller mentions the refund policy" call.wav --clip refund.wav

# Timestamped OCR across a screencast or a zero-ffmpeg directory of frame PNGs
qz ocr demo_screencast.mp4 --fps 1 --max-frames 8 --budget 280
qz ocr ./frames/ --fps 2 --budget 280

# Shell gate on audio
if qz check "caller sounds frustrated or threatens to cancel" voicemail.wav -q; then
  echo "Escalate to retention team"
fi
```

---

## 5. Interactive Split-Brain REPL (`qz repl`)

`qz repl` gives you an interactive terminal session powered by **`rustyline`** and a **pure-Rust ANSI Markdown renderer**:

- **Full readline editing:** Arrow keys, `Ctrl+A`/`E`/`W`/`U`/`K`, `Ctrl+R` reverse history search, persistent history in `~/.cache/quartz/repl_history`, `Ctrl+C` cancels the current line without quitting.
- **Interactive `Tab` completion:** Complete every `/command` and local file paths after `/ctx mount ` and `/ctx append `.
- **Rich Markdown rendering:** Headings, bold/italic, inline code pills, bordered fenced code blocks, lists, tables, and dimmed `/think` traces.
- **Split-Brain workflow:** Type normal sentences for System-2 chat, or run `~40 ms` System-1 slash commands (`/check`, `/decide`, `/tag`, `/score`, `/span`, `/box`) against the **exact same mounted context**.

```bash
# Explore a video (uniform frames + audio track) interactively
qz repl demo.mp4 --max-frames 16

# Or explore a codebase / document / audio clip / screenshot
qz repl ./src
qz repl call.wav
```

Inside the REPL:

```text
video 4m12s → 16 uniform frames (0.063 fps) + audio (first 120s)
MOUNTED ctx_1  tokens=2940 blocks=48
Quartz Split-Brain REPL  Enter to chat · Tab to complete /commands · Ctrl+R history · /help · Ctrl+D quit
qz[ctx_1·2940t] ❯ /check Does the speaker mention a pricing change?
qz[ctx_1·2940t] ❯ /decide What is the main topic? | tutorial,bug_report,demo,interview
qz[ctx_1·2940t] ❯ /span when the checkout screen appears
qz[ctx_1·2940t] ❯ /think medium
qz[ctx_1·2940t·think:medium] ❯ Summarize the key takeaways with timestamps.
qz[ctx_1·2940t·think:medium] ❯ /ctx append follow_up_notes.md
qz[ctx_1·3410t·think:medium] ❯ /clear
```
