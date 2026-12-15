# `qz` Examples & Cookbook

`qz` turns a hosted `quartz serve` GPU node into a composable Unix tool for **text, images, audio, and video**. Every example below works over HTTP against a remote server (`qz config set --url ...`) with zero local GPU or Python dependencies.

All terminal transcripts below were captured live against **`quartz-4b-v8-int8` running on an NVIDIA RTX 3090 (24 GB)**.

---

## Git, CI & Shell Gates (`qz check`, `qz filter`)

### Pre-Commit / Diff Gate (`qz check`)

`qz check` returns shell-native exit codes: **`0` = yes**, **`1` = no**, **`2` = abstain/uncertain**.

```bash
git diff | qz check "Does this diff accidentally commit secrets or debug code?"
```

```text
Does this diff accidentally commit secrets or debug code? → no  unc=0.068
  no    █████████████████░   96.6% [0.88, 1.00]
  yes   █░░░░░░░░░░░░░░░░░    3.4% [0.00, 0.12]
```

Use `-q` in shell conditionals or git pre-commit hooks:

```bash
if git diff --cached | qz check -q "Does this diff leak API keys, passwords, or debug prints?"; then
  echo "Blocked: possible secret or debug code detected!"
  exit 1
fi
```

Need machine-readable JSON for `jq` or scripts? Pass the global `--json` flag anywhere:

```bash
git diff | qz check --json "Does this diff introduce a breaking API change?" \
  | jq '{decision: .decisions.check.best_option, prob: .decisions.check.confidence, unc: .decisions.check.epistemic_uncertainty}'
```

### Filter Files or Log Lines (`qz filter`)

Filter local images, documents, or stdin lines against your hosted server like a semantic `grep`:

```bash
# Move every screenshot/photo containing a receipt into ~/receipts/
qz filter "contains a readable receipt or invoice" ~/Downloads/*.png \
  | xargs -I{} mv {} ~/receipts/

# Filter incoming support tickets from stdin, showing calibrated P(yes)
cat tickets.txt | qz filter --lines --show-conf --min-conf 0.75 "reports a billing bug"

# Invert match (-v) to keep only clean rows
cat logs.txt | qz filter --lines -v "contains an unhandled panic or stack trace"
```

---

## Routing, Tagging, Scoring & Joint Schemas

### Calibrated Ticket Routing (`qz decide`)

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

### Multi-Label PR Tagging (`qz tag`)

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

### Calibrated Rubric Scoring (`qz score`)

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

### Multi-Field Triage in ONE Forward Pass (`qz analyze`)

Evaluate `choice`, `score`, `multi_choice`, `box`, and `text_span` simultaneously in a **single ~47 ms GPU pass** by passing a schema file:

```json
[
  {"id": "merge", "type": "choice", "question": "Ready to merge?", "options": ["approve", "request_changes", "needs_review"]},
  {"id": "quality", "type": "score", "question": "Code quality", "options": ["1", "2", "3", "4", "5"]},
  {"id": "tags", "type": "multi_choice", "question": "Categories", "options": ["security", "testing", "breaking", "docs"]}
]
```

```bash
git show HEAD | qz analyze --schema pr_triage.json | jq '.decisions | {merge: .merge.best_option, score: .quality.expected_score, tags: .tags.probs}'
```

### Hard Decisions with S1→S2 Thinking & Deterministic Tools

When a policy or math question is tricky, enable `--cascade` so confident queries finish in ~40 ms on System-1 while uncertain queries automatically escalate to Gemma 4 native thinking + pure-Rust deterministic calculator/calendar tools on the shared KV cache:

```bash
qz decide \
  --cascade 0.75 \
  --cascade-think high \
  --cascade-tools \
  "Does section 4 allow termination without cause within 30 days of renewal?" \
  contract.txt -o yes,no,conditional
```

---

## Vision Grounding and OCR

### Pure-Rust Bounding Boxes, Annotations & Crops (`qz box`)

`qz box` uses the flagship S1→S2 Zoom + `box_specialist` cascade by default (pass `--no-cascade` for Pure-S1 speed). Box drawing (`--out`) and cropping (`--crop`) run **100% in pure Rust** inside the static binary—zero Pillow or ImageMagick needed:

```bash
qz box fixtures/box_photo.jpg "the main object" --out boxed.png --crop crop.png
```

```text
the main object → present=97.2%   iou_conf=72.2%
  norm_box: [0.1380, 0.1740, 0.8610, 0.8350]
  pixels (336x336): [46, 58, 289, 281]
  latency=580.0ms  escalated=S2
```

More vision grounding patterns:

```bash
# Dense invoices / forms / high-res UI screenshots with 2x2 overlapping quadrant tiling
qz box invoice.png "total amount due" --tiled --out total.png

# Track an object across a video and render an annotated MP4 (requires ffmpeg)
qz box dashcam.mp4 "red delivery van" --fps 2 --max-frames 32 --out-video tracked.mp4

# Extract normalized box coordinates as JSON
qz box screenshot.png "the search input bar" --json | jq '.decisions.target.box'
```

### Fast Image, Region & Video OCR (`qz ocr`)

`qz ocr` streams verbatim text or structured JSON Schema extractions and automatically cleans up its temporary server context when done:

```bash
# Quick image OCR (560 tokens default; use --budget 1120 for dense full-page scans)
qz ocr receipt.png
qz ocr dense_page.png --budget 1120

# Crop-first region OCR: grounds the region via `qz box`, crops in pure Rust with 10% margin, then OCRs the crop!
qz ocr invoice.png --region "total amount due"

# Structured OCR directly into a strict JSON Schema
qz ocr receipt.png --json-schema receipt_schema.json

# Timestamped video OCR (extracts frames via ffmpeg)
qz ocr screencast.mp4 --fps 1 --max-frames 8 --budget 280

# Zero-ffmpeg OCR over a directory of frame images
qz ocr ./frames/ --fps 2 --budget 280
```

---

## Audio and Video Workflows

### Locate Events & Export Exact Clips (`qz span`)

```bash
qz span "when the speaker talks" fixtures/voicemail_12s.wav
```

```text
when the speaker talks → 00:04.2 → 00:08.6  (4.20s..8.64s, present=100.0%)
  latency=236.3ms
```

Export the matched segment directly with `--clip` (uses `ffmpeg` stream copy / transcode):

```bash
# Slice out the exact voicemail clip where a refund is mentioned
qz span "when the caller mentions the refund policy" call.wav --clip refund.wav

# Slice out the exact video segment where someone enters the room
qz span "person walks through the door" lobby.mp4 --fps 2 --clip entry.mp4

# Boolean gate on audio or video
if qz check "caller sounds frustrated or threatens to cancel" call.wav -q; then
  echo "Escalate to retention queue"
fi
```

---

## Persistent `1M`-Token Contexts, Strict JSON Chat & REPL

### Mount a Codebase + Architecture Diagram Once, Query Repeatedly

Mounted contexts stay warm in the server's Two-Tier Paged KV Block Store—avoiding re-prefill across follow-up `decide`, `ask`, and `chat` calls:

```bash
# Mount Rust and Python source files under alias `myrepo`
qz ctx mount ./src --name myrepo --ext .rs,.py

# Append a diagram or log file into the same multimodal context
qz ctx append myrepo architecture.png

# Fast System-1 span lookup with automatic System-2 fallback
qz ask -c myrepo "Which module implements GPU-VRAM prefix KV caching?"

# Streaming System-2 chat over the mounted context
qz chat -c myrepo --max-tokens 512 "Explain how System-1 preempts System-2 decode steps."

# Clean up when finished
qz ctx rm myrepo
```

### Strict JSON Schema Extraction (`qz chat --json-schema`)

Guarantees **100% schema-valid JSON** via constrained decoding (~360 ms on RTX 3090):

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
{"owner":"Alice","region":"us-east-1","service":"auth-db","severity":"P1"}
```

### Interactive Split-Brain REPL (`qz repl`)

Mount any text file, image, audio clip, or video and alternate freely between System-1 decisions and System-2 chat:

```bash
qz repl fixtures/voicemail_12s.wav
```
