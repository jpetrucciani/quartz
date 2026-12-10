#!/usr/bin/env python3
"""
qz — Fast, Unix-composable CLI for Quartz's System-1 & System-2 APIs.

Works seamlessly against BOTH:
  - A running/remote `quartz serve` HTTP server (`--url` / `QUARTZ_URL`, default http://127.0.0.1:8080)
  - A local auto-managed `quartz serve` daemon (`--model <path>` / `--local` / `qz daemon start|status|stop`)

Zero mandatory third-party dependencies (Python stdlib only).
Optional enhancements:
  - Pillow (`PIL`) for bounding-box image annotation (`--out`) & cropping (`--crop`)
  - `ffmpeg` (or `cv2`) for video frame extraction, annotated video output (`--out-video`), and `--clip`
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import shlex
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

DEFAULT_URL = "http://127.0.0.1:8080"
DEFAULT_ABSTAIN_THRESHOLD = 0.40
DEFAULT_MAX_LOOPS = 1

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff"}
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus"}
VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v", ".flv", ".ts"}

SKIP_DIR_NAMES = {
    ".git",
    ".hg",
    ".svn",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".venv",
    "venv",
    "node_modules",
    "target",
    "dist",
    "build",
    ".direnv",
}


class QuartzCLIError(Exception):
    """User-facing CLI error with an explicit process exit code."""

    def __init__(self, message: str, exit_code: int = 1) -> None:
        super().__init__(message)
        self.exit_code = exit_code


# ---------------------------------------------------------------------------
# ANSI Styling & Formatting Helpers
# ---------------------------------------------------------------------------


class Style:
    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled

    def _wrap(self, code: str, text: str) -> str:
        if not self.enabled:
            return text
        return f"\033[{code}m{text}\033[0m"

    def bold(self, s: str) -> str:
        return self._wrap("1", s)

    def dim(self, s: str) -> str:
        return self._wrap("2", s)

    def green(self, s: str) -> str:
        return self._wrap("32", s)

    def bold_green(self, s: str) -> str:
        return self._wrap("1;32", s)

    def yellow(self, s: str) -> str:
        return self._wrap("33", s)

    def bold_yellow(self, s: str) -> str:
        return self._wrap("1;33", s)

    def red(self, s: str) -> str:
        return self._wrap("31", s)

    def bold_red(self, s: str) -> str:
        return self._wrap("1;31", s)

    def cyan(self, s: str) -> str:
        return self._wrap("36", s)

    def bold_cyan(self, s: str) -> str:
        return self._wrap("1;36", s)

    def magenta(self, s: str) -> str:
        return self._wrap("35", s)


def make_style(no_color: bool = False, stream: Any = None) -> Style:
    if no_color or os.environ.get("NO_COLOR") is not None:
        return Style(False)
    target = stream if stream is not None else sys.stdout
    is_tty = hasattr(target, "isatty") and bool(target.isatty())
    return Style(is_tty)


def prob_bar(prob: float, width: int = 20) -> str:
    p = max(0.0, min(1.0, float(prob)))
    filled = int(round(p * width))
    return "█" * filled + "░" * (width - filled)


def fmt_bytes(num_bytes: int | float) -> str:
    val = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if val < 1024.0 or unit == "TB":
            if unit == "B":
                return f"{int(val)} B"
            return f"{val:.2f} {unit}"
        val /= 1024.0
    return f"{val:.2f} TB"


def fmt_timestamp(sec: float) -> str:
    s = max(0.0, float(sec))
    mins = int(s // 60)
    rem = s - mins * 60
    return f"{mins:02d}:{rem:04.1f}"


def fmt_ms(ms: float | None) -> str:
    if ms is None:
        return "-"
    if ms >= 1000.0:
        return f"{ms / 1000.0:.2f}s"
    return f"{ms:.1f}ms"


# ---------------------------------------------------------------------------
# Modality, Media & Image Dimension Helpers
# ---------------------------------------------------------------------------


def detect_modality(path_or_dash: str | None) -> str:
    if not path_or_dash or path_or_dash == "-":
        return "text"
    ext = Path(path_or_dash).suffix.lower()
    if ext in IMAGE_EXTS:
        return "image"
    if ext in AUDIO_EXTS:
        return "audio"
    if ext in VIDEO_EXTS:
        return "video"
    return "text"


def is_local_url(url: str) -> bool:
    parsed = urllib.parse.urlparse(url)
    host = (parsed.hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1", "0.0.0.0")


def read_file_base64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def collect_directory_text(
    root_dir: Path,
    *,
    max_files: int = 500,
    max_file_bytes: int = 2 * 1024 * 1024,
    extensions: set[str] | None = None,
) -> tuple[str, int]:
    """Deterministically concatenate UTF-8 text files in `root_dir` with headers."""
    parts: list[str] = []
    count = 0
    for dirpath, dirnames, filenames in os.walk(root_dir):
        dirnames[:] = sorted(
            d for d in dirnames if d not in SKIP_DIR_NAMES and not d.startswith(".")
        )
        for fname in sorted(filenames):
            if count >= max_files:
                break
            fpath = Path(dirpath) / fname
            ext = fpath.suffix.lower()
            if ext in IMAGE_EXTS or ext in AUDIO_EXTS or ext in VIDEO_EXTS:
                continue
            if extensions and ext not in extensions:
                continue
            try:
                size = fpath.stat().st_size
                if size == 0 or size > max_file_bytes:
                    continue
                raw = fpath.read_bytes()
            except OSError:
                continue
            if b"\x00" in raw[:8192]:
                continue
            rel = fpath.relative_to(root_dir).as_posix()
            text = raw.decode("utf-8", errors="replace")
            parts.append(f"=== {rel} ===\n{text.rstrip()}\n")
            count += 1
        if count >= max_files:
            break
    if not parts:
        raise QuartzCLIError(
            f"No readable text files found under directory: {root_dir}"
        )
    return "\n".join(parts), count


def build_media_payload(
    source: str | None,
    *,
    url: str,
    vision_budget: int | None = None,
    video_fps: float | None = None,
    video_max_frames: int | None = None,
    video_token_budget: int | None = None,
    allow_stdin: bool = True,
    force_base64: bool = False,
) -> tuple[dict[str, Any], str]:
    """
    Build a Quartz `MediaPayload` dict and return `(payload, detected_modality)`.
    """
    if source is None:
        if allow_stdin and not sys.stdin.isatty():
            text = sys.stdin.read()
            return {"text": text}, "text"
        return {}, "none"

    if source == "-":
        text = sys.stdin.read()
        return {"text": text}, "text"

    p = Path(source)
    if not p.exists():
        raise QuartzCLIError(f"Input path does not exist: {source}")

    if p.is_dir():
        combined, _ = collect_directory_text(p)
        return {"text": combined}, "text"

    modality = detect_modality(source)
    use_path = is_local_url(url) and not force_base64
    abs_path = str(p.resolve())

    if modality == "image":
        payload: dict[str, Any] = {}
        if use_path:
            payload["image_path"] = abs_path
        else:
            payload["image_base64"] = read_file_base64(p)
        if vision_budget is not None:
            payload["vision_token_budget"] = int(vision_budget)
        return payload, "image"

    if modality == "audio":
        payload = {}
        if use_path:
            payload["audio_path"] = abs_path
        else:
            payload["audio_base64"] = read_file_base64(p)
        return payload, "audio"

    if modality == "video":
        payload = {}
        if use_path:
            payload["video_path"] = abs_path
        else:
            payload["video_base64"] = read_file_base64(p)
        if video_fps is not None:
            payload["video_fps"] = float(video_fps)
        if video_max_frames is not None:
            payload["video_max_frames"] = int(video_max_frames)
        if video_token_budget is not None:
            payload["video_token_budget"] = int(video_token_budget)
        return payload, "video"

    # Text file
    try:
        text = p.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise QuartzCLIError(f"Failed to read text file {source}: {exc}") from exc
    return {"text": text}, "text"


def get_image_size(path: Path) -> tuple[int, int] | None:
    """Return `(width, height)` via PIL if installed, else lightweight stdlib header parser."""
    try:
        from PIL import Image  # type: ignore

        with Image.open(path) as img:
            return img.size
    except Exception:
        pass

    try:
        with path.open("rb") as f:
            head = f.read(32)
            # PNG
            if len(head) >= 24 and head[:8] == b"\x89PNG\r\n\x1a\n":
                w, h = struct.unpack(">II", head[16:24])
                return int(w), int(h)
            # GIF
            if len(head) >= 10 and head[:6] in (b"GIF87a", b"GIF89a"):
                w, h = struct.unpack("<HH", head[6:10])
                return int(w), int(h)
            # BMP
            if len(head) >= 26 and head[:2] == b"BM":
                w, h = struct.unpack("<ii", head[18:26])
                return abs(int(w)), abs(int(h))
            # JPEG
            if len(head) >= 2 and head[:2] == b"\xff\xd8":
                f.seek(2)
                while True:
                    b = f.read(1)
                    if not b:
                        break
                    while b == b"\xff":
                        b = f.read(1)
                    if not b:
                        break
                    marker = b[0]
                    if marker in (
                        0xC0,
                        0xC1,
                        0xC2,
                        0xC3,
                        0xC5,
                        0xC6,
                        0xC7,
                        0xC9,
                        0xCA,
                        0xCB,
                        0xCD,
                        0xCE,
                        0xCF,
                    ):
                        seg = f.read(7)
                        if len(seg) == 7:
                            h, w = struct.unpack(">HH", seg[3:7])
                            return int(w), int(h)
                        break
                    elif marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
                        continue
                    else:
                        sz_bytes = f.read(2)
                        if len(sz_bytes) < 2:
                            break
                        sz = struct.unpack(">H", sz_bytes)[0]
                        f.seek(max(0, sz - 2), os.SEEK_CUR)
    except OSError:
        return None
    return None


def norm_to_pixel_box(box: Sequence[float], width: int, height: int) -> list[int]:
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    px1 = max(0, min(width, int(round(x1 * width))))
    py1 = max(0, min(height, int(round(y1 * height))))
    px2 = max(0, min(width, int(round(x2 * width))))
    py2 = max(0, min(height, int(round(y2 * height))))
    if px2 < px1:
        px1, px2 = px2, px1
    if py2 < py1:
        py1, py2 = py2, py1
    return [px1, py1, px2, py2]


def annotate_box_image(
    src_path: Path,
    out_path: Path,
    box_norm: Sequence[float],
    label: str,
    present_prob: float,
    iou_conf: float | None = None,
    needs_escalation: bool = False,
) -> list[int]:
    """Draw a crisp labeled bounding box onto `src_path` and write `out_path` using PIL."""
    try:
        from PIL import Image, ImageDraw, ImageFont  # type: ignore
    except ImportError as exc:
        raise QuartzCLIError(
            "Pillow (`PIL`) is required for `--out` image annotation. "
            "Install `pillow` or run via an environment with Pillow."
        ) from exc

    with Image.open(src_path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        px1, py1, px2, py2 = norm_to_pixel_box(box_norm, w, h)
        draw = ImageDraw.Draw(rgb)

        if present_prob < 0.4:
            color = (235, 75, 85)
        elif needs_escalation or present_prob < 0.7:
            color = (245, 175, 35)
        else:
            color = (16, 210, 140)

        stroke = max(2, min(6, min(w, h) // 180))
        # Subtle dark halo behind rectangle for contrast on bright backgrounds
        halo_pad = 1
        draw.rectangle(
            [
                max(0, px1 - halo_pad),
                max(0, py1 - halo_pad),
                min(w - 1, px2 + halo_pad),
                min(h - 1, py2 + halo_pad),
            ],
            outline=(15, 18, 24),
            width=stroke + 2,
        )
        draw.rectangle([px1, py1, px2, py2], outline=color, width=stroke)

        badge_parts = [label.strip() or "object", f"P={present_prob:.2f}"]
        if iou_conf is not None:
            badge_parts.append(f"IoU={iou_conf:.2f}")
        badge_text = "  ".join(badge_parts)

        font = ImageFont.load_default()
        try:
            tb = draw.textbbox((0, 0), badge_text, font=font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
        except AttributeError:
            tw, th = len(badge_text) * 6, 11

        pad_x, pad_y = 6, 4
        pill_w = tw + pad_x * 2
        pill_h = th + pad_y * 2
        tx = max(0, min(px1, max(0, w - pill_w)))
        ty = py1 - pill_h - 2
        if ty < 0:
            ty = min(max(0, py1 + 2), max(0, h - pill_h))

        draw.rectangle(
            [tx, ty, min(w - 1, tx + pill_w), min(h - 1, ty + pill_h)],
            fill=(15, 18, 24),
        )
        draw.rectangle(
            [tx, ty, min(w - 1, tx + pill_w), min(h - 1, ty + pill_h)],
            outline=color,
            width=1,
        )
        draw.text((tx + pad_x, ty + pad_y), badge_text, fill=(248, 250, 252), font=font)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        rgb.save(out_path)
        return [px1, py1, px2, py2]


def crop_box_image(
    src_path: Path, crop_path: Path, box_norm: Sequence[float]
) -> list[int]:
    """Crop the predicted bounding box from `src_path` and write `crop_path` using PIL."""
    try:
        from PIL import Image  # type: ignore
    except ImportError as exc:
        raise QuartzCLIError(
            "Pillow (`PIL`) is required for `--crop`. Install `pillow` or run via an environment with Pillow."
        ) from exc

    with Image.open(src_path) as im:
        w, h = im.size
        px1, py1, px2, py2 = norm_to_pixel_box(box_norm, w, h)
        if px2 <= px1:
            px2 = min(w, px1 + 1)
            px1 = max(0, px2 - 1)
        if py2 <= py1:
            py2 = min(h, py1 + 1)
            py1 = max(0, py2 - 1)
        cropped = im.crop((px1, py1, px2, py2))
        crop_path.parent.mkdir(parents=True, exist_ok=True)
        cropped.save(crop_path)
        return [px1, py1, px2, py2]


def extract_video_frames(
    video_path: Path, out_dir: Path, fps: float, max_frames: int
) -> list[tuple[int, float, Path]]:
    """Extract up to `max_frames` frames at `fps` into `out_dir` using ffmpeg (or cv2 fallback)."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        pattern = str(out_dir / "frame_%06d.png")
        cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(video_path),
            "-vf",
            f"fps={fps}",
            "-frames:v",
            str(max_frames),
            pattern,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise QuartzCLIError(
                f"ffmpeg frame extraction failed: {res.stderr.strip()}"
            )
        frames = sorted(out_dir.glob("frame_*.png"))
        return [(idx, idx / max(fps, 1e-6), fpath) for idx, fpath in enumerate(frames)]

    try:
        import cv2  # type: ignore
    except ImportError as exc:
        raise QuartzCLIError(
            "Video frame extraction requires `ffmpeg` or OpenCV (`cv2`), neither of which was found."
        ) from exc

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise QuartzCLIError(f"Failed to open video via cv2: {video_path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(src_fps / max(fps, 1e-6))))
    results: list[tuple[int, float, Path]] = []
    frame_idx = 0
    saved = 0
    try:
        while saved < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % step == 0:
                fpath = out_dir / f"frame_{saved + 1:06d}.png"
                cv2.imwrite(str(fpath), frame)
                results.append((saved, frame_idx / src_fps, fpath))
                saved += 1
            frame_idx += 1
    finally:
        cap.release()
    return results


def assemble_video_from_frames(frames_dir: Path, out_video: Path, fps: float) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise QuartzCLIError("`--out-video` requires `ffmpeg` in PATH.")
    out_video.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-framerate",
        str(max(fps, 0.1)),
        "-i",
        str(frames_dir / "annot_%06d.png"),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(out_video),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        # Fallback to mpeg4 if libx264 is unavailable in local ffmpeg build
        cmd_fb = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-framerate",
            str(max(fps, 0.1)),
            "-i",
            str(frames_dir / "annot_%06d.png"),
            "-c:v",
            "mpeg4",
            str(out_video),
        ]
        res2 = subprocess.run(cmd_fb, capture_output=True, text=True)
        if res2.returncode != 0:
            raise QuartzCLIError(
                f"ffmpeg video assembly failed: {res.stderr.strip() or res2.stderr.strip()}"
            )


def clip_media_span(
    src_path: Path, out_path: Path, start_sec: float, end_sec: float
) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise QuartzCLIError("`--clip` requires `ffmpeg` in PATH.")
    if end_sec <= start_sec:
        raise QuartzCLIError(
            f"Invalid clip time span: {start_sec:.2f}s .. {end_sec:.2f}s"
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{max(0.0, start_sec):.3f}",
        "-to",
        f"{end_sec:.3f}",
        "-i",
        str(src_path),
        "-c",
        "copy",
        str(out_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        cmd_re = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{max(0.0, start_sec):.3f}",
            "-to",
            f"{end_sec:.3f}",
            "-i",
            str(src_path),
            str(out_path),
        ]
        res2 = subprocess.run(cmd_re, capture_output=True, text=True)
        if res2.returncode != 0:
            raise QuartzCLIError(
                f"ffmpeg clip failed: {res.stderr.strip() or res2.stderr.strip()}"
            )


# ---------------------------------------------------------------------------
# HTTP Client for Live Quartz Server
# ---------------------------------------------------------------------------


class QuartzClient:
    def __init__(self, base_url: str, timeout: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers: dict[str, str] = {"Accept": "application/json"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8", errors="replace")
                err_json = json.loads(body)
                msg = err_json.get("error", body)
            except Exception:
                msg = body or str(exc)
            raise QuartzCLIError(
                f"HTTP {exc.code} from {method} {path}: {msg}"
            ) from exc
        except urllib.error.URLError as exc:
            raise QuartzCLIError(
                f"Cannot reach Quartz server at {self.base_url} ({exc.reason}). "
                f"Start one with `qz daemon start --model <path>` or pass `--url <addr>`."
            ) from exc

    def health(self, timeout: float = 3.0) -> dict[str, Any]:
        return self._request_json("GET", "/health", timeout=timeout)

    def is_healthy(self, timeout: float = 1.5) -> bool:
        try:
            h = self.health(timeout=timeout)
            return h.get("status") == "ok"
        except QuartzCLIError:
            return False

    def models(self) -> dict[str, Any]:
        return self._request_json("GET", "/v1/models")

    def create_context(self, media: dict[str, Any]) -> dict[str, Any]:
        return self._request_json("POST", "/v1/contexts", media)

    def append_context(self, context_id: str, media: dict[str, Any]) -> dict[str, Any]:
        cid = urllib.parse.quote(context_id, safe="")
        return self._request_json("POST", f"/v1/contexts/{cid}/append", media)

    def delete_context(self, context_id: str) -> dict[str, Any]:
        cid = urllib.parse.quote(context_id, safe="")
        return self._request_json("DELETE", f"/v1/contexts/{cid}")

    def decide(self, request_body: dict[str, Any]) -> dict[str, Any]:
        return self._request_json("POST", "/v1/decide", request_body)

    def escalate(self, request_body: dict[str, Any]) -> dict[str, Any]:
        return self._request_json("POST", "/v1/escalate", request_body)

    def chat_completions(self, request_body: dict[str, Any]) -> dict[str, Any]:
        req = dict(request_body)
        req["stream"] = False
        return self._request_json("POST", "/v1/chat/completions", req)

    def chat_completions_stream(
        self,
        request_body: dict[str, Any],
        on_delta: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """
        Stream SSE chunks from `POST /v1/chat/completions` (`stream: true`).
        Returns an aggregated dict containing `text`, `chunks`, `model`, and `quartz` metadata.
        """
        req_payload = dict(request_body)
        req_payload["stream"] = True
        url = f"{self.base_url}/v1/chat/completions"
        data = json.dumps(req_payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
            method="POST",
        )
        text_parts: list[str] = []
        quartz_meta: dict[str, Any] = {}
        model_id = req_payload.get("model") or ""
        chunk_id = ""
        usage: dict[str, Any] = {}
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                ctype = (resp.headers.get("Content-Type") or "").lower()
                if "application/json" in ctype:
                    # Server returned non-streaming JSON
                    obj = json.loads(resp.read().decode("utf-8"))
                    content = (
                        obj.get("choices", [{}])[0]
                        .get("message", {})
                        .get("content", "")
                        if obj.get("choices")
                        else ""
                    )
                    if content and on_delta:
                        on_delta(content)
                    return {
                        "id": obj.get("id", ""),
                        "model": obj.get("model", ""),
                        "text": content,
                        "usage": obj.get("usage", {}),
                        "quartz": obj.get("quartz", {}),
                        "raw": obj,
                    }

                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or line.startswith(":"):
                        continue
                    if not line.startswith("data:"):
                        continue
                    payload_str = line[5:].strip()
                    if payload_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(payload_str)
                    except json.JSONDecodeError:
                        continue
                    chunk_id = chunk.get("id", chunk_id)
                    model_id = chunk.get("model", model_id)
                    if "quartz" in chunk and isinstance(chunk["quartz"], dict):
                        quartz_meta.update(chunk["quartz"])
                    if "usage" in chunk and isinstance(chunk["usage"], dict):
                        usage.update(chunk["usage"])
                    choices = chunk.get("choices") or []
                    if choices:
                        delta = choices[0].get("delta") or {}
                        piece = delta.get("content")
                        if piece:
                            text_parts.append(piece)
                            if on_delta:
                                on_delta(piece)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise QuartzCLIError(
                f"HTTP {exc.code} from POST /v1/chat/completions: {body}"
            ) from exc
        except urllib.error.URLError as exc:
            raise QuartzCLIError(
                f"Cannot reach Quartz server at {self.base_url} ({exc.reason})."
            ) from exc

        return {
            "id": chunk_id,
            "model": model_id,
            "text": "".join(text_parts),
            "usage": usage,
            "quartz": quartz_meta,
        }


# ---------------------------------------------------------------------------
# Local Daemon Management (`~/.cache/quartz/daemon.json`)
# ---------------------------------------------------------------------------


def cache_dir() -> Path:
    custom = os.environ.get("QUARTZ_CACHE_DIR")
    if custom:
        return Path(custom)
    xdg = os.environ.get("XDG_CACHE_HOME")
    if xdg:
        return Path(xdg) / "quartz"
    return Path.home() / ".cache" / "quartz"


def daemon_state_path() -> Path:
    custom = os.environ.get("QUARTZ_DAEMON_FILE")
    if custom:
        return Path(custom)
    return cache_dir() / "daemon.json"


def context_aliases_path() -> Path:
    return cache_dir() / "contexts.json"


def save_context_alias(name: str, context_id: str, url: str) -> None:
    p = context_aliases_path()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        data: dict[str, Any] = {}
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
        data[name] = {"context_id": context_id, "url": url, "updated_at": time.time()}
        p.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except OSError:
        pass


def resolve_context_id(ctx_ref: str | None) -> str | None:
    if not ctx_ref:
        return None
    p = context_aliases_path()
    if p.exists():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if (
                ctx_ref in data
                and isinstance(data[ctx_ref], dict)
                and data[ctx_ref].get("context_id")
            ):
                return str(data[ctx_ref]["context_id"])
        except Exception:
            pass
    return ctx_ref


def find_repo_root() -> Path:
    # python/src/quartz/qz.py -> parents[3] is repo root
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "rust" / "Cargo.toml").exists() or (
            parent / "rust" / "target"
        ).exists():
            return parent
    return Path.cwd()


def find_quartz_binary() -> Path:
    env_bin = os.environ.get("QUARTZ_BIN")
    if env_bin:
        p = Path(env_bin)
        if p.exists():
            return p
    root = find_repo_root()
    candidates = [
        root / "rust" / "target" / "release" / "quartz",
        root / "rust" / "target" / "debug" / "quartz",
    ]
    for cand in candidates:
        if cand.exists() and os.access(cand, os.X_OK):
            return cand
    found = shutil.which("quartz")
    if found:
        return Path(found)
    return candidates[0]


def url_to_bind_addr(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 8080)
    return f"{host}:{port}"


def build_serve_command(
    *,
    model: str | Path,
    bind: str = "127.0.0.1:8080",
    backend: str = "auto",
    model_id: str | None = None,
    tokenizer: str | Path | None = None,
    threads: int | None = None,
    binary: str | Path | None = None,
) -> list[str]:
    """Construct the exact CLI argv for `quartz serve`."""
    bin_path = str(binary) if binary is not None else str(find_quartz_binary())
    cmd: list[str] = [bin_path]
    if threads is not None:
        cmd.extend(["--threads", str(threads)])
    cmd.extend(["serve", "--model", str(model), "--bind", bind, "--backend", backend])
    if model_id:
        cmd.extend(["--model-id", model_id])
    if tokenizer:
        cmd.extend(["--tokenizer", str(tokenizer)])
    return cmd


def is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def read_daemon_state() -> dict[str, Any] | None:
    p = daemon_state_path()
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def write_daemon_state(state: dict[str, Any]) -> None:
    p = daemon_state_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(state, indent=2), encoding="utf-8")


def clear_daemon_state() -> None:
    p = daemon_state_path()
    try:
        if p.exists():
            p.unlink()
    except OSError:
        pass


def start_daemon(
    *,
    model: str,
    url: str,
    backend: str = "auto",
    bind: str | None = None,
    model_id: str | None = None,
    tokenizer: str | None = None,
    threads: int | None = None,
    timeout: float = 60.0,
) -> dict[str, Any]:
    """Launch `quartz serve` in the background, persist `~/.cache/quartz/daemon.json`, and wait for `/health`."""
    bind_addr = bind or url_to_bind_addr(url)
    target_url = f"http://{bind_addr}" if not url.startswith("http") else url
    if bind:
        target_url = f"http://{bind_addr}"

    client = QuartzClient(target_url)
    if client.is_healthy(timeout=1.0):
        existing = read_daemon_state() or {}
        health = client.health()
        return {
            "already_running": True,
            "url": target_url,
            "pid": existing.get("pid"),
            "health": health,
        }

    bin_path = find_quartz_binary()
    if not bin_path.exists():
        raise QuartzCLIError(
            f"Quartz server binary not found at {bin_path}. "
            f"Build with `cargo build --release` in `rust/` or set `QUARTZ_BIN`."
        )

    model_path = Path(model).expanduser().resolve()
    if not model_path.exists():
        raise QuartzCLIError(f"Model file not found: {model_path}")

    cmd = build_serve_command(
        model=model_path,
        bind=bind_addr,
        backend=backend,
        model_id=model_id,
        tokenizer=tokenizer,
        threads=threads,
        binary=bin_path,
    )

    cdir = cache_dir()
    cdir.mkdir(parents=True, exist_ok=True)
    log_path = cdir / "daemon.log"

    with log_path.open("ab") as log_file:
        proc = subprocess.Popen(
            cmd,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )

    state = {
        "pid": proc.pid,
        "url": target_url,
        "bind": bind_addr,
        "model": str(model_path),
        "backend": backend,
        "binary": str(bin_path),
        "log_file": str(log_path),
        "started_at": time.time(),
        "cmd": cmd,
    }
    write_daemon_state(state)

    deadline = time.time() + timeout
    while time.time() < deadline:
        rc = proc.poll()
        if rc is not None:
            clear_daemon_state()
            tail = ""
            try:
                tail = "\n".join(
                    log_path.read_text(encoding="utf-8", errors="replace").splitlines()[
                        -15:
                    ]
                )
            except OSError:
                pass
            raise QuartzCLIError(
                f"Local `quartz serve` exited immediately with code {rc}.\n{tail}".strip()
            )
        if client.is_healthy(timeout=1.0):
            health = client.health()
            return {
                "already_running": False,
                "url": target_url,
                "pid": proc.pid,
                "state": state,
                "health": health,
            }
        time.sleep(0.25)

    raise QuartzCLIError(
        f"Timed out waiting {timeout:.0f}s for local `quartz serve` on {target_url} (log: {log_path})."
    )


def stop_daemon(timeout: float = 5.0) -> dict[str, Any]:
    state = read_daemon_state()
    if not state:
        return {"stopped": False, "reason": "no managed daemon found"}
    pid = int(state.get("pid") or 0)
    if not is_pid_alive(pid):
        clear_daemon_state()
        return {
            "stopped": False,
            "pid": pid,
            "reason": "process was not running (cleaned stale state)",
        }

    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        clear_daemon_state()
        return {"stopped": True, "pid": pid}

    deadline = time.time() + timeout
    while time.time() < deadline:
        if not is_pid_alive(pid):
            clear_daemon_state()
            return {"stopped": True, "pid": pid, "url": state.get("url")}
        time.sleep(0.1)

    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    clear_daemon_state()
    return {"stopped": True, "pid": pid, "forced": True, "url": state.get("url")}


def ensure_client(args: argparse.Namespace) -> QuartzClient:
    """Return a connected `QuartzClient`, auto-starting a local daemon if `--model`/`--local` is set."""
    url = args.url
    client = QuartzClient(url)
    model = getattr(args, "model", None)
    local_flag = getattr(args, "local", False)

    if model or local_flag:
        if not client.is_healthy(timeout=1.0):
            if not model:
                # Check if daemon.json has a previous model path we can reuse
                prev = read_daemon_state() or {}
                model = prev.get("model") or os.environ.get("QUARTZ_MODEL")
            if not model:
                raise QuartzCLIError(
                    "`--local` requires `--model <path>` (or `QUARTZ_MODEL`) when no server is running."
                )
            if not getattr(args, "json", False):
                print(
                    f"[qz] Launching local `quartz serve` on {url_to_bind_addr(url)}...",
                    file=sys.stderr,
                )
            start_daemon(
                model=model,
                url=url,
                backend=getattr(args, "backend", "auto"),
            )
    return client


# ---------------------------------------------------------------------------
# Decision Request Builder & Rich Renderers
# ---------------------------------------------------------------------------


def build_decision_request(
    args: argparse.Namespace,
    *,
    schema: list[dict[str, Any]],
    media: dict[str, Any] | None = None,
    context_id: str | None = None,
) -> dict[str, Any]:
    req: dict[str, Any] = {
        "media": media or {},
        "schema": schema,
        "abstain_threshold": float(args.abstain_threshold),
        "max_loops": int(args.max_loops),
    }
    resolved_ctx = resolve_context_id(context_id)
    if resolved_ctx:
        req["context_id"] = resolved_ctx
    if getattr(args, "readout", None):
        req["readout"] = args.readout
    if getattr(args, "decision_temp", None) is not None:
        req["decision_temperature"] = float(args.decision_temp)
    if getattr(args, "cascade", None) is not None:
        req["cascade_conf_threshold"] = float(args.cascade)
    if getattr(args, "cascade_tokens", None) is not None:
        req["cascade_max_tokens"] = int(args.cascade_tokens)
    if getattr(args, "cascade_think", None):
        req["cascade_reasoning_effort"] = str(args.cascade_think)
    if getattr(args, "cascade_tools", False):
        req["cascade_tools"] = True
    if getattr(args, "tier3_url", None):
        req["cascade_tier3_url"] = str(args.tier3_url)
    if getattr(args, "tier3_model", None):
        req["cascade_tier3_model"] = str(args.tier3_model)
    if getattr(args, "tier3_threshold", None) is not None:
        req["cascade_tier3_threshold"] = float(args.tier3_threshold)
    if getattr(args, "zoom", False):
        req["box_zoom"] = True
    if getattr(args, "tiled", False):
        req["box_tiled"] = True
    return req


def render_meta_footer(resp: dict[str, Any], st: Style) -> str:
    bits: list[str] = []
    if "latency_ms" in resp:
        bits.append(f"latency={fmt_ms(resp.get('latency_ms'))}")
    if "num_prefill_tokens" in resp:
        bits.append(f"tokens={resp['num_prefill_tokens']}")
    if "loops_executed" in resp:
        bits.append(f"loops={resp['loops_executed']}")
    if "prefix_cache_hit" in resp:
        bits.append(f"cache={'hit' if resp['prefix_cache_hit'] else 'miss'}")
    if resp.get("cascade_escalated"):
        bits.append("cascade=S1->S2")
    if "lm_head_faulted" in resp:
        bits.append(f"lm_head_faulted={str(resp['lm_head_faulted']).lower()}")
    if resp.get("backend"):
        bits.append(f"backend={resp['backend']}")
    return st.dim("  ".join(bits))


def render_categorical_field(
    field_id: str,
    field: dict[str, Any],
    st: Style,
    *,
    header: str | None = None,
) -> list[str]:
    lines: list[str] = []
    decision = str(field.get("decision", "ABSTAIN"))
    needs_esc = bool(field.get("needs_escalation", False))
    abstained = needs_esc or decision.upper() == "ABSTAIN"
    title = header or field_id

    if abstained:
        badge = st.bold_yellow(f"⚠ ABSTAIN / ESCALATE")
        best = field.get("best_option")
        suffix = f" {st.dim(f'(top={best})')}" if best else ""
        lines.append(f"{st.bold(title)}  {badge}{suffix}")
    else:
        badge = st.bold_green(f"✓ DECIDED: {decision}")
        lines.append(f"{st.bold(title)}  {badge}")

    probs: dict[str, float] = field.get("probs") or {}
    cis: dict[str, list[float]] = field.get("credible_intervals_95") or {}
    ordered = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    max_lbl = max((len(k) for k, _ in ordered), default=4)

    for opt, p in ordered:
        bar = prob_bar(p, 20)
        ci = cis.get(opt)
        ci_str = f"  95% CI [{ci[0]:.2f}, {ci[1]:.2f}]" if ci and len(ci) == 2 else ""
        is_winner = (opt == decision) and not abstained
        lbl = opt.ljust(max_lbl)
        if is_winner:
            lines.append(
                f"  {st.bold_green(lbl)}  {st.green(bar)}  {st.bold(f'{p * 100:5.1f}%')}{st.dim(ci_str)}"
            )
        else:
            lines.append(f"  {lbl}  {st.dim(bar)}  {p * 100:5.1f}%{st.dim(ci_str)}")

    conf = field.get("confidence")
    epistemic = field.get("epistemic_uncertainty")
    ev = field.get("evidence_strength")
    stats: list[str] = []
    if conf is not None:
        stats.append(f"conf={conf:.3f}")
    if epistemic is not None:
        stats.append(f"epistemic={epistemic:.3f}")
    if ev is not None:
        stats.append(f"evidence={ev:.2f}")
    if stats:
        lines.append("  " + st.dim("  ".join(stats)))
    return lines


def render_score_field(
    field_id: str, field: dict[str, Any], st: Style, *, header: str | None = None
) -> list[str]:
    lines: list[str] = []
    exp = float(field.get("expected_score", 0.0))
    ci = field.get("expected_score_ci_95") or [exp, exp]
    needs_esc = bool(field.get("needs_escalation", False))
    decision = str(field.get("decision", ""))
    title = header or field_id

    if needs_esc or decision.upper() == "ABSTAIN":
        badge = st.bold_yellow(
            f"⚠ {exp:.2f}  95% CI [{ci[0]:.2f}, {ci[1]:.2f}] (ABSTAIN)"
        )
    else:
        badge = (
            st.bold_cyan(f"★ {exp:.2f}")
            + st.dim(f"  95% CI [{ci[0]:.2f}, {ci[1]:.2f}]")
            + f"  (mode={decision})"
        )
    lines.append(f"{st.bold(title)}  {badge}")

    probs: dict[str, float] = field.get("probs") or {}
    cis: dict[str, list[float]] = field.get("credible_intervals_95") or {}

    # Sort numeric keys naturally if possible
    def _sort_key(item: tuple[str, float]) -> tuple[int, float, str]:
        try:
            return (0, float(item[0]), item[0])
        except ValueError:
            return (1, 0.0, item[0])

    ordered = sorted(probs.items(), key=_sort_key)
    max_lbl = max((len(k) for k, _ in ordered), default=2)
    for lvl, p in ordered:
        bar = prob_bar(p, 20)
        lci = cis.get(lvl)
        ci_str = f"  [{lci[0]:.2f}, {lci[1]:.2f}]" if lci and len(lci) == 2 else ""
        lbl = lvl.ljust(max_lbl)
        if lvl == decision and not needs_esc:
            lines.append(
                f"  {st.bold_cyan(lbl)}  {st.cyan(bar)}  {st.bold(f'{p * 100:5.1f}%')}{st.dim(ci_str)}"
            )
        else:
            lines.append(f"  {lbl}  {st.dim(bar)}  {p * 100:5.1f}%{st.dim(ci_str)}")

    epistemic = field.get("epistemic_uncertainty")
    conf = field.get("confidence")
    if conf is not None or epistemic is not None:
        parts = []
        if conf is not None:
            parts.append(f"conf={conf:.3f}")
        if epistemic is not None:
            parts.append(f"epistemic={epistemic:.3f}")
        lines.append("  " + st.dim("  ".join(parts)))
    return lines


def render_multi_choice_field(
    field_id: str,
    field: dict[str, Any],
    st: Style,
    *,
    threshold: float = 0.5,
    header: str | None = None,
) -> list[str]:
    lines: list[str] = []
    probs: dict[str, float] = field.get("probs") or {}
    cis: dict[str, list[float]] = field.get("credible_intervals_95") or {}
    esc_map: dict[str, bool] = field.get("needs_escalation") or {}
    ordered = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    active = [k for k, p in ordered if p >= threshold]
    title = header or field_id

    if active:
        summary = st.bold_green(", ".join(active))
    else:
        summary = st.dim("(none above threshold)")
    lines.append(f"{st.bold(title)}  tags>={threshold:.2f}: {summary}")

    max_lbl = max((len(k) for k, _ in ordered), default=4)
    for lbl_raw, p in ordered:
        bar = prob_bar(p, 20)
        ci = cis.get(lbl_raw)
        ci_str = f"  95% CI [{ci[0]:.2f}, {ci[1]:.2f}]" if ci and len(ci) == 2 else ""
        flag = " ⚠" if esc_map.get(lbl_raw) else ""
        lbl = lbl_raw.ljust(max_lbl)
        if p >= threshold:
            lines.append(
                f"  {st.bold_green('✓')} {st.bold_green(lbl)}  {st.green(bar)}  {st.bold(f'{p * 100:5.1f}%')}{st.dim(ci_str)}{st.yellow(flag)}"
            )
        else:
            lines.append(
                f"  {st.dim('·')} {st.dim(lbl)}  {st.dim(bar)}  {st.dim(f'{p * 100:5.1f}%')}{st.dim(ci_str)}{st.yellow(flag)}"
            )
    return lines


def render_box_field(
    field_id: str,
    field: dict[str, Any],
    st: Style,
    *,
    image_size: tuple[int, int] | None = None,
    header: str | None = None,
) -> list[str]:
    box = field.get("box") or [0.0, 0.0, 0.0, 0.0]
    p = float(field.get("present_prob", 0.0))
    iou = field.get("iou_conf")
    needs_esc = bool(field.get("needs_escalation", False))
    title = header or field_id
    badge = st.bold_yellow("⚠ LOW CONF") if needs_esc else st.bold_green("✓ FOUND")
    iou_str = f"  iou_conf={iou:.3f}" if iou is not None else ""
    lines = [
        f"{st.bold(title)}  {badge}  present={p * 100:.1f}%{iou_str}",
        f"  norm:  [{box[0]:.4f}, {box[1]:.4f}, {box[2]:.4f}, {box[3]:.4f}]",
    ]
    if image_size:
        px = norm_to_pixel_box(box, image_size[0], image_size[1])
        lines.append(
            f"  pixel: [{px[0]}, {px[1]}, {px[2]}, {px[3]}]  ({image_size[0]}x{image_size[1]})"
        )
    return lines


def render_text_span_field(
    field_id: str, field: dict[str, Any], st: Style, *, header: str | None = None
) -> list[str]:
    p = float(field.get("present_prob", 0.0))
    s = int(field.get("start_char", 0))
    e = int(field.get("end_char", 0))
    txt = str(field.get("text", ""))
    needs_esc = bool(field.get("needs_escalation", False))
    title = header or field_id
    badge = st.bold_yellow("⚠ UNCERTAIN") if needs_esc else st.bold_green("✓ SPAN")
    return [
        f"{st.bold(title)}  {badge}  present={p * 100:.1f}%  chars=[{s}:{e}]",
        f"  {st.cyan('\"' + txt + '\"')}",
    ]


def render_time_span_field(
    field_id: str, field: dict[str, Any], st: Style, *, header: str | None = None
) -> list[str]:
    p = float(field.get("present_prob", 0.0))
    s = float(field.get("start_sec", 0.0))
    e = float(field.get("end_sec", 0.0))
    needs_esc = bool(field.get("needs_escalation", False))
    title = header or field_id
    badge = st.bold_yellow("⚠ UNCERTAIN") if needs_esc else st.bold_green("✓ TIME SPAN")
    return [
        f"{st.bold(title)}  {badge}  {st.bold_cyan(fmt_timestamp(s))} – {st.bold_cyan(fmt_timestamp(e))}  "
        + st.dim(f"({s:.2f}s–{e:.2f}s, present={p * 100:.1f}%)")
    ]


def render_any_field(
    field_id: str,
    field: dict[str, Any],
    st: Style,
    *,
    image_size: tuple[int, int] | None = None,
    threshold: float = 0.5,
) -> list[str]:
    ftype = str(field.get("type", "")).lower()
    if ftype == "score" or "expected_score" in field:
        return render_score_field(field_id, field, st)
    if ftype == "multi_choice" or (isinstance(field.get("needs_escalation"), dict)):
        return render_multi_choice_field(field_id, field, st, threshold=threshold)
    if ftype == "box" or "box" in field:
        return render_box_field(field_id, field, st, image_size=image_size)
    if ftype == "text_span" or "start_char" in field:
        return render_text_span_field(field_id, field, st)
    if ftype == "time_span" or "start_sec" in field:
        return render_time_span_field(field_id, field, st)
    return render_categorical_field(field_id, field, st)


def render_context_response(
    resp: dict[str, Any], st: Style, *, label: str = "CONTEXT", name: str | None = None
) -> str:
    cid = resp.get("context_id", "")
    name_tag = f"  ({st.cyan(name)})" if name else ""
    lines = [
        f"{st.bold_green('✓ ' + label)}  {st.bold(cid)}{name_tag}",
        f"  tokens={resp.get('total_tokens', 0):,}  blocks={resp.get('num_blocks', 0):,}  "
        f"ingest={fmt_ms(resp.get('ingest_ms'))}",
        f"  memory: hot={fmt_bytes(resp.get('hot_tier_bytes', 0))}  "
        f"cold={fmt_bytes(resp.get('cold_tier_bytes', 0))}  "
        f"sliding={fmt_bytes(resp.get('sliding_ring_bytes', 0))}",
    ]
    return "\n".join(lines)


def emit_json(obj: Any) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=False))


# ---------------------------------------------------------------------------
# Subcommand Handlers
# ---------------------------------------------------------------------------


def cmd_status(args: argparse.Namespace) -> int:
    st = make_style(args.no_color)
    client = QuartzClient(args.url)
    daemon = read_daemon_state()
    daemon_alive = bool(daemon and is_pid_alive(int(daemon.get("pid") or 0)))

    try:
        health = client.health(timeout=3.0)
        models = client.models()
        reachable = True
    except QuartzCLIError as exc:
        if args.json:
            emit_json(
                {
                    "reachable": False,
                    "url": args.url,
                    "error": str(exc),
                    "daemon": daemon,
                    "daemon_alive": daemon_alive,
                }
            )
            return 1
        print(f"{st.bold_red('✗ OFFLINE')}  {args.url}")
        if daemon:
            state_str = "running" if daemon_alive else "stopped/stale"
            print(
                f"  managed daemon: pid={daemon.get('pid')} ({state_str})  model={daemon.get('model')}"
            )
        print(f"  {st.dim(str(exc))}")
        return 1

    if args.json:
        emit_json(
            {
                "reachable": reachable,
                "url": args.url,
                "health": health,
                "models": models,
                "daemon": daemon,
                "daemon_alive": daemon_alive,
            }
        )
        return 0

    print(f"{st.bold_green('● ONLINE')}  {st.bold(args.url)}")
    print(
        f"  model={st.bold_cyan(str(health.get('model', '-')))}  "
        f"backend={health.get('backend', '-')}  quant={health.get('quant_mode', '-')}"
    )
    print(
        f"  layers={health.get('num_layers', '-')}  hidden={health.get('hidden_size', '-')}  "
        f"mtp_steps={health.get('mtp_steps', '-')}"
    )
    data = models.get("data") or []
    if data:
        caps = data[0].get("capabilities") or {}
        mods = ", ".join(caps.get("modalities") or [])
        qtypes = ", ".join(caps.get("question_types") or [])
        if mods:
            print(f"  modalities: {mods}")
        if qtypes:
            print(f"  question_types: {st.dim(qtypes)}")
    if daemon:
        d_status = st.green("running") if daemon_alive else st.yellow("stale")
        print(
            f"  managed daemon: pid={daemon.get('pid')} ({d_status})  log={daemon.get('log_file')}"
        )
    return 0


def cmd_daemon(args: argparse.Namespace) -> int:
    st = make_style(args.no_color)
    action = args.daemon_cmd

    if action == "start":
        model = args.model or os.environ.get("QUARTZ_MODEL")
        if not model:
            raise QuartzCLIError(
                "`qz daemon start` requires `--model <path>` (or `QUARTZ_MODEL`)."
            )
        res = start_daemon(
            model=model,
            url=args.url,
            backend=args.backend,
            bind=args.bind,
            model_id=args.model_id,
            tokenizer=args.tokenizer,
            threads=args.threads,
            timeout=args.timeout,
        )
        if args.json:
            emit_json(res)
            return 0
        h = res.get("health") or {}
        if res.get("already_running"):
            print(
                f"{st.bold_green('● ALREADY RUNNING')}  {res['url']}  model={h.get('model', '-')}"
            )
        else:
            print(
                f"{st.bold_green('✓ STARTED')}  pid={res['pid']}  url={res['url']}  "
                f"model={st.bold_cyan(str(h.get('model', '-')))}  backend={h.get('backend', '-')}"
            )
            if res.get("state", {}).get("log_file"):
                print(f"  log: {st.dim(res['state']['log_file'])}")
        return 0

    if action == "status":
        state = read_daemon_state()
        if not state:
            if args.json:
                emit_json({"running": False, "managed": False, "state": None})
            else:
                print(
                    f"{st.yellow('○ NOT RUNNING')}  no managed daemon in {daemon_state_path()}"
                )
            return 1
        pid = int(state.get("pid") or 0)
        alive = is_pid_alive(pid)
        url = str(state.get("url") or args.url)
        health = None
        if alive:
            try:
                health = QuartzClient(url).health(timeout=2.0)
            except QuartzCLIError:
                health = None
        if args.json:
            emit_json(
                {
                    "running": alive and health is not None,
                    "alive": alive,
                    "state": state,
                    "health": health,
                }
            )
            return 0 if alive else 1
        badge = (
            st.bold_green("● RUNNING")
            if (alive and health)
            else st.bold_yellow("○ STOPPED / UNHEALTHY")
        )
        print(f"{badge}  pid={pid}  url={url}")
        print(f"  model={state.get('model')}  backend={state.get('backend')}")
        if health:
            print(
                f"  health: status={health.get('status')}  layers={health.get('num_layers')}  quant={health.get('quant_mode')}"
            )
        print(f"  log: {st.dim(str(state.get('log_file', '')))}")
        return 0 if alive else 1

    if action == "stop":
        res = stop_daemon()
        if args.json:
            emit_json(res)
            return 0
        if res.get("stopped"):
            print(f"{st.bold_green('✓ STOPPED')}  pid={res.get('pid')}")
        else:
            print(f"{st.yellow('○')} {res.get('reason', 'not running')}")
        return 0

    raise QuartzCLIError(f"Unknown daemon action: {action}")


def cmd_box(args: argparse.Namespace) -> int:
    st = make_style(args.no_color)
    client = ensure_client(args)
    src_path = Path(args.target)
    if not src_path.exists():
        raise QuartzCLIError(f"File not found: {args.target}")

    modality = detect_modality(args.target)
    if modality == "video":
        budget = int(args.budget) if args.budget is not None else 140
        fps = float(args.fps)
        max_frames = int(args.max_frames)
        with tempfile.TemporaryDirectory(prefix="qz_vid_") as tmp:
            tmp_dir = Path(tmp)
            frames = extract_video_frames(
                src_path, tmp_dir, fps=fps, max_frames=max_frames
            )
            if not frames:
                raise QuartzCLIError(f"No frames extracted from video: {args.target}")
            annot_dir = tmp_dir / "annot"
            if args.out_video:
                annot_dir.mkdir(parents=True, exist_ok=True)

            for idx, t_sec, fpath in frames:
                media = {
                    "image_base64": read_file_base64(fpath),
                    "vision_token_budget": budget,
                }
                req = build_decision_request(
                    args,
                    schema=[{"id": "target", "type": "box", "question": args.query}],
                    media=media,
                )
                resp = client.decide(req)
                field = (resp.get("decisions") or {}).get("target") or {}
                box = field.get("box") or [0.0, 0.0, 0.0, 0.0]
                size = get_image_size(fpath)
                px_box = norm_to_pixel_box(box, size[0], size[1]) if size else None
                present_prob = float(field.get("present_prob", 0.0))
                iou_conf = field.get("iou_conf")
                needs_esc = bool(field.get("needs_escalation", False))

                if args.out_video:
                    annotate_box_image(
                        fpath,
                        annot_dir / f"annot_{idx + 1:06d}.png",
                        box,
                        args.query,
                        present_prob,
                        iou_conf,
                        needs_esc,
                    )

                rec: dict[str, Any] = {
                    "frame": idx,
                    "time_sec": round(t_sec, 3),
                    "present_prob": present_prob,
                    "box": box,
                    "pixel_box": px_box,
                    "needs_escalation": needs_esc,
                    "latency_ms": resp.get("latency_ms"),
                }
                if iou_conf is not None:
                    rec["iou_conf"] = iou_conf
                print(json.dumps(rec, ensure_ascii=False), flush=True)

            if args.out_video:
                assemble_video_from_frames(annot_dir, Path(args.out_video), fps=fps)
                if not args.json:
                    print(
                        f"[qz] Saved annotated video -> {args.out_video}",
                        file=sys.stderr,
                    )
        return 0

    # Image grounding mode
    budget = int(args.budget) if args.budget is not None else 560
    media, _ = build_media_payload(
        args.target, url=args.url, vision_budget=budget, allow_stdin=False
    )
    req = build_decision_request(
        args,
        schema=[{"id": "target", "type": "box", "question": args.query}],
        media=media,
    )
    resp = client.decide(req)
    field = (resp.get("decisions") or {}).get("target") or {}
    box = field.get("box") or [0.0, 0.0, 0.0, 0.0]
    size = get_image_size(src_path)
    px_box = norm_to_pixel_box(box, size[0], size[1]) if size else None
    present_prob = float(field.get("present_prob", 0.0))
    iou_conf = field.get("iou_conf")
    needs_esc = bool(field.get("needs_escalation", False))

    if args.out:
        px_box = annotate_box_image(
            src_path,
            Path(args.out),
            box,
            args.query,
            present_prob,
            iou_conf,
            needs_esc,
        )
    if args.crop:
        px_box = crop_box_image(src_path, Path(args.crop), box)

    if args.json:
        out = dict(resp)
        out["box"] = box
        out["pixel_box"] = px_box
        if size:
            out["image_size"] = list(size)
        if args.out:
            out["annotated_path"] = args.out
        if args.crop:
            out["crop_path"] = args.crop
        emit_json(out)
        return 0

    for line in render_box_field(
        "target", field, st, image_size=size, header=args.query
    ):
        print(line)
    if args.out:
        print(f"  saved box image: {st.cyan(args.out)}")
    if args.crop:
        print(f"  saved crop:      {st.cyan(args.crop)}")
    print("  " + render_meta_footer(resp, st))
    return 0


def parse_csv_options(opt_values: list[str]) -> list[str]:
    out: list[str] = []
    for raw in opt_values:
        for item in raw.split(","):
            s = item.strip()
            if s:
                out.append(s)
    if not out:
        raise QuartzCLIError("At least one option must be provided.")
    return out


def cmd_decide(args: argparse.Namespace) -> int:
    st = make_style(args.no_color)
    client = ensure_client(args)
    options = parse_csv_options(args.options)
    media, _ = build_media_payload(
        args.input,
        url=args.url,
        vision_budget=args.budget,
        allow_stdin=(args.context is None),
    )
    req = build_decision_request(
        args,
        schema=[
            {
                "id": "decision",
                "type": args.type,
                "question": args.question,
                "options": options,
            }
        ],
        media=media,
        context_id=args.context,
    )
    resp = client.decide(req)
    escalate_resp: dict[str, Any] | None = None

    if args.escalate and resp.get("needs_escalation"):
        esc_req: dict[str, Any] = {
            "decision": req,
            "max_rationale_tokens": int(args.max_rationale_tokens),
        }
        escalate_resp = client.escalate(esc_req)
        if isinstance(escalate_resp.get("decision"), dict):
            resp = escalate_resp["decision"]

    if args.json:
        if escalate_resp is not None:
            emit_json(escalate_resp)
        else:
            emit_json(resp)
        return 0

    field = (resp.get("decisions") or {}).get("decision") or {}
    for line in render_categorical_field("decision", field, st, header=args.question):
        print(line)
    print("  " + render_meta_footer(resp, st))

    if escalate_resp and escalate_resp.get("rationale"):
        rat = escalate_resp["rationale"]
        print("")
        print(st.bold_yellow("↳ System-2 Escalation Rationale"))
        print(f"  {rat.get('text', '').strip()}")
        rat_meta = f"tokens={rat.get('completion_tokens', 0)}  decode={rat.get('decode_tok_s', 0.0):.1f} tok/s  latency={fmt_ms(rat.get('latency_ms'))}"
        print("  " + st.dim(rat_meta))
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    st = make_style(args.no_color)
    client = ensure_client(args)
    media, _ = build_media_payload(
        args.input,
        url=args.url,
        vision_budget=args.budget,
        allow_stdin=(args.context is None),
    )
    req = build_decision_request(
        args,
        schema=[
            {
                "id": "check",
                "type": "choice",
                "question": args.predicate,
                "options": ["yes", "no"],
            }
        ],
        media=media,
        context_id=args.context,
    )
    resp = client.decide(req)
    field = (resp.get("decisions") or {}).get("check") or {}
    decision = str(field.get("decision", "ABSTAIN")).strip()
    needs_esc = bool(field.get("needs_escalation", False)) or bool(
        resp.get("needs_escalation", False)
    )

    if needs_esc or decision.upper() == "ABSTAIN":
        exit_code = 2
    elif decision.lower() == "yes":
        exit_code = 0
    elif decision.lower() == "no":
        exit_code = 1
    else:
        exit_code = 2

    if args.json:
        out = dict(resp)
        out["exit_code"] = exit_code
        emit_json(out)
        return exit_code

    if not args.quiet:
        probs = field.get("probs") or {}
        pyes = float(probs.get("yes", 0.0))
        if exit_code == 0:
            print(
                f"{st.bold_green('✓ YES')}  ({pyes * 100:.1f}%)  {st.dim(fmt_ms(resp.get('latency_ms')))}"
            )
        elif exit_code == 1:
            pno = float(probs.get("no", 1.0 - pyes))
            print(
                f"{st.bold_red('✗ NO')}   ({pno * 100:.1f}%)  {st.dim(fmt_ms(resp.get('latency_ms')))}"
            )
        else:
            print(
                f"{st.bold_yellow('⚠ ABSTAIN')}  (yes={pyes * 100:.1f}%)  {st.dim(fmt_ms(resp.get('latency_ms')))}"
            )
    return exit_code


def cmd_filter(args: argparse.Namespace) -> int:
    client = ensure_client(args)
    items: list[str] = list(args.paths)
    if not items and not sys.stdin.isatty():
        items = [line.rstrip("\r\n") for line in sys.stdin if line.strip()]
    if not items:
        return 0

    min_conf = float(args.min_conf)
    results: list[dict[str, Any]] = []

    for item in items:
        if args.lines:
            media: dict[str, Any] = {"text": item}
        else:
            media, _ = build_media_payload(
                item,
                url=args.url,
                vision_budget=args.budget,
                allow_stdin=False,
            )
        req = build_decision_request(
            args,
            schema=[
                {
                    "id": "match",
                    "type": "choice",
                    "question": args.predicate,
                    "options": ["yes", "no"],
                }
            ],
            media=media,
        )
        resp = client.decide(req)
        field = (resp.get("decisions") or {}).get("match") or {}
        probs = field.get("probs") or {}
        p_yes = float(probs.get("yes", 0.0))
        decision = str(field.get("decision", "ABSTAIN"))
        matched = (p_yes >= min_conf) and (decision.upper() != "ABSTAIN")
        if args.invert:
            matched = not matched

        rec = {
            "item": item,
            "match": matched,
            "prob_yes": p_yes,
            "decision": decision,
            "latency_ms": resp.get("latency_ms"),
        }
        results.append(rec)

        if not args.json and matched:
            if args.show_conf:
                print(f"{p_yes:.3f}\t{item}", flush=True)
            else:
                print(item, flush=True)

    if args.json:
        emit_json(
            {
                "predicate": args.predicate,
                "min_conf": min_conf,
                "matches": [r for r in results if r["match"]],
                "results": results,
            }
        )
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    st = make_style(args.no_color)
    client = ensure_client(args)
    levels = parse_csv_options([args.scale])
    media, _ = build_media_payload(
        args.input,
        url=args.url,
        vision_budget=args.budget,
        allow_stdin=(args.context is None),
    )
    req = build_decision_request(
        args,
        schema=[
            {"id": "score", "type": "score", "question": args.rubric, "options": levels}
        ],
        media=media,
        context_id=args.context,
    )
    resp = client.decide(req)
    if args.json:
        emit_json(resp)
        return 0
    field = (resp.get("decisions") or {}).get("score") or {}
    for line in render_score_field("score", field, st, header=args.rubric):
        print(line)
    print("  " + render_meta_footer(resp, st))
    return 0


def cmd_tag(args: argparse.Namespace) -> int:
    st = make_style(args.no_color)
    client = ensure_client(args)
    labels = parse_csv_options(args.labels)
    media, _ = build_media_payload(
        args.input,
        url=args.url,
        vision_budget=args.budget,
        allow_stdin=(args.context is None),
    )
    req = build_decision_request(
        args,
        schema=[
            {
                "id": "tags",
                "type": "multi_choice",
                "question": args.question,
                "options": labels,
            }
        ],
        media=media,
        context_id=args.context,
    )
    resp = client.decide(req)
    if args.json:
        emit_json(resp)
        return 0
    field = (resp.get("decisions") or {}).get("tags") or {}
    for line in render_multi_choice_field(
        "tags", field, st, threshold=float(args.threshold), header=args.question
    ):
        print(line)
    print("  " + render_meta_footer(resp, st))
    return 0


def cmd_span(args: argparse.Namespace) -> int:
    st = make_style(args.no_color)
    client = ensure_client(args)
    media, modality = build_media_payload(
        args.input,
        url=args.url,
        video_fps=args.fps,
        video_max_frames=args.max_frames,
        allow_stdin=(args.context is None),
    )
    if args.span_type:
        field_type = args.span_type
    elif modality in ("audio", "video"):
        field_type = "time_span"
    else:
        field_type = "text_span"

    req = build_decision_request(
        args,
        schema=[{"id": "span", "type": field_type, "question": args.query}],
        media=media,
        context_id=args.context,
    )
    resp = client.decide(req)
    field = (resp.get("decisions") or {}).get("span") or {}

    if args.clip:
        if field_type != "time_span":
            raise QuartzCLIError(
                "`--clip` is only supported for audio/video `time_span` queries."
            )
        if not args.input or args.input == "-":
            raise QuartzCLIError("`--clip` requires a local audio/video file input.")
        clip_media_span(
            Path(args.input),
            Path(args.clip),
            float(field.get("start_sec", 0.0)),
            float(field.get("end_sec", 0.0)),
        )

    if args.json:
        out = dict(resp)
        if args.clip:
            out["clip_path"] = args.clip
        emit_json(out)
        return 0

    if field_type == "time_span":
        for line in render_time_span_field("span", field, st, header=args.query):
            print(line)
        if args.clip:
            print(f"  saved clip: {st.cyan(args.clip)}")
    else:
        for line in render_text_span_field("span", field, st, header=args.query):
            print(line)
    print("  " + render_meta_footer(resp, st))
    return 0


def load_schema_file(path: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load a Quartz schema JSON file (supports array, `{schema: [...]}`, or OpenAI `{questions: [...]}`)."""
    p = Path(path)
    if not p.exists():
        raise QuartzCLIError(f"Schema file not found: {path}")
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise QuartzCLIError(f"Invalid schema JSON in {path}: {exc}") from exc

    extras: dict[str, Any] = {}
    if isinstance(raw, list):
        fields_raw = raw
    elif isinstance(raw, dict):
        if isinstance(raw.get("schema"), list):
            fields_raw = raw["schema"]
        elif isinstance(raw.get("questions"), list):
            fields_raw = raw["questions"]
        else:
            raise QuartzCLIError(
                f"Schema JSON object must contain a `schema` or `questions` list: {path}"
            )
        for k in (
            "abstain_threshold",
            "max_loops",
            "readout",
            "top_k_blocks",
            "logit_temperature",
        ):
            if k in raw and raw[k] is not None:
                extras[k] = raw[k]
    else:
        raise QuartzCLIError(f"Schema JSON must be an array or object: {path}")

    normalized: list[dict[str, Any]] = []
    for idx, item in enumerate(fields_raw):
        if not isinstance(item, dict):
            raise QuartzCLIError(f"Schema entry #{idx} must be a JSON object.")
        fid = str(item.get("id") or item.get("name") or f"field_{idx}")
        qtype = str(item.get("type") or "choice")
        if qtype == "predicate":
            ftype = "noul"
            opts = ["no", "yes"]
        else:
            ftype = qtype
            opts_raw = (
                item.get("options") or item.get("choices") or item.get("levels") or []
            )
            opts = [str(x) for x in opts_raw]
        question = str(item.get("question") or item.get("instructions") or fid)
        entry: dict[str, Any] = {
            "id": fid,
            "type": ftype,
            "question": question,
            "options": opts,
        }
        if item.get("modality"):
            entry["modality"] = str(item["modality"])
        normalized.append(entry)

    if not normalized:
        raise QuartzCLIError(f"Schema contains zero fields: {path}")
    return normalized, extras


def cmd_analyze(args: argparse.Namespace) -> int:
    st = make_style(args.no_color)
    client = ensure_client(args)
    schema, extras = load_schema_file(args.schema)
    media, modality = build_media_payload(
        args.input,
        url=args.url,
        vision_budget=args.budget,
        allow_stdin=(args.context is None),
    )
    req = build_decision_request(
        args, schema=schema, media=media, context_id=args.context
    )
    for k, v in extras.items():
        req.setdefault(k, v)

    resp = client.decide(req)
    if args.json:
        emit_json(resp)
        return 0

    img_size = (
        get_image_size(Path(args.input))
        if (args.input and modality == "image")
        else None
    )
    esc_badge = (
        st.bold_yellow("⚠ ESCALATION FLAGGED")
        if resp.get("needs_escalation")
        else st.bold_green("✓ ALL CLEAR")
    )
    print(f"{st.bold('Quartz Analysis')}  ({len(schema)} fields, 1 pass)  {esc_badge}")
    print(st.dim("─" * 60))

    decisions: dict[str, Any] = resp.get("decisions") or {}
    # Preserve schema field order first, then any extra keys
    seen: set[str] = set()
    ordered_ids = [f["id"] for f in schema if f["id"] in decisions]
    for fid in decisions:
        if fid not in ordered_ids:
            ordered_ids.append(fid)

    for fid in ordered_ids:
        seen.add(fid)
        for line in render_any_field(fid, decisions[fid], st, image_size=img_size):
            print(line)
        print("")

    print(render_meta_footer(resp, st))
    return 0


def cmd_ctx(args: argparse.Namespace) -> int:
    st = make_style(args.no_color)
    client = ensure_client(args)
    action = args.ctx_cmd

    if action == "mount":
        target = args.path
        if target != "-" and Path(target).is_dir():
            exts = None
            if args.ext:
                exts = {
                    e if e.startswith(".") else f".{e}"
                    for e in parse_csv_options([args.ext])
                }
            text, nfiles = collect_directory_text(
                Path(target), max_files=int(args.max_files), extensions=exts
            )
            media: dict[str, Any] = {"text": text}
            if not args.json:
                print(
                    st.dim(f"[qz] Packed {nfiles} files from {target}"), file=sys.stderr
                )
        else:
            media, _ = build_media_payload(
                target,
                url=args.url,
                vision_budget=args.budget,
                video_fps=args.fps,
                video_max_frames=args.max_frames,
                allow_stdin=True,
            )
        resp = client.create_context(media)
        if args.name and resp.get("context_id"):
            save_context_alias(args.name, str(resp["context_id"]), args.url)
        if args.json:
            out = dict(resp)
            if args.name:
                out["name"] = args.name
            emit_json(out)
            return 0
        print(render_context_response(resp, st, label="MOUNTED", name=args.name))
        return 0

    if action == "append":
        cid = resolve_context_id(args.context_id)
        assert cid is not None
        media, _ = build_media_payload(
            args.path,
            url=args.url,
            vision_budget=args.budget,
            allow_stdin=True,
        )
        resp = client.append_context(cid, media)
        if args.json:
            emit_json(resp)
            return 0
        print(render_context_response(resp, st, label="APPENDED"))
        return 0

    if action == "rm":
        cid = resolve_context_id(args.context_id)
        assert cid is not None
        resp = client.delete_context(cid)
        if args.json:
            emit_json(resp)
            return 0
        if resp.get("deleted"):
            print(f"{st.bold_green('✓ REMOVED')}  {cid}")
        else:
            print(f"{st.yellow('○ NOT FOUND')}  {cid}")
        return 0

    raise QuartzCLIError(f"Unknown ctx subcommand: {action}")


def _run_chat_turn(
    client: QuartzClient,
    messages: list[dict[str, str]],
    *,
    context_id: str | None,
    max_tokens: int,
    temperature: float | None,
    use_mtp: bool,
    reasoning_effort: str | None,
    stream: bool,
    as_json: bool,
    st: Style,
) -> dict[str, Any]:
    req: dict[str, Any] = {
        "messages": messages,
        "max_tokens": int(max_tokens),
        "stream": bool(stream),
        "use_mtp": bool(use_mtp),
    }
    resolved_ctx = resolve_context_id(context_id)
    if resolved_ctx:
        req["context_id"] = resolved_ctx
    if temperature is not None:
        req["temperature"] = float(temperature)
    if reasoning_effort:
        req["reasoning_effort"] = reasoning_effort

    t0 = time.perf_counter()
    if stream and not as_json:

        def _write(chunk: str) -> None:
            sys.stdout.write(chunk)
            sys.stdout.flush()

        res = client.chat_completions_stream(req, on_delta=_write)
        if res.get("text") and not res["text"].endswith("\n"):
            sys.stdout.write("\n")
            sys.stdout.flush()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        q = res.get("quartz") or {}
        lat = q.get("latency_ms", elapsed_ms)
        usage = res.get("usage") or {}
        ctoks = usage.get("completion_tokens")
        tok_s = (ctoks / (lat / 1000.0)) if (ctoks and lat and lat > 0) else None
        meta_parts = [f"latency={fmt_ms(lat)}"]
        if tok_s is not None:
            meta_parts.append(f"{tok_s:.1f} tok/s")
        if "verify_steps" in q:
            meta_parts.append(f"verify={q['verify_steps']}")
        if "mtp_draft_accepted" in q:
            meta_parts.append(f"mtp_accepted={q['mtp_draft_accepted']}")
        if "lru_hit_rate" in q:
            meta_parts.append(f"lru={q['lru_hit_rate'] * 100:.0f}%")
        print(st.dim("  [" + "  ".join(meta_parts) + "]"), file=sys.stderr)
        return res

    raw = client.chat_completions(req)
    if as_json:
        emit_json(raw)
        return raw

    text = ""
    choices = raw.get("choices") or []
    if choices:
        text = (choices[0].get("message") or {}).get("content", "")
    print(text)
    q = raw.get("quartz") or {}
    usage = raw.get("usage") or {}
    lat = q.get("latency_ms")
    ctoks = usage.get("completion_tokens")
    meta_parts = [f"latency={fmt_ms(lat)}"]
    if ctoks is not None:
        meta_parts.append(f"tokens={ctoks}")
        if lat and lat > 0:
            meta_parts.append(f"{ctoks / (lat / 1000.0):.1f} tok/s")
    if "verify_steps" in q:
        meta_parts.append(f"verify={q['verify_steps']}")
    if "mtp_draft_accepted" in q:
        meta_parts.append(f"mtp_accepted={q['mtp_draft_accepted']}")
    print(st.dim("  [" + "  ".join(meta_parts) + "]"), file=sys.stderr)
    return {"text": text, "raw": raw, "quartz": q, "usage": usage}


def cmd_chat(args: argparse.Namespace) -> int:
    st = make_style(args.no_color)
    client = ensure_client(args)
    messages: list[dict[str, str]] = []
    if args.system:
        messages.append({"role": "system", "content": args.system})
    messages.append({"role": "user", "content": args.prompt})

    want_stream = (not args.no_stream) and (not args.json)
    _run_chat_turn(
        client,
        messages,
        context_id=args.context,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        use_mtp=(not args.no_mtp),
        reasoning_effort=args.reasoning_effort,
        stream=want_stream,
        as_json=args.json,
        st=st,
    )
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    st = make_style(args.no_color)
    client = ensure_client(args)

    # Positional handling: `qz ask [file|-] "<question>"`
    if len(args.ask_args) == 1:
        source: str | None = None
        question = args.ask_args[0]
    elif len(args.ask_args) == 2:
        source = args.ask_args[0]
        question = args.ask_args[1]
    else:
        raise QuartzCLIError('Usage: qz ask [file|-] "<question>" [-c <ctx_id>]')

    media, modality = build_media_payload(
        source,
        url=args.url,
        allow_stdin=(args.context is None and source is None),
    )

    can_fast_span = (
        (not args.chat)
        and (modality in ("text", "none"))
        and (bool(media.get("text")) or bool(args.context))
    )

    if can_fast_span:
        req = build_decision_request(
            args,
            schema=[{"id": "answer", "type": "text_span", "question": question}],
            media=media,
            context_id=args.context,
        )
        resp = client.decide(req)
        field = (resp.get("decisions") or {}).get("answer") or {}
        span_text = str(field.get("text", "")).strip()
        present = float(field.get("present_prob", 0.0))
        confident = (
            (not field.get("needs_escalation"))
            and (not resp.get("needs_escalation"))
            and bool(span_text)
            and present >= 0.5
        )

        if confident:
            if args.json:
                emit_json({"mode": "system1_text_span", "decision": resp})
                return 0
            print(
                st.bold_green("⚡ System-1 Extract")
                + st.dim(
                    f"  (present={present * 100:.1f}%, chars=[{field.get('start_char', 0)}:{field.get('end_char', 0)}])"
                )
            )
            print(span_text)
            print("  " + render_meta_footer(resp, st))
            return 0
        elif not args.json:
            print(
                st.dim(
                    f"[qz] System-1 span uncertain (present={present * 100:.1f}%); escalating to System-2 chat..."
                ),
                file=sys.stderr,
            )

    # Fallback / explicit `--chat`: System-2 chat completion
    prompt = question
    if media.get("text") and not args.context:
        prompt = f"Context:\n{media['text']}\n\nQuestion: {question}"

    want_stream = (not args.no_stream) and (not args.json) and sys.stdout.isatty()
    _run_chat_turn(
        client,
        [{"role": "user", "content": prompt}],
        context_id=args.context,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        use_mtp=True,
        reasoning_effort=None,
        stream=want_stream,
        as_json=args.json,
        st=st,
    )
    return 0


# ---------------------------------------------------------------------------
# Interactive Split-Brain REPL (`qz repl`)
# ---------------------------------------------------------------------------


REPL_HELP = """\
Split-Brain REPL Commands:
  System-1 (instant calibrated heads over mounted context / media):
    /decide <question> -o <opt1,opt2,...>   Calibrated decision with 95% CIs
    /check <predicate>                      Boolean yes/no gate
    /score <rubric> [--scale 1,2,3,4,5]     Expected numeric score + 95% CI
    /tag <question> --labels <a,b,c,...>    Multi-label independent probabilities
    /span <query>                           Extract text_span or time_span
    /box <query> [--out f.png] [img_path]   Bounding box grounding

  Context & Session:
    /ctx                                    Show active context
    /ctx mount <path_or_dir>                Mount file/dir into sparse ContextHandle
    /ctx append <path>                      Append chunk to active context
    /ctx rm                                 Delete active context on server
    /clear                                  Clear System-2 chat history
    /help                                   Show this help
    /quit                                   Exit REPL

  Anything else -> System-2 Chat Completion over the same mounted context!
"""


def run_repl_session(
    args: argparse.Namespace,
    client: QuartzClient,
    *,
    input_lines: Iterable[str] | None = None,
) -> int:
    st = make_style(args.no_color)
    ctx_id = resolve_context_id(args.context)
    mounted_path: str | None = args.file
    mounted_modality = detect_modality(args.file) if args.file else "none"
    history: list[dict[str, str]] = []

    if args.file and not ctx_id:
        p = Path(args.file)
        if not p.exists():
            raise QuartzCLIError(f"File not found: {args.file}")
        if p.is_dir():
            text, _ = collect_directory_text(p)
            media: dict[str, Any] = {"text": text}
        else:
            media, mounted_modality = build_media_payload(
                args.file, url=args.url, allow_stdin=False
            )
        ctx_resp = client.create_context(media)
        ctx_id = str(ctx_resp["context_id"])
        print(render_context_response(ctx_resp, st, label="MOUNTED"))

    interactive = input_lines is None and sys.stdin.isatty()
    if interactive:
        print(
            st.bold_cyan("Quartz Split-Brain REPL")
            + st.dim("  (/help for System-1 commands, plain text for System-2 chat)")
        )

    def _next_lines() -> Iterable[str]:
        if input_lines is not None:
            for ln in input_lines:
                yield ln
            return
        while True:
            try:
                if interactive:
                    prompt_ctx = f"[{ctx_id}] " if ctx_id else ""
                    ln = input(f"{st.cyan('qz')} {st.dim(prompt_ctx)}> ")
                else:
                    ln = sys.stdin.readline()
                    if ln == "":
                        break
                    ln = ln.rstrip("\r\n")
                yield ln
            except EOFError:
                break
            except KeyboardInterrupt:
                print("")
                continue

    for raw_line in _next_lines():
        line = raw_line.strip()
        if not line:
            continue

        if line.startswith("/"):
            try:
                tokens = shlex.split(line)
            except ValueError as exc:
                print(st.red(f"Parse error: {exc}"))
                continue
            cmd = tokens[0].lower()
            rest = tokens[1:]

            if cmd in ("/quit", "/exit", "/q"):
                break
            if cmd in ("/help", "/?"):
                print(REPL_HELP)
                continue
            if cmd == "/clear":
                history.clear()
                print(st.dim("Chat history cleared."))
                continue

            try:
                if cmd == "/ctx":
                    if not rest:
                        print(
                            f"context_id={ctx_id or '(none)'}  source={mounted_path or '(none)'}"
                        )
                    elif rest[0] == "mount" and len(rest) >= 2:
                        p = Path(rest[1])
                        if p.is_dir():
                            txt, _ = collect_directory_text(p)
                            m: dict[str, Any] = {"text": txt}
                            mounted_modality = "text"
                        else:
                            m, mounted_modality = build_media_payload(
                                rest[1], url=args.url, allow_stdin=False
                            )
                        r = client.create_context(m)
                        ctx_id = str(r["context_id"])
                        mounted_path = rest[1]
                        print(render_context_response(r, st, label="MOUNTED"))
                    elif rest[0] == "append" and len(rest) >= 2:
                        if not ctx_id:
                            print(
                                st.yellow(
                                    "No active context; use `/ctx mount <path>` first."
                                )
                            )
                        else:
                            m, _ = build_media_payload(
                                rest[1], url=args.url, allow_stdin=False
                            )
                            r = client.append_context(ctx_id, m)
                            print(render_context_response(r, st, label="APPENDED"))
                    elif rest[0] in ("rm", "delete"):
                        if not ctx_id:
                            print(st.dim("No active context."))
                        else:
                            client.delete_context(ctx_id)
                            print(st.green(f"✓ Removed {ctx_id}"))
                            ctx_id = None
                            mounted_path = None
                    elif rest[0] == "clear":
                        ctx_id = None
                        mounted_path = None
                        print(st.dim("Detached active context."))
                    else:
                        print(
                            st.yellow(
                                "Usage: /ctx [mount <path> | append <path> | rm | clear]"
                            )
                        )
                    continue

                if cmd == "/decide":
                    rp = argparse.ArgumentParser(prog="/decide", add_help=False)
                    rp.add_argument("question")
                    rp.add_argument("-o", "--options", action="append", required=False)
                    rp.add_argument("opts_pos", nargs="?")
                    rargs = rp.parse_args(rest)
                    opts_src = rargs.options or (
                        [rargs.opts_pos] if rargs.opts_pos else []
                    )
                    if not opts_src:
                        print(st.yellow('Usage: /decide "<question>" -o opt1,opt2'))
                        continue
                    opts = parse_csv_options(opts_src)
                    req = build_decision_request(
                        args,
                        schema=[
                            {
                                "id": "decision",
                                "type": "choice",
                                "question": rargs.question,
                                "options": opts,
                            }
                        ],
                        context_id=ctx_id,
                    )
                    resp = client.decide(req)
                    for l in render_categorical_field(
                        "decision",
                        (resp.get("decisions") or {}).get("decision") or {},
                        st,
                        header=rargs.question,
                    ):
                        print(l)
                    print("  " + render_meta_footer(resp, st))
                    continue

                if cmd == "/check":
                    pred = " ".join(rest)
                    if not pred:
                        print(st.yellow("Usage: /check <predicate>"))
                        continue
                    req = build_decision_request(
                        args,
                        schema=[
                            {
                                "id": "check",
                                "type": "choice",
                                "question": pred,
                                "options": ["yes", "no"],
                            }
                        ],
                        context_id=ctx_id,
                    )
                    resp = client.decide(req)
                    for l in render_categorical_field(
                        "check",
                        (resp.get("decisions") or {}).get("check") or {},
                        st,
                        header=pred,
                    ):
                        print(l)
                    print("  " + render_meta_footer(resp, st))
                    continue

                if cmd == "/score":
                    rp = argparse.ArgumentParser(prog="/score", add_help=False)
                    rp.add_argument("rubric")
                    rp.add_argument("--scale", default="1,2,3,4,5")
                    rargs = rp.parse_args(rest)
                    levels = parse_csv_options([rargs.scale])
                    req = build_decision_request(
                        args,
                        schema=[
                            {
                                "id": "score",
                                "type": "score",
                                "question": rargs.rubric,
                                "options": levels,
                            }
                        ],
                        context_id=ctx_id,
                    )
                    resp = client.decide(req)
                    for l in render_score_field(
                        "score",
                        (resp.get("decisions") or {}).get("score") or {},
                        st,
                        header=rargs.rubric,
                    ):
                        print(l)
                    print("  " + render_meta_footer(resp, st))
                    continue

                if cmd == "/tag":
                    rp = argparse.ArgumentParser(prog="/tag", add_help=False)
                    rp.add_argument("question")
                    rp.add_argument("-l", "--labels", action="append", required=False)
                    rp.add_argument("--threshold", type=float, default=0.5)
                    rp.add_argument("labels_pos", nargs="?")
                    rargs = rp.parse_args(rest)
                    lsrc = rargs.labels or (
                        [rargs.labels_pos] if rargs.labels_pos else []
                    )
                    if not lsrc:
                        print(st.yellow('Usage: /tag "<question>" --labels a,b,c'))
                        continue
                    labels = parse_csv_options(lsrc)
                    req = build_decision_request(
                        args,
                        schema=[
                            {
                                "id": "tags",
                                "type": "multi_choice",
                                "question": rargs.question,
                                "options": labels,
                            }
                        ],
                        context_id=ctx_id,
                    )
                    resp = client.decide(req)
                    for l in render_multi_choice_field(
                        "tags",
                        (resp.get("decisions") or {}).get("tags") or {},
                        st,
                        threshold=rargs.threshold,
                        header=rargs.question,
                    ):
                        print(l)
                    print("  " + render_meta_footer(resp, st))
                    continue

                if cmd == "/span":
                    query = " ".join(rest)
                    if not query:
                        print(st.yellow("Usage: /span <query>"))
                        continue
                    ftype = (
                        "time_span"
                        if mounted_modality in ("audio", "video")
                        else "text_span"
                    )
                    req = build_decision_request(
                        args,
                        schema=[{"id": "span", "type": ftype, "question": query}],
                        context_id=ctx_id,
                    )
                    resp = client.decide(req)
                    fld = (resp.get("decisions") or {}).get("span") or {}
                    lines_out = (
                        render_time_span_field("span", fld, st, header=query)
                        if ftype == "time_span"
                        else render_text_span_field("span", fld, st, header=query)
                    )
                    for l in lines_out:
                        print(l)
                    print("  " + render_meta_footer(resp, st))
                    continue

                if cmd == "/box":
                    rp = argparse.ArgumentParser(prog="/box", add_help=False)
                    rp.add_argument("query")
                    rp.add_argument("image", nargs="?")
                    rp.add_argument("--out")
                    rp.add_argument("--crop")
                    rp.add_argument("--budget", type=int, default=560)
                    rargs = rp.parse_args(rest)
                    img_path = rargs.image or (
                        mounted_path if mounted_modality == "image" else None
                    )
                    media_box: dict[str, Any] = {}
                    use_ctx = ctx_id
                    size = None
                    if img_path:
                        media_box, _ = build_media_payload(
                            img_path,
                            url=args.url,
                            vision_budget=rargs.budget,
                            allow_stdin=False,
                        )
                        size = get_image_size(Path(img_path))
                        if rargs.image:
                            use_ctx = None
                    req = build_decision_request(
                        args,
                        schema=[
                            {"id": "target", "type": "box", "question": rargs.query}
                        ],
                        media=media_box,
                        context_id=use_ctx,
                    )
                    resp = client.decide(req)
                    fld = (resp.get("decisions") or {}).get("target") or {}
                    if rargs.out and img_path:
                        annotate_box_image(
                            Path(img_path),
                            Path(rargs.out),
                            fld.get("box") or [0, 0, 0, 0],
                            rargs.query,
                            float(fld.get("present_prob", 0.0)),
                            fld.get("iou_conf"),
                            bool(fld.get("needs_escalation", False)),
                        )
                    if rargs.crop and img_path:
                        crop_box_image(
                            Path(img_path),
                            Path(rargs.crop),
                            fld.get("box") or [0, 0, 0, 0],
                        )
                    for l in render_box_field(
                        "target", fld, st, image_size=size, header=rargs.query
                    ):
                        print(l)
                    print("  " + render_meta_footer(resp, st))
                    continue

                print(st.yellow(f"Unknown command: {cmd}  (type /help)"))
            except (SystemExit, QuartzCLIError) as exc:
                if isinstance(exc, QuartzCLIError):
                    print(st.red(f"Error: {exc}"))
            continue

        # Plain text -> System-2 chat over the exact same mounted context
        history.append({"role": "user", "content": line})
        try:
            res = _run_chat_turn(
                client,
                history,
                context_id=ctx_id,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                use_mtp=True,
                reasoning_effort=None,
                stream=interactive,
                as_json=False,
                st=st,
            )
            reply_text = str(res.get("text") or "")
            if reply_text:
                history.append({"role": "assistant", "content": reply_text})
        except QuartzCLIError as exc:
            history.pop()
            print(st.red(f"Error: {exc}"))

    return 0


def cmd_repl(args: argparse.Namespace) -> int:
    client = ensure_client(args)
    return run_repl_session(args, client)


# ---------------------------------------------------------------------------
# Argument Parser Construction
# ---------------------------------------------------------------------------


def add_global_flags(
    parser: argparse.ArgumentParser, *, suppress_defaults: bool = False
) -> None:
    d_url = (
        argparse.SUPPRESS
        if suppress_defaults
        else os.environ.get("QUARTZ_URL", DEFAULT_URL)
    )
    d_model = argparse.SUPPRESS if suppress_defaults else None
    d_local = argparse.SUPPRESS if suppress_defaults else False
    d_backend = argparse.SUPPRESS if suppress_defaults else "auto"
    d_json = argparse.SUPPRESS if suppress_defaults else False
    d_no_color = argparse.SUPPRESS if suppress_defaults else False
    d_readout = argparse.SUPPRESS if suppress_defaults else None
    d_abstain = argparse.SUPPRESS if suppress_defaults else DEFAULT_ABSTAIN_THRESHOLD
    d_loops = argparse.SUPPRESS if suppress_defaults else DEFAULT_MAX_LOOPS

    grp = (
        parser.add_argument_group("Global Quartz options")
        if not suppress_defaults
        else parser
    )
    grp.add_argument(
        "--url",
        default=d_url,
        help=f"Quartz server URL (env QUARTZ_URL, default {DEFAULT_URL})",
    )
    grp.add_argument(
        "--model",
        default=d_model,
        help="Local model path; auto-launches local `quartz serve` if server is down",
    )
    grp.add_argument(
        "--local",
        action="store_true",
        default=d_local,
        help="Auto-launch local `quartz serve` daemon if unreachable",
    )
    grp.add_argument(
        "--backend",
        choices=["auto", "cuda", "cpu"],
        default=d_backend,
        help="Compute backend for local daemon (default: auto)",
    )
    grp.add_argument(
        "--json",
        action="store_true",
        default=d_json,
        help="Emit raw JSON output for machine pipelines",
    )
    grp.add_argument(
        "--no-color",
        action="store_true",
        default=d_no_color,
        help="Disable ANSI color output",
    )
    grp.add_argument(
        "--readout",
        choices=["head", "logit", "ensemble"],
        default=d_readout,
        help="System-1 readout mode",
    )
    grp.add_argument(
        "--decision-temp",
        type=float,
        default=argparse.SUPPRESS if suppress_defaults else None,
        help="Optional System-1 head temperature override",
    )
    grp.add_argument(
        "--cascade",
        type=float,
        default=argparse.SUPPRESS if suppress_defaults else None,
        help="Native S1->S2 cascade confidence threshold (e.g. 0.75)",
    )
    grp.add_argument(
        "--cascade-tokens",
        type=int,
        default=argparse.SUPPRESS if suppress_defaults else None,
        help="Max System-2 CoT tokens when cascade triggers (default 384, or 1024 with thinking)",
    )
    grp.add_argument(
        "--cascade-think",
        choices=["low", "medium", "high"],
        default=argparse.SUPPRESS if suppress_defaults else None,
        help="Enable Gemma 4 native <|think|> reasoning mode on escalated Cascade queries",
    )
    grp.add_argument(
        "--cascade-tools",
        action="store_true",
        default=argparse.SUPPRESS if suppress_defaults else False,
        help="Enable pure-Rust deterministic calc/calendar/timezone tools inside System-2 cascade",
    )
    grp.add_argument(
        "--tier3-url",
        type=str,
        default=argparse.SUPPRESS if suppress_defaults else None,
        help="Optional Tier-3 remote/LAN OpenAI-compatible base URL (escalates only when S1 & S2 disagree or ultra-low conf)",
    )
    grp.add_argument(
        "--tier3-model",
        type=str,
        default=argparse.SUPPRESS if suppress_defaults else None,
        help="Optional Tier-3 model name (default qwen3.8)",
    )
    grp.add_argument(
        "--tier3-threshold",
        type=float,
        default=argparse.SUPPRESS if suppress_defaults else None,
        help="Optional Tier-3 confidence threshold (default 0.45)",
    )
    grp.add_argument(
        "--abstain-threshold",
        type=float,
        default=d_abstain,
        help=f"Abstention threshold (default: {DEFAULT_ABSTAIN_THRESHOLD})",
    )
    grp.add_argument(
        "--max-loops",
        type=int,
        default=d_loops,
        help=f"Adaptive Looped Core iterations T in 1..3 (default: {DEFAULT_MAX_LOOPS})",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qz",
        description="qz — Fast Unix-composable CLI for Quartz System-1 Decisions & System-2 Chat.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_global_flags(parser, suppress_defaults=False)

    sub = parser.add_subparsers(dest="command", metavar="<command>")

    def _sub(name: str, help_text: str, **kwargs: Any) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help_text, **kwargs)
        add_global_flags(p, suppress_defaults=True)
        return p

    # status
    p_status = _sub(
        "status", "Check Quartz server /health, /v1/models, and local daemon status"
    )
    p_status.set_defaults(func=cmd_status)

    # daemon start|status|stop
    p_daemon = _sub("daemon", "Manage a local background `quartz serve` daemon")
    dsub = p_daemon.add_subparsers(dest="daemon_cmd", metavar="<start|status|stop>")
    dsub.required = True

    p_dstart = dsub.add_parser("start", help="Start local `quartz serve` daemon")
    add_global_flags(p_dstart, suppress_defaults=True)
    p_dstart.add_argument(
        "--bind",
        default=None,
        help="Bind address host:port (defaults to --url host:port)",
    )
    p_dstart.add_argument(
        "--model-id", default=None, help="Override advertised model ID"
    )
    p_dstart.add_argument(
        "--tokenizer", default=None, help="Optional external tokenizer.json path"
    )
    p_dstart.add_argument(
        "--threads", type=int, default=None, help="Optional CPU thread count"
    )
    p_dstart.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="Seconds to wait for /health (default: 60)",
    )
    p_dstart.set_defaults(func=cmd_daemon)

    p_dstatus = dsub.add_parser("status", help="Show local managed daemon status")
    add_global_flags(p_dstatus, suppress_defaults=True)
    p_dstatus.set_defaults(func=cmd_daemon)

    p_dstop = dsub.add_parser("stop", help="Stop local managed daemon")
    add_global_flags(p_dstop, suppress_defaults=True)
    p_dstop.set_defaults(func=cmd_daemon)

    # box
    p_box = _sub("box", "System-1 bounding box grounding on images or videos")
    p_box.add_argument("target", help="Path to image or video file")
    p_box.add_argument("query", help="Object / referring expression to locate")
    p_box.add_argument(
        "--budget",
        type=int,
        default=None,
        help="Vision token budget (default: 560 image, 140 video)",
    )
    p_box.add_argument(
        "--zoom",
        action="store_true",
        help="Enable 2-pass coarse-to-fine box zoom on small/medium targets",
    )
    p_box.add_argument(
        "--tiled",
        action="store_true",
        help="Enable 2x2 overlapping quadrant high-res tiling for dense docs & tiny objects",
    )
    p_box.add_argument(
        "--out",
        default=None,
        help="Write annotated image with bounding box & confidence badge",
    )
    p_box.add_argument(
        "--crop", default=None, help="Write cropped bounding box region image"
    )
    p_box.add_argument(
        "--fps", type=float, default=1.0, help="Video sampling FPS (default: 1.0)"
    )
    p_box.add_argument(
        "--max-frames",
        type=int,
        default=16,
        help="Max frames to process for video (default: 16)",
    )
    p_box.add_argument(
        "--out-video",
        default=None,
        help="Write annotated MP4 video (requires PIL + ffmpeg)",
    )
    p_box.set_defaults(func=cmd_box)

    # decide
    p_decide = _sub(
        "decide",
        "System-1 calibrated categorical decision with 95%% credible intervals",
    )
    p_decide.add_argument("question", help="Decision question")
    p_decide.add_argument(
        "input",
        nargs="?",
        default=None,
        help="Input file (text/image/audio/video) or `-` for stdin",
    )
    p_decide.add_argument(
        "-o",
        "--options",
        action="append",
        required=True,
        help="Comma-separated options (repeatable)",
    )
    p_decide.add_argument(
        "-c", "--context", default=None, help="Persistent context_id (or mounted alias)"
    )
    p_decide.add_argument(
        "--type",
        choices=["choice", "noul"],
        default="choice",
        help="Field type (default: choice)",
    )
    p_decide.add_argument(
        "--budget",
        type=int,
        default=None,
        help="Optional vision token budget for images",
    )
    p_decide.add_argument(
        "--escalate",
        action="store_true",
        help="Automatically invoke /v1/escalate if abstained/uncertain",
    )
    p_decide.add_argument(
        "--max-rationale-tokens",
        type=int,
        default=128,
        help="Max System-2 rationale tokens on escalation",
    )
    p_decide.set_defaults(func=cmd_decide)

    # check
    p_check = _sub("check", "Shell-native boolean gate (exit 0=yes, 1=no, 2=abstain)")
    p_check.add_argument("predicate", help="Yes/no predicate to evaluate")
    p_check.add_argument(
        "input", nargs="?", default=None, help="Input file or `-` for stdin"
    )
    p_check.add_argument("-c", "--context", default=None, help="Persistent context_id")
    p_check.add_argument(
        "--budget", type=int, default=None, help="Optional vision token budget"
    )
    p_check.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress human-readable stdout (exit code only)",
    )
    p_check.set_defaults(func=cmd_check)

    # filter
    p_filter = _sub(
        "filter",
        "Filter file paths (or stdin lines with --lines) by a System-1 predicate",
    )
    p_filter.add_argument("predicate", help="Yes/no predicate to evaluate on each item")
    p_filter.add_argument(
        "paths",
        nargs="*",
        help="File paths (or text lines with --lines); reads stdin if omitted",
    )
    p_filter.add_argument(
        "--lines",
        action="store_true",
        help="Treat each input item as raw text instead of a file path",
    )
    p_filter.add_argument(
        "--min-conf",
        type=float,
        default=0.7,
        help="Minimum P(yes) threshold (default: 0.7)",
    )
    p_filter.add_argument(
        "--budget",
        type=int,
        default=None,
        help="Optional vision token budget for image files",
    )
    p_filter.add_argument(
        "-v", "--invert", action="store_true", help="Invert match selection"
    )
    p_filter.add_argument(
        "--show-conf", action="store_true", help="Prefix output lines with P(yes) score"
    )
    p_filter.set_defaults(func=cmd_filter)

    # score
    p_score = _sub("score", "System-1 calibrated numeric rubric score + 95%% CI")
    p_score.add_argument("rubric", help="Scoring rubric / question")
    p_score.add_argument(
        "input", nargs="?", default=None, help="Input file or `-` for stdin"
    )
    p_score.add_argument(
        "--scale",
        default="1,2,3,4,5",
        help="Comma-separated numeric scale (default: 1,2,3,4,5)",
    )
    p_score.add_argument("-c", "--context", default=None, help="Persistent context_id")
    p_score.add_argument(
        "--budget", type=int, default=None, help="Optional vision token budget"
    )
    p_score.set_defaults(func=cmd_score)

    # tag
    p_tag = _sub("tag", "System-1 multi-label independent probabilities + CIs")
    p_tag.add_argument("question", help="Tagging prompt / question")
    p_tag.add_argument(
        "input", nargs="?", default=None, help="Input file or `-` for stdin"
    )
    p_tag.add_argument(
        "-l",
        "--labels",
        action="append",
        required=True,
        help="Comma-separated candidate labels",
    )
    p_tag.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Highlight threshold (default: 0.5)",
    )
    p_tag.add_argument("-c", "--context", default=None, help="Persistent context_id")
    p_tag.add_argument(
        "--budget", type=int, default=None, help="Optional vision token budget"
    )
    p_tag.set_defaults(func=cmd_tag)

    # span
    p_span = _sub("span", "Extract exact text_span or audio/video time_span")
    p_span.add_argument("query", help="What to locate/extract")
    p_span.add_argument(
        "input",
        nargs="?",
        default=None,
        help="Input file (text/audio/video) or `-` for stdin",
    )
    p_span.add_argument("-c", "--context", default=None, help="Persistent context_id")
    p_span.add_argument(
        "--type",
        dest="span_type",
        choices=["text_span", "time_span"],
        default=None,
        help="Force span type",
    )
    p_span.add_argument(
        "--clip", default=None, help="Export matching audio/video clip via ffmpeg"
    )
    p_span.add_argument("--fps", type=float, default=None, help="Optional video FPS")
    p_span.add_argument(
        "--max-frames", type=int, default=None, help="Optional max video frames"
    )
    p_span.set_defaults(func=cmd_span)

    # analyze
    p_analyze = _sub(
        "analyze", "Run a multi-field JSON schema in ONE single-pass /v1/decide call"
    )
    p_analyze.add_argument(
        "input",
        nargs="?",
        default=None,
        help="Input file (text/image/audio/video) or `-` for stdin",
    )
    p_analyze.add_argument("--schema", required=True, help="Path to JSON schema file")
    p_analyze.add_argument(
        "-c", "--context", default=None, help="Persistent context_id"
    )
    p_analyze.add_argument(
        "--budget", type=int, default=None, help="Optional vision token budget"
    )
    p_analyze.set_defaults(func=cmd_analyze)

    # ctx mount|append|rm
    p_ctx = _sub("ctx", "Manage persistent sparse ContextHandles (/v1/contexts)")
    csub = p_ctx.add_subparsers(dest="ctx_cmd", metavar="<mount|append|rm>")
    csub.required = True

    p_cmount = csub.add_parser(
        "mount",
        help="Ingest a file, media, stdin, or directory into a sparse ContextHandle",
    )
    add_global_flags(p_cmount, suppress_defaults=True)
    p_cmount.add_argument("path", help="File, directory, or `-` for stdin")
    p_cmount.add_argument(
        "--name", default=None, help="Optional local alias name for this context"
    )
    p_cmount.add_argument(
        "--budget", type=int, default=None, help="Optional vision token budget"
    )
    p_cmount.add_argument("--fps", type=float, default=None, help="Optional video FPS")
    p_cmount.add_argument(
        "--max-frames", type=int, default=None, help="Optional max video frames"
    )
    p_cmount.add_argument(
        "--max-files",
        type=int,
        default=500,
        help="Max text files when mounting a directory",
    )
    p_cmount.add_argument(
        "--ext",
        default=None,
        help="Comma-separated extension filter for directories (e.g. .py,.rs)",
    )
    p_cmount.set_defaults(func=cmd_ctx)

    p_cappend = csub.add_parser(
        "append", help="Append a file/media/stdin chunk to an existing ContextHandle"
    )
    add_global_flags(p_cappend, suppress_defaults=True)
    p_cappend.add_argument("context_id", help="ContextHandle ID (or local alias)")
    p_cappend.add_argument("path", help="File or `-` for stdin to append")
    p_cappend.add_argument(
        "--budget", type=int, default=None, help="Optional vision token budget"
    )
    p_cappend.set_defaults(func=cmd_ctx)

    p_crm = csub.add_parser("rm", help="Delete a persistent ContextHandle")
    add_global_flags(p_crm, suppress_defaults=True)
    p_crm.add_argument("context_id", help="ContextHandle ID (or local alias)")
    p_crm.set_defaults(func=cmd_ctx)

    # ask
    p_ask = _sub(
        "ask",
        "Smart Q&A: fast System-1 text_span first, auto-escalating to System-2 chat",
    )
    p_ask.add_argument(
        "ask_args",
        nargs="+",
        metavar='[file|-] "<question>"',
        help='Either "<question>" or <file|-> "<question>"',
    )
    p_ask.add_argument("-c", "--context", default=None, help="Persistent context_id")
    p_ask.add_argument(
        "--chat",
        action="store_true",
        help="Skip System-1 span and go directly to System-2 chat",
    )
    p_ask.add_argument(
        "--max-tokens",
        type=int,
        default=256,
        help="Max tokens if using System-2 chat (default: 256)",
    )
    p_ask.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature for System-2 chat",
    )
    p_ask.add_argument(
        "--no-stream", action="store_true", help="Disable SSE token streaming"
    )
    p_ask.set_defaults(func=cmd_ask)

    # chat
    p_chat = _sub("chat", "System-2 chat completion with live SSE token streaming")
    p_chat.add_argument("prompt", help="User prompt")
    p_chat.add_argument("-c", "--context", default=None, help="Persistent context_id")
    p_chat.add_argument("--system", default=None, help="Optional system prompt")
    p_chat.add_argument(
        "--max-tokens",
        type=int,
        default=256,
        help="Max completion tokens (default: 256)",
    )
    p_chat.add_argument(
        "--temperature", type=float, default=None, help="Sampling temperature"
    )
    p_chat.add_argument(
        "--reasoning-effort", default=None, help="Optional reasoning effort hint"
    )
    p_chat.add_argument(
        "--no-mtp", action="store_true", help="Disable MTP speculative decoding"
    )
    p_chat.add_argument(
        "--no-stream", action="store_true", help="Disable SSE token streaming"
    )
    p_chat.set_defaults(func=cmd_chat)

    # repl
    p_repl = _sub(
        "repl", "Interactive Split-Brain REPL (System-1 slash commands + System-2 chat)"
    )
    p_repl.add_argument(
        "file",
        nargs="?",
        default=None,
        help="Optional file/image/dir to mount on startup",
    )
    p_repl.add_argument(
        "-c", "--context", default=None, help="Attach to an existing context_id"
    )
    p_repl.add_argument(
        "--max-tokens",
        type=int,
        default=256,
        help="Max completion tokens for System-2 chat turns",
    )
    p_repl.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature for System-2 chat turns",
    )
    p_repl.set_defaults(func=cmd_repl)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        parser.print_help()
        return 0
    try:
        return int(args.func(args))
    except QuartzCLIError as exc:
        print(f"qz error: {exc}", file=sys.stderr)
        return exc.exit_code
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
