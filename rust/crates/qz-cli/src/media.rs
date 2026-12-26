use anyhow::{Context, Result, bail};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as B64;
use image::{Rgba, RgbaImage};
use serde_json::{Map, Value, json};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;

const IMAGE_EXTS: &[&str] = &["png", "jpg", "jpeg", "webp", "bmp", "gif", "tif", "tiff"];
const AUDIO_EXTS: &[&str] = &["wav", "mp3", "flac", "ogg", "m4a", "aac", "opus"];
const VIDEO_EXTS: &[&str] = &["mp4", "mkv", "mov", "webm", "avi", "m4v", "flv", "ts"];
const SKIP_DIRS: &[&str] = &[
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
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Modality {
    None,
    Text,
    Image,
    Audio,
    Video,
}

pub fn detect_modality(path_or_dash: Option<&str>) -> Modality {
    let Some(s) = path_or_dash else {
        return Modality::None;
    };
    if s == "-" {
        return Modality::Text;
    }
    let ext = Path::new(s)
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();
    if IMAGE_EXTS.contains(&ext.as_str()) {
        Modality::Image
    } else if AUDIO_EXTS.contains(&ext.as_str()) {
        Modality::Audio
    } else if VIDEO_EXTS.contains(&ext.as_str()) {
        Modality::Video
    } else {
        Modality::Text
    }
}

pub fn read_file_base64(path: &Path) -> Result<String> {
    let bytes = std::fs::read(path).with_context(|| format!("Failed to read {}", path.display()))?;
    Ok(B64.encode(&bytes))
}

pub fn collect_directory_text(
    root: &Path,
    max_files: usize,
    ext_filter: Option<&[String]>,
) -> Result<(String, usize)> {
    let mut parts = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    let mut count = 0usize;

    while let Some(dir) = stack.pop() {
        if count >= max_files {
            break;
        }
        let mut entries: Vec<PathBuf> = std::fs::read_dir(&dir)
            .with_context(|| format!("Failed to list {}", dir.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .collect();
        entries.sort();

        let mut subdirs = Vec::new();
        for p in entries {
            if count >= max_files {
                break;
            }
            let fname = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if p.is_dir() {
                if !fname.starts_with('.') && !SKIP_DIRS.contains(&fname) {
                    subdirs.push(p);
                }
                continue;
            }
            let ext = p
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| format!(".{}", e.to_ascii_lowercase()))
                .unwrap_or_default();
            let raw_ext = ext.trim_start_matches('.');
            if IMAGE_EXTS.contains(&raw_ext)
                || AUDIO_EXTS.contains(&raw_ext)
                || VIDEO_EXTS.contains(&raw_ext)
            {
                continue;
            }
            if let Some(allowed) = ext_filter {
                if !allowed.iter().any(|a| a.eq_ignore_ascii_case(&ext)) {
                    continue;
                }
            }
            let Ok(meta) = p.metadata() else { continue };
            if meta.len() == 0 || meta.len() > 2 * 1024 * 1024 {
                continue;
            }
            let Ok(raw) = std::fs::read(&p) else { continue };
            let probe_len = raw.len().min(8192);
            if raw[..probe_len].contains(&0u8) {
                continue;
            }
            let rel = p.strip_prefix(root).unwrap_or(&p).display();
            let text = String::from_utf8_lossy(&raw);
            parts.push(format!("=== {rel} ===\n{}\n", text.trim_end()));
            count += 1;
        }
        subdirs.reverse();
        stack.extend(subdirs);
    }

    if parts.is_empty() {
        bail!("No readable text files found under directory: {}", root.display());
    }
    Ok((parts.join("\n"), count))
}

#[derive(Default)]
pub struct MediaBuildOpts {
    pub vision_budget: Option<u32>,
    pub video_fps: Option<f64>,
    pub video_max_frames: Option<u32>,
    pub video_token_budget: Option<u32>,
    pub no_audio: bool,
    pub allow_stdin: bool,
    pub max_files: usize,
    pub ext_filter: Option<Vec<String>>,
}

/// Check if a directory contains image files (for zero-ffmpeg frame-sequence video/OCR).
pub fn collect_directory_images(dir: &Path, max_frames: usize) -> Result<Vec<PathBuf>> {
    let mut imgs: Vec<PathBuf> = std::fs::read_dir(dir)
        .with_context(|| format!("Failed to list {}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .map(|e| IMAGE_EXTS.contains(&e.to_ascii_lowercase().as_str()))
                    .unwrap_or(false)
        })
        .collect();
    imgs.sort();
    imgs.truncate(max_frames.max(1));
    Ok(imgs)
}

/// Build a `video_frames_base64` payload from an image directory (zero ffmpeg required!).
pub fn build_image_sequence_payload(
    dir: &Path,
    fps: f64,
    max_frames: usize,
    token_budget: u32,
) -> Result<Value> {
    let imgs = collect_directory_images(dir, max_frames)?;
    if imgs.is_empty() {
        bail!("No image files found in directory: {}", dir.display());
    }
    let mut frames_b64 = Vec::with_capacity(imgs.len());
    for p in &imgs {
        frames_b64.push(read_file_base64(p)?);
    }
    Ok(json!({
        "video_frames_base64": frames_b64,
        "video_fps": fps,
        "video_max_frames": frames_b64.len(),
        "video_token_budget": token_budget,
    }))
}

/// Always encodes images/audio/video as base64 over HTTP so remote AND hardened local
/// servers (`--allow-local-paths=false`) work seamlessly with zero shared-filesystem assumptions.
pub fn build_media_payload(source: Option<&str>, opts: &MediaBuildOpts) -> Result<(Value, Modality)> {
    let Some(src) = source else {
        if opts.allow_stdin && !std::io::IsTerminal::is_terminal(&std::io::stdin()) {
            let mut s = String::new();
            std::io::stdin().read_to_string(&mut s)?;
            return Ok((json!({ "text": s }), Modality::Text));
        }
        return Ok((json!({}), Modality::None));
    };

    if src == "-" {
        let mut s = String::new();
        std::io::stdin().read_to_string(&mut s)?;
        return Ok((json!({ "text": s }), Modality::Text));
    }

    let path = Path::new(src);
    if !path.exists() {
        bail!("Input path does not exist: {src}");
    }
    if path.is_dir() {
        let max_f = if opts.max_files == 0 { 500 } else { opts.max_files };
        let (txt, _) = collect_directory_text(path, max_f, opts.ext_filter.as_deref())?;
        return Ok((json!({ "text": txt }), Modality::Text));
    }

    let modality = detect_modality(Some(src));
    let mut map = Map::new();
    match modality {
        Modality::Image => {
            map.insert("image_base64".to_string(), json!(read_file_base64(path)?));
            if let Some(b) = opts.vision_budget {
                map.insert("vision_token_budget".to_string(), json!(b));
            }
        }
        Modality::Audio => {
            map.insert("audio_base64".to_string(), json!(read_file_base64(path)?));
        }
        Modality::Video => {
            let max_frames = opts.video_max_frames.unwrap_or(16);
            let duration = probe_video_duration(path);
            let (fps, sampled_uniformly) = match opts.video_fps {
                Some(f) => (f, false),
                None => match duration {
                    Some(dur) if dur > 0.5 => {
                        let auto_fps = (max_frames as f64 / dur).clamp(0.01, 2.0);
                        (auto_fps, true)
                    }
                    _ => (1.0, false),
                },
            };
            let tmp = std::env::temp_dir().join(format!(
                "qz_vframes_{}_{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_nanos())
                    .unwrap_or(0)
            ));
            let _ = std::fs::remove_dir_all(&tmp);
            std::fs::create_dir_all(&tmp)?;
            let frame_res = extract_video_frames_jpeg(path, &tmp, fps, max_frames);
            let frames = match frame_res {
                Ok(f) => f,
                Err(e) => {
                    let _ = std::fs::remove_dir_all(&tmp);
                    return Err(e);
                }
            };
            let mut frames_b64 = Vec::with_capacity(frames.len());
            for fp in &frames {
                frames_b64.push(read_file_base64(fp)?);
            }
            let _ = std::fs::remove_dir_all(&tmp);
            if frames_b64.is_empty() {
                bail!("No video frames extracted from {}", path.display());
            }
            let audio_b64 = if opts.no_audio {
                None
            } else {
                extract_video_audio_wav_base64(path, 120)
            };
            if let Some(dur) = duration {
                let mins = (dur / 60.0).floor() as u64;
                let secs = dur - (mins as f64) * 60.0;
                let dur_str = if mins > 0 {
                    format!("{mins}m{secs:02.0}s")
                } else {
                    format!("{secs:.1}s")
                };
                let mode = if sampled_uniformly { "uniform" } else { "fixed-fps" };
                let aud_tag = if audio_b64.is_some() {
                    if dur > 120.0 {
                        " + audio (first 120s)"
                    } else {
                        " + audio"
                    }
                } else {
                    ""
                };
                eprintln!(
                    "video {dur_str} → {} {mode} frames ({fps:.3} fps){aud_tag}",
                    frames_b64.len()
                );
            }
            map.insert("video_frames_base64".to_string(), json!(frames_b64));
            map.insert("video_fps".to_string(), json!(fps));
            map.insert("video_max_frames".to_string(), json!(frames_b64.len()));
            if let Some(ab64) = audio_b64 {
                map.insert("audio_base64".to_string(), json!(ab64));
            }
            if let Some(tb) = opts.video_token_budget.or(opts.vision_budget) {
                map.insert("video_token_budget".to_string(), json!(tb));
            }
        }
        Modality::Text | Modality::None => {
            let raw = std::fs::read(path).with_context(|| format!("Failed reading {}", path.display()))?;
            let text = String::from_utf8_lossy(&raw).into_owned();
            map.insert("text".to_string(), json!(text));
        }
    }
    Ok((Value::Object(map), modality))
}

pub fn get_image_size(path: &Path) -> Option<(u32, u32)> {
    image::image_dimensions(path).ok()
}

pub fn box_norm_to_pixels(norm: [f64; 4], w: u32, h: u32) -> (u32, u32, u32, u32) {
    let x1 = (norm[0].clamp(0.0, 1.0) * w as f64).round() as u32;
    let y1 = (norm[1].clamp(0.0, 1.0) * h as f64).round() as u32;
    let x2 = (norm[2].clamp(0.0, 1.0) * w as f64).round() as u32;
    let y2 = (norm[3].clamp(0.0, 1.0) * h as f64).round() as u32;
    let lx1 = x1.min(w.saturating_sub(1));
    let ly1 = y1.min(h.saturating_sub(1));
    let lx2 = x2.max(lx1.saturating_add(1)).min(w);
    let ly2 = y2.max(ly1.saturating_add(1)).min(h);
    (lx1, ly1, lx2, ly2)
}

/// Pure-Rust bounding-box annotation using `image` (zero Pillow needed!).
pub fn annotate_box_image(src: &Path, dst: &Path, norm_box: [f64; 4], present_prob: f64) -> Result<()> {
    let mut img: RgbaImage = image::open(src)
        .with_context(|| format!("Failed to open image {}", src.display()))?
        .to_rgba8();
    let (w, h) = img.dimensions();
    let (x1, y1, x2, y2) = box_norm_to_pixels(norm_box, w, h);

    let color = if present_prob >= 0.5 {
        Rgba([34, 197, 94, 255]) // bright green
    } else {
        Rgba([234, 179, 8, 255]) // amber
    };
    let border = ((w.min(h) / 180).clamp(2, 6)) as u32;

    for t in 0..border {
        let top = (y1 + t).min(h - 1);
        let bot = y2.saturating_sub(1 + t);
        for x in x1..x2 {
            img.put_pixel(x, top, color);
            img.put_pixel(x, bot, color);
        }
        let left = (x1 + t).min(w - 1);
        let right = x2.saturating_sub(1 + t);
        for y in y1..y2 {
            img.put_pixel(left, y, color);
            img.put_pixel(right, y, color);
        }
    }
    if let Some(parent) = dst.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    img.save(dst).with_context(|| format!("Failed to write {}", dst.display()))?;
    Ok(())
}

/// Pure-Rust tight bounding-box crop using `image`.
pub fn crop_box_image(src: &Path, dst: &Path, norm_box: [f64; 4]) -> Result<()> {
    let mut img = image::open(src)
        .with_context(|| format!("Failed to open image {}", src.display()))?;
    let (w, h) = (img.width(), img.height());
    let (x1, y1, x2, y2) = box_norm_to_pixels(norm_box, w, h);
    let cropped = img.crop(x1, y1, (x2 - x1).max(1), (y2 - y1).max(1));
    if let Some(parent) = dst.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    cropped.save(dst).with_context(|| format!("Failed to write crop {}", dst.display()))?;
    Ok(())
}

/// Export matching audio/video clip via `ffmpeg`.
pub fn export_time_clip(src: &Path, dst: &Path, start_s: f64, end_s: f64) -> Result<()> {
    let dur = (end_s - start_s).max(0.1);
    let status = Command::new("ffmpeg")
        .args([
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            &format!("{start_s:.3}"),
            "-i",
        ])
        .arg(src)
        .args(["-t", &format!("{dur:.3}"), "-c", "copy"])
        .arg(dst)
        .status()
        .context("Failed to execute `ffmpeg` (install ffmpeg to use --clip)")?;
    if !status.success() {
        bail!("ffmpeg exited with status {status}");
    }
    Ok(())
}

/// Pure-Rust tight bounding-box crop using `image`, returning PNG bytes (with optional padding).
pub fn crop_box_image_padded_base64(src: &Path, norm_box: [f64; 4], pad_frac: f64) -> Result<String> {
    let mut img = image::open(src)
        .with_context(|| format!("Failed to open image {}", src.display()))?;
    let (w, h) = (img.width(), img.height());
    let bw = (norm_box[2] - norm_box[0]).max(0.01);
    let bh = (norm_box[3] - norm_box[1]).max(0.01);
    let padded = [
        (norm_box[0] - bw * pad_frac).clamp(0.0, 1.0),
        (norm_box[1] - bh * pad_frac).clamp(0.0, 1.0),
        (norm_box[2] + bw * pad_frac).clamp(0.0, 1.0),
        (norm_box[3] + bh * pad_frac).clamp(0.0, 1.0),
    ];
    let (x1, y1, x2, y2) = box_norm_to_pixels(padded, w, h);
    let cropped = img.crop(x1, y1, (x2 - x1).max(1), (y2 - y1).max(1));
    let mut buf = std::io::Cursor::new(Vec::new());
    cropped.write_to(&mut buf, image::ImageFormat::Png)?;
    Ok(B64.encode(buf.into_inner()))
}

/// Probe video duration in seconds via `ffprobe` (bundled with `ffmpeg`).
pub fn probe_video_duration(src: &Path) -> Option<f64> {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
        ])
        .arg(src)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout);
    s.trim().parse::<f64>().ok().filter(|v| v.is_finite() && *v > 0.0)
}

/// Extract up to `max_secs` of 16 kHz mono WAV audio from a video container into base64 via `ffmpeg`.
/// Returns `None` gracefully if the video has no audio stream or `ffmpeg` is unavailable.
pub fn extract_video_audio_wav_base64(src: &Path, max_secs: u32) -> Option<String> {
    let out = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(src)
        .args([
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-t",
            &max_secs.to_string(),
            "-f",
            "wav",
            "pipe:1",
        ])
        .output()
        .ok()?;
    if !out.status.success() || out.stdout.len() < 44 {
        return None;
    }
    Some(B64.encode(&out.stdout))
}

/// Extract evenly sampled JPEG frames from a video into `tmp_dir` via `ffmpeg` (compact for HTTP transport).
pub fn extract_video_frames_jpeg(
    src: &Path,
    tmp_dir: &Path,
    fps: f64,
    max_frames: u32,
) -> Result<Vec<PathBuf>> {
    let pattern = tmp_dir.join("frame_%04d.jpg");
    let status = Command::new("ffmpeg")
        .args(["-y", "-hide_banner", "-loglevel", "error", "-i"])
        .arg(src)
        .args([
            "-vf",
            &format!("fps={fps}"),
            "-vframes",
            &max_frames.to_string(),
            "-q:v",
            "3",
        ])
        .arg(&pattern)
        .status()
        .context("Failed to execute `ffmpeg` (install ffmpeg for video frame extraction, or pass a folder of images)")?;
    if !status.success() {
        bail!("ffmpeg frame extraction failed with {status}");
    }
    let mut frames: Vec<PathBuf> = std::fs::read_dir(tmp_dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("jpg"))
        .collect();
    frames.sort();
    Ok(frames)
}

/// Extract evenly sampled PNG frames from a video into `tmp_dir` via `ffmpeg`.
pub fn extract_video_frames(src: &Path, tmp_dir: &Path, fps: f64, max_frames: u32) -> Result<Vec<PathBuf>> {
    let pattern = tmp_dir.join("frame_%04d.png");
    let status = Command::new("ffmpeg")
        .args(["-y", "-hide_banner", "-loglevel", "error", "-i"])
        .arg(src)
        .args([
            "-vf",
            &format!("fps={fps}"),
            "-vframes",
            &max_frames.to_string(),
        ])
        .arg(&pattern)
        .status()
        .context("Failed to execute `ffmpeg` for video frame extraction")?;
    if !status.success() {
        bail!("ffmpeg frame extraction failed with {status}");
    }
    let mut frames: Vec<PathBuf> = std::fs::read_dir(tmp_dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("png"))
        .collect();
    frames.sort();
    Ok(frames)
}

pub fn assemble_video_frames(frame_dir: &Path, dst: &Path, fps: f64) -> Result<()> {
    let pattern = frame_dir.join("frame_%04d.png");
    let status = Command::new("ffmpeg")
        .args(["-y", "-hide_banner", "-loglevel", "error", "-framerate", &format!("{fps}"), "-i"])
        .arg(&pattern)
        .args(["-c:v", "libx264", "-pix_fmt", "yuv420p"])
        .arg(dst)
        .status()
        .context("Failed to execute `ffmpeg` to assemble annotated video")?;
    if !status.success() {
        bail!("ffmpeg video assembly failed with {status}");
    }
    Ok(())
}
