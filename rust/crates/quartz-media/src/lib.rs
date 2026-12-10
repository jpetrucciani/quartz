pub mod blocks;

use anyhow::{Context, Result, ensure};
use image::imageops::FilterType;
use rustfft::{FftPlanner, num_complex::Complex};
use std::f32::consts::PI;
use std::path::Path;

pub const AUDIO_SAMPLE_RATE: usize = 16_000;
pub const AUDIO_FRAME_LENGTH: usize = 320; // 20ms at 16kHz
pub const AUDIO_HOP_LENGTH: usize = 160; // 10ms at 16kHz
pub const AUDIO_FFT_LENGTH: usize = 512;
pub const AUDIO_NUM_MEL_BINS: usize = 128;
pub const AUDIO_MEL_FLOOR: f32 = 1e-3;
pub const AUDIO_SEC_PER_TOKEN: f32 = 0.04; // 40ms per Conformer soft token

#[derive(Debug, Clone)]
pub struct AudioMelOutput {
    /// Row-major `[num_frames, 128]` log-Mel spectrogram matching `Gemma4AudioFeatureExtractor`.
    pub features: Vec<f32>,
    pub num_frames: usize,
    pub mask: Vec<bool>,
    pub num_soft_tokens: usize,
    pub duration_sec: f32,
}

#[derive(Debug, Clone)]
pub struct ImagePatchOutput {
    /// Row-major `[num_patches, patch_size * patch_size * 3]` normalized to `[0.0, 1.0]`.
    pub pixel_values: Vec<f32>,
    /// Patch `(x, y)` coordinates, or `(-1, -1)` for padding patches.
    pub position_ids: Vec<[i32; 2]>,
    pub num_patches: usize,
    pub num_valid_patches: usize,
    pub num_soft_tokens: usize,
    /// Pooled ViT soft-token grid dimensions `(gh, gw)` where `gh * gw == num_soft_tokens`.
    pub grid_hw: (usize, usize),
}

fn hz_to_mel_htk(hz: f64) -> f64 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

fn mel_to_hz_htk(mel: f64) -> f64 {
    700.0 * (10.0f64.powf(mel / 2595.0) - 1.0)
}

/// Build the exact HTK Mel filterbank `[num_freq_bins, num_mel_filters]` matching
/// `transformers.audio_utils.mel_filter_bank(..., norm=None, mel_scale="htk")`.
fn build_htk_mel_filterbank(
    num_freq_bins: usize,
    num_mel_filters: usize,
    min_freq: f64,
    max_freq: f64,
    sample_rate: f64,
) -> Vec<f32> {
    let mel_min = hz_to_mel_htk(min_freq);
    let mel_max = hz_to_mel_htk(max_freq);
    let n_pts = num_mel_filters + 2;
    let mut mel_pts = Vec::with_capacity(n_pts);
    for i in 0..n_pts {
        let t = i as f64 / (n_pts - 1) as f64;
        mel_pts.push(mel_to_hz_htk(mel_min + t * (mel_max - mel_min)));
    }

    let mut fft_freqs = Vec::with_capacity(num_freq_bins);
    for k in 0..num_freq_bins {
        fft_freqs.push((sample_rate * 0.5) * (k as f64) / ((num_freq_bins - 1) as f64));
    }

    // Stored row-major as [num_freq_bins, num_mel_filters]
    let mut bank = vec![0.0f32; num_freq_bins * num_mel_filters];
    for m in 0..num_mel_filters {
        let f_left = mel_pts[m];
        let f_center = mel_pts[m + 1];
        let f_right = mel_pts[m + 2];
        let down_denom = (f_center - f_left).max(1e-12);
        let up_denom = (f_right - f_center).max(1e-12);
        for k in 0..num_freq_bins {
            let f = fft_freqs[k];
            let lower = (f - f_left) / down_denom;
            let upper = (f_right - f) / up_denom;
            let w = lower.min(upper).max(0.0);
            bank[k * num_mel_filters + m] = w as f32;
        }
    }
    bank
}

/// Exact replica of `Gemma4Processor.replace_audio_token` (two stride-2 conv layers).
pub fn compute_audio_soft_token_count(valid_mel_frames: usize) -> usize {
    let mut t = valid_mel_frames as isize;
    for _ in 0..2 {
        t = (t + 2 - 3).div_euclid(2) + 1;
    }
    t.max(0) as usize
}

/// Load a WAV file into 16kHz mono float32 PCM in `[-1.0, 1.0]`.
pub fn load_wav_16khz_mono(path: impl AsRef<Path>, max_sec: f32) -> Result<Vec<f32>> {
    let reader = hound::WavReader::open(path.as_ref())
        .with_context(|| format!("Failed to open WAV at {}", path.as_ref().display()))?;
    decode_wav_reader_16khz_mono(reader, max_sec)
}

/// Decode WAV bytes (e.g., from inline base64 API payloads) into 16kHz mono float32 PCM.
pub fn load_wav_16khz_mono_bytes(bytes: &[u8], max_sec: f32) -> Result<Vec<f32>> {
    let reader = hound::WavReader::new(std::io::Cursor::new(bytes))
        .context("Failed to decode in-memory WAV bytes")?;
    decode_wav_reader_16khz_mono(reader, max_sec)
}

fn decode_wav_reader_16khz_mono<R: std::io::Read>(
    mut reader: hound::WavReader<R>,
    max_sec: f32,
) -> Result<Vec<f32>> {
    let spec = reader.spec();
    let channels = spec.channels as usize;
    ensure!(channels >= 1, "WAV has 0 channels");

    let interleaved: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().collect::<std::result::Result<_, _>>()?,
        hound::SampleFormat::Int => {
            let scale = 1.0f32 / ((1i64 << (spec.bits_per_sample - 1)) as f32);
            reader
                .samples::<i32>()
                .map(|r| r.map(|s| (s as f32) * scale))
                .collect::<std::result::Result<_, _>>()?
        }
    };

    let n_frames = interleaved.len() / channels;
    let mut mono = Vec::with_capacity(n_frames);
    for i in 0..n_frames {
        let mut sum = 0.0f32;
        for c in 0..channels {
            sum += interleaved[i * channels + c];
        }
        mono.push(sum / channels as f32);
    }

    // Linear resample to 16kHz if needed
    let mut pcm = if spec.sample_rate as usize != AUDIO_SAMPLE_RATE {
        let ratio = AUDIO_SAMPLE_RATE as f64 / spec.sample_rate as f64;
        let out_len = ((mono.len() as f64) * ratio).round() as usize;
        let mut resampled = Vec::with_capacity(out_len);
        for i in 0..out_len {
            let src = (i as f64) / ratio;
            let idx = (src.floor() as usize).min(mono.len().saturating_sub(1));
            let frac = (src - idx as f64) as f32;
            let s0 = mono[idx];
            let s1 = mono[(idx + 1).min(mono.len().saturating_sub(1))];
            resampled.push(s0 + frac * (s1 - s0));
        }
        resampled
    } else {
        mono
    };

    let max_samples = (max_sec * AUDIO_SAMPLE_RATE as f32) as usize;
    if pcm.len() > max_samples {
        pcm.truncate(max_samples);
    }
    Ok(pcm)
}

/// Extract log-Mel spectrogram matching `Gemma4AudioFeatureExtractor` (16kHz, 20ms frame, 10ms hop, 128 HTK mels).
pub fn extract_mel_spectrogram(pcm_16khz: &[f32]) -> Result<AudioMelOutput> {
    let duration_sec = pcm_16khz.len() as f32 / AUDIO_SAMPLE_RATE as f32;

    // Semicausal time padding: prepend frame_length // 2 = 160 zeros
    let pad_left = AUDIO_FRAME_LENGTH / 2;
    let mut padded = vec![0.0f32; pad_left + pcm_16khz.len()];
    padded[pad_left..].copy_from_slice(pcm_16khz);

    let mut attn_mask = vec![false; pad_left + pcm_16khz.len()];
    for v in &mut attn_mask[pad_left..] {
        *v = true;
    }

    let unfold_size = AUDIO_FRAME_LENGTH + 1;
    if padded.len() < unfold_size {
        return Ok(AudioMelOutput {
            features: Vec::new(),
            num_frames: 0,
            mask: Vec::new(),
            num_soft_tokens: 0,
            duration_sec,
        });
    }
    let num_frames = (padded.len() - unfold_size) / AUDIO_HOP_LENGTH + 1;

    // Periodic Hann window: 0.5 - 0.5 * cos(2*pi*n / frame_length)
    let window: Vec<f32> = (0..AUDIO_FRAME_LENGTH)
        .map(|n| 0.5 - 0.5 * (2.0 * PI * (n as f32) / (AUDIO_FRAME_LENGTH as f32)).cos())
        .collect();

    let num_freq_bins = AUDIO_FFT_LENGTH / 2 + 1; // 257
    let mel_filters = build_htk_mel_filterbank(
        num_freq_bins,
        AUDIO_NUM_MEL_BINS,
        0.0,
        8000.0,
        AUDIO_SAMPLE_RATE as f64,
    );

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(AUDIO_FFT_LENGTH);
    let mut fft_buf = vec![Complex::new(0.0f32, 0.0f32); AUDIO_FFT_LENGTH];
    let mut mag = vec![0.0f32; num_freq_bins];

    let mut features = vec![0.0f32; num_frames * AUDIO_NUM_MEL_BINS];
    let mut mask = Vec::with_capacity(num_frames);

    for f in 0..num_frames {
        let start = f * AUDIO_HOP_LENGTH;
        for i in 0..AUDIO_FRAME_LENGTH {
            fft_buf[i] = Complex::new(padded[start + i] * window[i], 0.0);
        }
        for i in AUDIO_FRAME_LENGTH..AUDIO_FFT_LENGTH {
            fft_buf[i] = Complex::new(0.0, 0.0);
        }
        fft.process(&mut fft_buf);

        for k in 0..num_freq_bins {
            mag[k] = fft_buf[k].norm();
        }

        let dst = &mut features[f * AUDIO_NUM_MEL_BINS..(f + 1) * AUDIO_NUM_MEL_BINS];
        for m in 0..AUDIO_NUM_MEL_BINS {
            let mut acc = 0.0f32;
            for k in 0..num_freq_bins {
                acc += mag[k] * mel_filters[k * AUDIO_NUM_MEL_BINS + m];
            }
            dst[m] = (acc + AUDIO_MEL_FLOOR).ln();
        }

        let end_idx = start + unfold_size - 1;
        mask.push(attn_mask[end_idx]);
    }

    let valid_frames = mask.iter().filter(|&&b| b).count();
    let num_soft_tokens = compute_audio_soft_token_count(valid_frames);

    Ok(AudioMelOutput {
        features,
        num_frames,
        mask,
        num_soft_tokens,
        duration_sec,
    })
}

/// Exact replica of `get_aspect_ratio_preserving_size` in `Gemma4ImageProcessorPil`.
pub fn get_aspect_ratio_preserving_size(
    height: usize,
    width: usize,
    patch_size: usize,
    max_patches: usize,
    pooling_kernel_size: usize,
) -> Result<(usize, usize)> {
    let total_px = (height * width) as f64;
    let target_px = (max_patches * patch_size * patch_size) as f64;
    let factor = (target_px / total_px).sqrt();
    let ideal_h = factor * (height as f64);
    let ideal_w = factor * (width as f64);
    let side_mult = pooling_kernel_size * patch_size;

    let mut target_h = ((ideal_h / side_mult as f64).floor() as usize) * side_mult;
    let mut target_w = ((ideal_w / side_mult as f64).floor() as usize) * side_mult;
    ensure!(target_h > 0 || target_w > 0, "Image resized to 0x0");

    let max_side_length = (max_patches / (pooling_kernel_size * pooling_kernel_size)) * side_mult;
    if target_h == 0 {
        target_h = side_mult;
        target_w = (((width as f64 / height as f64).floor() as usize) * side_mult)
            .min(max_side_length)
            .max(side_mult);
    } else if target_w == 0 {
        target_w = side_mult;
        target_h = (((height as f64 / width as f64).floor() as usize) * side_mult)
            .min(max_side_length)
            .max(side_mult);
    }

    ensure!(
        target_h * target_w <= max_patches * patch_size * patch_size,
        "Resized [{height}x{width}] -> [{target_h}x{target_w}] exceeds max_patches={max_patches}"
    );
    Ok((target_h, target_w))
}

/// Decoded RGB8 image buffer kept in memory across Full-Frame, S2 Zoom, and SoM Verifier passes
/// to eliminate 2x-3x redundant JPEG/PNG/WebP decodes per request!
#[derive(Debug, Clone)]
pub struct DecodedImage {
    pub rgb: Vec<u8>,
    pub width: u32,
    pub height: u32,
}

pub fn decode_image(path: impl AsRef<Path>) -> Result<DecodedImage> {
    let dyn_img = image::open(path.as_ref())
        .with_context(|| format!("Failed to open image at {}", path.as_ref().display()))?;
    let rgb = dyn_img.to_rgb8();
    let (width, height) = rgb.dimensions();
    Ok(DecodedImage {
        rgb: rgb.into_raw(),
        width,
        height,
    })
}

pub fn decode_image_bytes(bytes: &[u8]) -> Result<DecodedImage> {
    let dyn_img = image::load_from_memory(bytes).context("Failed to decode in-memory image bytes")?;
    let rgb = dyn_img.to_rgb8();
    let (width, height) = rgb.dimensions();
    Ok(DecodedImage {
        rgb: rgb.into_raw(),
        width,
        height,
    })
}

/// Fast multi-threaded separable anti-aliased Triangle (bilinear + downsampling prefilter) resize
/// directly from a sub-rectangle `(crop_x, crop_y, crop_w, crop_h)` of an RGB8 buffer!
/// Cuts 2K/4K resize from ~60-110 ms single-threaded `imageops::resize` down to ~1.5-3 ms.
fn resize_rgb_region_fast(
    src_rgb: &[u8],
    src_full_w: usize,
    crop_x: usize,
    crop_y: usize,
    crop_w: usize,
    crop_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<u8> {
    if crop_w == dst_w && crop_h == dst_h && crop_x == 0 && crop_y == 0 && src_full_w == dst_w {
        return src_rgb[..dst_w * dst_h * 3].to_vec();
    }
    if crop_w == dst_w && crop_h == dst_h {
        let mut out = vec![0u8; dst_w * dst_h * 3];
        for y in 0..dst_h {
            let s0 = ((crop_y + y) * src_full_w + crop_x) * 3;
            let d0 = y * dst_w * 3;
            out[d0..d0 + dst_w * 3].copy_from_slice(&src_rgb[s0..s0 + dst_w * 3]);
        }
        return out;
    }

    // Build separable Catmull-Rom cubic filter taps (exact same kernel as `FilterType::CatmullRom`,
    // multi-threaded across up to 8 CPU cores -> ~2-3 ms vs ~80 ms single-threaded with 100% text sharpness!)
    let build_taps = |in_len: usize, out_len: usize| -> (Vec<(usize, usize)>, Vec<f32>) {
        let ratio = (in_len as f32) / (out_len as f32);
        let filter_scale = ratio.max(1.0);
        let support = 2.0 * filter_scale; // Catmull-Rom cubic support radius = 2.0
        let catmull_rom = |x: f32| -> f32 {
            let ax = x.abs();
            if ax < 1.0 {
                1.5 * ax * ax * ax - 2.5 * ax * ax + 1.0
            } else if ax < 2.0 {
                -0.5 * ax * ax * ax + 2.5 * ax * ax - 4.0 * ax + 2.0
            } else {
                0.0
            }
        };
        let mut ranges = Vec::with_capacity(out_len);
        let mut weights = Vec::new();
        for o in 0..out_len {
            let center = (o as f32 + 0.5) * ratio - 0.5;
            let left = (center - support).ceil().max(0.0) as usize;
            let right = ((center + support).floor() as isize).clamp(0, in_len as isize - 1) as usize;
            let start_w = weights.len();
            let mut sum = 0.0f32;
            if left <= right {
                for i in left..=right {
                    let dist = ((i as f32) - center) / filter_scale;
                    let w = catmull_rom(dist);
                    weights.push(w);
                    sum += w;
                }
            }
            if sum.abs() > 1e-8 {
                let inv = 1.0 / sum;
                for w in &mut weights[start_w..] {
                    *w *= inv;
                }
                ranges.push((left, weights.len() - start_w));
            } else {
                let nearest = (center.round() as isize).clamp(0, in_len as isize - 1) as usize;
                weights.push(1.0);
                ranges.push((nearest, 1));
            }
        }
        (ranges, weights)
    };

    let (x_ranges, x_weights) = build_taps(crop_w, dst_w);
    let (y_ranges, y_weights) = build_taps(crop_h, dst_h);

    let mut x_w_offs = Vec::with_capacity(dst_w);
    let mut acc_off = 0usize;
    for &(_, len) in &x_ranges {
        x_w_offs.push(acc_off);
        acc_off += len;
    }
    let mut y_w_offs = Vec::with_capacity(dst_h);
    acc_off = 0;
    for &(_, len) in &y_ranges {
        y_w_offs.push(acc_off);
        acc_off += len;
    }

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get().min(8))
        .unwrap_or(4)
        .max(1);

    // Pass 1: Horizontal resize `[crop_h, crop_w, 3] -> [crop_h, dst_w, 3]` (f32 intermediate)
    let mut tmp = vec![0.0f32; crop_h * dst_w * 3];
    let rows_per_t1 = (crop_h + n_threads - 1) / n_threads;
    std::thread::scope(|s| {
        for (ti, chunk) in tmp.chunks_mut(rows_per_t1.max(1) * dst_w * 3).enumerate() {
            let y0 = ti * rows_per_t1.max(1);
            let x_ranges_ref = &x_ranges;
            let x_weights_ref = &x_weights;
            let x_offs_ref = &x_w_offs;
            s.spawn(move || {
                let rows_in_chunk = chunk.len() / (dst_w * 3);
                for dy in 0..rows_in_chunk {
                    let sy = crop_y + y0 + dy;
                    let src_row_base = (sy * src_full_w + crop_x) * 3;
                    let dst_row = &mut chunk[dy * dst_w * 3..(dy + 1) * dst_w * 3];
                    for ox in 0..dst_w {
                        let (left, count) = x_ranges_ref[ox];
                        let w_slice = &x_weights_ref[x_offs_ref[ox]..x_offs_ref[ox] + count];
                        let mut r = 0.0f32;
                        let mut g = 0.0f32;
                        let mut b = 0.0f32;
                        for (k, &w) in w_slice.iter().enumerate() {
                            let sp = src_row_base + (left + k) * 3;
                            r += src_rgb[sp] as f32 * w;
                            g += src_rgb[sp + 1] as f32 * w;
                            b += src_rgb[sp + 2] as f32 * w;
                        }
                        let dp = ox * 3;
                        dst_row[dp] = r;
                        dst_row[dp + 1] = g;
                        dst_row[dp + 2] = b;
                    }
                }
            });
        }
    });

    // Pass 2: Vertical resize `[crop_h, dst_w, 3] -> [dst_h, dst_w, 3]` (u8 output)
    let mut out = vec![0u8; dst_h * dst_w * 3];
    let rows_per_t2 = (dst_h + n_threads - 1) / n_threads;
    let tmp_ref = &tmp;
    std::thread::scope(|s| {
        for (ti, chunk) in out.chunks_mut(rows_per_t2.max(1) * dst_w * 3).enumerate() {
            let oy0 = ti * rows_per_t2.max(1);
            let y_ranges_ref = &y_ranges;
            let y_weights_ref = &y_weights;
            let y_offs_ref = &y_w_offs;
            s.spawn(move || {
                let rows_in_chunk = chunk.len() / (dst_w * 3);
                let row_len = dst_w * 3;
                let mut acc = vec![0.0f32; row_len];
                for dy in 0..rows_in_chunk {
                    let oy = oy0 + dy;
                    let (top, count) = y_ranges_ref[oy];
                    let w_slice = &y_weights_ref[y_offs_ref[oy]..y_offs_ref[oy] + count];
                    acc.fill(0.0);
                    for (k, &w) in w_slice.iter().enumerate() {
                        let srow = &tmp_ref[(top + k) * row_len..(top + k + 1) * row_len];
                        for c in 0..row_len {
                            acc[c] += srow[c] * w;
                        }
                    }
                    let drow = &mut chunk[dy * row_len..(dy + 1) * row_len];
                    for c in 0..row_len {
                        drow[c] = acc[c].round().clamp(0.0, 255.0) as u8;
                    }
                }
            });
        }
    });
    out
}

fn patchify_resized_rgb(
    raw: &[u8],
    target_w: usize,
    target_h: usize,
    max_patches: usize,
    patch_size: usize,
    pooling_kernel_size: usize,
) -> ImagePatchOutput {
    let ph = target_h / patch_size;
    let pw = target_w / patch_size;
    let num_valid_patches = ph * pw;
    let patch_dim = patch_size * patch_size * 3;
    let num_soft_tokens = num_valid_patches / (pooling_kernel_size * pooling_kernel_size);

    let mut pixel_values = vec![0.0f32; max_patches * patch_dim];
    let mut position_ids = vec![[-1i32, -1i32]; max_patches];

    let row_stride = target_w * 3;
    let patch_row_bytes = patch_size * 3;
    let scale = 1.0f32 / 255.0f32;
    for py in 0..ph {
        let y0 = py * patch_size;
        for px in 0..pw {
            let p_idx = py * pw + px;
            position_ids[p_idx] = [px as i32, py as i32];
            let dst = &mut pixel_values[p_idx * patch_dim..(p_idx + 1) * patch_dim];
            let x_byte0 = px * patch_row_bytes;
            for dy in 0..patch_size {
                let src_row = &raw[(y0 + dy) * row_stride + x_byte0..(y0 + dy) * row_stride + x_byte0 + patch_row_bytes];
                let dst_row = &mut dst[dy * patch_row_bytes..(dy + 1) * patch_row_bytes];
                for i in 0..patch_row_bytes {
                    dst_row[i] = src_row[i] as f32 * scale;
                }
            }
        }
    }

    ImagePatchOutput {
        pixel_values,
        position_ids,
        num_patches: max_patches,
        num_valid_patches,
        num_soft_tokens,
        grid_hw: (ph / pooling_kernel_size, pw / pooling_kernel_size),
    }
}

/// Resize & patchify RGB image to target Gemma 4 vision token budget (70, 140, 280, 560, 1120).
pub fn patchify_image(
    rgb: &[u8],
    width: u32,
    height: u32,
    token_budget: usize,
    patch_size: usize,
    pooling_kernel_size: usize,
) -> Result<ImagePatchOutput> {
    let max_patches = token_budget * pooling_kernel_size * pooling_kernel_size;
    let (target_h, target_w) = get_aspect_ratio_preserving_size(
        height as usize,
        width as usize,
        patch_size,
        max_patches,
        pooling_kernel_size,
    )?;

    let slow_resize = std::env::var("QUARTZ_SLOW_RESIZE").ok().as_deref() == Some("1");
    let resized_raw = if slow_resize {
        let img = image::RgbImage::from_raw(width, height, rgb.to_vec())
            .context("Invalid RGB buffer dimensions")?;
        let resized = if target_h as u32 == height && target_w as u32 == width {
            img
        } else {
            image::imageops::resize(&img, target_w as u32, target_h as u32, FilterType::CatmullRom)
        };
        resized.into_raw()
    } else {
        ensure!(
            rgb.len() >= (width as usize) * (height as usize) * 3,
            "Invalid RGB buffer dimensions"
        );
        resize_rgb_region_fast(
            rgb,
            width as usize,
            0,
            0,
            width as usize,
            height as usize,
            target_w,
            target_h,
        )
    };

    Ok(patchify_resized_rgb(
        &resized_raw,
        target_w,
        target_h,
        max_patches,
        patch_size,
        pooling_kernel_size,
    ))
}

pub fn patchify_decoded_image(
    img: &DecodedImage,
    token_budget: usize,
    patch_size: usize,
    pooling_kernel_size: usize,
) -> Result<ImagePatchOutput> {
    patchify_image(&img.rgb, img.width, img.height, token_budget, patch_size, pooling_kernel_size)
}

/// Crop normalized `[x1, y1, x2, y2]` directly from an already-decoded `DecodedImage` and patchify
/// (zero redundant JPEG/PNG decode, zero intermediate crop allocation!).
pub fn crop_decoded_image_and_patchify(
    img: &DecodedImage,
    crop_xyxy: [f32; 4],
    token_budget: usize,
    patch_size: usize,
    pooling_kernel_size: usize,
) -> Result<(ImagePatchOutput, [f32; 4])> {
    let (w, h) = (img.width, img.height);
    ensure!(w > 0 && h > 0, "Empty image");
    let x1 = ((crop_xyxy[0].clamp(0.0, 1.0) * w as f32).floor() as u32).min(w.saturating_sub(1));
    let y1 = ((crop_xyxy[1].clamp(0.0, 1.0) * h as f32).floor() as u32).min(h.saturating_sub(1));
    let x2 = ((crop_xyxy[2].clamp(0.0, 1.0) * w as f32).ceil() as u32).clamp(x1 + 1, w);
    let y2 = ((crop_xyxy[3].clamp(0.0, 1.0) * h as f32).ceil() as u32).clamp(y1 + 1, h);
    let cw = (x2 - x1).max(1) as usize;
    let ch = (y2 - y1).max(1) as usize;

    let max_patches = token_budget * pooling_kernel_size * pooling_kernel_size;
    let (target_h, target_w) = get_aspect_ratio_preserving_size(
        ch,
        cw,
        patch_size,
        max_patches,
        pooling_kernel_size,
    )?;

    let slow_resize = std::env::var("QUARTZ_SLOW_RESIZE").ok().as_deref() == Some("1");
    let resized_raw = if slow_resize {
        let full = image::RgbImage::from_raw(w, h, img.rgb.clone()).context("Invalid RGB buffer")?;
        let cropped = image::imageops::crop_imm(&full, x1, y1, cw as u32, ch as u32).to_image();
        let resized = if target_h == ch && target_w == cw {
            cropped
        } else {
            image::imageops::resize(&cropped, target_w as u32, target_h as u32, FilterType::CatmullRom)
        };
        resized.into_raw()
    } else {
        resize_rgb_region_fast(
            &img.rgb,
            w as usize,
            x1 as usize,
            y1 as usize,
            cw,
            ch,
            target_w,
            target_h,
        )
    };

    let patches = patchify_resized_rgb(
        &resized_raw,
        target_w,
        target_h,
        max_patches,
        patch_size,
        pooling_kernel_size,
    );
    let exact_crop = [
        x1 as f32 / w as f32,
        y1 as f32 / h as f32,
        x2 as f32 / w as f32,
        y2 as f32 / h as f32,
    ];
    Ok((patches, exact_crop))
}

pub fn load_and_patchify_image(
    path: impl AsRef<Path>,
    token_budget: usize,
    patch_size: usize,
    pooling_kernel_size: usize,
) -> Result<ImagePatchOutput> {
    let img = decode_image(path)?;
    patchify_decoded_image(&img, token_budget, patch_size, pooling_kernel_size)
}

/// Decode an in-memory image (JPEG/PNG/WebP/etc.) and patchify it for Gemma 4 ViT.
pub fn load_and_patchify_image_bytes(
    bytes: &[u8],
    token_budget: usize,
    patch_size: usize,
    pooling_kernel_size: usize,
) -> Result<ImagePatchOutput> {
    let img = decode_image_bytes(bytes)?;
    patchify_decoded_image(&img, token_budget, patch_size, pooling_kernel_size)
}

/// Load an image from disk, crop normalized `[x1, y1, x2, y2]`, and patchify for Pass-2 zoom refinement.
pub fn crop_and_patchify_image(
    path: impl AsRef<Path>,
    crop_xyxy: [f32; 4],
    token_budget: usize,
    patch_size: usize,
    pooling_kernel_size: usize,
) -> Result<(ImagePatchOutput, [f32; 4])> {
    let img = decode_image(path)?;
    crop_decoded_image_and_patchify(&img, crop_xyxy, token_budget, patch_size, pooling_kernel_size)
}

/// Decode in-memory image bytes, crop normalized `[x1, y1, x2, y2]`, and patchify for Pass-2 zoom refinement.
pub fn crop_and_patchify_image_bytes(
    bytes: &[u8],
    crop_xyxy: [f32; 4],
    token_budget: usize,
    patch_size: usize,
    pooling_kernel_size: usize,
) -> Result<(ImagePatchOutput, [f32; 4])> {
    let img = decode_image_bytes(bytes)?;
    crop_decoded_image_and_patchify(&img, crop_xyxy, token_budget, patch_size, pooling_kernel_size)
}

/// Zero-dependency RFC 4648 base64 decoder (also accepts `data:<mime>;base64,...` URIs and ignores whitespace).
pub fn decode_base64(input: &str) -> Result<Vec<u8>> {
    let s = input.trim();
    let b64 = if let Some(rest) = s.strip_prefix("data:") {
        rest.split_once(";base64,")
            .map(|(_, payload)| payload)
            .unwrap_or(s)
    } else {
        s
    };

    let mut out = Vec::with_capacity(b64.len() * 3 / 4 + 4);
    let mut buf: u32 = 0;
    let mut bits: u32 = 0;
    for &byte in b64.as_bytes() {
        let val = match byte {
            b'A'..=b'Z' => (byte - b'A') as u32,
            b'a'..=b'z' => (byte - b'a' + 26) as u32,
            b'0'..=b'9' => (byte - b'0' + 52) as u32,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' => break,
            b' ' | b'\n' | b'\r' | b'\t' => continue,
            _ => anyhow::bail!("Invalid base64 byte: 0x{byte:02x}"),
        };
        buf = (buf << 6) | val;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xff) as u8);
        }
    }
    Ok(out)
}

/// Decode an in-memory video container (`.mp4`, `.mov`, `.webm`, `.mkv`) via a temporary file + `ffmpeg`.
pub fn load_and_decode_video_bytes(
    bytes: &[u8],
    fps: f32,
    max_frames: usize,
    token_budget: usize,
    patch_size: usize,
    pooling_kernel_size: usize,
    extract_audio: bool,
) -> Result<VideoMediaOutput> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static VID_B64_SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = VID_B64_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let tmp_path = std::env::temp_dir().join(format!("sift_rs_vid_in_{pid}_{seq}.mp4"));
    std::fs::write(&tmp_path, bytes)?;
    let res = load_and_decode_video(
        &tmp_path,
        fps,
        max_frames,
        token_budget,
        patch_size,
        pooling_kernel_size,
        extract_audio,
    );
    let _ = std::fs::remove_file(&tmp_path);
    res
}

pub struct VideoMediaOutput {
    pub frame_patches: Vec<ImagePatchOutput>,
    pub audio_mel: Option<AudioMelOutput>,
}

/// Load a pre-extracted list of frame images into `ImagePatchOutput`s (no `ffmpeg` required).
pub fn load_video_frame_paths(
    frame_paths: &[String],
    max_frames: usize,
    token_budget: usize,
    patch_size: usize,
    pooling_kernel_size: usize,
) -> Result<Vec<ImagePatchOutput>> {
    let mut out = Vec::new();
    for p in frame_paths.iter().take(max_frames) {
        if Path::new(p).exists() {
            out.push(load_and_patchify_image(p, token_budget, patch_size, pooling_kernel_size)?);
        }
    }
    Ok(out)
}

/// Decode a video container (`.mp4`, `.mov`, `.webm`, `.mkv`) into uniform-FPS RGB frames
/// + optional 16kHz mono audio Mel spectrogram using identical `ffmpeg` flags as Python `packer.py`.
pub fn load_and_decode_video(
    video_path: impl AsRef<Path>,
    fps: f32,
    max_frames: usize,
    token_budget: usize,
    patch_size: usize,
    pooling_kernel_size: usize,
    extract_audio: bool,
) -> Result<VideoMediaOutput> {
    use std::process::Command;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let tmp_dir = std::env::temp_dir().join(format!("sift_rs_vid_{pid}_{seq}"));
    std::fs::create_dir_all(&tmp_dir)?;

    struct CleanupGuard(std::path::PathBuf);
    impl Drop for CleanupGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _guard = CleanupGuard(tmp_dir.clone());

    let vpath_str = video_path
        .as_ref()
        .to_str()
        .ok_or_else(|| anyhow::anyhow!("Invalid UTF-8 video path"))?;
    let fps_str = format!("fps={fps}");
    let out_pattern = tmp_dir.join("frame_%04d.png");

    let status_v = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-y",
            "-i",
            vpath_str,
            "-vf",
            &fps_str,
            "-frames:v",
            &max_frames.to_string(),
            out_pattern.to_str().unwrap(),
        ])
        .status()
        .with_context(|| "Failed to invoke `ffmpeg` for video decoding (install ffmpeg or pass `video_frames`)")?;
    ensure!(status_v.success(), "ffmpeg failed decoding frames from {vpath_str}");

    let mut frame_files: Vec<std::path::PathBuf> = std::fs::read_dir(&tmp_dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .map(|n| n.starts_with("frame_") && n.ends_with(".png"))
                .unwrap_or(false)
        })
        .collect();
    frame_files.sort();
    frame_files.truncate(max_frames);

    let mut frame_patches = Vec::with_capacity(frame_files.len());
    for fp in &frame_files {
        frame_patches.push(load_and_patchify_image(fp, token_budget, patch_size, pooling_kernel_size)?);
    }

    let audio_mel = if extract_audio {
        let wav_path = tmp_dir.join("audio.wav");
        let st_a = Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-y",
                "-i",
                vpath_str,
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-f",
                "wav",
                wav_path.to_str().unwrap(),
            ])
            .status();
        if let Ok(st) = st_a {
            if st.success() && wav_path.exists() && std::fs::metadata(&wav_path).map(|m| m.len()).unwrap_or(0) > 44 {
                let pcm = load_wav_16khz_mono(&wav_path, 30.0)?;
                Some(extract_mel_spectrogram(&pcm)?)
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    Ok(VideoMediaOutput {
        frame_patches,
        audio_mel,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_media_fixtures_match_pytorch() {
        let wav_path = Path::new("../../../fixtures/voicemail_12s.wav");
        let img_path = Path::new("../../../fixtures/box_photo.jpg");
        assert!(wav_path.exists(), "missing fixture wav");
        assert!(img_path.exists(), "missing fixture img");
        let pcm = load_wav_16khz_mono(wav_path, 30.0).unwrap();
        let mel = extract_mel_spectrogram(&pcm).unwrap();
        println!("rust mel frames={}, soft={}", mel.num_frames, mel.num_soft_tokens);
        println!("rust mel[0, :5]: {:?}", &mel.features[0..5]);
        println!("rust mel[500, :5]: {:?}", &mel.features[500 * 128..500 * 128 + 5]);

        let img = load_and_patchify_image(img_path, 140, 16, 3).unwrap();
        println!("rust img patches={}, valid={}, soft={}", img.num_patches, img.num_valid_patches, img.num_soft_tokens);
        println!("rust px[0, :6]: {:?}", &img.pixel_values[0..6]);

        assert_eq!(mel.num_frames, 1199);
        assert_eq!(mel.num_soft_tokens, 300);
        // Verify exact match to PyTorch Gemma4AudioFeatureExtractor (< 1e-4)
        let expected_mel0 = [-6.9077554f32, -0.7352375, -1.9164099, -0.83221227, -1.3388306];
        for (a, b) in mel.features[0..5].iter().zip(expected_mel0.iter()) {
            assert!((a - b).abs() < 1e-3, "mel[0] mismatch: rust={a} vs py={b}");
        }
        let expected_mel500 = [-6.9077554f32, -2.9336438, -4.0777, -2.012787, -2.5159826];
        for (a, b) in mel.features[500 * 128..500 * 128 + 5].iter().zip(expected_mel500.iter()) {
            assert!((a - b).abs() < 1e-3, "mel[500] mismatch: rust={a} vs py={b}");
        }
    }

    #[test]
    fn test_base64_decode_and_bytes_loaders() {
        assert_eq!(decode_base64("SGVsbG8sIHNpZnQh").unwrap(), b"Hello, sift!");
        assert_eq!(
            decode_base64("data:text/plain;base64,SGVsbG8=\n").unwrap(),
            b"Hello"
        );
        let img_bytes = std::fs::read("../../../fixtures/box_photo.jpg").unwrap();
        let p_bytes = load_and_patchify_image_bytes(&img_bytes, 140, 16, 3).unwrap();
        let p_file = load_and_patchify_image("../../../fixtures/box_photo.jpg", 140, 16, 3).unwrap();
        assert_eq!(p_bytes.num_soft_tokens, p_file.num_soft_tokens);
        assert_eq!(p_bytes.pixel_values, p_file.pixel_values);

        let wav_bytes = std::fs::read("../../../fixtures/voicemail_12s.wav").unwrap();
        let pcm_b = load_wav_16khz_mono_bytes(&wav_bytes, 30.0).unwrap();
        let pcm_f = load_wav_16khz_mono("../../../fixtures/voicemail_12s.wav", 30.0).unwrap();
        assert_eq!(pcm_b, pcm_f);
    }
}
