//! Model-limit-driven long-text splitting and sequential chunk synthesis with join.
//!
//! Splitting happens ONLY when one pass exceeds the model's own limits:
//! - token count (measured with the model's tokenizer via `speech_model_info_open`) above `max_text_tokens`, or
//! - estimated duration (`estimate_seconds`, scaled by `duration_scale`) above `length.max_seconds`.
//! Text within both limits is never split. When split, chunks are synthesized strictly one
//! after another in order and their raw audio is concatenated into a single waveform before
//! the caller applies voice effects / speed / trailing silence.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::Arc;

use crate::audio;
use crate::engine::{Engine, JobMsg, SynthAudio, SynthJob};
use crate::models;
use crate::speech::FileModelInfo;
use crate::store::{self, Dictionary, Generation, StageTiming};
use crate::trf;

/// Upper bound on chunks for a single request (safety guard against runaway splitting).
pub const MAX_LONG_TEXT_CHUNKS: usize = 512;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModelLimits {
    pub max_tokens: usize,
    pub max_seconds: f64,
}

fn limits_fallback(root: &Path, model_id: &str) -> ModelLimits {
    ModelLimits {
        max_tokens: 0,
        max_seconds: models::resolve_model(root, model_id)
            .map(|s| s.max_seconds)
            .unwrap_or(store::MODEL_MAX_SECONDS),
    }
}

// Only max_text_tokens / text_tokens are read from the lightweight handle; we never call
// speech_model_info_option_range, which corrupts subsequent model loading in this speech.dll build.
fn limits_from_info(root: &Path, info: &FileModelInfo<'_>, model_id: &str) -> ModelLimits {
    let mut out = limits_fallback(root, model_id);
    out.max_tokens = info.max_text_tokens();
    out
}

/// Whether model-limit auto-splitting is allowed for this request. Disabled when
/// `split_long_text == false`, manual `seconds` is set, explicit `max_seconds` cap is set,
/// or continuation mode is active (matching official `RequestPlan.can_split`).
pub fn should_auto_split(generation: &Generation, has_continuation: bool) -> bool {
    generation.split_long_text
        && generation.seconds.is_none()
        && generation.max_seconds.is_none()
        && !has_continuation
}

/// Plan chunks on already-prepared condition text (`condition_text` = exact string that will
/// be sent to the model; dictionary already applied). Splits ONLY when the model's token limit
/// or duration limit is exceeded. Returns `(chunks, limits, measured_tokens)`.
pub fn plan_condition_chunks(
    engine: &Engine,
    root: &Path,
    model_id: &str,
    condition_text: &str,
    original_text: Option<&str>,
    generation: &Generation,
    has_continuation: bool,
) -> Result<(Vec<String>, ModelLimits, bool), String> {
    let fallback = limits_fallback(root, model_id);
    let normalized_text = store::normalize_text(condition_text, true);
    let normalized_orig = original_text
        .filter(|s| !s.trim().is_empty())
        .map(|s| store::normalize_text(s, true))
        .unwrap_or_default();
    let local_gguf = models::resolve_model(root, model_id)
        .and_then(|resolved| models::resolve_model_file(root, &resolved));

    // Manual `seconds`, explicit `max_seconds`, `split_long_text=false`, or continuation keeps one pass.
    if !should_auto_split(generation, has_continuation) {
        if let Some(gguf) = local_gguf {
            if let Ok(limits) =
                engine.with_file_model_info(&gguf, |info| Ok(limits_from_info(root, info, model_id)))
            {
                return Ok((vec![normalized_text], limits, true));
            }
        }
        return Ok((vec![normalized_text], fallback, false));
    }
    let empty_dict = Dictionary::new();
    let orig = normalized_orig;
    if let Some(gguf) = local_gguf {
        let result: Result<(Vec<String>, ModelLimits), String> =
            engine.with_file_model_info(&gguf, |info| {
                let limits = limits_from_info(root, info, model_id);
                let max_tok = match (limits.max_tokens, generation.max_text_len) {
                    (m, Some(u)) if m > 0 => m.min(u),
                    (_, Some(u)) => u,
                    (m, None) => m,
                };
                let max_sec = limits.max_seconds;
                let counter = |chunk: &str| -> Result<usize, String> {
                    let full = if orig.trim().is_empty() {
                        chunk.to_string()
                    } else {
                        format!("{orig}{chunk}")
                    };
                    info.text_tokens(&full)
                        .map(|(n, _)| n)
                        .map_err(|e| e.to_string())
                        .and_then(|n| {
                            info.text_tokens(chunk)
                                .map(|(m, _)| m.max(n))
                                .map_err(|e| e.to_string())
                        })
                };
                let counter_ref: store::TokenCounter<'_> = &counter;
                let parts = store::split_for_model_limits(
                    &normalized_text,
                    &empty_dict,
                    generation.duration_scale,
                    max_tok,
                    max_sec,
                    Some(counter_ref),
                )?;
                let parts = refine_parts(
                    parts,
                    &empty_dict,
                    max_sec,
                    max_tok,
                    &counter,
                    0,
                    generation.duration_scale,
                )?;
                Ok((parts, limits))
            });
        return match result {
            Ok((parts, limits)) => Ok((parts, limits, true)),
            Err(e) => Err(trf!("モデルのトークン上限を計測できませんでした: {}", e)),
        };
    }
    let max_tok = generation.max_text_len.unwrap_or(0);
    let parts = store::split_for_model_limits(
        &normalized_text,
        &empty_dict,
        generation.duration_scale,
        max_tok,
        fallback.max_seconds,
        None,
    )?;
    let counter = |_: &str| Ok(0usize);
    let parts = refine_parts(
        parts,
        &empty_dict,
        fallback.max_seconds,
        max_tok,
        &counter,
        0,
        generation.duration_scale,
    )?;
    Ok((parts, fallback, false))
}

fn chunk_fits(
    chunk: &str,
    dict: &Dictionary,
    max_seconds: f64,
    max_tokens: usize,
    counter: &dyn Fn(&str) -> Result<usize, String>,
    scale: f64,
) -> bool {
    if max_tokens > 0 {
        match counter(chunk) {
            Ok(n) if n <= max_tokens => {}
            _ => return false,
        }
    }
    let reading = store::apply_dictionary_preserving_tags(chunk, dict);
    store::estimate_seconds(&reading, dict, scale) <= max_seconds + 1e-6
}

fn strip_outer_scoped(text: &str) -> (String, &str, String) {
    for name in store::SCOPED_TAGS {
        let open = format!("<{name}>");
        let close = format!("</{name}>");
        if text.starts_with(&open) && text.ends_with(&close) && text.len() > open.len() + close.len() {
            let inner = &text[open.len()..text.len() - close.len()];
            if !inner.contains(&close) {
                return (open, inner, close);
            }
        }
    }
    (String::new(), text, String::new())
}

fn refine_parts(
    chunks: Vec<String>,
    dict: &Dictionary,
    max_seconds: f64,
    max_tokens: usize,
    counter: &dyn Fn(&str) -> Result<usize, String>,
    depth: usize,
    scale: f64,
) -> Result<Vec<String>, String> {
    if chunks.len() > MAX_LONG_TEXT_CHUNKS || depth >= 64 {
        return Err(trf!(
            "長文の分割数が上限（{} チャンク）を超えました。文章を短くしてください。",
            MAX_LONG_TEXT_CHUNKS
        ));
    }
    let mut out = Vec::new();
    for chunk in chunks {
        if chunk_fits(&chunk, dict, max_seconds, max_tokens, counter, scale) {
            out.push(chunk);
            continue;
        }
        let (prefix, inner, suffix) = strip_outer_scoped(&chunk);
        let sub = store::split_for_model_limits(inner, dict, scale, max_tokens, max_seconds, None)?;
        let candidates: Vec<String> = if sub.len() > 1 {
            sub.into_iter().map(|p| format!("{prefix}{p}{suffix}")).collect()
        } else {
            let mut tag_spans = Vec::new();
            let mut i = 0;
            while i < inner.len() {
                if let Some(end) = tag_end(inner, i) {
                    tag_spans.push((i, end));
                    i = end;
                } else {
                    i += inner[i..].chars().next().unwrap().len_utf8();
                }
            }
            let in_tag = |pos: usize| tag_spans.iter().any(|(a, b)| pos > *a && pos < *b);
            let bounds: Vec<usize> = (0..=inner.len())
                .filter(|p| inner.is_char_boundary(*p) && !in_tag(*p))
                .collect();
            if bounds.len() < 3 {
                out.push(chunk.clone());
                continue;
            }
            let mid = bounds[bounds.len() / 2];
            if mid == 0 || mid == inner.len() {
                out.push(chunk.clone());
                continue;
            }
            vec![
                format!("{prefix}{}{suffix}", &inner[..mid]),
                format!("{prefix}{}{suffix}", &inner[mid..]),
            ]
        };
        let mut progressed = false;
        for cand in candidates {
            if cand.is_empty() || cand == chunk {
                continue;
            }
            progressed = true;
            out.extend(refine_parts(vec![cand], dict, max_seconds, max_tokens, counter, depth + 1, scale)?);
        }
        if !progressed {
            out.push(chunk);
        }
    }
    if out.len() > MAX_LONG_TEXT_CHUNKS {
        return Err(trf!(
            "長文の分割数が上限（{} チャンク）を超えました。文章を短くしてください。",
            MAX_LONG_TEXT_CHUNKS
        ));
    }
    Ok(out)
}

fn tag_end(s: &str, i: usize) -> Option<usize> {
    let b = s.as_bytes();
    if b.get(i) == Some(&b'[') {
        s[i..].find(']').map(|d| i + d + 1)
    } else if b.get(i) == Some(&b'<') {
        s[i..].find('>').map(|d| i + d + 1)
    } else {
        None
    }
}

/// Compute the per-chunk seed matching official `used_seed + chunk_index` progression.
pub fn chunk_seed(base_seed: Option<i64>, first_seed: i64, chunk_index: usize) -> Option<i64> {
    if chunk_index == 0 {
        return base_seed;
    }
    base_seed
        .or_else(|| (first_seed >= 0).then_some(first_seed))
        .map(|s| (s.saturating_add(chunk_index as i64)).rem_euclid(store::MAX_SEED + 1))
}

/// Extract a clean, trimmed active-speech excerpt from chunk 1 for speaker anchoring.
/// Returns `None` when the chunk is too quiet or has less than 2.0 s of active speech so
/// we never anchor on silence, noise, or a tiny breath/fragment.
/// - Trims leading/trailing silence below `(peak * 0.01).max(0.0005)`.
/// - Caps excerpt at 12.0 s (clean timbre without accumulating artifacts).
/// - Softly scales down only if peak > 0.98 (prevents clipping into the encoder).
/// - Applies a 10 ms cosine fade-in/out so the codec encoder sees no step discontinuity.
pub fn extract_clean_anchor_samples(samples: &[f32], sample_rate: u32) -> Option<Vec<f32>> {
    if samples.is_empty() || sample_rate == 0 {
        return None;
    }
    let peak = samples.iter().fold(0.0f32, |m, &s| {
        if s.is_finite() { m.max(s.abs()) } else { m }
    });
    if peak < 0.02 {
        return None;
    }
    let threshold = (peak * 0.01).max(0.0005);
    let first = samples.iter().position(|&s| s.abs() >= threshold)?;
    let last = samples.iter().rposition(|&s| s.abs() >= threshold)?;
    if last <= first {
        return None;
    }
    let min_samples = (sample_rate as usize).saturating_mul(2); // >= 2.0 s active speech
    let max_samples = (sample_rate as usize).saturating_mul(12); // <= 12.0 s cap
    let active_len = last - first + 1;
    if active_len < min_samples {
        return None;
    }
    let end = first + active_len.min(max_samples);
    let mut out = samples[first..end].to_vec();
    if peak > 0.98 {
        let gain = 0.95 / peak;
        for s in &mut out {
            *s *= gain;
        }
    }
    let fade_len = ((sample_rate as f64 * 0.010).round() as usize).min(out.len() / 8);
    if fade_len > 1 {
        let denom = (fade_len - 1) as f64;
        for k in 0..fade_len {
            let w = (0.5 * (1.0 - (std::f64::consts::PI * k as f64 / denom).cos())) as f32;
            out[k] *= w;
            let tail_i = out.len() - 1 - k;
            out[tail_i] *= w;
        }
    }
    Some(out)
}

/// Join synthesized chunk waveforms. When `pause_seconds <= 0.0` (or non-finite), chunks
/// are concatenated losslessly with zero padding. When `pause_seconds > 0.0` (clamped to
/// `0.0..=2.0`), inserts `pause_seconds` of silence between adjacent chunks with a smooth
/// 3 ms cosine fade-out/fade-in at chunk boundaries to avoid any clicks or pops.
pub fn join_chunk_waveforms(chunks: &[&[f32]], sample_rate: u32, pause_seconds: f32) -> Vec<f32> {
    if chunks.is_empty() {
        return Vec::new();
    }
    let pause = if pause_seconds.is_finite() {
        pause_seconds.clamp(0.0, 2.0)
    } else {
        0.0
    };
    if pause <= 0.0 || chunks.len() == 1 || sample_rate == 0 {
        let total_len: usize = chunks.iter().map(|c| c.len()).sum();
        let mut out = Vec::with_capacity(total_len);
        for c in chunks {
            out.extend_from_slice(c);
        }
        return out;
    }
    let pause_n = (pause * sample_rate as f32).round() as usize;
    let max_fade = (sample_rate as f64 * 0.003).round() as usize;
    let total_len: usize =
        chunks.iter().map(|c| c.len()).sum::<usize>() + pause_n.saturating_mul(chunks.len() - 1);
    let mut out = Vec::with_capacity(total_len);
    for (i, chunk) in chunks.iter().enumerate() {
        let start_idx = out.len();
        out.extend_from_slice(chunk);
        let len = chunk.len();
        if len > 1 && max_fade > 1 {
            let fade_len = max_fade.min(len / 4);
            if fade_len > 1 {
                let denom = (fade_len - 1) as f64;
                if i > 0 {
                    for k in 0..fade_len {
                        let w = (0.5 * (1.0 - (std::f64::consts::PI * k as f64 / denom).cos())) as f32;
                        out[start_idx + k] *= w;
                    }
                }
                if i + 1 < chunks.len() {
                    for k in 0..fade_len {
                        let w = (0.5 * (1.0 - (std::f64::consts::PI * k as f64 / denom).cos())) as f32;
                        out[start_idx + len - 1 - k] *= w;
                    }
                }
            }
        }
        if i + 1 < chunks.len() && pause_n > 0 {
            out.extend(std::iter::repeat(0.0f32).take(pause_n));
        }
    }
    out
}

/// Synthesize one logical text to one raw waveform: if `condition_text` fits model limits,
/// run a single pass (with `tx` progress); otherwise split minimally and synthesize chunks one
/// after another in order.
///
/// Quality-first speaker consistency:
/// - When the caller provided a speaker reference (`reference_wav`, `reference_wavs`, or
///   `ref_embed`), every chunk uses that exact original reference untouched.
/// - When NO speaker reference was given (speaker `None` or `voice_caption`), once a chunk
///   yields a clean active-speech excerpt (2-12 s, trimmed, peak <= 0.95, 10 ms fades), it is
///   compiled once into a `.gguf` voice file on CPU (`--keep-loudness`, 99 dB SNR parity) and
///   reused for all subsequent chunks with conservative speaker guidance (`cfg_scale_speaker <= 3.0`,
///   `speaker_kv_scale = None`). The anchor is never overwritten by later chunks.
pub fn synthesize_auto_joined(
    eng: &mut Engine,
    root: &Path,
    condition_text: &str,
    base_job: &SynthJob,
    tx: Option<&Sender<JobMsg>>,
    label: &str,
    offset: f32,
    span: f32,
    cancel: Arc<AtomicBool>,
) -> Result<(SynthAudio, usize), String> {
    let has_continuation = base_job.continuation_wav.is_some();
    let (chunks, limits, _) = plan_condition_chunks(
        eng,
        root,
        &base_job.model_id,
        condition_text,
        base_job.original_text.as_deref(),
        &base_job.generation,
        has_continuation,
    )?;

    if chunks.len() <= 1 {
        let out = eng.synthesize(root, base_job, tx, label, offset, span, cancel)?;
        return Ok((out, 1));
    }

    let total_started = std::time::Instant::now();
    let mut timings: Vec<StageTiming> = Vec::new();

    let total = chunks.len();
    let work_dir = root.join("outputs/internal").join(format!("longtext_{}", store::uid()));
    std::fs::create_dir_all(&work_dir).map_err(|e| trf!("保存先を作成できません: {}", e))?;

    let should_anchor = base_job.reference_wav.is_none()
        && base_job.reference_wavs.is_empty()
        && base_job.ref_embed.is_none();
    let mut anchor_voice: Option<std::path::PathBuf> = None;

    let mut chunk_waveforms: Vec<Vec<f32>> = Vec::with_capacity(total);
    let mut rate: u32 = 0;
    let mut first_seed = -1i64;
    let mut last_device = String::new();
    let base_seed = base_job.seed.or(base_job.generation.seed);

    for (i, chunk) in chunks.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err(crate::i18n::t("キャンセルされました").to_string());
        }
        if let Some(sender) = tx {
            let _ = sender.send(JobMsg::Progress {
                label: trf!("{}分割チャンク {}/{} を順番に生成…", label, i + 1, total),
                fraction: Some(offset + span * (i as f32 / total as f32) * 0.8),
            });
        }

        let mut generation = base_job.generation.clone();
        let (reference_wav, reference_wavs, ref_embed, voice_caption, ref_normalize_db, ref_keep_loudness) =
            if should_anchor {
                if let Some(anchor_gguf) = &anchor_voice {
                    // Conservative guidance cap for synthetic anchor audio prevents amplifying
                    // codec round-trip artifacts while preserving speaker identity.
                    generation.cfg_scale_speaker = generation.cfg_scale_speaker.min(3.0);
                    generation.speaker_kv_scale = None;
                    (Some(anchor_gguf.clone()), Vec::new(), None, String::new(), None, false)
                } else {
                    (None, Vec::new(), None, base_job.voice_caption.clone(), None, false)
                }
            } else {
                (
                    base_job.reference_wav.clone(),
                    base_job.reference_wavs.clone(),
                    base_job.ref_embed.clone(),
                    base_job.voice_caption.clone(),
                    base_job.ref_normalize_db,
                    base_job.ref_keep_loudness,
                )
            };

        let seed = chunk_seed(base_seed, first_seed, i);
        let synth = SynthJob {
            text: chunk.clone(),
            model_id: base_job.model_id.clone(),
            device: base_job.device.clone(),
            voice_caption,
            style_caption: base_job.style_caption.clone(),
            reference_wav,
            reference_wavs,
            ref_embed,
            ref_normalize_db,
            ref_keep_loudness,
            max_ref_seconds: base_job.max_ref_seconds,
            extract_ref_voice: base_job.extract_ref_voice,
            continuation_wav: None,
            original_text: None,
            generation,
            codec_decoder: base_job.codec_decoder.clone(),
            seed,
            max_seconds: if base_job.max_seconds < limits.max_seconds {
                base_job.max_seconds
            } else {
                limits.max_seconds
            },
            chunk_pause_seconds: base_job.chunk_pause_seconds,
        };

        let chunk_offset = offset + span * (i as f32 / total as f32) * 0.8;
        let chunk_span = (span / total as f32) * 0.8;
        let chunk_started = std::time::Instant::now();
        let out = eng.synthesize(
            root,
            &synth,
            tx,
            &trf!("{}チャンク {}/{}", label, i + 1, total),
            chunk_offset,
            chunk_span,
            cancel.clone(),
        )?;
        timings.push(StageTiming {
            stage: format!("chunk_{:02}", i + 1),
            ms: chunk_started.elapsed().as_secs_f64() * 1000.0,
        });

        if out.audio.is_empty() {
            return Err(trf!("分割チャンク {} の生成結果が空でした。", i + 1));
        }
        if i == 0 {
            first_seed = out.seed;
            rate = out.sample_rate;
        }
        last_device = out.device.clone();
        if out.sample_rate != rate {
            return Err(trf!(
                "チャンクのサンプルレートが一致しません ({} Hz vs {} Hz)。",
                out.sample_rate,
                rate
            ));
        }
        let raw_path = work_dir.join(format!("chunk_{:03}.wav", i + 1));
        audio::write_wav_pcm24(&raw_path, &out.audio, out.sample_rate)?;

        // Build the 1st-generation CPU anchor voice file exactly once when no speaker ref was given.
        if should_anchor && anchor_voice.is_none() && i + 1 < total {
            if let Some(clean_excerpt) = extract_clean_anchor_samples(&out.audio, out.sample_rate) {
                let model_gguf = eng
                    .loaded_model_path()
                    .map(|p| p.to_path_buf())
                    .or_else(|| {
                        models::resolve_model(root, &base_job.model_id)
                            .and_then(|r| models::resolve_model_file(root, &r))
                    });
                if let Some(model_path) = model_gguf {
                    let anchor_wav = work_dir.join("anchor_clean.wav");
                    let anchor_gguf = work_dir.join("anchor_voice.gguf");
                    let anchor_started = std::time::Instant::now();
                    if audio::write_wav_pcm24(&anchor_wav, &clean_excerpt, out.sample_rate).is_ok() {
                        if let Ok(()) = crate::engine::build_voice_file(
                            root,
                            &model_path,
                            &[anchor_wav],
                            &anchor_gguf,
                            None,
                            true, // --keep-loudness: avoid boosting quiet/whisper noise floor
                        ) {
                            timings.push(StageTiming {
                                stage: "anchor_voice".to_string(),
                                ms: anchor_started.elapsed().as_secs_f64() * 1000.0,
                            });
                            anchor_voice = Some(anchor_gguf);
                        }
                    }
                }
            }
        }

        chunk_waveforms.push(out.audio);
    }

    let join_started = std::time::Instant::now();
    let slices: Vec<&[f32]> = chunk_waveforms.iter().map(|v| v.as_slice()).collect();
    let combined = join_chunk_waveforms(&slices, rate, base_job.chunk_pause_seconds);
    timings.push(StageTiming {
        stage: "join_chunks".to_string(),
        ms: join_started.elapsed().as_secs_f64() * 1000.0,
    });
    timings.push(StageTiming {
        stage: "total".to_string(),
        ms: total_started.elapsed().as_secs_f64() * 1000.0,
    });

    Ok((
        SynthAudio {
            audio: combined,
            sample_rate: rate,
            seed: first_seed,
            device: last_device,
            timings,
        },
        total,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_limits_only_splits_when_over_limit() {
        let dict = Dictionary::new();
        // ~18 s speech (< 60 s) and < 1024 tokens: must NOT split.
        let short = "これは普通の長さの文章です。ゆっくり読み上げます。".repeat(2);
        let c = |s: &str| Ok(s.chars().count());
        assert!(store::estimate_seconds(&short, &dict, 1.0) < 60.0);
        assert!(store::fits_model_limits(&short, &dict, 1.0, 1024, 60.0, Some(&c)).unwrap());
        let one = store::split_for_model_limits(&short, &dict, 1.0, 1024, 60.0, Some(&c)).unwrap();
        assert_eq!(one, vec![short.clone()]);

        // Artificially small token budget triggers minimal token-driven splitting.
        let total_tok = short.chars().count();
        let budget = total_tok / 3;
        let counter = |s: &str| Ok(s.chars().count());
        let parts = store::split_for_model_limits(&short, &dict, 1.0, budget, 60.0, Some(&counter)).unwrap();
        assert!((3..=4).contains(&parts.len()), "unexpected chunk count {}", parts.len());
        for p in &parts {
            assert!(p.chars().count() <= budget);
            assert!(store::estimate_seconds(p, &dict, 1.0) <= 60.0 + 1e-6);
        }
        assert_eq!(parts.concat(), short);

        // Duration limit exceeded -> chunks each within max_seconds.
        let long = "今日は晴れています。".repeat(60);
        let by_sec = store::split_for_model_limits(&long, &dict, 1.0, 0, 30.0, None).unwrap();
        assert!(by_sec.len() > 1);
        for p in &by_sec {
            assert!(store::estimate_seconds(p, &dict, 1.0) <= 30.0 + 1e-6);
        }
    }

    #[test]
    fn whitespace_survives_split_and_refine() {
        let dict = Dictionary::new();
        let text = "The quick brown fox jumps over the lazy dog. ".repeat(12);
        let parts = store::split_for_model_limits(&text, &dict, 1.0, 0, 5.0, None).unwrap();
        assert!(parts.len() > 1);
        assert_eq!(parts.concat(), text);
        let counter = |s: &str| Ok(s.chars().count());
        let refined = refine_parts(parts.clone(), &dict, 5.0, 0, &counter, 0, 1.0).unwrap();
        assert_eq!(refined.concat(), text, "refine_parts must keep whitespace");
    }

    #[test]
    fn manual_seconds_max_seconds_disabled_and_continuation_disable_auto_split() {
        let mut g = Generation::default();
        assert!(should_auto_split(&g, false));
        assert!(!should_auto_split(&g, true), "continuation must disable auto-split");
        g.seconds = Some(45.0);
        assert!(!should_auto_split(&g, false), "manual seconds must disable auto-split");
        g.seconds = None;
        g.max_seconds = Some(30.0);
        assert!(!should_auto_split(&g, false), "explicit max_seconds must disable auto-split");
        g.max_seconds = None;
        g.split_long_text = false;
        assert!(!should_auto_split(&g, false), "split_long_text=false must disable auto-split");
    }

    #[test]
    fn join_concatenates_without_extra_silence_padding_and_supports_pause() {
        let a = vec![0.5f32; 4800];
        let b = vec![-0.5f32; 2400];
        let combined = join_chunk_waveforms(&[&a, &b], 48_000, 0.0);
        assert_eq!(combined.len(), 4800 + 2400);
        assert_eq!(&combined[..4800], &a[..]);
        assert_eq!(&combined[4800..], &b[..]);

        let paused = join_chunk_waveforms(&[&a, &b], 48_000, 0.3);
        let pause_n = (0.3f32 * 48_000.0).round() as usize;
        assert_eq!(paused.len(), 4800 + pause_n + 2400);
        // Boundaries fade smoothly to zero to avoid clicks.
        assert!(paused[4800 - 1].abs() < 1e-4);
        assert!(paused[4800 + pause_n].abs() < 1e-4);
        assert!(paused[4800..4800 + pause_n].iter().all(|&x| x == 0.0));
        // Interior samples remain untouched.
        assert!((paused[1000] - 0.5).abs() < 1e-6);
        assert!((paused[4800 + pause_n + 1000] - (-0.5)).abs() < 1e-6);
    }

    #[test]
    fn chunk_seed_progression_matches_official() {
        assert_eq!(chunk_seed(Some(42), -1, 0), Some(42));
        assert_eq!(chunk_seed(Some(42), 42, 1), Some(43));
        assert_eq!(chunk_seed(Some(42), 42, 2), Some(44));
        assert_eq!(chunk_seed(None, -1, 0), None);
        assert_eq!(chunk_seed(None, 1000, 1), Some(1001));
        assert_eq!(chunk_seed(Some(store::MAX_SEED), store::MAX_SEED, 1), Some(0));
    }

    #[test]
    fn clean_anchor_extractor_filters_silence_short_and_clips() {
        let sr = 48_000u32;
        // Too quiet -> None
        assert!(extract_clean_anchor_samples(&vec![0.005; sr as usize * 3], sr).is_none());
        // Too short (< 2.0 s active speech) -> None
        let mut short = vec![0.0f32; sr as usize * 3];
        for s in &mut short[1000..1000 + sr as usize] {
            *s = 0.5;
        }
        assert!(extract_clean_anchor_samples(&short, sr).is_none());
        // Clean 4 s active speech surrounded by 1 s silence on each side, peak > 0.98
        let mut loud = vec![0.0f32; sr as usize * 6];
        for s in &mut loud[sr as usize..sr as usize * 5] {
            *s = 0.99;
        }
        let excerpt = extract_clean_anchor_samples(&loud, sr).expect("valid excerpt");
        assert_eq!(excerpt.len(), sr as usize * 4);
        let max_amp = excerpt.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        assert!(max_amp <= 0.951, "peak should be scaled down to <= 0.95, got {max_amp}");
        assert!(excerpt[0].abs() < 1e-4, "fade-in applied");
        assert!(excerpt[excerpt.len() - 1].abs() < 1e-4, "fade-out applied");
        // Capped at 12.0 s
        let long = vec![0.4f32; sr as usize * 20];
        let capped = extract_clean_anchor_samples(&long, sr).expect("capped excerpt");
        assert_eq!(capped.len(), sr as usize * 12);
    }
}
