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
use crate::store::{self, Dictionary, Generation};
use crate::trf;

/// Upper bound on chunks for a single request (safety guard against runaway splitting).
pub const MAX_LONG_TEXT_CHUNKS: usize = 512;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModelLimits {
    pub max_tokens: usize,
    pub max_seconds: f64,
}

fn limits_fallback(model_id: &str) -> ModelLimits {
    ModelLimits {
        max_tokens: 0,
        max_seconds: models::find_model(model_id)
            .map(|s| s.max_seconds)
            .unwrap_or(store::MODEL_MAX_SECONDS),
    }
}

// Only max_text_tokens / text_tokens are read from the lightweight handle; we never call
// speech_model_info_option_range, which corrupts subsequent model loading in this speech.dll build.
fn limits_from_info(info: &FileModelInfo<'_>, model_id: &str) -> ModelLimits {
    let mut out = limits_fallback(model_id);
    out.max_tokens = info.max_text_tokens();
    out
}

/// Whether model-limit auto-splitting is allowed for this request. Manual `seconds` disables
/// splitting so each chunk never receives a stretched fixed duration.
pub fn should_auto_split(generation: &Generation) -> bool {
    generation.seconds.is_none()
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
) -> Result<(Vec<String>, ModelLimits, bool), String> {
    let fallback = limits_fallback(model_id);
    // Manual `seconds` is an explicit per-utterance duration from the user: never auto-split a
    // request that sets it (splitting and passing the same `seconds` to every chunk would stretch
    // each part unnaturally). The model's own token limit still applies in a single pass.
    if !should_auto_split(generation) {
        let measured = models::find_model(model_id)
            .and_then(|spec| models::local_model_file(root, spec))
            .and_then(|gguf| engine.with_file_model_info(&gguf, |info| Ok(limits_from_info(info, model_id))).ok())
            .is_some();
        let limits = if measured {
            let spec = models::find_model(model_id).unwrap();
            let gguf = models::local_model_file(root, spec).unwrap();
            engine
                .with_file_model_info(&gguf, |info| Ok(limits_from_info(info, model_id)))
                .unwrap_or(fallback)
        } else {
            fallback
        };
        return Ok((vec![condition_text.to_string()], limits, measured));
    }
    let empty_dict = Dictionary::new();
    let orig = original_text.unwrap_or("").to_string();
    if let Some(spec) = models::find_model(model_id) {
        if let Some(gguf) = models::local_model_file(root, spec) {
            let result: Result<(Vec<String>, ModelLimits), String> =
                engine.with_file_model_info(&gguf, |info| {
                    let limits = limits_from_info(info, model_id);
                    let max_tok = limits.max_tokens;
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
                        condition_text,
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
    }
    let parts = store::split_for_model_limits(
        condition_text,
        &empty_dict,
        generation.duration_scale,
        0,
        fallback.max_seconds,
        None,
    )?;
    let counter = |_: &str| Ok(0usize);
    let parts = refine_parts(parts, &empty_dict, fallback.max_seconds, 0, &counter, 0, generation.duration_scale)?;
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
    if chunks.len() > MAX_LONG_TEXT_CHUNKS {
        return Err(trf!(
            "長文の分割数が上限（{} チャンク）を超えました。文章を短くしてください。",
            MAX_LONG_TEXT_CHUNKS
        ));
    }
    let mut out = Vec::new();
    for chunk in chunks {
        if chunk_fits(&chunk, dict, max_seconds, max_tokens, counter, scale) || depth >= 10 {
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

/// Synthesize one logical text to one raw waveform: if `condition_text` fits model limits,
/// run a single pass (with `tx` progress); otherwise split minimally, synthesize chunks one
/// after another in order (each chunk generated independently; no continuation chaining of
/// synthesized audio, only chunk 1 inherits user-requested continuation), joined directly without extra padding.
/// Returned audio has NO effects/speed/silence applied so the caller applies them once to the
/// joined audio.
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
    let (chunks, limits, _) = plan_condition_chunks(
        eng,
        root,
        &base_job.model_id,
        condition_text,
        base_job.original_text.as_deref(),
        &base_job.generation,
    )?;

    if chunks.len() <= 1 {
        let out = eng.synthesize(root, base_job, tx, label, offset, span, cancel)?;
        return Ok((out, 1));
    }

    let total = chunks.len();
    let work_dir = root.join("outputs/internal").join(format!("longtext_{}", store::uid()));
    std::fs::create_dir_all(&work_dir).map_err(|e| trf!("保存先を作成できません: {}", e))?;

    let mut combined: Vec<f32> = Vec::new();
    let mut rate: u32 = 0;
    let mut first_seed = 0i64;
    let mut last_device = String::new();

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

        // Independent generation per chunk: never chain model output into the next chunk's
        // continuation (chaining synthesized audio degrades audio quality downstream).
        let generation = base_job.generation.clone();
        let (cont_wav, orig_text) = if i == 0 {
            (base_job.continuation_wav.clone(), base_job.original_text.clone())
        } else {
            (None, None)
        };
        let synth = SynthJob {
            text: chunk.clone(),
            model_id: base_job.model_id.clone(),
            device: base_job.device.clone(),
            voice_caption: base_job.voice_caption.clone(),
            style_caption: base_job.style_caption.clone(),
            reference_wav: base_job.reference_wav.clone(),
            extract_ref_voice: base_job.extract_ref_voice,
            continuation_wav: cont_wav.clone(),
            original_text: orig_text.clone(),
            generation: generation.clone(),
            codec_decoder: base_job.codec_decoder.clone(),
            seed: generation.seed,
            max_seconds: if base_job.max_seconds < limits.max_seconds {
                base_job.max_seconds
            } else {
                limits.max_seconds
            },
        };

        let chunk_offset = offset + span * (i as f32 / total as f32) * 0.8;
        let chunk_span = (span / total as f32) * 0.8;
        let out = eng.synthesize(
            root,
            &synth,
            tx,
            &trf!("{}チャンク {}/{}", label, i + 1, total),
            chunk_offset,
            chunk_span,
            cancel.clone(),
        )?;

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

        combined.extend_from_slice(&out.audio);
    }

    Ok((
        SynthAudio {
            audio: combined,
            sample_rate: rate,
            seed: first_seed,
            device: last_device,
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
    fn manual_seconds_disables_auto_split() {
        let mut g = Generation::default();
        assert!(should_auto_split(&g));
        g.seconds = Some(45.0);
        assert!(!should_auto_split(&g), "manual seconds must disable auto-split");
    }

    #[test]
    fn join_concatenates_without_extra_silence_padding() {
        let a = vec![0.5f32; 4800];
        let b = vec![-0.5f32; 2400];
        let mut combined = Vec::new();
        combined.extend_from_slice(&a);
        combined.extend_from_slice(&b);
        assert_eq!(combined.len(), 4800 + 2400);
        assert_eq!(&combined[..4800], &a[..]);
        assert_eq!(&combined[4800..], &b[..]);
    }
}
