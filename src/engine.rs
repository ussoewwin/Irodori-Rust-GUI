//! The speech.cpp engine wrapper (model cache, device resolution, synthesis options)
//! and background jobs used by the GUI.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};
use std::time::UNIX_EPOCH;

use sha2::{Digest, Sha256};

use crate::audio;
use crate::i18n::t;
use crate::trf;
use crate::models::{self, ModelSpec};
use crate::speech::{Device, OptValue, SpeechLib};
use crate::store::{
    self, Card, CardResult, Generation, Settings, Voice, VoiceEffects, REGISTRATION_SAMPLE_TEXT,
};

#[derive(Debug, Clone)]
pub enum JobMsg {
    VoicesChanged { select_voice_id: Option<String>, clear_clone_input: bool },
    Progress { label: String, fraction: Option<f32> },
    CardDone { card_id: String, result: CardResult, status: String, error: String },
    CardError { card_id: String, error: String },
    DesignDone { paths: Vec<String> },
    ModelProgress { model_id: String, downloaded: u64, total: u64 },
    ModelDone { model_id: String, ok: bool, error: Option<String> },
    JobDone { message: String, error: Option<String> },
}

struct LoadedModel {
    id: String,
    target_device: String,
    handle: *mut std::ffi::c_void,
    actual_device: String,
    added_voices: HashSet<String>,
}

/// Resolve "auto"/"gpu"/"cpu" or a specific device name, preferring discrete GPUs.
pub fn resolve_device(requested: &str, devices: &[Device]) -> String {
    let req = requested.trim();
    let lower = req.to_ascii_lowercase();
    let best = |kind: &str| -> Option<&Device> {
        devices
            .iter()
            .filter(|d| d.kind == kind)
            .max_by_key(|d| d.total_bytes)
    };
    if lower == "cpu" {
        return "cpu".to_string();
    }
    if lower == "auto" || lower == "gpu" {
        if let Some(d) = best("gpu") {
            return d.name.clone();
        }
        if let Some(d) = best("igpu") {
            return d.name.clone();
        }
        return if lower == "gpu" { "gpu".to_string() } else { "cpu".to_string() };
    }
    if let Some(d) = devices.iter().find(|d| d.name.eq_ignore_ascii_case(req)) {
        return d.name.clone();
    }
    resolve_device("auto", devices)
}

pub fn device_label(name: &str, devices: &[Device]) -> String {
    let found = devices
        .iter()
        .find(|d| d.name.eq_ignore_ascii_case(name))
        .or_else(|| {
            if name == "cpu" {
                devices.iter().find(|d| d.kind == "cpu")
            } else {
                None
            }
        });
    match found {
        Some(d) => {
            let suffix = match d.kind.as_str() {
                "gpu" => t("・外付けGPU"),
                "igpu" => t("・内蔵GPU"),
                _ => "",
            };
            if d.kind == "cpu" {
                trf!("CPU（{}）", d.description.trim())
            } else if d.description.trim().is_empty() {
                d.name.clone()
            } else {
                trf!("{}（{}{}）", d.name, d.description.trim(), suffix)
            }
        }
        None => name.to_string(),
    }
}

pub struct Engine {
    lib: SpeechLib,
    model: Option<LoadedModel>,
    pub devices: Vec<Device>,
    pub library_version: String,
}

// Access to the engine is serialized by a Mutex; the raw speech handle is owned by it.
unsafe impl Send for Engine {}

impl Engine {
    pub fn new(speech_dir: &Path) -> Result<Self, String> {
        let lib = SpeechLib::load(speech_dir)?;
        let devices = lib.list_devices();
        let version = lib.version();
        Ok(Self {
            lib,
            model: None,
            devices,
            library_version: version,
        })
    }

    /// Read tokenizer / model limits from a GGUF file via `speech_model_info_open`
    /// (no weights loaded, no GPU memory used) reusing the already-loaded speech library.
    pub fn with_file_model_info<T>(
        &self,
        gguf: &Path,
        f: impl FnOnce(&crate::speech::FileModelInfo<'_>) -> Result<T, String>,
    ) -> Result<T, String> {
        let info = self
            .lib
            .open_model_info(gguf)
            .map_err(|e| trf!("モデル情報を開けません ({}): {}", gguf.display(), e))?;
        f(&info)
    }

    pub fn unload(&mut self) {
        if let Some(m) = self.model.take() {
            self.lib.free_model(m.handle);
        }
    }

    pub fn active_summary(&self) -> String {
        match &self.model {
            Some(m) => format!("{} @ {}", m.id, m.actual_device),
            None => t("モデル未読み込み").to_string(),
        }
    }

    fn ensure_loaded(
        &mut self,
        root: &Path,
        spec: &ModelSpec,
        requested_device: &str,
        tx: Option<&Sender<JobMsg>>,
        label: &str,
        offset: f32,
        span: f32,
        cancel: &Arc<AtomicBool>,
    ) -> Result<(), String> {
        let target = resolve_device(requested_device, &self.devices);
        if let Some(m) = &self.model {
            if m.id == spec.id && m.target_device == target {
                return Ok(());
            }
        }
        if let Some(m) = self.model.take() {
            self.lib.free_model(m.handle);
        }
        let dl_tx = tx.cloned();
        let mut dl_cb = |d: u64, t: u64| {
            if let Some(sender) = dl_tx.as_ref() {
                let fraction = if t > 0 {
                    Some((offset + (d as f32 / t as f32) * (span * 0.5)).min(1.0))
                } else {
                    None
                };
                let _ = sender.send(JobMsg::Progress {
                    label: trf!("モデルをダウンロード中：{}", crate::i18n::t(spec.name)),
                    fraction,
                });
            }
        };
        let path = models::ensure_model(root, spec, Some(&mut dl_cb), cancel)?;
        if let Some(sender) = tx {
            let _ = sender.send(JobMsg::Progress {
                label: trf!("{}モデルをメモリに読み込み中：{}", label, t(spec.name)),
                fraction: Some((offset + span * 0.55).min(1.0)),
            });
        }
        let handle = self
            .lib
            .load_model(&path, &target, false)
            .map_err(|e| trf!("モデルを読み込めません: {}", e))?;
        let actual = match self.lib.model_info(handle) {
            Ok(info) => info.device(),
            Err(_) => target.clone(),
        };
        self.model = Some(LoadedModel {
            id: spec.id.to_string(),
            target_device: target,
            handle,
            actual_device: actual,
            added_voices: HashSet::new(),
        });
        Ok(())
    }

    /// Run one synthesis. Model download / load / sampling progress is reported through
    /// `tx` when provided.
    pub fn synthesize(
        &mut self,
        root: &Path,
        job: &SynthJob,
        tx: Option<&Sender<JobMsg>>,
        label: &str,
        offset: f32,
        span: f32,
        cancel: Arc<AtomicBool>,
    ) -> Result<SynthAudio, String> {
        let spec = models::find_model(&job.model_id)
            .ok_or_else(|| t("対応していないモデルです。Irodori v5 のモデルを選んでください。").to_string())?;
        self.ensure_loaded(root, spec, &job.device, tx, label, offset, span, &cancel)?;

        let handle = self
            .model
            .as_ref()
            .map(|m| m.handle)
            .ok_or_else(|| t("モデルが読み込まれていません。").to_string())?;

        // Voice registration for the reference audio.
        let mut voice_name = "none".to_string();
        if let Some(ref_wav) = &job.reference_wav {
            if !ref_wav.is_file() {
                return Err(t("お手本音声ファイルが見つかりません。話者を登録し直してください。").to_string());
            }
            let meta = std::fs::metadata(ref_wav).map_err(|e| trf!("お手本音声を読めません: {}", e))?;
            let mtime = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let mut h = Sha256::new();
            h.update(format!("{}|{}|{}", ref_wav.display(), meta.len(), mtime).as_bytes());
            let sig = format!("{:x}", h.finalize());
            let name = format!("v_{}", &sig[..16]);
            let is_wav_ext = ref_wav
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.eq_ignore_ascii_case("wav"))
                .unwrap_or(false);
            let ffi_ref: PathBuf = if job.extract_ref_voice {
                let cache_dir = root.join("temp");
                std::fs::create_dir_all(&cache_dir)
                    .map_err(|e| trf!("お手本音声を読めません: {}", e))?;
                let cached = cache_dir.join(format!("ref_vocal_{}.wav", &sig[..16]));
                let reuse = cached.is_file()
                    && audio::wav_duration_seconds(&cached).map(|d| d > 0.0).unwrap_or(false);
                if !reuse {
                    let cancel_ref: &AtomicBool = &cancel;
                    crate::vocal_extract::extract_clean_voice(
                        root,
                        ref_wav,
                        &cached,
                        &mut |_label: &str, _f: f32| {},
                        cancel_ref,
                    )
                    .map_err(|e| trf!("お手本音声の読み込みに失敗しました ({}): {}", ref_wav.display(), e))?;
                }
                cached
            } else if is_wav_ext {
                ref_wav.clone()
            } else {
                let cache_dir = root.join("temp");
                std::fs::create_dir_all(&cache_dir)
                    .map_err(|e| trf!("お手本音声を読めません: {}", e))?;
                let cached = cache_dir.join(format!("ref_norm_{}.wav", &sig[..16]));
                let reuse = cached.is_file()
                    && audio::wav_duration_seconds(&cached).map(|d| d > 0.0).unwrap_or(false);
                if !reuse {
                    audio::normalize_to_wav(root, ref_wav, &cached)
                        .map_err(|e| trf!("お手本音声の読み込みに失敗しました ({}): {}", ref_wav.display(), e))?;
                }
                cached
            };
            let already = self
                .model
                .as_ref()
                .map(|m| m.added_voices.contains(&name))
                .unwrap_or(false);
            if !already {
                self.lib
                    .add_voice(handle, &name, &ffi_ref)
                    .map_err(|e| trf!("お手本音声を登録できません: {}", e))?;
                if let Some(m) = self.model.as_mut() {
                    m.added_voices.insert(name.clone());
                }
            }
            voice_name = name;
        }

        let full_text = match &job.original_text {
            Some(original) if !original.trim().is_empty() => format!("{original}{}", job.text),
            _ => job.text.clone(),
        };
        if let Ok(info) = self.lib.model_info(handle) {
            let (count, limit) = info
                .text_tokens(&full_text)
                .map_err(|e| trf!("トークン数を数えられません: {}", e))?;
            if limit > 0 && count > limit {
                return Err(trf!(
                    "文章がモデルの処理上限（{}トークン）を超えています。カードを短く分割してください。",
                    limit
                ));
            }
        }

        let options = build_options(job, spec, &voice_name);

        let continuation: Option<(Vec<f32>, u32)> = match &job.continuation_wav {
            Some(path) if !path.as_os_str().is_empty() => {
                if !path.is_file() {
                    return Err(t("前のセリフの音声ファイルが見つかりません。前のセリフを再生成してください。").to_string());
                }
                Some(load_continuation_audio(root, path)?)
            }
            _ => None,
        };

        if let Some(sender) = tx {
            let _ = sender.send(JobMsg::Progress {
                label: trf!("{}音声を作成中…", label),
                fraction: Some((offset + span * 0.6).min(1.0)),
            });
        }

        let progress_tx = tx.cloned();
        let progress_label = label.to_string();
        let on_progress: Option<Box<dyn Fn(f64) + Send>> = if progress_tx.is_some() {
            Some(Box::new(move |done: f64| {
                if let Some(sender) = &progress_tx {
                    let frac = offset + span * (0.6 + 0.4 * done.clamp(0.0, 1.0) as f32);
                    let _ = sender.send(JobMsg::Progress {
                        label: trf!("{}音声を作成中…", progress_label),
                        fraction: Some(frac.min(1.0)),
                    });
                }
            }))
        } else {
            None
        };

        let cont_ref = continuation.as_ref().map(|(s, sr)| (s.as_slice(), *sr));
        let output = self
            .lib
            .synthesize(handle, &job.text, &options, cont_ref, Some(cancel), on_progress)
            .map_err(|e| trf!("音声生成に失敗しました: {}", e))?;
        if output.audio.is_empty() {
            return Err(t("生成された音声が空でした。文章や設定を見直してください。").to_string());
        }
        Ok(SynthAudio {
            audio: output.audio,
            sample_rate: output.sample_rate,
            seed: output.seed,
            device: output.device,
        })
    }
}

pub struct SynthJob {
    pub text: String,
    pub model_id: String,
    pub device: String,
    pub voice_caption: String,
    pub style_caption: String,
    pub reference_wav: Option<PathBuf>,
    pub extract_ref_voice: bool,
    pub continuation_wav: Option<PathBuf>,
    pub original_text: Option<String>,
    pub generation: Generation,
    pub codec_decoder: String,
    pub seed: Option<i64>,
    pub max_seconds: f64,
}

pub struct SynthAudio {
    pub audio: Vec<f32>,
    pub sample_rate: u32,
    pub seed: i64,
    pub device: String,
}

fn build_options(job: &SynthJob, spec: &ModelSpec, voice_name: &str) -> Vec<(String, OptValue)> {
    let g = &job.generation;
    let mut opts: Vec<(String, OptValue)> = Vec::new();
    opts.push(("voice".into(), OptValue::Str(voice_name.to_string())));
    opts.push(("duration_scale".into(), OptValue::Float(g.duration_scale)));
    opts.push(("max_seconds".into(), OptValue::Float(job.max_seconds)));
    if spec.supports_cfg {
        opts.extend([
            ("cfg_scale_text".into(), OptValue::Float(g.cfg_scale_text)),
            ("cfg_scale_speaker".into(), OptValue::Float(g.cfg_scale_speaker)),
            ("cfg_scale_voice_caption".into(), OptValue::Float(g.cfg_scale_voice)),
            ("cfg_scale_instructions".into(), OptValue::Float(g.cfg_scale_style)),
            ("cfg_scale_tag".into(), OptValue::Float(g.cfg_scale_tag)),
            ("cfg_guidance_mode".into(), OptValue::Str(g.cfg_guidance_mode.clone())),
            ("cfg_min_t".into(), OptValue::Float(g.cfg_min_t)),
            ("cfg_max_t".into(), OptValue::Float(g.cfg_max_t)),
            ("cfg_min_t_voice_caption".into(), OptValue::Float(g.cfg_min_t_voice)),
            ("cfg_min_t_instructions".into(), OptValue::Float(g.cfg_min_t_style)),
            ("cfg_min_t_tag".into(), OptValue::Float(g.cfg_min_t_tag)),
            ("sway_coeff".into(), OptValue::Float(g.sway_coeff)),
        ]);
    }
    if !job.voice_caption.trim().is_empty() {
        opts.push(("voice_caption".into(), OptValue::Str(job.voice_caption.trim().to_string())));
    }
    if !job.style_caption.trim().is_empty() {
        opts.push(("instructions".into(), OptValue::Str(job.style_caption.trim().to_string())));
    }
    if !job.codec_decoder.is_empty() && job.codec_decoder != "original" {
        opts.push(("codec_decoder".into(), OptValue::Str(job.codec_decoder.clone())));
    }
    if let Some(original) = &job.original_text {
        if !original.trim().is_empty() {
            opts.push(("original_text".into(), OptValue::Str(original.clone())));
        }
    }
    if let Some(steps) = g.steps {
        opts.push(("steps".into(), OptValue::Int(steps)));
    }
    if let Some(seed) = job.seed.or(g.seed) {
        opts.push(("seed".into(), OptValue::Int(seed)));
    }
    if let Some(seconds) = g.seconds {
        opts.push(("seconds".into(), OptValue::Float(seconds)));
    }
    if let Some(v) = g.speaker_kv_scale {
        opts.push(("speaker_kv_scale".into(), OptValue::Float(v)));
    }
    if let Some(v) = g.truncation_factor {
        opts.push(("truncation_factor".into(), OptValue::Float(v)));
    }
    if let (Some(k), Some(s)) = (g.rescale_k, g.rescale_sigma) {
        opts.push(("rescale_k".into(), OptValue::Float(k)));
        opts.push(("rescale_sigma".into(), OptValue::Float(s)));
    }
    opts
}

fn load_continuation_audio(root: &Path, path: &Path) -> Result<(Vec<f32>, u32), String> {
    let is_wav = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("wav"))
        .unwrap_or(false);
    if is_wav {
        if let Ok(v) = audio::read_wav_mono(path) {
            if !v.0.is_empty() {
                return Ok(v);
            }
        }
    }
    let tmp = root.join("temp").join(format!("cont_{}.wav", &store::uid()[..12]));
    audio::normalize_to_wav(root, path, &tmp)?;
    let result = audio::read_wav_mono(&tmp);
    let _ = std::fs::remove_file(&tmp);
    let (samples, sr) = result?;
    if samples.is_empty() {
        return Err(t("前のセリフの音声が空です。").to_string());
    }
    Ok((samples, sr))
}

/// Generate a single card with model-limit auto-split: when `job.text` (dictionary-applied)
/// fits the model's limits, run one synthesis; otherwise split only as much as needed,
/// synthesize chunks one by one in order, and join them into one waveform (returned as
/// `SynthAudio` so the caller's normal post-processing runs once on the joined audio).
#[allow(clippy::too_many_arguments)]
pub fn synthesize_card_with_auto_split(
    root: &Path,
    engine: &Arc<Mutex<Engine>>,
    _raw_card_text: &str,
    job: &SynthJob,
    _settings: &Settings,
    tx: &Sender<JobMsg>,
    label: &str,
    offset: f32,
    span: f32,
    cancel: Arc<AtomicBool>,
) -> Result<(SynthAudio, usize), String> {
    let mut guard = engine
        .lock()
        .map_err(|e| trf!("エンジンのロックに失敗しました: {}", e))?;
    crate::longtext::synthesize_auto_joined(
        &mut guard,
        root,
        &job.text,
        job,
        Some(tx),
        label,
        offset,
        span,
        cancel,
    )
}

// ------------------------------------------------------------------------------- jobs

#[derive(Clone)]
pub struct GenerateCardJob {
    pub card_id: String,
    pub ordinal: usize,
    pub card_text: String,
    pub condition_text: String,
    pub voice_name: String,
    pub voice_model: String,
    pub voice_audio: PathBuf,
    pub style_caption: String,
    pub continuation: bool,
    pub prev_card_id: Option<String>,
    pub prev_raw: Option<PathBuf>,
    pub prev_text: Option<String>,
    pub speed: f32,
    pub silence: f32,
    pub effects: VoiceEffects,
    pub generation: Generation,
    pub codec_decoder: String,
    pub max_seconds: f64,
    pub signature: String,
    /// When true, split the text at model limits, synthesize chunks in order and join them.
    pub split_long: bool,
}

pub fn spawn_generate(
    engine: Arc<Mutex<Engine>>,
    root: PathBuf,
    requests: Vec<GenerateCardJob>,
    settings: Settings,
    tx: Sender<JobMsg>,
    cancel: Arc<AtomicBool>,
) {
    std::thread::spawn(move || {
        let total = requests.len().max(1);
        let run_id = store::uid();
        let date = store::today_yyyymmdd();
        let mut last_generated: Option<(String, PathBuf, String)> = None;
        let mut failed = 0usize;
        let mut first_error: Option<String> = None;

        for (i, req) in requests.iter().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                break;
            }
            let label = if total > 1 {
                trf!("セリフ {}（{}/{}）：", req.ordinal, i + 1, total)
            } else {
                trf!("セリフ {}：", req.ordinal)
            };
            let offset = i as f32 / total as f32;
            let span = 1.0 / total as f32;

            let mut cont_wav = req.prev_raw.clone();
            let mut orig_text = req.prev_text.clone();
            if req.continuation {
                if let Some(prev_id) = &req.prev_card_id {
                    if let Some((last_id, raw, text)) = &last_generated {
                        if last_id == prev_id {
                            cont_wav = Some(raw.clone());
                            orig_text = Some(text.clone());
                        }
                    }
                }
                let valid = cont_wav.as_ref().map(|p| p.is_file()).unwrap_or(false)
                    && orig_text.as_deref().map(|t| !t.trim().is_empty()).unwrap_or(false);
                if !valid {
                    let error = t("続き生成には、先に前のセリフを生成してください。").to_string();
                    let _ = tx.send(JobMsg::CardError {
                        card_id: req.card_id.clone(),
                        error: error.clone(),
                    });
                    failed += 1;
                    if first_error.is_none() {
                        first_error = Some(error);
                    }
                    continue;
                }
            }

            let job = SynthJob {
                text: req.condition_text.clone(),
                model_id: req.voice_model.clone(),
                device: settings.device.clone(),
                voice_caption: String::new(),
                style_caption: req.style_caption.clone(),
                reference_wav: Some(req.voice_audio.clone()),
                extract_ref_voice: false,
                continuation_wav: cont_wav,
                original_text: orig_text,
                generation: req.generation.clone(),
                codec_decoder: req.codec_decoder.clone(),
                seed: req.generation.seed,
                max_seconds: req.max_seconds,
            };

            let result = if req.split_long {
                synthesize_card_with_auto_split(
                    &root,
                    &engine,
                    &req.card_text,
                    &job,
                    &settings,
                    &tx,
                    &label,
                    offset,
                    span,
                    cancel.clone(),
                )
            } else {
                match engine.lock() {
                    Ok(mut guard) => guard
                        .synthesize(&root, &job, Some(&tx), &label, offset, span, cancel.clone())
                        .map(|out| (out, 1)),
                    Err(e) => Err(trf!("エンジンのロックに失敗しました: {}", e)),
                }
            };

            match result {
                Ok((out, chunks_generated)) => {
                    let folder = root.join("outputs/internal").join(&run_id);
                    let raw_path = folder.join(format!("{:02}.wav", i + 1));
                    if let Err(e) = audio::write_wav_pcm24(&raw_path, &out.audio, out.sample_rate) {
                        let _ = tx.send(JobMsg::CardError {
                            card_id: req.card_id.clone(),
                            error: e.clone(),
                        });
                        failed += 1;
                        if first_error.is_none() {
                            first_error = Some(e);
                        }
                        continue;
                    }
                    let effect_result = (|| -> Result<PathBuf, String> {
                        let mut current = raw_path.clone();
                        let fx = &req.effects;
                        let pause_active = fx.pause_adjust_active();
                        let volume_active = (fx.volume - 1.0).abs() > 1e-4;
                        let into_active = (fx.intonation - 1.0).abs() > 0.02;
                        if pause_active || volume_active || into_active {
                            let (mut samples, sr) = audio::read_wav_mono(&current)?;
                            if pause_active {
                                samples = audio::adjust_pauses(
                                    &samples,
                                    sr,
                                    fx.short_pause_ms,
                                    fx.long_pause_ms,
                                );
                            }
                            if into_active {
                                audio::apply_intonation_dynamics(&mut samples, sr, fx.intonation);
                            }
                            if volume_active {
                                audio::apply_volume(&mut samples, fx.volume);
                            }
                            let p = folder.join(format!("{:02}_fx.wav", i + 1));
                            audio::write_wav_pcm24(&p, &samples, sr)?;
                            current = p;
                        }
                        if (fx.pitch - 1.0).abs() > 1e-3 {
                            current = audio::change_pitch(&root, &current, fx.pitch)?;
                        }
                        Ok(current)
                    })();
                    let mut final_path = match effect_result {
                        Ok(p) => p,
                        Err(e) => {
                            let _ = tx.send(JobMsg::CardError {
                                card_id: req.card_id.clone(),
                                error: e.clone(),
                            });
                            failed += 1;
                            if first_error.is_none() {
                                first_error = Some(e);
                            }
                            continue;
                        }
                    };
                    match audio::change_speed(&root, &final_path, req.speed) {
                        Ok(p) => final_path = p,
                        Err(e) => {
                            let _ = tx.send(JobMsg::CardError {
                                card_id: req.card_id.clone(),
                                error: e.clone(),
                            });
                            failed += 1;
                            if first_error.is_none() {
                                first_error = Some(e);
                            }
                            continue;
                        }
                    }
                    match audio::add_silence(&final_path, req.silence) {
                        Ok(p) => final_path = p,
                        Err(e) => {
                            let _ = tx.send(JobMsg::CardError {
                                card_id: req.card_id.clone(),
                                error: e.clone(),
                            });
                            failed += 1;
                            if first_error.is_none() {
                                first_error = Some(e);
                            }
                            continue;
                        }
                    }

                    let mut exported = None;
                    let mut export_error = None;
                    if settings.auto_export || chunks_generated > 1 {
                        let mut card = Card::new();
                        card.text = req.card_text.clone();
                        match store::export_audio(
                            &root,
                            &final_path,
                            &settings,
                            &card,
                            &req.voice_name,
                            req.ordinal,
                            &date,
                        ) {
                            Ok(outcome) => {
                                exported = Some(outcome.path.to_string_lossy().into_owned());
                                export_error = outcome.error;
                            }
                            Err(e) => export_error = Some(e),
                        }
                    }
                    let status = if export_error.is_some() {
                        "生成完了・書き出し失敗".to_string()
                    } else {
                        "完了".to_string()
                    };
                    let error_text = export_error.clone().unwrap_or_default();
                    let card_result = CardResult {
                        path: final_path.to_string_lossy().into_owned(),
                        raw_path: raw_path.to_string_lossy().into_owned(),
                        seed: out.seed,
                        record: run_id.clone(),
                        exported,
                        export_error,
                        signature: req.signature.clone(),
                    };
                    let _ = tx.send(JobMsg::CardDone {
                        card_id: req.card_id.clone(),
                        result: card_result,
                        status,
                        error: error_text,
                    });
                    last_generated = Some((
                        req.card_id.clone(),
                        raw_path,
                        req.condition_text.clone(),
                    ));
                    if let Some(sender) = Some(&tx) {
                        let _ = sender.send(JobMsg::Progress {
                            label: trf!("{}完了", label),
                            fraction: Some((offset + span).min(1.0)),
                        });
                    }
                }
                Err(e) => {
                    failed += 1;
                    if first_error.is_none() {
                        first_error = Some(e.clone());
                    }
                    let _ = tx.send(JobMsg::CardError {
                        card_id: req.card_id.clone(),
                        error: e,
                    });
                }
            }
        }

        let message = if failed == 0 {
            t("生成が完了しました。").to_string()
        } else if failed == requests.len() {
            t("生成に失敗しました。").to_string()
        } else {
            trf!("生成が完了しました（{} 件失敗）。", failed)
        };
        let error = if failed == 0 { None } else { first_error };
        let _ = tx.send(JobMsg::JobDone { message, error });
    });
}

pub fn spawn_design(
    engine: Arc<Mutex<Engine>>,
    root: PathBuf,
    model_id: String,
    voice_caption: String,
    style_caption: String,
    candidates: usize,
    settings: Settings,
    generation: Generation,
    tx: Sender<JobMsg>,
    cancel: Arc<AtomicBool>,
) {
    std::thread::spawn(move || {
        let candidates = candidates.clamp(1, 8);
        let spec = match models::find_model(&model_id) {
            Some(s) => s,
            None => {
                let _ = tx.send(JobMsg::JobDone {
                    message: String::new(),
                    error: Some(t("使用するモデルを選んでください。").to_string()),
                });
                return;
            }
        };
        if !spec.supports_voice_design {
            let _ = tx.send(JobMsg::JobDone {
                message: String::new(),
                error: Some(
                    t("公式高速版（v5-MF）は「言葉から声を作る」に対応していません。標準 v5 または高速 PDD モデルを選んでください。")
                        .to_string(),
                ),
            });
            return;
        }
        let run_id = store::uid();
        let folder = root.join("outputs/internal").join(&run_id);
        let mut paths = Vec::new();
        let mut last_error = None;
        for i in 0..candidates {
            if cancel.load(Ordering::Relaxed) {
                break;
            }
            let offset = i as f32 / candidates as f32;
            let span = 1.0 / candidates as f32;
            let label = if candidates > 1 {
                trf!("声の候補（{}/{}）：", i + 1, candidates)
            } else {
                t("声の候補：").to_string()
            };
            let seed = generation.seed.map(|s| s + (i as i64) * 100_000);
            let job = SynthJob {
                text: REGISTRATION_SAMPLE_TEXT.to_string(),
                model_id: model_id.clone(),
                device: settings.device.clone(),
                voice_caption: voice_caption.clone(),
                style_caption: style_caption.clone(),
                reference_wav: None,
                extract_ref_voice: false,
                continuation_wav: None,
                original_text: None,
                generation: generation.clone(),
                codec_decoder: settings.codec_decoder.clone(),
                seed,
                max_seconds: spec.max_seconds,
            };
            let result = match engine.lock() {
                Ok(mut eng) => eng.synthesize(
                    &root,
                    &job,
                    Some(&tx),
                    &label,
                    offset,
                    span,
                    cancel.clone(),
                ),
                Err(e) => Err(trf!("エンジンのロックに失敗しました: {}", e)),
            };
            match result {
                Ok(out) => {
                    let path = folder.join(format!("voice_{:02}.wav", i + 1));
                    match audio::write_wav_pcm24(&path, &out.audio, out.sample_rate) {
                        Ok(()) => paths.push(path.to_string_lossy().into_owned()),
                        Err(e) => last_error = Some(e),
                    }
                }
                Err(e) => {
                    last_error = Some(e);
                    break;
                }
            }
        }
        if !paths.is_empty() {
            let _ = tx.send(JobMsg::DesignDone { paths });
        }
        let _ = tx.send(JobMsg::JobDone {
            message: if last_error.is_none() {
                t("声の候補を生成しました。").to_string()
            } else {
                String::new()
            },
            error: last_error,
        });
    });
}

pub fn spawn_download(
    root: PathBuf,
    model_id: String,
    tx: Sender<JobMsg>,
    cancel: Arc<AtomicBool>,
) {
    std::thread::spawn(move || {
        let Some(spec) = models::find_model(&model_id) else {
            let _ = tx.send(JobMsg::ModelDone {
                model_id,
                ok: false,
                error: Some(t("対象のモデルが見つかりません。").to_string()),
            });
            let _ = tx.send(JobMsg::JobDone {
                message: String::new(),
                error: Some(t("対象のモデルが見つかりません。").to_string()),
            });
            return;
        };
        let mut cb = |d: u64, t: u64| {
            let _ = tx.send(JobMsg::ModelProgress {
                model_id: model_id.clone(),
                downloaded: d,
                total: t,
            });
        };
        let result = models::download_model(&root, spec, &mut cb, &cancel);
        match result {
            Ok(_) => {
                let _ = tx.send(JobMsg::ModelDone {
                    model_id: model_id.clone(),
                    ok: true,
                    error: None,
                });
                let _ = tx.send(JobMsg::JobDone {
                    message: trf!("「{}」をダウンロードしました。", t(spec.name)),
                    error: None,
                });
            }
            Err(e) => {
                let _ = tx.send(JobMsg::ModelDone {
                    model_id: model_id.clone(),
                    ok: false,
                    error: Some(e.clone()),
                });
                let _ = tx.send(JobMsg::JobDone {
                    message: String::new(),
                    error: Some(e),
                });
            }
        }
    });
}

/// Voice registration helper shared by GUI voice tab: normalize the audio to mono
/// WAV (1-120 s), store it under voices/<id>/ and return the updated index.
pub fn register_voice_from_audio(
    root: &Path,
    voices: &mut Vec<Voice>,
    name: &str,
    model_id: &str,
    style_caption: &str,
    audio_source: &Path,
) -> Result<Voice, String> {
    register_voice_from_audio_with(root, voices, name, model_id, style_caption, audio_source, false, None, None)
}

/// Register a voice from an audio/video source. When `extract_voice` is true, the dedicated
/// vocal-separation circuit (music/BGM removal, separate process from TTS) produces the reference WAV.
pub fn register_voice_from_audio_with(
    root: &Path,
    voices: &mut Vec<Voice>,
    name: &str,
    model_id: &str,
    style_caption: &str,
    audio_source: &Path,
    extract_voice: bool,
    mut on_progress: Option<&mut dyn FnMut(&str, f32)>,
    cancel: Option<&AtomicBool>,
) -> Result<Voice, String> {
    let name = name.trim();
    if name.is_empty() || name.chars().count() > 80 {
        return Err(t("話者名を1～80文字で入力してください。").to_string());
    }
    let spec = models::find_model(model_id).ok_or_else(|| t("使用するモデルを選んでください。").to_string())?;
    if !audio_source.is_file() {
        return Err(t("参照音声ファイルが見つかりません。").to_string());
    }
    let vid = store::uid();
    let target = root.join("voices").join(&vid).join(format!("{}.wav", &store::uid()[..12]));
    let norm_res = if extract_voice {
        let dummy_cancel = AtomicBool::new(false);
        let cancel_ref: &AtomicBool = cancel.unwrap_or(&dummy_cancel);
        let mut forward = |label: &str, f: f32| {
            if let Some(cb) = on_progress.as_deref_mut() {
                cb(label, f);
            }
        };
        crate::vocal_extract::extract_clean_voice(root, audio_source, &target, &mut forward, cancel_ref)
    } else {
        audio::normalize_to_wav(root, audio_source, &target)
    };
    let duration = match norm_res {
        Ok(()) => audio::wav_duration_seconds(&target).unwrap_or(0.0),
        Err(e) => {
            if let Some(parent) = target.parent() {
                let _ = std::fs::remove_dir(parent);
            }
            return Err(e);
        }
    };
    if !(1.0..=120.0).contains(&duration) {
        let _ = std::fs::remove_file(&target);
        if let Some(parent) = target.parent() {
            let _ = std::fs::remove_dir(parent);
        }
        return Err(t("参照音声は 1～120 秒にしてください。").to_string());
    }
    let rel = target
        .strip_prefix(root)
        .map(|p| p.to_string_lossy().replace('\\', "/"))
        .unwrap_or_else(|_| target.to_string_lossy().into_owned());
    let voice = Voice {
        id: vid,
        revision: 1,
        name: name.to_string(),
        model: spec.id.to_string(),
        style_caption: style_caption.trim().chars().take(2000).collect(),
        caption: style_caption.trim().chars().take(2000).collect(),
        sound_revision: 1,
        audio: rel,
        avatar: String::new(),
        creation: None,
    };
    voices.push(voice.clone());
    store::save_voices(root, voices)?;
    Ok(voice)
}

/// Replace a registered voice's reference audio (by voice id) and return the updated voice and duration.
/// When `extract_voice` is true, runs the dedicated vocal-extraction circuit first.
pub fn replace_voice_audio_with(
    root: &Path,
    voice_id: &str,
    audio_source: &Path,
    extract_voice: bool,
    mut on_progress: Option<&mut dyn FnMut(&str, f32)>,
    cancel: Option<&AtomicBool>,
    range_err: &str,
) -> Result<(Voice, f64), String> {
    if !audio_source.is_file() {
        return Err(t("参照音声ファイルが見つかりません。").to_string());
    }
    let mut voices = store::load_voices(root);
    let idx = voices
        .iter()
        .position(|v| v.id == voice_id)
        .ok_or_else(|| t("編集対象の話者が見つかりません。").to_string())?;
    let target = root
        .join("voices")
        .join(&voices[idx].id)
        .join(format!("{}.wav", &store::uid()[..12]));
    let norm_res = if extract_voice {
        let dummy_cancel = AtomicBool::new(false);
        let cancel_ref: &AtomicBool = cancel.unwrap_or(&dummy_cancel);
        let mut forward = |label: &str, f: f32| {
            if let Some(cb) = on_progress.as_deref_mut() {
                cb(label, f);
            }
        };
        crate::vocal_extract::extract_clean_voice(root, audio_source, &target, &mut forward, cancel_ref)
    } else {
        audio::normalize_to_wav(root, audio_source, &target)
    };
    let duration = match norm_res {
        Ok(()) => audio::wav_duration_seconds(&target).unwrap_or(0.0),
        Err(e) => {
            let _ = std::fs::remove_file(&target);
            return Err(e);
        }
    };
    if !(1.0..=120.0).contains(&duration) {
        let _ = std::fs::remove_file(&target);
        return Err(range_err.to_string());
    }
    let rel = target
        .strip_prefix(root)
        .map(|p| p.to_string_lossy().replace('\\', "/"))
        .unwrap_or_else(|_| target.to_string_lossy().into_owned());
    voices[idx].audio = rel;
    voices[idx].revision = voices[idx].revision.wrapping_add(1);
    voices[idx].sound_revision = voices[idx].revision;
    store::save_voices(root, &voices)?;
    Ok((voices[idx].clone(), duration))
}
