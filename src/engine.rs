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
use crate::models::{self, ResolvedModel};
use crate::speech::{Device, OptValue, SpeechLib};
use crate::store::{
    self, Card, CardResult, Generation, Settings, StageTiming, Voice, VoiceEffects,
    REGISTRATION_SAMPLE_TEXT,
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
    TrainDatasetReady { dataset: crate::train::TrainDataset },
    TrainProgress {
        step: usize,
        total: usize,
        loss: f32,
        avg_loss: f32,
        sps: f32,
        device: String,
        stage: String,
    },
    TrainFinished {
        safetensors_path: PathBuf,
        registered_voice_id: Option<String>,
    },
    LoraProgress {
        step: usize,
        total: usize,
        rf: f32,
        rf_avg: f32,
        dur_huber: f32,
        dur_mae: f32,
        val: f32,
        best: f32,
        best_step: usize,
        sps: f32,
        device: String,
        stage: String,
    },
    LoraFinished {
        gguf_path: PathBuf,
        adapter_dir: PathBuf,
    },
    JobDone { message: String, error: Option<String> },
}

struct LoadedModel {
    id: String,
    model_path: PathBuf,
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

    pub fn loaded_model_path(&self) -> Option<&Path> {
        self.model.as_ref().map(|m| m.model_path.as_path())
    }

    fn ensure_loaded(
        &mut self,
        root: &Path,
        resolved: &ResolvedModel,
        requested_device: &str,
        tx: Option<&Sender<JobMsg>>,
        label: &str,
        offset: f32,
        span: f32,
        cancel: &Arc<AtomicBool>,
    ) -> Result<bool, String> {
        let target = resolve_device(requested_device, &self.devices);
        if let Some(m) = &self.model {
            if m.id == resolved.id && m.target_device == target {
                return Ok(false);
            }
        }
        if let Some(m) = self.model.take() {
            self.lib.free_model(m.handle);
        }
        let path = if let Some(local) = &resolved.local_path {
            if !local.is_file() {
                return Err(trf!("モデルファイルが見つかりません: {}", local.display()));
            }
            local.clone()
        } else {
            let spec = resolved.curated.ok_or_else(|| {
                t("対応していないモデルです。Irodori v5 のモデルを選んでください。").to_string()
            })?;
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
            models::ensure_model(root, spec, Some(&mut dl_cb), cancel)?
        };
        if let Some(sender) = tx {
            let display_name = resolved.display_name();
            let _ = sender.send(JobMsg::Progress {
                label: trf!("{}モデルをメモリに読み込み中：{}", label, display_name),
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
            id: resolved.id.clone(),
            model_path: path,
            target_device: target,
            handle,
            actual_device: actual,
            added_voices: HashSet::new(),
        });
        Ok(true)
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
        let total_started = std::time::Instant::now();
        let mut timings: Vec<StageTiming> = Vec::new();
        let resolved = models::resolve_model(root, &job.model_id).ok_or_else(|| {
            t("対応していないモデルです。Irodori v5 のモデルを選んでください。").to_string()
        })?;
        let load_started = std::time::Instant::now();
        let did_load =
            self.ensure_loaded(root, &resolved, &job.device, tx, label, offset, span, &cancel)?;
        if did_load {
            timings.push(StageTiming {
                stage: "model_load".to_string(),
                ms: load_started.elapsed().as_secs_f64() * 1000.0,
            });
        }

        let (handle, model_path) = self
            .model
            .as_ref()
            .map(|m| (m.handle, m.model_path.clone()))
            .ok_or_else(|| t("モデルが読み込まれていません。").to_string())?;

        // For custom local GGUF checkpoints, probe voice_caption support directly.
        if !job.voice_caption.trim().is_empty() {
            let supports_vc = if resolved.is_custom {
                self.lib
                    .model_info(handle)
                    .map(|info| info.takes_option("voice_caption"))
                    .unwrap_or(false)
            } else {
                resolved.supports_voice_design
            };
            if !supports_vc {
                return Err(
                    t("このモデルは Voice Caption（言葉からの声作成）に対応していません。")
                        .to_string(),
                );
            }
        }

        // Normalize reading text and optional continuation transcript matching official Irodori-TTS.
        let normalized_text = store::normalize_text(&job.text, true);
        let normalized_original = job
            .original_text
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .map(|s| store::normalize_text(s, true));

        // Collect speaker reference inputs.
        let mut all_refs: Vec<PathBuf> = Vec::new();
        if let Some(p) = &job.reference_wav {
            all_refs.push(p.clone());
        }
        for p in &job.reference_wavs {
            if !all_refs.iter().any(|existing| existing == p) {
                all_refs.push(p.clone());
            }
        }
        let has_any_ref = job.ref_embed.is_some() || !all_refs.is_empty();
        if has_any_ref && !job.voice_caption.trim().is_empty() {
            return Err(t("お手本音声と声の説明（Voice Caption）は同時に指定できません。").to_string());
        }

        let max_ref_seconds = job.max_ref_seconds.or(job.generation.max_ref_seconds);
        let ref_started = std::time::Instant::now();

        // Voice registration for the reference audio / voice file / speaker embedding.
        let mut voice_name = "none".to_string();
        if has_any_ref {
            let embed_from_ref = if job.ref_embed.is_none() && all_refs.len() == 1 && is_speaker_embed_file(&all_refs[0]) {
                Some(all_refs[0].clone())
            } else {
                None
            };
            let embed_path = job.ref_embed.as_ref().or(embed_from_ref.as_ref());

            if let Some(embed) = embed_path {
                if !embed.is_file() {
                    return Err(t("Speaker Inversion 埋め込みファイルが見つかりません。").to_string());
                }
                let sig = file_hash_sig(&[embed.clone()], Some(&model_path), None, false, None)?;
                let name = format!("v_{}", &sig[..16]);
                let cache_dir = root.join("temp");
                std::fs::create_dir_all(&cache_dir)
                    .map_err(|e| trf!("お手本音声を読めません: {}", e))?;
                let cached_gguf = cache_dir.join(format!("ref_voice_{}.gguf", &sig[..16]));
                if !cached_gguf.is_file() {
                    build_voice_file(root, &model_path, &[embed.clone()], &cached_gguf, None, false)?;
                }
                let already = self
                    .model
                    .as_ref()
                    .map(|m| m.added_voices.contains(&name))
                    .unwrap_or(false);
                if !already {
                    self.lib
                        .add_voice(handle, &name, &cached_gguf)
                        .map_err(|e| trf!("お手本音声を登録できません: {}", e))?;
                    if let Some(m) = self.model.as_mut() {
                        m.added_voices.insert(name.clone());
                    }
                }
                voice_name = name;
            } else if all_refs.len() == 1 && is_gguf_file(&all_refs[0]) {
                // Pre-built voice file (.gguf): pass directly to speech.dll (never touch with FFmpeg).
                let gguf_voice = &all_refs[0];
                if !gguf_voice.is_file() {
                    return Err(t("お手本音声ファイルが見つかりません。話者を登録し直してください。").to_string());
                }
                let sig = file_hash_sig(&[gguf_voice.clone()], None, None, false, None)?;
                let name = format!("v_{}", &sig[..16]);
                let already = self
                    .model
                    .as_ref()
                    .map(|m| m.added_voices.contains(&name))
                    .unwrap_or(false);
                if !already {
                    self.lib
                        .add_voice(handle, &name, gguf_voice)
                        .map_err(|e| trf!("お手本音声を登録できません: {}", e))?;
                    if let Some(m) = self.model.as_mut() {
                        m.added_voices.insert(name.clone());
                    }
                }
                voice_name = name;
            } else {
                // Check all reference files exist first.
                for p in &all_refs {
                    if !p.is_file() {
                        return Err(t("お手本音声ファイルが見つかりません。話者を登録し直してください。").to_string());
                    }
                }
                let needs_voice_builder = all_refs.len() > 1
                    || job.ref_normalize_db.is_some()
                    || job.ref_keep_loudness;

                let ffmpeg_limit = match max_ref_seconds {
                    Some(cap) if cap > 0.0 => Some(cap),
                    _ => None,
                };

                let mut prepared_inputs: Vec<PathBuf> = Vec::with_capacity(all_refs.len());
                for ref_path in &all_refs {
                    if is_gguf_file(ref_path) {
                        prepared_inputs.push(ref_path.clone());
                        continue;
                    }
                    let meta = std::fs::metadata(ref_path).map_err(|e| trf!("お手本音声を読めません: {}", e))?;
                    let mtime = meta
                        .modified()
                        .ok()
                        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                        .map(|d| d.as_nanos())
                        .unwrap_or(0);
                    let mut h = Sha256::new();
                    h.update(format!("{}|{}|{}|{:?}", ref_path.display(), meta.len(), mtime, ffmpeg_limit).as_bytes());
                    let ps = format!("{:x}", h.finalize());
                    let is_wav_ext = ref_path
                        .extension()
                        .and_then(|e| e.to_str())
                        .map(|e| e.eq_ignore_ascii_case("wav"))
                        .unwrap_or(false);
                    let prepared: PathBuf = if job.extract_ref_voice {
                        let cache_dir = root.join("temp");
                        std::fs::create_dir_all(&cache_dir)
                            .map_err(|e| trf!("お手本音声を読めません: {}", e))?;
                        let cached = cache_dir.join(format!("ref_vocal_{}.wav", &ps[..16]));
                        let reuse = cached.is_file()
                            && audio::wav_duration_seconds(&cached).map(|d| d > 0.0).unwrap_or(false);
                        if !reuse {
                            let cancel_ref: &AtomicBool = &cancel;
                            crate::vocal_extract::extract_clean_voice(
                                root,
                                ref_path,
                                &cached,
                                &mut |_label: &str, _f: f32| {},
                                cancel_ref,
                            )
                            .map_err(|e| trf!("お手本音声の読み込みに失敗しました ({}): {}", ref_path.display(), e))?;
                        }
                        cached
                    } else if is_wav_ext {
                        ref_path.clone()
                    } else {
                        let cache_dir = root.join("temp");
                        std::fs::create_dir_all(&cache_dir)
                            .map_err(|e| trf!("お手本音声を読めません: {}", e))?;
                        let cached = cache_dir.join(format!("ref_norm_{}.wav", &ps[..16]));
                        let reuse = cached.is_file()
                            && audio::wav_duration_seconds(&cached).map(|d| d > 0.0).unwrap_or(false);
                        if !reuse {
                            audio::normalize_to_wav_with_limit(root, ref_path, &cached, ffmpeg_limit)
                                .map_err(|e| trf!("お手本音声の読み込みに失敗しました ({}): {}", ref_path.display(), e))?;
                        }
                        cached
                    };
                    prepared_inputs.push(prepared);
                }

                // Apply cumulative `max_ref_seconds` trimming across WAV references when > 0.
                if let Some(cap) = max_ref_seconds {
                    if cap.is_finite() && cap > 0.0 {
                        let cache_dir = root.join("temp");
                        std::fs::create_dir_all(&cache_dir)
                            .map_err(|e| trf!("お手本音声を読めません: {}", e))?;
                        let mut trimmed_inputs: Vec<PathBuf> = Vec::with_capacity(prepared_inputs.len());
                        let mut remaining = cap;
                        for p in prepared_inputs {
                            if is_gguf_file(&p) {
                                trimmed_inputs.push(p);
                                continue;
                            }
                            if remaining <= 0.01 {
                                break;
                            }
                            let trim_sig = file_hash_sig(&[p.clone()], None, None, false, Some(remaining))?;
                            let trim_dst = cache_dir.join(format!("ref_trim_{}.wav", &trim_sig[..16]));
                            let (was_trimmed, eff_dur) = audio::trim_wav_to_seconds(&p, &trim_dst, remaining)?;
                            if was_trimmed {
                                trimmed_inputs.push(trim_dst);
                                break;
                            } else {
                                remaining -= eff_dur;
                                trimmed_inputs.push(p);
                            }
                        }
                        prepared_inputs = trimmed_inputs;
                    }
                }

                // Ensure prepared WAV references fit inside speech.cpp's codec frame ceiling without
                // ever mutating original source files outside `root/temp/`.
                let temp_dir = root.join("temp");
                let codec_cap = match max_ref_seconds {
                    Some(c) if c.is_finite() && c > 0.0 => c.min(audio::DEFAULT_SPEECH_REF_MAX_SECONDS),
                    _ => audio::DEFAULT_SPEECH_REF_MAX_SECONDS,
                };
                let mut est_total_frames = 0usize;
                let mut any_over_clip = false;
                for p in &prepared_inputs {
                    if is_gguf_file(p) {
                        continue;
                    }
                    if let Ok((s, sr)) = audio::read_wav_mono(p) {
                        est_total_frames += audio::estimate_codec_frames(s.len(), sr);
                        if sr > 0 && (s.len() as f64 / sr as f64) > codec_cap {
                            any_over_clip = true;
                        }
                    }
                }
                let budget_frames = ((codec_cap * 25.0).floor() as usize).max(25);
                if est_total_frames > budget_frames || any_over_clip {
                    std::fs::create_dir_all(&temp_dir)
                        .map_err(|e| trf!("お手本音声を読めません: {}", e))?;
                    let mut fit_inputs: Vec<PathBuf> = Vec::with_capacity(prepared_inputs.len());
                    for p in &prepared_inputs {
                        if is_gguf_file(p) {
                            fit_inputs.push(p.clone());
                        } else if p.starts_with(&temp_dir) {
                            fit_inputs.push(p.clone());
                        } else {
                            let fsig = file_hash_sig(&[p.clone()], None, None, false, Some(codec_cap))?;
                            let dst = temp_dir.join(format!("ref_fit_{}.wav", &fsig[..16]));
                            std::fs::copy(p, &dst)
                                .map_err(|e| trf!("お手本音声を読めません: {}", e))?;
                            fit_inputs.push(dst);
                        }
                    }
                    audio::fit_reference_wavs_for_codec(&fit_inputs, codec_cap, job.extract_ref_voice)?;
                    prepared_inputs = fit_inputs;
                }

                let ensure_temp_copies = |inputs: &[PathBuf]| -> Result<Vec<PathBuf>, String> {
                    std::fs::create_dir_all(&temp_dir)
                        .map_err(|e| trf!("お手本音声を読めません: {}", e))?;
                    let mut copies = Vec::with_capacity(inputs.len());
                    for p in inputs {
                        if is_gguf_file(p) || p.starts_with(&temp_dir) {
                            copies.push(p.clone());
                        } else {
                            let fsig = file_hash_sig(&[p.clone()], None, None, false, Some(codec_cap))?;
                            let dst = temp_dir.join(format!("ref_fit_{}.wav", &fsig[..16]));
                            std::fs::copy(p, &dst)
                                .map_err(|e| trf!("お手本音声を読めません: {}", e))?;
                            copies.push(dst);
                        }
                    }
                    Ok(copies)
                };

                let (sig, ffi_ref) = if needs_voice_builder {
                    let sig = file_hash_sig(
                        &prepared_inputs,
                        Some(&model_path),
                        job.ref_normalize_db,
                        job.ref_keep_loudness,
                        max_ref_seconds,
                    )?;
                    let cache_dir = root.join("temp");
                    std::fs::create_dir_all(&cache_dir)
                        .map_err(|e| trf!("お手本音声を読めません: {}", e))?;
                    let cached_gguf = cache_dir.join(format!("ref_voice_{}.gguf", &sig[..16]));
                    if !cached_gguf.is_file() {
                        if let Err(e) = build_voice_file(
                            root,
                            &model_path,
                            &prepared_inputs,
                            &cached_gguf,
                            job.ref_normalize_db,
                            job.ref_keep_loudness,
                        ) {
                            if let Some(limit_s) = parse_speech_ref_max_seconds(&e) {
                                let retry_inputs = ensure_temp_copies(&prepared_inputs)?;
                                let retry_cap = (limit_s - 1.5).max(1.0);
                                audio::fit_reference_wavs_for_codec(&retry_inputs, retry_cap, true)?;
                                build_voice_file(
                                    root,
                                    &model_path,
                                    &retry_inputs,
                                    &cached_gguf,
                                    job.ref_normalize_db,
                                    job.ref_keep_loudness,
                                )?;
                            } else {
                                return Err(e);
                            }
                        }
                    }
                    (sig, cached_gguf)
                } else {
                    let single = prepared_inputs.into_iter().next().unwrap();
                    let sig = file_hash_sig(&[single.clone()], None, None, false, max_ref_seconds)?;
                    (sig, single)
                };

                let name = format!("v_{}", &sig[..16]);
                let already = self
                    .model
                    .as_ref()
                    .map(|m| m.added_voices.contains(&name))
                    .unwrap_or(false);
                if !already {
                    if let Err(e) = self.lib.add_voice(handle, &name, &ffi_ref) {
                        if !is_gguf_file(&ffi_ref) {
                            if let Some(limit_s) = parse_speech_ref_max_seconds(&e.to_string()) {
                                let retry_inputs = ensure_temp_copies(&[ffi_ref.clone()])?;
                                let retry_cap = (limit_s - 1.5).max(1.0);
                                audio::fit_reference_wavs_for_codec(&retry_inputs, retry_cap, true)?;
                                self.lib
                                    .add_voice(handle, &name, &retry_inputs[0])
                                    .map_err(|e2| trf!("お手本音声を登録できません: {}", e2))?;
                            } else {
                                return Err(trf!("お手本音声を登録できません: {}", e));
                            }
                        } else {
                            return Err(trf!("お手本音声を登録できません: {}", e));
                        }
                    }
                    if let Some(m) = self.model.as_mut() {
                        m.added_voices.insert(name.clone());
                    }
                }
                voice_name = name;
            }
            timings.push(StageTiming {
                stage: "reference_prepare".to_string(),
                ms: ref_started.elapsed().as_secs_f64() * 1000.0,
            });
        }

        let full_text = match &normalized_original {
            Some(original) if !original.trim().is_empty() => format!("{original}{normalized_text}"),
            _ => normalized_text.clone(),
        };
        if let Ok(info) = self.lib.model_info(handle) {
            let (count, model_limit) = info
                .text_tokens(&full_text)
                .map_err(|e| trf!("トークン数を数えられません: {}", e))?;
            let effective_text_limit = match (model_limit, job.generation.max_text_len) {
                (m, Some(u)) if m > 0 => m.min(u),
                (_, Some(u)) => u,
                (m, None) => m,
            };
            if effective_text_limit > 0 && count > effective_text_limit {
                return Err(trf!(
                    "文章がモデルの処理上限（{}トークン）を超えています。カードを短く分割してください。",
                    effective_text_limit
                ));
            }
            if !job.voice_caption.trim().is_empty() {
                let vc_limit = job.generation.max_voice_len.unwrap_or(256);
                let vc_text = format!("Voice: {}", job.voice_caption.trim());
                if let Ok((vc_count, _)) = info.text_tokens(&vc_text) {
                    if vc_count > vc_limit {
                        return Err(trf!(
                            "Voice Caption がトークン上限（{}トークン）を超えています（現在 {}トークン）。",
                            vc_limit,
                            vc_count
                        ));
                    }
                }
            }
            if !job.style_caption.trim().is_empty() {
                let sc_limit = job.generation.max_style_len.unwrap_or(256);
                let sc_text = format!("Style: {}", job.style_caption.trim());
                if let Ok((sc_count, _)) = info.text_tokens(&sc_text) {
                    if sc_count > sc_limit {
                        return Err(trf!(
                            "Style Caption がトークン上限（{}トークン）を超えています（現在 {}トークン）。",
                            sc_limit,
                            sc_count
                        ));
                    }
                }
            }
        }

        let mut options = build_options(job, &resolved, &voice_name);
        if let Some(orig) = &normalized_original {
            if let Some((_, val)) = options.iter_mut().find(|(k, _)| k == "original_text") {
                *val = OptValue::Str(orig.clone());
            }
        }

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

        let synth_started = std::time::Instant::now();
        let cont_ref = continuation.as_ref().map(|(s, sr)| (s.as_slice(), *sr));
        let mut output = self
            .lib
            .synthesize(handle, &normalized_text, &options, cont_ref, Some(cancel), on_progress)
            .map_err(|e| trf!("音声生成に失敗しました: {}", e))?;
        timings.push(StageTiming {
            stage: "synthesize".to_string(),
            ms: synth_started.elapsed().as_secs_f64() * 1000.0,
        });
        if output.audio.is_empty() {
            return Err(t("生成された音声が空でした。文章や設定を見直してください。").to_string());
        }
        if let Some(cap) = job.generation.max_seconds {
            if cap.is_finite() && cap > 0.0 {
                audio::trim_samples_with_fade(&mut output.audio, output.sample_rate, cap);
            }
        }
        timings.push(StageTiming {
            stage: "total".to_string(),
            ms: total_started.elapsed().as_secs_f64() * 1000.0,
        });
        Ok(SynthAudio {
            audio: output.audio,
            sample_rate: output.sample_rate,
            seed: output.seed,
            device: output.device,
            timings,
        })
    }
}

pub fn is_gguf_file(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("gguf"))
        .unwrap_or(false)
}

pub fn is_speaker_embed_file(path: &Path) -> bool {
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    name.ends_with(".speaker.safetensors") || name.ends_with(".safetensors")
}

fn file_hash_sig(
    inputs: &[PathBuf],
    model_path: Option<&Path>,
    lufs: Option<f64>,
    keep_loudness: bool,
    max_ref_seconds: Option<f64>,
) -> Result<String, String> {
    let mut h = Sha256::new();
    for p in inputs {
        let meta = std::fs::metadata(p).map_err(|e| trf!("お手本音声を読めません: {}", e))?;
        let mtime = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        h.update(format!("{}|{}|{}\n", p.display(), meta.len(), mtime).as_bytes());
    }
    if let Some(mp) = model_path {
        h.update(format!("model:{}\n", mp.display()).as_bytes());
    }
    h.update(format!("lufs:{:?}|keep:{}|max_ref:{:?}\n", lufs, keep_loudness, max_ref_seconds).as_bytes());
    Ok(format!("{:x}", h.finalize()))
}

/// Compile one or more reference WAV/voice `.gguf` files, or a single Speaker Inversion
/// `.speaker.safetensors` embedding, into a reusable `.gguf` voice file using `speech.exe voice`
/// on CPU (99 dB SNR parity with the official encoder).
pub fn build_voice_file(
    root: &Path,
    model_gguf: &Path,
    inputs: &[PathBuf],
    out_gguf: &Path,
    lufs: Option<f64>,
    keep_loudness: bool,
) -> Result<(), String> {
    if inputs.is_empty() {
        return Err(t("参照音声ファイルが見つかりません。").to_string());
    }
    let exe = models::speech_exe(root);
    if !exe.is_file() {
        return Err(trf!("speech.exe が見つかりません: {}", exe.display()));
    }
    if let Some(parent) = out_gguf.parent() {
        std::fs::create_dir_all(parent).map_err(|e| trf!("保存先を作成できません: {}", e))?;
    }
    let partial = out_gguf.with_file_name(format!(
        ".{}.{}.partial.gguf",
        out_gguf.file_stem().and_then(|s| s.to_str()).unwrap_or("voice"),
        &store::uid()[..8]
    ));
    let mut cmd = std::process::Command::new(&exe);
    cmd.arg("voice").arg(model_gguf);
    for input in inputs {
        cmd.arg(input);
    }
    cmd.arg(&partial).args(["--device", "cpu"]);
    if keep_loudness {
        cmd.arg("--keep-loudness");
    } else if let Some(db) = lufs {
        cmd.args(["--lufs", &format!("{db:.2}")]);
    }
    cmd.env("SPEECH_MODEL_DIR", root.join("models"))
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    let output = cmd.output().map_err(|e| trf!("speech.exe を起動できません: {}", e))?;
    if !output.status.success() {
        let _ = std::fs::remove_file(&partial);
        let stderr = String::from_utf8_lossy(&output.stderr);
        let detail = stderr.trim();
        return Err(trf!(
            "音声ファイル（.gguf）の生成に失敗しました: {}",
            if detail.is_empty() { "unknown error" } else { detail }
        ));
    }
    let size = std::fs::metadata(&partial).map(|m| m.len()).unwrap_or(0);
    if size == 0 {
        let _ = std::fs::remove_file(&partial);
        return Err(t("生成された音声ファイル（.gguf）が空でした。").to_string());
    }
    if out_gguf.exists() {
        let _ = std::fs::remove_file(out_gguf);
    }
    std::fs::rename(&partial, out_gguf).map_err(|e| {
        let _ = std::fs::remove_file(&partial);
        trf!("保存できません {}: {}", out_gguf.display(), e)
    })?;
    Ok(())
}

pub struct SynthJob {
    pub text: String,
    pub model_id: String,
    pub device: String,
    pub voice_caption: String,
    pub style_caption: String,
    pub reference_wav: Option<PathBuf>,
    pub reference_wavs: Vec<PathBuf>,
    pub ref_embed: Option<PathBuf>,
    pub ref_normalize_db: Option<f64>,
    pub ref_keep_loudness: bool,
    pub max_ref_seconds: Option<f64>,
    pub extract_ref_voice: bool,
    pub continuation_wav: Option<PathBuf>,
    pub original_text: Option<String>,
    pub generation: Generation,
    pub codec_decoder: String,
    pub seed: Option<i64>,
    pub max_seconds: f64,
    pub chunk_pause_seconds: f32,
}

pub struct SynthAudio {
    pub audio: Vec<f32>,
    pub sample_rate: u32,
    pub seed: i64,
    pub device: String,
    pub timings: Vec<StageTiming>,
}

pub(crate) fn build_options(
    job: &SynthJob,
    spec: &ResolvedModel,
    voice_name: &str,
) -> Vec<(String, OptValue)> {
    let g = &job.generation;
    let has_speaker = voice_name != "none";
    let has_voice_caption = !job.voice_caption.trim().is_empty();
    let has_style_caption = !job.style_caption.trim().is_empty();

    let mut opts: Vec<(String, OptValue)> = Vec::new();
    opts.push(("voice".into(), OptValue::Str(voice_name.to_string())));
    opts.push(("duration_scale".into(), OptValue::Float(g.duration_scale)));
    opts.push(("max_seconds".into(), OptValue::Float(job.max_seconds)));

    if spec.supports_cfg {
        opts.extend([
            ("cfg_scale_text".into(), OptValue::Float(g.cfg_scale_text)),
            ("cfg_scale_tag".into(), OptValue::Float(g.cfg_scale_tag)),
            ("cfg_guidance_mode".into(), OptValue::Str(g.cfg_guidance_mode.clone())),
            ("cfg_min_t".into(), OptValue::Float(g.cfg_min_t)),
            ("cfg_max_t".into(), OptValue::Float(g.cfg_max_t)),
            ("cfg_min_t_tag".into(), OptValue::Float(g.cfg_min_t_tag)),
            ("sway_coeff".into(), OptValue::Float(g.effective_sway_coeff())),
        ]);
        // Only emit condition-specific CFG options when that condition is actually present.
        if has_speaker {
            opts.push(("cfg_scale_speaker".into(), OptValue::Float(g.cfg_scale_speaker)));
            opts.push(("speaker_uncond_mode".into(), OptValue::Str(g.speaker_uncond_mode.clone())));
            if let Some(v) = g.speaker_kv_scale {
                opts.push(("speaker_kv_scale".into(), OptValue::Float(v)));
                if let Some(min_t) = g.speaker_kv_min_t {
                    opts.push(("speaker_kv_min_t".into(), OptValue::Float(min_t)));
                }
                if let Some(max_layers) = g.speaker_kv_max_layers {
                    opts.push(("speaker_kv_max_layers".into(), OptValue::Int(max_layers)));
                }
            }
        }
        if has_voice_caption {
            opts.push(("cfg_scale_voice_caption".into(), OptValue::Float(g.cfg_scale_voice)));
            opts.push(("cfg_min_t_voice_caption".into(), OptValue::Float(g.cfg_min_t_voice)));
        }
        if has_style_caption {
            opts.push(("cfg_scale_instructions".into(), OptValue::Float(g.cfg_scale_style)));
            opts.push(("cfg_min_t_instructions".into(), OptValue::Float(g.cfg_min_t_style)));
        }
        if let Some(v) = g.truncation_factor {
            opts.push(("truncation_factor".into(), OptValue::Float(v)));
        }
        if let (Some(k), Some(s)) = (g.rescale_k, g.rescale_sigma) {
            opts.push(("rescale_k".into(), OptValue::Float(k)));
            opts.push(("rescale_sigma".into(), OptValue::Float(s)));
        }
    }

    if has_voice_caption {
        opts.push(("voice_caption".into(), OptValue::Str(job.voice_caption.trim().to_string())));
    }
    if has_style_caption {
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
        let clamped = match g.max_seconds {
            Some(cap) if cap.is_finite() && cap > 0.0 => seconds.min(cap),
            _ => seconds,
        };
        opts.push(("seconds".into(), OptValue::Float(clamped)));
    }

    // Tail trimming controls (speech.cpp `keep_tail` is the inverse of official `trim_tail`).
    opts.push(("keep_tail".into(), OptValue::Bool(!g.trim_tail)));
    if g.trim_tail {
        opts.push(("tail_window_size".into(), OptValue::Int(g.tail_window_size)));
        opts.push(("tail_std_threshold".into(), OptValue::Float(g.tail_std_threshold)));
        opts.push(("tail_mean_threshold".into(), OptValue::Float(g.tail_mean_threshold)));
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
    pub voice_audio: Option<PathBuf>,
    pub voice_caption: String,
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

fn post_process_card_audio(
    root: &Path,
    raw_path: &Path,
    folder: &Path,
    prefix: &str,
    effects: &VoiceEffects,
    speed: f32,
    silence: f32,
) -> Result<PathBuf, String> {
    let mut current = raw_path.to_path_buf();
    let pause_active = effects.pause_adjust_active();
    let volume_active = (effects.volume - 1.0).abs() > 1e-4;
    let into_active = (effects.intonation - 1.0).abs() > 0.02;
    if pause_active || volume_active || into_active {
        let (mut samples, sr) = audio::read_wav_mono(&current)?;
        if pause_active {
            samples = audio::adjust_pauses(
                &samples,
                sr,
                effects.short_pause_ms,
                effects.long_pause_ms,
            );
        }
        if into_active {
            audio::apply_intonation_dynamics(&mut samples, sr, effects.intonation);
        }
        if volume_active {
            audio::apply_volume(&mut samples, effects.volume);
        }
        let p = folder.join(format!("{prefix}_fx.wav"));
        audio::write_wav_pcm24(&p, &samples, sr)?;
        current = p;
    }
    if (effects.pitch - 1.0).abs() > 1e-3 {
        current = audio::change_pitch(root, &current, effects.pitch)?;
    }
    current = audio::change_speed(root, &current, speed)?;
    current = audio::add_silence(&current, silence)?;
    Ok(current)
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
            let base_label = if total > 1 {
                trf!("セリフ {}（{}/{}）：", req.ordinal, i + 1, total)
            } else {
                trf!("セリフ {}：", req.ordinal)
            };
            let card_offset = i as f32 / total as f32;
            let card_span = 1.0 / total as f32;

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

            let num_candidates = req.generation.num_candidates.clamp(1, 32) as usize;
            let folder = root.join("outputs/internal").join(&run_id);
            let mut candidate_paths: Vec<String> = Vec::with_capacity(num_candidates);
            let mut first_raw_path: Option<PathBuf> = None;
            let mut first_seed: i64 = -1;
            let mut total_chunks_generated = 1usize;
            let mut first_timings: Vec<StageTiming> = Vec::new();
            let mut card_err: Option<String> = None;

            for cand in 0..num_candidates {
                if cancel.load(Ordering::Relaxed) {
                    card_err = Some(t("音声生成を中止しました。").to_string());
                    break;
                }
                let cand_label = if num_candidates > 1 {
                    format!("{base_label}[{}/{}] ", cand + 1, num_candidates)
                } else {
                    base_label.clone()
                };
                let offset = card_offset + card_span * (cand as f32 / num_candidates as f32);
                let span = card_span / num_candidates as f32;
                let seed = if cand == 0 {
                    req.generation.seed
                } else {
                    let base = req.generation.seed.or_else(|| (first_seed >= 0).then_some(first_seed));
                    base.map(|s| (s.saturating_add((cand as i64) * 100_000)).rem_euclid(store::MAX_SEED + 1))
                };
                let job = SynthJob {
                    text: req.condition_text.clone(),
                    model_id: req.voice_model.clone(),
                    device: settings.device.clone(),
                    voice_caption: req.voice_caption.clone(),
                    style_caption: req.style_caption.clone(),
                    reference_wav: req.voice_audio.clone(),
                    reference_wavs: Vec::new(),
                    ref_embed: None,
                    ref_normalize_db: None,
                    ref_keep_loudness: false,
                    max_ref_seconds: req.generation.max_ref_seconds,
                    extract_ref_voice: false,
                    continuation_wav: cont_wav.clone(),
                    original_text: orig_text.clone(),
                    generation: req.generation.clone(),
                    codec_decoder: req.codec_decoder.clone(),
                    seed,
                    max_seconds: req.max_seconds,
                    chunk_pause_seconds: settings.chunk_pause_seconds,
                };

                let result = if req.split_long {
                    synthesize_card_with_auto_split(
                        &root,
                        &engine,
                        &req.card_text,
                        &job,
                        &settings,
                        &tx,
                        &cand_label,
                        offset,
                        span,
                        cancel.clone(),
                    )
                } else {
                    match engine.lock() {
                        Ok(mut guard) => guard
                            .synthesize(&root, &job, Some(&tx), &cand_label, offset, span, cancel.clone())
                            .map(|out| (out, 1)),
                        Err(e) => Err(trf!("エンジンのロックに失敗しました: {}", e)),
                    }
                };

                match result {
                    Ok((out, chunks_generated)) => {
                        let prefix = if num_candidates > 1 {
                            format!("{:02}_c{:02}", i + 1, cand + 1)
                        } else {
                            format!("{:02}", i + 1)
                        };
                        let raw_path = folder.join(format!("{prefix}.wav"));
                        if let Err(e) = audio::write_wav_pcm24(&raw_path, &out.audio, out.sample_rate) {
                            card_err = Some(e);
                            break;
                        }
                        let pp_started = std::time::Instant::now();
                        match post_process_card_audio(
                            &root,
                            &raw_path,
                            &folder,
                            &prefix,
                            &req.effects,
                            req.speed,
                            req.silence,
                        ) {
                            Ok(final_path) => {
                                let pp_ms = pp_started.elapsed().as_secs_f64() * 1000.0;
                                if cand == 0 {
                                    first_raw_path = Some(raw_path);
                                    first_seed = out.seed;
                                    total_chunks_generated = chunks_generated;
                                    first_timings = out.timings;
                                    first_timings.push(StageTiming {
                                        stage: "post_process".to_string(),
                                        ms: pp_ms,
                                    });
                                }
                                candidate_paths.push(final_path.to_string_lossy().into_owned());
                            }
                            Err(e) => {
                                card_err = Some(e);
                                break;
                            }
                        }
                    }
                    Err(e) => {
                        card_err = Some(e);
                        break;
                    }
                }
            }

            if let Some(e) = card_err {
                failed += 1;
                if first_error.is_none() {
                    first_error = Some(e.clone());
                }
                let _ = tx.send(JobMsg::CardError {
                    card_id: req.card_id.clone(),
                    error: e,
                });
                continue;
            }

            let Some(raw_path) = first_raw_path else {
                continue;
            };
            let final_path = PathBuf::from(&candidate_paths[0]);

            let mut exported = None;
            let mut export_error = None;
            if settings.auto_export || total_chunks_generated > 1 {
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
                seed: first_seed,
                record: run_id.clone(),
                exported,
                export_error,
                signature: req.signature.clone(),
                candidates: candidate_paths,
                timings: first_timings,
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
            let _ = tx.send(JobMsg::Progress {
                label: trf!("{}完了", base_label),
                fraction: Some((card_offset + card_span).min(1.0)),
            });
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
        let spec = match models::resolve_model(&root, &model_id) {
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
                reference_wavs: Vec::new(),
                ref_embed: None,
                ref_normalize_db: None,
                ref_keep_loudness: false,
                max_ref_seconds: None,
                extract_ref_voice: false,
                continuation_wav: None,
                original_text: None,
                generation: generation.clone(),
                codec_decoder: settings.codec_decoder.clone(),
                seed,
                max_seconds: spec.max_seconds,
                chunk_pause_seconds: 0.0,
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
    let spec = models::resolve_model(root, model_id).ok_or_else(|| t("使用するモデルを選んでください。").to_string())?;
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
        Ok(()) => audio::fit_reference_wavs_for_codec(
            &[target.clone()],
            audio::DEFAULT_SPEECH_REF_MAX_SECONDS,
            extract_voice,
        )
        .unwrap_or_else(|_| audio::wav_duration_seconds(&target).unwrap_or(0.0)),
        Err(e) => {
            if let Some(parent) = target.parent() {
                let _ = std::fs::remove_dir(parent);
            }
            return Err(e);
        }
    };
    if duration < 0.2 {
        let _ = std::fs::remove_file(&target);
        if let Some(parent) = target.parent() {
            let _ = std::fs::remove_dir(parent);
        }
        return Err(t("参照音声が短すぎます（0.2 秒以上にしてください）。").to_string());
    }
    let rel = target
        .strip_prefix(root)
        .map(|p| p.to_string_lossy().replace('\\', "/"))
        .unwrap_or_else(|_| target.to_string_lossy().into_owned());
    let voice = Voice {
        id: vid,
        revision: 1,
        name: name.to_string(),
        model: spec.id,
        style_caption: style_caption.trim().chars().take(2000).collect(),
        caption: style_caption.trim().chars().take(2000).collect(),
        sound_revision: 1,
        audio: rel,
        preview_audio: String::new(),
        avatar: String::new(),
        creation: None,
    };
    voices.push(voice.clone());
    store::save_voices(root, voices)?;
    Ok(voice)
}

/// Register a voice from one or more audio/video files, pre-built `.gguf` voice files,
/// or a single Speaker Inversion `.speaker.safetensors` embedding.
#[allow(clippy::too_many_arguments)]
pub fn register_voice_from_sources(
    root: &Path,
    voices: &mut Vec<Voice>,
    name: &str,
    model_id: &str,
    style_caption: &str,
    sources: &[PathBuf],
    extract_voice: bool,
    lufs: Option<f64>,
    keep_loudness: bool,
    on_progress: Option<&mut dyn FnMut(&str, f32)>,
    cancel: Option<&AtomicBool>,
) -> Result<Voice, String> {
    register_voice_from_sources_with_cap(
        root,
        voices,
        name,
        model_id,
        style_caption,
        sources,
        extract_voice,
        lufs,
        keep_loudness,
        None,
        on_progress,
        cancel,
    )
}

/// Prepare one or more audio/video/`.gguf` sources, compile them into `out_gguf` via CPU
/// `speech.exe voice`, and build an optional 15 s `preview.wav` at `preview_path`.
/// Returns the total WAV duration across prepared clips.
#[allow(clippy::too_many_arguments)]
fn compile_audio_sources_to_gguf(
    root: &Path,
    model_gguf: &Path,
    voice_id: &str,
    sources: &[PathBuf],
    out_gguf: &Path,
    preview_path: &Path,
    extract_voice: bool,
    lufs: Option<f64>,
    keep_loudness: bool,
    max_ref_seconds: Option<f64>,
    on_progress: &mut Option<&mut dyn FnMut(&str, f32)>,
    cancel: Option<&AtomicBool>,
) -> Result<(f64, bool), String> {
    let ffmpeg_limit = match max_ref_seconds {
        Some(cap) if cap > 0.0 => Some(cap),
        _ => None,
    };
    let dummy_cancel = AtomicBool::new(false);
    let cancel_ref: &AtomicBool = cancel.unwrap_or(&dummy_cancel);
    let mut temp_files: Vec<PathBuf> = Vec::new();
    let mut inputs: Vec<PathBuf> = Vec::with_capacity(sources.len());
    let mut remaining = match max_ref_seconds {
        Some(cap) if cap.is_finite() && cap > 0.0 => Some(cap),
        _ => None,
    };
    let mut total_wav_dur = 0.0f64;
    let mut had_gguf_input = false;
    let total_s = sources.len().max(1) as f32;

    let cleanup_temps = |temps: &[PathBuf]| {
        for tf in temps {
            let _ = std::fs::remove_file(tf);
        }
    };

    for (idx, src) in sources.iter().enumerate() {
        if is_gguf_file(src) {
            had_gguf_input = true;
            inputs.push(src.clone());
            continue;
        }
        if let Some(rem) = remaining {
            if rem <= 0.01 {
                break;
            }
        }
        let tmp_wav = root.join("temp").join(format!("reg_{}_{}.wav", &voice_id[..8.min(voice_id.len())], idx));
        let res = if extract_voice {
            let mut forward = |label: &str, f: f32| {
                if let Some(cb) = on_progress.as_deref_mut() {
                    cb(label, ((idx as f32) + f * 0.8) / total_s);
                }
            };
            crate::vocal_extract::extract_clean_voice(root, src, &tmp_wav, &mut forward, cancel_ref)
        } else {
            audio::normalize_to_wav_with_limit(root, src, &tmp_wav, ffmpeg_limit)
        };
        if let Err(e) = res {
            cleanup_temps(&temp_files);
            let _ = std::fs::remove_file(&tmp_wav);
            return Err(e);
        }
        let mut dur = audio::wav_duration_seconds(&tmp_wav).unwrap_or(0.0);
        if let Some(rem) = remaining.as_mut() {
            let trim_tmp = root.join("temp").join(format!("reg_trim_{}_{}.wav", &voice_id[..8.min(voice_id.len())], idx));
            match audio::trim_wav_to_seconds(&tmp_wav, &trim_tmp, *rem) {
                Ok((true, eff)) => {
                    let _ = std::fs::rename(&trim_tmp, &tmp_wav);
                    dur = eff;
                    *rem = 0.0;
                }
                Ok((false, eff)) => {
                    dur = eff;
                    *rem = (*rem - eff).max(0.0);
                }
                Err(e) => {
                    let _ = std::fs::remove_file(&trim_tmp);
                    cleanup_temps(&temp_files);
                    let _ = std::fs::remove_file(&tmp_wav);
                    return Err(e);
                }
            }
        }
        if dur < 0.2 {
            cleanup_temps(&temp_files);
            let _ = std::fs::remove_file(&tmp_wav);
            return Err(t("参照音声が短すぎます（0.2 秒以上にしてください）。").to_string());
        }
        total_wav_dur += dur;
        temp_files.push(tmp_wav.clone());
        inputs.push(tmp_wav);
    }

    if !had_gguf_input && total_wav_dur < 0.5 {
        cleanup_temps(&temp_files);
        return Err(t("参照音声の合計長が短すぎます（0.5 秒以上にしてください）。").to_string());
    }

    let codec_cap = match max_ref_seconds {
        Some(c) if c.is_finite() && c > 0.0 => c.min(audio::DEFAULT_SPEECH_REF_MAX_SECONDS),
        _ => audio::DEFAULT_SPEECH_REF_MAX_SECONDS,
    };
    if !temp_files.is_empty() {
        match audio::fit_reference_wavs_for_codec(&temp_files, codec_cap, extract_voice) {
            Ok(fitted_dur) => total_wav_dur = fitted_dur,
            Err(e) => {
                cleanup_temps(&temp_files);
                return Err(e);
            }
        }
    }

    if let Some(cb) = on_progress.as_deref_mut() {
        cb(t("音声ファイル（.gguf）を生成中…"), 0.85);
    }
    let mut build_res = build_voice_file(root, model_gguf, &inputs, out_gguf, lufs, keep_loudness);
    if let Err(ref e) = build_res {
        if let Some(limit_s) = parse_speech_ref_max_seconds(e) {
            if !temp_files.is_empty() {
                let retry_cap = (limit_s - 1.5).max(1.0);
                match audio::fit_reference_wavs_for_codec(&temp_files, retry_cap, true) {
                    Ok(fitted_dur) => {
                        total_wav_dur = fitted_dur;
                        build_res = build_voice_file(root, model_gguf, &inputs, out_gguf, lufs, keep_loudness);
                    }
                    Err(fe) => build_res = Err(fe),
                }
            }
        }
    }
    let has_preview = if build_res.is_ok() {
        audio::build_preview_wav(&temp_files, preview_path, 15.0).is_ok()
    } else {
        false
    };
    cleanup_temps(&temp_files);
    build_res?;
    Ok((total_wav_dur, has_preview))
}

/// Extract the maximum reference duration (seconds) reported by `speech.cpp`'s
/// `out_of_range` error messages, e.g.:
/// - `"the references are 3358 frames of the codec together and a voice takes at most 3000, 120.000000 s; give shorter references"`
/// - `"foo.wav is 135.2 s long; a reference voice is at most 120.000000 s"`
fn parse_speech_ref_max_seconds(err: &str) -> Option<f64> {
    let idx = err.find("at most ")?;
    let after = &err[idx + "at most ".len()..];
    let s_end = after.find(" s")?;
    let clause = &after[..s_end];
    let num_str = clause.rsplit(',').next()?.trim();
    let val = num_str.parse::<f64>().ok()?;
    if val.is_finite() && val > 0.0 {
        Some(val)
    } else {
        None
    }
}

/// Register a voice with optional `max_ref_seconds` cap (`<= 0.0` removes the upper cap).
/// When compiling a `.gguf` voice from audio/video sources, also saves `preview.wav` so
/// the Voices tab can play back a preview clip.
#[allow(clippy::too_many_arguments)]
pub fn register_voice_from_sources_with_cap(
    root: &Path,
    voices: &mut Vec<Voice>,
    name: &str,
    model_id: &str,
    style_caption: &str,
    sources: &[PathBuf],
    extract_voice: bool,
    lufs: Option<f64>,
    keep_loudness: bool,
    max_ref_seconds: Option<f64>,
    mut on_progress: Option<&mut dyn FnMut(&str, f32)>,
    cancel: Option<&AtomicBool>,
) -> Result<Voice, String> {
    let name = name.trim();
    if name.is_empty() || name.chars().count() > 80 {
        return Err(t("話者名を1～80文字で入力してください。").to_string());
    }
    let spec = models::resolve_model(root, model_id).ok_or_else(|| t("使用するモデルを選んでください。").to_string())?;
    if sources.is_empty() {
        return Err(t("参照音声ファイルが見つかりません。").to_string());
    }
    for src in sources {
        if !src.is_file() {
            return Err(t("参照音声ファイルが見つかりません。").to_string());
        }
    }
    let single_embed = sources.len() == 1 && is_speaker_embed_file(&sources[0]);
    let single_gguf = sources.len() == 1 && is_gguf_file(&sources[0]);
    if !single_embed
        && !single_gguf
        && sources.len() == 1
        && lufs.is_none()
        && !keep_loudness
        && max_ref_seconds.is_none()
    {
        return register_voice_from_audio_with(
            root,
            voices,
            name,
            model_id,
            style_caption,
            &sources[0],
            extract_voice,
            on_progress,
            cancel,
        );
    }

    let vid = store::uid();
    let voice_dir = root.join("voices").join(&vid);
    std::fs::create_dir_all(&voice_dir).map_err(|e| trf!("保存先を作成できません: {}", e))?;
    let mut preview_rel = String::new();

    let saved_path = if single_gguf {
        let target = voice_dir.join(format!("{}.gguf", &store::uid()[..12]));
        std::fs::copy(&sources[0], &target).map_err(|e| {
            let _ = std::fs::remove_dir_all(&voice_dir);
            trf!("保存できません {}: {}", target.display(), e)
        })?;
        target
    } else if single_embed {
        let model_gguf = models::resolve_model_file(root, &spec).ok_or_else(|| {
            trf!(
                "モデル「{}」が未ダウンロードです。モデルタブからダウンロードしてください。",
                spec.display_name()
            )
        })?;
        let target = voice_dir.join(format!("{}.gguf", &store::uid()[..12]));
        if let Some(cb) = on_progress.as_deref_mut() {
            cb(t("音声ファイル（.gguf）を生成中…"), 0.5);
        }
        if let Err(e) = build_voice_file(root, &model_gguf, sources, &target, None, false) {
            let _ = std::fs::remove_dir_all(&voice_dir);
            return Err(e);
        }
        target
    } else {
        let model_gguf = models::resolve_model_file(root, &spec).ok_or_else(|| {
            trf!(
                "モデル「{}」が未ダウンロードです。モデルタブからダウンロードしてください。",
                spec.display_name()
            )
        })?;
        let target = voice_dir.join(format!("{}.gguf", &store::uid()[..12]));
        let preview_path = voice_dir.join("preview.wav");
        let (_, has_preview) = match compile_audio_sources_to_gguf(
            root,
            &model_gguf,
            &vid,
            sources,
            &target,
            &preview_path,
            extract_voice,
            lufs,
            keep_loudness,
            max_ref_seconds,
            &mut on_progress,
            cancel,
        ) {
            Ok(v) => v,
            Err(e) => {
                let _ = std::fs::remove_dir_all(&voice_dir);
                return Err(e);
            }
        };
        if has_preview {
            preview_rel = preview_path
                .strip_prefix(root)
                .map(|p| p.to_string_lossy().replace('\\', "/"))
                .unwrap_or_else(|_| preview_path.to_string_lossy().into_owned());
        }
        target
    };

    let rel = saved_path
        .strip_prefix(root)
        .map(|p| p.to_string_lossy().replace('\\', "/"))
        .unwrap_or_else(|_| saved_path.to_string_lossy().into_owned());
    let voice = Voice {
        id: vid,
        revision: 1,
        name: name.to_string(),
        model: spec.id,
        style_caption: style_caption.trim().chars().take(2000).collect(),
        caption: style_caption.trim().chars().take(2000).collect(),
        sound_revision: 1,
        audio: rel,
        preview_audio: preview_rel,
        avatar: String::new(),
        creation: None,
    };
    voices.push(voice.clone());
    store::save_voices(root, voices)?;
    Ok(voice)
}

/// Replace a registered voice's reference audio from one or more audio/video/`.gguf` sources
/// (or a single `.speaker.safetensors` embedding). Multi-file inputs are compiled on CPU via
/// `speech.exe voice` with a `preview.wav` saved for Voices tab playback.
#[allow(clippy::too_many_arguments)]
pub fn replace_voice_audio_from_sources(
    root: &Path,
    voice_id: &str,
    sources: &[PathBuf],
    extract_voice: bool,
    lufs: Option<f64>,
    keep_loudness: bool,
    max_ref_seconds: Option<f64>,
    mut on_progress: Option<&mut dyn FnMut(&str, f32)>,
    cancel: Option<&AtomicBool>,
) -> Result<(Voice, f64), String> {
    if sources.is_empty() {
        return Err(t("参照音声ファイルが見つかりません。").to_string());
    }
    for src in sources {
        if !src.is_file() {
            return Err(t("参照音声ファイルが見つかりません。").to_string());
        }
    }
    let single_embed = sources.len() == 1 && is_speaker_embed_file(&sources[0]);
    let single_gguf = sources.len() == 1 && is_gguf_file(&sources[0]);
    if !single_embed
        && !single_gguf
        && sources.len() == 1
        && lufs.is_none()
        && !keep_loudness
        && max_ref_seconds.is_none()
    {
        return replace_voice_audio_with(
            root,
            voice_id,
            &sources[0],
            extract_voice,
            on_progress,
            cancel,
            t("参照音声が短すぎます（0.2 秒以上にしてください）。"),
        );
    }

    let mut voices = store::load_voices(root);
    let idx = voices
        .iter()
        .position(|v| v.id == voice_id)
        .ok_or_else(|| t("編集対象の話者が見つかりません。").to_string())?;
    let spec = models::resolve_model(root, &voices[idx].model)
        .ok_or_else(|| t("使用するモデルを選んでください。").to_string())?;
    let voice_dir = root.join("voices").join(&voices[idx].id);
    std::fs::create_dir_all(&voice_dir).map_err(|e| trf!("保存先を作成できません: {}", e))?;
    let target = voice_dir.join(format!("{}.gguf", &store::uid()[..12]));
    let mut preview_rel = String::new();
    let total_dur: f64;

    if single_gguf {
        std::fs::copy(&sources[0], &target)
            .map_err(|e| trf!("保存できません {}: {}", target.display(), e))?;
        total_dur = 0.0;
    } else if single_embed {
        let model_gguf = models::resolve_model_file(root, &spec).ok_or_else(|| {
            trf!(
                "モデル「{}」が未ダウンロードです。モデルタブからダウンロードしてください。",
                spec.display_name()
            )
        })?;
        if let Some(cb) = on_progress.as_deref_mut() {
            cb(t("音声ファイル（.gguf）を生成中…"), 0.5);
        }
        build_voice_file(root, &model_gguf, sources, &target, None, false)?;
        total_dur = 0.0;
    } else {
        let model_gguf = models::resolve_model_file(root, &spec).ok_or_else(|| {
            trf!(
                "モデル「{}」が未ダウンロードです。モデルタブからダウンロードしてください。",
                spec.display_name()
            )
        })?;
        let preview_path = voice_dir.join("preview.wav");
        let (dur, has_preview) = compile_audio_sources_to_gguf(
            root,
            &model_gguf,
            &voices[idx].id,
            sources,
            &target,
            &preview_path,
            extract_voice,
            lufs,
            keep_loudness,
            max_ref_seconds,
            &mut on_progress,
            cancel,
        )?;
        total_dur = dur;
        if has_preview {
            preview_rel = preview_path
                .strip_prefix(root)
                .map(|p| p.to_string_lossy().replace('\\', "/"))
                .unwrap_or_else(|_| preview_path.to_string_lossy().into_owned());
        }
    }

    let rel = target
        .strip_prefix(root)
        .map(|p| p.to_string_lossy().replace('\\', "/"))
        .unwrap_or_else(|_| target.to_string_lossy().into_owned());
    voices[idx].audio = rel;
    voices[idx].preview_audio = preview_rel;
    voices[idx].revision = voices[idx].revision.wrapping_add(1);
    voices[idx].sound_revision = voices[idx].revision;
    store::save_voices(root, &voices)?;
    Ok((voices[idx].clone(), total_dur))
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
        Ok(()) => audio::fit_reference_wavs_for_codec(
            &[target.clone()],
            audio::DEFAULT_SPEECH_REF_MAX_SECONDS,
            extract_voice,
        )
        .unwrap_or_else(|_| audio::wav_duration_seconds(&target).unwrap_or(0.0)),
        Err(e) => {
            let _ = std::fs::remove_file(&target);
            return Err(e);
        }
    };
    if duration < 0.2 {
        let _ = std::fs::remove_file(&target);
        return Err(range_err.to_string());
    }
    let rel = target
        .strip_prefix(root)
        .map(|p| p.to_string_lossy().replace('\\', "/"))
        .unwrap_or_else(|_| target.to_string_lossy().into_owned());
    voices[idx].audio = rel;
    voices[idx].preview_audio.clear();
    voices[idx].revision = voices[idx].revision.wrapping_add(1);
    voices[idx].sound_revision = voices[idx].revision;
    store::save_voices(root, &voices)?;
    Ok((voices[idx].clone(), duration))
}

#[cfg(test)]
mod option_tests {
    use super::*;

    fn sample_job(voice_caption: &str, style_caption: &str, gen: Generation) -> SynthJob {
        SynthJob {
            text: "テスト".to_string(),
            model_id: "irodori-tts-v5:f16".to_string(),
            device: "auto".to_string(),
            voice_caption: voice_caption.to_string(),
            style_caption: style_caption.to_string(),
            reference_wav: None,
            reference_wavs: Vec::new(),
            ref_embed: None,
            ref_normalize_db: None,
            ref_keep_loudness: false,
            max_ref_seconds: None,
            extract_ref_voice: false,
            continuation_wav: None,
            original_text: None,
            generation: gen,
            codec_decoder: "original".to_string(),
            seed: None,
            max_seconds: 60.0,
            chunk_pause_seconds: 0.0,
        }
    }

    fn has_opt(opts: &[(String, OptValue)], name: &str) -> bool {
        opts.iter().any(|(k, _)| k == name)
    }

    fn find_opt<'a>(opts: &'a [(String, OptValue)], name: &str) -> Option<&'a OptValue> {
        opts.iter().find(|(k, _)| k == name).map(|(_, v)| v)
    }

    #[test]
    fn build_options_linear_schedule_and_conditional_cfg() {
        let spec = models::ResolvedModel::from_spec(models::find_model("irodori-tts-v5:f16").unwrap());
        let gen = Generation::default();

        // No speaker, no voice caption, no style caption: must omit condition-specific CFG.
        let job_bare = sample_job("", "", gen.clone());
        let opts = build_options(&job_bare, &spec, "none");
        match find_opt(&opts, "sway_coeff") {
            Some(OptValue::Float(v)) => assert_eq!(*v, 0.0, "linear schedule must pass sway_coeff=0"),
            other => panic!("unexpected sway_coeff: {other:?}"),
        }
        assert!(!has_opt(&opts, "cfg_scale_speaker"));
        assert!(!has_opt(&opts, "speaker_uncond_mode"));
        assert!(!has_opt(&opts, "cfg_scale_voice_caption"));
        assert!(!has_opt(&opts, "cfg_min_t_voice_caption"));
        assert!(!has_opt(&opts, "cfg_scale_instructions"));
        assert!(!has_opt(&opts, "cfg_min_t_instructions"));
        match find_opt(&opts, "keep_tail") {
            Some(OptValue::Bool(v)) => assert!(!*v, "trim_tail=true maps to keep_tail=false"),
            other => panic!("unexpected keep_tail: {other:?}"),
        }
        assert!(has_opt(&opts, "tail_window_size"));
        assert!(has_opt(&opts, "tail_std_threshold"));
        assert!(has_opt(&opts, "tail_mean_threshold"));

        // With speaker + style + sway + speaker_kv + trim_tail=false:
        let mut gen2 = Generation::default();
        gen2.t_schedule_mode = "sway".to_string();
        gen2.sway_coeff = -0.8;
        gen2.speaker_uncond_mode = "noise".to_string();
        gen2.speaker_kv_scale = Some(1.5);
        gen2.speaker_kv_min_t = Some(0.85);
        gen2.speaker_kv_max_layers = Some(8);
        gen2.trim_tail = false;
        let job_full = sample_job("", "明るく元気に", gen2);
        let opts2 = build_options(&job_full, &spec, "v_abc");
        match find_opt(&opts2, "sway_coeff") {
            Some(OptValue::Float(v)) => assert!((*v - (-0.8)).abs() < 1e-6),
            other => panic!("unexpected sway_coeff: {other:?}"),
        }
        assert!(has_opt(&opts2, "cfg_scale_speaker"));
        assert!(matches!(find_opt(&opts2, "speaker_uncond_mode"), Some(OptValue::Str(s)) if s == "noise"));
        assert!(has_opt(&opts2, "speaker_kv_scale"));
        assert!(has_opt(&opts2, "speaker_kv_min_t"));
        assert!(matches!(find_opt(&opts2, "speaker_kv_max_layers"), Some(OptValue::Int(8))));
        assert!(has_opt(&opts2, "cfg_scale_instructions"));
        assert!(has_opt(&opts2, "cfg_min_t_instructions"));
        assert!(!has_opt(&opts2, "cfg_scale_voice_caption"));
        assert!(matches!(find_opt(&opts2, "keep_tail"), Some(OptValue::Bool(true))));
        assert!(!has_opt(&opts2, "tail_window_size"));

        // With voice caption only: emits voice caption CFG, omits speaker CFG.
        let job_vc = sample_job("落ち着いた男性", "", Generation::default());
        let opts3 = build_options(&job_vc, &spec, "none");
        assert!(has_opt(&opts3, "cfg_scale_voice_caption"));
        assert!(has_opt(&opts3, "cfg_min_t_voice_caption"));
        assert!(!has_opt(&opts3, "cfg_scale_speaker"));
    }

    #[test]
    fn voice_extension_helpers_detect_gguf_and_safetensors() {
        assert!(is_gguf_file(Path::new("voices/abc/01.gguf")));
        assert!(is_gguf_file(Path::new("test.GGUF")));
        assert!(!is_gguf_file(Path::new("test.wav")));
        assert!(is_speaker_embed_file(Path::new("my_voice.speaker.safetensors")));
        assert!(!is_speaker_embed_file(Path::new("my_voice.wav")));
    }

    #[test]
    fn parse_speech_ref_max_seconds_handles_join_and_single_errors() {
        let e1 = "speech: out_of_range (references): the references are 3358 frames of the codec together and a voice takes at most 3000, 120.000000 s; give shorter references";
        assert_eq!(parse_speech_ref_max_seconds(e1), Some(120.0));
        let e2 = "clip.wav is 145.5 s long; a reference voice is at most 90.000000 s";
        assert_eq!(parse_speech_ref_max_seconds(e2), Some(90.0));
        assert_eq!(parse_speech_ref_max_seconds("some other error"), None);
    }
}
