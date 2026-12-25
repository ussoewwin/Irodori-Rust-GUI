//! Native Rust Speaker Inversion dataset pipeline and training orchestrator.
//!
//! Dataset preparation runs 100% locally using existing components:
//!   1. Optional Mel-Band-RoFormer BGM removal (`vocal_extract::extract_clean_voice`)
//!   2. Silero VAD utterance slicing (`speech.exe vad --split`)
//!   3. Optional RE-USE noise/reverb enhancement on valid 1..25 s clips (`models::speech_exe`, CUDA0 when available with Vulkan fallback)
//!   4. ReazonSpeech v2 Japanese transcription (`runtime/speech-cuda/speech.exe asr --format json`)
//!
//! Training runs the standalone native Rust CUDA/CPU trainer binary (`irodori-trainer.exe`)
//! on DACVAE latents pre-encoded by `speech.exe voice`, outputting a `.speaker.safetensors`
//! embedding ready for immediate use in `Irodori-Rust`.

use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::audio;
use crate::engine::{self, Engine, JobMsg};
use crate::i18n::t;
use crate::models;
use crate::store;
use crate::trf;
use crate::vocal_extract;

#[cfg(windows)]
use std::os::windows::process::CommandExt;
#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainClip {
    pub id: String,
    pub wav_path: String,
    pub duration: f64,
    pub text: String,
    pub enabled: bool,
    /// Per-clip voice caption candidates (official `voice_captions` list per row).
    #[serde(default)]
    pub voice_captions: Vec<String>,
    /// Per-clip style caption candidates (official `style_captions` list per row).
    #[serde(default)]
    pub style_captions: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainDataset {
    pub name: String,
    #[serde(default)]
    pub dataset_dir: String,
    #[serde(default)]
    pub model_id: String,
    #[serde(default)]
    pub style_caption: String,
    pub clips: Vec<TrainClip>,
    #[serde(default)]
    pub output_safetensors: Option<String>,
}

#[derive(Debug, Clone)]
pub struct DatasetBuildConfig {
    pub speaker_name: String,
    pub model_id: String,
    pub style_caption: String,
    pub sources: Vec<PathBuf>,
    pub extract_vocals: bool,
    pub enhance_audio: bool,
    pub min_speech_ms: u32,
    pub max_speech_s: f64,
    pub min_silence_ms: u32,
    pub speech_pad_ms: u32,
}

#[derive(Debug, Clone)]
pub struct SpeakerTrainConfig {
    pub dataset: TrainDataset,
    pub tokens: usize,
    pub steps: usize,
    pub lr: f64,
    pub batch_size: usize,
    pub seed: u64,
    pub init_embed: String,
    pub auto_register: bool,
}

#[derive(Debug, Serialize)]
struct TrainerClipSpec {
    text: String,
    latent_gguf: String,
    voice_captions: Vec<String>,
    style_captions: Vec<String>,
    sample_index: usize,
}

#[derive(Debug, Serialize)]
struct TrainerJobSpec {
    model_gguf: String,
    output_safetensors: String,
    init_embed: Option<String>,
    tokens: usize,
    steps: usize,
    lr: f64,
    batch_size: usize,
    seed: u64,
    stop_file: String,
    clips: Vec<TrainerClipSpec>,
}

/// Convert a speaker name into a safe filesystem folder slug.
pub fn slugify_name(name: &str) -> String {
    let trimmed = name.trim();
    let mut slug = String::new();
    for ch in trimmed.chars() {
        if ch.is_alphanumeric() || ch == '_' || ch == '-' {
            slug.push(ch);
        } else if ch.is_whitespace() {
            if !slug.ends_with('_') && !slug.is_empty() {
                slug.push('_');
            }
        }
    }
    let slug = slug.trim_matches(|c| c == '_' || c == '-' || c == '.');
    if slug.is_empty() {
        let mut h = Sha256::new();
        h.update(trimmed.as_bytes());
        format!("spk_{}", &format!("{:x}", h.finalize())[..8])
    } else if slug.chars().count() > 48 {
        slug.chars().take(48).collect()
    } else {
        slug.to_string()
    }
}

pub fn dataset_json_path(dataset_dir: &Path) -> PathBuf {
    dataset_dir.join("dataset.json")
}

pub fn save_dataset(dataset: &TrainDataset) -> Result<PathBuf, String> {
    let dir = PathBuf::from(&dataset.dataset_dir);
    fs::create_dir_all(&dir).map_err(|e| trf!("保存先を作成できません: {}", e))?;
    let path = dataset_json_path(&dir);
    let json = serde_json::to_string_pretty(dataset)
        .map_err(|e| trf!("データセットを保存できません: {}", e))?;
    let tmp = path.with_extension("json.tmp");
    fs::write(&tmp, json).map_err(|e| trf!("データセットを保存できません: {}", e))?;
    if path.is_file() {
        let _ = fs::remove_file(&path);
    }
    fs::rename(&tmp, &path).map_err(|e| trf!("データセットを保存できません: {}", e))?;
    Ok(path)
}

pub fn load_dataset(path: &Path) -> Result<TrainDataset, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| trf!("データセットを読み込めません: {}", e))?;
    let mut ds: TrainDataset = serde_json::from_str(&raw)
        .map_err(|e| trf!("データセット形式が不正です: {}", e))?;
    if ds.dataset_dir.trim().is_empty() {
        if let Some(parent) = path.parent() {
            ds.dataset_dir = parent.to_string_lossy().into_owned();
        }
    }
    Ok(ds)
}

/// Locate a local GGUF under `root/models/<dir_prefix>*` recursively; fallback to `speech.exe` model name.
pub fn find_local_gguf(root: &Path, dir_prefix: &str, fallback_name: &str) -> String {
    let models_dir = root.join("models");
    if let Ok(entries) = fs::read_dir(&models_dir) {
        for entry in entries.flatten() {
            let fname = entry.file_name().to_string_lossy().to_string();
            if fname.starts_with(dir_prefix) && entry.path().is_dir() {
                if let Some(found) = find_first_gguf(&entry.path(), 3) {
                    return found.to_string_lossy().into_owned();
                }
            }
        }
    }
    fallback_name.to_string()
}

fn find_first_gguf(dir: &Path, depth: usize) -> Option<PathBuf> {
    if depth == 0 {
        return None;
    }
    let mut subdirs = Vec::new();
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file() {
                if p.extension()
                    .and_then(|e| e.to_str())
                    .map(|e| e.eq_ignore_ascii_case("gguf"))
                    .unwrap_or(false)
                {
                    return Some(p);
                }
            } else if p.is_dir() {
                subdirs.push(p);
            }
        }
    }
    subdirs.sort();
    for sd in subdirs {
        if let Some(f) = find_first_gguf(&sd, depth - 1) {
            return Some(f);
        }
    }
    None
}

pub fn find_trainer_exe(root: &Path) -> Option<PathBuf> {
    let candidates = [
        root.join("irodori-trainer.exe"),
        std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|d| d.join("irodori-trainer.exe")))
            .unwrap_or_default(),
        root.join("trainer")
            .join("target")
            .join("release")
            .join("irodori-trainer.exe"),
    ];
    candidates.into_iter().find(|p| p.is_file())
}

/// Parse one JSONL output line from `speech.exe asr --format json`.
pub fn parse_asr_json_line(line: &str) -> Option<(String, String)> {
    let v: serde_json::Value = serde_json::from_str(line.trim()).ok()?;
    let file = v.get("file")?.as_str()?.to_string();
    let text = v.get("text")?.as_str()?.trim().to_string();
    Some((file, text))
}

fn natural_sort_key(path: &Path) -> (String, u64, String) {
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_string();
    let stem = path.file_stem().and_then(|n| n.to_str()).unwrap_or("");
    if let Some((prefix, num_s)) = stem.rsplit_once('-') {
        if let Ok(num) = num_s.parse::<u64>() {
            return (prefix.to_string(), num, name);
        }
    }
    (stem.to_string(), 0, name)
}

fn find_enhance_speech_exe(root: &Path) -> PathBuf {
    models::speech_exe(root)
}

fn find_vulkan_speech_exe(root: &Path) -> Option<PathBuf> {
    let vulkan = root.join("runtime").join("speech").join("speech.exe");
    if vulkan.is_file() && vulkan != models::speech_exe(root) {
        Some(vulkan)
    } else {
        None
    }
}

fn detect_gpu_device(exe: &Path) -> String {
    if !exe.is_file() {
        return "cpu".to_string();
    }
    let mut cmd = Command::new(exe);
    cmd.arg("devices")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);
    if let Ok(out) = cmd.output() {
        if out.status.success() {
            let txt = String::from_utf8_lossy(&out.stdout);
            let mut igpu: Option<String> = None;
            for line in txt.lines() {
                let mut cols = line.split_whitespace();
                let (Some(name), Some(kind)) = (cols.next(), cols.next()) else {
                    continue;
                };
                if kind.eq_ignore_ascii_case("gpu") {
                    return name.to_string();
                }
                if kind.eq_ignore_ascii_case("igpu") && igpu.is_none() {
                    igpu = Some(name.to_string());
                }
            }
            if let Some(d) = igpu {
                return d;
            }
        }
    }
    "cpu".to_string()
}

fn find_enhance_device(root: &Path) -> (PathBuf, String) {
    let exe = find_enhance_speech_exe(root);
    let dev = detect_gpu_device(&exe);
    (exe, dev)
}

fn find_asr_speech_exe(root: &Path) -> PathBuf {
    let cuda = root.join("runtime").join("speech-cuda").join("speech.exe");
    if cuda.is_file() {
        cuda
    } else {
        models::speech_exe(root)
    }
}

fn run_speech_cmd(
    root: &Path,
    args: &[String],
    err_prefix: &str,
    cancel: &AtomicBool,
) -> Result<String, String> {
    run_speech_cmd_with_progress(root, args, err_prefix, cancel, None)
}

fn run_speech_cmd_with_progress(
    root: &Path,
    args: &[String],
    err_prefix: &str,
    cancel: &AtomicBool,
    on_stderr_line: Option<&(dyn Fn(&str) + Send + Sync)>,
) -> Result<String, String> {
    let exe = match args.first().map(|s| s.as_str()) {
        Some("asr") => find_asr_speech_exe(root),
        Some("enhance") => find_enhance_speech_exe(root),
        _ => models::speech_exe(root),
    };
    if !exe.is_file() {
        return Err(trf!("speech.exe が見つかりません: {}", exe.display()));
    }

    let exec_once = |run_exe: &Path, run_args: &[String]| -> Result<(std::process::ExitStatus, String, String), String> {
        let mut cmd = Command::new(run_exe);
        cmd.args(run_args)
            .env("SPEECH_MODEL_DIR", root.join("models"))
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(windows)]
        cmd.creation_flags(CREATE_NO_WINDOW);
        let mut child = cmd
            .spawn()
            .map_err(|e| trf!("speech.exe を起動できません: {}", e))?;

        let stdout_pipe = child.stdout.take();
        let stderr_pipe = child.stderr.take();

        std::thread::scope(|scope| {
            let stdout_handle = scope.spawn(move || -> String {
                let mut buf = String::new();
                if let Some(out) = stdout_pipe {
                    for line in BufReader::new(out).lines().flatten() {
                        buf.push_str(&line);
                        buf.push('\n');
                    }
                }
                buf
            });
            let stderr_handle = scope.spawn(move || -> String {
                let mut buf = String::new();
                if let Some(err) = stderr_pipe {
                    for line in BufReader::new(err).lines().flatten() {
                        if let Some(cb) = on_stderr_line {
                            cb(&line);
                        }
                        if !buf.is_empty() {
                            buf.push('\n');
                        }
                        buf.push_str(&line);
                    }
                }
                buf
            });

            let status = loop {
                if cancel.load(Ordering::Relaxed) {
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = stdout_handle.join();
                    let _ = stderr_handle.join();
                    return Err(t("中止しました。").to_string());
                }
                match child.try_wait() {
                    Ok(Some(st)) => break st,
                    Ok(None) => std::thread::sleep(Duration::from_millis(80)),
                    Err(e) => {
                        let _ = child.kill();
                        let _ = child.wait();
                        let _ = stdout_handle.join();
                        let _ = stderr_handle.join();
                        return Err(format!("{err_prefix}: {e}"));
                    }
                }
            };

            let stdout = stdout_handle.join().unwrap_or_default();
            let stderr = stderr_handle.join().unwrap_or_default();
            Ok((status, stdout, stderr))
        })
    };

    let (mut status, mut stdout, mut stderr) = exec_once(&exe, args)?;

    // If a GPU backend rejects an unsupported op (e.g. an older speech-cuda build without MAMBA1),
    // try the Vulkan runtime first for enhance, then fall back to CPU.
    if !status.success() {
        let low = stderr.to_ascii_lowercase();
        let needs_fallback = low.contains("does not compute") || low.contains("load it on the cpu");
        if needs_fallback && args.first().map(|s| s.as_str()) == Some("enhance") {
            if let Some(vk_exe) = find_vulkan_speech_exe(root) {
                let vk_dev = detect_gpu_device(&vk_exe);
                if !vk_dev.eq_ignore_ascii_case("cpu") {
                    if let Some(pos) = args.iter().position(|a| a == "--device") {
                        if pos + 1 < args.len() {
                            if cancel.load(Ordering::Relaxed) {
                                return Err(t("中止しました。").to_string());
                            }
                            let mut vk_args = args.to_vec();
                            vk_args[pos + 1] = vk_dev;
                            (status, stdout, stderr) = exec_once(&vk_exe, &vk_args)?;
                        }
                    }
                }
            }
        }
        if !status.success() {
            let low2 = stderr.to_ascii_lowercase();
            let needs_cpu = low2.contains("does not compute") || low2.contains("load it on the cpu");
            if needs_cpu {
                if let Some(pos) = args.iter().position(|a| a == "--device") {
                    if pos + 1 < args.len() && !args[pos + 1].eq_ignore_ascii_case("cpu") {
                        if cancel.load(Ordering::Relaxed) {
                            return Err(t("中止しました。").to_string());
                        }
                        let mut cpu_args = args.to_vec();
                        cpu_args[pos + 1] = "cpu".to_string();
                        (status, stdout, stderr) = exec_once(&exe, &cpu_args)?;
                    }
                }
            }
        }
    }

    if !status.success() {
        let code = status.code().unwrap_or(-1);
        // speech.exe asr exits with 3 when output truncated at max tokens — keep stdout.
        if !(code == 3 && !stdout.trim().is_empty()) {
            let detail = stderr.trim();
            return Err(format!(
                "{err_prefix}: {}",
                if detail.is_empty() {
                    format!("exit {code}")
                } else {
                    detail.to_string()
                }
            ));
        }
    }
    Ok(stdout)
}

/// Spawn dataset preparation (BGM removal → VAD split → optional enhance → ReazonSpeech ASR).
pub fn spawn_build_dataset(
    root: PathBuf,
    cfg: DatasetBuildConfig,
    tx: Sender<JobMsg>,
    cancel: Arc<AtomicBool>,
) {
    std::thread::spawn(move || {
        let res = build_dataset_inner(&root, &cfg, &tx, &cancel);
        match res {
            Ok(dataset) => {
                let count = dataset.clips.len();
                let dur: f64 = dataset.clips.iter().map(|c| c.duration).sum();
                let _ = tx.send(JobMsg::TrainDatasetReady { dataset });
                let _ = tx.send(JobMsg::JobDone {
                    message: trf!(
                        "学習データセットを作成しました（{} 件 / 合計 {} 秒）。文字起こしを確認してください。",
                        count,
                        format!("{:.1}", dur)
                    ),
                    error: None,
                });
            }
            Err(e) => {
                let _ = tx.send(JobMsg::JobDone {
                    message: String::new(),
                    error: Some(e),
                });
            }
        }
    });
}

fn build_dataset_inner(
    root: &Path,
    cfg: &DatasetBuildConfig,
    tx: &Sender<JobMsg>,
    cancel: &AtomicBool,
) -> Result<TrainDataset, String> {
    let speaker_name = cfg.speaker_name.trim();
    if speaker_name.is_empty() {
        return Err(t("話者名を1～80文字で入力してください。").to_string());
    }
    if cfg.sources.is_empty() {
        return Err(t("学習素材の音声・動画ファイルを追加してください。").to_string());
    }
    for s in &cfg.sources {
        if !s.is_file() {
            return Err(trf!("音声ファイルが見つかりません: {}", s.display()));
        }
    }

    let slug = slugify_name(speaker_name);
    let dataset_dir = root.join("training").join(&slug);
    let clips_dir = dataset_dir.join("clips");
    let work_dir = dataset_dir.join("work");
    if work_dir.is_dir() {
        let _ = fs::remove_dir_all(&work_dir);
    }
    fs::create_dir_all(&clips_dir).map_err(|e| trf!("保存先を作成できません: {}", e))?;
    fs::create_dir_all(&work_dir).map_err(|e| trf!("保存先を作成できません: {}", e))?;

    // Clear previous clips when rebuilding a dataset for the same speaker name.
    if let Ok(entries) = fs::read_dir(&clips_dir) {
        for e in entries.flatten() {
            let _ = fs::remove_file(e.path());
        }
    }

    let vad_model = find_local_gguf(root, "sakasegawa--silero-vad-GGUF", "silero-vad");
    let asr_model = find_local_gguf(root, "sakasegawa--reazonspeech-nemo-v2-GGUF", "reazonspeech-v2");
    let enh_model = find_local_gguf(root, "sakasegawa--NVIDIA-NemotronLabs-RE-USE-GGUF", "re-use");

    let n_src = cfg.sources.len() as f32;
    let source_stage_end = if cfg.enhance_audio { 0.50 } else { 0.65 };
    let mut raw_clips: Vec<PathBuf> = Vec::new();

    for (idx, src) in cfg.sources.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            let _ = fs::remove_dir_all(&work_dir);
            return Err(t("中止しました。").to_string());
        }
        let base_p = (idx as f32 / n_src) * source_stage_end;
        let span_p = (1.0 / n_src) * source_stage_end;
        let clean_wav = work_dir.join(format!("clean_{idx}.wav"));

        if cfg.extract_vocals {
            let mut cb = |label: &str, f: f32| {
                let _ = tx.send(JobMsg::Progress {
                    label: format!("[{}/{}] {}", idx + 1, cfg.sources.len(), label),
                    fraction: Some(base_p + f * span_p * 0.8),
                });
            };
            if let Err(e) = vocal_extract::extract_clean_voice(root, src, &clean_wav, &mut cb, cancel) {
                let _ = fs::remove_dir_all(&work_dir);
                return Err(e);
            }
        } else {
            let _ = tx.send(JobMsg::Progress {
                label: trf!("音声を正規化中… ({}/{})", idx + 1, cfg.sources.len()),
                fraction: Some(base_p + span_p * 0.3),
            });
            if let Err(e) = audio::normalize_to_wav(root, src, &clean_wav) {
                let _ = fs::remove_dir_all(&work_dir);
                return Err(e);
            }
        }

        if cancel.load(Ordering::Relaxed) {
            let _ = fs::remove_dir_all(&work_dir);
            return Err(t("中止しました。").to_string());
        }
        let split_dir = work_dir.join(format!("split_{idx}"));
        fs::create_dir_all(&split_dir).map_err(|e| trf!("保存先を作成できません: {}", e))?;
        let _ = tx.send(JobMsg::Progress {
            label: trf!("発話区間を分割中（VAD）… ({}/{})", idx + 1, cfg.sources.len()),
            fraction: Some(base_p + span_p * 0.9),
        });
        if let Err(e) = run_speech_cmd(
            root,
            &[
                "vad".to_string(),
                vad_model.clone(),
                "--split".to_string(),
                split_dir.to_string_lossy().into_owned(),
                "--min-speech-duration-ms".to_string(),
                cfg.min_speech_ms.to_string(),
                "--max-speech-duration-s".to_string(),
                format!("{:.1}", cfg.max_speech_s),
                "--min-silence-duration-ms".to_string(),
                cfg.min_silence_ms.to_string(),
                "--speech-pad-ms".to_string(),
                cfg.speech_pad_ms.to_string(),
                clean_wav.to_string_lossy().into_owned(),
            ],
            t("発話区間の分割（VAD）に失敗しました"),
            cancel,
        ) {
            let _ = fs::remove_dir_all(&work_dir);
            return Err(e);
        }

        let mut parts: Vec<PathBuf> = fs::read_dir(&split_dir)
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.extension()
                    .and_then(|e| e.to_str())
                    .map(|e| e.eq_ignore_ascii_case("wav"))
                    .unwrap_or(false)
            })
            .collect();
        parts.sort_by_key(|p| natural_sort_key(p));
        raw_clips.extend(parts);
    }

    let mut clips: Vec<TrainClip> = Vec::new();
    for src_part in raw_clips {
        let dur = audio::wav_duration_seconds(&src_part).unwrap_or(0.0);
        if !(1.0..=25.0).contains(&dur) {
            continue;
        }
        let idx = clips.len() + 1;
        let id = format!("clip_{idx:04}");
        let dst = clips_dir.join(format!("{id}.wav"));
        fs::copy(&src_part, &dst).map_err(|e| trf!("ファイルを保存できません: {}", e))?;
        clips.push(TrainClip {
            id,
            wav_path: dst.to_string_lossy().into_owned(),
            duration: dur,
            text: String::new(),
            enabled: false,
            voice_captions: Vec::new(),
            style_captions: Vec::new(),
        });
    }

    if clips.is_empty() {
        let _ = fs::remove_dir_all(&work_dir);
        return Err(t("有効な発話クリップが見つかりませんでした（1～25秒）。").to_string());
    }

    // Optional RE-USE enhancement AFTER VAD slicing so only valid speech clips are processed,
    // using the active runtime (`models::speech_exe`, CUDA0 with MAMBA1 support or Vulkan fallback)
    // and single-pass chunks (`chunk=30s`).
    if cfg.enhance_audio {
        let (_enh_exe, enh_dev) = find_enhance_device(root);
        let enh_batch_size = 32usize;
        let total_clips = clips.len();
        let done_count = AtomicUsize::new(0);

        for (bi, batch) in clips.chunks(enh_batch_size).enumerate() {
            if cancel.load(Ordering::Relaxed) {
                let _ = fs::remove_dir_all(&work_dir);
                return Err(t("中止しました。").to_string());
            }
            let enh_dir = work_dir.join(format!("enh_batch_{bi}"));
            if let Err(e) = fs::create_dir_all(&enh_dir) {
                let _ = fs::remove_dir_all(&work_dir);
                return Err(trf!("保存先を作成できません: {}", e));
            }
            let cur = done_count.load(Ordering::Relaxed).min(total_clips);
            let _ = tx.send(JobMsg::Progress {
                label: format!(
                    "{} [{}]",
                    trf!("ノイズ・残響を除去中… ({}/{})", cur, total_clips),
                    enh_dev
                ),
                fraction: Some(0.50 + (cur as f32 / total_clips.max(1) as f32) * 0.28),
            });

            let mut args = vec![
                "enhance".to_string(),
                enh_model.clone(),
                "-o".to_string(),
                enh_dir.to_string_lossy().into_owned(),
                "--device".to_string(),
                enh_dev.clone(),
                "--chunk-size-in-seconds".to_string(),
                "30".to_string(),
            ];
            for c in batch.iter() {
                args.push(c.wav_path.clone());
            }

            let on_line = |line: &str| {
                if line.contains(" to ") && line.contains("RTFx") {
                    let cur_done = (done_count.fetch_add(1, Ordering::Relaxed) + 1).min(total_clips);
                    let _ = tx.send(JobMsg::Progress {
                        label: format!(
                            "{} [{}]",
                            trf!("ノイズ・残響を除去中… ({}/{})", cur_done, total_clips),
                            enh_dev
                        ),
                        fraction: Some(0.50 + (cur_done as f32 / total_clips.max(1) as f32) * 0.28),
                    });
                }
            };

            if let Err(e) = run_speech_cmd_with_progress(
                root,
                &args,
                t("ノイズ除去に失敗しました"),
                cancel,
                Some(&on_line),
            ) {
                let _ = fs::remove_dir_all(&work_dir);
                return Err(e);
            }

            for c in batch.iter() {
                let orig = Path::new(&c.wav_path);
                let Some(fname) = orig.file_name() else {
                    continue;
                };
                let enhanced = enh_dir.join(fname);
                if !enhanced.is_file() {
                    let _ = fs::remove_dir_all(&work_dir);
                    return Err(format!(
                        "{}: {}",
                        t("ノイズ除去に失敗しました"),
                        enhanced.display()
                    ));
                }
                if orig.is_file() {
                    let _ = fs::remove_file(orig);
                }
                if fs::rename(&enhanced, orig).is_err() {
                    if let Err(e) = fs::copy(&enhanced, orig) {
                        let _ = fs::remove_dir_all(&work_dir);
                        return Err(trf!("ファイルを保存できません: {}", e));
                    }
                    let _ = fs::remove_file(&enhanced);
                }
            }
        }
    }

    // Batch transcribe with ReazonSpeech v2 (16 clips per invocation to stay well under Windows cmd limit).
    let asr_start = if cfg.enhance_audio { 0.78 } else { 0.65 };
    let asr_span = 0.98 - asr_start;
    let chunk_size = 16usize;
    let total_chunks = (clips.len() + chunk_size - 1) / chunk_size;
    for (ci, chunk) in clips.chunks_mut(chunk_size).enumerate() {
        if cancel.load(Ordering::Relaxed) {
            let _ = fs::remove_dir_all(&work_dir);
            return Err(t("中止しました。").to_string());
        }
        let _ = tx.send(JobMsg::Progress {
            label: trf!("文字起こし中（ReazonSpeech v2）… ({}/{})", ci + 1, total_chunks),
            fraction: Some(asr_start + (ci as f32 / total_chunks.max(1) as f32) * asr_span),
        });
        let mut args = vec![
            "asr".to_string(),
            asr_model.clone(),
            "--format".to_string(),
            "json".to_string(),
            "--device".to_string(),
            "auto".to_string(),
        ];
        for c in chunk.iter() {
            args.push(c.wav_path.clone());
        }
        let stdout = match run_speech_cmd(root, &args, t("文字起こし（ASR）に失敗しました"), cancel) {
            Ok(out) => out,
            Err(e) => {
                let _ = fs::remove_dir_all(&work_dir);
                return Err(e);
            }
        };
        for line in stdout.lines() {
            if let Some((file, text)) = parse_asr_json_line(line) {
                let fpath = Path::new(&file);
                if let Some(c) = chunk.iter_mut().find(|c| {
                    let cp = Path::new(&c.wav_path);
                    cp == fpath || cp.file_name() == fpath.file_name()
                }) {
                    c.text = text;
                    c.enabled = !c.text.trim().is_empty();
                }
            }
        }
    }

    let _ = fs::remove_dir_all(&work_dir);
    let dataset = TrainDataset {
        name: speaker_name.to_string(),
        dataset_dir: dataset_dir.to_string_lossy().into_owned(),
        model_id: cfg.model_id.clone(),
        style_caption: cfg.style_caption.clone(),
        clips,
        output_safetensors: None,
    };
    save_dataset(&dataset)?;
    Ok(dataset)
}

fn latent_cache_sig(wav_path: &Path, model_gguf: &Path) -> String {
    let mut h = Sha256::new();
    let wm = fs::metadata(wav_path).ok();
    let mm = fs::metadata(model_gguf).ok();
    let key = format!(
        "{}|{}|{}|{}|{}",
        wav_path.display(),
        wm.as_ref().map(|m| m.len()).unwrap_or(0),
        wm.as_ref()
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_nanos())
            .unwrap_or(0),
        model_gguf.display(),
        mm.as_ref().map(|m| m.len()).unwrap_or(0),
    );
    h.update(key.as_bytes());
    format!("{:x}", h.finalize())
}

/// Spawn Speaker Inversion training via `irodori-trainer.exe` (CUDA/CPU).
pub fn spawn_train_speaker(
    engine: Arc<Mutex<Engine>>,
    root: PathBuf,
    cfg: SpeakerTrainConfig,
    tx: Sender<JobMsg>,
    cancel: Arc<AtomicBool>,
) {
    std::thread::spawn(move || {
        match train_speaker_inner(&engine, &root, cfg, &tx, &cancel) {
            Ok((out_path, reg_voice_id, msg)) => {
                if let Some(ref vid) = reg_voice_id {
                    let _ = tx.send(JobMsg::VoicesChanged {
                        select_voice_id: Some(vid.clone()),
                        clear_clone_input: false,
                    });
                }
                let _ = tx.send(JobMsg::TrainFinished {
                    safetensors_path: out_path,
                    registered_voice_id: reg_voice_id,
                });
                let _ = tx.send(JobMsg::JobDone {
                    message: msg,
                    error: None,
                });
            }
            Err(e) => {
                let _ = tx.send(JobMsg::JobDone {
                    message: String::new(),
                    error: Some(e),
                });
            }
        }
    });
}

fn train_speaker_inner(
    engine: &Arc<Mutex<Engine>>,
    root: &Path,
    mut cfg: SpeakerTrainConfig,
    tx: &Sender<JobMsg>,
    cancel: &AtomicBool,
) -> Result<(PathBuf, Option<String>, String), String> {
    let trainer_exe = find_trainer_exe(root).ok_or_else(|| {
        t("irodori-trainer.exe が見つかりません（アプリと同じフォルダに配置してください）。")
            .to_string()
    })?;

    let enabled_clips: Vec<TrainClip> = cfg
        .dataset
        .clips
        .iter()
        .filter(|c| c.enabled && !c.text.trim().is_empty() && Path::new(&c.wav_path).is_file())
        .cloned()
        .collect();
    if enabled_clips.is_empty() {
        return Err(t("有効かつ文字起こし済みのクリップがありません。").to_string());
    }

    let spec = models::resolve_model(root, &cfg.dataset.model_id)
        .ok_or_else(|| t("使用するモデルを選んでください。").to_string())?;
    let model_gguf = models::resolve_model_file(root, &spec)
        .ok_or_else(|| t("モデルが見つかりません。").to_string())?;
    if !model_gguf.is_file() {
        return Err(trf!("モデルファイルが見つかりません: {}", model_gguf.display()));
    }

    let slug = slugify_name(&cfg.dataset.name);
    let dataset_dir = if cfg.dataset.dataset_dir.trim().is_empty() {
        root.join("training").join(&slug)
    } else {
        PathBuf::from(&cfg.dataset.dataset_dir)
    };
    let latents_dir = dataset_dir.join("latents");
    fs::create_dir_all(&latents_dir).map_err(|e| trf!("保存先を作成できません: {}", e))?;
    cfg.dataset.dataset_dir = dataset_dir.to_string_lossy().into_owned();
    let _ = save_dataset(&cfg.dataset);

    // 1. Pre-encode DACVAE latents on CPU via `speech.exe voice` (cached per clip).
    let mut job_clips: Vec<TrainerClipSpec> = Vec::with_capacity(enabled_clips.len());
    let total_c = enabled_clips.len();
    for (idx, clip) in enabled_clips.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err(t("中止しました。").to_string());
        }
        let wav = Path::new(&clip.wav_path);
        let sig = latent_cache_sig(wav, &model_gguf);
        let latent_gguf = latents_dir.join(format!("{}_{}.gguf", clip.id, &sig[..12]));
        if !latent_gguf.is_file() {
            let _ = tx.send(JobMsg::Progress {
                label: trf!("音声潜在ベクトルを事前変換中… ({}/{})", idx + 1, total_c),
                fraction: Some((idx as f32 / total_c.max(1) as f32) * 0.22),
            });
            engine::build_voice_file(root, &model_gguf, &[wav.to_path_buf()], &latent_gguf, None, false)?;
        }
        job_clips.push(TrainerClipSpec {
            text: clip.text.trim().to_string(),
            latent_gguf: latent_gguf.to_string_lossy().into_owned(),
            voice_captions: Vec::new(),
            style_captions: Vec::new(),
            sample_index: 0,
        });
    }

    // 2. Unload TTS model to free GPU VRAM for irodori-trainer.exe.
    if let Ok(mut guard) = engine.lock() {
        guard.unload();
    }

    let out_safetensors = dataset_dir.join(format!("{slug}.speaker.safetensors"));
    let stop_file = dataset_dir.join("train_job.stop");
    let _ = fs::remove_file(&stop_file);
    let job_json = dataset_dir.join("train_job.json");
    let init_embed = {
        let s = cfg.init_embed.trim();
        if s.is_empty() { None } else { Some(s.to_string()) }
    };
    let job = TrainerJobSpec {
        model_gguf: model_gguf.to_string_lossy().into_owned(),
        output_safetensors: out_safetensors.to_string_lossy().into_owned(),
        init_embed,
        tokens: cfg.tokens.clamp(1, 128),
        steps: cfg.steps.max(1),
        lr: cfg.lr,
        batch_size: cfg.batch_size.clamp(1, 32),
        seed: cfg.seed,
        stop_file: stop_file.to_string_lossy().into_owned(),
        clips: job_clips,
    };
    let json_text = serde_json::to_string_pretty(&job).map_err(|e| e.to_string())?;
    fs::write(&job_json, json_text).map_err(|e| trf!("ファイルを保存できません: {}", e))?;

    let mut cmd = Command::new(&trainer_exe);
    cmd.arg("--job")
        .arg(&job_json)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let mut child = cmd
        .spawn()
        .map_err(|e| trf!("学習プロセスを起動できません: {}", e))?;

    let err_buf = Arc::new(Mutex::new(String::new()));
    if let Some(stderr) = child.stderr.take() {
        let eb = err_buf.clone();
        std::thread::spawn(move || {
            for line in BufReader::new(stderr).lines().flatten() {
                if let Ok(mut g) = eb.lock() {
                    if g.len() < 16_384 {
                        if !g.is_empty() {
                            g.push('\n');
                        }
                        g.push_str(&line);
                    }
                }
            }
        });
    }

    let device_state = Arc::new(Mutex::new(String::new()));
    let stage_state = Arc::new(Mutex::new(String::new()));
    let stopped_saved = Arc::new(AtomicBool::new(false));
    if let Some(stdout) = child.stdout.take() {
        let tx_out = tx.clone();
        let dev_st = device_state.clone();
        let stg_st = stage_state.clone();
        let ss = stopped_saved.clone();
        let total_steps = cfg.steps.max(1);
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines().flatten() {
                if let Some(d) = line.strip_prefix("train-device:") {
                    if let Ok(mut g) = dev_st.lock() {
                        *g = d.trim().to_string();
                    }
                    let _ = tx_out.send(JobMsg::TrainProgress {
                        step: 0,
                        total: total_steps,
                        loss: 0.0,
                        avg_loss: 0.0,
                        sps: 0.0,
                        device: d.trim().to_string(),
                        stage: stg_st.lock().map(|s| s.clone()).unwrap_or_default(),
                    });
                } else if let Some(s) = line.strip_prefix("train-stage:") {
                    if let Ok(mut g) = stg_st.lock() {
                        *g = s.trim().to_string();
                    }
                    let _ = tx_out.send(JobMsg::Progress {
                        label: s.trim().to_string(),
                        fraction: Some(0.24),
                    });
                    let _ = tx_out.send(JobMsg::TrainProgress {
                        step: 0,
                        total: total_steps,
                        loss: 0.0,
                        avg_loss: 0.0,
                        sps: 0.0,
                        device: dev_st.lock().map(|d| d.clone()).unwrap_or_default(),
                        stage: s.trim().to_string(),
                    });
                } else if let Some(rest) = line.strip_prefix("train-step:") {
                    let mut step = 0usize;
                    let mut total = total_steps;
                    let mut loss = 0.0f32;
                    let mut avg_loss = 0.0f32;
                    let mut sps = 0.0f32;
                    for tok in rest.split_whitespace() {
                        if let Some((a, b)) = tok.split_once('/') {
                            step = a.parse().unwrap_or(0);
                            total = b.parse().unwrap_or(total_steps);
                        } else if let Some(v) = tok.strip_prefix("loss:") {
                            loss = v.parse().unwrap_or(0.0);
                        } else if let Some(v) = tok.strip_prefix("avg_loss:") {
                            avg_loss = v.parse().unwrap_or(0.0);
                        } else if let Some(v) = tok.strip_prefix("sps:") {
                            sps = v.parse().unwrap_or(0.0);
                        }
                    }
                    let frac = 0.25 + (step as f32 / total.max(1) as f32) * 0.72;
                    let dev = dev_st.lock().map(|d| d.clone()).unwrap_or_default();
                    let _ = tx_out.send(JobMsg::Progress {
                        label: format!("Step {step}/{total}  loss={loss:.4}  avg={avg_loss:.4}  {sps:.2} it/s"),
                        fraction: Some(frac.clamp(0.0, 0.98)),
                    });
                    let _ = tx_out.send(JobMsg::TrainProgress {
                        step,
                        total,
                        loss,
                        avg_loss,
                        sps,
                        device: dev,
                        stage: String::new(),
                    });
                } else if line.trim() == "train-stopped:saved" {
                    ss.store(true, Ordering::Relaxed);
                }
            }
        });
    }

    let mut stop_sent_at: Option<Instant> = None;
    let status = loop {
        if cancel.load(Ordering::Relaxed) {
            if stop_sent_at.is_none() {
                let _ = fs::write(&stop_file, b"stop");
                stop_sent_at = Some(Instant::now());
            } else if stop_sent_at.unwrap().elapsed() > Duration::from_secs(15) {
                let _ = child.kill();
                let _ = child.wait();
                let _ = fs::remove_file(&stop_file);
                return Err(t("中止しました。").to_string());
            }
        }
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => std::thread::sleep(Duration::from_millis(120)),
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = fs::remove_file(&stop_file);
                return Err(trf!("学習プロセスの監視に失敗しました: {}", e));
            }
        }
    };
    let _ = fs::remove_file(&stop_file);
    std::thread::sleep(Duration::from_millis(60));

    if !status.success() {
        let stderr_txt = err_buf.lock().map(|s| s.clone()).unwrap_or_default();
        let detail = stderr_txt
            .lines()
            .find(|l| l.starts_with("error: "))
            .map(|l| l["error: ".len()..].to_string())
            .unwrap_or_else(|| stderr_txt.trim().to_string());
        return Err(trf!("Speaker Inversion 学習に失敗しました: {}", detail));
    }
    if !out_safetensors.is_file() {
        return Err(t("学習結果ファイル（.speaker.safetensors）が見つかりません。").to_string());
    }

    cfg.dataset.output_safetensors = Some(out_safetensors.to_string_lossy().into_owned());
    let _ = save_dataset(&cfg.dataset);

    let mut reg_voice_id = None;
    if cfg.auto_register {
        let _ = tx.send(JobMsg::Progress {
            label: t("学習した埋め込みを話者として登録中…").to_string(),
            fraction: Some(0.98),
        });
        let mut voices = store::load_voices(root);
        let voice = engine::register_voice_from_sources_with_cap(
            root,
            &mut voices,
            &cfg.dataset.name,
            &cfg.dataset.model_id,
            &cfg.dataset.style_caption,
            std::slice::from_ref(&out_safetensors),
            false,
            None,
            false,
            None,
            None,
            None,
        )?;
        reg_voice_id = Some(voice.id);
    }

    let msg = if stopped_saved.load(Ordering::Relaxed) {
        trf!("学習を途中保存しました: {}", out_safetensors.display())
    } else if reg_voice_id.is_some() {
        trf!("Speaker Inversion 学習と自動話者登録が完了しました: {}", out_safetensors.display())
    } else {
        trf!("Speaker Inversion 学習が完了しました: {}", out_safetensors.display())
    };
    Ok((out_safetensors, reg_voice_id, msg))
}

// ----------------------------------------------------------------------------------
// LoRA fine-tuning (merged GGUF output + PEFT adapter)
// ----------------------------------------------------------------------------------

/// LoRA fine-tuning configuration from the LoRA tab.
#[derive(Debug, Clone)]
pub struct LoraTrainConfig {
    pub dataset: TrainDataset,
    pub model_id: String,
    pub output_name: String,
    pub preset: String,
    pub r: usize,
    pub alpha: f64,
    pub steps: usize,
    pub lr: f64,
    pub batch_size: usize,
    pub grad_accum: usize,
    pub train_duration: bool,
    pub warmup_steps: usize,
    pub stable_steps: usize,
    pub min_lr_scale: f64,
    pub seed: u64,
    pub valid_ratio: f64,
    pub valid_every: usize,
}

#[derive(Default)]
struct LoraProgressState {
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
}

impl LoraProgressState {
    fn to_msg(&self) -> JobMsg {
        JobMsg::LoraProgress {
            step: self.step,
            total: self.total,
            rf: self.rf,
            rf_avg: self.rf_avg,
            dur_huber: self.dur_huber,
            dur_mae: self.dur_mae,
            val: self.val,
            best: self.best,
            best_step: self.best_step,
            sps: self.sps,
            device: self.device.clone(),
            stage: self.stage.clone(),
        }
    }
}

fn parse_kv(rest: &str) -> Vec<(String, String)> {
    rest.split_whitespace()
        .filter_map(|tok| tok.split_once('=').map(|(a, b)| (a.to_string(), b.to_string())))
        .collect()
}

/// Spawn LoRA fine-tuning via `irodori-trainer.exe` (merged GGUF -> `models/lora/`).
pub fn spawn_train_lora(
    engine: Arc<Mutex<Engine>>,
    root: PathBuf,
    cfg: LoraTrainConfig,
    tx: Sender<JobMsg>,
    cancel: Arc<AtomicBool>,
) {
    std::thread::spawn(move || match train_lora_inner(&engine, &root, cfg, &tx, &cancel) {
        Ok((gguf, adapter, msg)) => {
            let _ = tx.send(JobMsg::LoraFinished {
                gguf_path: gguf,
                adapter_dir: adapter,
            });
            let _ = tx.send(JobMsg::JobDone {
                message: msg,
                error: None,
            });
        }
        Err(e) => {
            let _ = tx.send(JobMsg::JobDone {
                message: String::new(),
                error: Some(e),
            });
        }
    });
}

fn train_lora_inner(
    engine: &Arc<Mutex<Engine>>,
    root: &Path,
    cfg: LoraTrainConfig,
    tx: &Sender<JobMsg>,
    cancel: &AtomicBool,
) -> Result<(PathBuf, PathBuf, String), String> {
    let trainer_exe = find_trainer_exe(root).ok_or_else(|| {
        t("irodori-trainer.exe が見つかりません（アプリと同じフォルダに配置してください）。").to_string()
    })?;
    const LORA_PRESETS: [&str; 11] = ["speaker_attn_mlp", "diffusion_attn", "diffusion_attn_mlp", "all_attn", "diffusion_full", "adaln", "conditioning", "all_attn_mlp", "all_linear", "pretrained_backbone_attn", "pretrained_backbone_attn_mlp"];
    if !LORA_PRESETS.contains(&cfg.preset.as_str()) {
        return Err(format!("Unknown LoRA preset: {}", cfg.preset));
    }
    let enabled_clips: Vec<TrainClip> = cfg
        .dataset
        .clips
        .iter()
        .filter(|c| c.enabled && !c.text.trim().is_empty() && Path::new(&c.wav_path).is_file())
        .cloned()
        .collect();
    if enabled_clips.len() < 2 {
        return Err(t("LoRA 学習には有効なクリップが 2 件以上必要です。").to_string());
    }
    let spec = models::resolve_model(root, &cfg.model_id)
        .ok_or_else(|| t("使用するモデルを選んでください。").to_string())?;
    let model_gguf = models::resolve_model_file(root, &spec)
        .ok_or_else(|| t("モデルが見つかりません。").to_string())?;
    if !model_gguf.is_file() {
        return Err(trf!("モデルファイルが見つかりません: {}", model_gguf.display()));
    }

    let slug = slugify_name(&cfg.dataset.name);
    let dataset_dir = if cfg.dataset.dataset_dir.trim().is_empty() {
        root.join("training").join(&slug)
    } else {
        PathBuf::from(&cfg.dataset.dataset_dir)
    };
    let latents_dir = dataset_dir.join("latents");
    fs::create_dir_all(&latents_dir).map_err(|e| trf!("保存先を作成できません: {}", e))?;

    // 1. Pre-encode DACVAE latents (cached per clip, same as Speaker Inversion).
    let mut job_clips: Vec<TrainerClipSpec> = Vec::with_capacity(enabled_clips.len());
    let total_c = enabled_clips.len();
    for (idx, clip) in enabled_clips.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err(t("中止しました。").to_string());
        }
        let wav = Path::new(&clip.wav_path);
        let sig = latent_cache_sig(wav, &model_gguf);
        let latent_gguf = latents_dir.join(format!("{}_{}.gguf", clip.id, &sig[..12]));
        if !latent_gguf.is_file() {
            let _ = tx.send(JobMsg::Progress {
                label: trf!("音声潜在ベクトルを事前変換中… ({}/{})", idx + 1, total_c),
                fraction: Some((idx as f32 / total_c.max(1) as f32) * 0.15),
            });
            engine::build_voice_file(root, &model_gguf, &[wav.to_path_buf()], &latent_gguf, None, false)?;
        }
        let legacy_style = cfg.dataset.style_caption.trim();
        let style_captions: Vec<String> = if !clip.style_captions.is_empty() {
            clip.style_captions.clone()
        } else if !legacy_style.is_empty() {
            vec![legacy_style.to_string()]
        } else {
            Vec::new()
        };
        let orig_sample_index = cfg
            .dataset
            .clips
            .iter()
            .position(|orig| orig.id == clip.id)
            .unwrap_or(idx);
        job_clips.push(TrainerClipSpec {
            text: clip.text.trim().to_string(),
            latent_gguf: latent_gguf.to_string_lossy().into_owned(),
            sample_index: orig_sample_index,
            voice_captions: clip
                .voice_captions
                .iter()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect(),
            style_captions,
        });
    }

    // 2. Unload TTS model to free VRAM for the trainer.
    if let Ok(mut guard) = engine.lock() {
        guard.unload();
    }

    let out_dir = root.join("models").join("lora");
    fs::create_dir_all(&out_dir).map_err(|e| trf!("保存先を作成できません: {}", e))?;
    let out_stem = {
        let raw = cfg.output_name.trim();
        let base = if raw.is_empty() { slug.clone() } else { slugify_name(raw) };
        if base.is_empty() { format!("{slug}_lora") } else { base }
    };
    let out_gguf = out_dir.join(format!("{out_stem}_lora.gguf"));
    let adapter_dir = dataset_dir.join("lora_adapter");
    let stop_file = dataset_dir.join("lora_job.stop");
    let _ = fs::remove_file(&stop_file);
    let job_json = dataset_dir.join("lora_job.json");

    let job = serde_json::json!({
        "mode": "lora",
        "model_gguf": model_gguf.to_string_lossy(),
        "output_safetensors": "",
        "output_gguf": out_gguf.to_string_lossy(),
        "adapter_dir": adapter_dir.to_string_lossy(),
        "checkpoint_dir": dataset_dir.join("lora_run").to_string_lossy(),
        "optimizer": "adamw",
        "pretrained_text_encoder_optimizer": "adamw",
        "lora_dropout": 0.0,
        "lora_bias": "none",
        "save_every": 1000,
        "checkpoint_best_n": 5,
        "length_repeat": [[750, 4]],
        "voice_probability_with_reference": 0.25,
        "length_bucket_window_batches": 64,
        "length_bucket_enabled": true,
        "gradient_checkpointing": false,
        "lora_preset": cfg.preset,
        "lora_r": cfg.r.clamp(1, 256),
        "lora_alpha": cfg.alpha,
        "steps": cfg.steps.max(1),
        "lr": cfg.lr,
        "batch_size": cfg.batch_size.clamp(1, 16),
        "grad_accum": cfg.grad_accum.clamp(1, 64),
        "train_duration": cfg.train_duration,
        "warmup_steps": cfg.warmup_steps,
        "stable_steps": cfg.stable_steps,
        "min_lr_scale": cfg.min_lr_scale,
        "seed": cfg.seed,
        "valid_ratio": cfg.valid_ratio,
        "valid_every": cfg.valid_every.max(1),
        "weight_decay": 0.01,
        "duration_loss_weight": 1.0,
        "duration_huber_delta": 0.1,
        "text_condition_dropout": 0.1,
        "tag_dropout": 0.1,
        "speaker_condition_dropout": 0.1,
        "voice_condition_dropout": 0.1,
        "style_condition_dropout": 0.1,
        "style_condition_dropout_tagged": 0.3,
        "duration_speaker_dropout": 0.1,
        "duration_voice_dropout": 0.1,
        "duration_style_dropout": 0.1,
        "max_clip_frames": 1500,
        "max_prefix_frames": 1500,
        "pretrained_text_encoder_lr": 1e-5,
        "duration_dropout": 0.1,
        "full_probability": 0.9,
        "start_probability": 0.1,
        "target_max_probability": 0.5,
        "prefix_max_probability": 0.5,
        "ref_min_frames": 25,
        "ref_max_frames": 3000,
        "stop_file": stop_file.to_string_lossy(),
        "clips": job_clips,
    });
    let json_text = serde_json::to_string_pretty(&job).map_err(|e| e.to_string())?;
    fs::write(&job_json, json_text).map_err(|e| trf!("ファイルを保存できません: {}", e))?;

    let mut cmd = Command::new(&trainer_exe);
    cmd.arg("--job")
        .arg(&job_json)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);
    let mut child = cmd
        .spawn()
        .map_err(|e| trf!("学習プロセスを起動できません: {}", e))?;

    let err_buf = Arc::new(Mutex::new(String::new()));
    if let Some(stderr) = child.stderr.take() {
        let eb = err_buf.clone();
        std::thread::spawn(move || {
            for line in BufReader::new(stderr).lines().flatten() {
                if let Ok(mut g) = eb.lock() {
                    if g.len() < 16_384 {
                        if !g.is_empty() {
                            g.push('\n');
                        }
                        g.push_str(&line);
                    }
                }
            }
        });
    }

    let state = Arc::new(Mutex::new(LoraProgressState {
        total: cfg.steps.max(1),
        ..Default::default()
    }));
    if let Some(stdout) = child.stdout.take() {
        let tx_out = tx.clone();
        let st = state.clone();
        let total_steps = cfg.steps.max(1);
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines().flatten() {
                if let Some(d) = line.strip_prefix("train-device:") {
                    if let Ok(mut g) = st.lock() {
                        g.device = d.trim().to_string();
                        let _ = tx_out.send(g.to_msg());
                    }
                } else if let Some(s) = line.strip_prefix("train-stage:") {
                    if let Ok(mut g) = st.lock() {
                        g.stage = s.trim().to_string();
                        let _ = tx_out.send(g.to_msg());
                    }
                    let _ = tx_out.send(JobMsg::Progress {
                        label: s.trim().to_string(),
                        fraction: Some(0.18),
                    });
                } else if let Some(rest) = line.strip_prefix("train-lora-step:") {
                    let kv = parse_kv(rest);
                    if let Ok(mut g) = st.lock() {
                        g.stage = String::new();
                        for (k, v) in &kv {
                            match k.as_str() {
                                "step" => {
                                    if let Some((a, b)) = v.split_once('/') {
                                        g.step = a.parse().unwrap_or(g.step);
                                        g.total = b.parse().unwrap_or(total_steps);
                                    }
                                }
                                "rf" => g.rf = v.parse().unwrap_or(g.rf),
                                "rf_avg" => g.rf_avg = v.parse().unwrap_or(g.rf_avg),
                                "dur_huber" => g.dur_huber = v.parse().unwrap_or(g.dur_huber),
                                "sps" => g.sps = v.parse().unwrap_or(g.sps),
                                _ => {}
                            }
                        }
                        let frac = 0.2 + 0.75 * (g.step as f32 / g.total.max(1) as f32);
                        let _ = tx_out.send(JobMsg::Progress {
                            label: format!("LoRA Step {}/{}  rf={:.4}", g.step, g.total, g.rf_avg),
                            fraction: Some(frac.clamp(0.0, 0.98)),
                        });
                        let _ = tx_out.send(g.to_msg());
                    }
                } else if let Some(rest) = line.strip_prefix("train-lora-probe:") {
                    let kv = parse_kv(rest);
                    if let Ok(mut g) = st.lock() {
                        for (k, v) in &kv {
                            match k.as_str() {
                                "dur_mae" => g.dur_mae = v.parse().unwrap_or(g.dur_mae),
                                "val" => g.val = v.parse().unwrap_or(g.val),
                                "best" => g.best = v.parse().unwrap_or(g.best),
                                "best_step" => g.best_step = v.parse().unwrap_or(g.best_step),
                                _ => {}
                            }
                        }
                        let _ = tx_out.send(g.to_msg());
                    }
                }
            }
        });
    }

    let mut stop_sent_at: Option<Instant> = None;
    let status = loop {
        if cancel.load(Ordering::Relaxed) {
            if stop_sent_at.is_none() {
                let _ = fs::write(&stop_file, b"stop");
                stop_sent_at = Some(Instant::now());
            } else if stop_sent_at.unwrap().elapsed() > Duration::from_secs(15) {
                let _ = child.kill();
                let _ = child.wait();
                let _ = fs::remove_file(&stop_file);
                return Err(t("中止しました。").to_string());
            }
        }
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => std::thread::sleep(Duration::from_millis(120)),
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = fs::remove_file(&stop_file);
                return Err(trf!("学習プロセスの監視に失敗しました: {}", e));
            }
        }
    };
    let _ = fs::remove_file(&stop_file);
    std::thread::sleep(Duration::from_millis(60));

    if !status.success() {
        let stderr_txt = err_buf.lock().map(|s| s.clone()).unwrap_or_default();
        let detail = stderr_txt
            .lines()
            .find(|l| l.starts_with("error: "))
            .map(|l| l["error: ".len()..].to_string())
            .unwrap_or_else(|| stderr_txt.trim().to_string());
        return Err(trf!("LoRA 学習に失敗しました: {}", detail));
    }
    if !out_gguf.is_file() {
        return Err(t("マージ済み GGUF 出力が見つかりません。").to_string());
    }
    let message = trf!("LoRA 学習が完了しました（マージ済み GGUF: {}）", out_gguf.display());
    Ok((out_gguf, adapter_dir, message))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slugify_handles_japanese_and_symbols() {
        assert_eq!(slugify_name("話者A v2"), "話者A_v2");
        assert_eq!(slugify_name("  Alice / Bob!  "), "Alice_Bob");
        assert!(slugify_name("!!!").starts_with("spk_"));
    }

    #[test]
    fn parse_asr_json_line_extracts_file_and_text() {
        let line = r#"{"file":"clips/clip_0001.wav","text":" こんにちは。 ","stop":"eos"}"#;
        let parsed = parse_asr_json_line(line).unwrap();
        assert_eq!(parsed.0, "clips/clip_0001.wav");
        assert_eq!(parsed.1, "こんにちは。");
        assert!(parse_asr_json_line("not json").is_none());
    }

    #[test]
    fn dataset_save_and_load_roundtrip() {
        let dir = std::env::temp_dir().join(format!("irodori_train_ds_{}", store::uid()));
        let ds = TrainDataset {
            name: "テスト話者".to_string(),
            dataset_dir: dir.to_string_lossy().into_owned(),
            model_id: "irodori-tts-v5:f16".to_string(),
            style_caption: "落ち着いた声".to_string(),
            clips: vec![TrainClip {
                id: "clip_0001".to_string(),
                wav_path: dir.join("clips/clip_0001.wav").to_string_lossy().into_owned(),
                duration: 4.2,
                text: "テスト発話です。".to_string(),
                enabled: true,
                voice_captions: Vec::new(),
                style_captions: Vec::new(),
            }],
            output_safetensors: None,
        };
        let p = save_dataset(&ds).unwrap();
        let loaded = load_dataset(&p).unwrap();
        assert_eq!(loaded.name, ds.name);
        assert_eq!(loaded.clips.len(), 1);
        assert_eq!(loaded.clips[0].text, "テスト発話です。");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn find_enhance_speech_exe_uses_active_runtime() {
        let dir = std::env::temp_dir().join(format!("irodori_enh_exe_{}", store::uid()));
        let vk_dir = dir.join("runtime").join("speech");
        let cuda_dir = dir.join("runtime").join("speech-cuda");
        fs::create_dir_all(&vk_dir).unwrap();
        fs::create_dir_all(&cuda_dir).unwrap();
        let vk_exe = vk_dir.join("speech.exe");
        let cuda_exe = cuda_dir.join("speech.exe");
        fs::write(&vk_exe, b"vk").unwrap();
        fs::write(&cuda_exe, b"cuda").unwrap();

        assert_eq!(find_enhance_speech_exe(&dir), models::speech_exe(&dir));
        assert_eq!(find_asr_speech_exe(&dir), cuda_exe);
        let _ = fs::remove_dir_all(&dir);
    }
}
