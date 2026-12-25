//! Local data model of Irodori-Rust: workspace paths, settings, voices, projects
//! (script cards), reading dictionary, text splitting and export naming.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::i18n::t;
use crate::models::{normalize_model_id, ModelSpec};
use crate::trf;

pub const MAX_SEED: i64 = (1i64 << 53) - 1;
pub const REGISTRATION_SAMPLE_TEXT: &str = "おはようございます。今日は空が晴れて気持ちのよい朝ですね。窓を開けると涼しい風が入ってきました。温かいお茶を飲んでゆっくり出かける準備をしましょう。";
/// Longest one-pass audio length of Irodori v5 (`irodori-tts.length.max_seconds`); used only
/// as a fallback before the model's GGUF limits can be read.
pub const MODEL_MAX_SECONDS: f64 = 60.0;

static UID_COUNTER: AtomicU64 = AtomicU64::new(0);

/// 32-char hex id, unique enough for local files.
pub fn uid() -> String {
    let n = UID_COUNTER.fetch_add(1, Ordering::Relaxed);
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let mut h = Sha256::new();
    h.update(format!("{}-{}-{}", std::process::id(), now, n).as_bytes());
    let digest = format!("{:x}", h.finalize());
    digest[..32].to_string()
}

pub fn now_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Current local date as YYYYMMDD (UTC-based civil conversion).
pub fn today_yyyymmdd() -> String {
    let secs = now_seconds() as i64;
    let days = secs.div_euclid(86400);
    let (y, m, d) = civil_from_days(days);
    format!("{y:04}{m:02}{d:02}")
}

fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// Resolve the application root (the folder containing runtime/speech and models).
pub fn workspace_root() -> PathBuf {
    if let Ok(value) = std::env::var("IRODORI_ROOT") {
        if !value.trim().is_empty() {
            return PathBuf::from(value);
        }
    }
    let has_speech = |dir: &Path| dir.join("runtime/speech/speech.dll").is_file();
    if let Ok(exe) = std::env::current_exe() {
        let mut dir = exe.parent().map(|p| p.to_path_buf());
        for _ in 0..5 {
            let Some(d) = dir else { break };
            if has_speech(&d) {
                return d;
            }
            dir = d.parent().map(|p| p.to_path_buf());
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        let mut dir = Some(cwd);
        for _ in 0..5 {
            let Some(d) = dir else { break };
            if has_speech(&d) {
                return d;
            }
            dir = d.parent().map(|p| p.to_path_buf());
        }
    }
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()))
        .unwrap_or_else(|| PathBuf::from("."))
}

/// Candidate directories that may hold the CUDA runtime DLLs (cudart / cuBLAS) needed by
/// `runtime/speech-cuda/ggml-cuda.dll`. Built only from environment variables and the standard
/// NVIDIA toolkit layout, never from a machine-specific absolute path.
fn cuda_runtime_dll_dirs(extra_dir: &Path) -> Vec<PathBuf> {
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Some(cuda_path) = std::env::var_os("CUDA_PATH") {
        let p = PathBuf::from(cuda_path);
        if !p.as_os_str().is_empty() {
            roots.push(p);
        }
    }
    for var in ["ProgramFiles", "ProgramW6432", "ProgramFiles(x86)"] {
        if let Some(pf) = std::env::var_os(var) {
            let toolkit = PathBuf::from(pf)
                .join("NVIDIA GPU Computing Toolkit")
                .join("CUDA");
            if let Ok(entries) = fs::read_dir(&toolkit) {
                let mut versions: Vec<PathBuf> = entries
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| p.is_dir())
                    .collect();
                versions.sort();
                versions.reverse();
                roots.extend(versions);
            }
        }
    }
    let mut out: Vec<PathBuf> = Vec::new();
    let mut push_if_cuda = |dir: PathBuf| {
        let has_cuda_dll = fs::read_dir(&dir)
            .map(|rd| {
                rd.flatten().any(|e| {
                    let name = e.file_name().to_string_lossy().to_ascii_lowercase();
                    name.starts_with("cudart64_") || name.starts_with("cublas64_")
                })
            })
            .unwrap_or(false);
        if has_cuda_dll && !out.contains(&dir) {
            out.push(dir);
        }
    };
    push_if_cuda(extra_dir.to_path_buf());
    for root in roots {
        push_if_cuda(root.join("bin").join("x64"));
        push_if_cuda(root.join("bin"));
    }
    out
}

fn prepend_path_dirs(dirs: &[PathBuf]) {
    if dirs.is_empty() {
        return;
    }
    let current = std::env::var_os("PATH").unwrap_or_default();
    let mut parts: Vec<OsString> = Vec::new();
    for dir in dirs {
        parts.push(dir.as_os_str().to_os_string());
    }
    for part in std::env::split_paths(&current) {
        if !dirs.iter().any(|d| d == &part) {
            parts.push(part.into_os_string());
        }
    }
    if let Ok(joined) = std::env::join_paths(parts) {
        std::env::set_var("PATH", joined);
    }
}

fn probe_speech_devices(dir: &Path) -> Option<String> {
    use std::io::Read;
    use std::process::{Command, Stdio};
    let exe = dir.join("speech.exe");
    let mut cmd = Command::new(&exe);
    cmd.arg("devices")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let mut child = cmd.spawn().ok()?;
    let started = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                if !status.success() {
                    return None;
                }
                break;
            }
            Ok(None) => {
                if started.elapsed() > Duration::from_secs(8) {
                    let _ = child.kill();
                    let _ = child.wait();
                    return None;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            Err(_) => return None,
        }
    }
    let mut out = String::new();
    if let Some(mut stdout) = child.stdout.take() {
        let _ = stdout.read_to_string(&mut out);
    }
    Some(out)
}

/// True when `runtime/speech-cuda` is present and its CUDA backend enumerates a CUDA device.
/// AMD/Intel machines keep using the existing Vulkan/CPU runtime at `runtime/speech`.
fn cuda_speech_runtime_ready(cuda_dir: &Path) -> bool {
    for name in ["speech.exe", "speech.dll", "ggml.dll", "ggml-base.dll", "ggml-cuda.dll"] {
        if !cuda_dir.join(name).is_file() {
            return false;
        }
    }
    static READY: OnceLock<bool> = OnceLock::new();
    *READY.get_or_init(|| {
        let dirs = cuda_runtime_dll_dirs(cuda_dir);
        prepend_path_dirs(&dirs);
        // BF16 tensor-core compute type is the fastest cuBLAS path measured for Irodori-TTS v5 F16 on Blackwell.
        if std::env::var_os("GGML_CUDA_CUBLAS_COMPUTE_TYPE").is_none() {
            std::env::set_var("GGML_CUDA_CUBLAS_COMPUTE_TYPE", "bf16");
        }
        match probe_speech_devices(cuda_dir) {
            Some(text) => text.to_ascii_lowercase().contains("cuda"),
            None => false,
        }
    })
}

pub fn speech_dir(root: &Path) -> PathBuf {
    if let Ok(dir) = std::env::var("IRODORI_SPEECH_DIR") {
        let p = PathBuf::from(dir);
        if !p.as_os_str().is_empty() {
            return p;
        }
    }
    let cuda_dir = root.join("runtime/speech-cuda");
    if cuda_speech_runtime_ready(&cuda_dir) {
        return cuda_dir;
    }
    root.join("runtime/speech")
}

pub fn ensure_workspace(root: &Path) -> Result<(), String> {
    for sub in [
        "cache/logs",
        "config",
        "models",
        "voices",
        "projects",
        "outputs/internal",
        "outputs/exports",
        "temp",
    ] {
        fs::create_dir_all(root.join(sub)).map_err(|e| trf!("フォルダを作成できません ({}): {}", sub, e))?;
    }
    Ok(())
}

pub fn atomic_write_json<T: Serialize>(path: &Path, value: &T) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| trf!("フォルダを作成できません: {}", e))?;
    }
    let tmp = path.with_file_name(format!(
        "{}.{}.tmp",
        path.file_name().and_then(|n| n.to_str()).unwrap_or("data"),
        uid()
    ));
    let text = serde_json::to_string_pretty(value).map_err(|e| trf!("JSON 変換エラー: {}", e))?;
    let result = fs::write(&tmp, text).and_then(|_| fs::rename(&tmp, path));
    if let Err(e) = result {
        let _ = fs::remove_file(&tmp);
        return Err(trf!("保存できません {}: {}", path.display(), e));
    }
    Ok(())
}

pub fn read_json_or<T: DeserializeOwned>(path: &Path, default: T) -> T {
    match fs::read(path) {
        Ok(bytes) => serde_json::from_slice(&bytes).unwrap_or(default),
        Err(_) => default,
    }
}

// --------------------------------------------------------------------------- settings

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub schema: u32,
    pub device: String,
    pub codec_decoder: String,
    pub theme: String,
    pub language: String,
    pub ui_scale: f32,
    pub show_startup_guide: bool,
    pub auto_browser: bool,
    pub restore_input: bool,
    pub inherit: bool,
    pub auto_export: bool,
    pub custom_output: bool,
    pub output_dir: String,
    pub custom_pattern: bool,
    pub pattern: String,
    pub txt: bool,
    pub bundle_gap_seconds: f32,
    /// Silence inserted between chunks during long-text splitting (0.0 = direct join, 0.3 = official).
    pub chunk_pause_seconds: f32,
    /// Per-line long-text split/generate/join is enabled for generation.
    pub long_split_enabled: bool,
    pub last_project: String,
    pub http_api_enabled: bool,
    pub http_api_port: u16,
    pub output_format: String,
    pub mp3_mode: String,
    pub mp3_bitrate_kbps: u32,
    pub mp3_vbr_quality: u8,
    pub mp3_sample_rate: u32,
    pub mp3_channels: u32,
    pub mp3_bit_reservoir: bool,
    pub mp3_joint_stereo: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            schema: 2,
            device: "auto".to_string(),
            codec_decoder: "original".to_string(),
            theme: "light".to_string(),
            language: "Japanese".to_string(),
            ui_scale: 1.25,
            show_startup_guide: true,
            auto_browser: true,
            restore_input: false,
            inherit: true,
            auto_export: true,
            custom_output: false,
            output_dir: String::new(),
            custom_pattern: false,
            pattern: "$連番$_$話者名$_$日付$".to_string(),
            txt: false,
            bundle_gap_seconds: 0.0,
            chunk_pause_seconds: 0.0,
            long_split_enabled: true,
            last_project: String::new(),
            http_api_enabled: false,
            http_api_port: 9880,
            output_format: "wav".to_string(),
            mp3_mode: "vbr".to_string(),
            mp3_bitrate_kbps: 192,
            mp3_vbr_quality: 0,
            mp3_sample_rate: 0,
            mp3_channels: 1,
            mp3_bit_reservoir: true,
            mp3_joint_stereo: true,
        }
    }
}

impl Settings {
    pub fn load(root: &Path) -> Self {
        let mut settings: Settings = read_json_or(&root.join("config/settings.json"), Settings::default());
        settings.schema = 2;
        if !is_valid_device_setting(&settings.device) {
            settings.device = "auto".to_string();
        }
        if !matches!(settings.codec_decoder.as_str(), "original" | "w768-48k" | "w384-48k") {
            settings.codec_decoder = "original".to_string();
        }
        if !matches!(settings.theme.as_str(), "light" | "dark" | "system") {
            settings.theme = "light".to_string();
        }
        if !crate::i18n::is_valid_language(&settings.language) {
            settings.language = "Japanese".to_string();
        }
        if !settings.ui_scale.is_finite() || !(0.8..=1.6).contains(&settings.ui_scale) {
            settings.ui_scale = 1.25;
        }
        if !settings.bundle_gap_seconds.is_finite() || !(0.0..=5.0).contains(&settings.bundle_gap_seconds) {
            settings.bundle_gap_seconds = 0.0;
        }
        if !settings.chunk_pause_seconds.is_finite() || !(0.0..=2.0).contains(&settings.chunk_pause_seconds) {
            settings.chunk_pause_seconds = 0.0;
        }
        if settings.http_api_port == 0 {
            settings.http_api_port = 9880;
        }
        settings.sanitize_mp3_and_format();
        settings
    }

    pub fn sanitize_mp3_and_format(&mut self) {
        self.output_format = self.output_format.trim().to_ascii_lowercase();
        if !matches!(self.output_format.as_str(), "wav" | "mp3") {
            self.output_format = "wav".to_string();
        }
        self.mp3_mode = self.mp3_mode.trim().to_ascii_lowercase();
        if !matches!(self.mp3_mode.as_str(), "vbr" | "cbr" | "abr") {
            self.mp3_mode = "vbr".to_string();
        }
        if !(8..=320).contains(&self.mp3_bitrate_kbps) {
            self.mp3_bitrate_kbps = 192;
        }
        if self.mp3_vbr_quality > 9 {
            self.mp3_vbr_quality = 0;
        }
        if self.mp3_sample_rate != 0 && !crate::audio::MP3_SAMPLE_RATES.contains(&self.mp3_sample_rate) {
            self.mp3_sample_rate = 0;
        }
        if !matches!(self.mp3_channels, 1 | 2) {
            self.mp3_channels = 1;
        }
    }

    pub fn save(&self, root: &Path) -> Result<(), String> {
        atomic_write_json(&root.join("config/settings.json"), self)
    }

    pub fn export_folder(&self, root: &Path) -> PathBuf {
        if self.custom_output && !self.output_dir.trim().is_empty() {
            PathBuf::from(self.output_dir.trim())
        } else {
            root.join("outputs/exports")
        }
    }
}

pub fn is_valid_device_setting(value: &str) -> bool {
    let s = value.trim();
    if matches!(s, "auto" | "gpu" | "cpu") {
        return true;
    }
    !s.is_empty()
        && s.len() <= 64
        && s.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | ':' | '-'))
}

// ------------------------------------------------------------------------ generation

fn default_t_schedule_mode() -> String {
    "linear".to_string()
}

fn default_one_i64() -> i64 {
    1
}

fn default_speaker_uncond_mode() -> String {
    "mask".to_string()
}

fn default_true() -> bool {
    true
}

fn default_tail_window_size() -> i64 {
    20
}

fn default_tail_std_threshold() -> f64 {
    0.05
}

fn default_tail_mean_threshold() -> f64 {
    0.1
}

fn default_speaker_mode() -> String {
    "voice".to_string()
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Generation {
    pub steps: Option<i64>,
    pub duration_scale: f64,
    pub seed: Option<i64>,
    #[serde(default = "default_one_i64")]
    pub num_candidates: i64,
    pub cfg_scale_text: f64,
    pub cfg_scale_speaker: f64,
    pub cfg_scale_voice: f64,
    pub cfg_scale_style: f64,
    pub cfg_scale_tag: f64,
    pub cfg_guidance_mode: String,
    pub cfg_min_t: f64,
    pub cfg_max_t: f64,
    pub cfg_min_t_voice: f64,
    pub cfg_min_t_style: f64,
    pub cfg_min_t_tag: f64,
    #[serde(default = "default_t_schedule_mode")]
    pub t_schedule_mode: String,
    pub sway_coeff: f64,
    pub seconds: Option<f64>,
    #[serde(default)]
    pub max_seconds: Option<f64>,
    #[serde(default = "default_true")]
    pub split_long_text: bool,
    #[serde(default)]
    pub max_ref_seconds: Option<f64>,
    #[serde(default)]
    pub max_text_len: Option<usize>,
    #[serde(default)]
    pub max_voice_len: Option<usize>,
    #[serde(default)]
    pub max_style_len: Option<usize>,
    #[serde(default = "default_speaker_uncond_mode")]
    pub speaker_uncond_mode: String,
    pub speaker_kv_scale: Option<f64>,
    pub speaker_kv_min_t: Option<f64>,
    pub speaker_kv_max_layers: Option<i64>,
    pub truncation_factor: Option<f64>,
    pub rescale_k: Option<f64>,
    pub rescale_sigma: Option<f64>,
    #[serde(default = "default_true")]
    pub trim_tail: bool,
    #[serde(default = "default_tail_window_size")]
    pub tail_window_size: i64,
    #[serde(default = "default_tail_std_threshold")]
    pub tail_std_threshold: f64,
    #[serde(default = "default_tail_mean_threshold")]
    pub tail_mean_threshold: f64,
}

impl Default for Generation {
    fn default() -> Self {
        Self {
            steps: None,
            duration_scale: 1.0,
            seed: None,
            num_candidates: 1,
            cfg_scale_text: 3.0,
            cfg_scale_speaker: 5.0,
            cfg_scale_voice: 3.0,
            cfg_scale_style: 5.0,
            cfg_scale_tag: 5.0,
            cfg_guidance_mode: "independent".to_string(),
            cfg_min_t: 0.5,
            cfg_max_t: 1.0,
            cfg_min_t_voice: 0.7,
            cfg_min_t_style: 0.7,
            cfg_min_t_tag: 0.7,
            t_schedule_mode: default_t_schedule_mode(),
            sway_coeff: -1.0,
            seconds: None,
            max_seconds: None,
            split_long_text: true,
            max_ref_seconds: None,
            max_text_len: None,
            max_voice_len: None,
            max_style_len: None,
            speaker_uncond_mode: default_speaker_uncond_mode(),
            speaker_kv_scale: None,
            speaker_kv_min_t: None,
            speaker_kv_max_layers: None,
            truncation_factor: None,
            rescale_k: None,
            rescale_sigma: None,
            trim_tail: true,
            tail_window_size: default_tail_window_size(),
            tail_std_threshold: default_tail_std_threshold(),
            tail_mean_threshold: default_tail_mean_threshold(),
        }
    }
}

impl Generation {
    /// Effective `sway_coeff` sent to `speech.dll`: `0.0` for `linear` (official uniform grid),
    /// `self.sway_coeff` when `t_schedule_mode == "sway"`.
    pub fn effective_sway_coeff(&self) -> f64 {
        if self.t_schedule_mode == "sway" {
            self.sway_coeff
        } else {
            0.0
        }
    }

    pub fn validate(&mut self) -> Result<(), String> {
        if !(0.5..=2.0).contains(&self.duration_scale) || !self.duration_scale.is_finite() {
            return Err(t("duration_scale は 0.5～2.0 で指定してください。").to_string());
        }
        if !(1..=32).contains(&self.num_candidates) {
            return Err(t("候補数（num_candidates）は 1～32 で指定してください。").to_string());
        }
        for (name, value) in [
            ("cfg_scale_text", self.cfg_scale_text),
            ("cfg_scale_speaker", self.cfg_scale_speaker),
            ("cfg_scale_voice", self.cfg_scale_voice),
            ("cfg_scale_style", self.cfg_scale_style),
            ("cfg_scale_tag", self.cfg_scale_tag),
        ] {
            if !value.is_finite() || !(0.0..=10.0).contains(&value) {
                return Err(trf!("{} は 0～10 で指定してください。", name));
            }
        }
        for (name, value) in [
            ("cfg_min_t", self.cfg_min_t),
            ("cfg_max_t", self.cfg_max_t),
            ("cfg_min_t_voice", self.cfg_min_t_voice),
            ("cfg_min_t_style", self.cfg_min_t_style),
            ("cfg_min_t_tag", self.cfg_min_t_tag),
        ] {
            if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                return Err(trf!("{} は 0～1 で指定してください。", name));
            }
        }
        if self.cfg_min_t > self.cfg_max_t {
            return Err(t("条件反映の開始位置は終了位置以下にしてください。").to_string());
        }
        self.t_schedule_mode = self.t_schedule_mode.trim().to_ascii_lowercase();
        if !matches!(self.t_schedule_mode.as_str(), "linear" | "sway") {
            return Err(t("時間スケジュール（t_schedule_mode）は linear または sway を指定してください。").to_string());
        }
        if !self.sway_coeff.is_finite() || !(-1.0..=1.5).contains(&self.sway_coeff) {
            return Err(t("sway_coeff は -1～1.5 で指定してください。").to_string());
        }
        self.speaker_uncond_mode = self.speaker_uncond_mode.trim().to_ascii_lowercase();
        if !matches!(self.speaker_uncond_mode.as_str(), "mask" | "noise") {
            return Err(t("speaker_uncond_mode は mask または noise を指定してください。").to_string());
        }
        if !matches!(self.cfg_guidance_mode.as_str(), "independent" | "alternating") {
            return Err(t("条件反映方式が不正です。").to_string());
        }
        if let Some(steps) = self.steps {
            if !(1..=120).contains(&steps) {
                return Err(t("計算回数は 1～120 で指定してください。").to_string());
            }
        }
        if let Some(seed) = self.seed {
            if !(0..=MAX_SEED).contains(&seed) {
                return Err(trf!("シードは 0～{} で指定してください。", MAX_SEED));
            }
        }
        if let Some(sec) = self.seconds {
            if !sec.is_finite() || !(0.5..=60.0).contains(&sec) {
                return Err(t("長さ（秒）は 0.5～60 で指定してください。").to_string());
            }
        }
        if let Some(max_sec) = self.max_seconds {
            if !max_sec.is_finite() || !(0.5..=60.0).contains(&max_sec) {
                return Err(trf!("{} は {}～{} で指定してください。", "max_seconds", 0.5, 60.0));
            }
        }
        if let Some(max_ref) = self.max_ref_seconds {
            if !max_ref.is_finite() {
                return Err(t("max_ref_seconds は有限の数値を指定してください。").to_string());
            }
        }
        for (name, value) in [
            ("max_text_len", self.max_text_len),
            ("max_voice_len", self.max_voice_len),
            ("max_style_len", self.max_style_len),
        ] {
            if let Some(v) = value {
                if !(1..=4096).contains(&v) {
                    return Err(trf!("{} は {}～{} で指定してください。", name, 1, 4096));
                }
            }
        }
        for (name, value, low, high) in [
            ("speaker_kv_scale", self.speaker_kv_scale, 0.01, 10.0),
            ("speaker_kv_min_t", self.speaker_kv_min_t, 0.0, 1.0),
            ("truncation_factor", self.truncation_factor, 0.01, 10.0),
            ("rescale_k", self.rescale_k, 0.01, 100.0),
            ("rescale_sigma", self.rescale_sigma, 0.01, 100.0),
        ] {
            if let Some(v) = value {
                if !v.is_finite() || !(low..=high).contains(&v) {
                    return Err(trf!("{} は {}～{} で指定してください。", name, low, high));
                }
            }
        }
        if let Some(layers) = self.speaker_kv_max_layers {
            if !(1..=12).contains(&layers) {
                return Err(trf!("{} は {}～{} で指定してください。", "speaker_kv_max_layers", 1, 12));
            }
        }
        if self.rescale_k.is_some() != self.rescale_sigma.is_some() {
            return Err(t("再スケーリングの2項目は両方指定してください。").to_string());
        }
        if !(1..=1500).contains(&self.tail_window_size) {
            return Err(trf!("{} は {}～{} で指定してください。", "tail_window_size", 1, 1500));
        }
        if !self.tail_std_threshold.is_finite() || !(1e-6..=10.0).contains(&self.tail_std_threshold) {
            return Err(trf!("{} は {}～{} で指定してください。", "tail_std_threshold", 1e-6, 10.0));
        }
        if !self.tail_mean_threshold.is_finite() || !(1e-6..=10.0).contains(&self.tail_mean_threshold) {
            return Err(trf!("{} は {}～{} で指定してください。", "tail_mean_threshold", 1e-6, 10.0));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------- voices

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Voice {
    pub id: String,
    pub revision: u64,
    pub name: String,
    pub model: String,
    pub style_caption: String,
    pub caption: String,
    pub sound_revision: u64,
    pub audio: String,
    #[serde(default)]
    pub preview_audio: String,
    pub avatar: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub creation: Option<serde_json::Value>,
}

impl Default for Voice {
    fn default() -> Self {
        Self {
            id: String::new(),
            revision: 0,
            name: String::new(),
            model: crate::models::DEFAULT_MODEL_ID.to_string(),
            style_caption: String::new(),
            caption: String::new(),
            sound_revision: 0,
            audio: String::new(),
            preview_audio: String::new(),
            avatar: String::new(),
            creation: None,
        }
    }
}

impl Voice {
    pub fn style(&self) -> &str {
        if !self.style_caption.trim().is_empty() {
            &self.style_caption
        } else {
            &self.caption
        }
    }
}

pub fn load_voices(root: &Path) -> Vec<Voice> {
    let mut voices: Vec<Voice> = read_json_or(&root.join("voices/index.json"), Vec::new());
    for v in &mut voices {
        v.model = normalize_model_id(&v.model);
        if v.style_caption.trim().is_empty() && !v.caption.trim().is_empty() {
            v.style_caption = v.caption.clone();
        }
        if v.caption.trim().is_empty() && !v.style_caption.trim().is_empty() {
            v.caption = v.style_caption.clone();
        }
    }
    voices
}

pub fn save_voices(root: &Path, voices: &[Voice]) -> Result<(), String> {
    atomic_write_json(&root.join("voices/index.json"), &voices)
}

// --------------------------------------------------------------------------- project

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StageTiming {
    pub stage: String,
    pub ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct CardResult {
    pub path: String,
    pub raw_path: String,
    pub seed: i64,
    pub record: String,
    pub exported: Option<String>,
    pub export_error: Option<String>,
    pub signature: String,
    #[serde(default)]
    pub candidates: Vec<String>,
    #[serde(default)]
    pub timings: Vec<StageTiming>,
}

impl Default for CardResult {
    fn default() -> Self {
        Self {
            path: String::new(),
            raw_path: String::new(),
            seed: -1,
            record: String::new(),
            exported: None,
            export_error: None,
            signature: String::new(),
            candidates: Vec::new(),
            timings: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct VoiceEffects {
    pub volume: f32,
    pub pitch: f32,
    pub intonation: f32,
    pub short_pause_ms: f32,
    pub long_pause_ms: f32,
    pub joy: f32,
    pub anger: f32,
    pub sadness: f32,
}

impl Default for VoiceEffects {
    fn default() -> Self {
        Self {
            volume: 1.0,
            pitch: 1.0,
            intonation: 1.0,
            short_pause_ms: 150.0,
            long_pause_ms: 370.0,
            joy: 0.0,
            anger: 0.0,
            sadness: 0.0,
        }
    }
}

impl VoiceEffects {
    pub fn validate(&self) -> Result<(), String> {
        for (name, value, low, high) in [
            ("音量", self.volume, 0.0, 2.0),
            ("高さ", self.pitch, 0.5, 2.0),
            ("抑揚", self.intonation, 0.0, 2.0),
            ("短ポーズ", self.short_pause_ms, 0.0, 500.0),
            ("長ポーズ", self.long_pause_ms, 80.0, 2000.0),
            ("喜び", self.joy, 0.0, 1.0),
            ("怒り", self.anger, 0.0, 1.0),
            ("悲しみ", self.sadness, 0.0, 1.0),
        ] {
            if !value.is_finite() || !(low..=high).contains(&value) {
                return Err(trf!("{}は {}～{} で指定してください。", t(name), low, high));
            }
        }
        Ok(())
    }

    /// The default pause lengths keep the model's natural pauses untouched.
    pub fn pause_adjust_active(&self) -> bool {
        (self.short_pause_ms - 150.0).abs() > 0.5 || (self.long_pause_ms - 370.0).abs() > 0.5
    }

    /// Style Caption additions for emotions and intonation. Empty when neutral.
    pub fn instruction_suffix(&self) -> String {
        let mut parts: Vec<String> = Vec::new();
        if self.joy > 0.02 {
            parts.push(format!(
                "喜びを{:.2}の強さで込めて、明るく楽しげで弾んだ口調で話す",
                self.joy
            ));
        }
        if self.anger > 0.02 {
            parts.push(format!(
                "怒りを{:.2}の強さで込めて、強く鋭い激しい口調で話す",
                self.anger
            ));
        }
        if self.sadness > 0.02 {
            parts.push(format!(
                "悲しみを{:.2}の強さで込めて、悲しげで沈んだ声で話す",
                self.sadness
            ));
        }
        if (self.intonation - 1.0).abs() > 0.05 {
            if self.intonation > 1.0 {
                parts.push(format!(
                    "抑揚を大きめに、感情の起伏をはっきりつけて話す（抑揚 {:.2}）",
                    self.intonation
                ));
            } else {
                parts.push(format!(
                    "抑揚を抑えて、平坦で落ち着いた調子で話す（抑揚 {:.2}）",
                    self.intonation
                ));
            }
        }
        parts.join("。")
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Card {
    pub id: String,
    pub text: String,
    pub voice_id: String,
    /// Speaker source: `"voice"` (registered voice), `"none"` (unconstrained auto), or `"voice_caption"`.
    #[serde(default = "default_speaker_mode")]
    pub speaker_mode: String,
    /// Model id used when `speaker_mode` is `"none"` or `"voice_caption"`.
    #[serde(default)]
    pub model_id: String,
    /// Voice description used when `speaker_mode` is `"voice_caption"`.
    #[serde(default)]
    pub voice_caption: String,
    pub style_caption: String,
    pub continuation: bool,
    pub speed: f32,
    pub silence: f32,
    pub effects: VoiceEffects,
    pub filename: String,
    pub result: Option<CardResult>,
    pub status: String,
    pub error: String,
    pub missing_voice_name: String,
}

impl Default for Card {
    fn default() -> Self {
        Self::new()
    }
}

impl Card {
    pub fn new() -> Self {
        Self {
            id: uid(),
            text: String::new(),
            voice_id: String::new(),
            speaker_mode: default_speaker_mode(),
            model_id: String::new(),
            voice_caption: String::new(),
            style_caption: String::new(),
            continuation: false,
            speed: 1.0,
            silence: 0.0,
            effects: VoiceEffects::default(),
            filename: String::new(),
            result: None,
            status: "未生成".to_string(),
            error: String::new(),
            missing_voice_name: String::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Project {
    pub schema: u32,
    pub id: String,
    pub revision: u64,
    pub name: String,
    pub selected: String,
    pub dictionary_enabled: bool,
    pub generation: Generation,
    pub cards: Vec<Card>,
}

impl Default for Project {
    fn default() -> Self {
        Self::new()
    }
}

impl Project {
    pub fn new() -> Self {
        let card = Card::new();
        Self {
            schema: 2,
            id: uid(),
            revision: 0,
            name: t("無題の台本").to_string(),
            selected: card.id.clone(),
            dictionary_enabled: true,
            generation: Generation::default(),
            cards: vec![card],
        }
    }

    pub fn normalize(&mut self) {
        self.schema = 2;
        if self.id.len() != 32 {
            self.id = uid();
        }
        if self.cards.is_empty() {
            self.cards.push(Card::new());
        }
        for card in &mut self.cards {
            if card.id.len() != 32 {
                card.id = uid();
            }
            if !matches!(card.speaker_mode.as_str(), "voice" | "none" | "voice_caption") {
                card.speaker_mode = default_speaker_mode();
            }
            if card.status == "待機中" || card.status == "生成中" {
                card.status = "中断（再生成できます）".to_string();
            }
        }
        if !self.cards.iter().any(|c| c.id == self.selected) {
            self.selected = self.cards[0].id.clone();
        }
        if self.generation.validate().is_err() {
            self.generation = Generation::default();
        }
    }

    pub fn selected_index(&self) -> usize {
        self.cards
            .iter()
            .position(|c| c.id == self.selected)
            .unwrap_or(0)
    }

    pub fn voice_for<'a>(voices: &'a [Voice], card: &Card) -> Option<&'a Voice> {
        voices.iter().find(|v| v.id == card.voice_id)
    }
}

pub fn project_path(root: &Path, id: &str) -> PathBuf {
    root.join("projects").join(format!("{id}.json"))
}

pub fn load_project(root: &Path, id: &str) -> Option<Project> {
    if id.len() != 32 {
        return None;
    }
    let bytes = fs::read(project_path(root, id)).ok()?;
    let mut project: Project = serde_json::from_slice(&bytes).ok()?;
    project.normalize();
    Some(project)
}

pub fn save_project(root: &Path, project: &Project) -> Result<(), String> {
    atomic_write_json(&project_path(root, &project.id), project)
}

/// Save a named copy of the script into `root/outputs/text/<safe name>.json` (workspace-relative only)
/// and return its path. The standard `projects/<id>.json` is saved separately by `save_project`.
/// Workspace-relative folder used for saving and loading scripts / input data dialogs.
pub fn text_folder(root: &Path) -> PathBuf {
    root.join("outputs").join("text")
}

pub fn save_project_to_text_folder(root: &Path, project: &Project) -> Result<PathBuf, String> {
    let raw_name = if project.name.trim().is_empty() {
        t("無題の台本")
    } else {
        project.name.trim()
    };
    let mut stem = safe_name(raw_name);
    if stem.chars().all(|c| c == '.') {
        stem = safe_name(&t("無題の台本"));
    }
    let dest = text_folder(root).join(format!("{stem}.json"));
    atomic_write_json(&dest, project)?;
    Ok(dest)
}

// ------------------------------------------------------------------------ dictionary

pub type Dictionary = BTreeMap<String, String>;

pub fn load_dictionary(root: &Path) -> Dictionary {
    read_json_or(&root.join("config/reading_dictionary.json"), Dictionary::new())
}

pub fn save_dictionary(root: &Path, dict: &Dictionary) -> Result<(), String> {
    atomic_write_json(&root.join("config/reading_dictionary.json"), dict)
}

// --------------------------------------------------------------- tag-aware text utils

/// If `text[at..]` starts with a complete `[...]` or `<...>` tag, return its end byte index.
fn tag_end_at(text: &str, at: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    let first = *bytes.get(at)?;
    if first != b'[' && first != b'<' {
        return None;
    }
    let close = if first == b'[' { b']' } else { b'>' };
    let mut i = at + 1;
    while i < bytes.len() {
        let b = bytes[i];
        if b == first {
            return None; // nested opener: regex `[^\[\]]*` fails
        }
        if b == close {
            return Some(i + 1);
        }
        i += 1;
    }
    None
}

pub fn strip_tags(text: &str) -> String {
    let mut out = String::new();
    let mut i = 0;
    while i < text.len() {
        if let Some(end) = tag_end_at(text, i) {
            i = end;
            continue;
        }
        let ch = text[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

pub fn plain_length(text: &str) -> usize {
    strip_tags(text).chars().count()
}

fn sorted_rules(dict: &Dictionary) -> Vec<(&str, &str)> {
    let mut rules: Vec<(&str, &str)> = dict
        .iter()
        .filter(|(k, v)| !k.trim().is_empty() && !v.trim().is_empty())
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    rules.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
    rules
}

/// Apply the reading dictionary only outside inline annotation tags.
pub fn apply_dictionary_preserving_tags(text: &str, dict: &Dictionary) -> String {
    if dict.is_empty() || text.is_empty() {
        return text.to_string();
    }
    let rules = sorted_rules(dict);
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < text.len() {
        if let Some(end) = tag_end_at(text, i) {
            out.push_str(&text[i..end]);
            i = end;
            continue;
        }
        let rest = &text[i..];
        let mut matched = false;
        for (key, reading) in &rules {
            if rest.starts_with(key) {
                out.push_str(reading);
                i += key.len();
                matched = true;
                break;
            }
        }
        if matched {
            continue;
        }
        let ch = rest.chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

// ------------------------------------------------------------------ tags & style helpers

/// The seven scoped tags of the official Irodori-TTS v5 text vocabulary, in the official order.
pub const SCOPED_TAGS: [&str; 7] = ["whisper", "emphasis", "soft", "fast", "slow", "stress", "forceful"];

/// Free-form descriptions offered right after `[` (the official Gradio UI starter list).
pub const TAG_STARTERS: [&str; 12] = [
    "pause",
    "soft inhalation",
    "breathy sigh",
    "sharp gasp",
    "soft breathy giggle",
    "calm",
    "cheerful",
    "gentle",
    "serious",
    "playful",
    "flustered",
    "breathy",
];

/// Maximum number of autocomplete suggestions shown at once (official UI limit).
pub const TAG_SUGGESTION_LIMIT: usize = 12;

/// Official Voice caption examples (English) from Irodori-TTS docs/inference.md (`### Voice caption` block).
#[cfg(test)]
pub const VOICE_CAPTION_EXAMPLES_EN: [&str; 6] = [
    "A high-pitched, youthful feminine voice with a bright, clear resonance and a smooth texture.",
    "A deep, low-pitched adult masculine voice with chest resonance and a slightly raspy texture.",
    "young adult female, mid-high pitch, soft, airy resonance, smooth, lightly breathy texture",
    "(adult man, low-to-mid register; warm, full resonance, smooth and clear)",
    "Use a high-pitched young adult female voice. Keep the resonance light and airy, and make the texture soft and breathy.",
    "You hear a young man's voice in a lower-mid register that sounds warm and focused; it comes across as smooth and clean.",
];

/// Official Voice caption examples (Japanese) from Irodori-TTS docs/inference.md, README.md, voice.md, training.md and running.md (command, API and inline caption examples).
#[cfg(test)]
pub const VOICE_CAPTION_EXAMPLES_JA: [&str; 14] = [
    "明るく澄んだ響きを持つ、高めの若い女性の声。濁りのない、なめらかでクリアな質感。",
    "低めの音域を持つ成人男性の声。響きは重厚で温かみがあり、かすかな掠れが混じっている。",
    "若い女性、中高音、柔らかくエアリーな響き、なめらかで息漏れのある声質",
    "（成人男性、低音。深く胸に響く声、わずかなかすれ）",
    "落ち着いた低めの大人の女性の声でお願いします。温かみのある響きで、なめらかな質感に。",
    "耳に届くのは、明るく軽やかな響きを持った高音の若い女性の声。透明感があり、かすかに息が混じっている。",
    "落ち着いた低めの声の男性",
    "明るい声の若い女性",
    "温かみのある響きと、滑らかで澄んだ低めの音域を持つ大人の男性の声。",
    "落ち着いた低めの男性の声",
    "落ち着いた低めの女性の声。",
    "少年の声。",
    "男性の声。",
    "女性の声。",
];

/// Official Style caption examples (English) from Irodori-TTS docs/inference.md (`### Style caption` block) and skills/irodori-tts/references/captions.md table.
pub const STYLE_CAPTION_EXAMPLES_EN: [&str; 10] = [
    "A calm, composed narrative performance delivered at a steady moderate pace with crisp articulation and natural phrasing.",
    "An animated, cheerful, friendly conversational delivery with a bouncy rhythm and expressive pitch variation.",
    "A slow, hushed, tender delivery with a brief pause after the first word, ending on a gentle, questioning rise.",
    "panicked, urgent, tense, fast pace, loud, forceful projection, wide pitch swings, sharp breath between clauses",
    "(matter-of-fact, calm; steady, even delivery at a moderate pace, clear articulation, falling finish)",
    "Deliver this with bright, cheerful energy. Keep the pace lively and the rhythm bouncy, with clear articulation.",
    "Can you make it sound really tired and resigned? Keep it slow and soft, and let it trail off with a sigh at the end.",
    "calm narration, steady pace",
    "bright, bouncy, expressive pitch",
    "slow, hushed, tender, close",
];

/// Official Style caption examples (Japanese) from Irodori-TTS docs/inference.md, skills/irodori-tts/references/tags.md, README.md, AGENTS.md, training.md and running.md.
pub const STYLE_CAPTION_EXAMPLES_JA: [&str; 14] = [
    "落ち着いた、淡々としたナレーション。中程度の速度と音量を保ち、明瞭に、一定のリズムで語る。",
    "明るく親しみやすい、快活な話し方。弾むようなリズムで抑揚を豊かに使い、最後は丁寧に結ぶ。",
    "控えめで内気な様子が伝わる、静かな語り口。ためらいがちなリズムで、最後は消え入るように音量を落とす。",
    "遊び心、明るい、からかい調、普通の速さ、弾むようなリズム、明るい上昇調の結び、明瞭な発音",
    "（明るく快活に。弾むような抑揚で、テンポよく。最後の単語は誇らしげに長く引き伸ばして）",
    "自信たっぷりに、相手をからかうような芝居がかった口調で演じてください。言葉をはっきりと、大げさに。",
    "すごく優しくて、どこか切ない雰囲気でお願い。ささやくような静かなトーンで、ゆっくり、間を大切にしながら話してほしいな。",
    "鼻声で、少しかすれた、力のない話し方",
    "明るく元気に話す",
    "穏やかに、ゆっくりと話す",
    "明るく元気な話し方。テンポはやや速めで、はきはきと発音する。",
    "落ち着いたナレーション。一定のペースで、明瞭に、淡々と語る。",
    "親しげに、少し声をひそめて話す",
    "丁寧で穏やかな話し方。",
];

/// Style Caption examples inserted into the field (always Japanese): the 14 official Japanese examples followed by Japanese translations of the 10 official English examples. Parallel order with the display arrays below.
pub const STYLE_CAPTION_EXAMPLES_APPLY: [&str; 24] = [
    "落ち着いた、淡々としたナレーション。中程度の速度と音量を保ち、明瞭に、一定のリズムで語る。",
    "明るく親しみやすい、快活な話し方。弾むようなリズムで抑揚を豊かに使い、最後は丁寧に結ぶ。",
    "控えめで内気な様子が伝わる、静かな語り口。ためらいがちなリズムで、最後は消え入るように音量を落とす。",
    "遊び心、明るい、からかい調、普通の速さ、弾むようなリズム、明るい上昇調の結び、明瞭な発音",
    "（明るく快活に。弾むような抑揚で、テンポよく。最後の単語は誇らしげに長く引き伸ばして）",
    "自信たっぷりに、相手をからかうような芝居がかった口調で演じてください。言葉をはっきりと、大げさに。",
    "すごく優しくて、どこか切ない雰囲気でお願い。ささやくような静かなトーンで、ゆっくり、間を大切にしながら話してほしいな。",
    "鼻声で、少しかすれた、力のない話し方",
    "明るく元気に話す",
    "穏やかに、ゆっくりと話す",
    "明るく元気な話し方。テンポはやや速めで、はきはきと発音する。",
    "落ち着いたナレーション。一定のペースで、明瞭に、淡々と語る。",
    "親しげに、少し声をひそめて話す",
    "丁寧で穏やかな話し方。",
    "落ち着いて冷静な語りの演技を、一定の適度な速さで、明瞭な発音と自然な区切りで届ける。",
    "生き生きとして明るく友好的な会話調で、弾むようなリズムと表情豊かな抑揚の変化をつけて話す。",
    "ゆっくりと声を潜めた優しい語り方で、最初の語の後に短い間を置き、優しく問いかけるように上昇して終える。",
    "パニックのように切迫して緊張した調子、速いテンポ、大きく力強く張り上げ、大きい抑揚の上下、節の間に鋭い息継ぎ。",
    "（事務的で落ち着いた調子。一定の均一な語り口で中程度の速さ、明瞭な発音、下降して終わる）",
    "明るく元気なエネルギーで届ける。テンポは生き生きと、リズムは弾むように、明瞭な発音で。",
    "とても疲れて諦めたように聞こえさせたい。ゆっくり小さく、最後はため息のように消え入るように。",
    "落ち着いたナレーション、安定したペース",
    "明るく弾むような表情豊かな抑揚",
    "ゆっくり、声を潜めて、優しく、近くで",
];

/// Display labels for Japanese UI (same as what is inserted).
pub const STYLE_CAPTION_EXAMPLES_DISPLAY_JA: [&str; 24] = STYLE_CAPTION_EXAMPLES_APPLY;

/// English display labels (translations of the 14 Japanese examples followed by the 10 official English examples).
pub const STYLE_CAPTION_EXAMPLES_DISPLAY_EN: [&str; 24] = [
    "A calm, matter-of-fact narration. Keep a moderate pace and volume, speak clearly, and maintain a steady rhythm.",
    "A bright, friendly, cheerful way of speaking. Use a bouncy rhythm and rich intonation, and finish politely.",
    "A quiet tone that conveys a reserved, shy manner. Use a hesitant rhythm and let the volume fade away at the end.",
    "playful, bright, teasing tone, normal speed, bouncy rhythm, bright rising finish, clear articulation",
    "(Bright and cheerful. With bouncy intonation and a lively tempo. Draw out the last word long and proudly.)",
    "Perform with confidence, in a theatrical tone as if teasing the other person. Make the words clear and exaggerated.",
    "Please make it very gentle, with a somewhat wistful mood. I'd like it spoken slowly in a quiet, whisper-like tone, taking care with the pauses.",
    "a nasal, slightly hoarse, weak way of speaking",
    "Speak brightly and energetically",
    "Speak gently and slowly",
    "A bright, energetic way of speaking. At a slightly brisk tempo with crisp articulation.",
    "A calm narration. Speaking clearly and evenly at a steady pace.",
    "Speak in a friendly way, lowering your voice a little",
    "A polite and gentle way of speaking.",
    "A calm, composed narrative performance delivered at a steady moderate pace with crisp articulation and natural phrasing.",
    "An animated, cheerful, friendly conversational delivery with a bouncy rhythm and expressive pitch variation.",
    "A slow, hushed, tender delivery with a brief pause after the first word, ending on a gentle, questioning rise.",
    "panicked, urgent, tense, fast pace, loud, forceful projection, wide pitch swings, sharp breath between clauses",
    "(matter-of-fact, calm; steady, even delivery at a moderate pace, clear articulation, falling finish)",
    "Deliver this with bright, cheerful energy. Keep the pace lively and the rhythm bouncy, with clear articulation.",
    "Can you make it sound really tired and resigned? Keep it slow and soft, and let it trail off with a sigh at the end.",
    "calm narration, steady pace",
    "bright, bouncy, expressive pitch",
    "slow, hushed, tender, close",
];

/// Simplified Chinese display labels (translations of all 24 official Style Caption examples).
pub const STYLE_CAPTION_EXAMPLES_DISPLAY_ZH_HANS: [&str; 24] = [
    "沉着、平淡的旁白。保持适中的语速与音量，吐字清晰，以稳定的节奏讲述。",
    "明快、亲切、开朗的说话方式。用轻快有弹性的节奏和丰富的语调，最后礼貌地收尾。",
    "能传达出内敛、害羞感觉的安静语气。节奏略带犹豫，最后音量渐渐消失。",
    "俏皮、开朗、略带调侃的语气，正常语速，轻快的节奏，明亮上扬的收尾，清晰发音",
    "（明亮开朗地。用有弹性的语调和轻快的节奏。最后一个词自豪地拉长。）",
    "请充满自信地，用仿佛在调侃对方的戏剧化口吻演绎。吐字清晰，并加以夸张。",
    "请用非常温柔、带着些许惆怅的氛围来表现。希望以如耳语般轻柔安静的语调，慢慢说，重视停顿。",
    "鼻音、略带沙哑、无力的说话方式",
    "用明快而有活力的语气说",
    "平和、缓慢地说",
    "明快有活力的说话方式。语速稍快，吐字干脆利落。",
    "沉着的旁白。以稳定的节奏清晰、平静地讲述。",
    "亲切地、稍微压低声音说",
    "礼貌而温和的说话方式。",
    "沉着而从容的叙述表现，以稳定适中的语速，吐字清晰，断句自然。",
    "生动、开朗、友好的会话语气，节奏轻快有弹性，音高变化富有表现力。",
    "缓慢、压低声音而温柔的语声，在第一个词后稍作停顿，结尾温柔地以疑问般上扬收尾。",
    "慌张、急切、紧张，语速快，音量大、有力地投射，音高大起大落，分句之间急促换气",
    "（就事论事、冷静；以适中语速平稳均匀地讲述，吐字清晰，结尾下降）",
    "以明亮、欢快的活力表达。保持轻快的语速和有弹性的节奏，吐字清晰。",
    "能表现得非常疲惫、认命吗？放慢放轻，最后像叹气一样渐渐消失。",
    "沉着的旁白，稳定的节奏",
    "明亮、轻快有弹性、富有表现力的音高",
    "缓慢、轻声、温柔、贴近",
];

/// Traditional Chinese display labels (translations of all 24 official Style Caption examples).
pub const STYLE_CAPTION_EXAMPLES_DISPLAY_ZH_HANT: [&str; 24] = [
    "沉著、平淡的旁白。保持適中的語速與音量，吐字清晰，以穩定的節奏講述。",
    "明快、親切、開朗的說話方式。用輕快有彈性的節奏和豐富的語調，最後禮貌地收尾。",
    "能傳達出內斂、害羞感覺的安靜語氣。節奏略帶猶豫，最後音量漸漸消失。",
    "俏皮、開朗、略帶調侃的語氣，正常語速，輕快的節奏，明亮上揚的收尾，清晰發音",
    "（明亮開朗地。用有彈性的語調和輕快的節奏。最後一個詞自豪地拉長。）",
    "請充滿自信地，用彷彿在調侃對方的戲劇化口吻演繹。吐字清晰，並加以誇張。",
    "請用非常溫柔、帶著些許惆悵的氛圍來表現。希望以如耳語般輕柔安靜的語調，慢慢說，重視停頓。",
    "鼻音、略帶沙啞、無力的說話方式",
    "用明快而有活力的語氣說",
    "平和、緩慢地說",
    "明快有活力的說話方式。語速稍快，吐字乾淨俐落。",
    "沉著的旁白。以穩定的節奏清晰、平靜地講述。",
    "親切地、稍微壓低聲音說",
    "禮貌而溫和的說話方式。",
    "沉著而從容的敘述表現，以穩定適中的語速，吐字清晰，斷句自然。",
    "生動、開朗、友好的會話語氣，節奏輕快有彈性，音高變化富有表現力。",
    "緩慢、壓低聲音而溫柔的語聲，在第一個詞後稍作停頓，結尾溫柔地以疑問般上揚收尾。",
    "慌張、急切、緊張，語速快，音量大、有力地投射，音高大起大落，分句之間急促換氣",
    "（就事論事、冷靜；以適中語速平穩均勻地講述，吐字清晰，結尾下降）",
    "以明亮、歡快的活力表達。保持輕快的語速和有彈性的節奏，吐字清晰。",
    "能表現得非常疲憊、認命嗎？放慢放輕，最後像嘆氣一樣漸漸消失。",
    "沉著的旁白，穩定的節奏",
    "明亮、輕快有彈性、富有表現力的音高",
    "緩慢、輕聲、溫柔、貼近",
];

/// French display labels (translations of all 24 official Style Caption examples).
pub const STYLE_CAPTION_EXAMPLES_DISPLAY_FR: [&str; 24] = [
    "Une narration calme et posée. Gardez un débit et un volume modérés, articulez clairement et maintenez un rythme régulier.",
    "Une façon de parler enjouée, chaleureuse et amicale. Utilisez un rythme bondissant et une intonation riche, puis terminez poliment.",
    "Un ton discret qui laisse transparaître une attitude réservée et timide. Adoptez un rythme hésitant et laissez le volume s'éteindre à la fin.",
    "espiègle, enjoué, ton taquin, vitesse normale, rythme bondissant, finale montante et lumineuse, articulation claire",
    "(De façon lumineuse et enjouée. Avec une intonation bondissante et un tempo vif. Étirez longuement le dernier mot avec fierté.)",
    "Interprétez avec assurance, sur un ton théâtral comme pour taquiner l'autre. Articulez clairement et exagérez les mots.",
    "Faites-le très doux, avec une atmosphère un peu mélancolique. J'aimerais un ton calme, presque chuchoté, lent, en soignant les pauses.",
    "une façon de parler nasillarde, un peu rauque et sans force",
    "Parlez d'une voix enjouée et pleine d'énergie",
    "Parlez doucement et lentement",
    "Une façon de parler enjouée et énergique. À un tempo un peu rapide, avec une articulation nette.",
    "Une narration posée. Parlez clairement et sans emphase, à un rythme régulier.",
    "Parlez d'un ton amical en baissant un peu la voix",
    "Une façon de parler polie et douce.",
    "Une interprétation narrative calme et posée, délivrée à un rythme modéré et régulier, avec une articulation nette et un phrasé naturel.",
    "Une diction conversationnelle animée, joyeuse et amicale, avec un rythme bondissant et des variations de hauteur expressives.",
    "Une diction lente, feutrée et tendre, avec une brève pause après le premier mot, se terminant par une montée douce et interrogative.",
    "paniqué, pressant, tendu, débit rapide, fort, projection vigoureuse, grands sauts de hauteur, respiration brève entre les membres de phrase",
    "(factuel, calme ; diction régulière et uniforme à un rythme modéré, articulation claire, finale descendante)",
    "Délivrez-le avec une énergie lumineuse et joyeuse. Gardez un tempo vif et un rythme bondissant, avec une articulation claire.",
    "Pouvez-vous lui donner un air vraiment fatigué et résigné ? Restez lent et doux, et laissez la voix s'éteindre sur un soupir à la fin.",
    "narration calme, rythme régulier",
    "hauteur lumineuse, bondissante et expressive",
    "lent, feutré, tendre, proche",
];

/// Spanish display labels (translations of all 24 official Style Caption examples).
pub const STYLE_CAPTION_EXAMPLES_DISPLAY_ES: [&str; 24] = [
    "Una narración calmada y serena. Mantén un ritmo y un volumen moderados, vocaliza con claridad y sigue un compás constante.",
    "Una forma de hablar alegre, cercana y amistosa. Usa un ritmo vivaz y una entonación rica, y termina con cortesía.",
    "Un tono tranquilo que transmite una actitud reservada y tímida. Usa un ritmo vacilante y deja que el volumen se apague al final.",
    "juguetón, alegre, tono burlón, velocidad normal, ritmo vivaz, final ascendente y luminoso, articulación clara",
    "(De forma alegre y vivaz. Con una entonación vivaz y un tempo ágil. Alarga con orgullo la última palabra.)",
    "Interpreta con seguridad, con un tono teatral como si bromearas con la otra persona. Pronuncia las palabras con claridad y exageración.",
    "Hazlo con mucha ternura y un aire algo melancólico. Me gustaría en un tono sereno, casi susurrado, lento y cuidando las pausas.",
    "una forma de hablar nasal, algo ronca y sin fuerza",
    "Habla de forma alegre y con energía",
    "Habla de forma serena y despacio",
    "Una forma de hablar alegre y enérgica. Con un ritmo algo rápido y una pronunciación clara y viva.",
    "Una narración serena. Habla con claridad y sosiego, a un ritmo constante.",
    "Habla de forma cercana, bajando un poco la voz",
    "Una forma de hablar educada y amable.",
    "Una interpretación narrativa serena y tranquila, a un ritmo moderado y constante, con una articulación nítida y un fraseo natural.",
    "Una locución conversacional animada, alegre y amistosa, con un ritmo vivaz y variaciones expresivas de tono.",
    "Una dicción lenta, susurrada y tierna, con una breve pausa tras la primera palabra, que termina con una elevación suave e interrogativa.",
    "de pánico, urgente, tenso, ritmo rápido, fuerte, proyección enérgica, amplios saltos de tono, respiración cortante entre frases",
    "(objetivo, sereno; dicción constante y uniforme a un ritmo moderado, articulación clara, final descendente)",
    "Preséntalo con una energía alegre y luminosa. Mantén un ritmo ágil y un compás vivaz, con una articulación clara.",
    "¿Puedes hacer que suene realmente cansado y resignado? Mantén un ritmo lento y suave, y deja que se apague con un suspiro al final.",
    "narración serena, ritmo constante",
    "tono brillante, vivaz y expresivo",
    "lento, susurrado, tierno, cercano",
];

/// Voice Caption examples inserted into the field (always Japanese): the 14 official Japanese examples followed by Japanese translations of the 6 official English examples. Parallel order with the display arrays below.
pub const VOICE_CAPTION_EXAMPLES_APPLY: [&str; 20] = [
    "明るく澄んだ響きを持つ、高めの若い女性の声。濁りのない、なめらかでクリアな質感。",
    "低めの音域を持つ成人男性の声。響きは重厚で温かみがあり、かすかな掠れが混じっている。",
    "若い女性、中高音、柔らかくエアリーな響き、なめらかで息漏れのある声質",
    "（成人男性、低音。深く胸に響く声、わずかなかすれ）",
    "落ち着いた低めの大人の女性の声でお願いします。温かみのある響きで、なめらかな質感に。",
    "耳に届くのは、明るく軽やかな響きを持った高音の若い女性の声。透明感があり、かすかに息が混じっている。",
    "落ち着いた低めの声の男性",
    "明るい声の若い女性",
    "温かみのある響きと、滑らかで澄んだ低めの音域を持つ大人の男性の声。",
    "落ち着いた低めの男性の声",
    "落ち着いた低めの女性の声。",
    "少年の声。",
    "男性の声。",
    "女性の声。",
    "高めの若々しい女性の声で、明るく澄んだ響きと滑らかな質感を持つ。",
    "低く深みのある成人男性の声で、胸に響く共鳴とややかすれた質感を持つ。",
    "若い成人女性、中高音、柔らかくエアリーな響き、なめらかで軽く息混じりの質感",
    "（成人男性、低めから中音域。温かく豊かな響きで、滑らかかつクリア）",
    "高めの若い成人女性の声を使う。響きは軽くエアリーに、質感は柔らかく息混じりに。",
    "低めの中音域の若い男性の声で、温かく芯があるように聞こえる。滑らかで清潔な印象。",
];

/// Display labels for Japanese UI (same as what is inserted).
pub const VOICE_CAPTION_EXAMPLES_DISPLAY_JA: [&str; 20] = VOICE_CAPTION_EXAMPLES_APPLY;

/// English display labels (translations of the 14 Japanese examples followed by the 6 official English examples).
pub const VOICE_CAPTION_EXAMPLES_DISPLAY_EN: [&str; 20] = [
    "A high, young woman's voice with a bright, clear ring. An unclouded, smooth, clear texture.",
    "An adult man's voice in a low register. The resonance is deep and warm, with a faint rasp.",
    "young woman, mid-high pitch, soft airy resonance, smooth texture with light breathiness",
    "(adult man, low pitch; a voice resonating deeply in the chest, a slight rasp)",
    "Please use a calm, low-pitched adult woman's voice, with a warm resonance and smooth texture.",
    "What reaches the ear is a high, young woman's voice with a bright, light ring. It is transparent, with a faint breathiness.",
    "a calm man with a low voice",
    "a young woman with a bright voice",
    "An adult man's voice with a warm resonance and a smooth, clear lower register.",
    "a calm, low-pitched man's voice",
    "A calm, low-pitched woman's voice.",
    "A boy's voice.",
    "A man's voice.",
    "A woman's voice.",
    "A high-pitched, youthful feminine voice with a bright, clear resonance and a smooth texture.",
    "A deep, low-pitched adult masculine voice with chest resonance and a slightly raspy texture.",
    "young adult female, mid-high pitch, soft, airy resonance, smooth, lightly breathy texture",
    "(adult man, low-to-mid register; warm, full resonance, smooth and clear)",
    "Use a high-pitched young adult female voice. Keep the resonance light and airy, and make the texture soft and breathy.",
    "You hear a young man's voice in a lower-mid register that sounds warm and focused; it comes across as smooth and clean.",
];

/// Simplified Chinese display labels (translations of all 20 official Voice Caption examples).
pub const VOICE_CAPTION_EXAMPLES_DISPLAY_ZH_HANS: [&str; 20] = [
    "音调偏高、声音明亮的年轻女性嗓音。音色毫无浑浊，顺滑清透。",
    "音域偏低的成年男性嗓音。共鸣厚重而温暖，略带一丝沙哑。",
    "年轻女性，中高音，柔和而空灵的气息感，顺滑带轻微气声的音质",
    "（成年男性，低音。声音在胸腔深处共鸣，略带沙哑）",
    "请用沉着、偏低的成年女性嗓音，共鸣温暖，质感顺滑。",
    "传入耳中的是明亮轻盈、音调偏高的年轻女性嗓音。具有透明感，隐约混着气息。",
    "沉着、声音偏低的男性",
    "声音明亮的年轻女性",
    "拥有温暖共鸣与顺滑透亮低声区的成年男性嗓音。",
    "沉着、偏低的男性嗓音",
    "沉着、偏低的女性嗓音。",
    "少年（男孩）的嗓音。",
    "男性的嗓音。",
    "女性的嗓音。",
    "音调偏高、年轻感的女性嗓音，共鸣明亮清澈，质感顺滑。",
    "低沉浑厚的成年男性嗓音，带有胸腔共鸣，质感略带沙哑。",
    "年轻成年女性，中高音，柔和通透的共鸣，顺滑且略带气声的质感",
    "（成年男性，中低音域；共鸣温暖饱满，顺滑而清澈）",
    "使用音调偏高的年轻成年女性嗓音。共鸣保持轻盈通透，质感柔和带气声。",
    "听到的是中低音域的年轻男性嗓音，听起来温暖而集中，通透干净。",
];

/// Traditional Chinese display labels (translations of all 20 official Voice Caption examples).
pub const VOICE_CAPTION_EXAMPLES_DISPLAY_ZH_HANT: [&str; 20] = [
    "音調偏高、聲音明亮的年輕女性嗓音。音色毫無渾濁，順滑清透。",
    "音域偏低的成年男性嗓音。共鳴厚重而溫暖，略帶一絲沙啞。",
    "年輕女性，中高音，柔和而空靈的氣息感，順滑帶輕微氣聲的音質",
    "（成年男性，低音。聲音在胸腔深處共鳴，略帶沙啞）",
    "請用沉著、偏低的成年女性嗓音，共鳴溫暖，質感順滑。",
    "傳入耳中的是明亮輕盈、音調偏高的年輕女性嗓音。具有透明感，隱約混著氣息。",
    "沉著、聲音偏低的男性",
    "聲音明亮的年輕女性",
    "擁有溫暖共鳴與順滑透亮低聲區的成年男性嗓音。",
    "沉著、偏低的男性嗓音",
    "沉著、偏低的女性嗓音。",
    "少年（男孩）的嗓音。",
    "男性的嗓音。",
    "女性的嗓音。",
    "音調偏高、年輕感的女性嗓音，共鳴明亮清澈，質感順滑。",
    "低沉渾厚的成年男性嗓音，帶有胸腔共鳴，質感略帶沙啞。",
    "年輕成年女性，中高音，柔和通透的共鳴，順滑且略帶氣聲的質感",
    "（成年男性，中低音域；共鳴溫暖飽滿，順滑而清澈）",
    "使用音調偏高的年輕成年女性嗓音。共鳴保持輕盈通透，質感柔和帶氣聲。",
    "聽到的是中低音域的年輕男性嗓音，聽起來溫暖而集中，通透乾淨。",
];

/// French display labels (translations of all 20 official Voice Caption examples).
pub const VOICE_CAPTION_EXAMPLES_DISPLAY_FR: [&str; 20] = [
    "Une voix de jeune femme au timbre haut et clair, avec une résonance lumineuse et limpide. Une texture sans trouble, lisse et nette.",
    "Une voix d'homme adulte dans un registre grave. La résonance est profonde et chaleureuse, avec un léger raclement.",
    "jeune femme, hauteur moyennement haute, résonance douce et aérienne, texture lisse et légèrement soufflée",
    "(homme adulte, voix grave ; une voix qui résonne profondément dans la poitrine, un léger raclement)",
    "Utilisez une voix calme de femme adulte au timbre plutôt grave, avec une résonance chaleureuse et une texture lisse.",
    "Ce qui parvient à l'oreille est une voix aiguë de jeune femme, au timbre clair et léger. Elle est transparente, avec un léger souffle.",
    "un homme calme à la voix grave",
    "une jeune femme à la voix claire",
    "Une voix d'homme adulte avec une résonance chaleureuse et un registre grave lisse et clair.",
    "une voix d'homme calme et plutôt grave",
    "Une voix de femme calme et plutôt grave.",
    "Une voix de garçon.",
    "Une voix d'homme.",
    "Une voix de femme.",
    "Une voix féminine aiguë et juvénile, à la résonance claire et lumineuse, avec une texture lisse.",
    "Une voix masculine adulte, grave et profonde, avec une résonance pectorale et une texture légèrement rauque.",
    "jeune femme adulte, hauteur moyennement haute, résonance douce et aérienne, texture lisse et légèrement soufflée",
    "(homme adulte, registre grave à médium ; résonance chaleureuse et pleine, lisse et claire)",
    "Utilisez une voix de jeune femme adulte aiguë. Gardez une résonance légère et aérienne, et une texture douce et soufflée.",
    "Vous entendez une voix de jeune homme dans un registre médium-grave, chaude et concentrée ; elle paraît lisse et nette.",
];

/// Spanish display labels (translations of all 20 official Voice Caption examples).
pub const VOICE_CAPTION_EXAMPLES_DISPLAY_ES: [&str; 20] = [
    "Una voz de mujer joven, aguda y de resonancia clara y luminosa. Una textura limpia, suave y nítida.",
    "Una voz de hombre adulto en un registro grave. La resonancia es profunda y cálida, con un leve aire rasposo.",
    "mujer joven, tono medio-alto, resonancia suave y etérea, textura suave con un ligero aire susurrante",
    "(hombre adulto, tono grave; voz que resuena profundamente en el pecho, un leve aire rasposo)",
    "Usa una voz serena de mujer adulta, de tono más bien grave, con una resonancia cálida y una textura suave.",
    "Lo que llega al oído es una voz aguda de mujer joven, de resonancia clara y ligera. Es transparente y con un leve soplo de aire.",
    "un hombre sereno de voz grave",
    "una mujer joven de voz clara",
    "Una voz de hombre adulto con una resonancia cálida y un registro grave, suave y claro.",
    "una voz de hombre serena y de tono grave",
    "Una voz de mujer serena y de tono grave.",
    "Una voz de chico.",
    "Una voz de hombre.",
    "Una voz de mujer.",
    "Una voz femenina aguda y juvenil, de resonancia clara y luminosa, con una textura suave.",
    "Una voz masculina adulta, grave y profunda, con resonancia en el pecho y una textura ligeramente rasposa.",
    "mujer adulta joven, tono medio-alto, resonancia suave y aérea, textura suave y ligeramente susurrante",
    "(hombre adulto, registro grave a medio; resonancia cálida y plena, suave y clara)",
    "Usa una voz aguda de mujer adulta joven. Mantén una resonancia ligera y etérea, y una textura suave y susurrante.",
    "Se oye una voz de hombre joven en un registro medio-grave, cálida y centrada; suena suave y limpia.",
];

/// Official tagged text examples (Japanese text with official tags) from Irodori-TTS docs/tag_examples.md (all 98 entries) plus tagged examples in inference.md, SKILL.md, references/tags.md, references/adult.md, references/running.md, README.md and voice.md (deduplicated; abstract patterns and negative examples excluded).
pub const OFFICIAL_TAG_TEXT_EXAMPLES: [&str; 137] = [
    "[calm, matter-of-fact]手続きは以上です。[pause][gentle, reassuring]何かあれば、いつでも聞いてくださいね。",
    "[hesitant, shy]あの……[soft inhale]これ、受け取ってもらえますか。",
    "[stern, commanding]全員、持ち場に戻れ。[low, tense]時間がない。",
    "[soft breathy chuckle]まったく、君にはかなわないな。",
    "ええと、[brief pause]たしか三丁目の角を、[soft inhalation]右に曲がったところです。",
    "[sharp gasp]うそ、もうこんな時間!?",
    "今日は本当に疲れた……[long breathy sigh]",
    "<soft>[gentle, breathy]おやすみなさい。また明日ね。</soft>",
    "これは<emphasis>絶対に</emphasis>誰にも言わないでください。",
    "[alarmed, urgent shouting]<forceful><fast>早く逃げて!</fast></forceful>",
    "<whisper>ここだけの話なんだけど、</whisper>[playful, teasing]実はもう知ってたんだ。",
    "[drawn-out, realizing]<slow>へえ、そうなんだ。</slow>[quick gasp]<fast>あ、いけない、もう行かなきゃ。</fast>",
    "[soft breathy giggle]そんなこと、<whisper>誰にも言わないでね</whisper>。",
    "[cheerful, animated]おはようございます！今日も一日、よろしくお願いします。",
    "[calm, measured narration]その夜、町には静かに雪が降りはじめた。",
    "[calm, reflective]あの日のことは、今でもよく覚えています。",
    "[pause]駅のホームで、[soft inhalation]彼女は何も言わずに手を振っていました。",
    "[calm, matter-of-fact]明日の会議は、十時からに変更になりました。",
    "[cheerful and animated]おはようございます!今日も一日、よろしくお願いします。",
    "駅のホームで、[soft inhalation]彼女は何も言わずに手を振っていました。",
    "<soft>[gentle, breathy]おやすみなさい。[soft inhalation]また明日ね。</soft>",
    "[calm, measured narration]本日は、ご来店ありがとうございます。",
    "[calm, matter-of-fact]はじめまして。今日はいい天気ですね。これから、よろしくお願いします。",
    "[gentle, reassuring]大丈夫だよ。[soft inhalation]ゆっくりでいいから、話してみて。",
    "<soft>[tender, breathy]おかえりなさい。[soft breathy sigh]今日も一日、お疲れさま。</soft>",
    "[soft breathy giggle][playful, teasing]もう、また寝坊したの?",
    "[calm, composed]大丈夫、落ち着いて。[sharp gasp][startled, breathy]……待って、今の音、なに?",
    "[cheerful and enthusiastic]見て見て、<emphasis>ついに</emphasis>完成したんだよ!",
    "[sharp gasp][startled, breathy]えっ、うそ!?[laughing]あははは![laughing through speech]ちょっと待って、おなか痛い![soft breathy giggle][amused, smiling tone]……はあ、笑った。",
    "[calm, measured narration]その夜、町には雪が降りはじめた。[pause]誰も、まだ気づいていなかった。",
    "[serious, dramatic narration]扉の向こうから、足音が近づいてくる。[long pause]一歩、また一歩。[pause]<slow>そして、音は止まった。</slow>",
    "[calm, measured narration]彼は足を止め、振り返った。[pause][cheerful, animated]「なあ、競争しようぜ!」[pause][calm, measured narration]返事を待たずに、もう走り出していた。",
    "[thoughtful, conversational]うーん、そうですね、[brief pause]最近はあんまり外食しなくなったんですよ。自分で作るほうが<emphasis>楽しく</emphasis>なってきちゃって。",
    "[amused, smiling tone]いや、それがね、[breathy chuckle]駅まで行ってから財布を忘れたことに気づいたんですよ。もう笑うしかなくて。",
    "この前おすすめしてもらった映画、観ましたよ。[audible inhalation]<fast>いやもうほんとに最初の十分で</fast>引き込まれちゃって、<emphasis>めちゃくちゃ</emphasis>良かったです。",
    "[cheerful, energetic]やったあ!<emphasis>合格</emphasis>だって![breathy giggle]ねえ、信じられる?",
    "[furious, shouting]<forceful>ふざけるな!</forceful>[sharp inhale][low, menacing]……二度と、その名前を口にするな。",
    "[tearful, trembling]ごめんね……[shaky inhale]ちゃんと、さよならも言えなくて……[choked sob]",
    "[flustered, defensive]べ、別にあなたのために作ったわけじゃないんだから![flustered, stammering]あ、余っただけ、なんだからね……",
    "[stern, commanding]全員、持ち場につけ。[brief pause]<forceful>これは訓練ではない!</forceful>",
    "[panting][breathless, strained]はあ、はあ……ま、間に合った……[long shaky exhalation]",
    "<whisper>[hushed, breathy]ここだけの話なんだけど、[soft inhale]あの二人、付き合ってるらしいよ。</whisper>",
    "<soft>[gentle, breathy]それじゃあ、はじめていきますね。[soft inhalation]<slow>力を抜いて、</slow>楽にしていてください。[soft breathy exhale]</soft>",
    "[soft breathy exhale]<soft>[teasing, breathy]ふふ、くすぐったい?[soft breathy giggle]動いちゃだめだよ。</soft>",
    "<soft>[teasing, breathy]ねえ、どこ見てるの?[soft breathy giggle]……いいよ、もっと近くで見ても。</soft>",
    "<whisper>[teasing, intimate]耳、弱いんだ?[soft inhale]じゃあ、もっとしてあげる。[wet kissing sound]</whisper>",
    "[sharp gasp][shy, breathy]あ、んっ……[gasp]そこ、だめ……[breathy moan][shaky inhale]声、出ちゃうから……[breathy gasp]",
    "[panting][breathless, trembling]はあっ、はあっ……[sharp gasp]もう、だめ……[gasp]<emphasis>お願い</emphasis>、[sharp inhale]やめないで……[shaky breathy exhale]",
    "[wet mouth sound]<soft>[breathy, teasing]んっ……[wet kissing sound]ふふ、キスだけで、こんなになっちゃうんだ。[soft breathy giggle]</soft>",
    "[sharp gasp][breathy, trembling, overwhelmed]あっ、あっ、[gasp]んんっ……![sharp gasp]だめ、もう、[breathy gasp]<forceful>いっちゃう……っ!</forceful>[high-pitched breathy moan][panting]",
    "<whisper>[breathy, coaxing]いい子だから、力を抜いて。[soft inhale]<slow>ゆっくり、ね。</slow>[breathy sigh]そう、上手だよ。</whisper>",
    "<soft>[breathy, exhausted]はあ……はあ……[long breathy exhale]すごかった……[soft breathy giggle]ねえ、もう一回、する?</soft>",
    "<whisper>[teasing, breathy]ふふ、耳、真っ赤だよ。[soft breathy exhale]舐めてあげるね。[wet mouth sounds]れろ……ちゅっ……[wet sucking and slurping sounds]んっ……[breathy sigh][breathy, coaxing]<slow>動いちゃ、だめ。</slow>[wet mouth and tongue sounds][soft breathy moan]</whisper>",
    "[calm, reflective narrative tone]祖母の家の縁側には、いつも古い風鈴が下がっていた。[soft inhalation]夏が来るたびに、私はあの音を思い出す。",
    "[serious, composed narrative tone]事件から三年が過ぎた。[brief pause]だが、真相を知る者は、<emphasis>いまだに一人も</emphasis>現れていない。",
    "[serious, dramatic narration]扉の向こうから、足音が近づいてくる。[long pause]一歩、また一歩。[tense pause]<slow>そして、音は止まった。</slow>",
    "<soft>[calm, gentle narrative tone]むかしむかし、山のふもとの小さな村に、一匹の子ぎつねが住んでいました。[pause]子ぎつねは、毎晩お月さまを見上げるのが大好きでした。</soft>",
    "[calm, somber narrative tone]手紙は、結局出されないまま、引き出しの奥にしまわれた。[soft exhalation]彼がそれを読むことは、もうない。",
    "[composed, professional newsreading tone]続いて、天気予報です。明日は全国的に晴れますが、[brief pause]北日本では午後から雲が広がる見込みです。",
    "[warm, smiling tone]この港町では、毎年春になると、<emphasis>色とりどりの</emphasis>旗が通りを飾ります。[soft inhalation]古くから続く、船乗りたちの祭りの合図です。",
    "[weary, resigned]やれやれ、また面倒なことになった。[soft sighing exhale][calm, measured narration]僕は肩をすくめて、もう一度階段を上りはじめた。",
    "図書館の三階には、誰も借りたことのない本だけを集めた棚がある。司書はそれを、静かな棚と呼んでいた。",
    "[amused, smiling tone]いや、それがね、[breathy chuckle]駅まで行ってから財布を忘れたことに気づいたんですよ。[light chuckle]もう笑うしかなくて。",
    "[casual, conversational]この前おすすめしてもらった映画、観ましたよ。[soft inhalation]<fast>いやもうほんとに最初の十分で</fast>引き込まれちゃって、<emphasis>めちゃくちゃ</emphasis>良かったです。",
    "[thoughtful, hesitant]それは、えっと、[brief hesitation]なんて言えばいいのかな。[drawn-out thinking hum]うーん、[brief pause]好きというより、落ち着く、に近いかもしれないです。",
    "[cheerful, polite, smiling tone]本日はお越しいただき、ありがとうございます。お話を伺えるのを<emphasis>とても</emphasis>楽しみにしていました。",
    "[reflective, casual]まあ、若いころは勢いだけでやってたんですよね。[soft breathy chuckle]今思うと、<emphasis>よく続いたな</emphasis>って。",
    "[animated, conversational]え、ちょっと待ってください、[laughing]それ本当ですか?[quick breath]<emphasis>全然</emphasis>知らなかった!",
    "[calm, conversational]じゃあ、次のお便りを読みますね。[lip smack][audible inhalation]「いつも楽しく聴いています」[brief pause]ありがとうございます。",
    "[cheerful and energetic]やったあ!<emphasis>合格</emphasis>だって![breathy giggle]ねえ、信じられる?",
    "[sharp gasp][startled, breathy]えっ、うそ……![flustered, stammering]な、なんでここにいるの?",
    "[shy, hesitant]あの、これ……[soft inhalation]よかったら、受け取ってほしいな、って。",
    "[fearful, trembling]だ、誰か……いるの?[shaky inhale]<whisper>お願い、返事をして……</whisper>",
    "[long weary sigh][weary, breathy]<slow>はあ、</slow>今日はもう無理……。一歩も動きたくない。",
    "[serious, composed]わかった。[brief pause][quietly determined]ここから先は、私ひとりで行く。",
    "[playfully smug]ふふん、だから言ったでしょ?[soft breathy giggle]私の勝ちだね。",
    "<soft>[gentle, reassuring]怖かったね。[soft inhalation]もう大丈夫、私がそばにいるから。</soft>",
    "[wistful, breathy]あのころは、毎日が永遠に続くと思ってた。[soft breathy sigh]……懐かしいな。",
    "[exasperated]だから、何度言えばわかるの![soft sighing exhale][weary, resigned]……もういい、好きにして。",
    "[shouting]<forceful>いっけええええ!</forceful>[panting][breathless, strained]はあ、はあ……やった、届いた……!",
    "[breathy scoff]ふん、[confident, theatrical]面白い。ならば見せてみろ、<forceful>お前の覚悟とやらを!</forceful>",
    "[calm, measured narration]彼は足を止め、振り返った。[pause][cheerful and animated]「なあ、競争しようぜ!」[pause][calm, measured narration]返事を待たずに、もう走り出していた。",
    "[casual, conversational]で、その書類なんだけど、[sharp gasp][panicked, breathless]<fast>あっ、待って、提出って今日までじゃない?</fast>",
    "[cheerful and playful]なーんてね、冗談だよ。[pause][serious, hushed tone]……でも、半分は本気。",
    "[furious, shouting]<forceful>どうして黙ってたの!</forceful>[shaky inhale][tearful, trembling]……心配、したんだから。",
    "[serious, composed]では、結果を発表します。[brief pause][laughing through speech]……ごめん、だめだ、顔見たら笑っちゃう。",
    "<whisper>[hushed, breathy]ねえ、起きてる?</whisper>[pause][gentle, breathy]……なんだ、寝ちゃったのか。",
    "[weary, breathy]もう歩けない……[sharp inhale][cheerful and eager]えっ、アイス買ってくれるの?行く行く!",
    "[calm, contemplative]確かに、彼の言うことにも一理ある。[soft exhalation][slightly firmer]だが、それでも私は反対だ。",
    "[calm, composed]では、[soft inhalation]始めましょうか。",
    "[breathy sigh][weary, resigned]まったく、しょうがないなあ。",
    "[sharp gasp][startled, breathy]びっくりした……!いつからそこにいたの?",
    "[cheerful and playful]えへへ、[soft breathy giggle]ばれちゃった?",
    "[amused, smiling]なるほどね。[soft breathy chuckle]君らしい答えだ。",
    "[laughing]あははっ、[cheerful and animated]なにそれ、おかしすぎる!",
    "[sniffle][tearful, trembling]だって……[sobbing gasp]だって、ほんとに嬉しかったんだもん……",
    "[calm, measured narration]答えは、[long pause]<emphasis>ノー</emphasis>だった。",
    "[soft thinking hum][thoughtful, casual]そうだなあ、[brief pause]じゃあ、海にしようか。",
    "[long breathy yawn][sleepy, breathy]ふわあ……おはよう。もう朝?",
    "[deliberate throat clear][serious, composed]えー、それでは、開会の挨拶を申し上げます。",
    "[high-pitched startled shriek]きゃあっ![shaky gasp][flustered, breathless]む、虫!虫がいる!",
    "[tense, hushed]ここが、例の部屋……[audible gulp]本当に、開けるの?",
    "[coughing][weak, breathy]ごほっ、ごほっ……ごめん、ちょっと風邪気味で。",
    "[calm, matter-of-fact]締め切りは<emphasis>金曜日</emphasis>です。月曜日ではありません。",
    "<soft>[gentle, breathy]眠れないの?[soft inhalation]じゃあ、少しだけお話ししようか。</soft>",
    "[calm, reassuring]いいですか、<slow>ゆっくり、深く、</slow>息を吸ってください。",
    "[flustered, breathless]<fast>ごめんごめんごめん、今すぐ行くから!</fast>あと五分だけ待ってて!",
    "[stern, commanding]何度でも言う。<forceful>絶対に、あきらめるな!</forceful>",
    "[calm, matter-of-fact]私が頼んだのは<stress>赤</stress>で、青じゃないんです。",
    "[cheerful and reassuring]よく頑張ったね!<soft>……本当に、えらいよ。</soft>",
    "<soft>[weary, resigned]<slow>全部、もう、</slow>どうでもよくなっちゃった。[soft breathy sigh]<emphasis>ほんの少し</emphasis>だけ、休ませて。</soft>",
    "[urgent, commanding]<forceful><fast>逃げろ、早く!</fast>橋が<emphasis>落ちる</emphasis>ぞ!</forceful>",
    "<whisper>[gentle, intimate]こんばんは。[soft inhale]今日も一日、よく頑張りましたね。</whisper>",
    "<soft>[gentle, breathy]それじゃあ、耳かき、はじめていきますね。[soft inhalation]<slow>力を抜いて、</slow>楽にしていてください。[soft breathy exhale]</soft>",
    "<whisper>[tender, breathy]<slow>目を閉じて……[long pause]ゆっくり、息を吐いて……</slow>[soft breathy exhalation]そう、上手。</whisper>",
    "<soft>[affectionate, breathy]お疲れさま。[soft inhale]ほら、こっちにおいで。[breathy sigh]頭、なでてあげる。</soft>",
    "<whisper>[gentle, soothing]<slow>じゅう……きゅう……はち……</slow>[soft inhale]だんだん、まぶたが重くなってきます。</whisper>",
    "[soft breathy giggle]<soft>[playful, teasing, breathy]あれ、顔が赤いよ?[soft inhale]もしかして、照れてるの?</soft>",
    "<soft>[sleepy, breathy]ん……[soft nasal hum]おはよう。[long breathy yawn]あと五分だけ、このままでいさせて……</soft>",
    "<soft>[tender, breathy]泣いてもいいんだよ。[soft inhalation]<slow>ずっと、</slow>ここにいるから。[soft breathy sigh]</soft>",
    "<whisper>[breathy, intimate]ねえ、聞こえる?[audible breath]こんなに近くで話すの、はじめてだね。[soft breathy giggle]</whisper>",
    "[shy, breathy]あ、んっ……[sharp gasp]そこ、だめ……[breathy moan][breathy, pleading]声、出ちゃうから……",
    "[breathy, flustered]ま、待って……[shaky gasp]まだ、心の準備が……[soft breathy moan]んんっ……",
    "[breathless, trembling]はあっ、はあっ……[sharp gasp]もう、だめ……[breathy, pleading]<emphasis>お願い</emphasis>、やめないで……[shaky breathy exhale]",
    "[breathy, trembling, overwhelmed]あっ、あっ、んんっ……![sharp gasp]だめ、もう、<forceful>いっちゃう……っ!</forceful>[high-pitched breathy moan][panting]",
    "[playful, teasing, breathy]あれ、もう我慢できないの?[soft breathy giggle]<soft>[breathy, intimate]しょうがないなあ……いいよ、おいで。</soft>",
    "[calm, reflective narrative tone]駅前の時計台は、私が生まれるずっと前から、五分だけ遅れている。[pause]町の人は誰もそれを直そうとしない。待ち合わせには五分遅れて来るのが、この町の礼儀だからだ。[soft inhalation]けれど、あの日だけは違った。[brief pause]<slow>時計は、ぴたりと正しい時刻を指していた。</slow>[long pause][serious, composed narrative tone]そしてその朝、彼女は町からいなくなった。[soft exhalation]鞄ひとつと、<emphasis>書きかけの地図</emphasis>だけを持って。",
    "[casual, conversational]はい、というわけで今週も始まりました。[soft inhalation]いやあ、急に寒くなりましたね。[breathy chuckle]僕、先週まで半袖で過ごしてたんですけど、さすがに昨日、<emphasis>押し入れの奥から</emphasis>こたつを出しました。[brief pause][thoughtful, conversational]で、こたつって、出した瞬間に生活が変わるじゃないですか。[drawn-out thinking hum]なんていうか、[brief pause]<fast>もう全部こたつの中で済ませたくなる</fast>んですよね。[light chuckle][amused, smiling tone]今日の収録も、実はこたつからお届けしています。",
    "<soft>[gentle, breathy]今日は、眠れるまでそばにいますね。[soft inhalation]まずは、肩の力を抜いて。[soft breathy exhale]<slow>吸って……[long pause]吐いて……</slow>[soft breathy sigh]そう、とっても上手です。[pause][tender, breathy]今日あったことは、いったん全部、枕の横に置いておきましょう。[soft inhale]明日の朝、また拾えばいいんですから。[soft breathy giggle]<slow>だんだん、体があたたかくなってきます。</slow>[long pause]おやすみなさい。[soft breathy exhalation]</soft>",
    "[cheerful and animated]ねえ聞いて、今日ね、帰り道で<emphasis>すっごく</emphasis>大きな虹を見たの![quick breath]写真撮ろうと思ったんだけど、[flustered, stammering]あ、あれ、スマホ、どこだっけ……[sharp gasp][panicked, breathless]<fast>うそ、ない、ないない!</fast>[shaky inhale][tearful, trembling]どうしよう、あの中に、おばあちゃんとの写真、全部入ってるのに……[sniffle][pause][hesitant]……え?[brief pause]ポケットの、中?[long breathy exhale][flustered and defensive]し、知ってたし!ちょっと確かめただけだもん!",
    "[calm, measured narration]老人は、火のそばに腰を下ろすと、ゆっくりと語りはじめた。[pause][weary, breathy]「わしが若いころ、この森には、<emphasis>声を盗む鳥</emphasis>がおってな」[pause][calm, measured narration]子どもたちは顔を見合わせた。[brief pause][curious]「声を盗まれたら、どうなるの?」[pause][serious, hushed tone]<slow>「二度と、自分の名前を呼べなくなる」</slow>[long pause][calm, measured narration]薪がはぜる音だけが、しばらく部屋に残った。[soft exhalation]その夜、誰も、口笛を吹こうとはしなかった。",
    "[soft exhale][weary, breathy]もう、いいよ。",
    "<forceful>こっちが<emphasis>どれだけ</emphasis>…</forceful>",
    "[furious, shouting]<forceful>ふざけるな!</forceful>",
    "[coughing]ごほっ、ごほっ",
    "[laughing]あははは!",
    "[wet kissing sound]ちゅっ",
];

/// Style Caption examples for the GUI dropdown: `(apply, display)` slices in parallel order.
/// `apply` is always official Japanese caption text (14 JA originals + JA translations of 10 EN originals).
/// `display` is translated into the selected UI language (JA/EN/ZH-Hans/ZH-Hant/FR/ES); Japanese and English are never mixed in one menu.
pub fn style_caption_examples_for_lang(lang: usize) -> (&'static [&'static str], &'static [&'static str]) {
    let display: &'static [&'static str] = match lang {
        0 => &STYLE_CAPTION_EXAMPLES_DISPLAY_JA[..],
        1 => &STYLE_CAPTION_EXAMPLES_DISPLAY_EN[..],
        2 => &STYLE_CAPTION_EXAMPLES_DISPLAY_ZH_HANS[..],
        3 => &STYLE_CAPTION_EXAMPLES_DISPLAY_ZH_HANT[..],
        4 => &STYLE_CAPTION_EXAMPLES_DISPLAY_FR[..],
        _ => &STYLE_CAPTION_EXAMPLES_DISPLAY_ES[..],
    };
    (&STYLE_CAPTION_EXAMPLES_APPLY[..], display)
}

/// Voice Caption examples for the GUI dropdown: `(apply, display)` slices in parallel order.
/// `apply` is always official Japanese caption text (14 JA originals + JA translations of 6 EN originals).
/// `display` is translated into the selected UI language (JA/EN/ZH-Hans/ZH-Hant/FR/ES); Japanese and English are never mixed in one menu.
pub fn voice_caption_examples_for_lang(lang: usize) -> (&'static [&'static str], &'static [&'static str]) {
    let display: &'static [&'static str] = match lang {
        0 => &VOICE_CAPTION_EXAMPLES_DISPLAY_JA[..],
        1 => &VOICE_CAPTION_EXAMPLES_DISPLAY_EN[..],
        2 => &VOICE_CAPTION_EXAMPLES_DISPLAY_ZH_HANS[..],
        3 => &VOICE_CAPTION_EXAMPLES_DISPLAY_ZH_HANT[..],
        4 => &VOICE_CAPTION_EXAMPLES_DISPLAY_FR[..],
        _ => &VOICE_CAPTION_EXAMPLES_DISPLAY_ES[..],
    };
    (&VOICE_CAPTION_EXAMPLES_APPLY[..], display)
}

/// One autocomplete suggestion for the tag helper.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TagSuggestion {
    /// Text shown in the suggestion list.
    pub label: String,
    /// Text that replaces the word being typed.
    pub insert: String,
    /// Frequency tier 1..3 for free-form descriptions.
    pub tier: Option<u8>,
    /// Number of characters to move the caret back after the insertion.
    pub cursor_back: usize,
}

fn tag_rows() -> &'static [(&'static str, u8)] {
    static ROWS: std::sync::OnceLock<Vec<(&'static str, u8)>> = std::sync::OnceLock::new();
    ROWS.get_or_init(|| {
        let mut rows: Vec<(&'static str, u8)> = include_str!("../assets/tags.csv")
            .lines()
            .skip(1)
            .filter_map(|line| {
                let (tag, tier) = line.rsplit_once(',')?;
                let tier: u8 = tier.trim().parse().ok()?;
                if (1..=3).contains(&tier) && !tag.is_empty() {
                    Some((tag, tier))
                } else {
                    None
                }
            })
            .collect();
        rows.sort_by(|a, b| {
            a.1.cmp(&b.1)
                .then(a.0.chars().count().cmp(&b.0.chars().count()))
                .then(a.0.cmp(b.0))
        });
        rows
    })
}

/// Free-form tag suggestions for `query`, ordered and limited like the official Gradio UI:
/// most common tier first, then shorter, then alphabetical; prefix matches before inner ones.
pub fn freeform_tag_suggestions(query: &str, limit: usize) -> Vec<(&'static str, u8)> {
    let query = query.trim().to_ascii_lowercase();
    if query.is_empty() {
        return TAG_STARTERS.iter().map(|t| (*t, 1u8)).collect();
    }
    let mut out: Vec<(&'static str, u8)> = Vec::new();
    for (tag, tier) in tag_rows() {
        if tag.starts_with(query.as_str()) {
            out.push((tag, *tier));
            if out.len() >= limit {
                return out;
            }
        }
    }
    let needle = format!(" {query}");
    for (tag, tier) in tag_rows() {
        if !tag.starts_with(query.as_str()) && tag.contains(needle.as_str()) {
            out.push((tag, *tier));
            if out.len() >= limit {
                return out;
            }
        }
    }
    out
}

/// Suggestions for the text box's tag helper. `text` is the full text, `word_start`/`word_end`
/// are the char range that egui's completion popup replaces (the text between the last
/// boundary char `[ ] , < > newline` and the caret).
pub fn tag_suggestions(text: &str, word_start: usize, word_end: usize, limit: usize) -> Vec<TagSuggestion> {
    let chars: Vec<char> = text.chars().collect();
    let caret = word_end.min(chars.len());
    let ws = word_start.min(caret);
    let word: String = chars[ws..caret].iter().collect();

    // Free-form context: an unclosed '[' before the caret on the same line.
    if let Some(open_i) = chars[..caret].iter().rposition(|c| *c == '[') {
        let closed = chars[open_i + 1..caret].iter().any(|c| *c == ']');
        if !closed {
            let inner: String = chars[open_i + 1..caret].iter().collect();
            if !inner.contains('\n') {
                let after_comma = inner.rsplit(',').next().unwrap_or("");
                if word == after_comma {
                    let trimmed = word.trim_start();
                    let lead: String = word[..word.len() - trimmed.len()].to_string();
                    let query = trimmed.to_ascii_lowercase();
                    let closed_ahead = chars[caret..]
                        .iter()
                        .take_while(|c| **c != '[' && **c != '\n')
                        .any(|c| *c == ']');
                    let suffix = if closed_ahead { "" } else { "]" };
                    let mut out = Vec::new();
                    for (tag, tier) in freeform_tag_suggestions(&query, limit) {
                        out.push(TagSuggestion {
                            label: tag.to_string(),
                            insert: format!("{lead}{tag}{suffix}"),
                            tier: Some(tier),
                            cursor_back: if closed_ahead { 0 } else { 1 },
                        });
                    }
                    if out.len() == 1 && out[0].label == query {
                        return Vec::new();
                    }
                    return out;
                }
            }
        }
    }

    // Scoped tag context: "<" or "</" right before the word at the caret.
    if ws > 0 && chars[ws - 1] == '<' {
        let mut out = Vec::new();
        if let Some(rest) = word.strip_prefix('/') {
            if rest.chars().all(|c| c.is_ascii_lowercase()) {
                for name in SCOPED_TAGS.iter().filter(|n| n.starts_with(rest)) {
                    out.push(TagSuggestion {
                        label: format!("</{name}>"),
                        insert: format!("/{name}>"),
                        tier: None,
                        cursor_back: 0,
                    });
                }
            }
        } else if word.chars().all(|c| c.is_ascii_lowercase()) {
            for name in SCOPED_TAGS.iter().filter(|n| n.starts_with(&word)) {
                let close = format!("</{name}>");
                out.push(TagSuggestion {
                    label: format!("<{name}>…</{name}>"),
                    insert: format!("{name}>{close}"),
                    tier: None,
                    cursor_back: close.chars().count(),
                });
            }
        }
        return out;
    }
    Vec::new()
}

/// A problem found in the inline tag markup of a line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TagIssue {
    /// `<foo>` / `</foo>` that is not one of [`SCOPED_TAGS`].
    UnknownScoped(String),
    /// `<soft>` that is never closed (by the official specification it applies to the rest of the text).
    Unclosed(String),
    /// `</soft>` without an opening tag.
    UnexpectedClose(String),
    /// A closing tag that does not match the innermost open scoped tag.
    MismatchedClose { open: String, found: String },
}

fn char_to_byte(text: &str, char_index: usize) -> usize {
    text.char_indices()
        .nth(char_index)
        .map(|(b, _)| b)
        .unwrap_or(text.len())
}

fn is_word_tag_name(name: &str) -> bool {
    let mut chars = name.chars();
    match chars.next() {
        Some(c) if c.is_ascii_alphabetic() => {}
        _ => return false,
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}

/// Check the `<...>` tokens of a line and report problems with scoped tags, in input order.
/// Free-form `[...]` tags are never reported and never cause problems.
pub fn tag_issues(text: &str) -> Vec<TagIssue> {
    let mut issues = Vec::new();
    let mut stack: Vec<String> = Vec::new();
    let mut i = 0usize;
    while i < text.len() {
        if let Some(end) = tag_end_at(text, i) {
            let tok = &text[i..end];
            if tok.starts_with('<') {
                let inner = &tok[1..tok.len() - 1];
                if let Some(raw_name) = inner.strip_prefix('/') {
                    let trimmed = raw_name.trim();
                    if is_word_tag_name(trimmed) {
                        if raw_name != trimmed || !SCOPED_TAGS.contains(&trimmed) {
                            issues.push(TagIssue::UnknownScoped(format!("</{raw_name}>")));
                        } else if let Some(pos) = stack.iter().rposition(|n| n == trimmed) {
                            // Tags opened inside the matched one are still open: report the
                            // innermost mismatch and every remaining skipped open tag.
                            let inner: Vec<String> = stack.split_off(pos + 1);
                            if let Some(innermost) = inner.last() {
                                issues.push(TagIssue::MismatchedClose {
                                    open: innermost.clone(),
                                    found: trimmed.to_string(),
                                });
                                for open in inner.iter().rev().skip(1) {
                                    issues.push(TagIssue::Unclosed(open.clone()));
                                }
                            }
                            stack.pop();
                        } else {
                            issues.push(TagIssue::UnexpectedClose(trimmed.to_string()));
                        }
                    }
                } else {
                    let name = inner.trim();
                    if is_word_tag_name(name) {
                        if inner == name && SCOPED_TAGS.contains(&name) {
                            stack.push(name.to_string());
                        } else {
                            issues.push(TagIssue::UnknownScoped(format!("<{inner}>")));
                        }
                    }
                }
            }
            i = end;
        } else {
            i += text[i..].chars().next().unwrap().len_utf8();
        }
    }
    for name in stack {
        issues.push(TagIssue::Unclosed(name));
    }
    issues
}

/// True when `text` contains at least one `[...]` or `<...>` tag token.
pub fn has_any_tag(text: &str) -> bool {
    let mut i = 0usize;
    while i < text.len() {
        if tag_end_at(text, i).is_some() {
            return true;
        }
        i += text[i..].chars().next().unwrap().len_utf8();
    }
    false
}

/// Wrap the selected character range with `open` + selection + `close`. With a collapsed
/// selection, insert `open` + `close` and return the cursor between them; with a selection,
/// return the cursor after `close` (the official tag button behavior). Returns the new text
/// and the resulting character cursor position.
pub fn wrap_selection_with_pair(
    text: &str,
    sel: Option<(usize, usize)>,
    open: &str,
    close: &str,
) -> (String, usize) {
    let char_count = text.chars().count();
    let (a, b) = match sel {
        Some((a, b)) => {
            let (a, b) = if a <= b { (a, b) } else { (b, a) };
            (a.min(char_count), b.min(char_count))
        }
        None => (char_count, char_count),
    };
    let open_len = open.chars().count();
    let close_len = close.chars().count();
    let mut out = String::with_capacity(text.len() + open.len() + close.len());
    if a == b {
        let byte = char_to_byte(text, a);
        out.push_str(&text[..byte]);
        out.push_str(open);
        out.push_str(close);
        out.push_str(&text[byte..]);
        (out, a + open_len)
    } else {
        let start = char_to_byte(text, a);
        let end = char_to_byte(text, b);
        out.push_str(&text[..start]);
        out.push_str(open);
        out.push_str(&text[start..end]);
        out.push_str(close);
        out.push_str(&text[end..]);
        (out, b + open_len + close_len)
    }
}

/// Wrap the selected character range with `<tag>...</tag>` (see [`wrap_selection_with_pair`]).
pub fn wrap_selection_with_tag(text: &str, sel: Option<(usize, usize)>, tag: &str) -> (String, usize) {
    wrap_selection_with_pair(text, sel, &format!("<{tag}>"), &format!("</{tag}>"))
}

/// A matched scoped-tag pair (`<name>...</name>`) in character-index space.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScopedTagSpan {
    pub name: String,
    pub open_start: usize,
    pub open_end: usize,
    pub close_start: usize,
    pub close_end: usize,
}

fn scoped_tag_spans(text: &str) -> Vec<ScopedTagSpan> {
    let mut stack: Vec<(String, usize, usize)> = Vec::new();
    let mut spans = Vec::new();
    let mut i = 0usize;
    let mut char_i = 0usize;
    while i < text.len() {
        if let Some(end) = tag_end_at(text, i) {
            let tok = &text[i..end];
            let tok_chars = tok.chars().count();
            if let Some(inner) = tok.strip_prefix('<').and_then(|t| t.strip_suffix('>')) {
                if let Some(closing) = inner.strip_prefix('/') {
                    if SCOPED_TAGS.contains(&closing) {
                        if let Some(pos) = stack.iter().rposition(|(n, _, _)| n == closing) {
                            let (name, open_start, open_end) = stack.remove(pos);
                            spans.push(ScopedTagSpan {
                                name,
                                open_start,
                                open_end,
                                close_start: char_i,
                                close_end: char_i + tok_chars,
                            });
                        }
                    }
                } else if SCOPED_TAGS.contains(&inner) {
                    stack.push((inner.to_string(), char_i, char_i + tok_chars));
                }
            }
            i = end;
            char_i += tok_chars;
        } else {
            let ch = text[i..].chars().next().unwrap();
            i += ch.len_utf8();
            char_i += 1;
        }
    }
    spans
}

/// The innermost scoped tag spanning `start..=end` (character indices), if any.
pub fn enclosing_scoped_tag(text: &str, start: usize, end: usize) -> Option<ScopedTagSpan> {
    let (start, end) = if start <= end { (start, end) } else { (end, start) };
    scoped_tag_spans(text)
        .into_iter()
        .filter(|sp| sp.open_start <= start && end <= sp.close_end)
        .min_by_key(|sp| sp.close_end - sp.open_start)
}

/// Scoped-tag button behavior: inside an enclosing scoped tag, the same tag removes it and a
/// different tag replaces it (keeping the content); otherwise wrap the selection/insert an empty pair.
pub fn toggle_or_replace_scoped_tag(text: &str, sel: Option<(usize, usize)>, tag: &str) -> (String, usize) {
    let chars: Vec<char> = text.chars().collect();
    let char_count = chars.len();
    let (start, end) = match sel {
        Some((a, b)) => {
            let (a, b) = if a <= b { (a, b) } else { (b, a) };
            (a.min(char_count), b.min(char_count))
        }
        None => (char_count, char_count),
    };
    if let Some(enc) = enclosing_scoped_tag(text, start, end) {
        let covers_span = start == end || (start <= enc.open_end && end >= enc.close_start);
        if covers_span {
            let inner_len = enc.close_start.saturating_sub(enc.open_end);
            let old_open_len = enc.open_end.saturating_sub(enc.open_start);
            if enc.name == tag {
                let mut out = String::new();
                out.extend(&chars[..enc.open_start]);
                out.extend(&chars[enc.open_end..enc.close_start]);
                out.extend(&chars[enc.close_end..]);
                let cursor = if start == end {
                    start
                        .saturating_sub(old_open_len)
                        .max(enc.open_start)
                        .min(enc.open_start + inner_len)
                } else {
                    enc.open_start + inner_len
                };
                return (out, cursor);
            }
            let new_open = format!("<{tag}>");
            let new_close = format!("</{tag}>");
            let new_open_len = new_open.chars().count();
            let mut out = String::with_capacity(text.len() + new_open.len() + new_close.len());
            out.extend(&chars[..enc.open_start]);
            out.push_str(&new_open);
            out.extend(&chars[enc.open_end..enc.close_start]);
            out.push_str(&new_close);
            out.extend(&chars[enc.close_end..]);
            let cursor = if start == end {
                let delta = new_open_len as isize - old_open_len as isize;
                let shifted = (start as isize + delta).max(0) as usize;
                shifted
                    .max(enc.open_start + new_open_len)
                    .min(enc.open_start + new_open_len + inner_len)
            } else {
                enc.open_start + new_open_len + inner_len
            };
            return (out, cursor);
        }
    }
    wrap_selection_with_tag(text, Some((start, end)), tag)
}

fn strip_scoped_and_free_tags(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut i = 0usize;
    while i < s.len() {
        if let Some(end) = tag_end_at(s, i) {
            let tok = &s[i..end];
            let remove = if tok.starts_with('[') {
                true
            } else if let Some(inner) = tok.strip_prefix('<').and_then(|t| t.strip_suffix('>')) {
                if let Some(name) = inner.strip_prefix('/') {
                    SCOPED_TAGS.contains(&name)
                } else {
                    SCOPED_TAGS.contains(&inner)
                }
            } else {
                false
            };
            if remove {
                i = end;
                continue;
            }
        }
        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// "Remove tag": strip scoped tags and `[...]` tags from the selection, or unwrap the enclosing
/// scoped tag / remove the `[...]` tag at the cursor when the selection is collapsed.
pub fn strip_tags_at(text: &str, sel: Option<(usize, usize)>) -> Option<(String, usize)> {
    let chars: Vec<char> = text.chars().collect();
    let char_count = chars.len();
    let (start, end) = match sel {
        Some((a, b)) => {
            let (a, b) = if a <= b { (a, b) } else { (b, a) };
            (a.min(char_count), b.min(char_count))
        }
        None => return None,
    };
    if start < end {
        let selected: String = chars[start..end].iter().collect();
        let cleaned = strip_scoped_and_free_tags(&selected);
        if cleaned != selected {
            let mut out = String::new();
            out.extend(&chars[..start]);
            out.push_str(&cleaned);
            out.extend(&chars[end..]);
            return Some((out, start + cleaned.chars().count()));
        }
    }
    if let Some(enc) = enclosing_scoped_tag(text, start, end) {
        let inner_len = enc.close_start.saturating_sub(enc.open_end);
        let old_open_len = enc.open_end.saturating_sub(enc.open_start);
        let mut out = String::new();
        out.extend(&chars[..enc.open_start]);
        out.extend(&chars[enc.open_end..enc.close_start]);
        out.extend(&chars[enc.close_end..]);
        let cursor = if start == end {
            start
                .saturating_sub(old_open_len)
                .max(enc.open_start)
                .min(enc.open_start + inner_len)
        } else {
            enc.open_start
        };
        return Some((out, cursor));
    }
    let mut i = 0usize;
    while i < text.len() {
        if let Some(end_b) = tag_end_at(text, i) {
            let tok = &text[i..end_b];
            if tok.starts_with('[') {
                let cstart = text[..i].chars().count();
                let cend = cstart + tok.chars().count();
                if cstart <= start && start <= cend {
                    let mut out = String::new();
                    out.push_str(&text[..i]);
                    out.push_str(&text[end_b..]);
                    return Some((out, cstart));
                }
            }
            i = end_b;
        } else {
            i += text[i..].chars().next().unwrap().len_utf8();
        }
    }
    None
}

/// Append a style sentence, separating with `。` only when the existing text does not already end
/// with sentence punctuation.
pub fn append_style_sentence(current: &mut String, extra: &str) {
    let extra = extra.trim();
    if extra.is_empty() {
        return;
    }
    let trimmed = current.trim_end();
    if trimmed.is_empty() {
        *current = extra.to_string();
        return;
    }
    let needs_sep = !matches!(
        trimmed.chars().last(),
        Some('。') | Some('.') | Some('！') | Some('!') | Some('？') | Some('?')
    );
    let mut out = trimmed.to_string();
    if needs_sep {
        out.push('。');
    }
    out.push_str(extra);
    *current = out;
}

fn char_seconds(ch: char) -> f64 {
    match ch {
        '。' | '！' | '？' | '!' | '?' => 0.38,
        '、' | '，' | ',' | ';' | '；' => 0.18,
        c if c.is_whitespace() => 0.0,
        c if ('\u{4e00}'..='\u{9fff}').contains(&c) => 0.38,
        c if c.is_ascii_digit() => 0.25,
        c if c.is_ascii_alphabetic() => 0.13,
        c if c.is_alphanumeric() => 0.16,
        c if !c.is_ascii() => 0.2,
        _ => 0.0,
    }
}

fn reading_seconds(reading: &str) -> f64 {
    reading.chars().map(char_seconds).sum()
}

/// Estimated spoken duration in seconds (pragmatic speech-rate heuristics).
pub fn estimate_seconds(text: &str, dict: &Dictionary, scale: f64) -> f64 {
    let rules = sorted_rules(dict);
    let mut total = 0.0;
    let mut i = 0;
    while i < text.len() {
        if let Some(end) = tag_end_at(text, i) {
            i = end;
            continue;
        }
        let rest = &text[i..];
        let mut matched = false;
        for (key, reading) in &rules {
            if rest.starts_with(key) {
                total += reading_seconds(reading);
                i += key.len();
                matched = true;
                break;
            }
        }
        if matched {
            continue;
        }
        let ch = rest.chars().next().unwrap();
        total += char_seconds(ch);
        i += ch.len_utf8();
    }
    (total * scale * 10.0).round() / 10.0
}

#[derive(Clone)]
struct Unit {
    raw: String,
    reading: String,
    is_tag: bool,
}

fn build_units(text: &str, dict: &Dictionary) -> Vec<Unit> {
    let rules = sorted_rules(dict);
    let mut units = Vec::new();
    let mut i = 0;
    while i < text.len() {
        if let Some(end) = tag_end_at(text, i) {
            let raw = &text[i..end];
            units.push(Unit {
                raw: raw.to_string(),
                reading: String::new(),
                is_tag: true,
            });
            i = end;
            continue;
        }
        let rest = &text[i..];
        let mut matched = false;
        for (key, reading) in &rules {
            if rest.starts_with(key) {
                units.push(Unit {
                    raw: key.to_string(),
                    reading: reading.to_string(),
                    is_tag: false,
                });
                i += key.len();
                matched = true;
                break;
            }
        }
        if matched {
            continue;
        }
        let ch = rest.chars().next().unwrap();
        units.push(Unit {
            raw: ch.to_string(),
            reading: ch.to_string(),
            is_tag: false,
        });
        i += ch.len_utf8();
    }
    units
}

/// Token count measured by the target model's tokenizer (tags included).
pub type TokenCounter<'a> = &'a dyn Fn(&str) -> Result<usize, String>;

/// Whether one pass of text fits the model's limits: token limit (when known) and duration
/// limit (`max_seconds`). Text that fits is never split.
pub fn fits_model_limits(
    text: &str,
    dict: &Dictionary,
    scale: f64,
    max_tokens: usize,
    max_seconds: f64,
    count_tokens: Option<TokenCounter<'_>>,
) -> Result<bool, String> {
    if text.trim().is_empty() {
        return Ok(true);
    }
    if max_tokens > 0 {
        if let Some(counter) = count_tokens {
            if counter(text)? > max_tokens {
                return Ok(false);
            }
        }
    }
    let reading_text = apply_dictionary_preserving_tags(text, dict);
    Ok(estimate_seconds(&reading_text, dict, scale) <= max_seconds + 1e-6)
}

fn find_complete_tag_end(text: &str, start: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    let rest = &text[start..];
    match bytes.get(start)? {
        b'[' => {
            let mut offset = 1usize;
            for ch in rest[1..].chars() {
                if ch == '[' {
                    return None;
                }
                if ch == ']' {
                    return Some(start + offset + 1);
                }
                offset += ch.len_utf8();
            }
            None
        }
        b'<' => {
            let mut offset = 1usize;
            for ch in rest[1..].chars() {
                if ch == '<' {
                    return None;
                }
                if ch == '>' {
                    return Some(start + offset + 1);
                }
                offset += ch.len_utf8();
            }
            None
        }
        _ => None,
    }
}

fn strip_outer_brackets(mut text: &str) -> &str {
    loop {
        let mut chars = text.chars();
        let Some(first) = chars.next() else { break };
        let Some(last) = text.chars().next_back() else { break };
        if text.chars().count() < 2 {
            break;
        }
        let expected_close = match first {
            '「' => Some('」'),
            '『' => Some('』'),
            '（' => Some('）'),
            '【' => Some('】'),
            '(' => Some(')'),
            _ => None,
        };
        let Some(close) = expected_close else { break };
        if last != close {
            break;
        }
        let mut depth = 0i32;
        let mut encloses_all = true;
        let len = text.len();
        for (idx, ch) in text.char_indices() {
            if ch == first {
                depth += 1;
            } else if ch == close {
                depth -= 1;
            }
            if depth == 0 && idx + ch.len_utf8() < len {
                encloses_all = false;
                break;
            }
        }
        if encloses_all && depth == 0 {
            text = &text[first.len_utf8()..len - close.len_utf8()];
        } else {
            break;
        }
    }
    text
}

/// Normalize reading text identically to official `irodori_tts.text_normalization.normalize_text`.
/// When `preserve_tags` is true, complete `[...]` and `<...>` annotation tags are protected
/// across whole-text normalization and restored verbatim.
pub fn normalize_text(text: &str, preserve_tags: bool) -> String {
    use unicode_normalization::UnicodeNormalization;

    let mut marker = '\u{E000}';
    let mut tags: Vec<String> = Vec::new();
    let working = if preserve_tags {
        while text.contains(marker) {
            let next = (marker as u32).saturating_add(1);
            marker = char::from_u32(next).unwrap_or('\u{F8FF}');
            if marker == '\u{F8FF}' {
                break;
            }
        }
        let mut protected = String::with_capacity(text.len());
        let mut i = 0usize;
        while i < text.len() {
            if let Some(end) = find_complete_tag_end(text, i) {
                let idx = tags.len();
                tags.push(text[i..end].to_string());
                protected.push(marker);
                protected.push_str(&idx.to_string());
                protected.push(marker);
                i = end;
            } else {
                let ch = text[i..].chars().next().unwrap();
                protected.push(ch);
                i += ch.len_utf8();
            }
        }
        protected
    } else {
        text.to_string()
    };

    // SIMPLE_REPLACE_MAP
    let s = working
        .replace('\t', " ")
        .replace(r"\[n\]", "")
        .replace("[n]", "")
        .replace('　', " ")
        .replace('？', "?")
        .replace('！', "!")
        .replace('♥', "♡")
        .replace('●', "○")
        .replace('◯', "○")
        .replace('〇', "○");

    // REGEX_REPLACE_MAP
    let mut mapped = String::with_capacity(s.len());
    let mut ellipsis_run = 0usize;
    for ch in s.chars() {
        if ch == '…' {
            ellipsis_run += 1;
            if ellipsis_run <= 2 {
                mapped.push('…');
            }
            continue;
        }
        ellipsis_run = 0;
        match ch {
            '▼' | '♀' | '♂' | '《' | '》' | '≪' | '≫' | '\u{E63E}' | '①' | '②' | '③'
            | '④' | '⑤' | '⑥' | '\u{23AF}' | '\u{23E4}' | '\u{2500}' | '\u{2501}' => {}
            '\u{02D7}' | '\u{2010}' | '\u{2011}' | '\u{2012}' | '\u{2043}' | '\u{2212}' => {
                mapped.push('-');
            }
            '\u{2015}' | '\u{2E3A}' | '\u{2E3B}' => mapped.push('—'),
            '\u{FF5E}' | '\u{301C}' => mapped.push('ー'),
            _ => mapped.push(ch),
        }
    }

    let stripped = strip_outer_brackets(&mapped);
    let mut out: String = stripped.nfkc().collect();
    out = out.replace("...", "…").replace("..", "…");

    if preserve_tags {
        for (idx, tag) in tags.iter().enumerate() {
            let needle = format!("{marker}{idx}{marker}");
            out = out.replace(&needle, tag);
        }
    }
    out
}

/// Split only when the text exceeds the model's token or duration limit, never into
/// arbitrary 50-second pieces. Prefers natural boundaries outside quotes and outside
/// scoped tags (matching official `text_normalization.split_long_text` priority rules).
/// Plain text is lossless and scoped tags are only split if no outer break fits.
pub fn split_for_model_limits(
    text: &str,
    dict: &Dictionary,
    scale: f64,
    max_tokens: usize,
    max_seconds: f64,
    count_tokens: Option<TokenCounter<'_>>,
) -> Result<Vec<String>, String> {
    if fits_model_limits(text, dict, scale, max_tokens, max_seconds, count_tokens)? {
        return Ok(vec![text.to_string()]);
    }
    #[derive(Clone)]
    struct Piece {
        raw: String,
        sec: f64,
        scope_after: usize,
        rank: u8,
    }
    let units = build_units(text, dict);
    let mut pieces: Vec<Piece> = Vec::with_capacity(units.len());
    let mut scope_depth = 0usize;
    let mut quote_depth = 0usize;
    let mut after_delivery_tag = false;
    for (idx, unit) in units.iter().enumerate() {
        let amount = if unit.is_tag { 0.0 } else { reading_seconds(&unit.reading) };
        let next_is_space = units
            .get(idx + 1)
            .map(|u| !u.is_tag && u.raw.chars().all(char::is_whitespace))
            .unwrap_or(false);
        let prev_is_space = idx > 0
            && !units[idx - 1].is_tag
            && units[idx - 1].raw.chars().all(char::is_whitespace);
        let next_is_non_space = units
            .get(idx + 1)
            .map(|u| u.is_tag || !u.raw.chars().all(char::is_whitespace))
            .unwrap_or(false);

        let rank = if unit.is_tag {
            if unit.raw.starts_with("</") {
                scope_depth = scope_depth.saturating_sub(1);
                after_delivery_tag = false;
                if scope_depth == 0 { 4 } else { 5 }
            } else if unit.raw.starts_with('<') {
                scope_depth += 1;
                after_delivery_tag = false;
                5
            } else {
                // Keep [...] delivery/event tags attached to the following spoken words.
                after_delivery_tag = true;
                5
            }
        } else {
            let last_char = unit.raw.chars().next_back();
            let is_space = unit.raw.chars().all(char::is_whitespace);
            if after_delivery_tag && is_space {
                // Whitespace right after a delivery tag must not move the cut past the tag.
                5
            } else {
                after_delivery_tag = false;
                match last_char {
                    Some('「' | '『' | '（' | '(' | '【') if unit.raw.chars().count() == 1 => {
                        quote_depth += 1;
                        5
                    }
                    Some('"' | '\'')
                        if unit.raw.chars().count() == 1
                            && idx > 0
                            && prev_is_space
                            && next_is_non_space =>
                    {
                        quote_depth += 1;
                        5
                    }
                    Some('」' | '』' | '）' | ')' | '】' | '"' | '\'')
                        if unit.raw.chars().count() == 1 =>
                    {
                        quote_depth = quote_depth.saturating_sub(1);
                        // Closing quote belongs with the preceding sentence/phrase, keeping
                        // its inner-quote priority (1) rather than promoting to outer end (0).
                        if idx > 0 {
                            pieces[idx - 1].rank.min(4)
                        } else {
                            4
                        }
                    }
                    Some('。' | '！' | '？' | '!' | '?' | '…' | '\n') => {
                        if quote_depth == 0 { 0 } else { 1 }
                    }
                    Some('.') if next_is_space => {
                        // A decimal point (e.g. 3.14) is not a sentence end.
                        if quote_depth == 0 { 0 } else { 1 }
                    }
                    Some('、' | '，' | ',' | ';' | '；' | ':') => 2,
                    _ if is_space => 3,
                    _ => 4,
                }
            }
        };

        pieces.push(Piece {
            raw: unit.raw.clone(),
            sec: amount,
            scope_after: scope_depth,
            rank,
        });
    }
    let raw_of = |slice: &[Piece]| -> String {
        slice.iter().map(|p| p.raw.as_str()).collect()
    };
    let fits = |slice: &[Piece]| -> Result<bool, String> {
        let sec: f64 = slice.iter().map(|p| p.sec).sum::<f64>() * scale;
        if sec > max_seconds + 1e-6 {
            return Ok(false);
        }
        if max_tokens > 0 {
            if let Some(counter) = count_tokens {
                if counter(&raw_of(slice))? > max_tokens {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    };

    let wrap = |raw: &str, stack: &mut Vec<String>| -> String {
        let mut s = String::new();
        for name in stack.iter() {
            s.push_str(&format!("<{name}>"));
        }
        s.push_str(raw);
        let mut i = 0usize;
        while i < raw.len() {
            if let Some(end) = tag_end_at(raw, i) {
                let tok = &raw[i..end];
                if let Some(name) = tok.strip_prefix('<').and_then(|t| t.strip_suffix('>')) {
                    if let Some(close) = name.strip_prefix('/') {
                        if stack.last().map(|s| s.as_str()) == Some(close) {
                            stack.pop();
                        }
                    } else if SCOPED_TAGS.contains(&name) {
                        stack.push(name.to_string());
                    }
                }
                i = end;
            } else {
                let ch = raw[i..].chars().next().unwrap();
                i += ch.len_utf8();
            }
        }
        let mut closing = String::new();
        for name in stack.iter().rev() {
            closing.push_str(&format!("</{name}>"));
        }
        s.push_str(&closing);
        s
    };

    let pick_best = |from: usize, to: usize, require_outer: bool| -> Option<usize> {
        let elig = |idx: usize| -> bool {
            let p = &pieces[idx];
            (!require_outer || p.scope_after == 0) && p.rank < 5
        };
        let has_sentence_end = (from..to).any(|idx| elig(idx) && pieces[idx].rank <= 1);
        let window_start = if has_sentence_end {
            from
        } else {
            from + (to - from) / 2
        };
        let mut chosen: Option<(u8, usize)> = None;
        for idx in window_start..to {
            if !elig(idx) {
                continue;
            }
            let rank = pieces[idx].rank;
            if rank >= 4 {
                continue;
            }
            let better = match chosen {
                None => true,
                Some((best_rank, best_pos)) => {
                    rank < best_rank || (rank == best_rank && idx > best_pos)
                }
            };
            if better {
                chosen = Some((rank, idx));
            }
        }
        if let Some((_, idx)) = chosen {
            return Some(idx + 1);
        }
        // Fallback: earlier clause/space break before mid-window.
        for idx in from..window_start {
            if !elig(idx) {
                continue;
            }
            let rank = pieces[idx].rank;
            if rank >= 4 {
                continue;
            }
            let better = match chosen {
                None => true,
                Some((best_rank, best_pos)) => {
                    rank < best_rank || (rank == best_rank && idx > best_pos)
                }
            };
            if better {
                chosen = Some((rank, idx));
            }
        }
        if let Some((_, idx)) = chosen {
            return Some(idx + 1);
        }
        // Final fallback: furthest eligible boundary (keeps scoped spans intact when require_outer).
        (from..to).rev().find(|&idx| elig(idx)).map(|idx| idx + 1)
    };

    let mut out: Vec<String> = Vec::new();
    let mut stack: Vec<String> = Vec::new();
    let n = pieces.len();
    let mut start = 0usize;
    while start < n {
        // Find furthest piece end that fits within [start+1..=n] via binary search.
        let mut left = start + 1;
        let mut right = n;
        let mut best_end = start + 1;
        while left <= right {
            let mid = left + (right - left) / 2;
            if fits(&pieces[start..mid])? {
                best_end = mid;
                left = mid + 1;
            } else {
                right = mid - 1;
            }
        }
        let mut end = best_end;
        if best_end < n && best_end - start > 1 {
            // Strictly prefer cuts outside scoped tags; only fall back inside if a single
            // scoped span itself exceeds the model limit.
            if let Some(chosen) = pick_best(start, best_end, true)
                .or_else(|| pick_best(start, best_end, false))
            {
                end = chosen;
            }
        }
        if end <= start {
            end = start + 1;
        }
        let raw = raw_of(&pieces[start..end]);
        out.push(wrap(&raw, &mut stack));
        start = end;
    }
    Ok(out)
}

// ------------------------------------------------------------------------- exporting

pub fn safe_name(value: &str) -> String {
    let mut out: String = value
        .chars()
        .map(|c| match c {
            '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*' => '_',
            c if (c as u32) < 0x20 => '_',
            c => c,
        })
        .collect();
    out = out.trim().trim_end_matches('.').trim_end_matches(' ').to_string();
    if out.chars().count() > 100 {
        out = out.chars().take(100).collect::<String>().trim().to_string();
    }
    if out.is_empty() {
        out = t("音声").to_string();
    }
    let upper = out.to_ascii_uppercase();
    let base = upper.split('.').next().unwrap_or("");
    if matches!(base, "CON" | "PRN" | "AUX" | "NUL" | "COM1" | "COM2" | "COM3" | "COM4" | "COM5" | "COM6" | "COM7" | "COM8" | "COM9" | "LPT1" | "LPT2" | "LPT3" | "LPT4" | "LPT5" | "LPT6" | "LPT7" | "LPT8" | "LPT9") {
        out = format!("_{out}");
    }
    out
}

pub fn export_filename(settings: &Settings, card: &Card, voice_name: &str, ordinal: usize, date: &str) -> String {
    let pattern = if settings.custom_pattern {
        settings.pattern.as_str()
    } else {
        "$連番$_$話者名$_$日付$"
    };
    let plain = {
        let stripped = strip_tags(&card.text);
        let trimmed = stripped.trim();
        if trimmed.is_empty() {
            card.text.clone()
        } else {
            trimmed.chars().take(40).collect::<String>()
        }
    };
    let mut value = pattern.to_string();
    value = value.replace("$連番$", &format!("{ordinal:03}"));
    value = value.replace("$話者名$", voice_name);
    value = value.replace("$テキスト$", &plain);
    value = value.replace("$日付$", date);
    safe_name(&value)
}

pub struct ExportOutcome {
    pub path: PathBuf,
    pub txt: Option<PathBuf>,
    pub error: Option<String>,
}

/// Export rendered audio to the export folder (WAV copy, or MP3 via libmp3lame when
/// `settings.output_format == "mp3"`) with collision-free naming and an optional
/// sidecar `.txt` file with the card's original text.
pub fn export_audio(
    root: &Path,
    source: &Path,
    settings: &Settings,
    card: &Card,
    voice_name: &str,
    ordinal: usize,
    date: &str,
) -> Result<ExportOutcome, String> {
    let folder = settings.export_folder(root);
    if settings.custom_output && !folder.is_absolute() {
        return Err(t("保存先は絶対パスで指定してください。").to_string());
    }
    fs::create_dir_all(&folder).map_err(|e| trf!("保存先を作成できません: {}", e))?;
    if !source.is_file() {
        return Err(t("書き出す音声ファイルが見つかりません。").to_string());
    }
    let is_mp3 = settings.output_format == "mp3";
    let mp3_opts = crate::audio::Mp3Options::from_settings(settings);
    if is_mp3 {
        if crate::audio::find_ffmpeg(root).is_none() {
            return Err("ffmpeg not found. MP3 export requires ffmpeg with libmp3lame (set PATH, runtime/ffmpeg/bin or IRODORI_FFMPEG).".to_string());
        }
        let reader = hound::WavReader::open(source).map_err(|e| trf!("WAV を開けません {}: {}", source.display(), e))?;
        mp3_opts.validate_for_source(reader.spec().sample_rate)?;
    }
    let base = export_filename(settings, card, voice_name, ordinal, date);
    let ext = if is_mp3 { "mp3" } else { "wav" };
    let mut index = 0usize;
    let output_path = loop {
        let name = if index == 0 {
            base.clone()
        } else {
            format!("{base}_{index:03}")
        };
        let candidate = folder.join(format!("{name}.{ext}"));
        if candidate.with_extension("txt").exists() {
            index += 1;
            continue;
        }
        match fs::OpenOptions::new().write(true).create_new(true).open(&candidate) {
            Ok(mut dest) => {
                use std::io::Write;
                if is_mp3 {
                    let tmp_mp3 = folder.join(format!(".{name}.{}.enc.mp3", crate::store::uid()));
                    match crate::audio::encode_mp3_file(root, source, &tmp_mp3, &mp3_opts) {
                        Ok(_) => {
                            let bytes = match fs::read(&tmp_mp3) {
                                Ok(b) => b,
                                Err(e) => {
                                    let _ = fs::remove_file(&tmp_mp3);
                                    let _ = fs::remove_file(&candidate);
                                    return Err(trf!("音声を読み込めません: {}", e));
                                }
                            };
                            let _ = fs::remove_file(&tmp_mp3);
                            if let Err(e) = dest.write_all(&bytes) {
                                let _ = fs::remove_file(&candidate);
                                return Err(trf!("書き出しに失敗しました: {}", e));
                            }
                        }
                        Err(e) => {
                            let _ = fs::remove_file(&tmp_mp3);
                            let _ = fs::remove_file(&candidate);
                            return Err(e);
                        }
                    }
                } else {
                    let bytes = fs::read(source).map_err(|e| trf!("音声を読み込めません: {}", e))?;
                    dest.write_all(&bytes).map_err(|e| {
                        let _ = fs::remove_file(&candidate);
                        trf!("書き出しに失敗しました: {}", e)
                    })?;
                }
                break candidate;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                index += 1;
            }
            Err(e) => return Err(trf!("書き出しに失敗しました: {}", e)),
        }
    };
    let mut txt_path = None;
    let mut error = None;
    if settings.txt {
        let txt = output_path.with_extension("txt");
        match fs::OpenOptions::new().write(true).create_new(true).open(&txt) {
            Ok(mut f) => {
                use std::io::Write;
                let mut content = Vec::from([0xEFu8, 0xBB, 0xBF]);
                content.extend_from_slice(card.text.as_bytes());
                if f.write_all(&content).is_ok() {
                    txt_path = Some(txt);
                } else {
                    error = Some(t("WAVは保存済みですがTXT保存に失敗しました。").to_string());
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                if fs::read_to_string(&txt).map(|t| t.trim_start_matches('\u{feff}') == card.text).unwrap_or(false) {
                    txt_path = Some(txt);
                } else {
                    error = Some(t("TXTが同名で存在します。保存先を確認してください。").to_string());
                }
            }
            Err(e) => error = Some(trf!("WAVは保存済みですがTXT保存に失敗しました: {}", e)),
        }
    }
    Ok(ExportOutcome {
        path: output_path,
        txt: txt_path,
        error,
    })
}

#[derive(Debug, Clone)]
pub struct ResolvedVoiceForJob {
    pub voice: Voice,
    pub audio_path: PathBuf,
}

pub fn model_supports_voice_design(spec: &ModelSpec) -> bool {
    spec.supports_voice_design
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dictionary_skips_tags() {
        let mut d = Dictionary::new();
        d.insert("今日".to_string(), "きょう".to_string());
        let out = apply_dictionary_preserving_tags("[calm]今日は<soft>今日</soft>", &d);
        // Tag markup itself stays untouched; spoken words inside a scoped span are read text.
        assert_eq!(out, "[calm]きょうは<soft>きょう</soft>");
    }

    #[test]
    fn split_is_lossless_for_plain_text() {
        for text in [
            "あいうえお。".repeat(40),
            // Whitespace (spaces between English sentences/words) must survive splitting.
            "The quick brown fox jumps over the lazy dog. ".repeat(12),
            "こんにちは。 Hello world! これは テスト です。".repeat(10),
        ] {
            // ~47.2 s: fits the 60 s model limit, so never split.
            assert!(estimate_seconds(&text, &Dictionary::new(), 1.0) < 60.0);
            let parts = split_for_model_limits(&text, &Dictionary::new(), 1.0, 0, 60.0, None).unwrap();
            assert_eq!(parts, vec![text.clone()]);
            // Over a 15 s limit: split minimally with each chunk <= 15 s.
            let parts = split_for_model_limits(&text, &Dictionary::new(), 1.0, 0, 15.0, None).unwrap();
            assert!(parts.len() > 1);
            for p in &parts {
                assert!(estimate_seconds(p, &Dictionary::new(), 1.0) <= 15.0 + 1e-6);
            }
            assert_eq!(parts.concat(), text);
        }
    }

    #[test]
    fn split_balances_scoped_tags() {
        let text = format!("<soft>{}</soft>", "あ".repeat(300));
        let parts = split_for_model_limits(&text, &Dictionary::new(), 1.0, 0, 15.0, None).unwrap();
        assert!(parts.len() > 1);
        for part in &parts {
            assert_eq!(part.matches("<soft>").count(), part.matches("</soft>").count());
        }
        // Token-limit trigger alone (duration fits within 60 s).
        let short = "あいうえお。かきくけこ。";
        assert_eq!(short.chars().count(), 12);
        assert!(fits_model_limits(short, &Dictionary::new(), 1.0, 12, 60.0, Some(&|s: &str| Ok(s.chars().count()))).unwrap());
        assert!(!fits_model_limits(short, &Dictionary::new(), 1.0, 10, 60.0, Some(&|s: &str| Ok(s.chars().count()))).unwrap());
        let parts = split_for_model_limits(short, &Dictionary::new(), 1.0, 10, 60.0, Some(&|s: &str| Ok(s.chars().count()))).unwrap();
        assert_eq!(parts.len(), 2);
        for p in &parts {
            assert!(p.chars().count() <= 10);
        }
        assert_eq!(parts.concat(), short);
    }

    #[test]
    fn split_prefers_sentence_end_over_mid_sentence_cut() {
        // First sentence ends well inside the first window; ensure cut lands at the period, not mid-text.
        let text = format!("あいうえおかきくけこさしすせそ。{}", "なにぬねのはひふへほ".repeat(20));
        let parts = split_for_model_limits(&text, &Dictionary::new(), 1.0, 0, 10.0, None).unwrap();
        assert!(parts.len() > 1);
        assert!(parts[0].ends_with('。'), "first chunk should end at sentence punctuation: {:?}", parts[0]);
        assert_eq!(parts.concat(), text);
    }

    #[test]
    fn normalize_text_matches_official_rules() {
        // Preserves complete tags verbatim while normalizing surrounding text.
        assert_eq!(
            normalize_text("「　[soft sigh]ＡＢＣ１２３？　<whisper>Ｈｅｌｌｏ</whisper>！♥●◯〇▼①...」", true),
            " [soft sigh]ABC123? <whisper>Hello</whisper>!♡○○○…"
        );
        // Removes [n] / \[n\] markers when preserve_tags=false (matching official tag protection order).
        assert_eq!(normalize_text(r"テスト\[n\]文字[n]《注》─━", false), "テスト文字注");
        // With preserve_tags=true, complete [...] tags stay protected while decorative symbols are stripped.
        assert_eq!(normalize_text(r"テスト[soft]文字《注》─━", true), "テスト[soft]文字注");
        // Collapses 3+ ellipsis chars to two; converts ASCII runs afterwards.
        assert_eq!(normalize_text("あ…………い", true), "あ……い");
        assert_eq!(normalize_text("あ.........い", true), "あ………い");
        // Maps dashes and wave dashes.
        assert_eq!(normalize_text("a−b―c〜d～e", true), "a-b—cーdーe");
        // Strips outer brackets only when enclosing the entire text.
        assert_eq!(normalize_text("「おはよう」「こんばんは」", true), "「おはよう」「こんばんは」");
        assert_eq!(normalize_text("「「おはよう」」", true), "おはよう");
    }

    #[test]
    fn split_respects_quotes_decimals_and_delivery_tags() {
        let dict = Dictionary::new();
        // Outer sentence end must beat inner-quote sentence end.
        let quoted = format!("彼は言った。彼女は「了解しました。」と答えた。{}", "あいうえお".repeat(40));
        let parts = split_for_model_limits(&quoted, &dict, 1.0, 0, 12.0, None).unwrap();
        assert!(parts.len() > 1);
        assert!(parts[0].ends_with("答えた。") || parts[0].ends_with("言った。"), "unexpected cut: {:?}", parts[0]);
        assert_eq!(parts.concat(), quoted);

        // Decimal points (3.14) must not be treated as sentence ends.
        let dec = format!("Pi is 3.14159 and e is 2.71828. {}", "word ".repeat(60));
        let parts = split_for_model_limits(&dec, &dict, 1.0, 0, 10.0, None).unwrap();
        assert!(!parts[0].ends_with("3."), "must not split on decimal point: {:?}", parts[0]);
        assert!(!parts[0].ends_with("2."), "must not split on decimal point: {:?}", parts[0]);

        // Delivery tags must stay attached to their following words.
        let tagged = format!("{}[calm] 続きの文章です。{}", "あいうえお".repeat(10), "かきくけこ".repeat(40));
        let parts = split_for_model_limits(&tagged, &dict, 1.0, 0, 10.0, None).unwrap();
        assert!(!parts[0].trim_end().ends_with("[calm]"), "delivery tag detached: {:?}", parts[0]);

        // Outer cut preferred over cutting inside a scoped tag when one fits.
        let scoped = format!("最初の文です。<soft>{}</soft>{}", "あ".repeat(10), "い".repeat(200));
        let parts = split_for_model_limits(&scoped, &dict, 1.0, 0, 10.0, None).unwrap();
        assert!(parts[0].ends_with("最初の文です。") || !parts[0].contains("<soft>") || parts[0].contains("</soft>"));
    }

    #[test]
    fn generation_new_fields_defaults_and_validation() {
        let legacy: Generation = serde_json::from_str("{}").unwrap();
        assert!(legacy.split_long_text);
        assert_eq!(legacy.max_seconds, None);
        assert_eq!(legacy.max_ref_seconds, None);
        assert_eq!(legacy.max_text_len, None);
        assert_eq!(legacy.max_voice_len, None);
        assert_eq!(legacy.max_style_len, None);

        let mut g = Generation::default();
        g.max_seconds = Some(0.1);
        assert!(g.validate().is_err());
        g.max_seconds = Some(30.0);
        g.max_ref_seconds = Some(f64::NAN);
        assert!(g.validate().is_err());
        g.max_ref_seconds = Some(0.0);
        g.max_text_len = Some(0);
        assert!(g.validate().is_err());
        g.max_text_len = Some(512);
        assert!(g.validate().is_ok());
    }

    #[test]
    fn voice_effect_instruction_and_validation() {
        let mut fx = VoiceEffects::default();
        assert!(fx.instruction_suffix().is_empty());
        assert!(!fx.pause_adjust_active());
        assert!(!fx.pause_adjust_active());
        fx.joy = 0.8;
        fx.anger = 0.4;
        fx.sadness = 0.2;
        fx.intonation = 1.5;
        let suffix = fx.instruction_suffix();
        assert!(suffix.contains("喜び"));
        assert!(suffix.contains("怒り"));
        assert!(suffix.contains("悲しみ"));
        assert!(suffix.contains("抑揚"));
        fx.short_pause_ms = 200.0;
        assert!(fx.pause_adjust_active());
        let mut bad = VoiceEffects::default();
        bad.pitch = 3.0;
        assert!(bad.validate().is_err());
    }

    #[test]
    fn save_project_to_text_folder_uses_relative_sanitized_path() {
        let dir = std::env::temp_dir().join(format!("irodori_text_save_{}", uid()));
        fs::create_dir_all(&dir).unwrap();

        let mut p = Project::new();
        p.name = "テスト/台本:1".to_string();
        let saved = save_project_to_text_folder(&dir, &p).unwrap();
        let expected_dir = dir.join("outputs").join("text");
        assert_eq!(saved.parent(), Some(expected_dir.as_path()));
        assert_eq!(saved.file_name().and_then(|n| n.to_str()), Some("テスト_台本_1.json"));
        assert!(saved.is_file());
        let loaded: Project = serde_json::from_slice(&fs::read(&saved).unwrap()).unwrap();
        assert_eq!(loaded.id, p.id);
        assert_eq!(loaded.name, p.name);

        p.name = "..".to_string();
        let saved2 = save_project_to_text_folder(&dir, &p).unwrap();
        assert_eq!(saved2.parent(), Some(expected_dir.as_path()));

        p.name = "   ".to_string();
        let saved3 = save_project_to_text_folder(&dir, &p).unwrap();
        assert_eq!(saved3.parent(), Some(expected_dir.as_path()));
        let default_stem = safe_name(&t("無題の台本"));
        assert_eq!(
            saved3.file_name().and_then(|n| n.to_str()),
            Some(format!("{default_stem}.json").as_str())
        );

        for f in [&saved, &saved2, &saved3] {
            if f.is_file() {
                fs::remove_file(f).unwrap();
            }
        }
        fs::remove_dir(&expected_dir).unwrap();
        fs::remove_dir(dir.join("outputs")).unwrap();
        fs::remove_dir(&dir).unwrap();
    }

    #[test]
    fn safe_name_replaces_reserved_characters() {
        assert_eq!(safe_name("a/b:c*d?"), "a_b_c_d_");
        assert_eq!(safe_name("CON"), "_CON");
    }

    #[test]
    fn bundle_gap_seconds_setting_sanitized() {
        assert_eq!(Settings::default().bundle_gap_seconds, 0.0);
        let dir = std::env::temp_dir().join(format!("irodori_gap_cfg_{}", uid()));
        fs::create_dir_all(dir.join("config")).unwrap();
        fs::write(dir.join("config/settings.json"), b"{\"bundle_gap_seconds\": 99.0}").unwrap();
        assert_eq!(Settings::load(&dir).bundle_gap_seconds, 0.0);
        fs::write(dir.join("config/settings.json"), b"{\"bundle_gap_seconds\": 0.45}").unwrap();
        assert!((Settings::load(&dir).bundle_gap_seconds - 0.45).abs() < 1e-6);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn mp3_settings_defaults_and_sanitize() {
        let d = Settings::default();
        assert_eq!(d.output_format, "wav");
        assert_eq!(d.mp3_mode, "vbr");
        assert_eq!(d.mp3_bitrate_kbps, 192);
        assert_eq!(d.mp3_vbr_quality, 0);
        assert_eq!(d.mp3_sample_rate, 0);
        assert_eq!(d.mp3_channels, 1);
        assert!(d.mp3_bit_reservoir);
        assert!(d.mp3_joint_stereo);

        let dir = std::env::temp_dir().join(format!("irodori_mp3_cfg_{}", uid()));
        fs::create_dir_all(dir.join("config")).unwrap();
        fs::write(
            dir.join("config/settings.json"),
            b"{\"output_format\":\"MP3\",\"mp3_mode\":\"CBR\",\"mp3_bitrate_kbps\":999,\"mp3_vbr_quality\":15,\"mp3_sample_rate\":12345,\"mp3_channels\":5}",
        )
        .unwrap();
        let loaded = Settings::load(&dir);
        assert_eq!(loaded.output_format, "mp3");
        assert_eq!(loaded.mp3_mode, "cbr");
        assert_eq!(loaded.mp3_bitrate_kbps, 192);
        assert_eq!(loaded.mp3_vbr_quality, 0);
        assert_eq!(loaded.mp3_sample_rate, 0);
        assert_eq!(loaded.mp3_channels, 1);

        // Legacy settings JSON without MP3 fields keeps WAV defaults.
        fs::write(dir.join("config/settings.json"), b"{\"auto_export\":true}").unwrap();
        let legacy = Settings::load(&dir);
        assert_eq!(legacy.output_format, "wav");
        assert_eq!(legacy.mp3_mode, "vbr");
        assert_eq!(legacy.chunk_pause_seconds, 0.0);
        // Out-of-range chunk_pause_seconds sanitizes to 0.0
        fs::write(dir.join("config/settings.json"), b"{\"chunk_pause_seconds\":9.0}").unwrap();
        assert_eq!(Settings::load(&dir).chunk_pause_seconds, 0.0);
        fs::write(dir.join("config/settings.json"), b"{\"chunk_pause_seconds\":0.3}").unwrap();
        assert!((Settings::load(&dir).chunk_pause_seconds - 0.3).abs() < 1e-6);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn generation_defaults_and_legacy_deserialization() {
        let mut g: Generation = serde_json::from_str("{}").unwrap();
        assert_eq!(g.t_schedule_mode, "linear");
        assert_eq!(g.effective_sway_coeff(), 0.0);
        assert_eq!(g.num_candidates, 1);
        assert_eq!(g.speaker_uncond_mode, "mask");
        assert!(g.trim_tail);
        assert_eq!(g.tail_window_size, 20);
        assert!((g.tail_std_threshold - 0.05).abs() < 1e-9);
        assert!((g.tail_mean_threshold - 0.1).abs() < 1e-9);
        assert!(g.validate().is_ok());

        g.t_schedule_mode = "sway".to_string();
        g.sway_coeff = -1.0;
        assert_eq!(g.effective_sway_coeff(), -1.0);
        g.duration_scale = 2.0;
        assert!(g.validate().is_ok());
        g.duration_scale = 2.1;
        assert!(g.validate().is_err());
        g.duration_scale = 1.0;
        g.speaker_kv_max_layers = Some(13);
        assert!(g.validate().is_err());
        g.speaker_kv_max_layers = Some(12);
        g.speaker_uncond_mode = "noise".to_string();
        assert!(g.validate().is_ok());

        let c: Card = serde_json::from_str(r#"{"text":"hi"}"#).unwrap();
        assert_eq!(c.speaker_mode, "voice");
    }

    #[test]
    fn tag_issues_reports_scoped_problems() {
        assert!(tag_issues("[calm, measured narration]こんにちは。<soft>やさしく</soft>").is_empty());
        assert!(tag_issues("a < b と 1 > 0 はタグではない").is_empty());
        assert_eq!(tag_issues("<Whisper>x</Whisper>"), vec![
            TagIssue::UnknownScoped("<Whisper>".to_string()),
            TagIssue::UnknownScoped("</Whisper>".to_string()),
        ]);
        assert_eq!(tag_issues("a<soft>b"), vec![TagIssue::Unclosed("soft".to_string())]);
        assert_eq!(tag_issues("a</soft>b"), vec![TagIssue::UnexpectedClose("soft".to_string())]);
        assert_eq!(tag_issues("<soft><fast>x</soft></fast>"), vec![
            TagIssue::MismatchedClose { open: "fast".to_string(), found: "soft".to_string() },
            TagIssue::UnexpectedClose("fast".to_string()),
        ]);
        assert_eq!(tag_issues("<soft><fast><slow>x</soft>"), vec![
            TagIssue::MismatchedClose { open: "slow".to_string(), found: "soft".to_string() },
            TagIssue::Unclosed("fast".to_string()),
        ]);
        assert_eq!(tag_issues("< soft >x"), vec![TagIssue::UnknownScoped("< soft >".to_string())]);
        assert_eq!(tag_issues("<soft >x"), vec![TagIssue::UnknownScoped("<soft >".to_string())]);
        assert!(has_any_tag("[pause]はい"));
        assert!(!has_any_tag("タグなしの文です"));
    }

    #[test]
    fn tag_wrap_and_style_helpers_use_char_indices() {
        let (text, cursor) = wrap_selection_with_tag("あいうえお", Some((1, 3)), "whisper");
        assert_eq!(text, "あ<whisper>いう</whisper>えお");
        assert_eq!(cursor, "あ<whisper>いう</whisper>".chars().count());
        let (text2, cursor2) = wrap_selection_with_tag("あいう", Some((2, 2)), "soft");
        assert_eq!(text2, "あい<soft></soft>う");
        assert_eq!(cursor2, 2 + "<soft>".chars().count());
        let mut style = String::new();
        append_style_sentence(&mut style, "落ち着いたナレーション。");
        assert_eq!(style, "落ち着いたナレーション。");
        append_style_sentence(&mut style, "明るく。");
        assert_eq!(style, "落ち着いたナレーション。明るく。");
        let mut style2 = "落ち着いた".to_string();
        append_style_sentence(&mut style2, "明るく");
        assert_eq!(style2, "落ち着いた。明るく");
        let (t, c) = wrap_selection_with_pair("あいう", Some((1, 2)), "[", "]");
        assert_eq!(t, "あ[い]う");
        assert_eq!(c, "あ[い]".chars().count());
        let (t, c) = wrap_selection_with_pair("あい", Some((1, 1)), "[", "]");
        assert_eq!(t, "あ[]い");
        assert_eq!(c, 2);
        let (t, c) = wrap_selection_with_pair("あい", None, "[", "]");
        assert_eq!(t, "あい[]");
        assert_eq!(c, 3);
    }

    #[test]
    fn official_scoped_tags_and_tag_dictionary() {
        assert_eq!(
            SCOPED_TAGS,
            ["whisper", "emphasis", "soft", "fast", "slow", "stress", "forceful"]
        );
        assert_eq!(TAG_STARTERS.len(), 12);
        assert_eq!(tag_rows().len(), 17425);
        let starters = freeform_tag_suggestions("", TAG_SUGGESTION_LIMIT);
        assert_eq!(starters.len(), 12);
        assert_eq!(starters[0], ("pause", 1));
        assert_eq!(starters[11], ("breathy", 1));

        let breath = freeform_tag_suggestions("breath", TAG_SUGGESTION_LIMIT);
        assert_eq!(breath[0].0, "breathy");
        assert!(breath.len() <= TAG_SUGGESTION_LIMIT);
        for pair in breath.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            assert!(
                (a.1, a.0.chars().count(), a.0) <= (b.1, b.0.chars().count(), b.0),
                "suggestion order broken: {a:?} before {b:?}"
            );
        }
        let pause = freeform_tag_suggestions("pause", TAG_SUGGESTION_LIMIT);
        assert_eq!(pause[0].0, "pause");
        assert_eq!(pause[1].0, "long pause");
    }

    #[test]
    fn tag_suggestions_follow_official_helper() {
        // Right after "[" the official starters are offered; the inserted text closes the bracket
        // and the caret goes before the appended "]".
        let s = tag_suggestions("[", 1, 1, TAG_SUGGESTION_LIMIT);
        assert_eq!(s.len(), 12);
        assert_eq!(s[0].label, "pause");
        assert_eq!(s[0].insert, "pause]");
        assert_eq!(s[0].cursor_back, 1);
        assert_eq!(s[0].tier, Some(1));

        let s = tag_suggestions("[cal", 1, 4, TAG_SUGGESTION_LIMIT);
        assert_eq!(s[0].label, "calm");
        assert_eq!(s[0].insert, "calm]");

        // Existing closing bracket ahead: do not add another "]", caret stays after the text.
        let s = tag_suggestions("[calm]", 1, 5, TAG_SUGGESTION_LIMIT);
        assert_eq!(s[0].insert, "calm");
        assert_eq!(s[0].cursor_back, 0);

        // Whitespace after the comma is preserved.
        let s = tag_suggestions("[calm, br", 6, 9, TAG_SUGGESTION_LIMIT);
        assert!(s[0].insert.starts_with(' '), "{:?}", s[0]);
        assert_eq!(s[0].label, "brisk");
        assert_eq!(s[0].insert, " brisk]");
        // When the typed word is the only match, the popup is suppressed (official behavior).
        let s = tag_suggestions("[zzzzzzzz", 1, 9, TAG_SUGGESTION_LIMIT);
        assert!(s.is_empty());

        // Scoped tags: official order, insert keeps the already typed "<" outside the word range.
        let s = tag_suggestions("<", 1, 1, TAG_SUGGESTION_LIMIT);
        assert_eq!(s.len(), 7);
        assert_eq!(s[0].label, "<whisper>…</whisper>");
        assert_eq!(s[0].insert, "whisper></whisper>");
        assert_eq!(s[0].cursor_back, "</whisper>".chars().count());
        assert_eq!(s[6].label, "<forceful>…</forceful>");
        let s = tag_suggestions("<s", 1, 2, TAG_SUGGESTION_LIMIT);
        assert_eq!(s.len(), 3);
        assert_eq!(s[0].label, "<soft>…</soft>");
        assert_eq!(s[1].label, "<slow>…</slow>");
        assert_eq!(s[2].label, "<stress>…</stress>");
        let s = tag_suggestions("</", 1, 2, TAG_SUGGESTION_LIMIT);
        assert_eq!(s.len(), 7);
        assert_eq!(s[0].label, "</whisper>");
        assert_eq!(s[0].insert, "/whisper>");

        // No tag context: nothing suggested.
        assert!(tag_suggestions("こんにちは", 0, 5, TAG_SUGGESTION_LIMIT).is_empty());
        assert!(tag_suggestions("plain text", 0, 10, TAG_SUGGESTION_LIMIT).is_empty());
    }

    #[test]
    fn official_caption_and_tag_examples_complete_and_not_mixed() {
        assert_eq!(STYLE_CAPTION_EXAMPLES_JA.len(), 14);
        assert_eq!(STYLE_CAPTION_EXAMPLES_EN.len(), 10);
        assert_eq!(VOICE_CAPTION_EXAMPLES_JA.len(), 14);
        assert_eq!(VOICE_CAPTION_EXAMPLES_EN.len(), 6);
        assert_eq!(OFFICIAL_TAG_TEXT_EXAMPLES.len(), 137);

        let is_ja_text = |s: &str| s.chars().any(|c| ('ぁ'..='ヿ').contains(&c) || ('一'..='龯').contains(&c));

        for (list, expect_ja) in [
            (&STYLE_CAPTION_EXAMPLES_JA[..], true),
            (&STYLE_CAPTION_EXAMPLES_EN[..], false),
            (&VOICE_CAPTION_EXAMPLES_JA[..], true),
            (&VOICE_CAPTION_EXAMPLES_EN[..], false),
        ] {
            for (i, ex) in list.iter().enumerate() {
                assert!(!ex.trim().is_empty() && *ex != "...");
                assert_eq!(is_ja_text(ex), expect_ja, "language mismatch in list: {ex}");
                assert!(!list[..i].contains(ex), "duplicate example: {ex}");
            }
        }

        // UI tables: 24 Style / 20 Voice in parallel apply+display order; apply is Japanese;
        // display is localized per UI language and never mixes kana into non-JA menus.
        assert_eq!(STYLE_CAPTION_EXAMPLES_APPLY.len(), 24);
        assert_eq!(VOICE_CAPTION_EXAMPLES_APPLY.len(), 20);
        let kana = |s: &str| s.chars().any(|c| ('\u{3041}'..='\u{30ff}').contains(&c));
        let style_displays: [&[&str]; 6] = [
            &STYLE_CAPTION_EXAMPLES_DISPLAY_JA[..],
            &STYLE_CAPTION_EXAMPLES_DISPLAY_EN[..],
            &STYLE_CAPTION_EXAMPLES_DISPLAY_ZH_HANS[..],
            &STYLE_CAPTION_EXAMPLES_DISPLAY_ZH_HANT[..],
            &STYLE_CAPTION_EXAMPLES_DISPLAY_FR[..],
            &STYLE_CAPTION_EXAMPLES_DISPLAY_ES[..],
        ];
        let voice_displays: [&[&str]; 6] = [
            &VOICE_CAPTION_EXAMPLES_DISPLAY_JA[..],
            &VOICE_CAPTION_EXAMPLES_DISPLAY_EN[..],
            &VOICE_CAPTION_EXAMPLES_DISPLAY_ZH_HANS[..],
            &VOICE_CAPTION_EXAMPLES_DISPLAY_ZH_HANT[..],
            &VOICE_CAPTION_EXAMPLES_DISPLAY_FR[..],
            &VOICE_CAPTION_EXAMPLES_DISPLAY_ES[..],
        ];
        for (label, apply, displays) in [
            ("style", &STYLE_CAPTION_EXAMPLES_APPLY[..], style_displays),
            ("voice", &VOICE_CAPTION_EXAMPLES_APPLY[..], voice_displays),
        ] {
            for (i, a) in apply.iter().enumerate() {
                assert!(!a.trim().is_empty() && *a != "...", "{label} apply empty");
                assert!(kana(a), "{label} apply must be Japanese kana text: {a}");
                assert!(!apply[..i].contains(a), "{label} duplicate apply: {a}");
            }
            for (lang, disp) in displays.iter().enumerate() {
                assert_eq!(disp.len(), apply.len(), "{label} display len lang {lang}");
                for (i, d) in disp.iter().enumerate() {
                    assert!(!d.trim().is_empty() && *d != "...", "{label} display empty lang {lang}");
                    assert!(!disp[..i].contains(d), "{label} duplicate display lang {lang}: {d}");
                    if lang == 0 {
                        assert_eq!(*d, apply[i], "JA display must equal apply");
                    } else {
                        assert!(!kana(d), "{label} non-JA display must not contain kana (lang {lang}): {d}");
                    }
                }
            }
        }

        // Language routing returns all official entries in each UI language (apply always Japanese, display localized).
        for lang in 0..6 {
            let (sa, sd) = style_caption_examples_for_lang(lang);
            let (va, vd) = voice_caption_examples_for_lang(lang);
            assert_eq!(sa, &STYLE_CAPTION_EXAMPLES_APPLY[..]);
            assert_eq!(va, &VOICE_CAPTION_EXAMPLES_APPLY[..]);
            assert_eq!(sd.len(), 24);
            assert_eq!(vd.len(), 20);
            assert_eq!(&sd[..], match lang {
                0 => &STYLE_CAPTION_EXAMPLES_DISPLAY_JA[..],
                1 => &STYLE_CAPTION_EXAMPLES_DISPLAY_EN[..],
                2 => &STYLE_CAPTION_EXAMPLES_DISPLAY_ZH_HANS[..],
                3 => &STYLE_CAPTION_EXAMPLES_DISPLAY_ZH_HANT[..],
                4 => &STYLE_CAPTION_EXAMPLES_DISPLAY_FR[..],
                _ => &STYLE_CAPTION_EXAMPLES_DISPLAY_ES[..],
            });
            assert_eq!(&vd[..], match lang {
                0 => &VOICE_CAPTION_EXAMPLES_DISPLAY_JA[..],
                1 => &VOICE_CAPTION_EXAMPLES_DISPLAY_EN[..],
                2 => &VOICE_CAPTION_EXAMPLES_DISPLAY_ZH_HANS[..],
                3 => &VOICE_CAPTION_EXAMPLES_DISPLAY_ZH_HANT[..],
                4 => &VOICE_CAPTION_EXAMPLES_DISPLAY_FR[..],
                _ => &VOICE_CAPTION_EXAMPLES_DISPLAY_ES[..],
            });
        }
        // Official source arrays map to the exact documented positions in the UI tables.
        assert_eq!(&STYLE_CAPTION_EXAMPLES_APPLY[..14], &STYLE_CAPTION_EXAMPLES_JA[..]);
        assert_eq!(&VOICE_CAPTION_EXAMPLES_APPLY[..14], &VOICE_CAPTION_EXAMPLES_JA[..]);
        assert_eq!(&STYLE_CAPTION_EXAMPLES_DISPLAY_EN[14..], &STYLE_CAPTION_EXAMPLES_EN[..]);
        assert_eq!(&VOICE_CAPTION_EXAMPLES_DISPLAY_EN[14..], &VOICE_CAPTION_EXAMPLES_EN[..]);
        // Official source arrays are fully included in the corresponding UI tables.
        for x in STYLE_CAPTION_EXAMPLES_EN {
            assert!(STYLE_CAPTION_EXAMPLES_DISPLAY_EN.contains(&x), "official EN style missing from EN display: {x}");
        }
        for x in STYLE_CAPTION_EXAMPLES_JA {
            assert!(STYLE_CAPTION_EXAMPLES_APPLY.contains(&x), "official JA style missing from apply: {x}");
            assert!(STYLE_CAPTION_EXAMPLES_DISPLAY_JA.contains(&x), "official JA style missing from JA display: {x}");
        }
        for x in VOICE_CAPTION_EXAMPLES_EN {
            assert!(VOICE_CAPTION_EXAMPLES_DISPLAY_EN.contains(&x), "official EN voice missing from EN display: {x}");
        }
        for x in VOICE_CAPTION_EXAMPLES_JA {
            assert!(VOICE_CAPTION_EXAMPLES_APPLY.contains(&x), "official JA voice missing from apply: {x}");
            assert!(VOICE_CAPTION_EXAMPLES_DISPLAY_JA.contains(&x), "official JA voice missing from JA display: {x}");
        }

        // Tagged examples have no duplicates, no placeholders, no forbidden Japanese-tag examples.
        for (i, ex) in OFFICIAL_TAG_TEXT_EXAMPLES.iter().enumerate() {
            assert!(!ex.trim().is_empty() && *ex != "...");
            assert!(!ex.contains("[笑い]") && !ex.contains("[怒って]"), "negative example must not be offered: {ex}");
            assert!(!OFFICIAL_TAG_TEXT_EXAMPLES[..i].contains(ex), "duplicate tagged example: {ex}");
        }
        // Spot-check known entries from docs/tag_examples.md and other official files.
        for needle in [
            "[calm, matter-of-fact]明日の会議は、十時からに変更になりました。",
            "[calm, measured narration]その夜、町には雪が降りはじめた。[pause]誰も、まだ気づいていなかった。",
            "[sharp gasp][startled, breathy]えっ、うそ!?[laughing]あははは![laughing through speech]ちょっと待って、おなか痛い![soft breathy giggle][amused, smiling tone]……はあ、笑った。",
            "<soft>[teasing, breathy]ねえ、どこ見てるの?[soft breathy giggle]……いいよ、もっと近くで見ても。</soft>",
            "図書館の三階には、誰も借りたことのない本だけを集めた棚がある。司書はそれを、静かな棚と呼んでいた。",
        ] {
            assert!(OFFICIAL_TAG_TEXT_EXAMPLES.contains(&needle), "missing tagged example: {needle}");
        }
        for needle in [
            "鼻声で、少しかすれた、力のない話し方",
            "穏やかに、ゆっくりと話す",
            "丁寧で穏やかな話し方。",
        ] {
            assert!(STYLE_CAPTION_EXAMPLES_JA.contains(&needle), "missing Style example: {needle}");
        }
        for needle in ["calm narration, steady pace", "bright, bouncy, expressive pitch", "slow, hushed, tender, close"] {
            assert!(STYLE_CAPTION_EXAMPLES_EN.contains(&needle), "missing EN Style example: {needle}");
        }
        for needle in ["男性の声。", "女性の声。", "少年の声。", "落ち着いた低めの声の男性"] {
            assert!(VOICE_CAPTION_EXAMPLES_JA.contains(&needle), "missing Voice example: {needle}");
        }
    }
}

#[cfg(test)]
mod scoped_tag_ui_tests {
    use super::{enclosing_scoped_tag, strip_tags_at, toggle_or_replace_scoped_tag};

    #[test]
    fn scoped_tag_toggle_replace_and_strip() {
        let t = "<soft>やさしく</soft>続き";
        // cursor inside <soft> (char index 6, right after the open tag)
        let (out, cursor) = toggle_or_replace_scoped_tag(t, Some((6, 6)), "soft");
        assert_eq!(out, "やさしく続き");
        assert_eq!(cursor, 0);
        let (out, cursor) = toggle_or_replace_scoped_tag(t, Some((6, 6)), "fast");
        assert_eq!(out, "<fast>やさしく</fast>続き");
        assert_eq!(cursor, 6);
        // selection covering the inner text triggers the tag button too
        let (out, cursor) = toggle_or_replace_scoped_tag(t, Some((6, 10)), "soft");
        assert_eq!(out, "やさしく続き");
        assert_eq!(cursor, 4);
        // partial selection inside the inner text wraps it (no toggle)
        let (out, _) = toggle_or_replace_scoped_tag(t, Some((6, 8)), "whisper");
        assert_eq!(out, "<soft><whisper>やさ</whisper>しく</soft>続き");

        // nested: innermost tag is toggled/replaced
        let n = "<soft><fast>x</fast></soft>";
        let (out, _) = toggle_or_replace_scoped_tag(n, Some((12, 12)), "fast");
        assert_eq!(out, "<soft>x</soft>");
        let (out, _) = toggle_or_replace_scoped_tag(n, Some((12, 12)), "stress");
        assert_eq!(out, "<soft><stress>x</stress></soft>");
        assert_eq!(enclosing_scoped_tag(n, 12, 12).unwrap().name, "fast");

        // outside any scoped tag: wrap/insert as before
        let (out, cursor) = toggle_or_replace_scoped_tag("abc", Some((1, 1)), "soft");
        assert_eq!(out, "a<soft></soft>bc");
        assert_eq!(cursor, 7);

        // strip: selection removes scoped + [...] tags without touching plain text
        let s = "<soft>[pause]あ</soft>い";
        let (out, cursor) = strip_tags_at(s, Some((0, s.chars().count()))).unwrap();
        assert_eq!(out, "あい");
        assert_eq!(cursor, 2);
        // strip: collapsed cursor inside a scoped tag unwraps it
        let s = "<soft>あい</soft>";
        let (out, cursor) = strip_tags_at(s, Some((7, 7))).unwrap();
        assert_eq!(out, "あい");
        assert_eq!(cursor, 1);
        // strip: collapsed cursor inside a [...] tag removes that tag
        let s = "あ[soft breathy giggle]い";
        let (out, cursor) = strip_tags_at(s, Some((2, 2))).unwrap();
        assert_eq!(out, "あい");
        assert_eq!(cursor, 1);
        // nothing to strip
        assert!(strip_tags_at("ふつうの文章", Some((2, 2))).is_none());
    }
}
