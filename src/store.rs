//! Local data model of Irodori-Rust: workspace paths, settings, voices, projects
//! (script cards), reading dictionary, text splitting and export naming.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::i18n::t;
use crate::models::{normalize_model_id, ModelSpec};
use crate::trf;

pub const MAX_SEED: i64 = (1i64 << 53) - 1;
pub const REGISTRATION_SAMPLE_TEXT: &str = "おはようございます。今日は空が晴れて気持ちのよい朝ですね。窓を開けると涼しい風が入ってきました。温かいお茶を飲んでゆっくり出かける準備をしましょう。";
pub const TARGET_SECONDS: f64 = 50.0;
pub const MAX_PLAIN_CHARS: usize = 360;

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

pub fn speech_dir(root: &Path) -> PathBuf {
    if let Ok(dir) = std::env::var("IRODORI_SPEECH_DIR") {
        let p = PathBuf::from(dir);
        if !p.as_os_str().is_empty() {
            return p;
        }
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
            last_project: String::new(),
            http_api_enabled: false,
            http_api_port: 9880,
            output_format: "wav".to_string(),
            mp3_mode: "vbr".to_string(),
            mp3_bitrate_kbps: 192,
            mp3_vbr_quality: 2,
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
            self.mp3_vbr_quality = 2;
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

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Generation {
    pub steps: Option<i64>,
    pub duration_scale: f64,
    pub seed: Option<i64>,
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
    pub sway_coeff: f64,
    pub seconds: Option<f64>,
    pub speaker_kv_scale: Option<f64>,
    pub truncation_factor: Option<f64>,
    pub rescale_k: Option<f64>,
    pub rescale_sigma: Option<f64>,
}

impl Default for Generation {
    fn default() -> Self {
        Self {
            steps: None,
            duration_scale: 1.0,
            seed: None,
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
            sway_coeff: -1.0,
            seconds: None,
            speaker_kv_scale: None,
            truncation_factor: None,
            rescale_k: None,
            rescale_sigma: None,
        }
    }
}

impl Generation {
    pub fn validate(&mut self) -> Result<(), String> {
        if !(0.5..=1.5).contains(&self.duration_scale) || !self.duration_scale.is_finite() {
            return Err(t("duration_scale は 0.5～1.5 で指定してください。").to_string());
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
        if !self.sway_coeff.is_finite() || !(-1.0..=1.5).contains(&self.sway_coeff) {
            return Err(t("sway_coeff は -1～1.5 で指定してください。").to_string());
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
        for (name, value, low, high) in [
            ("speaker_kv_scale", self.speaker_kv_scale, 0.01, 10.0),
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
        if self.rescale_k.is_some() != self.rescale_sigma.is_some() {
            return Err(t("再スケーリングの2項目は両方指定してください。").to_string());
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
pub const VOICE_CAPTION_EXAMPLES_EN: [&str; 6] = [
    "A high-pitched, youthful feminine voice with a bright, clear resonance and a smooth texture.",
    "A deep, low-pitched adult masculine voice with chest resonance and a slightly raspy texture.",
    "young adult female, mid-high pitch, soft, airy resonance, smooth, lightly breathy texture",
    "(adult man, low-to-mid register; warm, full resonance, smooth and clear)",
    "Use a high-pitched young adult female voice. Keep the resonance light and airy, and make the texture soft and breathy.",
    "You hear a young man's voice in a lower-mid register that sounds warm and focused; it comes across as smooth and clean.",
];

/// Official Voice caption examples (Japanese) from Irodori-TTS docs/inference.md, README.md, voice.md, training.md and running.md (command, API and inline caption examples).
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

/// Style caption examples shown in the GUI dropdown: Japanese only in Japanese UI, English only in other UIs (never mixed).
pub fn style_caption_examples_for_lang(lang: usize) -> &'static [&'static str] {
    if lang == 0 {
        &STYLE_CAPTION_EXAMPLES_JA
    } else {
        &STYLE_CAPTION_EXAMPLES_EN
    }
}

/// Voice caption examples shown in the GUI dropdown: Japanese only in Japanese UI, English only in other UIs (never mixed).
pub fn voice_caption_examples_for_lang(lang: usize) -> &'static [&'static str] {
    if lang == 0 {
        &VOICE_CAPTION_EXAMPLES_JA
    } else {
        &VOICE_CAPTION_EXAMPLES_EN
    }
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
    (total * scale.max(1.0) * 10.0).round() / 10.0
}

#[derive(Clone)]
struct Unit {
    raw: String,
    reading: String,
    is_tag: bool,
    chars: usize,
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
                chars: 0,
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
                    chars: key.chars().count(),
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
            chars: 1,
        });
        i += ch.len_utf8();
    }
    units
}

/// Lossless split into chunks of about `target` seconds, keeping tags and dictionary
/// entries together and balancing open scoped tags across chunk boundaries.
pub fn split_text(text: &str, dict: &Dictionary, scale: f64, target: f64) -> Result<Vec<String>, String> {
    if text.trim().is_empty() {
        return Ok(vec![text.to_string()]);
    }
    let units = build_units(text, dict);
    let limit = target / scale.max(1.0);
    let mut chunks: Vec<Vec<Unit>> = Vec::new();
    let mut start = 0usize;
    while start < units.len() {
        let mut weight = 0.0f64;
        let mut plain_chars = 0usize;
        let mut end = start;
        while end < units.len() {
            let unit = &units[end];
            let amount = if unit.is_tag {
                0.0
            } else {
                reading_seconds(&unit.reading)
            };
            if amount > limit {
                return Err(t("読み辞書の1語が長すぎます。登録した読み方を短くしてください。").to_string());
            }
            if end > start && plain_chars > 0 && (weight + amount > limit || plain_chars + unit.chars > MAX_PLAIN_CHARS) {
                break;
            }
            weight += amount;
            plain_chars += unit.chars;
            end += 1;
        }
        if end < units.len() {
            let lower = start + (end - start) / 2;
            for marks in ["\n。！？!?", "、，,;；", " \t"] {
                let mut found = None;
                for idx in (lower..end).rev() {
                    if !units[idx].is_tag
                        && units[idx]
                            .raw
                            .chars()
                            .last()
                            .map(|c| marks.contains(c))
                            .unwrap_or(false)
                    {
                        found = Some(idx + 1);
                        break;
                    }
                }
                if let Some(cut) = found {
                    if cut > start && cut < end {
                        end = cut;
                        break;
                    }
                }
            }
        }
        chunks.push(units[start..end].to_vec());
        start = end;
    }

    let mut stack: Vec<String> = Vec::new();
    let mut out: Vec<String> = Vec::new();
    for chunk in chunks {
        let raw: String = chunk.iter().map(|u| u.raw.as_str()).collect();
        let mut piece = String::new();
        for name in &stack {
            piece.push_str(&format!("<{name}>"));
        }
        piece.push_str(&raw);
        // Track scoped tags opened/closed inside this chunk.
        let mut i = 0usize;
        while i < raw.len() {
            if let Some(end) = tag_end_at(&raw, i) {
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
        for name in stack.iter().rev() {
            piece.push_str(&format!("</{name}>"));
        }
        out.push(piece);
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
        let text = "あいうえお。".repeat(40);
        let parts = split_text(&text, &Dictionary::new(), 1.0, 5.0).unwrap();
        assert!(parts.len() > 1);
        let joined: String = parts.iter().map(|s| s.replace("</soft>", "").replace("<soft>", "")).collect();
        assert_eq!(joined, text);
    }

    #[test]
    fn split_balances_scoped_tags() {
        let text = format!("<soft>{}</soft>", "あ".repeat(300));
        let parts = split_text(&text, &Dictionary::new(), 1.0, 5.0).unwrap();
        assert!(parts.len() > 1);
        for part in &parts {
            assert_eq!(part.matches("<soft>").count(), part.matches("</soft>").count());
        }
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
        assert_eq!(d.mp3_vbr_quality, 2);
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
        assert_eq!(loaded.mp3_vbr_quality, 2);
        assert_eq!(loaded.mp3_sample_rate, 0);
        assert_eq!(loaded.mp3_channels, 1);

        // Legacy settings JSON without MP3 fields keeps WAV defaults.
        fs::write(dir.join("config/settings.json"), b"{\"auto_export\":true}").unwrap();
        let legacy = Settings::load(&dir);
        assert_eq!(legacy.output_format, "wav");
        assert_eq!(legacy.mp3_mode, "vbr");
        let _ = fs::remove_dir_all(dir);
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

        // Language routing never mixes Japanese and English arrays.
        for lang in 0..6 {
            let s = style_caption_examples_for_lang(lang);
            let v = voice_caption_examples_for_lang(lang);
            if lang == 0 {
                assert_eq!(s, &STYLE_CAPTION_EXAMPLES_JA[..]);
                assert_eq!(v, &VOICE_CAPTION_EXAMPLES_JA[..]);
            } else {
                assert_eq!(s, &STYLE_CAPTION_EXAMPLES_EN[..]);
                assert_eq!(v, &VOICE_CAPTION_EXAMPLES_EN[..]);
            }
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
