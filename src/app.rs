//! egui desktop UI for Irodori-TTS v5:
//! script cards, voice management (clone / design), model download, reading dictionary,
//! settings and exports.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use eframe::egui;

use crate::audio;
use crate::i18n::{self, t};
use crate::trf;
use crate::features::{self, CardOutcome, InputState};
use crate::server;
use crate::engine::{
    self, device_label, spawn_design, spawn_download, spawn_generate, Engine, GenerateCardJob,
    JobMsg,
};
use crate::models::{self, ModelStatus};
use crate::store::{
    self, apply_dictionary_preserving_tags, estimate_seconds, plain_length, Card, Dictionary,
    Project, Settings, Voice, VoiceEffects, MODEL_MAX_SECONDS,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tab {
    Editor,
    Voices,
    Train,
    Lora,
    Models,
    Dictionary,
    Settings,
    About,
}

pub struct App {
    root: PathBuf,
    engine: Arc<Mutex<Engine>>,
    devices: Vec<crate::speech::Device>,
    speech_version: String,
    settings: Settings,
    voices: Vec<Voice>,
    dictionary: Dictionary,
    project: Project,
    project_json: String,
    models: Vec<ModelStatus>,
    models_error: Option<String>,
    last_model_poll: Instant,
    tab: Tab,
    tx: Sender<JobMsg>,
    rx: Receiver<JobMsg>,
    cancel: Arc<AtomicBool>,
    busy: Option<String>,
    progress: f32,
    progress_label: String,
    status_message: String,
    error_message: String,

    // undo/redo
    undo: Vec<InputState>,
    redo: Vec<InputState>,
    outcomes: HashMap<String, CardOutcome>,
    last_input: InputState,
    last_edit_at: Instant,

    // avatars (path -> (mtime_ns, size, texture))
    avatar_textures: HashMap<String, (u64, u64, egui::TextureHandle)>,

    // local HTTP API server
    server_cancel: Option<Arc<AtomicBool>>,
    server_bound: Option<String>,
    server_token: Option<String>,
    server_error: Option<String>,
    logo_texture: Option<egui::TextureHandle>,

    // voice tab
    selected_voice_id: String,
    edit_voice_name: String,
    edit_voice_model: String,
    edit_voice_style: String,
    new_voice_name: String,
    new_voice_model: String,
    new_voice_style: String,
    new_voice_audio: String,
    new_voice_audios: Vec<String>,
    new_voice_loudness_mode: String, // "default" | "keep" | "custom"
    new_voice_lufs: f64,
    new_voice_max_ref_seconds: Option<f64>,
    new_voice_embed_path: String,
    voice_extract_clean: bool,
    voice_replace_extract_clean: bool,
    design_caption: String,
    design_style: String,
    design_candidates: i64,
    design_paths: Vec<String>,

    // train tab (Speaker Inversion)
    train_speaker_name: String,
    train_model: String,
    train_style: String,
    train_sources: Vec<String>,
    train_extract_vocals: bool,
    train_enhance_audio: bool,
    train_min_speech_ms: u32,
    train_max_speech_s: f64,
    train_min_silence_ms: u32,
    train_speech_pad_ms: u32,
    train_dataset: Option<crate::train::TrainDataset>,
    train_tokens: usize,
    train_steps: usize,
    train_lr: f64,
    train_batch_size: usize,
    train_seed: u64,
    train_init_embed: String,
    train_auto_register: bool,
    train_device: String,
    train_stage: String,
    train_step: usize,
    train_total_steps: usize,
    train_loss: f32,
    train_avg_loss: f32,
    train_sps: f32,
    train_last_output: String,
    // LoRA fine-tuning tab
    lora_dataset: Option<crate::train::TrainDataset>,
    lora_dataset_path: String,
    lora_model: String,
    lora_preset: String,
    lora_r: usize,
    lora_alpha: f64,
    lora_steps: usize,
    lora_lr: f64,
    lora_batch: usize,
    lora_grad_accum: usize,
    lora_train_duration: bool,
    lora_warmup: usize,
    lora_stable: usize,
    lora_min_lr_scale: f64,
    lora_seed: u64,
    lora_valid_ratio: f64,
    lora_valid_every: usize,
    lora_output_name: String,
    lora_device: String,
    lora_stage: String,
    lora_step: usize,
    lora_total_steps: usize,
    lora_rf: f32,
    lora_rf_avg: f32,
    lora_dur_huber: f32,
    lora_dur_mae: f32,
    lora_val: f32,
    lora_best: f32,
    lora_best_step: usize,
    lora_sps: f32,
    lora_last_gguf: String,

    // dictionary tab
    dict_word: String,
    dict_reading: String,
    dict_ime_composing: bool,

    // settings tab
    settings_message: String,
    settings_snapshot: String,
    font_lang: i18n::Lang,
}

impl App {
    pub fn new(root: PathBuf) -> Result<Self, String> {
        store::ensure_workspace(&root)?;
        let settings = Settings::load(&root);
        i18n::set_lang(i18n::lang_index(&settings.language));
        let speech_dir = store::speech_dir(&root);
        let engine = Engine::new(&speech_dir).map_err(|e| trf!("speech.cpp を初期化できません: {}", e))?;
        let devices = engine.devices.clone();
        let speech_version = engine.library_version.clone();
        let engine = Arc::new(Mutex::new(engine));
        let voices = store::load_voices(&root);
        let dictionary = store::load_dictionary(&root);
        let mut project = store::load_project(&root, &settings.last_project).unwrap_or_else(Project::new);
        project.normalize();
        let (models_list, models_error) = models::all_statuses(&root);
        let (tx, rx) = mpsc::channel();
        let project_json = serde_json::to_string(&project).unwrap_or_default();
        let settings_snapshot = serde_json::to_string(&settings).unwrap_or_default();
        let default_model = if models_list
            .iter()
            .any(|m| m.spec.id == models::DEFAULT_MODEL_ID && m.fetched)
        {
            models::DEFAULT_MODEL_ID.to_string()
        } else {
            models_list
                .iter()
                .find(|m| m.fetched)
                .map(|m| m.spec.id.to_string())
                .unwrap_or_else(|| models::DEFAULT_MODEL_ID.to_string())
        };
        let last_input = features::project_input_state(&project);
        let font_lang = i18n::lang_index(&settings.language);
        let mut app = Self {
            root,
            engine,
            devices,
            speech_version,
            settings,
            voices,
            dictionary,
            project,
            project_json,
            models: models_list,
            models_error,
            tab: Tab::Editor,
            tx,
            rx,
            cancel: Arc::new(AtomicBool::new(false)),
            busy: None,
            progress: 0.0,
            progress_label: String::new(),
            status_message: String::new(),
            error_message: String::new(),
            undo: Vec::new(),
            redo: Vec::new(),
            outcomes: HashMap::new(),
            last_input,
            last_edit_at: Instant::now(),
            last_model_poll: Instant::now(),
            avatar_textures: HashMap::new(),
            server_cancel: None,
            server_bound: None,
            server_token: None,
            server_error: None,
            logo_texture: None,
            selected_voice_id: String::new(),
            edit_voice_name: String::new(),
            edit_voice_model: default_model.clone(),
            edit_voice_style: String::new(),
            new_voice_name: String::new(),
            new_voice_model: default_model.clone(),
            new_voice_style: String::new(),
            new_voice_audio: String::new(),
            new_voice_audios: Vec::new(),
            new_voice_loudness_mode: "default".to_string(),
            new_voice_lufs: -16.0,
            new_voice_max_ref_seconds: None,
            new_voice_embed_path: String::new(),
            voice_extract_clean: true,
            voice_replace_extract_clean: true,
            design_caption: String::new(),
            design_style: String::new(),
            design_candidates: 1,
            design_paths: Vec::new(),
            train_speaker_name: String::new(),
            train_model: default_model.clone(),
            train_style: String::new(),
            train_sources: Vec::new(),
            train_extract_vocals: true,
            train_enhance_audio: false,
            train_min_speech_ms: 250,
            train_max_speech_s: 15.0,
            train_min_silence_ms: 300,
            train_speech_pad_ms: 150,
            train_dataset: None,
            train_tokens: 16,
            train_steps: 600,
            train_lr: 0.005,
            train_batch_size: 8,
            train_seed: 0,
            train_init_embed: String::new(),
            train_auto_register: true,
            train_device: String::new(),
            train_stage: String::new(),
            train_step: 0,
            train_total_steps: 0,
            train_loss: 0.0,
            train_avg_loss: 0.0,
            train_sps: 0.0,
            train_last_output: String::new(),
            lora_dataset: None,
            lora_dataset_path: String::new(),
            lora_model: default_model.clone(),
            lora_preset: "diffusion_attn".to_string(),
            lora_r: 16,
            lora_alpha: 32.0,
            lora_steps: 1000,
            lora_lr: 0.0001,
            lora_batch: 4,
            lora_grad_accum: 4,
            lora_train_duration: true,
            lora_warmup: 100,
            lora_stable: 500,
            lora_min_lr_scale: 0.01,
            lora_seed: 0,
            lora_valid_ratio: 0.01,
            lora_valid_every: 100,
            lora_output_name: String::new(),
            lora_device: String::new(),
            lora_stage: String::new(),
            lora_step: 0,
            lora_total_steps: 0,
            lora_rf: 0.0,
            lora_rf_avg: 0.0,
            lora_dur_huber: 0.0,
            lora_dur_mae: 0.0,
            lora_val: 0.0,
            lora_best: 0.0,
            lora_best_step: 0,
            lora_sps: 0.0,
            lora_last_gguf: String::new(),
            dict_word: String::new(),
            dict_reading: String::new(),
            dict_ime_composing: false,
            settings_message: String::new(),
            settings_snapshot,
            font_lang,
        };
        app.capture_outcomes();
        if app.settings.http_api_enabled {
            if let Err(e) = app.start_api_server() {
                app.server_error = Some(e);
            }
        }
        Ok(app)
    }

    fn set_error(&mut self, message: impl Into<String>) {
        self.error_message = message.into();
    }

    fn set_status(&mut self, message: impl Into<String>) {
        self.status_message = message.into();
    }

    fn refresh_models(&mut self) {
        let (list, err) = models::all_statuses(&self.root);
        self.models = list;
        self.models_error = err;
    }

    fn persist_settings(&mut self) {
        if let Err(e) = self.settings.save(&self.root) {
            self.set_error(e);
        }
        self.settings_snapshot = serde_json::to_string(&self.settings).unwrap_or_default();
    }

    fn autosave_project(&mut self) {
        let current = serde_json::to_string(&self.project).unwrap_or_default();
        if current != self.project_json {
            self.project.revision = self.project.revision.wrapping_add(1);
            if let Err(e) = store::save_project(&self.root, &self.project) {
                self.set_error(e);
            }
            self.project_json = serde_json::to_string(&self.project).unwrap_or_default();
            self.settings.last_project = self.project.id.clone();
            self.persist_settings();
        }
    }

    fn pump_messages(&mut self) {
        while let Ok(msg) = self.rx.try_recv() {
            match msg {
                JobMsg::Progress { label, fraction } => {
                    self.progress_label = label;
                    if let Some(f) = fraction {
                        self.progress = f;
                    }
                }
                JobMsg::CardDone {
                    card_id,
                    result,
                    status,
                    error,
                } => {
                    if let Some(card) = self.project.cards.iter_mut().find(|c| c.id == card_id) {
                        card.result = Some(result);
                        card.status = status;
                        card.error = error;
                    }
                }
                JobMsg::CardError { card_id, error } => {
                    if let Some(card) = self.project.cards.iter_mut().find(|c| c.id == card_id) {
                        card.status = if i18n::is_cancel_message(&error) {
                            "停止".to_string()
                        } else {
                            "失敗".to_string()
                        };
                        card.error = error.clone();
                    }
                }
                JobMsg::DesignDone { paths } => {
                    self.design_paths = paths;
                }
                JobMsg::VoicesChanged { select_voice_id, clear_clone_input } => {
                    self.voices = store::load_voices(&self.root);
                    if let Some(id) = select_voice_id {
                        self.selected_voice_id = id.clone();
                        if let Some(v) = self.voices.iter().find(|v| v.id == id) {
                            self.edit_voice_name = v.name.clone();
                            self.edit_voice_model = v.model.clone();
                            self.edit_voice_style = v.style().to_string();
                        }
                    }
                    if clear_clone_input {
                        self.new_voice_audio.clear();
                        self.new_voice_audios.clear();
                        self.new_voice_embed_path.clear();
                        self.new_voice_name.clear();
                        self.new_voice_style.clear();
                    }
                }
                JobMsg::ModelProgress {
                    model_id: _,
                    downloaded,
                    total,
                } => {
                    self.progress_label = trf!("モデルをダウンロード中… {} / {} MB", format!("{:.1}", downloaded as f64 / 1_048_576.0), format!("{:.1}", total as f64 / 1_048_576.0));
                    if total > 0 {
                        self.progress = (downloaded as f32 / total as f32).clamp(0.0, 1.0);
                    }
                }
                JobMsg::ModelDone { .. } => {
                    self.refresh_models();
                }
                JobMsg::TrainDatasetReady { dataset } => {
                    self.error_message.clear();
                    if !dataset.name.is_empty() {
                        self.train_speaker_name = dataset.name.clone();
                    }
                    if !dataset.model_id.is_empty() {
                        self.train_model = dataset.model_id.clone();
                    }
                    self.train_style = dataset.style_caption.clone();
                    self.train_dataset = Some(dataset);
                }
                JobMsg::TrainProgress {
                    step,
                    total,
                    loss,
                    avg_loss,
                    sps,
                    device,
                    stage,
                } => {
                    if !device.is_empty() {
                        self.train_device = device;
                    }
                    if !stage.is_empty() {
                        self.train_stage = stage;
                    }
                    if total > 0 {
                        self.train_total_steps = total;
                    }
                    if step > 0 {
                        self.train_step = step;
                        self.train_loss = loss;
                        self.train_avg_loss = avg_loss;
                        self.train_sps = sps;
                    }
                }
                JobMsg::LoraProgress {
                    step,
                    total,
                    rf,
                    rf_avg,
                    dur_huber,
                    dur_mae,
                    val,
                    best,
                    best_step,
                    sps,
                    device,
                    stage,
                } => {
                    if !device.is_empty() {
                        self.lora_device = device;
                    }
                    if !stage.is_empty() {
                        self.lora_stage = stage;
                    }
                    if total > 0 {
                        self.lora_total_steps = total;
                    }
                    if step > 0 {
                        self.lora_step = step;
                        self.lora_rf = rf;
                        self.lora_rf_avg = rf_avg;
                        self.lora_dur_huber = dur_huber;
                        self.lora_sps = sps;
                    }
                    self.lora_dur_mae = dur_mae;
                    self.lora_val = val;
                    self.lora_best = best;
                    self.lora_best_step = best_step;
                }
                JobMsg::LoraFinished {
                    gguf_path,
                    adapter_dir: _,
                } => {
                    self.error_message.clear();
                    self.lora_last_gguf = gguf_path.to_string_lossy().into_owned();
                    self.refresh_models();
                }
                JobMsg::TrainFinished {
                    safetensors_path,
                    registered_voice_id: _,
                } => {
                    self.error_message.clear();
                    self.train_last_output = safetensors_path.to_string_lossy().into_owned();
                    if let Some(ds) = self.train_dataset.as_mut() {
                        ds.output_safetensors = Some(self.train_last_output.clone());
                    }
                }
                JobMsg::JobDone { message, error } => {
                    self.busy = None;
                    self.progress = 0.0;
                    self.progress_label.clear();
                    if !message.is_empty() {
                        self.set_status(message);
                    }
                    if let Some(e) = error {
                        self.set_error(e);
                    }
                }
            }
        }
        self.capture_outcomes();
    }

    fn apply_theme(&self, ctx: &egui::Context) {
        let dark = match self.settings.theme.as_str() {
            "dark" => true,
            "system" => matches!(ctx.system_theme(), Some(egui::Theme::Dark)),
            _ => false,
        };
        ctx.set_visuals(if dark { egui::Visuals::dark() } else { egui::Visuals::light() });
    }

    fn top_bar(&mut self, ui: &mut egui::Ui) {
        egui::Panel::top("top_bar").show(ui, |ui| {
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                if let Some(tex) = self.logo_texture.clone() {
                    ui.add(egui::Image::new(egui::load::SizedTexture::new(
                        tex.id(),
                        egui::vec2(36.0, 36.0),
                    )));
                }
                ui.heading("Irodori-Rust");
                ui.weak(concat!("v", env!("CARGO_PKG_VERSION")));
                ui.separator();
                ui.label(t("実行機器:"));
                let mut device = self.settings.device.clone();
                let current_label = match device.as_str() {
                    "auto" => t("自動（GPU優先）").to_string(),
                    "gpu" => "GPU".to_string(),
                    "cpu" => "CPU".to_string(),
                    other => device_label(other, &self.devices),
                };
                egui::ComboBox::from_id_salt("top_device")
                    .selected_text(current_label)
                    .width(220.0)
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut device, "auto".to_string(), t("自動（GPU優先）"));
                        ui.selectable_value(&mut device, "gpu".to_string(), "GPU");
                        ui.selectable_value(&mut device, "cpu".to_string(), "CPU");
                        for d in &self.devices {
                            let label = trf!("{}（{}）", d.name, d.description);
                            ui.selectable_value(&mut device, d.name.clone(), label);
                        }
                    });
                if device != self.settings.device {
                    self.settings.device = device;
                    self.persist_settings();
                }
                ui.separator();
                if let Some(busy) = &self.busy {
                    ui.spinner();
                    ui.label(busy.clone());
                    if ui.button(t("停止")).clicked() {
                        self.cancel.store(true, Ordering::Relaxed);
                    }
                } else {
                    ui.label(t("待機中"));
                }
            });
            if self.busy.is_some() {
                ui.add(
                    egui::ProgressBar::new(self.progress.clamp(0.0, 1.0))
                        .show_percentage()
                        .text(self.progress_label.clone()),
                );
            }
            if !self.error_message.is_empty() {
                ui.colored_label(egui::Color32::from_rgb(190, 40, 40), &self.error_message);
            } else if !self.status_message.is_empty() {
                ui.weak(&self.status_message);
            }
            ui.add_space(4.0);
        });
    }

    fn nav_panel(&mut self, ui: &mut egui::Ui) {
        egui::Panel::left("nav")
            .resizable(false)
            .default_size(210.0)
            .show(ui, |ui| {
                ui.add_space(8.0);
                for (tab, label) in [
                    (Tab::Editor, t("音声作成")),
                    (Tab::Voices, t("声の登録・管理")),
                    (Tab::Train, t("学習")),
                    (Tab::Lora, t("LoRA学習")),
                    (Tab::Models, t("モデル")),
                    (Tab::Dictionary, t("読み辞書")),
                    (Tab::Settings, t("オプション設定")),
                    (Tab::About, t("クレジット")),
                ] {
                    let selected = self.tab == tab;
                    if ui
                        .add_sized([ui.available_width(), 40.0], egui::Button::new(label).selected(selected))
                        .clicked()
                    {
                        self.tab = tab;
                    }
                }
                ui.separator();
                if ui.button(t("出力フォルダを開く")).clicked() {
                    let folder = self.settings.export_folder(&self.root);
                    let _ = std::fs::create_dir_all(&folder);
                    let _ = std::process::Command::new("explorer.exe").arg(&folder).spawn();
                }
                ui.separator();
                ui.label(trf!("話者: {} 件", self.voices.len()));
                ui.label(trf!("モデル: {} / {} 種", self.models.iter().filter(|m| m.fetched).count(), self.models.len()));
                if let Some(status) = self.error_message.lines().next() {
                    ui.colored_label(egui::Color32::from_rgb(190, 40, 40), status);
                }
                // Place the rabbit logo in the empty lower-left area of the nav panel.
                let side = (ui.available_width() - 24.0)
                    .min(ui.available_height() - 30.0)
                    .clamp(0.0, 150.0);
                if side >= 64.0 {
                    if let Some(tex) = self.logo_texture.clone() {
                        ui.with_layout(egui::Layout::bottom_up(egui::Align::Center), |ui| {
                            ui.add_space(14.0);
                            ui.add(
                                egui::Image::new(egui::load::SizedTexture::new(
                                    tex.id(),
                                    egui::vec2(side, side),
                                ))
                                .corner_radius(18.0),
                            );
                        });
                    }
                }
            });
    }

    // ------------------------------------------------------------------ editor tab

    fn editor_tab(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.label(t("台本名:"));
            ui.add(egui::TextEdit::singleline(&mut self.project.name).desired_width(220.0));
            if ui.button(t("新規台本")).clicked() {
                if let Err(e) = store::save_project(&self.root, &self.project) {
                    self.set_error(e);
                }
                let new_project = Project::new();
                self.project = new_project;
                self.settings.last_project = self.project.id.clone();
                self.persist_settings();
                self.reset_history();
                self.set_status(t("新しい台本を作成しました。"));
            }
            if ui.button(t("保存")).clicked() {
                let result = store::save_project(&self.root, &self.project)
                    .and_then(|()| store::save_project_to_text_folder(&self.root, &self.project));
                match result {
                    Ok(saved_path) => {
                        let shown = saved_path
                            .strip_prefix(&self.root)
                            .map(|rel| rel.to_string_lossy().replace('\\', "/"))
                            .unwrap_or_else(|_| saved_path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default());
                        self.set_status(trf!("台本を保存しました: {}", shown));
                    }
                    Err(e) => self.set_error(e),
                }
            }
            ui.separator();
            if ui
                .add_enabled(!self.undo.is_empty(), egui::Button::new(t("↶ 元に戻す")))
                .clicked()
            {
                self.undo();
            }
            if ui
                .add_enabled(!self.redo.is_empty(), egui::Button::new(t("↷ やり直し")))
                .clicked()
            {
                self.redo();
            }
        });
        ui.horizontal_wrapped(|ui| {
            if ui.button(t("入力データを保存…")).clicked() {
                self.save_input_data_dialog();
            }
            if ui
                .add_enabled(self.busy.is_none(), egui::Button::new(t("入力データを読み込む…")))
                .clicked()
            {
                self.load_input_data_dialog();
            }
            ui.separator();
            if ui
                .add_enabled(self.busy.is_none(), egui::Button::new(t("まとめWAV保存…")))
                .clicked()
            {
                self.save_bundle_dialog(false);
            }
            if ui
                .add_enabled(self.busy.is_none(), egui::Button::new(t("まとめMP3保存…")))
                .clicked()
            {
                self.save_bundle_mp3_dialog();
            }
            if ui
                .add_enabled(self.busy.is_none(), egui::Button::new(t("まとめZIP保存…")))
                .clicked()
            {
                self.save_bundle_dialog(true);
            }
            ui.separator();
            if ui.button(t("■ 再生停止")).clicked() {
                audio::stop_playback();
                self.set_status(t("再生を停止しました。"));
            }
        });
        ui.horizontal_wrapped(|ui| {
            if ui.button(t("＋ 追加")).clicked() {
                let mut c = Card::new();
                if let Some(v) = self.voices.first() {
                    c.voice_id = v.id.clone();
                }
                self.project.cards.push(c.clone());
                self.project.selected = c.id;
            }
            let idx = self.project.selected_index();
            if ui.add_enabled(idx > 0, egui::Button::new(t("↑ 上へ"))).clicked() {
                self.project.cards.swap(idx - 1, idx);
            }
            if ui.add_enabled(idx + 1 < self.project.cards.len(), egui::Button::new(t("↓ 下へ"))).clicked() {
                self.project.cards.swap(idx, idx + 1);
            }
            if ui.button(t("複製")).clicked() {
                let mut copy = self.project.cards[idx].clone();
                copy.id = store::uid();
                copy.result = None;
                copy.status = "未生成".to_string();
                copy.error.clear();
                self.project.cards.insert(idx + 1, copy.clone());
                self.project.selected = copy.id;
            }
            if ui
                .add_enabled(self.project.cards.len() > 1, egui::Button::new(t("削除")))
                .clicked()
            {
                self.project.cards.remove(idx);
                self.project.selected = self.project.cards[idx.min(self.project.cards.len() - 1)].id.clone();
            }
            ui.separator();
            let busy = self.busy.is_some();
            if ui
                .add_enabled(!busy, egui::Button::new(t("すべて生成")).min_size(egui::vec2(150.0, 32.0)))
                .clicked()
            {
                self.start_generate(true, false);
            }
            ui.checkbox(
                &mut self.settings.long_split_enabled,
                t("長文を分割・生成・結合"),
            )
            .on_hover_text(t("台詞ごとに長文を分割・生成・結合する機能を有効にします（すべて生成にも適用・長い台詞は自動で有効）"));
            if busy {
                ui.small(t("生成中です。完了するか「停止」を押してください。"));
            }
        });
        ui.separator();

        let voices = self.voices.clone();
        let dictionary = self.dictionary.clone();
        let dict_enabled = self.project.dictionary_enabled;
        let duration_scale = self.project.generation.duration_scale;
        let busy = self.busy.is_some();
        let mut pending_generate: Option<String> = None;
        let mut pending_split: Option<String> = None;

        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                egui::CollapsingHeader::new(t("生成設定（全カード共通）")).show(ui, |ui| {
                    self.generation_settings_ui(ui);
                });
                ui.add_space(4.0);

                let empty_dict = Dictionary::new();
                let est_dict = if dict_enabled { &dictionary } else { &empty_dict };
                let ids: Vec<String> = self.project.cards.iter().map(|c| c.id.clone()).collect();
                for (i, cid) in ids.iter().enumerate() {
                    let Some(pos) = self.project.cards.iter().position(|c| &c.id == cid) else {
                        continue;
                    };
                    let mut card = self.project.cards[pos].clone();
                    let selected = self.project.selected == *cid;
                    let mut select_this = false;
                    let stroke = if selected {
                        egui::Stroke::new(1.5, ui.visuals().selection.stroke.color)
                    } else {
                        ui.visuals().widgets.noninteractive.bg_stroke
                    };
                    let fill = if selected {
                        ui.visuals().faint_bg_color
                    } else {
                        ui.visuals().panel_fill
                    };
                    egui::Frame::new()
                        .fill(fill)
                        .stroke(stroke)
                        .corner_radius(8.0)
                        .inner_margin(10.0)
                        .show(ui, |ui| {
                            ui.horizontal_wrapped(|ui| {
                                let title = trf!("セリフ {}", i + 1);
                                if ui
                                    .selectable_label(selected, egui::RichText::new(title).strong())
                                    .clicked()
                                {
                                    select_this = true;
                                }
                                let voice_label = match card.speaker_mode.as_str() {
                                    "none" => {
                                        let mid = if card.model_id.trim().is_empty() {
                                            models::DEFAULT_MODEL_ID
                                        } else {
                                            card.model_id.as_str()
                                        };
                                        trf!("{}（{}）", t("話者なし（自動）"), model_short(mid))
                                    }
                                    "voice_caption" => {
                                        let mid = if card.model_id.trim().is_empty() {
                                            models::DEFAULT_MODEL_ID
                                        } else {
                                            card.model_id.as_str()
                                        };
                                        trf!("{}（{}）", t("声の説明から作成"), model_short(mid))
                                    }
                                    _ => voices
                                        .iter()
                                        .find(|v| v.id == card.voice_id)
                                        .map(|v| trf!("{}（{}）", v.name, model_short(&v.model)))
                                        .unwrap_or_else(|| t("（未選択）").to_string()),
                                };
                                ui.small(trf!("{} {}", t("話者:"), voice_label));
                                let status_text = trf!("状態: {}", status_label(&card.status));
                                match card.status.as_str() {
                                    "完了" => ui.colored_label(egui::Color32::from_rgb(31, 122, 88), status_text),
                                    "失敗" => ui.colored_label(egui::Color32::from_rgb(190, 40, 40), status_text),
                                    _ => ui.small(status_text),
                                };
                                if let Some(r) = &mut card.result {
                                    ui.small(format!("seed={}", r.seed));
                                    if !r.timings.is_empty() {
                                        let total_ms = r
                                            .timings
                                            .iter()
                                            .find(|t| t.stage == "total")
                                            .map(|t| t.ms)
                                            .unwrap_or_else(|| r.timings.iter().map(|t| t.ms).sum());
                                        let tooltip = r
                                            .timings
                                            .iter()
                                            .map(|t| format!("{}: {:.1} ms", t.stage, t.ms))
                                            .collect::<Vec<_>>()
                                            .join("\n");
                                        ui.small(format!("{:.2}s", total_ms / 1000.0))
                                            .on_hover_text(tooltip);
                                    }
                                    if r.candidates.len() > 1 {
                                        for (ci, cpath) in r.candidates.clone().iter().enumerate() {
                                            let cp = PathBuf::from(cpath);
                                            if cp.is_file() {
                                                let active = r.path == *cpath;
                                                let lbl = format!("▶ {}", ci + 1);
                                                if ui
                                                    .add(egui::Button::new(lbl).small().selected(active))
                                                    .clicked()
                                                {
                                                    r.path = cpath.clone();
                                                    match audio::play_audio(&cp) {
                                                        Ok(()) => self.set_status(trf!("候補 {} を再生中…", ci + 1)),
                                                        Err(e) => self.set_error(e),
                                                    }
                                                }
                                            }
                                        }
                                    } else if !r.path.is_empty() && Path::new(&r.path).is_file() {
                                        let play_path = PathBuf::from(&r.path);
                                        if ui.button(t("▶ 再生")).clicked() {
                                            match audio::play_audio(&play_path) {
                                                Ok(()) => self.set_status(t("音声を再生中…（■ 再生停止で停止）")),
                                                Err(e) => self.set_error(e),
                                            }
                                        }
                                    }
                                }
                            });
                            if card.voice_id.is_empty() && !card.missing_voice_name.is_empty() {
                                ui.small(trf!(
                                    "※ 未登録の話者「{}」です。話者を選び直してください。",
                                    card.missing_voice_name
                                ));
                            }
                            ui.add_space(2.0);

                            let edit_id = card_text_edit_id(&card.id);
                            let completion = egui::CompletionPopup::new(edit_id)
                                .word_boundary(|c| matches!(c, '[' | ']' | ',' | '<' | '>' | '\n' | '\r'))
                                .show(
                                    ui,
                                    egui::TextEdit::multiline(&mut card.text)
                                        .desired_rows(3)
                                        .desired_width(f32::INFINITY)
                                        .hint_text(t("[calm, measured narration]こんにちは。")),
                                    |query| {
                                        store::tag_suggestions(
                                            query.text,
                                            query.word_range.start.0,
                                            query.word_range.end.0,
                                            store::TAG_SUGGESTION_LIMIT,
                                        )
                                        .into_iter()
                                        .map(|sug| {
                                            let mut item = egui::Suggestion::new(sug.insert).content(sug.label);
                                            if let Some(tier) = sug.tier {
                                                let label = match tier {
                                                    1 => t("とてもよく使われる"),
                                                    2 => t("よく使われる"),
                                                    _ => t("やや少ない"),
                                                };
                                                item = item.description(label);
                                            }
                                            item
                                        })
                                        .collect()
                                    },
                                );
                            if let Some(accepted) = &completion.accepted {
                                let close_len = accepted
                                    .insert
                                    .rfind("</")
                                    .map(|i| accepted.insert[i..].chars().count())
                                    .unwrap_or(0);
                                let back = if close_len > 0 {
                                    close_len
                                } else if accepted.insert.ends_with(']') {
                                    1
                                } else {
                                    0
                                };
                                if back > 0 {
                                    if let Some(mut st) = egui::text_edit::TextEditState::load(ui.ctx(), edit_id) {
                                        if let Some(range) = st.cursor.char_range() {
                                            let pos = range.primary.index.0.saturating_sub(back);
                                            st.cursor.set_char_range(Some(egui::text_selection::CCursorRange::one(
                                                egui::epaint::text::cursor::CCursor::new(pos),
                                            )));
                                            st.store(ui.ctx(), edit_id);
                                        }
                                    }
                                }
                            }
                            if completion.text_edit.response.gained_focus() {
                                select_this = true;
                            }
                            let live_selection = egui::text_edit::TextEditState::load(ui.ctx(), edit_id)
                                .and_then(|st| st.cursor.char_range())
                                .map(|range| {
                                    let [a, b] = range.sorted_cursors();
                                    (a.index.0.min(b.index.0), a.index.0.max(b.index.0))
                                });
                            let pointer_over_text = ui
                                .ctx()
                                .pointer_latest_pos()
                                .map(|p| completion.text_edit.response.rect.contains(p))
                                .unwrap_or(false);
                            if ui.ctx().memory(|m| m.has_focus(edit_id)) || pointer_over_text {
                                if let Some(sel) = live_selection {
                                    ui.data_mut(|d| {
                                        d.insert_temp(tag_selection_memory_id(), (card.id.clone(), sel));
                                    });
                                }
                            }

                            let est = estimate_seconds(&card.text, est_dict, duration_scale);
                            ui.small(trf!(
                                "推定長: {} 秒 ／ タグ除外文字数: {} （モデル上限 {} 秒）",
                                format!("{:.1}", est),
                                plain_length(&card.text),
                                format!("{:.0}", MODEL_MAX_SECONDS)
                            ));
                            if let Some(r) = &card.result {
                                if let Some(exp) = &r.exported {
                                    ui.small(trf!("書き出し: {}", shorten(exp, 46))).on_hover_text(exp);
                                }
                            }
                            if !card.error.is_empty() {
                                ui.colored_label(egui::Color32::from_rgb(190, 40, 40), &card.error);
                            }
                            ui.horizontal_wrapped(|ui| {
                                if ui
                                    .add_enabled(
                                        !busy && !card.text.trim().is_empty(),
                                        egui::Button::new(t("このセリフを生成")).min_size(egui::vec2(170.0, 30.0)),
                                    )
                                    .clicked()
                                {
                                    pending_generate = Some(card.id.clone());
                                }
                                if ui
                                    .add_enabled(
                                        !busy && !card.text.trim().is_empty(),
                                        egui::Button::new(t("長文を分割・生成・結合")).min_size(egui::vec2(200.0, 30.0)),
                                    )
                                    .on_hover_text(t("モデルの上限を超える場合のみ分割し、順番に生成して1つの音声に結合します。"))
                                    .clicked()
                                {
                                    pending_split = Some(card.id.clone());
                                }
                            });
                        });
                    self.project.cards[pos] = card;
                    if select_this {
                        self.project.selected = cid.clone();
                    }
                }
            });

        if let Some(cid) = pending_split {
            if self.project.cards.iter().any(|c| c.id == cid) {
                self.project.selected = cid;
                self.start_generate_split_joined();
            }
        } else if let Some(cid) = pending_generate {
            if self.project.cards.iter().any(|c| c.id == cid) {
                self.project.selected = cid;
                self.start_generate(false, false);
            }
        }
    }

    // ------------------------------------------------------------------ editor right tools panel

    fn editor_tools_panel(&mut self, ui: &mut egui::Ui) {
        if self.project.cards.is_empty() {
            return;
        }
        egui::Panel::right("editor_tools")
            .resizable(true)
            .default_size(400.0)
            .min_size(320.0)
            .max_size(560.0)
            .show(ui, |ui| {
                let idx = self.project.selected_index();
                let mut card = self.project.cards[idx].clone();
                let card_id = card.id.clone();
                let voices = self.voices.clone();
                let dictionary = self.dictionary.clone();
                let dict_enabled = self.project.dictionary_enabled;
                let duration_scale = self.project.generation.duration_scale;

                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        ui.heading(trf!("選択中：セリフ {}", idx + 1));
                        ui.add_space(2.0);
                        ui.separator();

                        ui.label(t("話者ソース:"));
                        let mode_label = match card.speaker_mode.as_str() {
                            "none" => t("話者なし（自動）"),
                            "voice_caption" => t("声の説明から作成"),
                            _ => t("登録済み話者"),
                        };
                        egui::ComboBox::from_id_salt("card_speaker_mode")
                            .selected_text(mode_label)
                            .width(ui.available_width())
                            .show_ui(ui, |ui| {
                                ui.selectable_value(&mut card.speaker_mode, "voice".to_string(), t("登録済み話者"));
                                ui.selectable_value(&mut card.speaker_mode, "none".to_string(), t("話者なし（自動）"));
                                ui.selectable_value(&mut card.speaker_mode, "voice_caption".to_string(), t("声の説明から作成"));
                            });
                        if card.speaker_mode == "voice" {
                            ui.label(t("話者:"));
                            let current_name = voices
                                .iter()
                                .find(|v| v.id == card.voice_id)
                                .map(|v| trf!("{}（{}）", v.name, model_short(&v.model)))
                                .unwrap_or_else(|| t("（未選択）").to_string());
                            egui::ComboBox::from_id_salt("card_voice")
                                .selected_text(current_name)
                                .width(ui.available_width())
                                .show_ui(ui, |ui| {
                                    if voices.is_empty() {
                                        ui.label(t("先に「声の登録・管理」で声を登録してください。"));
                                    }
                                    for v in &voices {
                                        ui.selectable_value(
                                            &mut card.voice_id,
                                            v.id.clone(),
                                            trf!("{}（{}）", v.name, model_short(&v.model)),
                                        );
                                    }
                                });
                            if card.voice_id.is_empty() && !card.missing_voice_name.is_empty() {
                                ui.small(trf!(
                                    "※ 未登録の話者「{}」です。話者を選び直してください。",
                                    card.missing_voice_name
                                ));
                            }
                        } else {
                            if card.model_id.trim().is_empty() {
                                card.model_id = models::DEFAULT_MODEL_ID.to_string();
                            }
                            ui.label(t("モデル:"));
                            model_combo(ui, "card_direct_model", &mut card.model_id, &self.root, true);
                            if card.speaker_mode == "voice_caption" {
                                ui.label(t("声の説明（Voice Caption）:"));
                                ui.add(
                                    egui::TextEdit::multiline(&mut card.voice_caption)
                                        .desired_rows(2)
                                        .desired_width(f32::INFINITY)
                                        .hint_text(t("落ち着いた低めの声の男性")),
                                );
                                let mut chosen_vc: Option<&'static str> = None;
                                let (apply_vc, labels_vc) = store::voice_caption_examples_for_lang(i18n::lang_index(&self.settings.language));
                                egui::ComboBox::from_id_salt("card_voice_caption_examples")
                                    .width(ui.available_width())
                                    .selected_text(t("例文を選んで置き換え…"))
                                    .show_ui(ui, |ui| {
                                        for i in 0..labels_vc.len() {
                                            if ui.selectable_label(false, labels_vc[i]).clicked() {
                                                chosen_vc = Some(apply_vc[i]);
                                            }
                                        }
                                    });
                                if let Some(ex) = chosen_vc {
                                    card.voice_caption = ex.to_string();
                                }
                                let supports_vd = models::resolve_model(&self.root, &card.model_id)
                                    .map(|s| s.supports_voice_design)
                                    .unwrap_or(false);
                                if !supports_vd {
                                    ui.colored_label(
                                        egui::Color32::from_rgb(180, 110, 0),
                                        t("このモデルは言葉からの声作成に非対応です（v5-MF）"),
                                    );
                                }
                            }
                        }

                        ui.add_space(4.0);
                        ui.label(t("話速:"));
                        ui.add(egui::Slider::new(&mut card.speed, 0.75..=1.5).step_by(0.01).text(t("倍（0.75〜1.50）")));
                        ui.label(t("終了無音:"));
                        ui.add(egui::Slider::new(&mut card.silence, 0.0..=10.0).step_by(0.1).text(t("秒（0〜10）")));

                        ui.add_space(4.0);
                        ui.label(t("話し方（Style Caption・空なら話者の設定を使用）:"));
                        ui.add(
                            egui::TextEdit::multiline(&mut card.style_caption)
                                .desired_rows(2)
                                .desired_width(f32::INFINITY)
                                .hint_text(t("落ち着いたナレーション。一定のペースで、明瞭に語る。")),
                        );
                        ui.small(t("公式の Style Caption 例文:"));
                        let mut chosen: Option<&'static str> = None;
                        let (apply, labels) = store::style_caption_examples_for_lang(i18n::lang_index(&self.settings.language));
                        debug_assert_eq!(apply.len(), labels.len());
                        egui::ComboBox::from_id_salt("card_style_examples")
                            .width(ui.available_width())
                            .selected_text(t("例文を選んで追記…"))
                            .show_ui(ui, |ui| {
                                for i in 0..labels.len() {
                                    if ui.selectable_label(false, labels[i]).clicked() {
                                        chosen = Some(apply[i]);
                                    }
                                }
                            });
                        if let Some(ex) = chosen {
                            store::append_style_sentence(&mut card.style_caption, ex);
                        }

                        ui.add_space(2.0);
                        let can_cont = idx > 0;
                        let _ = ui.add_enabled(
                            can_cont,
                            egui::Checkbox::new(&mut card.continuation, t("前のセリフの続きとして生成")),
                        );
                        if !can_cont && card.continuation {
                            card.continuation = false;
                        }
                        if card.continuation && idx > 0 {
                            let prev_ready = self.project.cards[idx - 1]
                                .result
                                .as_ref()
                                .map(|r| !r.raw_path.is_empty() && Path::new(&r.raw_path).is_file())
                                .unwrap_or(false);
                            if !prev_ready && self.busy.is_none() {
                                ui.colored_label(egui::Color32::from_rgb(180, 110, 0), t("（前のセリフを先に生成してください）"));
                            }
                        }

                        ui.separator();
                        egui::CollapsingHeader::new(t("音声効果（音量・高さ・抑揚・ポーズ・感情）"))
                            .default_open(true)
                            .show(ui, |ui| {
                                let gap = 6.0;
                                let col_w = ((ui.available_width() - 3.0 * gap) / 4.0).clamp(56.0, 100.0);
                                ui.spacing_mut().item_spacing.x = gap;
                                ui.horizontal(|ui| {
                                    effect_slider_vertical(ui, t("音量"), &mut card.effects.volume, 0.0..=2.0, 0.01, 2, t(" 倍"), col_w);
                                    effect_slider_vertical(ui, t("高さ"), &mut card.effects.pitch, 0.5..=2.0, 0.01, 2, t(" 倍"), col_w);
                                    effect_slider_vertical(ui, t("抑揚"), &mut card.effects.intonation, 0.0..=2.0, 0.01, 2, t(" 倍"), col_w);
                                    effect_slider_vertical(ui, t("短ポーズ"), &mut card.effects.short_pause_ms, 0.0..=500.0, 5.0, 0, " ms", col_w);
                                });
                                ui.horizontal(|ui| {
                                    effect_slider_vertical(ui, t("長ポーズ"), &mut card.effects.long_pause_ms, 80.0..=2000.0, 10.0, 0, " ms", col_w);
                                    effect_slider_vertical(ui, t("喜び"), &mut card.effects.joy, 0.0..=1.0, 0.01, 2, "", col_w);
                                    effect_slider_vertical(ui, t("怒り"), &mut card.effects.anger, 0.0..=1.0, 0.01, 2, "", col_w);
                                    effect_slider_vertical(ui, t("悲しみ"), &mut card.effects.sadness, 0.0..=1.0, 0.01, 2, "", col_w);
                                });
                                ui.add_space(8.0);
                                if ui.button(t("初期値に戻す")).clicked() {
                                    card.effects = VoiceEffects::default();
                                }
                                ui.add_space(2.0);
                                ui.small(t("※ 喜び/怒り/悲しみ/抑揚は Style Caption 指示＋音声処理、高さはピッチ変換（rubberband）、音量・ポーズは波形処理。ポーズ初期値(150/370ms)では自然な間を維持。"));
                            });

                        ui.separator();
                        ui.strong(t("演出タグ"));
                        let edit_id = card_text_edit_id(&card.id);
                        let live_selection = egui::text_edit::TextEditState::load(ui.ctx(), edit_id)
                            .and_then(|st| st.cursor.char_range())
                            .map(|range| {
                                let [a, b] = range.sorted_cursors();
                                (a.index.0.min(b.index.0), a.index.0.max(b.index.0))
                            });
                        let selection = ui
                            .data_mut(|d| d.get_temp::<(String, (usize, usize))>(tag_selection_memory_id()))
                            .filter(|(cid, _)| cid == &card.id)
                            .map(|(_, sel)| sel)
                            .or(live_selection);
                        let active_tag = selection
                            .and_then(|(a, b)| store::enclosing_scoped_tag(&card.text, a, b))
                            .map(|sp| sp.name);
                        let mut new_cursor: Option<usize> = None;
                        let mut strip_no_tag = false;
                        ui.horizontal_wrapped(|ui| {
                            for (tag, hint_key) in [
                                ("whisper", "ささやくように（ささやき声）"),
                                ("emphasis", "単語・短い句を強調"),
                                ("soft", "やわらかく穏やかな、静かな声（ささやきではない）"),
                                ("fast", "速く話す"),
                                ("slow", "ゆっくり、引き伸ばして話す"),
                                ("stress", "単語に強い強勢を置く"),
                                ("forceful", "力強く、大きく、響かせて"),
                            ] {
                                let active = active_tag.as_deref() == Some(tag);
                                if ui
                                    .add(egui::Button::new(format!("<{tag}>")).small().selected(active))
                                    .on_hover_text(t(hint_key))
                                    .clicked()
                                {
                                    let (text, cursor) =
                                        store::toggle_or_replace_scoped_tag(&card.text, selection, tag);
                                    card.text = text;
                                    new_cursor = Some(cursor);
                                }
                            }
                            if ui
                                .small_button("[...]")
                                .on_hover_text(t("[...] 自由記述タグ（英語）: delivery タグ（後続の話し方）や event タグ（その位置の音）を書く"))
                                .clicked()
                            {
                                let (text, cursor) =
                                    store::wrap_selection_with_pair(&card.text, selection, "[", "]");
                                card.text = text;
                                new_cursor = Some(cursor);
                            }
                            if ui
                                .small_button(t("タグを外す"))
                                .on_hover_text(t("カーソル位置のタグ、または選択範囲内のタグを外します"))
                                .clicked()
                            {
                                if let Some((text, cursor)) = store::strip_tags_at(&card.text, selection) {
                                    card.text = text;
                                    new_cursor = Some(cursor);
                                } else {
                                    strip_no_tag = true;
                                }
                            }
                        });
                        if strip_no_tag {
                            self.set_status(t("カーソル位置または選択範囲に外せるタグがありません。"));
                        }
                        ui.small(t("公式のタグ付き例文:"));
                        let mut chosen_ex: Option<&'static str> = None;
                        egui::ComboBox::from_id_salt("card_official_tag_text_examples")
                            .width(ui.available_width())
                            .selected_text(t("例文を選んで挿入…"))
                            .show_ui(ui, |ui| {
                                for &ex in store::OFFICIAL_TAG_TEXT_EXAMPLES.iter() {
                                    let label: String = {
                                        let count = ex.chars().count();
                                        if count > 64 {
                                            format!("{}…", ex.chars().take(61).collect::<String>())
                                        } else {
                                            ex.to_string()
                                        }
                                    };
                                    if ui.selectable_label(false, label).on_hover_text(ex).clicked() {
                                        chosen_ex = Some(ex);
                                    }
                                }
                            });
                        if let Some(ex) = chosen_ex {
                            let chars_now: Vec<char> = card.text.chars().collect();
                            let (a, b) = match selection {
                                Some((a, b)) if a <= chars_now.len() && b <= chars_now.len() => (a, b),
                                _ => (chars_now.len(), chars_now.len()),
                            };
                            let (a, b) = if a <= b { (a, b) } else { (b, a) };
                            let mut next_text: String = chars_now[..a].iter().collect();
                            next_text.push_str(ex);
                            next_text.extend(chars_now[b..].iter());
                            let cursor_after = a + ex.chars().count();
                            card.text = next_text;
                            new_cursor = Some(cursor_after);
                        }
                        if let Some(pos) = new_cursor {
                            if let Some(mut st) = egui::text_edit::TextEditState::load(ui.ctx(), edit_id) {
                                st.cursor.set_char_range(Some(egui::text_selection::CCursorRange::one(
                                    egui::epaint::text::cursor::CCursor::new(pos),
                                )));
                                st.store(ui.ctx(), edit_id);
                                ui.ctx().memory_mut(|m| m.request_focus(edit_id));
                            }
                        }
                        ui.small(t("タグボタンは選択中の文字を囲みます（選択がなければカーソル位置に空の対を挿入します）。テキスト欄で [ または < を入力するとタグ候補が出ます（↑↓で選択、Enter または Tab で確定、Esc で閉じる）。候補のラベルは学習データでの使用頻度（とてもよく使われる／よく使われる／やや少ない）で、よく使われるものほど確実です。<whisper> <emphasis> <soft> <fast> <slow> <stress> <forceful> は閉じタグまで適用され、[...] には [soft breathy giggle] のような英語の自由記述を入れます。"));
                        ui.small(t("区間タグは中にカーソルを置いて同じタグを押すと解除、別のタグを押すと置き換え、「タグを外す」でカーソル位置または選択範囲のタグをまとめて削除できます。"));

                        let tag_problems = store::tag_issues(&card.text);
                        for issue in &tag_problems {
                            let msg = match issue {
                                store::TagIssue::UnknownScoped(tok) => trf!(
                                    "未対応のタグ {} です（範囲タグは公式の 7 種 <whisper> <emphasis> <soft> <fast> <slow> <stress> <forceful> のみ）。",
                                    tok
                                ),
                                store::TagIssue::Unclosed(name) => trf!(
                                    "<{}> が閉じられていません（公式仕様: 閉じタグのない範囲タグは残りの全文に適用されます）。",
                                    name
                                ),
                                store::TagIssue::UnexpectedClose(name) => trf!(
                                    "</{}> に対応する開始タグ <{}> がありません。",
                                    name,
                                    name
                                ),
                                store::TagIssue::MismatchedClose { open, found } => trf!(
                                    "<{}> の内側で </{}> が閉じられています（正しい入れ子にしてください）。",
                                    open,
                                    found
                                ),
                            };
                            ui.colored_label(egui::Color32::from_rgb(180, 110, 0), msg);
                        }
                        if tag_problems.is_empty() && !card.text.trim().is_empty() && !store::has_any_tag(&card.text) {
                            ui.small(t("タグがありません。タグなしの文章は、Style Caption で感情を指定しても平坦になりやすいです。表現を付けたいときは冒頭に [calm, measured narration] などの delivery タグを置いてください（中立の朗読ならタグなしでも可）。"));
                        }
                        egui::CollapsingHeader::new(t("タグとキャプションの書き方（公式仕様）")).show(ui, |ui| {
                            ui.small(t("・タグは英語の小文字で書き、読み上げられません（音声になりません）。"));
                            ui.small(t("・自由記述タグ [...] は2種類: delivery タグ（後続の話し方を指定。2〜3語をカンマ区切りで、冒頭や話し方が変わる位置に置く。例: [calm, measured narration] [shy, breathy] [cheerful and animated]）と event タグ（その位置で鳴る音。例: [soft inhalation] [pause] [sharp gasp] [soft breathy giggle]）。"));
                            ui.small(t("・範囲タグ（公式の7種）: <whisper> ささやき声 / <emphasis> 単語・句の強調 / <soft> やわらかく穏やかな静かな声（ささやきではない） / <fast> 速く / <slow> ゆっくり引き伸ばして（fast と slow は予測長さも変える） / <stress> 単語への強い強勢（最も少ない） / <forceful> 力強く大きく響かせて。入れ子にでき、[...] を内側に書けます。"));
                            ui.small(t("・範囲タグは必ず閉じる。閉じタグのない開始タグは、公式仕様では残りの全文に適用されます。"));
                            ui.small(t("・タグのない文章は平坦になりやすい（Style Caption で感情を指定しても）。表現を付けたいときは冒頭に delivery タグを置く。中立の朗読ならタグなしでも可。"));
                            ui.small(t("・Voice Caption = 「誰が話すか」（年齢・性別・声の高さ・響き・質感）。Style Caption = 「どう話すか」（感情・態度・速さ・音量・抑揚・明瞭さ）。混ぜない。日本語・英語どちらも可、1〜2文。"));
                        });

                        let applied = if dict_enabled {
                            apply_dictionary_preserving_tags(&card.text, &dictionary)
                        } else {
                            card.text.clone()
                        };
                        let empty_dict = Dictionary::new();
                        let est_dict = if dict_enabled { &dictionary } else { &empty_dict };
                        if applied.trim() != card.text.trim() && !card.text.trim().is_empty() {
                            ui.small(trf!("読み辞書適用後: {}", applied));
                        }
                        let est = estimate_seconds(&card.text, est_dict, duration_scale);
                        ui.small(trf!(
                            "推定長: {} 秒 ／ タグ除外文字数: {} （モデル上限 {} 秒）",
                            format!("{:.1}", est),
                            plain_length(&card.text),
                            format!("{:.0}", MODEL_MAX_SECONDS)
                        ));

                        ui.separator();
                        egui::CollapsingHeader::new(t("生成設定（全カード共通）")).show(ui, |ui| {
                            self.generation_settings_ui(ui);
                        });
                    });

                if let Some(pos) = self.project.cards.iter().position(|c| c.id == card_id) {
                    self.project.cards[pos] = card;
                }
            });
    }

    fn generation_settings_ui(&mut self, ui: &mut egui::Ui) {
        let g = &mut self.project.generation;
        ui.horizontal(|ui| {
            ui.label("duration_scale:");
            ui.add(egui::DragValue::new(&mut g.duration_scale).range(0.5..=2.0).speed(0.01));
        });
        ui.horizontal(|ui| {
            ui.label(t("候補数:"));
            ui.add(egui::DragValue::new(&mut g.num_candidates).range(1..=32).speed(0.2));
        });
        optional_i64(ui, t("計算回数 steps"), &mut g.steps, 1, 120, 40);
        optional_i64(ui, t("シード seed"), &mut g.seed, 0, store::MAX_SEED, 0);
        optional_f64(ui, t("長さ秒 seconds"), &mut g.seconds, 0.5, 60.0, 10.0);
        optional_f64(ui, t("上限秒数 max_seconds"), &mut g.max_seconds, 0.5, 60.0, 60.0);
        ui.checkbox(&mut g.split_long_text, t("長文を自動分割する（split_long_text）"));
        optional_f64(ui, t("参照音声の上限秒数 max_ref_seconds（0以下で無制限）"), &mut g.max_ref_seconds, -1.0, 3600.0, 30.0);
        ui.collapsing(t("トークン上限（上級者向け）"), |ui| {
            optional_usize(ui, "max_text_len", &mut g.max_text_len, 1, 4096, 1024);
            optional_usize(ui, "max_voice_len", &mut g.max_voice_len, 1, 4096, 256);
            optional_usize(ui, "max_style_len", &mut g.max_style_len, 1, 4096, 256);
        });
        ui.collapsing(t("CFG（標準 v5 のみ有効・MF/PDD では無視）"), |ui| {
            egui::Grid::new("cfg_grid").num_columns(2).show(ui, |ui| {
                ui.label("cfg_scale_text"); ui.add(egui::DragValue::new(&mut g.cfg_scale_text).range(0.0..=10.0).speed(0.05)); ui.end_row();
                ui.label("cfg_scale_speaker"); ui.add(egui::DragValue::new(&mut g.cfg_scale_speaker).range(0.0..=10.0).speed(0.05)); ui.end_row();
                ui.label("cfg_scale_voice"); ui.add(egui::DragValue::new(&mut g.cfg_scale_voice).range(0.0..=10.0).speed(0.05)); ui.end_row();
                ui.label("cfg_scale_style"); ui.add(egui::DragValue::new(&mut g.cfg_scale_style).range(0.0..=10.0).speed(0.05)); ui.end_row();
                ui.label("cfg_scale_tag"); ui.add(egui::DragValue::new(&mut g.cfg_scale_tag).range(0.0..=10.0).speed(0.05)); ui.end_row();
                ui.label("cfg_guidance_mode");
                egui::ComboBox::from_id_salt("cfg_mode")
                    .selected_text(g.cfg_guidance_mode.clone())
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut g.cfg_guidance_mode, "independent".to_string(), "independent");
                        ui.selectable_value(&mut g.cfg_guidance_mode, "alternating".to_string(), "alternating");
                    });
                ui.end_row();
                ui.label("cfg_min_t"); ui.add(egui::DragValue::new(&mut g.cfg_min_t).range(0.0..=1.0).speed(0.01)); ui.end_row();
                ui.label("cfg_max_t"); ui.add(egui::DragValue::new(&mut g.cfg_max_t).range(0.0..=1.0).speed(0.01)); ui.end_row();
                ui.label("cfg_min_t_voice"); ui.add(egui::DragValue::new(&mut g.cfg_min_t_voice).range(0.0..=1.0).speed(0.01)); ui.end_row();
                ui.label("cfg_min_t_style"); ui.add(egui::DragValue::new(&mut g.cfg_min_t_style).range(0.0..=1.0).speed(0.01)); ui.end_row();
                ui.label("cfg_min_t_tag"); ui.add(egui::DragValue::new(&mut g.cfg_min_t_tag).range(0.0..=1.0).speed(0.01)); ui.end_row();
                ui.label("t_schedule_mode");
                egui::ComboBox::from_id_salt("t_schedule_mode")
                    .selected_text(g.t_schedule_mode.clone())
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut g.t_schedule_mode, "linear".to_string(), "linear");
                        ui.selectable_value(&mut g.t_schedule_mode, "sway".to_string(), "sway");
                    });
                ui.end_row();
                ui.label("sway_coeff");
                ui.add_enabled(
                    g.t_schedule_mode == "sway",
                    egui::DragValue::new(&mut g.sway_coeff).range(-1.0..=1.5).speed(0.05),
                );
                ui.end_row();
                ui.label("speaker_uncond_mode");
                egui::ComboBox::from_id_salt("speaker_uncond_mode")
                    .selected_text(g.speaker_uncond_mode.clone())
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut g.speaker_uncond_mode, "mask".to_string(), "mask");
                        ui.selectable_value(&mut g.speaker_uncond_mode, "noise".to_string(), "noise");
                    });
                ui.end_row();
            });
            optional_f64(ui, "speaker_kv_scale", &mut g.speaker_kv_scale, 0.01, 10.0, 1.0);
            optional_f64(ui, "speaker_kv_min_t", &mut g.speaker_kv_min_t, 0.0, 1.0, 0.9);
            optional_i64(ui, "speaker_kv_max_layers", &mut g.speaker_kv_max_layers, 1, 12, 12);
            optional_f64(ui, "truncation_factor", &mut g.truncation_factor, 0.01, 10.0, 0.9);
            optional_f64(ui, "rescale_k", &mut g.rescale_k, 0.01, 100.0, 1.0);
            optional_f64(ui, "rescale_sigma", &mut g.rescale_sigma, 0.01, 100.0, 1.0);
        });
        ui.collapsing(t("末尾無音トリム（trim_tail）"), |ui| {
            ui.checkbox(&mut g.trim_tail, t("末尾のフラット区間をトリムする"));
            ui.add_enabled_ui(g.trim_tail, |ui| {
                egui::Grid::new("tail_trim_grid").num_columns(2).show(ui, |ui| {
                    ui.label("tail_window_size");
                    ui.add(egui::DragValue::new(&mut g.tail_window_size).range(1..=1500).speed(1));
                    ui.end_row();
                    ui.label("tail_std_threshold");
                    ui.add(egui::DragValue::new(&mut g.tail_std_threshold).range(0.0001..=10.0).speed(0.005));
                    ui.end_row();
                    ui.label("tail_mean_threshold");
                    ui.add(egui::DragValue::new(&mut g.tail_mean_threshold).range(0.0001..=10.0).speed(0.005));
                    ui.end_row();
                });
            });
        });
    }

    fn start_generate_split_joined(&mut self) {
        let idx = self.project.selected_index();
        let card = self.project.cards[idx].clone();
        if card.text.trim().is_empty() {
            self.set_error(t("生成対象の文章がありません。"));
            return;
        }
        // Generation checks model limits: splits only on overflow, synthesizes each chunk
        // in order and joins everything into one audio file.
        self.start_generate(false, true);
    }

    fn start_generate(&mut self, all: bool, force_split: bool) {
        if self.busy.is_some() {
            return;
        }
        self.error_message.clear();
        self.status_message.clear();
        let mut generation = self.project.generation.clone();
        if let Err(e) = generation.validate() {
            self.set_error(e);
            return;
        }
        let dict = if self.project.dictionary_enabled {
            self.dictionary.clone()
        } else {
            Dictionary::new()
        };
        let any_long = self
            .project
            .cards
            .iter()
            .any(|c| card_text_is_long(&c.text, &dict, generation.duration_scale));
        if any_long && !self.settings.long_split_enabled {
            self.settings.long_split_enabled = true;
            self.persist_settings();
        }
        let selected_id = self.project.selected.clone();
        let indices: Vec<usize> = if all {
            (0..self.project.cards.len())
                .filter(|i| !self.project.cards[*i].text.trim().is_empty())
                .collect()
        } else {
            self.project
                .cards
                .iter()
                .position(|c| c.id == selected_id && !c.text.trim().is_empty())
                .map(|i| vec![i])
                .unwrap_or_default()
        };
        if indices.is_empty() {
            self.set_error(t("生成対象の文章がありません。"));
            return;
        }
        let selected_set: std::collections::HashSet<usize> = indices.iter().copied().collect();
        let mut requests = Vec::new();
        for &idx in &indices {
            let card = &self.project.cards[idx];
            let ordinal = idx + 1;
            let (voice_name, voice_model, voice_audio, voice_caption, base_style, spec) =
                match card.speaker_mode.as_str() {
                    "none" | "voice_caption" => {
                        let mid = if card.model_id.trim().is_empty() {
                            models::DEFAULT_MODEL_ID.to_string()
                        } else {
                            models::map_model_alias(&card.model_id)
                        };
                        let spec = match models::resolve_model(&self.root, &mid) {
                            Some(s) => s,
                            None => {
                                self.set_error(trf!("{}番のカードの話者モデルが未対応です。話者を選び直してください。", ordinal));
                                return;
                            }
                        };
                        let is_vd = card.speaker_mode == "voice_caption";
                        if is_vd {
                            if !spec.supports_voice_design {
                                self.set_error(t("公式高速版（v5-MF）は「言葉から声を作る」に対応していません。標準 v5 または高速 PDD モデルを選んでください。"));
                                return;
                            }
                            if card.voice_caption.trim().is_empty() {
                                self.set_error(t("声の説明（Voice Caption）を入力してください。"));
                                return;
                            }
                        }
                        let vname = if is_vd { "voice_design" } else { "auto" };
                        (
                            vname.to_string(),
                            spec.id.to_string(),
                            None,
                            if is_vd { card.voice_caption.trim().to_string() } else { String::new() },
                            card.style_caption.clone(),
                            spec,
                        )
                    }
                    _ => {
                        let voice = match self.voices.iter().find(|v| v.id == card.voice_id) {
                            Some(v) => v.clone(),
                            None => {
                                self.set_error(trf!("{}番のカードの話者を選んでください。", ordinal));
                                return;
                            }
                        };
                        let spec = match models::resolve_model(&self.root, &voice.model) {
                            Some(s) => s,
                            None => {
                                self.set_error(trf!("{}番のカードの話者モデルが未対応です。話者を選び直してください。", ordinal));
                                return;
                            }
                        };
                        let audio_path = self.root.join(&voice.audio);
                        if !audio_path.is_file() {
                            self.set_error(trf!("{}番の話者「{}」のお手本音声が見つかりません。", ordinal, voice.name));
                            return;
                        }
                        let style = if card.style_caption.trim().is_empty() {
                            voice.style().to_string()
                        } else {
                            card.style_caption.clone()
                        };
                        (
                            voice.name.clone(),
                            voice.model.clone(),
                            Some(audio_path),
                            String::new(),
                            style,
                            spec,
                        )
                    }
                };
            let fetched = if spec.is_custom {
                spec.local_path.as_ref().map(|p| p.is_file()).unwrap_or(false)
            } else {
                self.models
                    .iter()
                    .find(|m| m.spec.id == spec.id)
                    .map(|m| m.fetched)
                    .unwrap_or(false)
            };
            if !fetched {
                self.set_error(trf!(
                    "モデル「{}」が未ダウンロードです。モデルタブからダウンロードしてください。",
                    spec.display_name()
                ));
                return;
            }
            let condition_text = apply_dictionary_preserving_tags(&card.text, &dict);
            let mut prev_card_id = None;
            let mut prev_raw = None;
            let mut prev_text = None;
            if card.continuation {
                if idx == 0 {
                    self.set_error(t("1番のカードでは続き生成をオンにできません。").to_string());
                    return;
                }
                let prev = &self.project.cards[idx - 1];
                prev_card_id = Some(prev.id.clone());
                prev_text = Some(apply_dictionary_preserving_tags(&prev.text, &dict));
                if let Some(res) = &prev.result {
                    if !res.raw_path.is_empty() && Path::new(&res.raw_path).is_file() {
                        prev_raw = Some(PathBuf::from(&res.raw_path));
                    } else if !res.path.is_empty() && Path::new(&res.path).is_file() {
                        prev_raw = Some(PathBuf::from(&res.path));
                    }
                }
                let prev_in_job = selected_set.contains(&(idx - 1));
                if prev_raw.is_none() && !prev_in_job {
                    self.set_error(trf!(
                        "{}番のカードを続き生成するには、先に前のセリフ（{}番）の音声を生成してください。",
                        ordinal, idx
                    ));
                    return;
                }
            }
            if let Err(e) = card.effects.validate() {
                self.set_error(trf!("{}番の音声効果: {}", ordinal, e));
                return;
            }
            let mut style_caption = base_style;
            let fx_instruction = card.effects.instruction_suffix();
            if !fx_instruction.is_empty() {
                if !style_caption.trim().is_empty() {
                    style_caption.push('。');
                }
                style_caption.push_str(&fx_instruction);
            }
            let split_long = !card.continuation
                && generation.split_long_text
                && (force_split
                    || self.settings.long_split_enabled
                    || card_text_is_long(&card.text, &dict, generation.duration_scale));
            requests.push(GenerateCardJob {
                card_id: card.id.clone(),
                ordinal,
                card_text: card.text.clone(),
                condition_text,
                voice_name,
                voice_model,
                voice_audio,
                voice_caption,
                style_caption,
                continuation: card.continuation,
                prev_card_id,
                prev_raw,
                prev_text,
                speed: card.speed,
                silence: card.silence,
                effects: card.effects.clone(),
                generation: generation.clone(),
                codec_decoder: self.settings.codec_decoder.clone(),
                max_seconds: generation.max_seconds.unwrap_or(spec.max_seconds),
                split_long,
                signature: crate::features::card_signature(
                    &self.project,
                    idx,
                    card,
                    &self.voices,
                    &dict,
                ),
            });
            if let Some(c) = self.project.cards.get_mut(idx) {
                c.status = "待機中".to_string();
                c.error.clear();
            }
        }
        self.busy = Some(t("音声生成中…").to_string());
        self.progress = 0.0;
        self.progress_label = t("準備中…").to_string();
        self.cancel.store(false, Ordering::Relaxed);
        let _ = store::save_project(&self.root, &self.project);
        spawn_generate(
            self.engine.clone(),
            self.root.clone(),
            requests,
            self.settings.clone(),
            self.tx.clone(),
            self.cancel.clone(),
        );
    }

    // ------------------------------------------------------------------ train tab (Speaker Inversion)

    fn train_clips_panel(&mut self, ui: &mut egui::Ui) {
        egui::Panel::right("train_clips_panel")
            .resizable(true)
            .default_size(480.0)
            .min_size(340.0)
            .max_size(760.0)
            .show(ui, |ui| {
                ui.add_space(4.0);
                ui.strong(t("2. クリップ＆文字起こし確認・編集"));
                ui.add_space(4.0);
                let mut save_clicked = false;
                let mut preview_path: Option<PathBuf> = None;
                let mut err_msg: Option<String> = None;
                if let Some(ds) = self.train_dataset.as_mut() {
                    let total_n = ds.clips.len();
                    let enabled_n = ds
                        .clips
                        .iter()
                        .filter(|c| c.enabled && !c.text.trim().is_empty())
                        .count();
                    let enabled_dur: f64 = ds
                        .clips
                        .iter()
                        .filter(|c| c.enabled && !c.text.trim().is_empty())
                        .map(|c| c.duration)
                        .sum();
                    let summary = trf!(
                        "クリップ数: {} 件（有効 {} 件 / 合計 {} 秒）",
                        total_n,
                        enabled_n,
                        format!("{:.1}", enabled_dur)
                    );
                    let color = if enabled_dur >= 120.0 {
                        egui::Color32::from_rgb(35, 140, 70)
                    } else if enabled_dur < 60.0 {
                        egui::Color32::from_rgb(190, 120, 0)
                    } else {
                        ui.visuals().text_color()
                    };
                    ui.colored_label(color, summary);
                    ui.small(t("文字起こしが空または誤っている箇所はここで修正すると学習精度が上がります（合計 1〜2 分以上推奨）。"));
                    ui.horizontal_wrapped(|ui| {
                        if ui.button(t("データセット保存")).clicked() {
                            save_clicked = true;
                        }
                        if ui.button(t("全選択")).clicked() {
                            for c in &mut ds.clips {
                                c.enabled = !c.text.trim().is_empty();
                            }
                        }
                        if ui.button(t("全解除")).clicked() {
                            for c in &mut ds.clips {
                                c.enabled = false;
                            }
                        }
                        if ui.button("■").on_hover_text(t("停止")).clicked() {
                            audio::stop_playback();
                        }
                    });
                    ui.add_space(4.0);
                    let mut remove_idx: Option<usize> = None;
                    egui::ScrollArea::vertical()
                        .id_salt("train_clips_scroll")
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            for (idx, clip) in ds.clips.iter_mut().enumerate() {
                                ui.group(|ui| {
                                    ui.horizontal(|ui| {
                                        ui.checkbox(&mut clip.enabled, "");
                                        ui.strong(format!("#{}", idx + 1));
                                        if ui.small_button("▶").clicked() {
                                            preview_path = Some(PathBuf::from(&clip.wav_path));
                                        }
                                        ui.small(format!("{:.1}s", clip.duration));
                                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                            if ui.small_button("×").clicked() {
                                                remove_idx = Some(idx);
                                            }
                                        });
                                    });
                                    ui.add(
                                        egui::TextEdit::multiline(&mut clip.text)
                                            .desired_rows(2)
                                            .desired_width(ui.available_width()),
                                    );
                                    let mut vc = clip.voice_captions.join("\n");
                                    if ui
                                        .add(
                                            egui::TextEdit::multiline(&mut vc)
                                                .desired_rows(1)
                                                .desired_width(ui.available_width())
                                                .hint_text(t("Voice caption（任意・1行1候補）")),
                                        )
                                        .changed()
                                    {
                                        clip.voice_captions = vc
                                            .lines()
                                            .map(|l| l.trim().to_string())
                                            .filter(|l| !l.is_empty())
                                            .collect();
                                    }
                                    let mut sc = clip.style_captions.join("\n");
                                    if ui
                                        .add(
                                            egui::TextEdit::multiline(&mut sc)
                                                .desired_rows(1)
                                                .desired_width(ui.available_width())
                                                .hint_text(t("Style caption（任意・1行1候補）")),
                                        )
                                        .changed()
                                    {
                                        clip.style_captions = sc
                                            .lines()
                                            .map(|l| l.trim().to_string())
                                            .filter(|l| !l.is_empty())
                                            .collect();
                                    }
                                });
                                ui.add_space(2.0);
                            }
                        });
                    if let Some(ri) = remove_idx {
                        ds.clips.remove(ri);
                    }
                    if save_clicked {
                        ds.name = self.train_speaker_name.trim().to_string();
                        ds.model_id = self.train_model.clone();
                        ds.style_caption = self.train_style.trim().to_string();
                        match crate::train::save_dataset(ds) {
                            Ok(p) => {
                                self.set_status(trf!("データセットを保存しました: {}", p.display()));
                            }
                            Err(e) => err_msg = Some(e),
                        }
                    }
                } else {
                    ui.weak(t("まだデータセットがありません。上の「データセットを自動作成」または「既存データセットを開く…」から読み込んでください。"));
                }
                if let Some(p) = preview_path {
                    if let Err(e) = audio::play_audio(&p) {
                        self.set_error(e);
                    }
                }
                if let Some(e) = err_msg {
                    self.set_error(e);
                }
            });
    }

    fn train_tab(&mut self, ui: &mut egui::Ui) {
        let dropped: Vec<PathBuf> = ui.ctx().input(|i| {
            i.raw
                .dropped_files
                .iter()
                .map(|f| f.path().to_path_buf())
                .filter(|p| {
                    let ext = p
                        .extension()
                        .and_then(|e| e.to_str())
                        .map(|e| e.to_ascii_lowercase())
                        .unwrap_or_default();
                    audio::REFERENCE_AUDIO_EXTS.contains(&ext.as_str())
                        || audio::REFERENCE_VIDEO_EXTS.contains(&ext.as_str())
                })
                .collect()
        });
        if !dropped.is_empty() {
            let added = append_unique_paths(&mut self.train_sources, &dropped);
            if added > 0 {
                self.set_status(trf!("{} 件のファイルを追加しました。", added));
            }
        }

        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            ui.heading(t("Speaker Inversion 学習（.speaker.safetensors 生成）"));
            ui.small(t("同一話者の音声・動画（数分〜数十分推奨）から BGM 除去 → 発話分割 → 日本語文字起こし → Speaker Inversion 学習までをローカル完結で実行します。ベースモデルの表現力を壊さず、作成したファイルはそのまま話者として使えます。"));
            ui.add_space(8.0);

            // Step 1: Source files -> dataset auto-build
            ui.group(|ui| {
                ui.strong(t("1. 学習素材（音声・動画）→ データセット自動作成"));
                ui.add_space(4.0);
                egui::Grid::new("train_step1_grid").num_columns(2).show(ui, |ui| {
                    ui.label(t("名前"));
                    ui.add(
                        egui::TextEdit::singleline(&mut self.train_speaker_name)
                            .desired_width((ui.available_width() - 80.0).clamp(160.0, 280.0))
                            .hint_text(t("例: 話者A")),
                    );
                    ui.end_row();
                });
                ui.horizontal_wrapped(|ui| {
                    if ui.button(t("＋ ファイルを追加…")).clicked() {
                        let mut exts: Vec<&str> = audio::REFERENCE_AUDIO_EXTS.to_vec();
                        exts.extend_from_slice(audio::REFERENCE_VIDEO_EXTS);
                        if let Some(paths) = rfd::FileDialog::new()
                            .add_filter(t("音声・動画"), &exts)
                            .pick_files()
                        {
                            let added = append_unique_paths(&mut self.train_sources, &paths);
                            if added > 0 {
                                self.set_status(trf!("{} 件のファイルを追加しました。", added));
                            }
                        }
                    }
                    if ui
                        .add_enabled(!self.train_sources.is_empty(), egui::Button::new(t("すべてクリア")))
                        .clicked()
                    {
                        self.train_sources.clear();
                    }
                    if ui.button(t("既存データセットを開く…")).clicked() {
                        if let Some(path) = rfd::FileDialog::new()
                            .add_filter("dataset.json", &["json"])
                            .set_directory(self.root.join("training"))
                            .pick_file()
                        {
                            match crate::train::load_dataset(&path) {
                                Ok(ds) => {
                                    let count = ds.clips.len();
                                    let name = ds.name.clone();
                                    self.train_speaker_name = ds.name.clone();
                                    if !ds.model_id.is_empty() {
                                        self.train_model = ds.model_id.clone();
                                    }
                                    self.train_style = ds.style_caption.clone();
                                    if let Some(out) = &ds.output_safetensors {
                                        self.train_last_output = out.clone();
                                    }
                                    self.train_dataset = Some(ds);
                                    self.set_status(trf!(
                                        "データセットを読み込みました: {}（{} 件）",
                                        name,
                                        count
                                    ));
                                }
                                Err(e) => self.set_error(e),
                            }
                        }
                    }
                });
                ui.small(t("audio/video ファイルを複数選択またはドラッグ＆ドロップできます。"));

                if !self.train_sources.is_empty() {
                    ui.small(trf!("選択中: {} 件", self.train_sources.len()));
                    let mut move_up = None;
                    let mut move_down = None;
                    let mut remove_idx = None;
                    let len = self.train_sources.len();
                    for (idx, pstr) in self.train_sources.iter().enumerate() {
                        let fname = Path::new(pstr)
                            .file_name()
                            .and_then(|n| n.to_str())
                            .unwrap_or(pstr.as_str());
                        ui.horizontal(|ui| {
                            if ui.add_enabled(idx > 0, egui::Button::new("↑").small()).clicked() {
                                move_up = Some(idx);
                            }
                            if ui.add_enabled(idx + 1 < len, egui::Button::new("↓").small()).clicked() {
                                move_down = Some(idx);
                            }
                            if ui.add(egui::Button::new("×").small()).clicked() {
                                remove_idx = Some(idx);
                            }
                            ui.small(format!("{}. {}", idx + 1, fname)).on_hover_text(pstr);
                        });
                    }
                    if let Some(i) = move_up {
                        self.train_sources.swap(i - 1, i);
                    } else if let Some(i) = move_down {
                        self.train_sources.swap(i, i + 1);
                    } else if let Some(i) = remove_idx {
                        self.train_sources.remove(i);
                    }
                }

                ui.checkbox(&mut self.train_extract_vocals, t("人声のみ抽出（BGM・音楽を除去）"));
                ui.checkbox(&mut self.train_enhance_audio, t("残ノイズ・残響除去（RE-USE）"));
                ui.collapsing(t("VAD（発話分割）詳細設定"), |ui| {
                    egui::Grid::new("train_vad_opts").num_columns(2).show(ui, |ui| {
                        ui.label(t("最小発話 ms:"));
                        ui.add(egui::DragValue::new(&mut self.train_min_speech_ms).range(100..=5000).speed(50.0));
                        ui.end_row();
                        ui.label(t("最大発話 秒:"));
                        ui.add(egui::DragValue::new(&mut self.train_max_speech_s).range(2.0..=25.0).speed(0.5));
                        ui.end_row();
                        ui.label(t("無音区切り ms:"));
                        ui.add(egui::DragValue::new(&mut self.train_min_silence_ms).range(100..=3000).speed(50.0));
                        ui.end_row();
                        ui.label(t("前後の余白 ms:"));
                        ui.add(egui::DragValue::new(&mut self.train_speech_pad_ms).range(0..=1000).speed(25.0));
                        ui.end_row();
                    });
                });

                ui.add_space(4.0);
                let can_build = self.busy.is_none()
                    && !self.train_speaker_name.trim().is_empty()
                    && !self.train_sources.is_empty();
                if ui
                    .add_enabled(
                        can_build,
                        egui::Button::new(t("データセットを自動作成（分離 → 分割 → 文字起こし）")),
                    )
                    .clicked()
                {
                    let cfg = crate::train::DatasetBuildConfig {
                        speaker_name: self.train_speaker_name.trim().to_string(),
                        model_id: self.train_model.clone(),
                        style_caption: self.train_style.trim().to_string(),
                        sources: self.train_sources.iter().map(PathBuf::from).collect(),
                        extract_vocals: self.train_extract_vocals,
                        enhance_audio: self.train_enhance_audio,
                        min_speech_ms: self.train_min_speech_ms,
                        max_speech_s: self.train_max_speech_s,
                        min_silence_ms: self.train_min_silence_ms,
                        speech_pad_ms: self.train_speech_pad_ms,
                    };
                    self.error_message.clear();
                    self.cancel = Arc::new(AtomicBool::new(false));
                    self.busy = Some(t("データセット作成中…").to_string());
                    self.progress = 0.0;
                    self.progress_label = t("データセット作成中…").to_string();
                    crate::train::spawn_build_dataset(
                        self.root.clone(),
                        cfg,
                        self.tx.clone(),
                        self.cancel.clone(),
                    );
                }
            });

            ui.add_space(8.0);

            // Step 3: Speaker Inversion training
            ui.group(|ui| {
                ui.strong(t("3. Speaker Inversion 学習（.speaker.safetensors 生成）"));
                ui.add_space(4.0);
                ui.label(t("モデル"));
                ui.horizontal_wrapped(|ui| {
                    model_combo(ui, "train_base_model", &mut self.train_model, &self.root, true);
                });
                ui.add_space(2.0);
                ui.label(t("話し方（Style Caption・任意）"));
                ui.add(
                    egui::TextEdit::singleline(&mut self.train_style)
                        .desired_width(ui.available_width()),
                );
                ui.add_space(4.0);
                egui::Grid::new("train_step3_grid").num_columns(2).show(ui, |ui| {
                    ui.label(t("トークン数:"));
                    ui.add(egui::DragValue::new(&mut self.train_tokens).range(4..=64));
                    ui.end_row();
                    ui.label(t("学習ステップ数:"));
                    ui.add(egui::DragValue::new(&mut self.train_steps).range(50..=10000).speed(50.0));
                    ui.end_row();
                    ui.label(t("学習率 (lr):"));
                    ui.add(egui::DragValue::new(&mut self.train_lr).range(0.0001..=0.1).speed(0.001));
                    ui.end_row();
                    ui.label(t("バッチサイズ:"));
                    ui.add(egui::DragValue::new(&mut self.train_batch_size).range(1..=16));
                    ui.end_row();
                    ui.label(t("シード:"));
                    ui.add(egui::DragValue::new(&mut self.train_seed).range(0..=999999));
                    ui.end_row();
                });
                ui.add_space(4.0);
                ui.label(t("継続学習用の初期 .speaker.safetensors（任意）:"));
                ui.horizontal(|ui| {
                    let w = (ui.available_width() - 90.0).max(120.0);
                    ui.add(egui::TextEdit::singleline(&mut self.train_init_embed).desired_width(w));
                    if ui.button(t("選ぶ…")).clicked() {
                        if let Some(p) = rfd::FileDialog::new()
                            .add_filter("Speaker Inversion", &["safetensors"])
                            .pick_file()
                        {
                            self.train_init_embed = p.to_string_lossy().into_owned();
                        }
                    }
                });
                ui.checkbox(&mut self.train_auto_register, t("学習完了後に自動で話者登録する"));

                let has_enabled = self
                    .train_dataset
                    .as_ref()
                    .map(|ds| ds.clips.iter().any(|c| c.enabled && !c.text.trim().is_empty()))
                    .unwrap_or(false);
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(
                            self.busy.is_none() && has_enabled,
                            egui::Button::new(t("学習を開始する")),
                        )
                        .clicked()
                    {
                        if let Some(mut ds) = self.train_dataset.clone() {
                            if !self.train_speaker_name.trim().is_empty() {
                                ds.name = self.train_speaker_name.trim().to_string();
                            }
                            ds.model_id = self.train_model.clone();
                            ds.style_caption = self.train_style.trim().to_string();
                            let cfg = crate::train::SpeakerTrainConfig {
                                dataset: ds,
                                tokens: self.train_tokens,
                                steps: self.train_steps,
                                lr: self.train_lr,
                                batch_size: self.train_batch_size,
                                seed: self.train_seed,
                                init_embed: self.train_init_embed.clone(),
                                auto_register: self.train_auto_register,
                            };
                            self.error_message.clear();
                            self.train_step = 0;
                            self.train_total_steps = self.train_steps;
                            self.train_loss = 0.0;
                            self.train_avg_loss = 0.0;
                            self.train_sps = 0.0;
                            self.train_stage.clear();
                            self.cancel = Arc::new(AtomicBool::new(false));
                            self.busy = Some(t("Speaker Inversion 学習中…").to_string());
                            self.progress = 0.0;
                            self.progress_label = t("Speaker Inversion 学習中…").to_string();
                            crate::train::spawn_train_speaker(
                                self.engine.clone(),
                                self.root.clone(),
                                cfg,
                                self.tx.clone(),
                                self.cancel.clone(),
                            );
                        }
                    }
                    if self.busy.is_some() && ui.button(t("中止")).clicked() {
                        self.cancel.store(true, Ordering::Relaxed);
                    }
                });

                if !self.train_device.is_empty() || self.train_step > 0 || !self.train_stage.is_empty() {
                    ui.add_space(4.0);
                    if self.train_step > 0 {
                        ui.label(trf!(
                            "実行機器: {} / Step {}/{} / Loss: {} / Avg: {} / {} it/s",
                            self.train_device,
                            self.train_step,
                            self.train_total_steps,
                            format!("{:.5}", self.train_loss),
                            format!("{:.5}", self.train_avg_loss),
                            format!("{:.2}", self.train_sps)
                        ));
                    } else if !self.train_stage.is_empty() {
                        ui.weak(format!("[{}] {}", self.train_device, self.train_stage));
                    }
                }
                if !self.train_last_output.is_empty() {
                    ui.horizontal(|ui| {
                        ui.label(t("学習結果:"));
                        ui.small(&self.train_last_output);
                        if ui.button(t("フォルダを開く")).clicked() {
                            if let Some(dir) = Path::new(&self.train_last_output).parent() {
                                let _ = std::process::Command::new("explorer.exe").arg(dir).spawn();
                            }
                        }
                    });
                }
            });
        });
    }

    // ------------------------------------------------------------------ LoRA tab

    fn lora_tab(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            ui.heading(t("LoRA 学習（マージ済み GGUF 出力）"));
            ui.label(t("同一話者のデータセットで DiT の LoRA アダプタと Duration Predictor を学習し、ベース GGUF にマージしたモデル（models/lora/）と PEFT 形式アダプタを出力します。"));
            ui.add_space(6.0);
            egui::Grid::new("lora_top_grid").num_columns(2).show(ui, |ui| {
                ui.label(t("データセット:"));
                ui.horizontal(|ui| {
                    if ui.button(t("既存データセットを開く…")).clicked() {
                        if let Some(p) = rfd::FileDialog::new()
                            .add_filter("JSON", &["json"])
                            .set_directory(self.root.join("training"))
                            .pick_file()
                        {
                            match crate::train::load_dataset(&p) {
                                Ok(ds) => {
                                    self.lora_dataset_path = p.to_string_lossy().into_owned();
                                    self.lora_dataset = Some(ds);
                                    self.error_message.clear();
                                }
                                Err(e) => self.set_error(e),
                            }
                        }
                    }
                    if let Some(ds) = &self.lora_dataset {
                        let enabled = ds.clips.iter().filter(|c| c.enabled && !c.text.trim().is_empty()).count();
                        ui.small(format!("{} ({} / {} clips)", ds.name, enabled, ds.clips.len()));
                    } else {
                        ui.small(t("未選択（学習タブで作成した dataset.json を選択）"));
                    }
                });
                ui.end_row();
                ui.label(t("ベースモデル:"));
                model_combo(ui, "lora_base_model", &mut self.lora_model, &self.root, false);
                ui.end_row();
                ui.label(t("出力名:"));
                ui.add(egui::TextEdit::singleline(&mut self.lora_output_name).desired_width(240.0).hint_text(t("空ならデータセット名")));
                ui.end_row();
                ui.label(t("LoRA プリセット:"));
                egui::ComboBox::from_id_salt("lora_preset")
                    .selected_text(self.lora_preset.clone())
                    .width(240.0)
                    .show_ui(ui, |ui| {
                        for p in ["speaker_attn_mlp", "diffusion_attn", "diffusion_attn_mlp", "all_attn", "diffusion_full", "adaln", "conditioning", "all_attn_mlp", "all_linear", "pretrained_backbone_attn", "pretrained_backbone_attn_mlp"] {
                            ui.selectable_value(&mut self.lora_preset, p.to_string(), p);
                        }
                    });
                ui.end_row();
            });
            ui.add_space(4.0);
            ui.strong(t("学習ハイパーパラメータ"));
            egui::Grid::new("lora_hp_grid").num_columns(2).show(ui, |ui| {
                ui.label(t("r (rank):"));
                ui.add(egui::DragValue::new(&mut self.lora_r).range(1..=256));
                ui.end_row();
                ui.label(t("alpha:"));
                ui.add(egui::DragValue::new(&mut self.lora_alpha).range(1.0..=1024.0).speed(1.0));
                ui.end_row();
                ui.label(t("学習率 (lr):"));
                ui.add(egui::DragValue::new(&mut self.lora_lr).range(0.000001..=0.01).speed(0.00001).fixed_decimals(6));
                ui.end_row();
                ui.label(t("学習ステップ数:"));
                ui.add(egui::DragValue::new(&mut self.lora_steps).range(1..=100000));
                ui.end_row();
                ui.label(t("バッチサイズ:"));
                ui.add(egui::DragValue::new(&mut self.lora_batch).range(1..=16));
                ui.end_row();
                ui.label(t("勾配累積:"));
                ui.add(egui::DragValue::new(&mut self.lora_grad_accum).range(1..=64));
                ui.end_row();
                ui.label(t("Warmup ステップ:"));
                ui.add(egui::DragValue::new(&mut self.lora_warmup).range(0..=10000));
                ui.end_row();
                ui.label(t("Stable ステップ:"));
                ui.add(egui::DragValue::new(&mut self.lora_stable).range(0..=100000));
                ui.end_row();
                ui.label(t("最小 LR 倍率:"));
                ui.add(egui::DragValue::new(&mut self.lora_min_lr_scale).range(0.0..=1.0).speed(0.01));
                ui.end_row();
                ui.label(t("シード:"));
                ui.add(egui::DragValue::new(&mut self.lora_seed).range(0..=999999));
                ui.end_row();
                ui.label(t("検証比率:"));
                ui.add(egui::DragValue::new(&mut self.lora_valid_ratio).range(0.01..=0.5).speed(0.01).fixed_decimals(2));
                ui.end_row();
                ui.label(t("検証間隔 (ステップ):"));
                ui.add(egui::DragValue::new(&mut self.lora_valid_every).range(1..=10000));
                ui.end_row();
            });
            ui.checkbox(&mut self.lora_train_duration, t("Duration Predictor も同時に全学習する"));
            ui.add_space(4.0);
            let can_start = self.lora_dataset.is_some() && self.busy.is_none();
            ui.horizontal(|ui| {
                if ui.add_enabled(can_start, egui::Button::new(t("LoRA 学習を開始"))).clicked() {
                    if let Some(ds) = self.lora_dataset.clone() {
                        let cfg = crate::train::LoraTrainConfig {
                            dataset: ds,
                            model_id: self.lora_model.clone(),
                            output_name: self.lora_output_name.clone(),
                            preset: self.lora_preset.clone(),
                            r: self.lora_r,
                            alpha: self.lora_alpha,
                            steps: self.lora_steps,
                            lr: self.lora_lr,
                            batch_size: self.lora_batch,
                            grad_accum: self.lora_grad_accum,
                            train_duration: self.lora_train_duration,
                            warmup_steps: self.lora_warmup,
                            stable_steps: self.lora_stable,
                            min_lr_scale: self.lora_min_lr_scale,
                            seed: self.lora_seed,
                            valid_ratio: self.lora_valid_ratio,
                            valid_every: self.lora_valid_every,
                        };
                        self.error_message.clear();
                        self.lora_step = 0;
                        self.lora_total_steps = self.lora_steps;
                        self.lora_rf = 0.0;
                        self.lora_rf_avg = 0.0;
                        self.lora_dur_huber = 0.0;
                        self.lora_dur_mae = 0.0;
                        self.lora_val = 0.0;
                        self.lora_best = 0.0;
                        self.lora_best_step = 0;
                        self.lora_sps = 0.0;
                        self.lora_stage.clear();
                        self.lora_last_gguf.clear();
                        self.cancel = Arc::new(AtomicBool::new(false));
                        self.busy = Some(t("LoRA 学習中…").to_string());
                        self.progress = 0.0;
                        self.progress_label = t("LoRA 学習中…").to_string();
                        crate::train::spawn_train_lora(
                            self.engine.clone(),
                            self.root.clone(),
                            cfg,
                            self.tx.clone(),
                            self.cancel.clone(),
                        );
                    }
                }
                if self.busy.is_some() && ui.button(t("中止")).clicked() {
                    self.cancel.store(true, Ordering::Relaxed);
                }
                if ui.button(t("models/lora を開く")).clicked() {
                    let dir = self.root.join("models").join("lora");
                    let _ = std::fs::create_dir_all(&dir);
                    let _ = std::process::Command::new("explorer.exe").arg(&dir).spawn();
                }
            });
            if self.busy.is_some() {
                ui.add(egui::ProgressBar::new(self.progress.clamp(0.0, 1.0)).show_percentage().text(self.progress_label.clone()));
            }
            if !self.lora_device.is_empty() || self.lora_step > 0 || !self.lora_stage.is_empty() {
                ui.add_space(4.0);
                if self.lora_step > 0 {
                    ui.label(format!(
                        "{} {} / Step {}/{} / RF loss: {:.5} / Avg: {:.5} / Dur Huber: {:.5} / Dur MAE: {:.2} / Val: {:.5} / Best: {:.5} (step {}) / {:.2} it/s",
                        t("実行機器:"),
                        self.lora_device,
                        self.lora_step,
                        self.lora_total_steps,
                        self.lora_rf,
                        self.lora_rf_avg,
                        self.lora_dur_huber,
                        self.lora_dur_mae,
                        self.lora_val,
                        self.lora_best,
                        self.lora_best_step,
                        self.lora_sps
                    ));
                } else if !self.lora_stage.is_empty() {
                    ui.weak(format!("[{}] {}", self.lora_device, self.lora_stage));
                }
            }
            if !self.lora_last_gguf.is_empty() {
                ui.horizontal(|ui| {
                    ui.label(t("マージ済み GGUF:"));
                    ui.small(&self.lora_last_gguf);
                });
            }
        });
    }

    // ------------------------------------------------------------------ voices tab

    fn add_clone_audio_paths(&mut self, incoming: Vec<PathBuf>) -> usize {
        let typed = self.new_voice_audio.trim().to_string();
        if !typed.is_empty() {
            let p = PathBuf::from(&typed);
            if p.is_file() {
                append_unique_paths(&mut self.new_voice_audios, &[p]);
                self.new_voice_audio.clear();
            }
        }
        append_unique_paths(&mut self.new_voice_audios, &incoming)
    }

    fn voices_tab(&mut self, ui: &mut egui::Ui) {
        // Support drag-and-drop of multiple audio/video/.gguf reference files onto the Voices tab.
        let dropped: Vec<PathBuf> = ui.ctx().input(|i| {
            i.raw
                .dropped_files
                .iter()
                .map(|f| f.path().to_path_buf())
                .filter(|p| {
                    let ext = p
                        .extension()
                        .and_then(|e| e.to_str())
                        .map(|e| e.to_ascii_lowercase())
                        .unwrap_or_default();
                    audio::REFERENCE_AUDIO_EXTS.contains(&ext.as_str())
                        || audio::REFERENCE_VIDEO_EXTS.contains(&ext.as_str())
                        || ext == "gguf"
                })
                .collect()
        });
        if !dropped.is_empty() {
            let added = self.add_clone_audio_paths(dropped);
            if added > 0 {
                self.set_status(trf!("{} 件のファイルを追加しました。", added));
            }
        }

        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            ui.heading(t("登録済みの声"));
            if self.voices.is_empty() {
                ui.label(t("まだ声が登録されていません。下の「新しい声を登録する」から追加してください。"));
            }
            let voices_snapshot = self.voices.clone();
            let mut delete_id: Option<String> = None;
            let mut select_id: Option<String> = None;
            for v in &voices_snapshot {
                let selected = v.id == self.selected_voice_id;
                ui.push_id(&v.id, |ui| {
                    ui.horizontal(|ui| {
                        if let Some(tex) = self.avatar_texture(ui.ctx(), &v.avatar) {
                            ui.add(egui::Image::new(egui::load::SizedTexture::new(
                                tex.id(),
                                egui::vec2(36.0, 36.0),
                            )));
                        }
                        let label = trf!("{} 【{}】", v.name, model_short(&v.model));
                        if ui.selectable_label(selected, label).clicked() {
                            select_id = Some(v.id.clone());
                        }
                        if !v.style().trim().is_empty() {
                            ui.small(shorten(v.style(), 26)).on_hover_text(v.style());
                        }
                        if ui.button(t("▶ 試聴")).clicked() {
                            let preview_p = if !v.preview_audio.is_empty() {
                                Some(self.root.join(&v.preview_audio))
                            } else {
                                None
                            };
                            let p = self.root.join(&v.audio);
                            let play_target = preview_p.filter(|pp| pp.is_file()).unwrap_or(p);
                            if engine::is_gguf_file(&play_target) {
                                self.set_status(t("事前エンコード済み音声（.gguf）は試聴再生できません。"));
                            } else {
                                match audio::play_audio(&play_target) {
                                    Ok(()) => self.set_status(trf!("試聴再生中: {}", v.name)),
                                    Err(e) => self.set_error(e),
                                }
                            }
                        }
                        if ui.button(t("削除")).clicked() {
                            delete_id = Some(v.id.clone());
                        }
                    });
                });
            }
            if let Some(id) = select_id {
                self.selected_voice_id = id.clone();
                if let Some(v) = self.voices.iter().find(|v| v.id == id) {
                    self.edit_voice_name = v.name.clone();
                    self.edit_voice_model = v.model.clone();
                    self.edit_voice_style = v.style().to_string();
                }
            }
            if let Some(id) = delete_id {
                if let Err(e) = self.delete_voice(&id) {
                    self.set_error(e);
                } else {
                    self.set_status(t("登録を削除しました。"));
                    if self.selected_voice_id == id {
                        self.selected_voice_id.clear();
                    }
                }
            }
            if !self.selected_voice_id.is_empty() && self.voices.iter().any(|v| v.id == self.selected_voice_id) {
                ui.separator();
                ui.strong(t("選択中の声を編集"));
                egui::Grid::new("voice_edit").num_columns(2).show(ui, |ui| {
                    ui.label(t("名前"));
                    ui.add(egui::TextEdit::singleline(&mut self.edit_voice_name).desired_width(300.0));
                    ui.end_row();
                    ui.label(t("モデル"));
                    model_combo(ui, "edit_voice_model", &mut self.edit_voice_model, &self.root, true);
                    ui.end_row();
                    ui.label(t("話し方（Style Caption）"));
                    ui.add(egui::TextEdit::multiline(&mut self.edit_voice_style).desired_rows(2).desired_width(340.0));
                    ui.end_row();
                });
                let avatar_rel = self
                    .voices
                    .iter()
                    .find(|v| v.id == self.selected_voice_id)
                    .map(|v| v.avatar.clone())
                    .unwrap_or_default();
                ui.horizontal(|ui| {
                    if !avatar_rel.is_empty() {
                        if let Some(tex) = self.avatar_texture(ui.ctx(), &avatar_rel) {
                            ui.add(egui::Image::new(egui::load::SizedTexture::new(
                                tex.id(),
                                egui::vec2(84.0, 84.0),
                            )));
                        }
                    }
                    if ui.button(t("アイコンを選ぶ…")).clicked() {
                        if let Some(path) = rfd::FileDialog::new()
                            .add_filter(t("画像"), &["png", "jpg", "jpeg"])
                            .pick_file()
                        {
                            match self.set_voice_avatar_from_path(&path) {
                                Ok(()) => self.set_status(t("アイコン画像を設定しました。")),
                                Err(e) => self.set_error(e),
                            }
                        }
                    }
                    if ui
                        .add_enabled(!avatar_rel.is_empty(), egui::Button::new(t("アイコンを削除")))
                        .clicked()
                    {
                        match self.delete_voice_avatar() {
                            Ok(()) => self.set_status(t("アイコン画像を削除しました。")),
                            Err(e) => self.set_error(e),
                        }
                    }
                });
                ui.horizontal(|ui| {
                    if ui.button(t("変更を保存")).clicked() {
                        match self.save_edited_voice() {
                            Ok(()) => self.set_status(t("話者の設定を更新しました。")),
                            Err(e) => self.set_error(e),
                        }
                    }
                    if ui.button(t("別の音声で置き換え（複数可）")).clicked() {
                        let mut exts: Vec<&str> = audio::REFERENCE_AUDIO_EXTS.to_vec();
                        exts.extend_from_slice(audio::REFERENCE_VIDEO_EXTS);
                        exts.push("gguf");
                        if let Some(paths) = rfd::FileDialog::new()
                            .add_filter(t("音声・動画"), &exts)
                            .pick_files()
                        {
                            if paths.len() == 1
                                && !self.voice_replace_extract_clean
                                && !engine::is_gguf_file(&paths[0])
                                && !engine::is_speaker_embed_file(&paths[0])
                            {
                                match self.replace_voice_audio(&paths[0]) {
                                    Ok(()) => self.set_status(t("参照音声を置き換えました。")),
                                    Err(e) => self.set_error(e),
                                }
                            } else {
                                self.start_voice_replace_job(paths, self.voice_replace_extract_clean);
                            }
                        }
                    }
                });
                ui.checkbox(&mut self.voice_replace_extract_clean, t("人声のみ抽出で置き換え"));
                ui.separator();
            }

            ui.heading(t("＋ 新しい声を登録する"));
            egui::Grid::new("voice_new").num_columns(2).show(ui, |ui| {
                ui.label(t("名前"));
                ui.add(egui::TextEdit::singleline(&mut self.new_voice_name).desired_width(300.0).hint_text(t("例: 落ち着いた男性")));
                ui.end_row();
                ui.label(t("モデル"));
                model_combo(ui, "new_voice_model", &mut self.new_voice_model, &self.root, true);
                ui.end_row();
                ui.label(t("話し方（Style Caption・任意）"));
                ui.add(egui::TextEdit::multiline(&mut self.new_voice_style).desired_rows(2).desired_width(340.0));
                ui.end_row();
            });
            ui.add_space(4.0);
            ui.collapsing(t("手元の音声・動画からクローン登録（複数可）"), |ui| {
                ui.horizontal(|ui| {
                    if ui.button(t("＋ ファイルを追加…")).clicked() {
                        let mut exts: Vec<&str> = audio::REFERENCE_AUDIO_EXTS.to_vec();
                        exts.extend_from_slice(audio::REFERENCE_VIDEO_EXTS);
                        exts.push("gguf");
                        if let Some(paths) = rfd::FileDialog::new()
                            .add_filter(t("音声・動画"), &exts)
                            .pick_files()
                        {
                            let added = self.add_clone_audio_paths(paths);
                            if added > 0 {
                                self.set_status(trf!("{} 件のファイルを追加しました。", added));
                            }
                        }
                    }
                    let has_any = !self.new_voice_audios.is_empty() || !self.new_voice_audio.trim().is_empty();
                    if ui.add_enabled(has_any, egui::Button::new(t("すべてクリア"))).clicked() {
                        self.new_voice_audios.clear();
                        self.new_voice_audio.clear();
                    }
                });
                ui.small(t("音声・動画ファイルまたは .gguf を複数選択・ドラッグ＆ドロップできます（時間上限なし）。"));
                ui.horizontal(|ui| {
                    ui.label(t("音声・動画ファイル:"));
                    ui.add(
                        egui::TextEdit::singleline(&mut self.new_voice_audio)
                            .desired_width(300.0)
                            .hint_text(t("パスを直接入力するか、上のボタン／ドラッグ＆ドロップで複数追加")),
                    );
                    let typed_non_empty = !self.new_voice_audio.trim().is_empty();
                    if ui.add_enabled(typed_non_empty, egui::Button::new(t("追加"))).clicked() {
                        let p = PathBuf::from(self.new_voice_audio.trim());
                        let added = append_unique_paths(&mut self.new_voice_audios, &[p]);
                        self.new_voice_audio.clear();
                        if added > 0 {
                            self.set_status(trf!("{} 件のファイルを追加しました。", added));
                        }
                    }
                });
                if !self.new_voice_audios.is_empty() {
                    let mut total_wav_dur = 0.0f64;
                    let mut wav_count = 0usize;
                    let mut durs: Vec<Option<f64>> = Vec::with_capacity(self.new_voice_audios.len());
                    for s in &self.new_voice_audios {
                        let p = Path::new(s);
                        let is_wav = p
                            .extension()
                            .and_then(|e| e.to_str())
                            .map(|e| e.eq_ignore_ascii_case("wav"))
                            .unwrap_or(false);
                        let d = if is_wav && p.is_file() {
                            audio::wav_duration_seconds(p).ok()
                        } else {
                            None
                        };
                        if let Some(sec) = d {
                            total_wav_dur += sec;
                            wav_count += 1;
                        }
                        durs.push(d);
                    }
                    if wav_count > 0 {
                        ui.small(trf!(
                            "選択中: {} 件（WAV合計 {} 秒）",
                            self.new_voice_audios.len(),
                            format!("{:.1}", total_wav_dur)
                        ));
                    } else {
                        ui.small(trf!("選択中: {} 件", self.new_voice_audios.len()));
                    }
                    let mut move_up: Option<usize> = None;
                    let mut move_down: Option<usize> = None;
                    let mut remove_idx: Option<usize> = None;
                    let list_len = self.new_voice_audios.len();
                    for (idx, path_str) in self.new_voice_audios.iter().enumerate() {
                        let fname = Path::new(path_str)
                            .file_name()
                            .and_then(|n| n.to_str())
                            .unwrap_or(path_str.as_str());
                        let dur_str = match durs[idx] {
                            Some(sec) => format!("{sec:.1} s"),
                            None => "—".to_string(),
                        };
                        ui.horizontal(|ui| {
                            if ui.add_enabled(idx > 0, egui::Button::new("↑").small()).clicked() {
                                move_up = Some(idx);
                            }
                            if ui.add_enabled(idx + 1 < list_len, egui::Button::new("↓").small()).clicked() {
                                move_down = Some(idx);
                            }
                            if ui.add(egui::Button::new("×").small()).clicked() {
                                remove_idx = Some(idx);
                            }
                            ui.small(format!("{}. {} ({})", idx + 1, fname, dur_str))
                                .on_hover_text(path_str);
                        });
                    }
                    if let Some(i) = move_up {
                        self.new_voice_audios.swap(i - 1, i);
                    } else if let Some(i) = move_down {
                        self.new_voice_audios.swap(i, i + 1);
                    } else if let Some(i) = remove_idx {
                        self.new_voice_audios.remove(i);
                    }
                }
                ui.horizontal(|ui| {
                    ui.label(t("参照ラウドネス:"));
                    let mode_txt = match self.new_voice_loudness_mode.as_str() {
                        "keep" => t("元の音量を維持"),
                        "custom" => t("カスタム LUFS"),
                        _ => t("標準 (-16 LUFS)"),
                    };
                    egui::ComboBox::from_id_salt("new_voice_loudness_mode")
                        .selected_text(mode_txt)
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut self.new_voice_loudness_mode, "default".to_string(), t("標準 (-16 LUFS)"));
                            ui.selectable_value(&mut self.new_voice_loudness_mode, "keep".to_string(), t("元の音量を維持"));
                            ui.selectable_value(&mut self.new_voice_loudness_mode, "custom".to_string(), t("カスタム LUFS"));
                        });
                    if self.new_voice_loudness_mode == "custom" {
                        ui.add(egui::DragValue::new(&mut self.new_voice_lufs).range(-40.0..=0.0).speed(0.5).suffix(" LUFS"));
                    }
                });
                optional_f64(ui, t("参照上限秒数（0以下で無制限）"), &mut self.new_voice_max_ref_seconds, -1.0, 3600.0, 30.0);
                ui.checkbox(&mut self.voice_extract_clean, t("人声のみ抽出（BGM・音楽を除去）"));
                if self.voice_extract_clean {
                    ui.small(t("人声のみ抽出（BGM・音楽を除去）して登録します。初回は高精度 Mel-Band-RoFormer 分離モデル（約472MB）と ONNX Runtime を自動取得します（GPU/CPU 自動切替）。"));
                } else {
                    ui.small(t("動画ファイルを選ぶと音声トラックを自動抽出します（WAV・MP3 等の音声ファイルもそのまま指定可）。"));
                }
                if ui
                    .add_enabled(self.busy.is_none(), egui::Button::new(t("この音声で登録")))
                    .clicked()
                {
                    let mut sources: Vec<PathBuf> = self.new_voice_audios.iter().map(PathBuf::from).collect();
                    let typed = self.new_voice_audio.trim();
                    if !typed.is_empty() {
                        let p = PathBuf::from(typed);
                        let dup = sources.iter().any(|existing| {
                            #[cfg(windows)]
                            {
                                existing.to_string_lossy().eq_ignore_ascii_case(&p.to_string_lossy())
                            }
                            #[cfg(not(windows))]
                            {
                                existing == &p
                            }
                        });
                        if !dup {
                            sources.push(p);
                        }
                    }
                    let lufs = if self.new_voice_loudness_mode == "custom" {
                        Some(self.new_voice_lufs)
                    } else {
                        None
                    };
                    let keep_loudness = self.new_voice_loudness_mode == "keep";
                    let single_gguf_or_embed = sources.len() == 1
                        && (engine::is_gguf_file(&sources[0]) || engine::is_speaker_embed_file(&sources[0]));
                    if self.voice_extract_clean
                        || sources.len() > 1
                        || lufs.is_some()
                        || keep_loudness
                        || self.new_voice_max_ref_seconds.is_some()
                        || single_gguf_or_embed
                    {
                        self.start_clone_register_sources_job(sources, self.voice_extract_clean, lufs, keep_loudness);
                    } else if let Some(single) = sources.first() {
                        match self.register_new_voice_from_path_str(single) {
                            Ok(()) => {
                                self.new_voice_audio.clear();
                                self.new_voice_audios.clear();
                                self.set_status(t("話者を登録しました。"));
                            }
                            Err(e) => self.set_error(e),
                        }
                    } else {
                        self.set_error(t("音声または動画ファイルを選んでください。"));
                    }
                }
            });
            ui.collapsing(t("Speaker Inversion 埋め込み（.speaker.safetensors）から登録"), |ui| {
                ui.horizontal(|ui| {
                    ui.label(t("埋め込みファイル:"));
                    ui.add(egui::TextEdit::singleline(&mut self.new_voice_embed_path).desired_width(340.0));
                    if ui.button(t("選ぶ…")).clicked() {
                        if let Some(path) = rfd::FileDialog::new()
                            .add_filter("Speaker Inversion", &["safetensors"])
                            .pick_file()
                        {
                            self.new_voice_embed_path = path.to_string_lossy().into_owned();
                        }
                    }
                });
                ui.small(t("選択中のモデルを使って CPU 上で .gguf 音声ファイルへ変換して登録します（モデル取得済みが必要）。"));
                if ui
                    .add_enabled(self.busy.is_none() && !self.new_voice_embed_path.trim().is_empty(), egui::Button::new(t("埋め込みから登録")))
                    .clicked()
                {
                    let src = vec![PathBuf::from(self.new_voice_embed_path.trim())];
                    self.start_clone_register_sources_job(src, false, None, false);
                }
            });
            ui.collapsing(t("言葉から声を作る（ボイスデザイン）"), |ui| {
                ui.label(t("声の説明（Voice Caption）:"));
                ui.add(
                    egui::TextEdit::multiline(&mut self.design_caption)
                        .desired_rows(2)
                        .desired_width(f32::INFINITY)
                        .hint_text(t("落ち着いた低めの声の男性")),
                );
                ui.horizontal_wrapped(|ui| {
                    ui.small(t("公式の Voice Caption 例文:"));
                    let mut chosen: Option<&'static str> = None;
                    let (apply, labels) = store::voice_caption_examples_for_lang(i18n::lang_index(&self.settings.language));
                    debug_assert_eq!(apply.len(), labels.len());
                    egui::ComboBox::from_id_salt("voice_caption_examples")
                        .width(480.0)
                        .selected_text(t("例文を選んで置き換え…"))
                        .show_ui(ui, |ui| {
                            for i in 0..labels.len() {
                                if ui.selectable_label(false, labels[i]).clicked() {
                                    chosen = Some(apply[i]);
                                }
                            }
                        });
                    if let Some(ex) = chosen {
                        self.design_caption = ex.to_string();
                    }
                });
                ui.small(t("Voice Caption は「誰が話すか」（年齢・性別・声の高さ・響き・質感）を書きます。Style Caption（どう話すか）とは分けて書いてください。"));
                ui.horizontal(|ui| {
                    ui.label(t("話し方（Style Caption・任意）:"));
                    ui.add(egui::TextEdit::singleline(&mut self.design_style).desired_width(420.0));
                });
                ui.horizontal(|ui| {
                    ui.label(t("候補数:"));
                    ui.add(egui::DragValue::new(&mut self.design_candidates).range(1..=8));
                    let spec = models::find_model(&self.new_voice_model);
                    let supports = spec.map(|s| s.supports_voice_design).unwrap_or(false);
                    if ui
                        .add_enabled(
                            self.busy.is_none() && supports && !self.design_caption.trim().is_empty(),
                            egui::Button::new(t("候補を生成")),
                        )
                        .clicked()
                    {
                        self.start_design();
                    }
                    if !supports {
                        ui.colored_label(egui::Color32::from_rgb(180, 110, 0), t("このモデルは言葉からの声作成に非対応です（v5-MF）"));
                    }
                });
                if !self.design_paths.is_empty() {
                    ui.separator();
                    ui.strong(t("生成された候補（気に入ったものを選んで登録）:"));
                    let paths = self.design_paths.clone();
                    for (i, path) in paths.iter().enumerate() {
                        ui.horizontal(|ui| {
                            ui.label(trf!("候補 {}: {}", i + 1, path));
                            if ui.button(t("▶ 再生")).clicked() {
                                match audio::play_audio(Path::new(path)) {
                                    Ok(()) => self.set_status(trf!("候補 {} を再生中…", i + 1)),
                                    Err(e) => self.set_error(e),
                                }
                            }
                            if ui.button(t("この候補を声として登録")).clicked() {
                                match self.register_new_voice_from_path_str(Path::new(path)) {
                                    Ok(()) => {
                                        self.design_paths.clear();
                                        self.set_status(t("候補を話者として登録しました。"));
                                    }
                                    Err(e) => self.set_error(e),
                                }
                            }
                        });
                    }
                }
            });
            ui.add_space(8.0);
            ui.small(t("※ お手本音声と「声の説明（Voice Caption）」は同時に指定できません。登録した声は「音声作成」の話者一覧に表示されます。"));
        });
    }

    fn delete_voice(&mut self, id: &str) -> Result<(), String> {
        self.voices.retain(|v| v.id != id);
        store::save_voices(&self.root, &self.voices)
    }

    fn save_edited_voice(&mut self) -> Result<(), String> {
        let name = self.edit_voice_name.trim().to_string();
        if name.is_empty() || name.chars().count() > 80 {
            return Err(t("話者名を1～80文字で入力してください。").to_string());
        }
        if models::resolve_model(&self.root, &self.edit_voice_model).is_none() {
            return Err(t("モデルを選んでください。").to_string());
        }
        let style: String = self.edit_voice_style.trim().chars().take(2000).collect();
        let Some(v) = self.voices.iter_mut().find(|v| v.id == self.selected_voice_id) else {
            return Err(t("編集対象の話者が見つかりません。").to_string());
        };
        let changed_model_or_style = v.model != self.edit_voice_model || v.style() != style;
        v.name = name;
        v.model = self.edit_voice_model.clone();
        v.style_caption = style.clone();
        v.caption = style;
        v.revision = v.revision.wrapping_add(1);
        if changed_model_or_style {
            v.sound_revision = v.revision;
        }
        store::save_voices(&self.root, &self.voices)
    }

    fn replace_voice_audio(&mut self, path: &Path) -> Result<(), String> {
        let id = self.selected_voice_id.clone();
        if !self.voices.iter().any(|v| v.id == id) {
            return Err(t("編集対象の話者が見つかりません。").to_string());
        }
        let target = self.root.join("voices").join(&id).join(format!("{}.wav", &store::uid()[..12]));
        audio::normalize_to_wav(&self.root, path, &target)?;
        let dur = audio::wav_duration_seconds(&target)?;
        if dur < 0.2 {
            let _ = std::fs::remove_file(&target);
            return Err(t("参照音声が短すぎます（0.2 秒以上にしてください）。").to_string());
        }
        let rel = target
            .strip_prefix(&self.root)
            .map(|p| p.to_string_lossy().replace('\\', "/"))
            .unwrap_or_else(|_| target.to_string_lossy().into_owned());
        if let Some(v) = self.voices.iter_mut().find(|v| v.id == id) {
            v.audio = rel;
            v.preview_audio.clear();
            v.revision = v.revision.wrapping_add(1);
            v.sound_revision = v.revision;
        }
        store::save_voices(&self.root, &self.voices)
    }

    fn start_clone_register_sources_job(
        &mut self,
        sources: Vec<PathBuf>,
        extract_voice: bool,
        lufs: Option<f64>,
        keep_loudness: bool,
    ) {
        if self.busy.is_some() {
            return;
        }
        if sources.is_empty() {
            self.set_error(t("音声または動画ファイルを選んでください。"));
            return;
        }
        let name = self.new_voice_name.trim().to_string();
        if name.is_empty() {
            self.set_error(t("先に登録する話者名を入力してください。"));
            return;
        }
        self.error_message.clear();
        self.busy = Some(if extract_voice {
            t("人声抽出中…").to_string()
        } else {
            t("話者を登録中…").to_string()
        });
        self.progress = 0.0;
        self.progress_label = t("準備中…").to_string();
        self.cancel.store(false, Ordering::Relaxed);
        spawn_voice_register_sources_job(
            self.root.clone(),
            name,
            self.new_voice_model.clone(),
            self.new_voice_style.trim().to_string(),
            sources,
            extract_voice,
            lufs,
            keep_loudness,
            self.new_voice_max_ref_seconds,
            self.tx.clone(),
            self.cancel.clone(),
        );
    }

    fn start_voice_replace_job(&mut self, sources: Vec<PathBuf>, extract_voice: bool) {
        if self.busy.is_some() {
            return;
        }
        let id = self.selected_voice_id.clone();
        if !self.voices.iter().any(|v| v.id == id) {
            self.set_error(t("編集対象の話者が見つかりません。"));
            return;
        }
        self.error_message.clear();
        self.busy = Some(if extract_voice {
            t("人声抽出中…").to_string()
        } else {
            t("話者を登録中…").to_string()
        });
        self.progress = 0.0;
        self.progress_label = if extract_voice {
            t("人声分離の準備中…").to_string()
        } else {
            t("準備中…").to_string()
        };
        self.cancel.store(false, Ordering::Relaxed);
        spawn_voice_replace_job(
            self.root.clone(),
            id,
            sources,
            extract_voice,
            self.tx.clone(),
            self.cancel.clone(),
        );
    }

    fn register_new_voice_from_path_str(&mut self, path: &Path) -> Result<(), String> {
        let style = self.new_voice_style.trim().to_string();
        let voice = engine::register_voice_from_audio(
            &self.root,
            &mut self.voices,
            &self.new_voice_name,
            &self.new_voice_model,
            &style,
            path,
        )?;
        self.selected_voice_id = voice.id.clone();
        self.new_voice_name.clear();
        self.new_voice_style.clear();
        Ok(())
    }

    fn start_design(&mut self) {
        if self.busy.is_some() {
            return;
        }
        self.error_message.clear();
        let mut generation = self.project.generation.clone();
        if let Err(e) = generation.validate() {
            self.set_error(e);
            return;
        }
        let spec = match models::resolve_model(&self.root, &self.new_voice_model) {
            Some(s) => s,
            None => {
                self.set_error(t("使用するモデルを選んでください。"));
                return;
            }
        };
        let fetched = if spec.is_custom {
            spec.local_path.as_ref().map(|p| p.is_file()).unwrap_or(false)
        } else {
            self.models.iter().find(|m| m.spec.id == spec.id).map(|m| m.fetched).unwrap_or(false)
        };
        if !fetched {
            self.set_error(trf!("モデル「{}」が未ダウンロードです。モデルタブからダウンロードしてください。", spec.display_name()));
            return;
        }
        if self.design_caption.trim().is_empty() {
            self.set_error(t("声の説明（Voice Caption）を入力してください。"));
            return;
        }
        if self.new_voice_name.trim().is_empty() {
            self.set_error(t("先に登録する話者名を入力してください。"));
            return;
        }
        self.design_paths.clear();
        self.busy = Some(t("声の候補を生成中…").to_string());
        self.progress = 0.0;
        self.progress_label = t("準備中…").to_string();
        self.cancel.store(false, Ordering::Relaxed);
        spawn_design(
            self.engine.clone(),
            self.root.clone(),
            self.new_voice_model.clone(),
            self.design_caption.clone(),
            self.design_style.clone(),
            self.design_candidates.clamp(1, 8) as usize,
            self.settings.clone(),
            generation,
            self.tx.clone(),
            self.cancel.clone(),
        );
    }

    // ------------------------------------------------------------------ models tab

    fn models_tab(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.heading(t("モデル（Irodori-TTS v5 系 9種・すべて MIT）"));
            if ui.button(t("更新")).clicked() {
                self.refresh_models();
            }
        });
        if let Some(err) = &self.models_error {
            ui.colored_label(egui::Color32::from_rgb(190, 40, 40), trf!("モデルカタログの取得に失敗しました: {}", err));
        }
        ui.separator();
        let statuses = self.models.clone();
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            for status in &statuses {
                let spec = status.spec;
                egui::Frame::group(ui.style()).show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.strong(t(spec.name));
                        ui.label(trf!("[{} / {}]", spec.quant, t(spec.size_label)));
                        ui.label(trf!("既定 {} steps", spec.steps));
                    });
                    ui.small(t(spec.group_label));
                    ui.label(t(spec.description));
                    if spec.supports_cfg {
                        ui.small(t("CFG 対応"));
                    } else {
                        ui.small(t("guidance 蒸留済み（CFG 設定は無視されます）"));
                    }
                    if status.fetched {
                        ui.horizontal_wrapped(|ui| {
                            ui.colored_label(egui::Color32::from_rgb(20, 130, 60), t("ダウンロード済み"));
                            if ui
                                .add_enabled(self.busy.is_none(), egui::Button::new(t("削除")))
                                .clicked()
                            {
                                match models::remove_model(&self.root, spec) {
                                    Ok(_) => {
                                        self.refresh_models();
                                        self.set_status(trf!("「{}」を削除しました。", t(spec.name)));
                                    }
                                    Err(e) => self.set_error(e),
                                }
                            }
                        });
                        let rel = status
                            .path
                            .strip_prefix(&self.root)
                            .map(|p| p.to_string_lossy().into_owned())
                            .unwrap_or_else(|_| status.path.display().to_string());
                        ui.add(
                            egui::Label::new(egui::RichText::new(shorten(&rel, 72)).small())
                                .truncate(),
                        )
                        .on_hover_text(status.path.display().to_string());
                    } else {
                        ui.horizontal_wrapped(|ui| {
                            if status.partial_bytes > 0 {
                                ui.label(trf!(
                                    "途中: {} MB / {} MB",
                                    format!("{:.1}", status.partial_bytes as f64 / 1_048_576.0),
                                    format!("{:.1}", status.size_bytes as f64 / 1_048_576.0)
                                ));
                            } else if status.size_bytes > 0 {
                                ui.label(trf!(
                                    "未取得（{} MB）",
                                    format!("{:.1}", status.size_bytes as f64 / 1_048_576.0)
                                ));
                            } else {
                                ui.label(t("未取得"));
                            }
                            if ui
                                .add_enabled(
                                    self.busy.is_none(),
                                    egui::Button::new(t("ダウンロード")),
                                )
                                .clicked()
                            {
                                if self.busy.is_some() {
                                    self.set_error(t("現在の処理が終わるか中止してから実行してください。"));
                                } else {
                                    self.busy = Some(trf!("「{}」をダウンロード中…", t(spec.name)));
                                    self.progress = 0.0;
                                    self.progress_label = t("ダウンロードを準備中…").to_string();
                                    self.cancel.store(false, Ordering::Relaxed);
                                    spawn_download(
                                        self.root.clone(),
                                        spec.id.to_string(),
                                        self.tx.clone(),
                                        self.cancel.clone(),
                                    );
                                }
                            }
                        });
                        if let Some(err) = &status.error {
                            ui.colored_label(egui::Color32::from_rgb(190, 40, 40), err);
                        }
                    }
                });
                ui.add_space(4.0);
            }
        });
    }

    // -------------------------------------------------------------- dictionary tab

    fn save_dictionary_entry(&mut self) -> bool {
        let word = self.dict_word.trim().to_string();
        let reading = self.dict_reading.trim().to_string();
        if word.is_empty() || reading.is_empty() {
            self.set_error(t("「表記」と「読み方」の両方を入力してください。"));
            return false;
        }
        if word.chars().count() > 100 || reading.chars().count() > 200 || word.contains('\n') || reading.contains('\n') {
            self.set_error(t("1行で入力してください。表記は100文字、読み方は200文字までです。"));
            return false;
        }
        let updated = self.dictionary.contains_key(&word);
        self.dictionary.insert(word, reading);
        match store::save_dictionary(&self.root, &self.dictionary) {
            Ok(()) => {
                self.dict_word.clear();
                self.dict_reading.clear();
                self.set_status(if updated { t("読み方を更新しました。") } else { t("読み方を登録しました。") });
                true
            }
            Err(e) => {
                self.set_error(e);
                false
            }
        }
    }

    fn dictionary_tab(&mut self, ui: &mut egui::Ui) {
        let word_id = egui::Id::unique("irodori_dict_word_input");
        let reading_id = egui::Id::unique("irodori_dict_reading_input");
        let (ime_state, ime_event_this_frame) = ui.input(|i| {
            let mut state: Option<bool> = None;
            let mut had_event = false;
            for ev in &i.events {
                if let egui::Event::Ime(ime) = ev {
                    had_event = true;
                    match ime {
                        egui::ImeEvent::Preedit { text, .. } => state = Some(!text.is_empty()),
                        egui::ImeEvent::Commit(_) => state = Some(false),
                        _ => {}
                    }
                }
            }
            (state, had_event)
        });
        if let Some(state) = ime_state {
            self.dict_ime_composing = state;
        }

        ui.heading(t("読み辞書"));
        ui.label(t("表記 → 読み方の置換。タグ表記（[...] や <soft> など）は壊さず、本文に適用されます（<soft>…</soft> 内の本文も置換対象）。元の文章は変更しません。"));
        ui.small(t("表記欄で Enter → 読み方欄へ（両方入力済みならそのまま登録）。読み方欄で Enter → 登録して次の入力へ。一覧の語をクリックすると読み込んで編集できます。"));
        ui.separator();
        ui.horizontal_wrapped(|ui| {
            ui.label(t("表記:"));
            let word_resp = ui.add(
                egui::TextEdit::singleline(&mut self.dict_word)
                    .id(word_id)
                    .desired_width(140.0)
                    .return_key(None::<egui::KeyboardShortcut>),
            );
            ui.label(t("読み方:"));
            let reading_resp = ui.add(
                egui::TextEdit::singleline(&mut self.dict_reading)
                    .id(reading_id)
                    .desired_width(180.0)
                    .return_key(None::<egui::KeyboardShortcut>),
            );
            let button_resp = ui.button(t("登録 / 更新"));

            let word_focused = word_resp.has_focus();
            let reading_focused = reading_resp.has_focus();
            let enter_pressed = ui.input(|i| i.key_pressed(egui::Key::Enter))
                && !self.dict_ime_composing
                && !ime_event_this_frame;
            let mut focus_target: Option<egui::Id> = None;
            if button_resp.clicked() {
                if self.save_dictionary_entry() {
                    focus_target = Some(word_id);
                }
            } else if enter_pressed {
                match dict_enter_action(word_focused, reading_focused, &self.dict_word, &self.dict_reading) {
                    DictEnterAction::FocusReading => focus_target = Some(reading_id),
                    DictEnterAction::Save => {
                        if self.save_dictionary_entry() {
                            focus_target = Some(word_id);
                        }
                    }
                    DictEnterAction::None => {}
                }
            }
            if let Some(id) = focus_target {
                ui.ctx().memory_mut(|m| m.request_focus(id));
            }
        });
        ui.separator();
        let entries: Vec<(String, String)> = self.dictionary.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        let mut remove_key: Option<String> = None;
        let mut load_entry: Option<(String, String)> = None;
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            if entries.is_empty() {
                ui.label(t("登録はありません。"));
            }
            egui::Grid::new("dict_grid").num_columns(3).striped(true).show(ui, |ui| {
                for (word, reading) in &entries {
                    let loaded = self.dict_word == word.as_str() && self.dict_reading == reading.as_str();
                    if ui
                        .selectable_label(loaded, shorten(word, 32))
                        .on_hover_text(word)
                        .clicked()
                    {
                        load_entry = Some((word.clone(), reading.clone()));
                    }
                    if ui
                        .selectable_label(loaded, shorten(reading, 44))
                        .on_hover_text(reading)
                        .clicked()
                    {
                        load_entry = Some((word.clone(), reading.clone()));
                    }
                    if ui.button(t("削除")).clicked() {
                        remove_key = Some(word.clone());
                    }
                    ui.end_row();
                }
            });
        });
        if let Some((word, reading)) = load_entry {
            self.dict_word = word;
            self.dict_reading = reading;
            ui.ctx().memory_mut(|m| m.request_focus(reading_id));
        }
        if let Some(key) = remove_key {
            if self.dictionary.remove(&key).is_some() {
                match store::save_dictionary(&self.root, &self.dictionary) {
                    Ok(()) => self.set_status(t("選んだ登録を削除しました。")),
                    Err(e) => self.set_error(e),
                }
            }
        }
    }

    // ---------------------------------------------------------------- settings tab

    fn settings_tab(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            ui.heading(t("オプション設定"));
            ui.separator();
            egui::Grid::new("settings_grid").num_columns(2).show(ui, |ui| {
                ui.label(t("言語 (Language):"));
                egui::ComboBox::from_id_salt("language")
                    .selected_text(i18n::LANG_LABELS[i18n::lang_index(&self.settings.language)])
                    .width(240.0)
                    .height(420.0)
                    .show_ui(ui, |ui| {
                        for (i, label) in i18n::LANG_LABELS.iter().enumerate() {
                            ui.selectable_value(
                                &mut self.settings.language,
                                i18n::LANG_NAMES[i].to_string(),
                                *label,
                            );
                        }
                    });
                ui.end_row();
                ui.label(t("実行機器"));
                ui.horizontal(|ui| {
                    let mut device = self.settings.device.clone();
                    let current = match device.as_str() {
                        "auto" => t("自動（GPU優先）").to_string(),
                        "gpu" => "GPU".to_string(),
                        "cpu" => "CPU".to_string(),
                        other => device_label(other, &self.devices),
                    };
                    egui::ComboBox::from_id_salt("settings_device")
                        .selected_text(current)
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut device, "auto".to_string(), t("自動（GPU優先）"));
                            ui.selectable_value(&mut device, "gpu".to_string(), "GPU");
                            ui.selectable_value(&mut device, "cpu".to_string(), "CPU");
                            for d in &self.devices {
                                ui.selectable_value(&mut device, d.name.clone(), trf!("{}（{}）", d.name, d.description));
                            }
                        });
                    if device != self.settings.device {
                        self.settings.device = device;
                    }
                });
                ui.end_row();

                ui.label(t("軽量デコーダ（PDD向け）"));
                egui::ComboBox::from_id_salt("codec_decoder")
                    .selected_text(match self.settings.codec_decoder.as_str() {
                        "w768-48k" => t("高速（バランス）"),
                        "w384-48k" => t("最速（超軽量）"),
                        _ => t("標準（原版デコーダ）"),
                    })
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut self.settings.codec_decoder, "original".to_string(), t("標準（原版デコーダ）"));
                        ui.selectable_value(&mut self.settings.codec_decoder, "w768-48k".to_string(), t("高速（バランス）"));
                        ui.selectable_value(&mut self.settings.codec_decoder, "w384-48k".to_string(), t("最速（超軽量）"));
                    });
                ui.end_row();

                ui.label(t("画面の配色"));
                egui::ComboBox::from_id_salt("theme")
                    .selected_text(theme_label(&self.settings.theme))
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut self.settings.theme, "light".to_string(), t("ライト"));
                        ui.selectable_value(&mut self.settings.theme, "dark".to_string(), t("ダーク"));
                        ui.selectable_value(&mut self.settings.theme, "system".to_string(), t("システム"));
                    });
                ui.end_row();

                ui.label(t("UIの表示倍率"));
                egui::ComboBox::from_id_salt("ui_scale")
                    .selected_text(format!("{}%", (self.settings.ui_scale * 100.0).round() as i32))
                    .show_ui(ui, |ui| {
                        for v in [1.0f32, 1.1, 1.25, 1.5] {
                            ui.selectable_value(
                                &mut self.settings.ui_scale,
                                v,
                                format!("{}%", (v * 100.0).round() as i32),
                            );
                        }
                    });
                ui.end_row();

                ui.label(t("自動書き出し"));
                ui.checkbox(&mut self.settings.auto_export, t("生成後に outputs/exports へ自動保存する"));
                ui.end_row();

                ui.label(t("保存先"));
                ui.horizontal_wrapped(|ui| {
                    ui.checkbox(&mut self.settings.custom_output, t("カスタム保存先"));
                    if ui.button(t("フォルダを選ぶ…")).clicked() {
                        if let Some(path) = rfd::FileDialog::new().pick_folder() {
                            self.settings.output_dir = path.to_string_lossy().into_owned();
                        }
                    }
                });
                ui.end_row();
                ui.label("");
                ui.add(egui::TextEdit::singleline(&mut self.settings.output_dir).desired_width(360.0).hint_text(t("絶対パス")));
                ui.end_row();

                ui.label(t("ファイル名パターン"));
                ui.horizontal_wrapped(|ui| {
                    ui.checkbox(&mut self.settings.custom_pattern, t("カスタムパターン"));
                    ui.add(egui::TextEdit::singleline(&mut self.settings.pattern).desired_width(300.0));
                });
                ui.end_row();
                ui.label("");
                ui.small(t("使えるトークン: $連番$ / $話者名$ / $テキスト$ / $日付$"));
                ui.end_row();

                ui.label(t("テキスト保存"));
                ui.checkbox(&mut self.settings.txt, t("書き出し時に同名の .txt（読み上げ文章）も保存する"));
                ui.end_row();

                ui.label(t("まとめWAVのセリフ間の無音"));
                ui.add(
                    egui::DragValue::new(&mut self.settings.bundle_gap_seconds)
                        .range(0.0..=5.0)
                        .speed(0.05)
                        .fixed_decimals(2)
                        .suffix(" s"),
                )
                .on_hover_text(t("まとめWAV保存時に各セリフの間へ挿入する無音の秒数（0.0 秒で挿入しません）。ZIP まとめ保存には適用されません。"));
                ui.end_row();

                ui.label(t("長文分割チャンク間の無音"));
                ui.horizontal(|ui| {
                    ui.add(
                        egui::DragValue::new(&mut self.settings.chunk_pause_seconds)
                            .range(0.0..=2.0)
                            .speed(0.05)
                            .fixed_decimals(2)
                            .suffix(" s"),
                    )
                    .on_hover_text(t("長文分割時にチャンク間へ挿入する無音秒数（0.0 秒で直結、0.3 秒で公式既定と同じ間合い）。"));
                    if ui.button(t("0.30 s (公式)")).clicked() {
                        self.settings.chunk_pause_seconds = 0.3;
                    }
                });
                ui.end_row();

                ui.label(t("出力形式"));
                egui::ComboBox::from_id_salt("output_format")
                    .selected_text(if self.settings.output_format == "mp3" { "MP3" } else { "WAV (24bit PCM)" })
                    .width(240.0)
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut self.settings.output_format, "wav".to_string(), "WAV (24bit PCM)");
                        ui.selectable_value(&mut self.settings.output_format, "mp3".to_string(), "MP3");
                    });
                ui.end_row();
            });
            if self.settings.output_format == "mp3" {
                ui.add_space(6.0);
                egui::CollapsingHeader::new(t("MP3 音質設定"))
                    .default_open(true)
                    .show(ui, |ui| {
                        egui::Grid::new("mp3_quality_grid").num_columns(2).show(ui, |ui| {
                            ui.label(t("ビットレート方式"));
                            egui::ComboBox::from_id_salt("mp3_mode")
                                .width(280.0)
                                .selected_text(match self.settings.mp3_mode.as_str() {
                                    "cbr" => t("CBR（固定ビットレート）"),
                                    "abr" => t("ABR（平均ビットレート）"),
                                    _ => t("VBR（可変ビットレート・推奨）"),
                                })
                                .show_ui(ui, |ui| {
                                    ui.selectable_value(&mut self.settings.mp3_mode, "vbr".to_string(), t("VBR（可変ビットレート・推奨）"));
                                    ui.selectable_value(&mut self.settings.mp3_mode, "cbr".to_string(), t("CBR（固定ビットレート）"));
                                    ui.selectable_value(&mut self.settings.mp3_mode, "abr".to_string(), t("ABR（平均ビットレート）"));
                                });
                            ui.end_row();

                            if self.settings.mp3_mode == "vbr" {
                                ui.label(t("VBR 品質"));
                                ui.add(egui::DragValue::new(&mut self.settings.mp3_vbr_quality).range(0..=9u8))
                                    .on_hover_text(t("0 = 最高音質（大きめ）/ 9 = 最小サイズ。LAME の VBR 品質 (-qscale:a) です。"));
                                ui.end_row();
                            } else {
                                ui.label(t("ビットレート"));
                                if self.settings.mp3_mode == "cbr" {
                                    let eff_sr = if self.settings.mp3_sample_rate == 0 { 48_000 } else { self.settings.mp3_sample_rate };
                                    let allowed = crate::audio::cbr_bitrates_for_sample_rate(eff_sr);
                                    if !allowed.contains(&self.settings.mp3_bitrate_kbps) {
                                        self.settings.mp3_bitrate_kbps = *allowed.iter().min_by_key(|v| v.abs_diff(self.settings.mp3_bitrate_kbps)).unwrap_or(&192);
                                    }
                                    egui::ComboBox::from_id_salt("mp3_bitrate_cbr")
                                        .width(200.0)
                                        .selected_text(format!("{} kbps", self.settings.mp3_bitrate_kbps))
                                        .show_ui(ui, |ui| {
                                            for &kb in allowed {
                                                ui.selectable_value(&mut self.settings.mp3_bitrate_kbps, kb, format!("{} kbps", kb));
                                            }
                                        });
                                } else {
                                    ui.horizontal(|ui| {
                                        ui.add(egui::DragValue::new(&mut self.settings.mp3_bitrate_kbps).range(8..=320).speed(1));
                                        ui.label("kbps");
                                    });
                                }
                                ui.end_row();
                            }

                            ui.label(t("サンプリングレート"));
                            egui::ComboBox::from_id_salt("mp3_sample_rate")
                                .width(280.0)
                                .selected_text(if self.settings.mp3_sample_rate == 0 { t("元のサンプリングレートのまま").to_string() } else { format!("{} Hz", self.settings.mp3_sample_rate) })
                                .show_ui(ui, |ui| {
                                    ui.selectable_value(&mut self.settings.mp3_sample_rate, 0u32, t("元のサンプリングレートのまま"));
                                    for &sr in &crate::audio::MP3_SAMPLE_RATES {
                                        ui.selectable_value(&mut self.settings.mp3_sample_rate, sr, format!("{} Hz", sr));
                                    }
                                });
                            ui.end_row();

                            ui.label(t("チャンネル数"));
                            egui::ComboBox::from_id_salt("mp3_channels")
                                .width(200.0)
                                .selected_text(if self.settings.mp3_channels == 2 { t("ステレオ（2ch）") } else { t("モノラル（1ch）") })
                                .show_ui(ui, |ui| {
                                    ui.selectable_value(&mut self.settings.mp3_channels, 1u32, t("モノラル（1ch）"));
                                    ui.selectable_value(&mut self.settings.mp3_channels, 2u32, t("ステレオ（2ch）"));
                                });
                            ui.end_row();

                            ui.label("MP3");
                            ui.vertical(|ui| {
                                ui.checkbox(&mut self.settings.mp3_bit_reservoir, t("ビットリザーバを使う"))
                                    .on_hover_text(t("CBR/ABR 時にビットをフレーム間で融通します（MP3 の音質に影響します）。"));
                                ui.add_enabled_ui(self.settings.mp3_channels == 2, |ui| {
                                    ui.checkbox(&mut self.settings.mp3_joint_stereo, t("ジョイントステレオ"))
                                        .on_hover_text(t("ステレオ出力時のみ有効です。"));
                                });
                            });
                            ui.end_row();
                        });
                        ui.small(t("MP3 は FFmpeg (libmp3lame) でエンコードされます。出力形式で MP3 を選ぶと自動書き出し・CLI・MCP の既定出力が MP3 になります。まとめWAV保存は常に WAV、まとめMP3保存は常に MP3 で保存します。"));
                    });
            }
            ui.small(t("自動書き出し・CLI・MCP の既定の出力形式です。"));
            ui.separator();
            ui.strong(t("ローカル HTTP API"));
            ui.horizontal_wrapped(|ui| {
                ui.checkbox(
                    &mut self.settings.http_api_enabled,
                    t("GUI 起動時に API サーバーを自動開始（127.0.0.1 のみ）"),
                );
                ui.label(t("ポート:"));
                ui.add(
                    egui::DragValue::new(&mut self.settings.http_api_port).range(1024..=65535),
                );
            });
            ui.horizontal_wrapped(|ui| {
                if ui
                    .add_enabled(self.server_cancel.is_none(), egui::Button::new(t("API サーバーを開始")))
                    .clicked()
                {
                    if let Err(e) = self.start_api_server() {
                        self.set_error(e);
                    }
                }
                if ui
                    .add_enabled(self.server_cancel.is_some(), egui::Button::new(t("API サーバーを停止")))
                    .clicked()
                {
                    self.stop_api_server();
                    self.set_status(t("API サーバーを停止しました。"));
                }
                let server_status = if self.server_cancel.is_some() {
                    trf!("API サーバー稼働中: http://{}", self.server_bound.clone().unwrap_or_default())
                } else if let Some(err) = &self.server_error {
                    trf!("API サーバー起動失敗: {}", err)
                } else {
                    t("API サーバー停止中").to_string()
                };
                ui.label(server_status);
            });
            if let Some(token) = self.server_token.clone() {
                ui.horizontal_wrapped(|ui| {
                    ui.label(t("認証トークン:"));
                    ui.add(egui::Label::new(egui::RichText::new(&token).monospace()).selectable(true));
                    if ui.button(t("コピー")).clicked() {
                        ui.ctx().copy_text(token.clone());
                        self.set_status(t("認証トークンをコピーしました。"));
                    }
                });
            }
            ui.small(t("すべてのリクエストに認証トークン（Authorization: Bearer または X-Irodori-Token）が必要です。Host は 127.0.0.1 / localhost / ::1 のみ、Origin はローカルのみ許可されます。トークンは起動ごとに変わります。"));
            ui.small(t("POST /v1/irodori/synthesize ・ POST /v1/audio/speech ・ stream=true で句単位ストリーミング。詳細は GET / を参照。"));
            ui.separator();
            ui.horizontal(|ui| {
                if ui.button(t("設定を保存")).clicked() {
                    match self.settings.save(&self.root) {
                        Ok(()) => {
                            self.settings_snapshot = serde_json::to_string(&self.settings).unwrap_or_default();
                            self.settings_message = t("設定を保存しました。").to_string();
                            apply_theme_to_ctx(ui.ctx(), &self.settings);
                        }
                        Err(e) => self.set_error(e),
                    }
                }
                if ui.button(t("モデルをメモリから解放")).clicked() {
                    if self.busy.is_some() {
                        self.set_error(t("生成完了後に実行してください。"));
                    } else {
                        let outcome = match self.engine.lock() {
                            Ok(mut eng) => {
                                eng.unload();
                                Ok(())
                            }
                            Err(e) => Err(trf!("エンジンのロックに失敗しました: {}", e)),
                        };
                        match outcome {
                            Ok(()) => self.set_status(t("モデルをメモリから解放しました。")),
                            Err(e) => self.set_error(e),
                        }
                    }
                }
            });
            if !self.settings_message.is_empty() {
                ui.label(&self.settings_message);
            }
            if !self.compute_notice().is_empty() {
                ui.separator();
                ui.weak(self.compute_notice());
            }
        });
    }

    fn compute_notice(&self) -> String {
        t("※ 実行機器・軽量デコーダは次回の生成（モデル読み込み）から反映されます。").to_string()
    }

    // ------------------------------------------------------------------- about tab

    fn about_tab(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            if let Some(tex) = self.logo_texture.clone() {
                ui.vertical_centered(|ui| {
                    ui.add_space(8.0);
                    ui.add(egui::Image::new(egui::load::SizedTexture::new(
                        tex.id(),
                        egui::vec2(180.0, 180.0),
                    )));
                    ui.add_space(6.0);
                });
            }
            ui.heading(concat!("Irodori-Rust v", env!("CARGO_PKG_VERSION")));
            ui.label(t("Irodori-TTS v5 をローカルで使える Windows 向けネイティブデスクトップ音声スタジオです。"));
            ui.separator();
            ui.label(format!("speech.cpp: {}", self.speech_version));
            ui.label(trf!("実行機器: {}", self.devices.iter().map(|d| trf!("{}（{} / {}）", d.name, d.kind, d.description.trim())).collect::<Vec<_>>().join(t("、"))));
            ui.separator();
            ui.strong(t("クレジット・ライセンス"));
            ui.label(t("・本プロジェクト: MIT License"));
            ui.label(t("・推論エンジン: nyosegawa / speech.cpp v0.19.0（MIT・GGML / Vulkan / CPU）"));
            ui.label(t("・標準 v5 / v5-MF モデル: Aratako / Irodori-TTS-v5-Small（MIT）"));
            ui.label(t("・PDD 蒸留モデル: DeNA / Irodori-TTS-v5-Small-PDD-4step・PDD-2step（MIT）"));
            ui.label(t("・GGUF 変換: sakasegawa（MIT）"));
            ui.label(t("・フォント: Zen Maru Gothic（SIL OFL 1.1）"));
            ui.label(t("・FFmpeg（LGPL ビルド）をシステムまたは runtime/ffmpeg から使用"));
            ui.small(t("詳細は licenses/ フォルダ内の各ファイルを参照してください。"));
            ui.separator();
            ui.label(t("注意: 本人の明示的な同意のない声の複製・なりすまし、人をだます音声や誤情報の拡散は禁止されています。"));
        });
    }
}

impl App {
    fn ensure_logo(&mut self, ctx: &egui::Context) {
        if self.logo_texture.is_some() {
            return;
        }
        if let Some((rgba, width, height)) = logo_rgba() {
            let color = egui::ColorImage::from_rgba_unmultiplied(
                [width as usize, height as usize],
                rgba.as_slice(),
            );
            self.logo_texture = Some(ctx.load_texture(
                "app_logo",
                color,
                egui::TextureOptions::LINEAR,
            ));
        }
    }

    fn capture_outcomes(&mut self) {
        for c in &self.project.cards {
            self.outcomes.insert(
                c.id.clone(),
                CardOutcome {
                    result: c.result.clone(),
                    status: c.status.clone(),
                    error: c.error.clone(),
                },
            );
        }
    }

    fn reset_history(&mut self) {
        self.undo.clear();
        self.redo.clear();
        self.outcomes.clear();
        self.capture_outcomes();
        self.last_input = features::project_input_state(&self.project);
        self.last_edit_at = Instant::now();
    }

    fn detect_input_change(&mut self) {
        let cur = features::project_input_state(&self.project);
        if cur != self.last_input {
            self.capture_outcomes();
            let now = Instant::now();
            let coalesce = now.duration_since(self.last_edit_at) < Duration::from_millis(700);
            if !coalesce {
                self.undo.push(self.last_input.clone());
                if self.undo.len() > 100 {
                    self.undo.remove(0);
                }
            }
            self.redo.clear();
            self.last_input = cur;
            self.last_edit_at = now;
        }
    }

    fn undo(&mut self) {
        self.detect_input_change();
        let Some(prev) = self.undo.pop() else {
            return;
        };
        self.capture_outcomes();
        let current = features::project_input_state(&self.project);
        self.redo.push(current);
        if self.redo.len() > 100 {
            self.redo.remove(0);
        }
        features::apply_input_state(&mut self.project, &prev, &self.outcomes);
        self.last_input = features::project_input_state(&self.project);
        self.last_edit_at = Instant::now();
        self.capture_outcomes();
        self.set_status(t("元に戻しました。"));
    }

    fn redo(&mut self) {
        self.detect_input_change();
        let Some(next) = self.redo.pop() else {
            return;
        };
        self.capture_outcomes();
        let current = features::project_input_state(&self.project);
        self.undo.push(current);
        if self.undo.len() > 100 {
            self.undo.remove(0);
        }
        features::apply_input_state(&mut self.project, &next, &self.outcomes);
        self.last_input = features::project_input_state(&self.project);
        self.last_edit_at = Instant::now();
        self.capture_outcomes();
        self.set_status(t("やり直しました。"));
    }

    fn save_input_data_dialog(&mut self) {
        let date = store::today_yyyymmdd();
        let dir = store::text_folder(&self.root);
        let dir_ok = fs::create_dir_all(&dir).is_ok() || dir.is_dir();
        let mut dialog = rfd::FileDialog::new()
            .add_filter(t("入力データ JSON"), &["json"])
            .set_file_name(format!("入力データ_{date}.json"));
        if dir_ok {
            dialog = dialog.set_directory(&dir);
        }
        let Some(path) = dialog
            .save_file()
        else {
            return;
        };
        let path = if path.extension().is_none() {
            path.with_extension("json")
        } else {
            path
        };
        let doc = features::pack_input_data(&self.project, &self.voices);
        match serde_json::to_string_pretty(&doc)
            .map_err(|e| trf!("JSON に変換できません: {}", e))
            .and_then(|text| {
                fs::write(&path, text).map_err(|e| trf!("保存できません: {}", e))
            }) {
            Ok(()) => self.set_status(trf!("入力データを保存しました: {}", path.display())),
            Err(e) => self.set_error(e),
        }
    }

    fn load_input_data_dialog(&mut self) {
        if self.busy.is_some() {
            self.set_error(t("音声の作成が終わってから呼び出してください。"));
            return;
        }
        let dir = store::text_folder(&self.root);
        let dir_ok = fs::create_dir_all(&dir).is_ok() || dir.is_dir();
        let mut dialog = rfd::FileDialog::new().add_filter(t("入力データ JSON"), &["json"]);
        if dir_ok {
            dialog = dialog.set_directory(&dir);
        }
        let Some(path) = dialog.pick_file() else {
            return;
        };
        let meta = match fs::metadata(&path) {
            Ok(m) => m,
            Err(e) => {
                self.set_error(trf!("入力済データを読み込めません: {}", e));
                return;
            }
        };
        if meta.len() > 8 * 1024 * 1024 {
            self.set_error(t("入力済データは8MB以内にしてください。"));
            return;
        }
        let value: serde_json::Value = match fs::read(&path)
            .ok()
            .and_then(|bytes| serde_json::from_slice(&bytes).ok())
            .ok_or_else(|| t("入力済データを読み込めません。ファイルの形式を確認してください。").to_string())
        {
            Ok(v) => v,
            Err(e) => {
                self.set_error(e);
                return;
            }
        };
        match features::unpack_input_data(&value, &self.voices) {
            Ok((cards, generation, dictionary_enabled, missing)) => {
                self.capture_outcomes();
                self.undo.push(features::project_input_state(&self.project));
                if self.undo.len() > 100 {
                    self.undo.remove(0);
                }
                self.redo.clear();
                let first_id = cards[0].id.clone();
                self.project.cards = cards;
                self.project.selected = first_id;
                self.project.generation = generation;
                self.project.dictionary_enabled = dictionary_enabled;
                self.last_input = features::project_input_state(&self.project);
                self.last_edit_at = Instant::now();
                self.capture_outcomes();
                let suffix = if missing > 0 {
                    trf!(" {}枚の話者を選び直してください。", missing)
                } else {
                    String::new()
                };
                self.set_status(trf!("入力済データを呼び出しました。{}", suffix));
            }
            Err(e) => self.set_error(e),
        }
    }

    fn save_bundle_mp3_dialog(&mut self) {
        if self.busy.is_some() {
            self.set_error(t("音声の生成が終わってから実行してください。"));
            return;
        }
        let items = match features::ready_bundle_items(&self.project, &self.voices, &self.dictionary) {
            Ok(items) => items,
            Err(e) => {
                self.set_error(e);
                return;
            }
        };
        let dialog = rfd::FileDialog::new()
            .add_filter("MP3", &["mp3"])
            .set_file_name("まとめ音声.mp3");
        let Some(path) = dialog.save_file() else {
            return;
        };
        let opts = crate::audio::Mp3Options::from_settings(&self.settings);
        match features::write_bundle_mp3(&self.root, &path, &items, self.settings.bundle_gap_seconds, &opts) {
            Ok(info) => self.set_status(trf!("まとめ音声を保存しました: {}", info.path.display())),
            Err(e) => self.set_error(e),
        }
    }

    fn save_bundle_dialog(&mut self, zip: bool) {
        if self.busy.is_some() {
            self.set_error(t("音声の生成が終わってから実行してください。"));
            return;
        }
        let items = match features::ready_bundle_items(&self.project, &self.voices, &self.dictionary) {
            Ok(items) => items,
            Err(e) => {
                self.set_error(e);
                return;
            }
        };
        let dialog = if zip {
            rfd::FileDialog::new()
                .add_filter("ZIP", &["zip"])
                .set_file_name("まとめ音声.zip")
        } else {
            rfd::FileDialog::new()
                .add_filter("WAV", &["wav"])
                .set_file_name("まとめ音声.wav")
        };
        let Some(path) = dialog.save_file() else {
            return;
        };
        let path = if path.extension().is_none() {
            path.with_extension(if zip { "zip" } else { "wav" })
        } else {
            path
        };
        let result = if zip {
            features::write_bundle_zip(&path, &items, &self.settings)
        } else {
            features::write_bundle_wav_with_gap(&path, &items, self.settings.bundle_gap_seconds)
        };
        match result {
            Ok(()) => self.set_status(trf!("まとめ音声を保存しました: {}", path.display())),
            Err(e) => self.set_error(e),
        }
    }

    fn avatar_texture(&mut self, ctx: &egui::Context, rel: &str) -> Option<egui::TextureHandle> {
        let rel = rel.trim();
        if rel.is_empty() {
            return None;
        }
        let path = self.root.join(rel);
        let meta = fs::metadata(&path).ok()?;
        let mtime = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        let size = meta.len();
        let key = path.to_string_lossy().into_owned();
        if let Some((m, s, tex)) = self.avatar_textures.get(&key) {
            if *m == mtime && *s == size {
                return Some(tex.clone());
            }
        }
        let bytes = fs::read(&path).ok()?;
        let img = image::load_from_memory(&bytes).ok()?;
        let rgba = img.to_rgba8();
        let (w, h) = rgba.dimensions();
        if w == 0 || h == 0 || w > 4096 || h > 4096 {
            return None;
        }
        let color = egui::ColorImage::from_rgba_unmultiplied([w as usize, h as usize], rgba.as_raw());
        let tex = ctx.load_texture(
            format!("avatar_{}", store::uid()),
            color,
            egui::TextureOptions::LINEAR,
        );
        self.avatar_textures.insert(key, (mtime, size, tex.clone()));
        Some(tex)
    }

    fn set_voice_avatar_from_path(&mut self, path: &Path) -> Result<(), String> {
        let id = self.selected_voice_id.clone();
        if id.is_empty() || !self.voices.iter().any(|v| v.id == id) {
            return Err(t("編集対象の話者が見つかりません。").to_string());
        }
        let meta = fs::metadata(path).map_err(|e| trf!("アイコン画像を読み込めません: {}", e))?;
        if meta.len() > 2 * 1024 * 1024 {
            return Err(t("アイコン画像は2MB以内にしてください。").to_string());
        }
        let bytes = fs::read(path).map_err(|e| trf!("アイコン画像を読み込めません: {}", e))?;
        let img = image::load_from_memory(&bytes)
            .map_err(|e| trf!("アイコン画像を読み込めません: {}", e))?;
        let dir = self.root.join("voices").join(&id);
        fs::create_dir_all(&dir).map_err(|e| trf!("保存先を作成できません: {}", e))?;
        let target = dir.join(format!("{}.png", &store::uid()[..12]));
        img.save(&target)
            .map_err(|e| trf!("アイコン画像を保存できません: {}", e))?;
        let rel = target
            .strip_prefix(&self.root)
            .map(|p| p.to_string_lossy().replace('\\', "/"))
            .unwrap_or_else(|_| target.to_string_lossy().into_owned());
        if let Some(v) = self.voices.iter_mut().find(|v| v.id == id) {
            v.avatar = rel;
            v.revision = v.revision.wrapping_add(1);
        }
        store::save_voices(&self.root, &self.voices)
    }

    fn delete_voice_avatar(&mut self) -> Result<(), String> {
        let id = self.selected_voice_id.clone();
        let Some(v) = self.voices.iter_mut().find(|v| v.id == id) else {
            return Err(t("編集対象の話者が見つかりません。").to_string());
        };
        let rel = v.avatar.clone();
        if rel.trim().is_empty() {
            return Ok(());
        }
        v.avatar.clear();
        v.revision = v.revision.wrapping_add(1);
        store::save_voices(&self.root, &self.voices)?;
        let path = self.root.join(rel);
        if path.is_file() {
            let _ = fs::remove_file(path);
        }
        Ok(())
    }

    fn start_api_server(&mut self) -> Result<(), String> {
        if self.server_cancel.is_some() {
            return Ok(());
        }
        let port = self.settings.http_api_port;
        let (bound, cancel, token) =
            server::start_server(self.root.clone(), self.engine.clone(), "127.0.0.1", port)?;
        self.server_cancel = Some(cancel);
        self.server_bound = Some(bound.clone());
        self.server_token = Some(token);
        self.server_error = None;
        self.set_status(trf!("ローカル HTTP API を開始しました: http://{}", bound));
        Ok(())
    }

    fn stop_api_server(&mut self) {
        if let Some(cancel) = self.server_cancel.take() {
            cancel.store(true, Ordering::Relaxed);
        }
        self.server_bound = None;
        self.server_token = None;
        self.server_error = None;
    }
}

fn theme_label(theme: &str) -> String {
    match theme {
        "dark" => t("ダーク"),
        "system" => t("システム"),
        _ => t("ライト"),
    }
    .to_string()
}

/// Stored card status values are canonical Japanese strings; translate at display time.
fn status_label(status: &str) -> String {
    let key = match status {
        "未生成" => "未生成",
        "待機中" => "待機中",
        "生成中" => "生成中",
        "停止" => "停止",
        "失敗" => "失敗",
        "完了" => "完了",
        "生成完了・書き出し失敗" => "生成完了・書き出し失敗",
        _ if status.contains("中断") => "中断（再生成できます）",
        _ => return status.to_string(),
    };
    t(key).to_string()
}

fn shorten(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        text.to_string()
    } else {
        let mut out: String = text.chars().take(max_chars.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

fn model_short(id: &str) -> String {
    match models::normalize_model_id(id).as_str() {
        "irodori-tts-v5:q5_k" => "v5 Q5_K".to_string(),
        "irodori-tts-v5:q8_0" => "v5 Q8_0".to_string(),
        "irodori-tts-v5:f16" => "v5 F16".to_string(),
        "irodori-tts-v5-mf:f16" => "v5-MF F16".to_string(),
        "irodori-tts-v5-pdd4:f16" => "PDD-4 F16".to_string(),
        "irodori-tts-v5-pdd2:f16" => "PDD-2 F16".to_string(),
        "irodori-tts-v5-mf:q8_0" => "v5-MF Q8_0".to_string(),
        "irodori-tts-v5-pdd4:q8_0" => "PDD-4 Q8_0".to_string(),
        "irodori-tts-v5-pdd2:q8_0" => "PDD-2 Q8_0".to_string(),
        other if models::is_gguf_path_str(other) => Path::new(other)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("custom.gguf")
            .to_string(),
        _ => "?".to_string(),
    }
}

fn model_combo(ui: &mut egui::Ui, id: &str, value: &mut String, root: &Path, include_lora: bool) {
    let current = models::find_model(value)
        .map(|s| t(s.name).to_string())
        .or_else(|| {
            models::is_gguf_path_str(value).then(|| {
                Path::new(value)
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or(value.as_str())
                    .to_string()
            })
        })
        .unwrap_or_else(|| value.clone());
    ui.horizontal(|ui| {
        egui::ComboBox::from_id_salt(id.to_string())
            .selected_text(current)
            .width(290.0)
            .show_ui(ui, |ui| {
                for spec in models::MODELS {
                    ui.selectable_value(value, spec.id.to_string(), trf!("{}（{}・{}steps）", t(spec.name), t(spec.size_label), spec.steps));
                }
                let loras = if include_lora { models::list_lora_models(root) } else { Vec::new() };
                if !loras.is_empty() {
                    ui.separator();
                    for p in loras {
                        let s = p.to_string_lossy().into_owned();
                        let name = p.file_stem().map(|x| x.to_string_lossy().into_owned()).unwrap_or_else(|| s.clone());
                        ui.selectable_value(value, s, trf!("LoRA: {}", name));
                    }
                }
            });
        if ui.button(t("ローカル .gguf…")).clicked() {
            if let Some(path) = rfd::FileDialog::new()
                .add_filter("GGUF Model", &["gguf"])
                .pick_file()
            {
                *value = path.to_string_lossy().into_owned();
            }
        }
    });
}

/// True when one card's text is long enough to require the per-line split/generate/join path.
fn card_text_is_long(text: &str, dictionary: &Dictionary, duration_scale: f64) -> bool {
    if text.trim().is_empty() {
        return false;
    }
    estimate_seconds(text, dictionary, duration_scale) > MODEL_MAX_SECONDS || plain_length(text) > 360
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DictEnterAction {
    None,
    FocusReading,
    Save,
}

fn dict_enter_action(word_focused: bool, reading_focused: bool, word: &str, reading: &str) -> DictEnterAction {
    if word_focused {
        if !word.trim().is_empty() && !reading.trim().is_empty() {
            DictEnterAction::Save
        } else {
            DictEnterAction::FocusReading
        }
    } else if reading_focused {
        DictEnterAction::Save
    } else {
        DictEnterAction::None
    }
}

fn card_text_edit_id(card_id: &str) -> egui::Id {
    egui::Id::unique(("irodori_card_text_edit", card_id))
}

fn tag_selection_memory_id() -> egui::Id {
    egui::Id::unique("irodori_card_text_tag_selection")
}

/// Vertical slider column (label on top, vertical rail, numeric value below), laid out
/// side by side like a mixing console.
fn effect_slider_vertical(
    ui: &mut egui::Ui,
    label: &str,
    value: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    step: f32,
    decimals: usize,
    suffix: &str,
    width: f32,
) {
    ui.allocate_ui_with_layout(
        egui::vec2(width, 178.0),
        egui::Layout::top_down(egui::Align::Center),
        |ui| {
            ui.set_width(width);
            ui.spacing_mut().item_spacing.y = 0.0;
            ui.add(egui::Label::new(egui::RichText::new(label).size(14.0)).truncate())
                .on_hover_text(label);
            ui.add_space(4.0);
            ui.allocate_ui_with_layout(
                egui::vec2(24.0, 118.0),
                egui::Layout::top_down(egui::Align::Center),
                |ui| {
                    ui.spacing_mut().slider_width = 118.0;
                    ui.add(
                        egui::Slider::new(value, range.clone())
                            .vertical()
                            .show_value(false)
                            .step_by(step as f64)
                            .fixed_decimals(decimals),
                    );
                },
            );
            ui.add_space(6.0);
            let lo = *range.start();
            let hi = *range.end();
            ui.add(
                egui::DragValue::new(value)
                    .range(lo..=hi)
                    .speed(step as f64)
                    .fixed_decimals(decimals)
                    .suffix(suffix)
                    .min_size(egui::vec2((width - 12.0).max(44.0), 26.0)),
            );
        },
    );
}

fn optional_i64(ui: &mut egui::Ui, label: &str, value: &mut Option<i64>, lo: i64, hi: i64, default: i64) {
    ui.horizontal(|ui| {
        let mut enabled = value.is_some();
        if ui.checkbox(&mut enabled, label).changed() {
            *value = if enabled { Some(default) } else { None };
        }
        if let Some(v) = value.as_mut() {
            ui.add(egui::DragValue::new(v).range(lo..=hi).speed(1));
        }
    });
}

fn optional_usize(ui: &mut egui::Ui, label: &str, value: &mut Option<usize>, lo: usize, hi: usize, default: usize) {
    ui.horizontal(|ui| {
        let mut enabled = value.is_some();
        if ui.checkbox(&mut enabled, label).changed() {
            *value = if enabled { Some(default) } else { None };
        }
        if let Some(v) = value.as_mut() {
            ui.add(egui::DragValue::new(v).range(lo..=hi).speed(1));
        }
    });
}

fn optional_f64(ui: &mut egui::Ui, label: &str, value: &mut Option<f64>, lo: f64, hi: f64, default: f64) {
    ui.horizontal(|ui| {
        let mut enabled = value.is_some();
        if ui.checkbox(&mut enabled, label).changed() {
            *value = if enabled { Some(default) } else { None };
        }
        if let Some(v) = value.as_mut() {
            ui.add(egui::DragValue::new(v).range(lo..=hi).speed(0.01));
        }
    });
}

fn apply_theme_to_ctx(ctx: &egui::Context, settings: &Settings) {
    let dark = match settings.theme.as_str() {
        "dark" => true,
        "system" => matches!(ctx.system_theme(), Some(egui::Theme::Dark)),
        _ => false,
    };
    ctx.set_visuals(if dark { egui::Visuals::dark() } else { egui::Visuals::light() });
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        let lang = i18n::lang_index(&self.settings.language);
        i18n::set_lang(lang);
        if self.font_lang != lang {
            setup_fonts(&ctx, lang);
            self.font_lang = lang;
            self.settings_message.clear();
        }
        if (ctx.zoom_factor() - self.settings.ui_scale).abs() > 0.005 {
            ctx.set_zoom_factor(self.settings.ui_scale);
        }
        self.pump_messages();
        if self.last_model_poll.elapsed() >= Duration::from_millis(500) {
            models::refresh_local_files(&mut self.models);
            self.last_model_poll = Instant::now();
        }
        self.apply_theme(&ctx);
        self.ensure_logo(&ctx);
        if !ctx.egui_wants_keyboard_input() {
            let (do_undo, do_redo) = ctx.input(|i| {
                (
                    i.modifiers.ctrl && !i.modifiers.shift && i.key_pressed(egui::Key::Z),
                    i.modifiers.ctrl
                        && (i.key_pressed(egui::Key::Y)
                            || (i.modifiers.shift && i.key_pressed(egui::Key::Z))),
                )
            });
            if do_undo {
                self.undo();
            }
            if do_redo {
                self.redo();
            }
        }
        self.top_bar(ui);
        self.nav_panel(ui);
        if self.tab == Tab::Editor {
            self.editor_tools_panel(ui);
        } else if self.tab == Tab::Train {
            self.train_clips_panel(ui);
        }
        egui::CentralPanel::default().show(ui, |ui| match self.tab {
            Tab::Editor => self.editor_tab(ui),
            Tab::Voices => self.voices_tab(ui),
            Tab::Train => self.train_tab(ui),
            Tab::Lora => self.lora_tab(ui),
            Tab::Models => self.models_tab(ui),
            Tab::Dictionary => self.dictionary_tab(ui),
            Tab::Settings => self.settings_tab(ui),
            Tab::About => self.about_tab(ui),
        });
        ctx.request_repaint_after(if self.busy.is_some() {
            Duration::from_millis(100)
        } else {
            Duration::from_millis(500)
        });
        self.detect_input_change();
        // Save settings when edited from the top bar or settings tab.
        if serde_json::to_string(&self.settings).unwrap_or_default() != self.settings_snapshot {
            self.persist_settings();
        }
        self.autosave_project();
    }
}


fn setup_ui_scale(ctx: &egui::Context, zoom: f32) {
    ctx.set_zoom_factor(zoom);
    ctx.all_styles_mut(|style| {
        style.text_styles = [
            (
                egui::TextStyle::Heading,
                egui::FontId::new(24.0, egui::FontFamily::Proportional),
            ),
            (
                egui::TextStyle::Body,
                egui::FontId::new(16.0, egui::FontFamily::Proportional),
            ),
            (
                egui::TextStyle::Button,
                egui::FontId::new(16.0, egui::FontFamily::Proportional),
            ),
            (
                egui::TextStyle::Small,
                egui::FontId::new(13.5, egui::FontFamily::Proportional),
            ),
            (
                egui::TextStyle::Monospace,
                egui::FontId::new(15.0, egui::FontFamily::Monospace),
            ),
        ]
        .into();
        style.spacing.item_spacing = egui::vec2(8.0, 7.0);
        style.spacing.button_padding = egui::vec2(10.0, 6.0);
        style.spacing.interact_size = egui::vec2(40.0, 24.0);
    });
}

/// Load a CJK font shipped with Windows (path built from WINDIR, not hardcoded).
fn load_windows_font(file: &str) -> Option<Vec<u8>> {
    let windir = std::env::var_os("WINDIR").or_else(|| std::env::var_os("SystemRoot"))?;
    fs::read(PathBuf::from(windir).join("Fonts").join(file)).ok()
}

fn simplified_chinese_font() -> Option<&'static [u8]> {
    static FONT: OnceLock<Option<Vec<u8>>> = OnceLock::new();
    FONT.get_or_init(|| load_windows_font("msyh.ttc").or_else(|| load_windows_font("simsun.ttc")))
        .as_deref()
}

fn traditional_chinese_font() -> Option<&'static [u8]> {
    static FONT: OnceLock<Option<Vec<u8>>> = OnceLock::new();
    FONT.get_or_init(|| load_windows_font("msjh.ttc")).as_deref()
}

fn symbol_font() -> Option<&'static [u8]> {
    static FONT: OnceLock<Option<Vec<u8>>> = OnceLock::new();
    FONT.get_or_init(|| load_windows_font("seguisym.ttf")).as_deref()
}

fn setup_fonts(ctx: &egui::Context, lang: i18n::Lang) {
    let mut fonts = egui::FontDefinitions::default();
    fonts.font_data.insert(
        "zen_maru_medium".to_string(),
        egui::FontData::from_static(include_bytes!("../assets/fonts/ZenMaruGothic-Medium.ttf")).into(),
    );
    fonts.font_data.insert(
        "zen_maru_bold".to_string(),
        egui::FontData::from_static(include_bytes!("../assets/fonts/ZenMaruGothic-Bold.ttf")).into(),
    );
    let simp = simplified_chinese_font();
    // Traditional Chinese UI uses Microsoft JhengHei as its primary font; other
    // languages rely on the Simplified font fallback, which also covers the
    // 繁體中文 label and traditional Chinese user text.
    let trad = if lang == 3 {
        traditional_chinese_font()
    } else {
        None
    };
    if let Some(bytes) = simp {
        fonts.font_data.insert(
            "zh_simplified".to_string(),
            egui::FontData::from_owned(bytes.to_vec()).into(),
        );
    }
    if let Some(bytes) = trad {
        fonts.font_data.insert(
            "zh_traditional".to_string(),
            egui::FontData::from_owned(bytes.to_vec()).into(),
        );
    }
    let symbol = symbol_font();
    if let Some(bytes) = symbol {
        fonts.font_data.insert(
            "ui_symbols".to_string(),
            egui::FontData::from_owned(bytes.to_vec()).into(),
        );
    }
    let mut order: Vec<&str> = Vec::new();
    match lang {
        2 => {
            if simp.is_some() {
                order.push("zh_simplified");
            }
            order.extend(["zen_maru_bold", "zen_maru_medium"]);
            if trad.is_some() {
                order.push("zh_traditional");
            }
        }
        3 => {
            if trad.is_some() {
                order.push("zh_traditional");
            }
            order.extend(["zen_maru_bold", "zen_maru_medium"]);
            if simp.is_some() {
                order.push("zh_simplified");
            }
        }
        _ => {
            order.extend(["zen_maru_bold", "zen_maru_medium"]);
            if simp.is_some() {
                order.push("zh_simplified");
            }
            if trad.is_some() {
                order.push("zh_traditional");
            }
        }
    }
    if symbol.is_some() {
        order.push("ui_symbols");
    }
    if let Some(list) = fonts.families.get_mut(&egui::FontFamily::Proportional) {
        for name in order.iter().rev() {
            list.insert(0, name.to_string());
        }
    }
    if let Some(list) = fonts.families.get_mut(&egui::FontFamily::Monospace) {
        if simp.is_some() {
            list.push("zh_simplified".to_string());
        }
        if trad.is_some() {
            list.push("zh_traditional".to_string());
        }
        if symbol.is_some() {
            list.push("ui_symbols".to_string());
        }
        list.push("zen_maru_medium".to_string());
    }
    ctx.set_fonts(fonts);
}

fn logo_rgba() -> Option<(Vec<u8>, u32, u32)> {
    let img = image::load_from_memory(include_bytes!("../assets/logo_ui.png")).ok()?;
    let rgba = img.to_rgba8();
    let (width, height) = rgba.dimensions();
    Some((rgba.into_raw(), width, height))
}

pub fn run_gui(root: PathBuf) -> Result<(), String> {
    let app = App::new(root.clone())?;
    let mut viewport = egui::ViewportBuilder::default()
        .with_inner_size([1520.0, 860.0])
        .with_min_inner_size([1100.0, 700.0])
        .with_title("Irodori-Rust");
    if let Some((rgba, width, height)) = logo_rgba() {
        viewport = viewport.with_icon(egui::IconData {
            rgba,
            width,
            height,
        });
    }
    let options = eframe::NativeOptions {
        viewport,
        ..Default::default()
    };
    eframe::run_native(
        "Irodori-Rust",
        options,
        Box::new(move |cc| {
            setup_fonts(&cc.egui_ctx, i18n::lang_index(&app.settings.language));
            setup_ui_scale(&cc.egui_ctx, app.settings.ui_scale);
            apply_theme_to_ctx(&cc.egui_ctx, &app.settings);
            Ok(Box::new(app))
        }),
    )
    .map_err(|e| trf!("GUI を起動できません: {}", e))
}
fn spawn_voice_register_sources_job(
    root: PathBuf,
    name: String,
    model_id: String,
    style: String,
    sources: Vec<PathBuf>,
    extract_voice: bool,
    lufs: Option<f64>,
    keep_loudness: bool,
    max_ref_seconds: Option<f64>,
    tx: Sender<JobMsg>,
    cancel: Arc<AtomicBool>,
) {
    std::thread::spawn(move || {
        let mut progress_cb = |label: &str, f: f32| {
            let _ = tx.send(JobMsg::Progress {
                label: label.to_string(),
                fraction: Some(f.clamp(0.0, 1.0)),
            });
        };
        let mut voices = store::load_voices(&root);
        let res = engine::register_voice_from_sources_with_cap(
            &root,
            &mut voices,
            &name,
            &model_id,
            &style,
            &sources,
            extract_voice,
            lufs,
            keep_loudness,
            max_ref_seconds,
            Some(&mut progress_cb),
            Some(&cancel),
        );
        match res {
            Ok(voice) => {
                let vid = voice.id.clone();
                let _ = tx.send(JobMsg::VoicesChanged {
                    select_voice_id: Some(vid),
                    clear_clone_input: true,
                });
                let _ = tx.send(JobMsg::JobDone {
                    message: t("話者を登録しました。").to_string(),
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

fn append_unique_paths(list: &mut Vec<String>, incoming: &[PathBuf]) -> usize {
    let mut added = 0usize;
    for path in incoming {
        let s = path.to_string_lossy().into_owned();
        if s.trim().is_empty() {
            continue;
        }
        let dup = list.iter().any(|existing| {
            #[cfg(windows)]
            {
                existing.eq_ignore_ascii_case(&s)
            }
            #[cfg(not(windows))]
            {
                existing == &s
            }
        });
        if !dup {
            list.push(s);
            added += 1;
        }
    }
    added
}

fn spawn_voice_replace_job(
    root: PathBuf,
    voice_id: String,
    sources: Vec<PathBuf>,
    extract_voice: bool,
    tx: Sender<JobMsg>,
    cancel: Arc<AtomicBool>,
) {
    std::thread::spawn(move || {
        let mut progress_cb = |label: &str, f: f32| {
            let _ = tx.send(JobMsg::Progress {
                label: label.to_string(),
                fraction: Some(f.clamp(0.0, 1.0)),
            });
        };
        let res = engine::replace_voice_audio_from_sources(
            &root,
            &voice_id,
            &sources,
            extract_voice,
            None,
            false,
            None,
            Some(&mut progress_cb),
            Some(&cancel),
        );
        match res {
            Ok(_) => {
                let _ = tx.send(JobMsg::VoicesChanged {
                    select_voice_id: None,
                    clear_clone_input: false,
                });
                let _ = tx.send(JobMsg::JobDone {
                    message: t("参照音声を置き換えました。").to_string(),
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

#[cfg(test)]
mod dictionary_ui_tests {
    use super::{append_unique_paths, dict_enter_action, DictEnterAction};
    use std::path::PathBuf;

    #[test]
    fn dictionary_enter_key_routing() {
        assert_eq!(dict_enter_action(true, false, "", ""), DictEnterAction::FocusReading);
        assert_eq!(dict_enter_action(true, false, "表記", ""), DictEnterAction::FocusReading);
        assert_eq!(dict_enter_action(true, false, "表記", "よみ"), DictEnterAction::Save);
        assert_eq!(dict_enter_action(false, true, "表記", "よみ"), DictEnterAction::Save);
        assert_eq!(dict_enter_action(false, true, "", ""), DictEnterAction::Save);
        assert_eq!(dict_enter_action(false, false, "表記", "よみ"), DictEnterAction::None);
    }

    #[test]
    fn multi_ref_path_append_dedups_and_preserves_order() {
        let mut list = vec![r"C:\voices\a.wav".to_string()];
        let added = append_unique_paths(
            &mut list,
            &[
                PathBuf::from(r"c:\voices\A.WAV"),
                PathBuf::from(r"C:\voices\b.wav"),
                PathBuf::from(r"C:\voices\c.wav"),
                PathBuf::from(r"C:\voices\b.wav"),
            ],
        );
        assert_eq!(added, 2);
        assert_eq!(
            list,
            vec![
                r"C:\voices\a.wav".to_string(),
                r"C:\voices\b.wav".to_string(),
                r"C:\voices\c.wav".to_string(),
            ]
        );
    }
}
