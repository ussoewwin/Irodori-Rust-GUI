//! Curated Irodori v5 model catalog (9 GGUF models) and download / SHA-256
//! verification through speech.exe's catalog.

use std::collections::HashMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use sha2::{Digest, Sha256};

use crate::i18n::{self, t};
use crate::trf;

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[derive(Debug, Clone, Copy)]
pub struct ModelSpec {
    pub id: &'static str,
    pub group_label: &'static str,
    pub name: &'static str,
    pub quant: &'static str,
    pub size_label: &'static str,
    pub description: &'static str,
    pub steps: i64,
    pub max_seconds: f64,
    pub supports_voice_design: bool,
    pub supports_cfg: bool,
    pub supports_fast_decoder: bool,
    pub is_external_distill: bool,
    pub catalog: &'static str,
}

pub const MODELS: &[ModelSpec] = &[
    ModelSpec {
        id: "irodori-tts-v5:f16",
        group_label: "標準 v5（40ステップ・公式・言葉からの声作成に対応）",
        name: "標準 v5（フルサイズ・F16）",
        quant: "F16",
        size_label: "約 2.75 GB",
        description: "非量子化 FP16 のフルサイズ GGUF です（量子化による劣化がない最高精度版ですが、モデルサイズとVRAM使用が大きくなります）。",
        steps: 40,
        max_seconds: 60.0,
        supports_voice_design: true,
        supports_cfg: true,
        supports_fast_decoder: false,
        is_external_distill: false,
        catalog: "irodori-tts-v5:f16",
    },
    ModelSpec {
        id: "irodori-tts-v5:q8_0",
        group_label: "標準 v5（40ステップ・公式・言葉からの声作成に対応）",
        name: "標準 v5（高音質・Q8_0）",
        quant: "Q8_0",
        size_label: "約 1.66 GB",
        description: "量子化による劣化を極力抑えた公式の高音質版です（言葉からの声作成に対応）。",
        steps: 40,
        max_seconds: 60.0,
        supports_voice_design: true,
        supports_cfg: true,
        supports_fast_decoder: false,
        is_external_distill: false,
        catalog: "irodori-tts-v5:q8_0",
    },
    ModelSpec {
        id: "irodori-tts-v5:q5_k",
        group_label: "標準 v5（40ステップ・公式・言葉からの声作成に対応）",
        name: "標準 v5（標準・Q5_K・おすすめ）",
        quant: "Q5_K",
        size_label: "約 1.25 GB",
        description: "軽さと読み上げ精度のバランスが最も良い公式標準版です（言葉からの声作成に対応）。",
        steps: 40,
        max_seconds: 60.0,
        supports_voice_design: true,
        supports_cfg: true,
        supports_fast_decoder: false,
        is_external_distill: false,
        catalog: "irodori-tts-v5:q5_k",
    },
    ModelSpec {
        id: "irodori-tts-v5-mf:f16",
        group_label: "公式高速版 v5-MF（4ステップ・作者公式・参照音声専用）",
        name: "公式高速 v5-MF（4ステップ・F16）",
        quant: "F16",
        size_label: "約 2.73 GB",
        description: "非量子化 FP16 のフルサイズ版です（お手本音声専用・言葉からの声作成は非対応。モデルサイズとVRAM使用が大きくなります）。",
        steps: 4,
        max_seconds: 60.0,
        supports_voice_design: false,
        supports_cfg: false,
        supports_fast_decoder: false,
        is_external_distill: false,
        catalog: "irodori-tts-v5-mf:f16",
    },
    ModelSpec {
        id: "irodori-tts-v5-mf:q8_0",
        group_label: "公式高速版 v5-MF（4ステップ・作者公式・参照音声専用）",
        name: "公式高速 v5-MF（4ステップ・Q8_0）",
        quant: "Q8_0",
        size_label: "約 1.65 GB",
        description: "作者公式の4ステップ高速版（MeanFlow）です（お手本音声専用・言葉からの声作成は非対応）。",
        steps: 4,
        max_seconds: 60.0,
        supports_voice_design: false,
        supports_cfg: false,
        supports_fast_decoder: false,
        is_external_distill: false,
        catalog: "irodori-tts-v5-mf:q8_0",
    },
    ModelSpec {
        id: "irodori-tts-v5-pdd4:f16",
        group_label: "高速蒸留版 PDD（DeNA蒸留・外部モデル・言葉からの声作成に対応）",
        name: "高速 PDD-4（4ステップ・F16・DeNA蒸留）",
        quant: "F16",
        size_label: "約 2.85 GB",
        description: "DeNA蒸留PDD-4の非量子化 FP16 フルサイズ版です（言葉からの声作成・軽量デコーダ対応。モデルサイズとVRAM使用が大きくなります）。",
        steps: 4,
        max_seconds: 60.0,
        supports_voice_design: true,
        supports_cfg: false,
        supports_fast_decoder: true,
        is_external_distill: true,
        catalog: "irodori-tts-v5-pdd4:f16",
    },
    ModelSpec {
        id: "irodori-tts-v5-pdd4:q8_0",
        group_label: "高速蒸留版 PDD（DeNA蒸留・外部モデル・言葉からの声作成に対応）",
        name: "高速 PDD-4（4ステップ・Q8_0・DeNA蒸留）",
        quant: "Q8_0",
        size_label: "約 1.76 GB",
        description: "DeNA蒸留による4ステップ高速・高精度モデルです（高速ながら言葉からの声作成・軽量デコーダにも対応）。",
        steps: 4,
        max_seconds: 60.0,
        supports_voice_design: true,
        supports_cfg: false,
        supports_fast_decoder: true,
        is_external_distill: true,
        catalog: "irodori-tts-v5-pdd4:q8_0",
    },
    ModelSpec {
        id: "irodori-tts-v5-pdd2:f16",
        group_label: "高速蒸留版 PDD（DeNA蒸留・外部モデル・言葉からの声作成に対応）",
        name: "超高速 PDD-2（2ステップ・F16・DeNA蒸留）",
        quant: "F16",
        size_label: "約 2.85 GB",
        description: "DeNA蒸留PDD-2の非量子化 FP16 フルサイズ版です（2ステップ最速・言葉からの声作成対応。モデルサイズとVRAM使用が大きくなります）。",
        steps: 2,
        max_seconds: 60.0,
        supports_voice_design: true,
        supports_cfg: false,
        supports_fast_decoder: true,
        is_external_distill: true,
        catalog: "irodori-tts-v5-pdd2:f16",
    },
    ModelSpec {
        id: "irodori-tts-v5-pdd2:q8_0",
        group_label: "高速蒸留版 PDD（DeNA蒸留・外部モデル・言葉からの声作成に対応）",
        name: "超高速 PDD-2（2ステップ・Q8_0・DeNA蒸留）",
        quant: "Q8_0",
        size_label: "約 1.76 GB",
        description: "DeNA蒸留による2ステップ最速モデルです（CPU環境や短文の量産向け・長文はPDD-4や標準v5推奨）。",
        steps: 2,
        max_seconds: 60.0,
        supports_voice_design: true,
        supports_cfg: false,
        supports_fast_decoder: true,
        is_external_distill: true,
        catalog: "irodori-tts-v5-pdd2:q8_0",
    },
];

pub const DEFAULT_MODEL_ID: &str = "irodori-tts-v5:q5_k";

/// Resolved model entry — either a curated catalog model or an arbitrary local `.gguf` checkpoint.
#[derive(Debug, Clone)]
pub struct ResolvedModel {
    pub id: String,
    pub name: String,
    pub local_path: Option<PathBuf>,
    pub is_custom: bool,
    pub steps: i64,
    pub max_seconds: f64,
    pub supports_voice_design: bool,
    pub supports_cfg: bool,
    pub supports_fast_decoder: bool,
    pub curated: Option<&'static ModelSpec>,
}

impl ResolvedModel {
    pub fn from_spec(spec: &'static ModelSpec) -> Self {
        Self {
            id: spec.id.to_string(),
            name: spec.name.to_string(),
            local_path: None,
            is_custom: false,
            steps: spec.steps,
            max_seconds: spec.max_seconds,
            supports_voice_design: spec.supports_voice_design,
            supports_cfg: spec.supports_cfg,
            supports_fast_decoder: spec.supports_fast_decoder,
            curated: Some(spec),
        }
    }

    pub fn display_name(&self) -> String {
        self.curated
            .map(|s| t(s.name).to_string())
            .unwrap_or_else(|| self.name.clone())
    }
}

pub fn is_gguf_path_str(raw: &str) -> bool {
    let trimmed = raw.trim();
    Path::new(trimmed)
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("gguf"))
        .unwrap_or(false)
}

pub fn normalize_model_id(id: &str) -> String {
    let trimmed = id.trim();
    if is_gguf_path_str(trimmed) {
        return trimmed.to_string();
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "f16" | "fp16" | "full" | "fullsize" => "irodori-tts-v5:f16".to_string(),
        "irodori-tts-v5:q4_k" => "irodori-tts-v5:q5_k".to_string(),
        "irodori-tts-v5-mf:q4_k" | "irodori-tts-v5-mf:q5_k" => {
            "irodori-tts-v5-mf:q8_0".to_string()
        }
        other => other.to_string(),
    }
}

/// Map a model id or friendly alias to a canonical catalog model id (case-insensitive).
/// Leaves local `.gguf` file paths untouched. Shared by the CLI, HTTP API, GUI, and MCP server.
pub fn map_model_alias(raw: &str) -> String {
    let trimmed = raw.trim();
    if is_gguf_path_str(trimmed) {
        return trimmed.to_string();
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "irodori-tts-v5-small" | "irodori-tts-v5" | "irodori" | "v5" | "default" | "q5" | "q5_k" => {
            DEFAULT_MODEL_ID.to_string()
        }
        "q8" | "q8_0" => "irodori-tts-v5:q8_0".to_string(),
        "irodori-tts-v5-small-mf" | "v5-mf" | "mf" => "irodori-tts-v5-mf:q8_0".to_string(),
        "pdd-4" | "pdd4" | "pdd_4" | "pdd-4step" | "pdd-4-step" | "irodori-tts-v5-small-pdd-4step" => {
            "irodori-tts-v5-pdd4:q8_0".to_string()
        }
        "pdd-2" | "pdd2" | "pdd_2" | "pdd-2step" | "pdd-2-step" | "irodori-tts-v5-small-pdd-2step" => {
            "irodori-tts-v5-pdd2:q8_0".to_string()
        }
        other => normalize_model_id(other),
    }
}

pub fn find_model(id: &str) -> Option<&'static ModelSpec> {
    if is_gguf_path_str(id) {
        return None;
    }
    let id = normalize_model_id(id);
    MODELS.iter().find(|m| m.id == id)
}

/// Resolve either a curated model id/alias or an existing local `.gguf` checkpoint path.
pub fn resolve_model(root: &Path, id_or_path: &str) -> Option<ResolvedModel> {
    let trimmed = id_or_path.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mapped = map_model_alias(trimmed);
    if let Some(spec) = find_model(&mapped) {
        return Some(ResolvedModel::from_spec(spec));
    }
    if is_gguf_path_str(trimmed) {
        let p = PathBuf::from(trimmed);
        let candidate = if p.is_absolute() { p } else { root.join(p) };
        if candidate.is_file() {
            let name = candidate
                .file_stem()
                .and_then(|s| s.to_str())
                .filter(|s| !s.is_empty())
                .unwrap_or("custom")
                .to_string();
            let id = candidate.to_string_lossy().into_owned();
            return Some(ResolvedModel {
                id,
                name,
                local_path: Some(candidate),
                is_custom: true,
                steps: 40,
                max_seconds: 60.0,
                supports_voice_design: true,
                supports_cfg: true,
                supports_fast_decoder: true,
                curated: None,
            });
        }
    }
    None
}

/// Return the local `.gguf` path for a resolved model when available on disk.
pub fn resolve_model_file(root: &Path, resolved: &ResolvedModel) -> Option<PathBuf> {
    if let Some(p) = &resolved.local_path {
        return p.is_file().then(|| p.clone());
    }
    resolved.curated.and_then(|spec| local_model_file(root, spec))
}

#[cfg(test)]
mod tests {
    #[test]
    fn map_model_alias_handles_case_and_short_names() {
        use super::{map_model_alias, resolve_model};
        assert_eq!(map_model_alias("IRODORI-TTS-V5:Q5_K"), "irodori-tts-v5:q5_k");
        assert_eq!(map_model_alias("Q8"), "irodori-tts-v5:q8_0");
        assert_eq!(map_model_alias("PDD-4Step"), "irodori-tts-v5-pdd4:q8_0");
        assert_eq!(map_model_alias("MF"), "irodori-tts-v5-mf:q8_0");
        assert_eq!(map_model_alias("f16"), "irodori-tts-v5:f16");
        assert_eq!(map_model_alias("IRODORI-TTS-V5:F16"), "irodori-tts-v5:f16");
        assert_eq!(map_model_alias("fp16"), "irodori-tts-v5:f16");
        assert_eq!(map_model_alias("IRODORI-TTS-V5-MF:F16"), "irodori-tts-v5-mf:f16");

        // Local .gguf paths preserve casing and resolve cleanly when present on disk.
        let dir = std::env::temp_dir().join(format!("irodori_custom_gguf_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("MyCustomModel.GGUF");
        std::fs::write(&file, b"gguf").unwrap();
        assert_eq!(map_model_alias(file.to_str().unwrap()), file.to_str().unwrap());
        let resolved = resolve_model(&dir, file.to_str().unwrap()).expect("custom gguf resolved");
        assert!(resolved.is_custom);
        assert_eq!(resolved.name, "MyCustomModel");
        assert_eq!(resolved.local_path.as_deref(), Some(file.as_path()));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn f16_full_size_models_are_selectable_and_not_remapped_to_q8() {
        use super::{find_model, normalize_model_id, MODELS};
        assert_eq!(MODELS.len(), 9);
        assert_eq!(normalize_model_id("irodori-tts-v5:f16"), "irodori-tts-v5:f16");
        assert_eq!(normalize_model_id("irodori-tts-v5-mf:f16"), "irodori-tts-v5-mf:f16");
        assert_eq!(normalize_model_id("irodori-tts-v5-pdd4:f16"), "irodori-tts-v5-pdd4:f16");
        assert_eq!(normalize_model_id("irodori-tts-v5-pdd2:f16"), "irodori-tts-v5-pdd2:f16");
        for id in ["irodori-tts-v5:f16", "irodori-tts-v5-mf:f16", "irodori-tts-v5-pdd4:f16", "irodori-tts-v5-pdd2:f16"] {
            let s = find_model(id).expect("f16 model spec present");
            assert_eq!(s.quant, "F16");
            assert_eq!(s.catalog, id);
            assert!(s.size_label.starts_with("約 2.7") || s.size_label.starts_with("約 2.8"));
        }
    }

    #[test]
    fn local_refresh_updates_fetched_and_partial_without_subprocess() {
        use crate::models::{ModelStatus, MODELS, partial_path, refresh_local_files};
        let dir = std::env::temp_dir().join(format!("irodori_model_poll_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let target = dir.join("model.gguf");
        let expected_len = 16_u64;

        let mut statuses = vec![ModelStatus {
            spec: &MODELS[0],
            fetched: false,
            partial_bytes: 0,
            size_bytes: expected_len,
            path: target.clone(),
            error: None,
        }];
        refresh_local_files(&mut statuses);
        assert!(!statuses[0].fetched && statuses[0].partial_bytes == 0);

        let partial = partial_path(&target);
        std::fs::write(&partial, vec![0_u8; 6]).unwrap();
        refresh_local_files(&mut statuses);
        assert!(!statuses[0].fetched && statuses[0].partial_bytes == 6);

        std::fs::write(&target, vec![0_u8; expected_len as usize]).unwrap();
        std::fs::remove_file(&partial).unwrap();
        refresh_local_files(&mut statuses);
        assert!(statuses[0].fetched && statuses[0].partial_bytes == 0);

        std::fs::remove_file(&target).unwrap();
        refresh_local_files(&mut statuses);
        assert!(!statuses[0].fetched);

        std::fs::remove_dir(&dir).unwrap();
    }
}

pub fn default_model() -> &'static ModelSpec {
    find_model(DEFAULT_MODEL_ID).expect("default model exists")
}

pub fn speech_exe(root: &Path) -> PathBuf {
    crate::store::speech_dir(root).join("speech.exe")
}

#[derive(Debug, Clone)]
pub struct ModelSource {
    pub path: PathBuf,
    pub url: String,
    pub size_bytes: u64,
    pub sha256: String,
}

#[derive(Debug, Clone)]
pub struct ModelStatus {
    pub spec: &'static ModelSpec,
    pub fetched: bool,
    pub partial_bytes: u64,
    pub size_bytes: u64,
    pub path: PathBuf,
    pub error: Option<String>,
}

fn catalog_entries(root: &Path) -> Result<HashMap<String, serde_json::Value>, String> {
    let exe = speech_exe(root);
    if !exe.is_file() {
        return Err(trf!("speech.exe が見つかりません: {}", exe.display()));
    }
    let models_dir = root.join("models");
    std::fs::create_dir_all(&models_dir).map_err(|e| trf!("models フォルダを作成できません: {}", e))?;
    let mut cmd = Command::new(&exe);
    cmd.args(["models", "--json"])
        .env("SPEECH_MODEL_DIR", &models_dir)
        .stdin(Stdio::null())
        .stderr(Stdio::piped())
        .stdout(Stdio::piped());
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);
    let output = cmd.output().map_err(|e| trf!("speech.exe を起動できません: {}", e))?;
    if !output.status.success() {
        return Err(trf!(
            "speech.exe models が失敗しました: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    let payload: serde_json::Value = serde_json::from_slice(&output.stdout)
        .map_err(|e| trf!("モデルカタログ JSON を解析できません: {}", e))?;
    let mut entries = HashMap::new();
    if let Some(models) = payload.get("models").and_then(|v| v.as_array()) {
        for model in models {
            let Some(base_name) = model.get("name").and_then(|v| v.as_str()) else {
                continue;
            };
            let Some(files) = model.get("files").and_then(|v| v.as_array()) else {
                continue;
            };
            for file in files {
                let Some(ftype) = file.get("type").and_then(|v| v.as_str()) else {
                    continue;
                };
                entries.insert(format!("{base_name}:{ftype}"), file.clone());
            }
        }
    }
    Ok(entries)
}

pub fn resolve_source(
    root: &Path,
    spec: &ModelSpec,
    entries: Option<&HashMap<String, serde_json::Value>>,
) -> Result<ModelSource, String> {
    let owned;
    let entries = match entries {
        Some(e) => e,
        None => {
            owned = catalog_entries(root)?;
            &owned
        }
    };
    let info = entries
        .get(spec.catalog)
        .ok_or_else(|| trf!("モデルカタログから取得情報が見つかりません: {}", spec.catalog))?;
    let path = info
        .get("path")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| trf!("モデルの保存先がカタログにありません: {}", spec.catalog))?;
    let url = info
        .get("url")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| trf!("モデルの URL がカタログにありません: {}", spec.catalog))?;
    Ok(ModelSource {
        path: PathBuf::from(path),
        url: url.to_string(),
        size_bytes: info.get("size").and_then(|v| v.as_u64()).unwrap_or(0),
        sha256: info
            .get("sha256")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string(),
    })
}

/// Update `fetched` and `partial_bytes` directly from local files (no subprocess, no network).
/// Uses the already-resolved `path` and expected `size_bytes` of each status; statuses whose
/// path has not been resolved yet are left unchanged.
pub fn refresh_local_files(statuses: &mut [ModelStatus]) {
    for status in statuses.iter_mut() {
        if status.path.as_os_str().is_empty() {
            continue;
        }
        let len = std::fs::metadata(&status.path).map(|m| m.len()).ok();
        let fetched = match (len, status.size_bytes) {
            (Some(actual), expected) if expected > 0 => actual == expected,
            (Some(actual), _) => actual > 0,
            (None, _) => false,
        };
        status.fetched = fetched;
        if fetched {
            status.partial_bytes = 0;
            if let Some(actual) = len {
                status.size_bytes = actual;
            }
        } else {
            let partial = partial_path(&status.path);
            status.partial_bytes = std::fs::metadata(&partial).map(|m| m.len()).unwrap_or(0);
        }
    }
}

pub fn all_statuses(root: &Path) -> (Vec<ModelStatus>, Option<String>) {
    let entries = match catalog_entries(root) {
        Ok(e) => Some(e),
        Err(e) => {
            let statuses = MODELS
                .iter()
                .map(|spec| ModelStatus {
                    spec,
                    fetched: false,
                    partial_bytes: 0,
                    size_bytes: 0,
                    path: PathBuf::new(),
                    error: Some(e.clone()),
                })
                .collect();
            return (statuses, Some(e));
        }
    };
    let mut out = Vec::new();
    let mut last_error = None;
    for spec in MODELS {
        match resolve_source(root, spec, entries.as_ref()) {
            Ok(src) => {
                let exists = src.path.is_file();
                let actual = if exists {
                    std::fs::metadata(&src.path).map(|m| m.len()).unwrap_or(0)
                } else {
                    0
                };
                let fetched = exists && (src.size_bytes == 0 || actual == src.size_bytes);
                let partial = partial_path(&src.path);
                let partial_bytes = if !fetched && partial.is_file() {
                    std::fs::metadata(&partial).map(|m| m.len()).unwrap_or(0)
                } else {
                    0
                };
                out.push(ModelStatus {
                    spec,
                    fetched,
                    partial_bytes,
                    size_bytes: if fetched { actual } else { src.size_bytes },
                    path: src.path,
                    error: None,
                });
            }
            Err(e) => {
                last_error = Some(e.clone());
                out.push(ModelStatus {
                    spec,
                    fetched: false,
                    partial_bytes: 0,
                    size_bytes: 0,
                    path: PathBuf::new(),
                    error: Some(e),
                });
            }
        }
    }
    (out, last_error)
}

pub fn partial_path(target: &Path) -> PathBuf {
    let name = target
        .file_name()
        .map(|n| format!("{}.partial", n.to_string_lossy()))
        .unwrap_or_else(|| "model.partial".to_string());
    target.with_file_name(name)
}

pub(crate) fn sha256_file(path: &Path, cancel: &AtomicBool) -> Result<String, String> {
    let mut file = std::fs::File::open(path).map_err(|e| trf!("ファイルを開けません: {}", e))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        if cancel.load(Ordering::Relaxed) {
            return Err(t("ダウンロードを中止しました。").to_string());
        }
        let n = file.read(&mut buf).map_err(|e| trf!("読み込みエラー: {}", e))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

fn find_curl() -> PathBuf {
    for candidate in [
        r"C:\Windows\System32\curl.exe",
        r"C:\Program Files\Git\mingw64\bin\curl.exe",
    ] {
        let p = PathBuf::from(candidate);
        if p.is_file() {
            return p;
        }
    }
    PathBuf::from("curl.exe")
}

pub(crate) fn run_curl_once(
    partial: &Path,
    url: &str,
    total: u64,
    resume: bool,
    on_progress: &mut dyn FnMut(u64, u64),
    cancel: &AtomicBool,
) -> Result<bool, String> {
    let mut cmd = Command::new(find_curl());
    cmd.args(["-L", "--fail", "--silent", "--show-error", "--retry", "2"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    if resume {
        cmd.args(["-C", "-"]);
    }
    cmd.arg("-o").arg(partial).arg(url);
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);
    let mut child = cmd.spawn().map_err(|e| trf!("curl を起動できません: {}", e))?;
    loop {
        if cancel.load(Ordering::Relaxed) {
            let _ = child.kill();
            let _ = child.wait();
            return Err(t("ダウンロードを中止しました。").to_string());
        }
        if let Some(status) = child.try_wait().map_err(|e| e.to_string())? {
            let mut err = String::new();
            if let Some(mut stderr) = child.stderr.take() {
                let _ = stderr.read_to_string(&mut err);
            }
            if status.success() {
                let size = std::fs::metadata(partial).map(|m| m.len()).unwrap_or(0);
                on_progress(size, total.max(size));
                return Ok(true);
            }
            return Err(trf!(
                "curl が失敗しました ({}): {}",
                status.code().unwrap_or(-1),
                err.trim()
            ));
        }
        let size = std::fs::metadata(partial).map(|m| m.len()).unwrap_or(0);
        on_progress(size, total.max(size));
        std::thread::sleep(Duration::from_millis(120));
    }
}

/// Download a model GGUF with Range resume and SHA-256 verification.
pub fn download_model(
    root: &Path,
    spec: &ModelSpec,
    on_progress: &mut dyn FnMut(u64, u64),
    cancel: &AtomicBool,
) -> Result<PathBuf, String> {
    let src = resolve_source(root, spec, None)?;
    if src.path.is_file() && (src.size_bytes == 0 || std::fs::metadata(&src.path).map(|m| m.len()).unwrap_or(0) == src.size_bytes) {
        return Ok(src.path);
    }
    if let Some(parent) = src.path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| trf!("保存先を作成できません: {}", e))?;
    }
    let partial = partial_path(&src.path);
    let existing = std::fs::metadata(&partial).map(|m| m.len()).unwrap_or(0);
    if src.size_bytes > 0 && existing > src.size_bytes {
        let _ = std::fs::remove_file(&partial);
    }
    let have_partial = std::fs::metadata(&partial).map(|m| m.len()).unwrap_or(0);
    let resume = have_partial > 0 && (src.size_bytes == 0 || have_partial < src.size_bytes);
    let result = if resume {
        match run_curl_once(&partial, &src.url, src.size_bytes, true, on_progress, cancel) {
            Ok(v) => Ok(v),
            Err(e) if i18n::is_cancel_message(&e) => Err(e),
            Err(_) => {
                let _ = std::fs::remove_file(&partial);
                run_curl_once(&partial, &src.url, src.size_bytes, false, on_progress, cancel)
            }
        }
    } else {
        run_curl_once(&partial, &src.url, src.size_bytes, false, on_progress, cancel)
    };
    result?;

    if src.size_bytes > 0 {
        let actual = std::fs::metadata(&partial).map(|m| m.len()).unwrap_or(0);
        if actual != src.size_bytes {
            let _ = std::fs::remove_file(&partial);
            return Err(trf!(
                "ダウンロードサイズが一致しません（期待 {} / 実際 {}）。もう一度お試しください。",
                src.size_bytes,
                actual
            ));
        }
    }
    if !src.sha256.is_empty() {
        let digest = sha256_file(&partial, cancel).inspect_err(|_| {
            let _ = std::fs::remove_file(&partial);
        })?;
        if !digest.eq_ignore_ascii_case(src.sha256.trim()) {
            let _ = std::fs::remove_file(&partial);
            return Err(t("ダウンロードしたモデルファイルの整合性確認に失敗しました。もう一度お試しください。").to_string());
        }
    }
    std::fs::rename(&partial, &src.path).map_err(|e| trf!("モデルを保存できません: {}", e))?;
    Ok(src.path)
}

pub fn ensure_model(
    root: &Path,
    spec: &ModelSpec,
    mut on_progress: Option<&mut dyn FnMut(u64, u64)>,
    cancel: &AtomicBool,
) -> Result<PathBuf, String> {
    let src = resolve_source(root, spec, None)?;
    if src.path.is_file() {
        let actual = std::fs::metadata(&src.path).map(|m| m.len()).unwrap_or(0);
        if src.size_bytes == 0 || actual == src.size_bytes {
            return Ok(src.path);
        }
    }
    match on_progress.as_mut() {
        Some(cb) => download_model(root, spec, &mut **cb, cancel),
        None => download_model(root, spec, &mut |_, _| {}, cancel),
    }
}

/// Locate a fetched GGUF file for `spec` purely by local directory scan (no subprocess,
/// no network, no weights loaded). Returns `None` when not downloaded locally.
pub fn local_model_file(root: &Path, spec: &ModelSpec) -> Option<PathBuf> {
    let family_dir = match spec.id.split(':').next().unwrap_or(spec.id) {
        "irodori-tts-v5-mf" => "sakasegawa--Irodori-TTS-v5-Small-MF-GGUF",
        "irodori-tts-v5-pdd4" => "sakasegawa--Irodori-TTS-v5-Small-PDD-4step-GGUF",
        "irodori-tts-v5-pdd2" => "sakasegawa--Irodori-TTS-v5-Small-PDD-2step-GGUF",
        _ => "sakasegawa--Irodori-TTS-v5-Small-GGUF",
    };
    let base = root.join("models").join(family_dir);
    let tag = format!("-{}", spec.quant.to_ascii_uppercase());
    let mut stack = vec![base];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else { continue };
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().and_then(|e| e.to_str()).map(|e| e.eq_ignore_ascii_case("gguf")).unwrap_or(false) {
                let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("").to_ascii_uppercase();
                if name.contains(&tag) {
                    return Some(p);
                }
            }
        }
    }
    None
}

pub fn remove_model(root: &Path, spec: &ModelSpec) -> Result<bool, String> {
    let src = resolve_source(root, spec, None)?;
    let mut removed = false;
    let partial = partial_path(&src.path);
    if partial.is_file() {
        std::fs::remove_file(&partial).map_err(|e| trf!("削除できません: {}", e))?;
        removed = true;
    }
    if src.path.is_file() {
        std::fs::remove_file(&src.path).map_err(|e| trf!("削除できません: {}", e))?;
        removed = true;
    }
    Ok(removed)
}

/// LoRA-merged custom GGUF models stored under `models/lora/`.
pub fn list_lora_models(root: &Path) -> Vec<PathBuf> {
    let dir = root.join("models").join("lora");
    let mut out: Vec<PathBuf> = std::fs::read_dir(&dir)
        .map(|rd| {
            rd.filter_map(|e| e.ok())
                .map(|e| e.path())
                .filter(|p| {
                    p.is_file()
                        && p.extension()
                            .and_then(|x| x.to_str())
                            .map(|x| x.eq_ignore_ascii_case("gguf"))
                            .unwrap_or(false)
                })
                .collect()
        })
        .unwrap_or_default();
    out.sort();
    out
}
