//! Undo/redo snapshots, portable input documents, render signatures and bundle export.

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::OnceLock;

use sha2::{Digest, Sha256};

use crate::audio;
use crate::i18n::t;
use crate::trf;
use crate::store::{
    apply_dictionary_preserving_tags, export_filename, today_yyyymmdd, uid, Card, CardResult,
    Dictionary, Generation, Project, Settings, Voice, VoiceEffects,
};

// -------------------------------------------------------- undo/redo input states

#[derive(Debug, Clone, PartialEq)]
pub struct CardInput {
    pub id: String,
    pub text: String,
    pub voice_id: String,
    pub speaker_mode: String,
    pub model_id: String,
    pub voice_caption: String,
    pub style_caption: String,
    pub continuation: bool,
    pub speed: f32,
    pub silence: f32,
    pub effects: VoiceEffects,
    pub filename: String,
    pub missing_voice_name: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct InputState {
    pub generation: Generation,
    pub dictionary_enabled: bool,
    pub cards: Vec<CardInput>,
}

#[derive(Debug, Clone, Default)]
pub struct CardOutcome {
    pub result: Option<CardResult>,
    pub status: String,
    pub error: String,
}

pub fn project_input_state(project: &Project) -> InputState {
    InputState {
        generation: project.generation.clone(),
        dictionary_enabled: project.dictionary_enabled,
        cards: project
            .cards
            .iter()
            .map(|c| CardInput {
                id: c.id.clone(),
                text: c.text.clone(),
                voice_id: c.voice_id.clone(),
                speaker_mode: c.speaker_mode.clone(),
                model_id: c.model_id.clone(),
                voice_caption: c.voice_caption.clone(),
                style_caption: c.style_caption.clone(),
                continuation: c.continuation,
                speed: c.speed,
                silence: c.silence,
                effects: c.effects.clone(),
                filename: c.filename.clone(),
                missing_voice_name: c.missing_voice_name.clone(),
            })
            .collect(),
    }
}

/// Apply an input snapshot, restoring each card's last known outcome (result/status/error)
/// by card id. Cards that do not exist in the snapshot are left out of the project.
pub fn apply_input_state(
    project: &mut Project,
    state: &InputState,
    outcomes: &HashMap<String, CardOutcome>,
) {
    let mut cards = Vec::with_capacity(state.cards.len());
    for ci in &state.cards {
        let mut card = Card::new();
        card.id = ci.id.clone();
        card.text = ci.text.clone();
        card.voice_id = ci.voice_id.clone();
        card.speaker_mode = ci.speaker_mode.clone();
        card.model_id = ci.model_id.clone();
        card.voice_caption = ci.voice_caption.clone();
        card.style_caption = ci.style_caption.clone();
        card.continuation = ci.continuation;
        card.speed = ci.speed;
        card.silence = ci.silence;
        card.effects = ci.effects.clone();
        card.filename = ci.filename.clone();
        card.missing_voice_name = ci.missing_voice_name.clone();
        if let Some(out) = outcomes.get(&card.id) {
            card.result = out.result.clone();
            card.status = if out.status.is_empty() {
                "未生成".to_string()
            } else {
                out.status.clone()
            };
            card.error = out.error.clone();
        }
        cards.push(card);
    }
    if cards.is_empty() {
        cards.push(Card::new());
    }
    project.generation = state.generation.clone();
    project.dictionary_enabled = state.dictionary_enabled;
    project.cards = cards;
    if !project.cards.iter().any(|c| c.id == project.selected) {
        project.selected = project.cards[0].id.clone();
    }
}

fn empty_dictionary() -> &'static Dictionary {
    static EMPTY: OnceLock<Dictionary> = OnceLock::new();
    EMPTY.get_or_init(Dictionary::new)
}

/// Stable signature of the inputs that determine a card's rendered audio.
pub fn card_signature(
    project: &Project,
    index: usize,
    card: &Card,
    voices: &[Voice],
    dictionary: &Dictionary,
) -> String {
    let dict = if project.dictionary_enabled {
        dictionary
    } else {
        empty_dictionary()
    };
    let reading = apply_dictionary_preserving_tags(&card.text, dict);
    let voice = voices.iter().find(|v| v.id == card.voice_id);
    let voice_model = if card.speaker_mode == "voice" {
        voice.map(|v| v.model.clone()).unwrap_or_default()
    } else if !card.model_id.trim().is_empty() {
        crate::models::normalize_model_id(&card.model_id)
    } else {
        crate::models::DEFAULT_MODEL_ID.to_string()
    };
    let voice_rev = if card.speaker_mode == "voice" {
        voice.map(|v| v.sound_revision.max(v.revision)).unwrap_or(0)
    } else {
        0
    };
    let continuation_key = if card.continuation && index > 0 {
        let prev = &project.cards[index - 1];
        let prev_res = prev.result.as_ref();
        let prev_record = prev_res
            .map(|r| {
                if !r.record.is_empty() {
                    r.record.clone()
                } else {
                    r.path.clone()
                }
            })
            .unwrap_or_default();
        let prev_reading = apply_dictionary_preserving_tags(&prev.text, dict);
        serde_json::json!([prev.id, prev_record, prev_reading])
    } else {
        serde_json::Value::Null
    };
    let value = serde_json::json!([
        card.text,
        card.speaker_mode,
        card.voice_id,
        voice_model,
        voice_rev,
        card.voice_caption.trim(),
        card.style_caption.trim(),
        card.continuation,
        continuation_key,
        card.speed,
        card.silence,
        card.effects,
        project.generation,
        reading,
    ]);
    let mut h = Sha256::new();
    h.update(value.to_string().as_bytes());
    format!("{:x}", h.finalize())
}

// ------------------------------------------------------ input documents (portable)

pub const INPUT_FORMAT: &str = "irodori-input";

fn default_doc_speaker_mode() -> String {
    "voice".to_string()
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct InputCardDoc {
    pub text: String,
    pub voice_id: String,
    pub voice_name: String,
    #[serde(default = "default_doc_speaker_mode")]
    pub speaker_mode: String,
    #[serde(default)]
    pub model_id: String,
    #[serde(default)]
    pub voice_caption: String,
    pub style_caption: String,
    pub continuation: bool,
    pub speed: f32,
    pub silence: f32,
    #[serde(default)]
    pub effects: VoiceEffects,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct InputDocument {
    pub format: String,
    pub version: u32,
    pub generation: Generation,
    pub dictionary_enabled: bool,
    pub cards: Vec<InputCardDoc>,
}

pub fn pack_input_data(project: &Project, voices: &[Voice]) -> InputDocument {
    let cards = project
        .cards
        .iter()
        .map(|c| {
            let name = voices
                .iter()
                .find(|v| v.id == c.voice_id)
                .map(|v| v.name.clone())
                .unwrap_or_else(|| c.missing_voice_name.clone());
            InputCardDoc {
                text: c.text.clone(),
                voice_id: c.voice_id.clone(),
                voice_name: name,
                speaker_mode: c.speaker_mode.clone(),
                model_id: c.model_id.clone(),
                voice_caption: c.voice_caption.clone(),
                style_caption: c.style_caption.clone(),
                continuation: c.continuation,
                speed: c.speed,
                silence: c.silence,
                effects: c.effects.clone(),
            }
        })
        .collect();
    InputDocument {
        format: INPUT_FORMAT.to_string(),
        version: 1,
        generation: project.generation.clone(),
        dictionary_enabled: project.dictionary_enabled,
        cards,
    }
}

/// Parse an input document (strict; never imports generated results or audio paths).
/// Returns `(cards, generation, dictionary_enabled, missing_voice_count)`.
pub fn unpack_input_data(
    value: &serde_json::Value,
    voices: &[Voice],
) -> Result<(Vec<Card>, Generation, bool, usize), String> {
    let obj = value
        .as_object()
        .ok_or_else(|| t("入力済データを読み込めません。ファイルの形式を確認してください。").to_string())?;
    if obj.get("format").and_then(|v| v.as_str()) != Some(INPUT_FORMAT)
        || obj.get("version").and_then(|v| v.as_i64()) != Some(1)
    {
        return Err(t("このアプリで保存した入力済データを選んでください。").to_string());
    }
    let items = obj
        .get("cards")
        .and_then(|v| v.as_array())
        .ok_or_else(|| t("入力済データを読み込めません。ファイルの形式を確認してください。").to_string())?;
    if items.is_empty() || items.len() > 1000 {
        return Err(t("入力済データは1～1000枚のセリフにしてください。").to_string());
    }
    let gen_value = obj
        .get("generation")
        .cloned()
        .unwrap_or_else(|| serde_json::json!({}));
    if !gen_value.is_object() {
        return Err(t("保存された生成設定を読み込めません。").to_string());
    }
    let mut generation: Generation = serde_json::from_value(gen_value)
        .map_err(|_| t("保存された生成設定を読み込めません。").to_string())?;
    generation.validate()?;
    let dictionary_enabled = match obj.get("dictionary_enabled") {
        None | Some(serde_json::Value::Null) => true,
        Some(serde_json::Value::Bool(v)) => *v,
        _ => return Err(t("保存された設定の形式が不正です。").to_string()),
    };
    let ids: std::collections::HashSet<&str> = voices.iter().map(|v| v.id.as_str()).collect();
    let mut cards = Vec::with_capacity(items.len());
    let mut missing = 0usize;
    for (idx, item) in items.iter().enumerate() {
        let item = item
            .as_object()
            .ok_or_else(|| t("セリフの形式または文章の長さが不正です。").to_string())?;
        let text = item
            .get("text")
            .and_then(|v| v.as_str())
            .ok_or_else(|| t("セリフの形式または文章の長さが不正です。").to_string())?;
        if text.chars().count() > 100_000 {
            return Err(t("セリフの形式または文章の長さが不正です。").to_string());
        }
        let vid = item
            .get("voice_id")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let name = item
            .get("voice_name")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        if vid.chars().count() > 100 || name.chars().count() > 80 {
            return Err(t("話者の指定が不正です。").to_string());
        }
        let speaker_mode = match item.get("speaker_mode") {
            None | Some(serde_json::Value::Null) => "voice".to_string(),
            Some(serde_json::Value::String(s)) => {
                let m = s.trim().to_ascii_lowercase();
                if matches!(m.as_str(), "voice" | "none" | "voice_caption") {
                    m
                } else {
                    return Err(t("話者モードの指定が不正です。").to_string());
                }
            }
            _ => return Err(t("話者モードの指定が不正です。").to_string()),
        };
        let model_id = match item.get("model_id") {
            None | Some(serde_json::Value::Null) => String::new(),
            Some(serde_json::Value::String(s)) => s.trim().chars().take(100).collect(),
            _ => return Err(t("モデルの指定が不正です。").to_string()),
        };
        let voice_caption = match item.get("voice_caption") {
            None | Some(serde_json::Value::Null) => String::new(),
            Some(serde_json::Value::String(s)) => s.chars().take(2000).collect(),
            _ => return Err(t("声の説明（Voice Caption）の形式が不正です。").to_string()),
        };
        let style = match item.get("style_caption") {
            None | Some(serde_json::Value::Null) => String::new(),
            Some(serde_json::Value::String(s)) => s.chars().take(2000).collect(),
            _ => return Err(t("話し方（Style Caption）の形式が不正です。").to_string()),
        };
        let continuation = if idx == 0 {
            false
        } else {
            match item.get("continuation") {
                None | Some(serde_json::Value::Null) => false,
                Some(serde_json::Value::Bool(v)) => *v,
                _ => return Err("セリフの形式または文章の長さが不正です。".to_string()),
            }
        };
        let speed = match item.get("speed") {
            None | Some(serde_json::Value::Null) => 1.0f32,
            Some(v) => v.as_f64().map(|x| x as f32).unwrap_or(f32::NAN),
        };
        if !speed.is_finite() || !(0.75..=1.5).contains(&speed) {
            return Err(t("話速または無音時間が不正です。").to_string());
        }
        let silence = match item.get("silence") {
            None | Some(serde_json::Value::Null) => 0.0f32,
            Some(v) => v.as_f64().map(|x| x as f32).unwrap_or(f32::NAN),
        };
        if !silence.is_finite() || !(0.0..=10.0).contains(&silence) {
            return Err(t("話速または無音時間が不正です。").to_string());
        }
        let effects: VoiceEffects = match item.get("effects") {
            None | Some(serde_json::Value::Null) => VoiceEffects::default(),
            Some(v) => {
                let e: VoiceEffects = serde_json::from_value(v.clone())
                    .map_err(|_| t("音声効果の形式が不正です。").to_string())?;
                e.validate()
                    .map_err(|err| trf!("音声効果の設定が不正です: {}", err))?;
                e
            }
        };
        let mut card = Card::new();
        card.text = text.to_string();
        card.speaker_mode = speaker_mode.clone();
        card.model_id = model_id;
        card.voice_caption = voice_caption;
        card.style_caption = style;
        card.continuation = continuation;
        card.speed = speed;
        card.silence = silence;
        card.effects = effects;
        if speaker_mode == "voice" {
            if ids.contains(vid.as_str()) {
                card.voice_id = vid;
            } else if !vid.is_empty() || !name.is_empty() {
                card.missing_voice_name = if name.is_empty() {
                    t("未登録の声").to_string()
                } else {
                    name
                };
                missing += 1;
            }
        }
        cards.push(card);
    }
    Ok((cards, generation, dictionary_enabled, missing))
}

// ------------------------------------------------------------------------- bundles

#[derive(Debug, Clone)]
pub struct BundleItem {
    pub card: Card,
    pub voice_name: String,
    pub ordinal: usize,
    pub path: std::path::PathBuf,
}

/// Collect rendered cards that match the current inputs (validates the render signature).
pub fn ready_bundle_items(
    project: &Project,
    voices: &[Voice],
    dictionary: &Dictionary,
) -> Result<Vec<BundleItem>, String> {
    let mut items = Vec::new();
    let mut missing = Vec::new();
    for (i, card) in project.cards.iter().enumerate() {
        let ordinal = i + 1;
        if card.text.trim().is_empty() {
            continue;
        }
        let voice_name = match card.speaker_mode.as_str() {
            "none" => "auto".to_string(),
            "voice_caption" => "voice_design".to_string(),
            _ => match voices.iter().find(|v| v.id == card.voice_id) {
                Some(v) => v.name.clone(),
                None => {
                    missing.push(ordinal.to_string());
                    continue;
                }
            },
        };
        let Some(result) = &card.result else {
            missing.push(ordinal.to_string());
            continue;
        };
        let pending = matches!(card.status.as_str(), "失敗" | "待機中" | "生成中");
        let sig = card_signature(project, i, card, voices, dictionary);
        if pending
            || result.path.is_empty()
            || !Path::new(&result.path).is_file()
            || result.signature.is_empty()
            || result.signature != sig
        {
            missing.push(ordinal.to_string());
            continue;
        }
        items.push(BundleItem {
            card: card.clone(),
            voice_name,
            ordinal,
            path: std::path::PathBuf::from(&result.path),
        });
    }
    if !missing.is_empty() {
        let shown: Vec<String> = missing.iter().take(30).cloned().collect();
        let more = if missing.len() > 30 { t(" ほか") } else { "" };
        return Err(trf!(
            "セリフ {} に、現在の入力内容に対応する音声がありません。未生成・失敗・変更分を生成してから操作してください。",
            shown.join(t("・")) + more
        ));
    }
    if items.is_empty() {
        return Err(t("再生・保存するセリフがありません。文章を入力して音声を作成してください。").to_string());
    }
    Ok(items)
}

fn resample_linear(samples: &[f32], from_sr: u32, to_sr: u32) -> Vec<f32> {
    if from_sr == to_sr || samples.is_empty() {
        return samples.to_vec();
    }
    let ratio = to_sr as f64 / from_sr as f64;
    let out_len = ((samples.len() as f64) * ratio).round().max(1.0) as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src = i as f64 / ratio;
        let i0 = src.floor() as usize;
        let frac = src - i0 as f64;
        let a = *samples.get(i0).unwrap_or(&0.0f32) as f64;
        let b = *samples.get(i0 + 1).unwrap_or(&(a as f32)) as f64;
        out.push((a + (b - a) * frac) as f32);
    }
    out
}

/// Concatenate the rendered cards into one WAV (mono PCM24) at the first card's rate.
pub fn write_bundle_wav(target: &Path, items: &[BundleItem]) -> Result<(), String> {
    write_bundle_wav_with_gap(target, items, 0.0)
}

/// Concatenate the rendered cards into one WAV, inserting `gap_seconds` of silence
/// between consecutive lines (0.0 produces the exact same output as write_bundle_wav).
pub fn write_bundle_wav_with_gap(
    target: &Path,
    items: &[BundleItem],
    gap_seconds: f32,
) -> Result<(), String> {
    if items.is_empty() {
        return Err(t("まとめる音声がありません。").to_string());
    }
    let gap_seconds = if gap_seconds.is_finite() {
        gap_seconds.clamp(0.0, 10.0)
    } else {
        0.0
    };
    let mut combined: Vec<f32> = Vec::new();
    let mut rate = 0u32;
    for (i, item) in items.iter().enumerate() {
        let (samples, sr) = audio::read_wav_mono(&item.path)?;
        if rate == 0 {
            rate = sr;
        }
        if i > 0 && gap_seconds > 0.0 {
            let gap_n = (gap_seconds * rate as f32).round() as usize;
            combined.extend(std::iter::repeat(0.0f32).take(gap_n));
        }
        if sr == rate {
            combined.extend_from_slice(&samples);
        } else {
            combined.extend_from_slice(&resample_linear(&samples, sr, rate));
        }
        if combined.len() > 48_000 * 600 * 2 {
            return Err(t("結合音声が大きすぎます。セリフを分けて保存してください。").to_string());
        }
    }
    let tmp = target.with_file_name(format!(
        "{}.{}.tmp.wav",
        target
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("bundle"),
        uid()
    ));
    if let Err(e) = audio::write_wav_pcm24(&tmp, &combined, rate) {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    if target.exists() {
        let _ = fs::remove_file(target);
    }
    fs::rename(&tmp, target).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        trf!("まとめ音声を保存できません: {}", e)
    })
}

/// Write a ZIP archive of the rendered cards (stored, no compression), with optional
/// sidecar `.txt` files when `settings.txt` is enabled.
pub fn write_bundle_zip(
    target: &Path,
    items: &[BundleItem],
    settings: &Settings,
) -> Result<(), String> {
    if items.is_empty() {
        return Err(t("まとめる音声がありません。").to_string());
    }
    if let Some(parent) = target.parent() {
        fs::create_dir_all(parent).map_err(|e| trf!("保存先を作成できません: {}", e))?;
    }
    let tmp = target.with_file_name(format!(
        "{}.{}.tmp.zip",
        target
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("bundle"),
        uid()
    ));
    let result = (|| -> Result<(), String> {
        let file = fs::File::create(&tmp).map_err(|e| trf!("ZIP を作成できません: {}", e))?;
        let mut writer = zip::ZipWriter::new(file);
        let options = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Stored);
        let date = today_yyyymmdd();
        let mut names: std::collections::HashSet<String> = std::collections::HashSet::new();
        use std::io::Write;
        for item in items {
            let base = export_filename(settings, &item.card, &item.voice_name, item.ordinal, &date);
            let mut suffix = 0usize;
            let mut entry = base.clone();
            while names.contains(&entry.to_lowercase()) {
                suffix += 1;
                entry = format!("{base}_{suffix:03}");
            }
            names.insert(entry.to_lowercase());
            let wav_name = format!("{entry}.wav");
            let bytes = fs::read(&item.path).map_err(|e| trf!("音声を読み込めません: {}", e))?;
            writer
                .start_file(wav_name, options)
                .map_err(|e| trf!("ZIP に追加できません: {}", e))?;
            writer
                .write_all(&bytes)
                .map_err(|e| trf!("ZIP に書き込めません: {}", e))?;
            if settings.txt {
                let txt_name = format!("{entry}.txt");
                writer
                    .start_file(txt_name, options)
                    .map_err(|e| trf!("ZIP に追加できません: {}", e))?;
                let mut content = Vec::from([0xEFu8, 0xBB, 0xBF]);
                content.extend_from_slice(item.card.text.as_bytes());
                writer
                    .write_all(&content)
                    .map_err(|e| trf!("ZIP に書き込めません: {}", e))?;
            }
        }
        writer
            .finish()
            .map_err(|e| trf!("ZIP を保存できません: {}", e))?;
        Ok(())
    })();
    if let Err(e) = result {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    if target.exists() {
        let _ = fs::remove_file(target);
    }
    fs::rename(&tmp, target).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        trf!("ZIP を保存できません: {}", e)
    })
}

/// Concatenate rendered cards and encode them as an MP3 file with the given MP3 quality options.
/// Returns encoding info including exact source duration.
pub fn write_bundle_mp3(
    root: &std::path::Path,
    target: &std::path::Path,
    items: &[BundleItem],
    gap_seconds: f32,
    opts: &audio::Mp3Options,
) -> Result<audio::Mp3EncodeInfo, String> {
    if items.is_empty() {
        return Err(t("まとめる音声がありません。").to_string());
    }
    let target = if target.extension().and_then(|e| e.to_str()).map(|e| e.eq_ignore_ascii_case("mp3")).unwrap_or(false) {
        target.to_path_buf()
    } else {
        target.with_extension("mp3")
    };
    let gap_seconds = if gap_seconds.is_finite() {
        gap_seconds.clamp(0.0, 10.0)
    } else {
        0.0
    };
    let mut combined: Vec<f32> = Vec::new();
    let mut rate = 0u32;
    for (i, item) in items.iter().enumerate() {
        let (samples, sr) = audio::read_wav_mono(&item.path)?;
        if rate == 0 {
            rate = sr;
        }
        if i > 0 && gap_seconds > 0.0 {
            let gap_n = (gap_seconds * rate as f32).round() as usize;
            combined.extend(std::iter::repeat(0.0f32).take(gap_n));
        }
        if sr == rate {
            combined.extend_from_slice(&samples);
        } else {
            combined.extend_from_slice(&resample_linear(&samples, sr, rate));
        }
        if combined.len() > 48_000 * 600 * 2 {
            return Err(t("結合音声が大きすぎます。セリフを分けて保存してください。").to_string());
        }
    }
    audio::write_mp3_pcm(root, &target, &combined, rate, opts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn input_document_roundtrip_and_missing_voice() {
        let mut project = Project::new();
        project.cards[0].text = "こんにちは".to_string();
        let mut voices = vec![Voice {
            id: "a".repeat(32),
            name: "話者A".to_string(),
            ..Default::default()
        }];
        project.cards[0].voice_id = voices[0].id.clone();
        project.cards[0].effects.volume = 1.5;
        project.cards[0].effects.pitch = 1.2;
        project.cards[0].effects.joy = 0.7;
        let doc = pack_input_data(&project, &voices);
        let value = serde_json::to_value(&doc).unwrap();
        let (cards, _gen, dict, missing) = unpack_input_data(&value, &voices).unwrap();
        assert_eq!(cards.len(), 1);
        assert_eq!(cards[0].text, "こんにちは");
        assert_eq!(cards[0].effects.volume, 1.5);
        assert_eq!(cards[0].effects.pitch, 1.2);
        assert_eq!(cards[0].effects.joy, 0.7);
        assert_eq!(missing, 0);
        assert!(dict);
        // Unknown voice: id cleared, display name kept in missing_voice_name.
        voices.clear();
        let (cards, _gen, _dict, missing) = unpack_input_data(&value, &voices).unwrap();
        assert_eq!(missing, 1);
        assert!(cards[0].voice_id.is_empty());
        assert_eq!(cards[0].missing_voice_name, "話者A");
        // Reject wrong format/version.
        let mut bad = value.clone();
        bad["version"] = serde_json::json!(2);
        assert!(unpack_input_data(&bad, &voices).is_err());
    }

    #[test]
    fn bundle_wav_concat_and_zip() {
        let dir = std::env::temp_dir().join(format!("irodori_bundle_test_{}", uid()));
        std::fs::create_dir_all(&dir).unwrap();
        let a = dir.join("a.wav");
        let b = dir.join("b.wav");
        audio::write_wav_pcm24(&a, &[0.1f32; 480], 48000).unwrap();
        audio::write_wav_pcm24(&b, &[0.2f32; 960], 48000).unwrap();
        let mut card = Card::new();
        card.text = "テスト".to_string();
        let items = vec![
            BundleItem {
                card: card.clone(),
                voice_name: "話者A".to_string(),
                ordinal: 1,
                path: a.clone(),
            },
            BundleItem {
                card: card.clone(),
                voice_name: "話者B".to_string(),
                ordinal: 2,
                path: b.clone(),
            },
        ];
        let out = dir.join("bundle.wav");
        write_bundle_wav(&out, &items).unwrap();
        let (samples, sr) = audio::read_wav_mono(&out).unwrap();
        assert_eq!(sr, 48000);
        assert_eq!(samples.len(), 1440);
        assert!((samples[0] - 0.1).abs() < 0.001);
        assert!((samples[700] - 0.2).abs() < 0.001);

        let mut settings = Settings::default();
        settings.txt = true;
        settings.custom_pattern = true;
        settings.pattern = "$連番$_$話者名$".to_string();
        let zip_path = dir.join("bundle.zip");
        write_bundle_zip(&zip_path, &items, &settings).unwrap();
        let file = std::fs::File::open(&zip_path).unwrap();
        let mut archive = zip::ZipArchive::new(file).unwrap();
        assert_eq!(archive.len(), 4);
        let mut names: Vec<String> = (0..archive.len())
            .map(|i| archive.by_index(i).unwrap().name().unwrap().into_owned())
            .collect();
        names.sort();
        assert_eq!(names[0], "001_話者A.txt");
        assert_eq!(names[1], "001_話者A.wav");
        assert_eq!(names[2], "002_話者B.txt");
        assert_eq!(names[3], "002_話者B.wav");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn signature_and_bundle_readiness() {
        let mut voices = vec![Voice {
            id: "a".repeat(32),
            name: "話者A".to_string(),
            revision: 1,
            sound_revision: 1,
            ..Default::default()
        }];
        let mut project = Project::new();
        project.cards[0].text = "こんにちは".to_string();
        project.cards[0].voice_id = voices[0].id.clone();
        let dict = Dictionary::new();
        let sig = card_signature(&project, 0, &project.cards[0], &voices, &dict);
        let dir = std::env::temp_dir().join(format!("irodori_sig_test_{}", uid()));
        std::fs::create_dir_all(&dir).unwrap();
        let wav = dir.join("x.wav");
        audio::write_wav_pcm24(&wav, &[0.0f32; 48], 48000).unwrap();
        project.cards[0].result = Some(CardResult {
            path: wav.to_string_lossy().into_owned(),
            signature: sig.clone(),
            ..Default::default()
        });
        project.cards[0].status = "完了".to_string();
        assert!(ready_bundle_items(&project, &voices, &dict).is_ok());
        // Changing the text invalidates the rendered result.
        project.cards[0].text = "こんばんは".to_string();
        assert!(ready_bundle_items(&project, &voices, &dict).is_err());
        // Restore text; changing voice revision also invalidates it.
        project.cards[0].text = "こんにちは".to_string();
        voices[0].sound_revision += 1;
        assert!(ready_bundle_items(&project, &voices, &dict).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn undo_snapshot_restores_inputs_and_outcomes() {
        let mut project = Project::new();
        let id = project.cards[0].id.clone();
        project.cards[0].text = "before".to_string();
        let snapshot = project_input_state(&project);
        let mut outcomes = HashMap::new();
        outcomes.insert(
            id.clone(),
            CardOutcome {
                result: Some(CardResult {
                    path: "x.wav".to_string(),
                    signature: "sig".to_string(),
                    ..Default::default()
                }),
                status: "完了".to_string(),
                error: String::new(),
            },
        );
        project.cards[0].text = "after".to_string();
        apply_input_state(&mut project, &snapshot, &outcomes);
        assert_eq!(project.cards[0].text, "before");
        assert_eq!(project.cards[0].status, "完了");
        assert_eq!(project.cards[0].result.as_ref().unwrap().signature, "sig");
    }
}
