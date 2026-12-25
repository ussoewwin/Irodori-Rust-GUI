//! Built-in MCP (Model Context Protocol) server over stdio for agent control.
//!
//! Start with `irodori-rust.exe --mcp`. Speaks newline-delimited JSON-RPC 2.0
//! (`initialize`, `tools/list`, `tools/call`, `ping`) on stdin/stdout and shares the
//! workspace (`config/`, `voices/`, `projects/`, `models/`, `outputs/`) with the GUI.

use std::collections::HashSet;
use std::fs;
use std::io::{self, BufRead, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Instant;

use serde_json::{json, Value};

use crate::audio;
use crate::engine::{self, Engine, SynthJob};
use crate::features;
use crate::longtext;
use crate::models;
use crate::speech::Device;
use crate::store::{
    self, Card, CardResult, Generation, Project, Settings, Voice, VoiceEffects, MAX_SEED,
    REGISTRATION_SAMPLE_TEXT,
};

const SERVER_NAME: &str = "irodori-rust";
const DEFAULT_PROTOCOL_VERSION: &str = "2025-06-18";
const SUPPORTED_PROTOCOLS: [&str; 3] = ["2024-11-05", "2025-03-26", "2025-06-18"];

/// Run the built-in MCP server over stdio (newline-delimited JSON-RPC 2.0).
pub fn run(root: PathBuf) -> i32 {
    // MCP error/status strings are emitted in English regardless of GUI language.
    crate::i18n::set_lang(1);
    if let Err(e) = store::ensure_workspace(&root) {
        eprintln!("irodori-rust mcp: failed to prepare workspace: {e}");
    }
    let mut server = McpServer::new(root);
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    for line in stdin.lock().lines() {
        let line = match line {
            Ok(line) => line,
            Err(_) => break,
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let msg: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(err) => {
                let resp = json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": {"code": -32700, "message": format!("Parse error: {err}")}
                });
                if write_message(&mut out, &resp).is_err() {
                    break;
                }
                continue;
            }
        };
        if let Some(resp) = server.handle_message(&msg) {
            if write_message(&mut out, &resp).is_err() {
                break;
            }
        }
    }
    0
}

fn write_message<W: Write>(out: &mut W, msg: &Value) -> io::Result<()> {
    serde_json::to_writer(&mut *out, msg)?;
    out.write_all(b"\n")?;
    out.flush()
}

pub struct McpServer {
    root: PathBuf,
    engine: Option<Engine>,
    engine_error: Option<String>,
}

impl McpServer {
    pub fn new(root: PathBuf) -> Self {
        Self {
            root,
            engine: None,
            engine_error: None,
        }
    }

    fn settings(&self) -> Settings {
        Settings::load(&self.root)
    }

    fn engine(&mut self) -> Result<&mut Engine, String> {
        if self.engine.is_none() {
            let speech_dir = store::speech_dir(&self.root);
            match Engine::new(&speech_dir) {
                Ok(engine) => {
                    self.engine = Some(engine);
                    self.engine_error = None;
                }
                Err(e) => {
                    self.engine_error = Some(e.clone());
                    return Err(e);
                }
            }
        }
        Ok(self.engine.as_mut().expect("engine was just initialized"))
    }

    pub fn handle_message(&mut self, msg: &Value) -> Option<Value> {
        if let Some(items) = msg.as_array() {
            if items.is_empty() {
                return Some(json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": {"code": -32600, "message": "Invalid Request: empty batch"}
                }));
            }
            let responses: Vec<Value> = items.iter().filter_map(|m| self.handle_single(m)).collect();
            if responses.is_empty() {
                None
            } else {
                Some(Value::Array(responses))
            }
        } else {
            self.handle_single(msg)
        }
    }

    fn handle_single(&mut self, msg: &Value) -> Option<Value> {
        if !msg.is_object() || msg.get("jsonrpc").and_then(|v| v.as_str()) != Some("2.0") {
            return Some(json!({
                "jsonrpc": "2.0",
                "id": Value::Null,
                "error": {"code": -32600, "message": "Invalid Request"}
            }));
        }
        let id = msg.get("id").cloned();
        let method = msg.get("method").and_then(|v| v.as_str()).unwrap_or("");
        let params = msg.get("params").cloned().unwrap_or(Value::Null);

        if method.starts_with("notifications/") {
            return None;
        }
        // Requests without an id are notifications; do not execute tools or return a response.
        let id = id?;

        let response: Result<Value, (i64, String)> = match method {
            "initialize" => Ok(initialize_result(&params)),
            "ping" => Ok(json!({})),
            "tools/list" => Ok(json!({"tools": tool_definitions()})),
            "tools/call" => {
                let name = params.get("name").and_then(|v| v.as_str()).unwrap_or("");
                let arguments = match params.get("arguments") {
                    None | Some(Value::Null) => json!({}),
                    Some(v) => v.clone(),
                };
                if !is_known_tool(name) {
                    Err((-32602, format!("Unknown tool: {name}")))
                } else {
                    match self.call_tool(name, &arguments) {
                        Ok(value) => {
                            let text = serde_json::to_string_pretty(&value)
                                .unwrap_or_else(|_| value.to_string());
                            Ok(json!({
                                "content": [{"type": "text", "text": text}],
                                "isError": false
                            }))
                        }
                        Err(err) => Ok(json!({
                            "content": [{"type": "text", "text": err}],
                            "isError": true
                        })),
                    }
                }
            }
            "resources/list" => Ok(json!({"resources": []})),
            "resources/templates/list" => Ok(json!({"resourceTemplates": []})),
            "prompts/list" => Ok(json!({"prompts": []})),
            "logging/setLevel" => Ok(json!({})),
            _ => Err((-32601, format!("Method not found: {method}"))),
        };

        Some(match response {
            Ok(result) => json!({"jsonrpc": "2.0", "id": id, "result": result}),
            Err((code, message)) => json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": {"code": code, "message": message}
            }),
        })
    }

    fn call_tool(&mut self, name: &str, args: &Value) -> Result<Value, String> {
        validate_tool_arguments(name, args)?;
        self.dispatch_tool(name, args)
    }

    fn dispatch_tool(&mut self, name: &str, args: &Value) -> Result<Value, String> {
        match name {
            "get_status" => self.tool_get_status(),
            "list_devices" => self.tool_list_devices(),
            "list_models" => self.tool_list_models(),
            "download_model" => self.tool_download_model(args),
            "delete_model" => self.tool_delete_model(args),
            "list_voices" => self.tool_list_voices(),
            "register_voice" => self.tool_register_voice(args),
            "update_voice" => self.tool_update_voice(args),
            "replace_voice_audio" => self.tool_replace_voice_audio(args),
            "delete_voice" => self.tool_delete_voice(args),
            "design_voice" => self.tool_design_voice(args),
            "synthesize" => self.tool_synthesize(args),
            "list_scripts" => self.tool_list_scripts(),
            "get_script" => self.tool_get_script(args),
            "create_script" => self.tool_create_script(args),
            "update_script" => self.tool_update_script(args),
            "delete_script" => self.tool_delete_script(args),
            "synthesize_script" => self.tool_synthesize_script(args),
            "export_bundle" => self.tool_export_bundle(args),
            "list_dictionary" => self.tool_list_dictionary(),
            "set_dictionary_entry" => self.tool_set_dictionary_entry(args),
            "delete_dictionary_entry" => self.tool_delete_dictionary_entry(args),
            "get_settings" => self.tool_get_settings(),
            "update_settings" => self.tool_update_settings(args),
            "unload_model" => self.tool_unload_model(),
            _ => Err(format!("Unknown tool: {name}")),
        }
    }
}

fn initialize_result(params: &Value) -> Value {
    let requested = params
        .get("protocolVersion")
        .and_then(|v| v.as_str())
        .unwrap_or(DEFAULT_PROTOCOL_VERSION);
    let protocol = if SUPPORTED_PROTOCOLS.contains(&requested) {
        requested
    } else {
        DEFAULT_PROTOCOL_VERSION
    };
    json!({
        "protocolVersion": protocol,
        "capabilities": {"tools": {"listChanged": false}},
        "serverInfo": {
            "name": SERVER_NAME,
            "title": "Irodori-Rust-GUI",
            "version": env!("CARGO_PKG_VERSION")
        },
        "instructions": format!("Irodori-Rust-GUI MCP server for local Irodori-TTS v5 speech synthesis. Inspect the workspace with get_status, list_devices, list_models, list_voices, list_scripts, list_dictionary and get_settings. Manage models with download_model and delete_model; voices with register_voice (clone from a local audio or video file), update_voice, replace_voice_audio, delete_voice and design_voice (generate voice-design candidates from a caption); scripts with create_script, update_script, get_script, list_scripts, delete_script and synthesize_script; the reading dictionary with list_dictionary, set_dictionary_entry and delete_dictionary_entry. Use synthesize for one line of speech (WAV output, optional effects, speed, trailing silence and continuation) and export_bundle for a combined WAV or ZIP of a rendered script. Paths may be relative to the workspace root or absolute. Captions and inline tags follow the official Irodori-TTS v5 specification. Captions: Voice caption = who speaks (age, gender, pitch, resonance, texture); Style caption = how the text is spoken (emotion, attitude, pace, volume, intonation, articulation); keep them apart; English or Japanese, one or two sentences. Inline tags are written in English, lower case, and are not read aloud: free-form [...] tags are delivery tags (how the following words are spoken; two or three comma-separated descriptors at the start or where the delivery changes, e.g. [calm, measured narration], [shy, breathy], [cheerful and animated]) or event tags (a sound at that point, e.g. [soft inhalation], [pause], [sharp gasp], [soft breathy giggle]); scoped tags are exactly seven: <whisper> whispered, <emphasis> emphasized word or phrase, <soft> soft gentle quiet voice (not a whisper), <fast> spoken quickly, <slow> spoken slowly drawn out (fast and slow also change the predicted length), <stress> strong stress on a word (rarest), <forceful> forceful loud projected; they nest, free-form tags may be written inside them, and an open scoped tag without its closing tag applies to the rest of the text. Untagged text tends to come out flat even with an emotional Style caption; for expressive speech put a delivery tag at the start (neutral narration may be plain or [calm, measured narration]). Style caption examples: {}. synthesize, synthesize_script, get_script, create_script and update_script results include tag_issues: English warnings for scoped-tag problems (warnings only; synthesis still runs).", style_example_list())
    })
}

// ---------------------------------------------------------------------------
// Tool definitions
// ---------------------------------------------------------------------------

fn schema(props: Value, required: &[&str]) -> Value {
    let mut v = json!({
        "type": "object",
        "properties": props,
        "additionalProperties": false
    });
    if !required.is_empty() {
        v["required"] = json!(required);
    }
    v
}

fn empty_schema() -> Value {
    schema(json!({}), &[])
}

fn tool_def(
    name: &str,
    description: &str,
    input_schema: Value,
    read_only: bool,
    destructive: bool,
) -> Value {
    json!({
        "name": name,
        "description": description,
        "inputSchema": input_schema,
        "annotations": {
            "readOnlyHint": read_only,
            "destructiveHint": destructive,
            "idempotentHint": read_only,
            "openWorldHint": true
        }
    })
}

fn effects_schema() -> Value {
    json!({
        "type": "object",
        "description": "Per-line voice effect overrides. Omitted fields keep their defaults (volume 1.0, pitch 1.0, intonation 1.0, short_pause_ms 150, long_pause_ms 370, joy/anger/sadness 0.0).",
        "properties": {
            "volume": {"type": "number", "minimum": 0.0, "maximum": 2.0, "description": "Volume multiplier (1.0 = unchanged)."},
            "pitch": {"type": "number", "minimum": 0.5, "maximum": 2.0, "description": "Pitch multiplier (1.0 = unchanged). Values other than 1.0 require FFmpeg with rubberband."},
            "intonation": {"type": "number", "minimum": 0.0, "maximum": 2.0, "description": "Intonation multiplier (1.0 = unchanged). Also steers the Style Caption."},
            "short_pause_ms": {"type": "number", "minimum": 0.0, "maximum": 500.0, "description": "Short pause length in ms (default 150)."},
            "long_pause_ms": {"type": "number", "minimum": 80.0, "maximum": 2000.0, "description": "Long pause length in ms (default 370)."},
            "joy": {"type": "number", "minimum": 0.0, "maximum": 1.0, "description": "Joy strength (adds a Style Caption instruction)."},
            "anger": {"type": "number", "minimum": 0.0, "maximum": 1.0, "description": "Anger strength (adds a Style Caption instruction)."},
            "sadness": {"type": "number", "minimum": 0.0, "maximum": 1.0, "description": "Sadness strength (adds a Style Caption instruction)."}
        },
        "additionalProperties": false
    })
}

fn generation_schema() -> Value {
    json!({
        "type": "object",
        "description": "Generation settings (same fields as a script's generation object). Omitted fields keep defaults.",
        "properties": {
            "steps": {"type": "integer", "minimum": 1, "maximum": 120},
            "duration_scale": {"type": "number", "minimum": 0.5, "maximum": 2.0},
            "seed": {"type": "integer", "minimum": 0, "maximum": MAX_SEED},
            "num_candidates": {"type": "integer", "minimum": 1, "maximum": 32, "description": "Number of candidates to generate (seed + 100000 * i)."},
            "cfg_scale_text": {"type": "number", "minimum": 0.0, "maximum": 10.0},
            "cfg_scale_speaker": {"type": "number", "minimum": 0.0, "maximum": 10.0, "description": "Reference-audio guidance scale (default 5). Automatically omitted when no speaker reference is present."},
            "cfg_scale_voice": {"type": "number", "minimum": 0.0, "maximum": 10.0, "description": "Voice caption guidance scale (default 3). Automatically omitted when voice_caption is empty."},
            "cfg_scale_style": {"type": "number", "minimum": 0.0, "maximum": 10.0, "description": "Style caption guidance scale (default 5, official range 6-7 to strengthen). Automatically omitted when no Style Caption is present."},
            "cfg_scale_tag": {"type": "number", "minimum": 0.0, "maximum": 10.0},
            "cfg_guidance_mode": {"type": "string", "enum": ["independent", "alternating"]},
            "cfg_min_t": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            "cfg_max_t": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            "cfg_min_t_voice": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            "cfg_min_t_style": {"type": "number", "minimum": 0.0, "maximum": 1.0, "description": "Flow-time threshold for Style guidance (default 0.7). Automatically omitted when no Style Caption is present."},
            "cfg_min_t_tag": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            "t_schedule_mode": {"type": "string", "enum": ["linear", "sway"], "description": "Sampling time schedule: linear (default, uniform steps) or sway (uses sway_coeff)."},
            "sway_coeff": {"type": "number", "minimum": -1.0, "maximum": 1.5, "description": "Sway Sampling coefficient (used only when t_schedule_mode='sway')."},
            "seconds": {"type": "number", "minimum": 0.5, "maximum": 60.0},
            "max_seconds": {"type": "number", "minimum": 0.5, "maximum": 60.0, "description": "Bound output to one pass of at most this many seconds (disables auto-splitting)."},
            "split_long_text": {"type": "boolean", "description": "Automatically split text that exceeds one pass (default true)."},
            "max_ref_seconds": {"type": "number", "description": "Maximum reference audio duration in seconds (<= 0 disables cap)."},
            "max_text_len": {"type": "integer", "minimum": 1, "maximum": 4096, "description": "Maximum text tokens (clamped to model limit)."},
            "max_voice_len": {"type": "integer", "minimum": 1, "maximum": 4096, "description": "Maximum Voice Caption tokens (default 256)."},
            "max_style_len": {"type": "integer", "minimum": 1, "maximum": 4096, "description": "Maximum Style Caption tokens (default 256)."},
            "speaker_uncond_mode": {"type": "string", "enum": ["mask", "noise"], "description": "Speaker unconditional branch mode (mask or noise)."},
            "speaker_kv_scale": {"type": "number", "minimum": 0.01, "maximum": 10.0},
            "speaker_kv_min_t": {"type": "number", "minimum": 0.0, "maximum": 1.0, "description": "Disable speaker K/V scaling below this flow time (default 0.9)."},
            "speaker_kv_max_layers": {"type": "integer", "minimum": 1, "maximum": 12, "description": "Apply speaker K/V scaling only to the first N layers (1-12)."},
            "truncation_factor": {"type": "number", "minimum": 0.01, "maximum": 10.0},
            "rescale_k": {"type": "number", "minimum": 0.01, "maximum": 100.0},
            "rescale_sigma": {"type": "number", "minimum": 0.01, "maximum": 100.0},
            "trim_tail": {"type": "boolean", "description": "Trim trailing flat latent region (default true; mapped to speech.cpp keep_tail=!trim_tail)."},
            "tail_window_size": {"type": "integer", "minimum": 1, "maximum": 1500},
            "tail_std_threshold": {"type": "number", "minimum": 0.000001, "maximum": 10.0},
            "tail_mean_threshold": {"type": "number", "minimum": 0.000001, "maximum": 10.0}
        },
        "additionalProperties": false
    })
}

fn card_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "id": {"type": "string", "description": "Optional 32-character alphanumeric card id. Generated when omitted; card 1 has continuation forced to false."},
            "text": {"type": "string", "description": format!("Line text. Inline tags are written in English, lower case, and are not read aloud: free-form [...] tags are delivery tags (how the following words are spoken, e.g. [calm, measured narration], [shy, breathy]) or event tags (a sound at that point, e.g. [soft inhalation], [pause], [sharp gasp], [soft breathy giggle]); scoped tags ({}) enclose the text they affect and nest; free-form tags may be written inside them; an unclosed opening tag applies to the rest of the text. Scoped-tag problems are reported in tag_issues.", scoped_tag_list())},
            "speaker_mode": {"type": "string", "enum": ["voice", "none", "voice_caption"], "description": "Speaker source: 'voice' (registered voice, default), 'none' (unconstrained auto), or 'voice_caption' (voice design)."},
            "voice_id": {"type": "string", "description": "Registered voice id or exact voice name. Empty means unassigned."},
            "model_id": {"type": "string", "description": "Model id or alias used when speaker_mode is 'none' or 'voice_caption'."},
            "voice_caption": {"type": "string", "description": "Voice description used when speaker_mode is 'voice_caption'."},
            "style_caption": {"type": "string", "description": format!("Per-card Style Caption (Style layer: how the text is spoken — emotion, attitude, pace, volume, intonation, articulation; empty uses the voice style). Works with any voice source. Official examples: {}", style_example_list())},
            "continuation": {"type": "boolean", "description": "Continue from the previous card's rendered audio."},
            "speed": {"type": "number", "minimum": 0.75, "maximum": 1.5, "description": "Speech speed (default 1.0)."},
            "silence": {"type": "number", "minimum": 0.0, "maximum": 10.0, "description": "Trailing silence seconds (default 0.0)."},
            "effects": effects_schema(),
            "filename": {"type": "string", "description": "Reserved filename field."}
        },
        "required": ["text"],
        "additionalProperties": false
    })
}

/// `"<whisper> <emphasis> ..."` list of the scoped tags (official order, `store::SCOPED_TAGS`).
fn scoped_tag_list() -> String {
    store::SCOPED_TAGS
        .iter()
        .map(|t| format!("<{t}>"))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Official Style caption examples for MCP instructions (Japanese and English from Irodori-TTS official docs: `docs/inference.md`, `skills/irodori-tts/` etc.; GUI dropdowns filter by UI language).
fn style_example_list() -> String {
    let mut parts: Vec<&str> = Vec::new();
    parts.extend(store::STYLE_CAPTION_EXAMPLES_JA.iter());
    parts.extend(store::STYLE_CAPTION_EXAMPLES_EN.iter());
    parts.join(" / ")
}

/// English warnings for malformed scoped tags in `text` (the MCP counterpart of the GUI tag check).
fn tag_issue_messages(text: &str) -> Vec<String> {
    store::tag_issues(text)
        .into_iter()
        .map(|issue| match issue {
            store::TagIssue::UnknownScoped(tok) => format!(
                "Unsupported tag {tok}. Scoped tags are the 7 kinds {}.",
                scoped_tag_list()
            ),
            store::TagIssue::Unclosed(name) => format!(
                "<{name}> is not closed (by the official specification, an opening tag without its closing tag applies to the rest of the text)."
            ),
            store::TagIssue::UnexpectedClose(name) => {
                format!("</{name}> has no matching opening tag <{name}>.")
            }
            store::TagIssue::MismatchedClose { open, found } => {
                format!("<{open}> contains a closing </{found}> (nest tags correctly).")
            }
        })
        .collect()
}

/// `tag_issues` entries for cards with malformed scoped tags (empty array when clean).
fn card_tag_issues(project: &store::Project) -> Vec<Value> {
    let mut out = Vec::new();
    for (i, card) in project.cards.iter().enumerate() {
        let issues = tag_issue_messages(&card.text);
        if !issues.is_empty() {
            out.push(json!({
                "ordinal": i + 1,
                "card_id": card.id,
                "issues": issues
            }));
        }
    }
    out
}

fn tool_definitions() -> Vec<Value> {
    vec![
        tool_def(
            "get_status",
            "Inspect Irodori-Rust status: server/workspace info, speech.cpp engine version, devices, loaded model in the MCP process, settings, and counts of voices, models, scripts and dictionary entries.",
            empty_schema(),
            true,
            false,
        ),
        tool_def(
            "list_devices",
            "List speech.cpp execution devices (discrete GPU, integrated GPU, CPU) with memory info and the device chosen by auto mode.",
            empty_schema(),
            true,
            false,
        ),
        tool_def(
            "list_models",
            "List the 9 curated Irodori-TTS v5 models with metadata (steps, size, voice-design/CFG support): standard v5 in F16 (non-quantized full-size, max precision), Q8_0 and Q5_K, plus v5-MF, PDD-4 and PDD-2 each in F16 and Q8_0. Also reports download status/paths and catalog errors such as a missing speech.exe.",
            empty_schema(),
            true,
            false,
        ),
        tool_def(
            "download_model",
            "Download a model GGUF (Range resume, SHA-256 verification, progress not streamed). Accepts a model id or a common alias (v5, v5-mf, pdd-4, pdd-2, ...). Returns when the file is ready; may take a long time for a 1.2-2.9 GB file (F16 models are ~2.73-2.85 GB).",
            schema(
                json!({"model": {"type": "string", "description": "Model id or alias, e.g. irodori-tts-v5:f16, irodori-tts-v5:q5_k, f16, pdd-4, v5-mf."}}),
                &["model"],
            ),
            false,
            false,
        ),
        tool_def(
            "delete_model",
            "Delete a downloaded model file (and any .partial file) from the models folder. Returns removed=false when the model was not present.",
            schema(
                json!({"model": {"type": "string", "description": "Model id or alias."}}),
                &["model"],
            ),
            false,
            true,
        ),
        tool_def(
            "list_voices",
            "List registered voices with id, name, model, style, reference audio path, avatar, revisions and whether the audio file exists.",
            empty_schema(),
            true,
            false,
        ),
        tool_def(
            "register_voice",
            "Register a new voice by cloning one or more local audio/video files (WAV or any FFmpeg-readable format, no upper duration limit unless max_ref_seconds is set). With extract_voice=true it runs a dedicated vocal-separation circuit (separate process from the TTS engine; downloads a ~316 MB ONNX model + ONNX Runtime on first use) that removes music/BGM and registers the isolated vocals WAV. When extract_voice is omitted, video files default to true and audio files to false. Use the audio_path of a design_voice candidate to register a designed voice.",
            schema(
                json!({
                    "name": {"type": "string", "description": "Voice name (1-80 characters)."},
                    "audio_path": {"type": "string", "description": "Reference audio or video file path (relative to the workspace root or absolute). Provide audio_path, audio_paths, or ref_embed."},
                    "audio_paths": {"type": "array", "minItems": 1, "items": {"type": "string"}, "description": "Multiple reference audio/video/.gguf paths concatenated in order via speech.exe voice (CPU)."},
                    "ref_embed": {"type": "string", "description": "Speaker Inversion embedding (.speaker.safetensors) path converted to a reusable .gguf voice file on CPU."},
                    "ref_normalize_db": {"type": ["number", "string"], "description": "Target loudness in LUFS when compiling a .gguf voice file (default: model -16 LUFS), or 'none' to keep original loudness."},
                    "ref_keep_loudness": {"type": "boolean", "description": "Keep original reference loudness instead of normalizing to -16 LUFS."},
                    "max_ref_seconds": {"type": "number", "description": "Optional maximum reference audio duration in seconds (<= 0 disables cap)."},
                    "model": {"type": "string", "description": "Model id, alias, or local .gguf path (default irodori-tts-v5:q5_k)."},
                    "checkpoint": {"type": "string", "description": "Optional local .gguf checkpoint path (overrides model)."},
                    "style_caption": {"type": "string", "description": "Optional Style Caption (Style layer: how the voice speaks; up to 2000 characters)."},
                    "extract_voice": {"type": "boolean", "description": "Run vocal separation to remove music/BGM before saving the reference WAV. Default: true for video files, false for audio files."}
                }),
                &["name"],
            ),
            false,
            false,
        ),
        tool_def(
            "update_voice",
            "Update a registered voice's name, model and/or Style Caption. Identify the voice by id or exact name. Bumps the revision (and sample revision when model or style changes).",
            schema(
                json!({
                    "voice": {"type": "string", "description": "Voice id or exact voice name."},
                    "name": {"type": "string", "description": "New name (1-80 characters)."},
                    "model": {"type": "string", "description": "New model id, alias, or local .gguf path."},
                    "style_caption": {"type": "string", "description": "New Style Caption (Style layer; empty clears it; up to 2000 characters)."}
                }),
                &["voice"],
            ),
            false,
            false,
        ),
        tool_def(
            "replace_voice_audio",
            "Replace a registered voice's reference audio with another local audio or video file (no upper duration limit). With extract_voice=true (default for video files; false for audio files) it runs vocal separation to remove music/BGM in a dedicated process and saves the isolated vocals WAV. Bumps the revision and sample revision.",
            schema(
                json!({
                    "voice": {"type": "string", "description": "Voice id or exact voice name."},
                    "audio_path": {"type": "string", "description": "Replacement audio or video file path (relative to the workspace root or absolute)."},
                    "extract_voice": {"type": "boolean", "description": "Run vocal separation to remove music/BGM before saving the reference WAV. Default: true for video files, false for audio files."}
                }),
                &["voice", "audio_path"],
            ),
            false,
            false,
        ),
        tool_def(
            "delete_voice",
            "Delete a registered voice from voices/index.json. Reference audio and avatar files remain under voices/<id>/ (same as the GUI).",
            schema(
                json!({"voice": {"type": "string", "description": "Voice id or exact voice name."}}),
                &["voice"],
            ),
            false,
            true,
        ),
        tool_def(
            "design_voice",
            "Generate voice-design candidate audio from a Voice Caption (text-to-voice; no reference audio). Saves candidate WAVs under outputs/internal/<run_id>/voice_XX.wav and returns their paths; register a chosen candidate with register_voice. Not supported by v5-MF.",
            schema(
                json!({
                    "voice_caption": {"type": "string", "description": "Voice caption (Voice layer: who speaks — age, gender, pitch, resonance, texture), e.g. a calm low male voice."},
                    "style_caption": {"type": "string", "description": "Optional Style Caption for the sample (Style layer)."},
                    "model": {"type": "string", "description": "Voice-design-capable model id, alias, or local .gguf path (default irodori-tts-v5:q5_k; pdd-4/pdd-2 also work)."},
                    "checkpoint": {"type": "string", "description": "Optional local .gguf checkpoint path (overrides model)."},
                    "candidates": {"type": "integer", "minimum": 1, "maximum": 8, "description": "Number of candidates (default 1)."},
                    "generation": generation_schema()
                }),
                &["voice_caption"],
            ),
            false,
            false,
        ),
        tool_def(
            "synthesize",
            "Synthesize one line of speech to a 24-bit mono WAV or MP3 (FFmpeg libmp3lame). Supports a registered voice or reference audio, voice design (voice_caption), Style Caption, continuation, device/decoder selection, generation settings, voice effects (volume, pitch, intonation, pauses, emotions), speed and trailing silence. Inline tags are supported (English, lower case: free-form [...] delivery or event tags and exactly seven scoped tags <whisper> <emphasis> <soft> <fast> <slow> <stress> <forceful> that apply up to their closing tag). Missing models are downloaded automatically. Text that exceeds the model's token limit or single-pass duration limit is split only as much as needed, synthesized one chunk after another in order, and joined directly without added silence; text within model limits is never split, and requests with manual seconds set are never auto-split (generated in one pass). Returns the output path, raw path, format, duration, seed, device, model, chunks_synthesized (1 when not split) and tag_issues (warnings for scoped-tag problems; warnings only).",
            schema(
                json!({
                    "text": {"type": "string", "minLength": 1, "maxLength": 100000, "description": format!("Text to speak. Inline tags are written in English, lower case, and are not read aloud: free-form [...] delivery tags (how the following words are spoken, e.g. [calm, measured narration], [shy, breathy]) or event tags (a sound at that point, e.g. [soft inhalation], [pause], [sharp gasp]); scoped tags ({}) enclose the text they affect and nest; an unclosed opening tag applies to the rest of the text. Scoped-tag problems are listed in tag_issues (warnings only).", scoped_tag_list())},
                    "model": {"type": "string", "description": "Model id, alias, or local .gguf path. Default: the voice's model when voice is given, otherwise irodori-tts-v5:q5_k."},
                    "checkpoint": {"type": "string", "description": "Optional local .gguf checkpoint path (overrides model)."},
                    "voice": {"type": "string", "description": "Registered voice id or exact name. Uses its reference audio, model (unless model is given) and Style Caption (unless style_caption is given)."},
                    "reference_audio": {"type": "string", "description": "Reference audio or video file path (non-WAV is converted to WAV automatically; relative to workspace root or absolute). Cannot be combined with voice_caption. With extract_voice=true (default for video reference_audio) vocals are separated from music/BGM before cloning."},
                    "reference_audios": {"type": "array", "minItems": 1, "items": {"type": "string"}, "description": "Multiple reference audio/video/.gguf paths concatenated in order via speech.exe voice on CPU."},
                    "ref_embed": {"type": "string", "description": "Speaker Inversion embedding (.speaker.safetensors) path."},
                    "ref_normalize_db": {"type": ["number", "string"], "description": "Target loudness in LUFS for reference voice compilation, or 'none' to keep original loudness."},
                    "ref_keep_loudness": {"type": "boolean", "description": "Keep original reference loudness instead of normalizing to -16 LUFS."},
                    "max_ref_seconds": {"type": "number", "description": "Maximum reference audio duration in seconds (<= 0 disables cap)."},
                    "extract_voice": {"type": "boolean", "description": "When reference_audio is used (and voice is not given), run the dedicated vocal-separation circuit to remove music/BGM before cloning. Default: true if reference_audio is a video file, otherwise false."},
                    "voice_caption": {"type": "string", "description": "Voice caption (Voice layer: who speaks — age, gender, pitch, resonance, texture; no reference audio; unsupported by v5-MF)."},
                    "style_caption": {"type": "string", "description": format!("Style Caption (Style layer: how the text is spoken — emotion, attitude, pace, volume, intonation, articulation). Works with any voice source. Official examples: {}", style_example_list())},
                    "continuation_wav": {"type": "string", "description": "Previous audio WAV for continuation synthesis (requires original_text)."},
                    "original_text": {"type": "string", "description": "Original text spoken in continuation_wav."},
                    "device": {"type": "string", "description": "auto / gpu / cpu / device name. Default: settings.device."},
                    "codec_decoder": {"type": "string", "enum": ["original", "w768-48k", "w384-48k"], "description": "Lightweight decoder for PDD models. Default: settings.codec_decoder."},
                    "generation": generation_schema(),
                    "steps": {"type": "integer", "minimum": 1, "maximum": 120, "description": "Override generation.steps."},
                    "seed": {"type": "integer", "minimum": 0, "maximum": MAX_SEED, "description": "Override generation.seed."},
                    "num_candidates": {"type": "integer", "minimum": 1, "maximum": 32, "description": "Number of candidates to generate (seed + 100000 * i)."},
                    "chunk_pause_seconds": {"type": "number", "minimum": 0.0, "maximum": 2.0, "description": "Silence inserted between chunks when long text is split (0.0 direct join, 0.3 official)."},
                    "seconds": {"type": "number", "minimum": 0.5, "maximum": 60.0, "description": "Override generation.seconds."},
                    "max_seconds": {"type": "number", "minimum": 0.5, "maximum": 60.0, "description": "Override generation.max_seconds (disables auto-splitting)."},
                    "split_long_text": {"type": "boolean", "description": "Override generation.split_long_text (default true)."},
                    "max_text_len": {"type": "integer", "minimum": 1, "maximum": 4096, "description": "Override generation.max_text_len."},
                    "max_voice_len": {"type": "integer", "minimum": 1, "maximum": 4096, "description": "Override generation.max_voice_len."},
                    "max_style_len": {"type": "integer", "minimum": 1, "maximum": 4096, "description": "Override generation.max_style_len."},
                    "duration_scale": {"type": "number", "minimum": 0.5, "maximum": 2.0, "description": "Override generation.duration_scale."},
                    "speed": {"type": "number", "minimum": 0.75, "maximum": 1.5, "description": "Speech speed (FFmpeg atempo). Default 1.0."},
                    "silence": {"type": "number", "minimum": 0.0, "maximum": 10.0, "description": "Trailing silence in seconds. Default 0.0."},
                    "effects": effects_schema(),
                    "apply_dictionary": {"type": "boolean", "description": "Apply config/reading_dictionary.json to text (and original_text) before synthesis. Default false."},
                    "out": {"type": "string", "description": "Output path (relative to workspace root or absolute; format extension appended when omitted). Default: a unique file under outputs/exports/."},
                    "format": {"type": "string", "enum": ["wav", "mp3"], "description": "Output format: wav or mp3. Default: settings.output_format (or inferred from .mp3/.wav extension of out)."},
                    "mp3_mode": {"type": "string", "enum": ["vbr", "cbr", "abr"], "description": "MP3 bitrate mode (default: settings.mp3_mode, initially 'vbr')."},
                    "mp3_bitrate_kbps": {"type": "integer", "minimum": 8, "maximum": 320, "description": "CBR bitrate or ABR target bitrate in kbps (default: settings.mp3_bitrate_kbps, initially 192)."},
                    "mp3_vbr_quality": {"type": "integer", "minimum": 0, "maximum": 9, "description": "VBR quality 0 (highest) to 9 (smallest), libmp3lame -qscale:a (default: settings.mp3_vbr_quality, initially 0)."},
                    "mp3_sample_rate": {"type": "integer", "enum": [0, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000], "description": "MP3 sample rate in Hz; 0 keeps source rate (default: settings.mp3_sample_rate, initially 0)."},
                    "mp3_channels": {"type": "integer", "enum": [1, 2], "description": "MP3 channels: 1 mono or 2 stereo (default: settings.mp3_channels, initially 1)."},
                    "mp3_bit_reservoir": {"type": "boolean", "description": "Enable MP3 bit reservoir (default: settings.mp3_bit_reservoir, initially true)."},
                    "mp3_joint_stereo": {"type": "boolean", "description": "Enable joint stereo when mp3_channels=2 (default: settings.mp3_joint_stereo, initially true)."}
                }),
                &["text"],
            ),
            false,
            false,
        ),
        tool_def(
            "list_scripts",
            "List saved scripts in projects/ with id, name, revision, card counts, dictionary flag and modified time (newest first).",
            empty_schema(),
            true,
            false,
        ),
        tool_def(
            "get_script",
            "Read one saved script by its 32-character script_id (cards, generation settings, results and statuses). Also includes tag_issues warnings for malformed scoped tags in card texts.",
            schema(
                json!({"script_id": {"type": "string", "description": "Script id from list_scripts."}}),
                &["script_id"],
            ),
            true,
            false,
        ),
        tool_def(
            "create_script",
            "Create and save a new script (project JSON). Cards can be supplied with text (inline tags allowed), voice (id or name), style_caption (Style layer), continuation, speed, silence and effects. Returns the saved script and tag_issues warnings for malformed scoped tags.",
            schema(
                json!({
                    "name": {"type": "string", "description": "Script name (default: Untitled script in the UI language)."},
                    "cards": {"type": "array", "minItems": 1, "maxItems": 1000, "items": card_schema(), "description": "Cards in order (1-1000). Omit to create one empty card."},
                    "generation": generation_schema(),
                    "dictionary_enabled": {"type": "boolean", "description": "Apply the reading dictionary during generation (default true)."}
                }),
                &[],
            ),
            false,
            false,
        ),
        tool_def(
            "update_script",
            "Update a saved script: rename it, toggle the dictionary, change generation settings, replace the card list, or select a card. At least one field is required. Returns the saved script and tag_issues warnings for malformed scoped tags.",
            schema(
                json!({
                    "script_id": {"type": "string", "description": "Script id from list_scripts."},
                    "name": {"type": "string", "description": "New script name."},
                    "cards": {"type": "array", "minItems": 1, "maxItems": 1000, "items": card_schema(), "description": "Replacement card list (replaces all existing cards and their results)."},
                    "generation": generation_schema(),
                    "dictionary_enabled": {"type": "boolean"},
                    "selected": {"type": "string", "description": "Card id to select."}
                }),
                &["script_id"],
            ),
            false,
            false,
        ),
        tool_def(
            "delete_script",
            "Delete a saved script JSON file by script_id. This cannot be undone.",
            schema(
                json!({"script_id": {"type": "string", "description": "Script id from list_scripts."}}),
                &["script_id"],
            ),
            false,
            true,
        ),
        tool_def(
            "synthesize_script",
            "Render a saved script's cards sequentially like the GUI (dictionary, per-card voice/style/effects, speed, trailing silence, continuation, auto-export with the configured filename pattern). Updates each card's result/status and saves the script unless save_results=false. Pass generation for a one-off override of generation settings without changing the script's saved defaults. Each card uses its voice's model; use synthesize or update_voice to use a different model. Each generated item includes tag_issues warnings for malformed scoped tags.",
            schema(
                json!({
                    "script_id": {"type": "string", "description": "Script id from list_scripts."},
                    "ordinals": {"type": "array", "items": {"type": "integer", "minimum": 1}, "description": "Optional 1-based card numbers to render. Default: all non-empty cards."},
                    "generation": generation_schema(),
                    "save_results": {"type": "boolean", "description": "Store results/statuses back into the script JSON (default true)."},
                    "auto_export": {"type": "boolean", "description": "Override settings.auto_export for this run."},
                    "device": {"type": "string", "description": "Override settings.device for this run."},
                    "codec_decoder": {"type": "string", "enum": ["original", "w768-48k", "w384-48k"], "description": "Override settings.codec_decoder for this run."},
                    "output_format": {"type": "string", "enum": ["wav", "mp3"], "description": "One-off override of auto-export output format ('wav' or 'mp3'; saved settings.output_format is not modified)."}
                }),
                &["script_id"],
            ),
            false,
            false,
        ),
        tool_def(
            "export_bundle",
            "Combine all rendered cards of a script into one WAV, one MP3 (libmp3lame with quality settings) or a ZIP (one WAV per card plus sidecar TXT when enabled). Requires every non-empty card to be rendered with inputs matching its signature. Use gap_seconds to add a pause between lines (supported for WAV and MP3, not ZIP).",
            schema(
                json!({
                    "script_id": {"type": "string", "description": "Script id from list_scripts."},
                    "format": {"type": "string", "enum": ["wav", "mp3", "zip"], "description": "Bundle format: wav, mp3 or zip (default wav)."},
                    "gap_seconds": {"type": "number", "minimum": 0.0, "maximum": 10.0, "description": "Silence inserted between lines in WAV and MP3 bundles (default: settings bundle_gap_seconds, initially 0.0). Not supported for ZIP."},
                    "out": {"type": "string", "description": "Output path (relative to workspace root or absolute; .wav/.mp3/.zip appended when omitted). Default: settings export folder."},
                    "mp3_mode": {"type": "string", "enum": ["vbr", "cbr", "abr"], "description": "MP3 bitrate mode (default: settings.mp3_mode, initially 'vbr')."},
                    "mp3_bitrate_kbps": {"type": "integer", "minimum": 8, "maximum": 320, "description": "CBR bitrate or ABR target bitrate in kbps (default: settings.mp3_bitrate_kbps, initially 192)."},
                    "mp3_vbr_quality": {"type": "integer", "minimum": 0, "maximum": 9, "description": "VBR quality 0 (highest) to 9 (smallest), libmp3lame -qscale:a (default: settings.mp3_vbr_quality, initially 0)."},
                    "mp3_sample_rate": {"type": "integer", "enum": [0, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000], "description": "MP3 sample rate in Hz; 0 keeps source rate (default: settings.mp3_sample_rate, initially 0)."},
                    "mp3_channels": {"type": "integer", "enum": [1, 2], "description": "MP3 channels: 1 mono or 2 stereo (default: settings.mp3_channels, initially 1)."},
                    "mp3_bit_reservoir": {"type": "boolean", "description": "Enable MP3 bit reservoir (default: settings.mp3_bit_reservoir, initially true)."},
                    "mp3_joint_stereo": {"type": "boolean", "description": "Enable joint stereo when mp3_channels=2 (default: settings.mp3_joint_stereo, initially true)."}
                }),
                &["script_id"],
            ),
            false,
            false,
        ),
        tool_def(
            "list_dictionary",
            "Read the reading dictionary (config/reading_dictionary.json) as word-to-reading entries.",
            empty_schema(),
            true,
            false,
        ),
        tool_def(
            "set_dictionary_entry",
            "Add or update one reading-dictionary entry (single line; word up to 100 characters, reading up to 200 characters).",
            schema(
                json!({
                    "word": {"type": "string", "minLength": 1, "maxLength": 100},
                    "reading": {"type": "string", "minLength": 1, "maxLength": 200}
                }),
                &["word", "reading"],
            ),
            false,
            false,
        ),
        tool_def(
            "delete_dictionary_entry",
            "Delete one reading-dictionary entry by its word. Returns an error when the word is not registered.",
            schema(
                json!({"word": {"type": "string", "minLength": 1}}),
                &["word"],
            ),
            false,
            true,
        ),
        tool_def(
            "get_settings",
            "Read the current application settings from config/settings.json (device, codec_decoder, theme, language, ui_scale, auto_export, output format (wav/mp3), MP3 quality settings, output folder, filename pattern, text sidecar, HTTP API, ...).",
            empty_schema(),
            true,
            false,
        ),
        tool_def(
            "update_settings",
            "Update application settings in config/settings.json (validated). Only the supplied fields change. Takes effect for the next tool calls and the next GUI launch.",
            schema(
                json!({
                    "device": {"type": "string", "description": "auto / gpu / cpu / device name."},
                    "codec_decoder": {"type": "string", "enum": ["original", "w768-48k", "w384-48k"]},
                    "theme": {"type": "string", "enum": ["light", "dark", "system"]},
                    "language": {"type": "string", "enum": ["Japanese", "English", "ChineseSimp", "ChineseTrad", "French", "Spanish"]},
                    "ui_scale": {"type": "number", "minimum": 0.8, "maximum": 1.6},
                    "bundle_gap_seconds": {"type": "number", "minimum": 0.0, "maximum": 5.0, "description": "Default silence (seconds) between lines for bundle WAV export (GUI and MCP when gap_seconds is omitted)."},
                    "chunk_pause_seconds": {"type": "number", "minimum": 0.0, "maximum": 2.0, "description": "Default silence (seconds) inserted between long-text split chunks (0.0 direct join, 0.3 official)."},
                    "auto_export": {"type": "boolean"},
                    "custom_output": {"type": "boolean"},
                    "output_dir": {"type": "string", "description": "Absolute output folder when custom_output is true."},
                    "custom_pattern": {"type": "boolean"},
                    "pattern": {"type": "string", "description": "Filename pattern using $連番$ / $話者名$ / $テキスト$ / $日付$."},
                    "txt": {"type": "boolean"},
                    "http_api_enabled": {"type": "boolean"},
                    "http_api_port": {"type": "integer", "minimum": 1024, "maximum": 65535},
                    "output_format": {"type": "string", "enum": ["wav", "mp3"], "description": "Default output format for auto-export and synthesize (default 'wav')."},
                    "mp3_mode": {"type": "string", "enum": ["vbr", "cbr", "abr"], "description": "MP3 bitrate mode (default 'vbr')."},
                    "mp3_bitrate_kbps": {"type": "integer", "minimum": 8, "maximum": 320, "description": "CBR bitrate or ABR target bitrate in kbps (default 192)."},
                    "mp3_vbr_quality": {"type": "integer", "minimum": 0, "maximum": 9, "description": "VBR quality 0 (highest) to 9 (smallest) (default 0)."},
                    "mp3_sample_rate": {"type": "integer", "enum": [0, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000], "description": "MP3 sample rate in Hz (0 = keep source rate, default 0)."},
                    "mp3_channels": {"type": "integer", "enum": [1, 2], "description": "MP3 channels: 1 mono, 2 stereo (default 1)."},
                    "mp3_bit_reservoir": {"type": "boolean", "description": "Enable MP3 bit reservoir (default true)."},
                    "mp3_joint_stereo": {"type": "boolean", "description": "Enable MP3 joint stereo for stereo output (default true)."}
                }),
                &[],
            ),
            false,
            false,
        ),
        tool_def(
            "unload_model",
            "Release any model kept in memory by the MCP server process. The model reloads automatically on the next synthesis.",
            empty_schema(),
            false,
            true,
        ),
    ]
}

fn is_known_tool(name: &str) -> bool {
    tool_definitions()
        .iter()
        .any(|d| d.get("name").and_then(|v| v.as_str()) == Some(name))
}

// ---------------------------------------------------------------------------
// Argument validation (against the JSON Schema returned by tools/list)
// ---------------------------------------------------------------------------

fn validate_tool_arguments(name: &str, args: &Value) -> Result<(), String> {
    let defs = tool_definitions();
    let def = defs
        .iter()
        .find(|d| d.get("name").and_then(|v| v.as_str()) == Some(name))
        .ok_or_else(|| format!("Unknown tool: {name}"))?;
    let schema = def
        .get("inputSchema")
        .ok_or_else(|| "Tool schema is missing".to_string())?;
    if !args.is_object() {
        return Err("Tool arguments must be a JSON object".to_string());
    }
    validate_value(schema, args, "")
}

fn full_path(path: &str, key: &str) -> String {
    if path.is_empty() {
        key.to_string()
    } else {
        format!("{path}.{key}")
    }
}

fn validate_value(schema: &Value, value: &Value, path: &str) -> Result<(), String> {
    if let Some(allowed) = schema.get("enum").and_then(|v| v.as_array()) {
        if !allowed.iter().any(|a| a == value) {
            return Err(format!("Argument `{path}` is not an allowed value"));
        }
    }
    let Some(expected) = schema.get("type").and_then(|v| v.as_str()) else {
        return Ok(());
    };
    match expected {
        "object" => {
            let obj = value
                .as_object()
                .ok_or_else(|| format!("Argument `{path}` must be of type object"))?;
            if let Some(required) = schema.get("required").and_then(|v| v.as_array()) {
                for key in required.iter().filter_map(|v| v.as_str()) {
                    if !obj.contains_key(key) {
                        return Err(format!(
                            "Missing required argument: {}",
                            full_path(path, key)
                        ));
                    }
                }
            }
            let props = schema.get("properties").and_then(|v| v.as_object());
            let deny_unknown = schema
                .get("additionalProperties")
                .and_then(|v| v.as_bool())
                == Some(false);
            for (key, val) in obj {
                let child_path = full_path(path, key);
                match props.and_then(|p| p.get(key)) {
                    Some(prop) => validate_value(prop, val, &child_path)?,
                    None if deny_unknown => {
                        if path.is_empty() {
                            return Err(format!("Unknown argument: {key}"));
                        }
                        return Err(format!("Unknown property: {child_path}"));
                    }
                    None => {}
                }
            }
            Ok(())
        }
        "array" => {
            let arr = value
                .as_array()
                .ok_or_else(|| format!("Argument `{path}` must be of type array"))?;
            if let Some(min) = schema.get("minItems").and_then(|v| v.as_u64()) {
                if (arr.len() as u64) < min {
                    return Err(format!("Argument `{path}` must have at least {min} items"));
                }
            }
            if let Some(max) = schema.get("maxItems").and_then(|v| v.as_u64()) {
                if (arr.len() as u64) > max {
                    return Err(format!("Argument `{path}` must have at most {max} items"));
                }
            }
            if let Some(items) = schema.get("items") {
                for (i, item) in arr.iter().enumerate() {
                    validate_value(items, item, &format!("{path}[{i}]"))?;
                }
            }
            Ok(())
        }
        "string" => {
            let s = value
                .as_str()
                .ok_or_else(|| format!("Argument `{path}` must be of type string"))?;
            let len = s.chars().count() as u64;
            if let Some(min) = schema.get("minLength").and_then(|v| v.as_u64()) {
                if len < min {
                    return Err(format!("Argument `{path}` must be at least {min} characters"));
                }
            }
            if let Some(max) = schema.get("maxLength").and_then(|v| v.as_u64()) {
                if len > max {
                    return Err(format!("Argument `{path}` must be at most {max} characters"));
                }
            }
            Ok(())
        }
        "boolean" => {
            if value.is_boolean() {
                Ok(())
            } else {
                Err(format!("Argument `{path}` must be of type boolean"))
            }
        }
        "integer" => {
            let is_integer = value.is_i64()
                || value.is_u64()
                || value
                    .as_f64()
                    .map(|f| f.is_finite() && f.fract() == 0.0)
                    .unwrap_or(false);
            if !is_integer {
                return Err(format!("Argument `{path}` must be of type integer"));
            }
            check_numeric_bounds(schema, value, path)
        }
        "number" => {
            if !value.is_number() {
                return Err(format!("Argument `{path}` must be of type number"));
            }
            check_numeric_bounds(schema, value, path)
        }
        _ => Ok(()),
    }
}

fn check_numeric_bounds(schema: &Value, value: &Value, path: &str) -> Result<(), String> {
    let Some(n) = value.as_f64() else {
        return Ok(());
    };
    if let Some(min) = schema.get("minimum").and_then(|v| v.as_f64()) {
        if n < min {
            return Err(format!("Argument `{path}` must be >= {min}"));
        }
    }
    if let Some(max) = schema.get("maximum").and_then(|v| v.as_f64()) {
        if n > max {
            return Err(format!("Argument `{path}` must be <= {max}"));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

fn req_str<'a>(args: &'a Value, key: &str) -> Result<&'a str, String> {
    args.get(key)
        .and_then(|v| v.as_str())
        .ok_or_else(|| format!("Missing required string argument: {key}"))
}

fn opt_str<'a>(args: &'a Value, key: &str) -> Option<&'a str> {
    args.get(key)
        .and_then(|v| v.as_str())
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
}

fn resolve_path(root: &Path, raw: &str) -> PathBuf {
    let p = Path::new(raw);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        root.join(p)
    }
}

fn path_fields(value: &mut Value, root: &Path, path: &Path) {
    if let Ok(rel) = path.strip_prefix(root) {
        value["relative_path"] = json!(rel.to_string_lossy().replace('\\', "/"));
    }
}

fn map_model_alias(raw: &str) -> String {
    models::map_model_alias(raw)
}

fn mp3_options_from_args(settings: &Settings, args: &Value) -> Result<audio::Mp3Options, String> {
    let mut o = audio::Mp3Options::from_settings(settings);
    if let Some(v) = opt_str(args, "mp3_mode") {
        o.mode = v.trim().to_ascii_lowercase();
    }
    if let Some(v) = args.get("mp3_bitrate_kbps").filter(|v| !v.is_null()) {
        o.bitrate_kbps = v.as_u64().and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| "mp3_bitrate_kbps must be a positive integer.".to_string())?;
    }
    if let Some(v) = args.get("mp3_vbr_quality").filter(|v| !v.is_null()) {
        o.vbr_quality = v.as_u64().and_then(|n| u8::try_from(n).ok())
            .ok_or_else(|| "mp3_vbr_quality must be an integer between 0 and 9.".to_string())?;
    }
    if let Some(v) = args.get("mp3_sample_rate").filter(|v| !v.is_null()) {
        o.sample_rate = v.as_u64().and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| "mp3_sample_rate must be a non-negative integer (Hz).".to_string())?;
    }
    if let Some(v) = args.get("mp3_channels").filter(|v| !v.is_null()) {
        o.channels = v.as_u64().and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| "mp3_channels must be 1 or 2.".to_string())?;
    }
    if let Some(v) = args.get("mp3_bit_reservoir").and_then(|v| v.as_bool()) {
        o.bit_reservoir = v;
    }
    if let Some(v) = args.get("mp3_joint_stereo").and_then(|v| v.as_bool()) {
        o.joint_stereo = v;
    }
    o.validate()?;
    Ok(o)
}

fn ensure_extension(path: PathBuf, ext: &str) -> PathBuf {
    if path.extension().is_none() {
        path.with_extension(ext)
    } else {
        path
    }
}

fn resolve_model(raw: &str) -> Result<&'static models::ModelSpec, String> {
    let id = map_model_alias(raw);
    models::find_model(&id).ok_or_else(|| {
        let ids: Vec<&str> = models::MODELS.iter().map(|m| m.id).collect();
        format!("Unknown model '{}'. Available models: {}", raw.trim(), ids.join(", "))
    })
}

fn resolve_model_any(root: &Path, raw: &str) -> Result<models::ResolvedModel, String> {
    models::resolve_model(root, raw).ok_or_else(|| {
        let ids: Vec<&str> = models::MODELS.iter().map(|m| m.id).collect();
        format!(
            "Unknown model or missing .gguf checkpoint '{}'. Available catalog models: {}",
            raw.trim(),
            ids.join(", ")
        )
    })
}

fn parse_ref_normalize_db(args: &Value) -> Result<(Option<f64>, bool), String> {
    let mut keep = args
        .get("ref_keep_loudness")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let mut db: Option<f64> = None;
    match args.get("ref_normalize_db") {
        None | Some(Value::Null) => {}
        Some(Value::String(s)) => {
            let low = s.trim().to_ascii_lowercase();
            if matches!(low.as_str(), "none" | "null" | "off" | "disable" | "disabled") {
                keep = true;
                db = None;
            } else {
                let parsed = low
                    .parse::<f64>()
                    .map_err(|_| format!("Invalid ref_normalize_db value: {s}"))?;
                if !parsed.is_finite() {
                    return Err("ref_normalize_db must be finite.".to_string());
                }
                db = Some(parsed);
            }
        }
        Some(Value::Number(n)) => {
            let v = n
                .as_f64()
                .ok_or_else(|| "ref_normalize_db must be a finite number.".to_string())?;
            if !v.is_finite() {
                return Err("ref_normalize_db must be finite.".to_string());
            }
            db = Some(v);
        }
        Some(_) => {
            return Err("ref_normalize_db must be a number or 'none'.".to_string());
        }
    }
    if keep {
        db = None;
    }
    Ok((db, keep))
}

fn device_json(d: &Device) -> Value {
    json!({
        "name": d.name,
        "kind": d.kind,
        "description": d.description,
        "total_bytes": d.total_bytes,
        "free_bytes": d.free_bytes
    })
}

fn find_voice<'a>(voices: &'a [Voice], key: &str) -> Result<&'a Voice, String> {
    let key = key.trim();
    if key.is_empty() {
        return Err("Voice key must not be empty.".to_string());
    }
    if let Some(v) = voices.iter().find(|v| v.id == key) {
        return Ok(v);
    }
    let by_name: Vec<&Voice> = voices.iter().filter(|v| v.name == key).collect();
    match by_name.len() {
        1 => Ok(by_name[0]),
        0 => Err(format!(
            "Voice not found: {key}. Use list_voices to inspect registered voices."
        )),
        n => Err(format!(
            "Voice name '{key}' is ambiguous ({n} voices share it). Use the voice id instead."
        )),
    }
}

fn find_voice_index(voices: &[Voice], key: &str) -> Result<usize, String> {
    let key = key.trim();
    if key.is_empty() {
        return Err("Voice key must not be empty.".to_string());
    }
    if let Some(i) = voices.iter().position(|v| v.id == key) {
        return Ok(i);
    }
    let matches: Vec<usize> = voices
        .iter()
        .enumerate()
        .filter(|(_, v)| v.name == key)
        .map(|(i, _)| i)
        .collect();
    match matches.len() {
        1 => Ok(matches[0]),
        0 => Err(format!(
            "Voice not found: {key}. Use list_voices to inspect registered voices."
        )),
        n => Err(format!(
            "Voice name '{key}' is ambiguous ({n} voices share it). Use the voice id instead."
        )),
    }
}

fn voice_json(root: &Path, v: &Voice) -> Value {
    let mut val = serde_json::to_value(v).unwrap_or(Value::Null);
    if let Some(obj) = val.as_object_mut() {
        obj.insert("audio_exists".to_string(), json!(root.join(&v.audio).is_file()));
        obj.insert("style".to_string(), json!(v.style()));
        if !v.preview_audio.is_empty() {
            obj.insert(
                "preview_audio_exists".to_string(),
                json!(root.join(&v.preview_audio).is_file()),
            );
        }
    }
    val
}

fn validate_script_id(script_id: &str) -> Result<String, String> {
    let id = script_id.trim();
    if id.len() == 32 && id.chars().all(|c| c.is_ascii_alphanumeric()) {
        Ok(id.to_string())
    } else {
        Err(format!(
            "Invalid script_id '{id}' (expected a 32-character id from list_scripts)."
        ))
    }
}

fn merge_generation(existing: &Generation, patch: &Value) -> Result<Generation, String> {
    let mut v = serde_json::to_value(existing)
        .map_err(|e| format!("Generation serialization error: {e}"))?;
    let obj = patch
        .as_object()
        .ok_or_else(|| "generation must be an object.".to_string())?;
    let base = v.as_object_mut().expect("Generation serializes to an object");
    for (key, val) in obj {
        base.insert(key.clone(), val.clone());
    }
    parse_generation_value(Some(&v))
}

fn parse_generation_value(base: Option<&Value>) -> Result<Generation, String> {
    let mut g = match base {
        Some(v) if !v.is_null() => {
            serde_json::from_value::<Generation>(v.clone())
                .map_err(|e| format!("Invalid generation settings: {e}"))?
        }
        _ => Generation::default(),
    };
    g.validate()?;
    Ok(g)
}

fn parse_card(value: &Value, voices: &[Voice]) -> Result<Card, String> {
    let obj = value
        .as_object()
        .ok_or_else(|| "Each card must be a JSON object.".to_string())?;
    let mut card = Card::new();
    if let Some(id) = obj.get("id").and_then(|v| v.as_str()) {
        let id = id.trim();
        if !id.is_empty() {
            if id.len() != 32 || !id.chars().all(|c| c.is_ascii_alphanumeric()) {
                return Err(format!(
                    "Invalid card id '{id}' (expected 32 alphanumeric characters)."
                ));
            }
            card.id = id.to_string();
        }
    }
    let text = obj
        .get("text")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "Card field 'text' is required.".to_string())?;
    if text.chars().count() > 100_000 {
        return Err("Card text must be at most 100000 characters.".to_string());
    }
    card.text = text.to_string();
    if let Some(mode) = obj.get("speaker_mode").and_then(|v| v.as_str()) {
        let mode = mode.trim().to_ascii_lowercase();
        if !matches!(mode.as_str(), "voice" | "none" | "voice_caption") {
            return Err("Card speaker_mode must be 'voice', 'none' or 'voice_caption'.".to_string());
        }
        card.speaker_mode = mode;
    }
    if let Some(mid) = obj.get("model_id").and_then(|v| v.as_str()) {
        card.model_id = mid.trim().to_string();
    }
    if let Some(vc) = obj.get("voice_caption").and_then(|v| v.as_str()) {
        if vc.chars().count() > 2000 {
            return Err("Card voice_caption must be at most 2000 characters.".to_string());
        }
        card.voice_caption = vc.to_string();
    }
    if let Some(key) = obj.get("voice_id").and_then(|v| v.as_str()) {
        let key = key.trim();
        if !key.is_empty() {
            let v = find_voice(voices, key).map_err(|e| format!("Card voice: {e}"))?;
            card.voice_id = v.id.clone();
        }
    }
    if let Some(style) = obj.get("style_caption").and_then(|v| v.as_str()) {
        if style.chars().count() > 2000 {
            return Err("Card style_caption must be at most 2000 characters.".to_string());
        }
        card.style_caption = style.to_string();
    }
    if let Some(cont) = obj.get("continuation").and_then(|v| v.as_bool()) {
        card.continuation = cont;
    }
    if let Some(speed) = obj.get("speed").and_then(|v| v.as_f64()) {
        let speed = speed as f32;
        if !speed.is_finite() || !(0.75..=1.5).contains(&speed) {
            return Err("Card speed must be between 0.75 and 1.5.".to_string());
        }
        card.speed = speed;
    }
    if let Some(silence) = obj.get("silence").and_then(|v| v.as_f64()) {
        let silence = silence as f32;
        if !silence.is_finite() || !(0.0..=10.0).contains(&silence) {
            return Err("Card silence must be between 0 and 10 seconds.".to_string());
        }
        card.silence = silence;
    }
    if let Some(fx) = obj.get("effects").filter(|v| !v.is_null()) {
        let effects: VoiceEffects = serde_json::from_value(fx.clone())
            .map_err(|e| format!("Card effects: {e}"))?;
        effects.validate().map_err(|e| format!("Card effects: {e}"))?;
        card.effects = effects;
    }
    if let Some(filename) = obj.get("filename").and_then(|v| v.as_str()) {
        card.filename = filename.to_string();
    }
    Ok(card)
}

fn parse_cards(value: &Value, voices: &[Voice]) -> Result<Vec<Card>, String> {
    let arr = value
        .as_array()
        .ok_or_else(|| "cards must be an array.".to_string())?;
    if arr.is_empty() || arr.len() > 1000 {
        return Err("cards must contain 1-1000 cards.".to_string());
    }
    let mut cards = Vec::with_capacity(arr.len());
    let mut seen: HashSet<String> = HashSet::new();
    for (i, item) in arr.iter().enumerate() {
        let mut card = parse_card(item, voices).map_err(|e| format!("cards[{i}]: {e}"))?;
        if i == 0 {
            card.continuation = false;
        }
        if !seen.insert(card.id.clone()) {
            return Err(format!("cards[{i}]: duplicate card id {}", card.id));
        }
        cards.push(card);
    }
    Ok(cards)
}

fn unique_export_path(dir: &Path, stem: &str, ext: &str) -> PathBuf {
    let _ = fs::create_dir_all(dir);
    let base = format!("{stem}_{}", &store::uid()[..8]);
    let mut path = dir.join(format!("{base}{ext}"));
    let mut n = 1usize;
    while path.exists() {
        path = dir.join(format!("{base}_{n:03}{ext}"));
        n += 1;
    }
    path
}

/// Apply voice effects in the same order as the GUI/CLI: pauses -> intonation -> volume
/// -> pitch (rubberband) -> speed (atempo) -> trailing silence.
fn process_rendered_audio(
    root: &Path,
    raw_path: &Path,
    folder: &Path,
    index: usize,
    fx: &VoiceEffects,
    speed: f32,
    silence: f32,
) -> Result<PathBuf, String> {
    let mut current = raw_path.to_path_buf();
    let pause_active = fx.pause_adjust_active();
    let volume_active = (fx.volume - 1.0).abs() > 1e-4;
    let into_active = (fx.intonation - 1.0).abs() > 0.02;
    if pause_active || volume_active || into_active {
        let (mut samples, sr) = audio::read_wav_mono(&current)?;
        if pause_active {
            samples = audio::adjust_pauses(&samples, sr, fx.short_pause_ms, fx.long_pause_ms);
        }
        if into_active {
            audio::apply_intonation_dynamics(&mut samples, sr, fx.intonation);
        }
        if volume_active {
            audio::apply_volume(&mut samples, fx.volume);
        }
        let p = folder.join(format!("{index:02}_fx.wav"));
        audio::write_wav_pcm24(&p, &samples, sr)?;
        current = p;
    }
    if (fx.pitch - 1.0).abs() > 1e-3 {
        current = audio::change_pitch(root, &current, fx.pitch)?;
    }
    if (speed - 1.0).abs() > 1e-6 {
        current = audio::change_speed(root, &current, speed)?;
    }
    if silence > 0.0 {
        current = audio::add_silence(&current, silence)?;
    }
    Ok(current)
}

fn list_script_summaries(root: &Path) -> Vec<Value> {
    let mut items = Vec::new();
    let dir = root.join("projects");
    if let Ok(rd) = fs::read_dir(&dir) {
        for entry in rd.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            let bytes = match fs::read(&path) {
                Ok(b) => b,
                Err(_) => continue,
            };
            let project: Project = match serde_json::from_slice(&bytes) {
                Ok(p) => p,
                Err(_) => continue,
            };
            let modified = entry
                .metadata()
                .ok()
                .and_then(|m| m.modified().ok())
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let id = if project.id.is_empty() {
                path.file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_string()
            } else {
                project.id.clone()
            };
            let rel = path
                .strip_prefix(root)
                .map(|p| p.to_string_lossy().replace('\\', "/"))
                .unwrap_or_else(|_| path.to_string_lossy().into_owned());
            items.push(json!({
                "id": id,
                "name": project.name,
                "revision": project.revision,
                "card_count": project.cards.len(),
                "non_empty_cards": project.cards.iter().filter(|c| !c.text.trim().is_empty()).count(),
                "dictionary_enabled": project.dictionary_enabled,
                "selected": project.selected,
                "modified_unix": modified,
                "path": path.to_string_lossy(),
                "relative_path": rel
            }));
        }
    }
    items.sort_by(|a, b| b["modified_unix"].as_u64().cmp(&a["modified_unix"].as_u64()));
    items
}

fn arg_i64(args: &Value, key: &str) -> Option<i64> {
    match args.get(key)? {
        Value::Number(n) => n.as_i64().or_else(|| n.as_f64().map(|f| f as i64)),
        _ => None,
    }
}

impl McpServer {
    fn tool_get_status(&mut self) -> Result<Value, String> {
        let root = self.root.clone();
        let settings = Settings::load(&root);
        let voices = store::load_voices(&root);
        let dictionary = store::load_dictionary(&root);
        let (statuses, catalog_error) = models::all_statuses(&root);
        let fetched = statuses.iter().filter(|s| s.fetched).count();
        let scripts = list_script_summaries(&root).len();
        let engine_info = match self.engine() {
            Ok(eng) => {
                let devices: Vec<Value> = eng.devices.iter().map(device_json).collect();
                json!({
                    "speech_cpp_version": eng.library_version,
                    "loaded_model": eng.active_summary(),
                    "devices": devices
                })
            }
            Err(e) => json!({"error": e}),
        };
        Ok(json!({
            "ok": true,
            "server": {"name": SERVER_NAME, "version": env!("CARGO_PKG_VERSION")},
            "workspace_root": root.to_string_lossy(),
            "speech_cpp_version": engine_info.get("speech_cpp_version").cloned().unwrap_or(Value::Null),
            "engine": engine_info,
            "settings": serde_json::to_value(&settings).unwrap_or(Value::Null),
            "counts": {
                "voices": voices.len(),
                "models_total": models::MODELS.len(),
                "models_fetched": fetched,
                "scripts": scripts,
                "dictionary_entries": dictionary.len()
            },
            "catalog_error": catalog_error
        }))
    }

    fn tool_list_devices(&mut self) -> Result<Value, String> {
        let engine = self.engine()?;
        let devices: Vec<Value> = engine.devices.iter().map(device_json).collect();
        let auto_name = engine::resolve_device("auto", &engine.devices);
        let auto_label = engine::device_label(&auto_name, &engine.devices);
        Ok(json!({
            "devices": devices,
            "auto_device": auto_name,
            "auto_label": auto_label
        }))
    }

    fn tool_list_models(&mut self) -> Result<Value, String> {
        let root = self.root.clone();
        let (statuses, catalog_error) = models::all_statuses(&root);
        let items: Vec<Value> = statuses
            .iter()
            .map(|s| {
                let spec = s.spec;
                let mut v = json!({
                    "id": spec.id,
                    "name": spec.name,
                    "group_label": spec.group_label,
                    "quant": spec.quant,
                    "size_label": spec.size_label,
                    "description": spec.description,
                    "steps": spec.steps,
                    "max_seconds": spec.max_seconds,
                    "supports_voice_design": spec.supports_voice_design,
                    "supports_cfg": spec.supports_cfg,
                    "supports_fast_decoder": spec.supports_fast_decoder,
                    "is_external_distill": spec.is_external_distill,
                    "fetched": s.fetched,
                    "partial_bytes": s.partial_bytes,
                    "size_bytes": s.size_bytes,
                    "path": s.path.to_string_lossy()
                });
                if !s.path.as_os_str().is_empty() {
                    path_fields(&mut v, &root, &s.path);
                }
                if let Some(e) = &s.error {
                    v["error"] = json!(e);
                }
                v
            })
            .collect();
        Ok(json!({"models": items, "catalog_error": catalog_error}))
    }

    fn tool_download_model(&mut self, args: &Value) -> Result<Value, String> {
        let root = self.root.clone();
        let spec = resolve_model(req_str(args, "model")?)?;
        let before = models::all_statuses(&root)
            .0
            .iter()
            .find(|s| s.spec.id == spec.id)
            .map(|s| s.fetched)
            .unwrap_or(false);
        let start = Instant::now();
        let cancel = AtomicBool::new(false);
        let mut cb = |_d: u64, _t: u64| {};
        let path = models::download_model(&root, spec, &mut cb, &cancel)?;
        let size = fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        let mut res = json!({
            "ok": true,
            "model": spec.id,
            "downloaded": !before,
            "already_present": before,
            "path": path.to_string_lossy(),
            "size_bytes": size,
            "elapsed_ms": start.elapsed().as_millis() as u64
        });
        path_fields(&mut res, &root, &path);
        Ok(res)
    }

    fn tool_delete_model(&mut self, args: &Value) -> Result<Value, String> {
        let root = self.root.clone();
        let spec = resolve_model(req_str(args, "model")?)?;
        let removed = models::remove_model(&root, spec)?;
        Ok(json!({"ok": true, "model": spec.id, "removed": removed}))
    }

    fn tool_list_voices(&mut self) -> Result<Value, String> {
        let root = self.root.clone();
        let voices = store::load_voices(&root);
        let items: Vec<Value> = voices.iter().map(|v| voice_json(&root, v)).collect();
        Ok(json!({"voices": items, "count": voices.len()}))
    }

    fn tool_register_voice(&mut self, args: &Value) -> Result<Value, String> {
        let root = self.root.clone();
        let name = req_str(args, "name")?.trim().to_string();
        if name.is_empty() || name.chars().count() > 80 {
            return Err("name must be 1-80 characters.".to_string());
        }
        let mut sources: Vec<PathBuf> = Vec::new();
        if let Some(embed_raw) = opt_str(args, "ref_embed") {
            sources.push(resolve_path(&root, embed_raw));
        } else if let Some(arr) = args.get("audio_paths").and_then(|v| v.as_array()) {
            for item in arr {
                if let Some(s) = item.as_str().map(|s| s.trim()).filter(|s| !s.is_empty()) {
                    sources.push(resolve_path(&root, s));
                }
            }
        } else if let Some(audio_raw) = opt_str(args, "audio_path") {
            sources.push(resolve_path(&root, audio_raw));
        }
        if sources.is_empty() {
            return Err("Provide audio_path, audio_paths or ref_embed.".to_string());
        }
        for p in &sources {
            if !p.is_file() {
                return Err(format!("Audio/embedding file not found: {}", p.display()));
            }
        }
        let model_raw = opt_str(args, "checkpoint")
            .or_else(|| opt_str(args, "model"))
            .unwrap_or(models::DEFAULT_MODEL_ID);
        let spec = resolve_model_any(&root, model_raw)?;
        let style = args
            .get("style_caption")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        if style.chars().count() > 2000 {
            return Err("style_caption must be at most 2000 characters.".to_string());
        }
        let (lufs, keep_loudness) = parse_ref_normalize_db(args)?;
        let max_ref_seconds = args.get("max_ref_seconds").and_then(|v| v.as_f64());
        if let Some(cap) = max_ref_seconds {
            if !cap.is_finite() {
                return Err("max_ref_seconds must be finite.".to_string());
            }
        }
        let extract_voice = args
            .get("extract_voice")
            .and_then(|v| v.as_bool())
            .unwrap_or_else(|| {
                sources.len() == 1 && !engine::is_gguf_file(&sources[0]) && !engine::is_speaker_embed_file(&sources[0])
                    && crate::vocal_extract::default_extract_for_source(&sources[0])
            });
        let mut voices = store::load_voices(&root);
        let voice = engine::register_voice_from_sources_with_cap(
            &root,
            &mut voices,
            &name,
            &spec.id,
            style,
            &sources,
            extract_voice,
            lufs,
            keep_loudness,
            max_ref_seconds,
            None,
            None,
        )?;
        Ok(json!({"ok": true, "voice": voice_json(&root, &voice)}))
    }

    fn tool_update_voice(&mut self, args: &Value) -> Result<Value, String> {
        let root = self.root.clone();
        let key = req_str(args, "voice")?;
        let mut voices = store::load_voices(&root);
        let idx = find_voice_index(&voices, key)?;
        let mut touched = false;
        let mut changed_model_or_style = false;
        if let Some(name) = args.get("name").and_then(|v| v.as_str()) {
            let name = name.trim();
            if name.is_empty() || name.chars().count() > 80 {
                return Err("name must be 1-80 characters.".to_string());
            }
            voices[idx].name = name.to_string();
            touched = true;
        }
        if let Some(model) = args.get("model").and_then(|v| v.as_str()) {
            let spec = resolve_model_any(&root, model)?;
            if voices[idx].model != spec.id {
                changed_model_or_style = true;
            }
            voices[idx].model = spec.id;
            touched = true;
        }
        if let Some(style) = args.get("style_caption").and_then(|v| v.as_str()) {
            let style = style.trim();
            if style.chars().count() > 2000 {
                return Err("style_caption must be at most 2000 characters.".to_string());
            }
            if voices[idx].style() != style {
                changed_model_or_style = true;
            }
            voices[idx].style_caption = style.to_string();
            voices[idx].caption = style.to_string();
            touched = true;
        }
        if !touched {
            return Err("Provide at least one of name, model or style_caption.".to_string());
        }
        let rev = voices[idx].revision.wrapping_add(1);
        voices[idx].revision = rev;
        if changed_model_or_style {
            voices[idx].sound_revision = rev;
        }
        store::save_voices(&root, &voices)?;
        Ok(json!({"ok": true, "voice": voice_json(&root, &voices[idx])}))
    }

    fn tool_replace_voice_audio(&mut self, args: &Value) -> Result<Value, String> {
        let root = self.root.clone();
        let key = req_str(args, "voice")?;
        let raw = req_str(args, "audio_path")?.trim();
        if raw.is_empty() {
            return Err("audio_path must not be empty.".to_string());
        }
        let audio_path = resolve_path(&root, raw);
        if !audio_path.is_file() {
            return Err(format!("Audio file not found: {}", audio_path.display()));
        }
        let voices = store::load_voices(&root);
        let idx = find_voice_index(&voices, key)?;
        let id = voices[idx].id.clone();
        let extract_voice = args
            .get("extract_voice")
            .and_then(|v| v.as_bool())
            .unwrap_or_else(|| crate::vocal_extract::default_extract_for_source(&audio_path));
        let (voice, duration) = engine::replace_voice_audio_with(
            &root,
            &id,
            &audio_path,
            extract_voice,
            None,
            None,
            "Reference audio is too short (minimum 0.2 seconds).",
        )?;
        Ok(json!({
            "ok": true,
            "voice": voice_json(&root, &voice),
            "duration_seconds": duration
        }))
    }

    fn tool_delete_voice(&mut self, args: &Value) -> Result<Value, String> {
        let root = self.root.clone();
        let key = req_str(args, "voice")?;
        let mut voices = store::load_voices(&root);
        let idx = find_voice_index(&voices, key)?;
        let removed = voices.remove(idx);
        store::save_voices(&root, &voices)?;
        Ok(json!({
            "ok": true,
            "deleted": {"id": removed.id, "name": removed.name, "model": removed.model},
            "note": "Reference audio and avatar files remain under voices/<id>/."
        }))
    }

    fn tool_design_voice(&mut self, args: &Value) -> Result<Value, String> {
        let root = self.root.clone();
        let settings = Settings::load(&root);
        let spec = resolve_model_any(
            &root,
            opt_str(args, "checkpoint")
                .or_else(|| opt_str(args, "model"))
                .unwrap_or(models::DEFAULT_MODEL_ID),
        )?;
        if !spec.supports_voice_design {
            return Err(format!(
                "Model '{}' does not support voice design (voice_caption). Use a standard v5 or PDD model.",
                spec.id
            ));
        }
        let voice_caption = req_str(args, "voice_caption")?.trim().to_string();
        if voice_caption.is_empty() {
            return Err("voice_caption must not be empty.".to_string());
        }
        let style_caption = args
            .get("style_caption")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        let candidates = args.get("candidates").and_then(|v| v.as_u64()).unwrap_or(1);
        if !(1..=8).contains(&candidates) {
            return Err("candidates must be between 1 and 8.".to_string());
        }
        let candidates = candidates as usize;
        let generation = parse_generation_value(args.get("generation"))?;
        let run_id = store::uid();
        let folder = root.join("outputs/internal").join(&run_id);
        fs::create_dir_all(&folder)
            .map_err(|e| format!("Failed to create output folder: {e}"))?;
        let cancel = Arc::new(AtomicBool::new(false));
        let mut out_items = Vec::new();
        for i in 0..candidates {
            let seed = generation.seed.map(|s| s + (i as i64) * 100_000);
            let job = SynthJob {
                text: REGISTRATION_SAMPLE_TEXT.to_string(),
                model_id: spec.id.to_string(),
                device: settings.device.clone(),
                voice_caption: voice_caption.clone(),
                style_caption: style_caption.clone(),
                reference_wav: None,
                reference_wavs: Vec::new(),
                ref_embed: None,
                ref_normalize_db: None,
                ref_keep_loudness: false,
                max_ref_seconds: generation.max_ref_seconds,
                extract_ref_voice: false,
                continuation_wav: None,
                original_text: None,
                generation: generation.clone(),
                codec_decoder: settings.codec_decoder.clone(),
                seed,
                max_seconds: spec.max_seconds,
                chunk_pause_seconds: 0.0,
            };
            let result = {
                let engine = self.engine()?;
                engine.synthesize(
                    &root,
                    &job,
                    None,
                    "",
                    i as f32 / candidates as f32,
                    1.0 / candidates as f32,
                    cancel.clone(),
                )?
            };
            let path = folder.join(format!("voice_{:02}.wav", i + 1));
            audio::write_wav_pcm24(&path, &result.audio, result.sample_rate)?;
            let rel = path
                .strip_prefix(&root)
                .map(|p| p.to_string_lossy().replace('\\', "/"))
                .unwrap_or_else(|_| path.to_string_lossy().into_owned());
            let duration = result.audio.len() as f64 / result.sample_rate.max(1) as f64;
            out_items.push(json!({
                "index": i + 1,
                "path": path.to_string_lossy(),
                "relative_path": rel,
                "seed": result.seed,
                "sample_rate": result.sample_rate,
                "duration_seconds": duration,
                "device": result.device
            }));
        }
        Ok(json!({
            "ok": true,
            "model": spec.id,
            "voice_caption": voice_caption,
            "style_caption": style_caption,
            "candidates": out_items,
            "hint": "Call register_voice with the chosen candidate's relative_path (or path) as audio_path to register it."
        }))
    }
}

impl McpServer {
    fn tool_synthesize(&mut self, args: &Value) -> Result<Value, String> {
        let root = self.root.clone();
        let settings = Settings::load(&root);
        let raw_text = req_str(args, "text")?.trim().to_string();
        if raw_text.is_empty() {
            return Err("text must not be empty.".to_string());
        }
        if raw_text.chars().count() > 100_000 {
            return Err("text must be at most 100000 characters.".to_string());
        }
        let voices = store::load_voices(&root);

        let mut style_caption = args
            .get("style_caption")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        let explicit_ref_audio: Option<PathBuf> = opt_str(args, "reference_audio")
            .map(|raw| resolve_path(&root, raw));
        let mut reference_wavs: Vec<PathBuf> = Vec::new();
        if let Some(arr) = args.get("reference_audios").and_then(|v| v.as_array()) {
            for item in arr {
                if let Some(s) = item.as_str().map(|s| s.trim()).filter(|s| !s.is_empty()) {
                    reference_wavs.push(resolve_path(&root, s));
                }
            }
        }
        let ref_embed: Option<PathBuf> = opt_str(args, "ref_embed").map(|raw| resolve_path(&root, raw));
        let (ref_normalize_db, ref_keep_loudness) = parse_ref_normalize_db(args)?;
        let mut reference_audio: Option<PathBuf> = explicit_ref_audio.clone();
        let voice_arg_used = args.get("voice").and_then(|v| v.as_str()).map(|s| !s.trim().is_empty()).unwrap_or(false);
        let mut voice_model: Option<String> = None;
        if let Some(key) = opt_str(args, "voice") {
            let voice = find_voice(&voices, key)?;
            reference_audio = Some(root.join(&voice.audio));
            voice_model = Some(voice.model.clone());
            if style_caption.is_empty() {
                style_caption = voice.style().to_string();
            }
        }
        let model_raw = opt_str(args, "checkpoint")
            .or_else(|| opt_str(args, "model"))
            .map(|s| s.to_string())
            .or(voice_model)
            .unwrap_or_else(|| models::DEFAULT_MODEL_ID.to_string());
        let spec = resolve_model_any(&root, &model_raw)?;

        let voice_caption = args
            .get("voice_caption")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        let has_any_ref = reference_audio.is_some() || !reference_wavs.is_empty() || ref_embed.is_some();
        if has_any_ref && !voice_caption.is_empty() {
            return Err("Cannot combine reference audio/voice with voice_caption.".to_string());
        }
        if !voice_caption.is_empty() && !spec.supports_voice_design {
            return Err(format!(
                "Model '{}' does not support voice_caption (voice design).",
                spec.id
            ));
        }
        if let Some(p) = &reference_audio {
            if !p.is_file() {
                return Err(format!("Reference audio not found: {}", p.display()));
            }
        }
        for p in &reference_wavs {
            if !p.is_file() {
                return Err(format!("Reference audio not found: {}", p.display()));
            }
        }
        if let Some(p) = &ref_embed {
            if !p.is_file() {
                return Err(format!("Speaker embedding not found: {}", p.display()));
            }
        }
        let continuation_wav: Option<PathBuf> =
            opt_str(args, "continuation_wav").map(|raw| resolve_path(&root, raw));
        if let Some(p) = &continuation_wav {
            if !p.is_file() {
                return Err(format!("Continuation audio not found: {}", p.display()));
            }
        }
        let original_text_raw = args
            .get("original_text")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        if continuation_wav.is_some()
            && original_text_raw
                .as_deref()
                .map(|s| s.trim().is_empty())
                .unwrap_or(true)
        {
            return Err("continuation_wav requires original_text.".to_string());
        }

        let mut generation = if args.get("generation").map(|v| v.is_object()).unwrap_or(false) {
            parse_generation_value(args.get("generation"))?
        } else {
            parse_generation_value(None)?
        };
        if let Some(v) = arg_i64(args, "steps") {
            generation.steps = Some(v);
        }
        if let Some(v) = arg_i64(args, "seed") {
            generation.seed = Some(v);
        }
        if let Some(v) = arg_i64(args, "num_candidates") {
            generation.num_candidates = v;
        }
        if let Some(v) = args.get("seconds").and_then(|v| v.as_f64()) {
            generation.seconds = Some(v);
        }
        if let Some(v) = args.get("max_seconds").and_then(|v| v.as_f64()) {
            generation.max_seconds = Some(v);
        }
        if let Some(v) = args.get("split_long_text").and_then(|v| v.as_bool()) {
            generation.split_long_text = v;
        }
        if let Some(v) = args.get("max_ref_seconds").and_then(|v| v.as_f64()) {
            generation.max_ref_seconds = Some(v);
        }
        if let Some(v) = arg_i64(args, "max_text_len") {
            if v <= 0 {
                return Err("max_text_len must be a positive integer.".to_string());
            }
            generation.max_text_len = Some(v as usize);
        }
        if let Some(v) = arg_i64(args, "max_voice_len") {
            if v <= 0 {
                return Err("max_voice_len must be a positive integer.".to_string());
            }
            generation.max_voice_len = Some(v as usize);
        }
        if let Some(v) = arg_i64(args, "max_style_len") {
            if v <= 0 {
                return Err("max_style_len must be a positive integer.".to_string());
            }
            generation.max_style_len = Some(v as usize);
        }
        if let Some(v) = args.get("duration_scale").and_then(|v| v.as_f64()) {
            generation.duration_scale = v;
        }
        generation.validate()?;
        let chunk_pause_seconds = args
            .get("chunk_pause_seconds")
            .and_then(|v| v.as_f64())
            .unwrap_or(settings.chunk_pause_seconds as f64) as f32;
        if !chunk_pause_seconds.is_finite() || !(0.0..=2.0).contains(&chunk_pause_seconds) {
            return Err("chunk_pause_seconds must be between 0.0 and 2.0.".to_string());
        }

        let device = opt_str(args, "device")
            .map(|s| s.to_string())
            .unwrap_or_else(|| settings.device.clone());
        if !store::is_valid_device_setting(&device) {
            return Err(format!("Invalid device setting: {device}"));
        }
        let codec_decoder = opt_str(args, "codec_decoder")
            .map(|s| s.to_string())
            .unwrap_or_else(|| settings.codec_decoder.clone());
        if !matches!(codec_decoder.as_str(), "original" | "w768-48k" | "w384-48k") {
            return Err("codec_decoder must be one of: original, w768-48k, w384-48k.".to_string());
        }
        let speed = args.get("speed").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
        if !speed.is_finite() || !(0.75..=1.5).contains(&speed) {
            return Err("speed must be between 0.75 and 1.5.".to_string());
        }
        let silence = args.get("silence").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
        if !silence.is_finite() || !(0.0..=10.0).contains(&silence) {
            return Err("silence must be between 0 and 10 seconds.".to_string());
        }
        let effects: VoiceEffects = match args.get("effects").filter(|v| !v.is_null()) {
            Some(v) => serde_json::from_value(v.clone())
                .map_err(|e| format!("Invalid effects: {e}"))?,
            None => VoiceEffects::default(),
        };
        effects.validate()?;
        let apply_dictionary = args
            .get("apply_dictionary")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let (text, original_text) = if apply_dictionary {
            let dict = store::load_dictionary(&root);
            (
                store::apply_dictionary_preserving_tags(&raw_text, &dict),
                original_text_raw
                    .map(|t| store::apply_dictionary_preserving_tags(&t, &dict)),
            )
        } else {
            (raw_text.clone(), original_text_raw.clone())
        };
        if text.trim().is_empty() {
            return Err("text is empty after dictionary processing.".to_string());
        }
        let fx_instruction = effects.instruction_suffix();
        if !fx_instruction.is_empty() {
            if !style_caption.is_empty() {
                style_caption.push('。');
            }
            style_caption.push_str(&fx_instruction);
        }

        let num_candidates = generation.num_candidates.clamp(1, 32) as usize;
        let run_id = store::uid();
        let folder = root.join("outputs/internal").join(&run_id);
        fs::create_dir_all(&folder)
            .map_err(|e| format!("Failed to create internal output folder: {e}"))?;
        let extract_ref_voice = if !voice_arg_used {
            args.get("extract_voice")
                .and_then(|v| v.as_bool())
                .or_else(|| explicit_ref_audio.as_deref().map(crate::vocal_extract::default_extract_for_source))
                .unwrap_or(false)
        } else {
            false
        };

        let explicit_format = opt_str(args, "format").map(|s| s.trim().to_ascii_lowercase());
        if let Some(f) = &explicit_format {
            if !matches!(f.as_str(), "wav" | "mp3") {
                return Err("format must be 'wav' or 'mp3'.".to_string());
            }
        }
        let format = if let Some(f) = explicit_format {
            f
        } else if let Some(raw) = opt_str(args, "out") {
            let ext = Path::new(raw).extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
            if ext == "mp3" {
                "mp3".to_string()
            } else if ext == "wav" {
                "wav".to_string()
            } else {
                settings.output_format.clone()
            }
        } else {
            settings.output_format.clone()
        };
        let ext = if format == "mp3" { "mp3" } else { "wav" };
        let base_out_path = match opt_str(args, "out") {
            Some(raw) => ensure_extension(resolve_path(&root, raw), ext),
            None => unique_export_path(
                &root.join("outputs/exports"),
                &format!("mcp_{}", store::today_yyyymmdd()),
                &format!(".{ext}"),
            ),
        };
        if let Some(path_ext) = base_out_path.extension().and_then(|e| e.to_str()) {
            let pe = path_ext.to_ascii_lowercase();
            if (pe == "wav" || pe == "mp3") && pe != ext {
                return Err(format!("Output extension '.{pe}' does not match format '{format}'."));
            }
        }
        let mp3_opts = mp3_options_from_args(&settings, args)?;

        let mut first_seed = -1i64;
        let mut candidates_out: Vec<Value> = Vec::with_capacity(num_candidates);
        let mut first_meta: Option<(PathBuf, PathBuf, u64, f64, u32, String, usize, Vec<store::StageTiming>)> = None;

        for cand in 0..num_candidates {
            let seed = if cand == 0 {
                generation.seed
            } else {
                let base = generation.seed.or_else(|| (first_seed >= 0).then_some(first_seed));
                base.map(|s| (s.saturating_add((cand as i64) * 100_000)).rem_euclid(store::MAX_SEED + 1))
            };
            let job = SynthJob {
                text: text.clone(),
                model_id: spec.id.clone(),
                device: device.clone(),
                voice_caption: voice_caption.clone(),
                style_caption: style_caption.clone(),
                reference_wav: reference_audio.clone(),
                reference_wavs: reference_wavs.clone(),
                ref_embed: ref_embed.clone(),
                ref_normalize_db,
                ref_keep_loudness,
                max_ref_seconds: generation.max_ref_seconds,
                extract_ref_voice,
                continuation_wav: continuation_wav.clone(),
                original_text: original_text.clone(),
                generation: generation.clone(),
                codec_decoder: codec_decoder.clone(),
                seed,
                max_seconds: generation.max_seconds.unwrap_or(spec.max_seconds),
                chunk_pause_seconds,
            };
            let cancel = Arc::new(AtomicBool::new(false));
            let (result, chunk_count) = {
                let engine = self.engine()?;
                longtext::synthesize_auto_joined(engine, &root, &job.text, &job, None, "", 0.0, 1.0, cancel)?
            };
            if cand == 0 {
                first_seed = result.seed;
            }
            let pp_started = Instant::now();
            let raw_name = if num_candidates == 1 { "01.wav".to_string() } else { format!("{:02}.wav", cand + 1) };
            let raw_path = folder.join(raw_name);
            audio::write_wav_pcm24(&raw_path, &result.audio, result.sample_rate)?;
            let final_path =
                process_rendered_audio(&root, &raw_path, &folder, cand + 1, &effects, speed, silence)?;
            let out_path = if num_candidates == 1 {
                base_out_path.clone()
            } else {
                let stem = base_out_path.file_stem().and_then(|s| s.to_str()).unwrap_or("mcp");
                base_out_path.with_file_name(format!("{stem}_{:03}.{ext}", cand + 1))
            };
            if out_path != final_path {
                if let Some(parent) = out_path.parent() {
                    fs::create_dir_all(parent)
                        .map_err(|e| format!("Failed to create output folder: {e}"))?;
                }
            }
            let (size, duration, out_sr) = if format == "mp3" {
                let info = audio::encode_mp3_file(&root, &final_path, &out_path, &mp3_opts)?;
                (info.size_bytes, info.duration_seconds, info.sample_rate)
            } else {
                if out_path != final_path {
                    fs::copy(&final_path, &out_path).map_err(|e| {
                        format!("Failed to write output WAV {}: {e}", out_path.display())
                    })?;
                }
                let size = fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0);
                let duration = audio::wav_duration_seconds(&out_path).unwrap_or(0.0);
                (size, duration, result.sample_rate)
            };
            let mut timings = result.timings;
            timings.push(store::StageTiming {
                stage: "post_process".to_string(),
                ms: pp_started.elapsed().as_secs_f64() * 1000.0,
            });
            let mut cval = json!({
                "index": cand + 1,
                "path": out_path.to_string_lossy(),
                "raw_path": raw_path.to_string_lossy(),
                "seed": result.seed,
                "duration_seconds": duration,
                "size_bytes": size,
            });
            path_fields(&mut cval, &root, &out_path);
            candidates_out.push(cval);
            if cand == 0 {
                first_meta = Some((out_path, raw_path, size, duration, out_sr, result.device, chunk_count, timings));
            }
        }
        let (out_path, raw_path, size, duration, out_sr, used_device, chunk_count, timings) = first_meta.unwrap();
        let timings_map: serde_json::Map<String, Value> = timings
            .iter()
            .map(|t| (t.stage.clone(), json!((t.ms * 10.0).round() / 10.0)))
            .collect();
        let mut res = json!({
            "ok": true,
            "path": out_path.to_string_lossy(),
            "raw_path": raw_path.to_string_lossy(),
            "format": format,
            "size_bytes": size,
            "duration_seconds": duration,
            "sample_rate": out_sr,
            "seed": first_seed,
            "device": used_device,
            "model": spec.id,
            "chunks_synthesized": chunk_count,
            "timings_ms": Value::Object(timings_map),
            "text": text,
            "dictionary_applied": apply_dictionary,
            "effects": effects,
            "speed": speed,
            "silence": silence,
            "tag_issues": tag_issue_messages(&text)
        });
        if num_candidates > 1 {
            res["candidates"] = Value::Array(candidates_out);
        }
        if format == "mp3" {
            res["mp3"] = serde_json::to_value(&mp3_opts).unwrap_or(Value::Null);
        }
        path_fields(&mut res, &root, &out_path);
        Ok(res)
    }

    fn tool_list_scripts(&mut self) -> Result<Value, String> {
        let root = self.root.clone();
        let items = list_script_summaries(&root);
        let count = items.len();
        Ok(json!({"scripts": items, "count": count}))
    }

    fn tool_get_script(&mut self, args: &Value) -> Result<Value, String> {
        let root = self.root.clone();
        let script_id = validate_script_id(req_str(args, "script_id")?)?;
        let project = store::load_project(&root, &script_id)
            .ok_or_else(|| format!("Script not found: {script_id}"))?;
        let mut res = json!({"script": serde_json::to_value(&project).unwrap_or(Value::Null)});
        res["script_id"] = json!(project.id);
        res["tag_issues"] = json!(card_tag_issues(&project));
        Ok(res)
    }

    fn tool_create_script(&mut self, args: &Value) -> Result<Value, String> {
        let root = self.root.clone();
        let voices = store::load_voices(&root);
        let mut project = Project::new();
        if let Some(name) = args.get("name").and_then(|v| v.as_str()) {
            let name = name.trim();
            if name.is_empty() || name.chars().count() > 200 {
                return Err("name must be 1-200 characters.".to_string());
            }
            project.name = name.to_string();
        }
        if let Some(b) = args.get("dictionary_enabled").and_then(|v| v.as_bool()) {
            project.dictionary_enabled = b;
        }
        if let Some(gv) = args.get("generation").filter(|v| !v.is_null()) {
            project.generation = merge_generation(&project.generation, gv)?;
        }
        if let Some(cards_value) = args.get("cards") {
            project.cards = parse_cards(cards_value, &voices)?;
            project.selected = project.cards[0].id.clone();
        }
        project.normalize();
        store::save_project(&root, &project)?;
        let mut res = json!({
            "ok": true,
            "script": serde_json::to_value(&project).unwrap_or(Value::Null),
            "script_id": project.id,
            "tag_issues": card_tag_issues(&project)
        });
        let path = store::project_path(&root, &project.id);
        res["path"] = json!(path.to_string_lossy());
        path_fields(&mut res, &root, &path);
        Ok(res)
    }

    fn tool_update_script(&mut self, args: &Value) -> Result<Value, String> {
        let root = self.root.clone();
        let voices = store::load_voices(&root);
        let script_id = validate_script_id(req_str(args, "script_id")?)?;
        let mut project = store::load_project(&root, &script_id)
            .ok_or_else(|| format!("Script not found: {script_id}"))?;
        let mut touched = false;
        if let Some(name) = args.get("name").and_then(|v| v.as_str()) {
            let name = name.trim();
            if name.is_empty() || name.chars().count() > 200 {
                return Err("name must be 1-200 characters.".to_string());
            }
            project.name = name.to_string();
            touched = true;
        }
        if let Some(b) = args.get("dictionary_enabled").and_then(|v| v.as_bool()) {
            project.dictionary_enabled = b;
            touched = true;
        }
        if let Some(gv) = args.get("generation").filter(|v| !v.is_null()) {
            project.generation = merge_generation(&project.generation, gv)?;
            touched = true;
        }
        if let Some(cards_value) = args.get("cards") {
            let cards = parse_cards(cards_value, &voices)?;
            let keep_selected = cards.iter().any(|c| c.id == project.selected);
            project.selected = if keep_selected {
                project.selected.clone()
            } else {
                cards[0].id.clone()
            };
            project.cards = cards;
            touched = true;
        }
        if let Some(selected) = args.get("selected").and_then(|v| v.as_str()) {
            if !project.cards.iter().any(|c| c.id == selected) {
                return Err("selected card id was not found in this script.".to_string());
            }
            project.selected = selected.to_string();
            touched = true;
        }
        if !touched {
            return Err(
                "Provide at least one of name, cards, generation, dictionary_enabled or selected."
                    .to_string(),
            );
        }
        project.revision = project.revision.wrapping_add(1);
        project.normalize();
        store::save_project(&root, &project)?;
        Ok(json!({
            "ok": true,
            "script": serde_json::to_value(&project).unwrap_or(Value::Null),
            "script_id": project.id,
            "tag_issues": card_tag_issues(&project)
        }))
    }

    fn tool_delete_script(&mut self, args: &Value) -> Result<Value, String> {
        let root = self.root.clone();
        let script_id = validate_script_id(req_str(args, "script_id")?)?;
        let project = store::load_project(&root, &script_id)
            .ok_or_else(|| format!("Script not found: {script_id}"))?;
        let path = store::project_path(&root, &script_id);
        if !path.is_file() {
            return Err(format!("Script file not found: {}", path.display()));
        }
        fs::remove_file(&path).map_err(|e| format!("Failed to delete script: {e}"))?;
        Ok(json!({
            "ok": true,
            "deleted_script_id": script_id,
            "name": project.name
        }))
    }

    fn tool_synthesize_script(&mut self, args: &Value) -> Result<Value, String> {
        let root = self.root.clone();
        let mut settings = Settings::load(&root);
        let script_id = validate_script_id(req_str(args, "script_id")?)?;
        let mut project = store::load_project(&root, &script_id)
            .ok_or_else(|| format!("Script not found: {script_id}"))?;
        let voices = store::load_voices(&root);
        let dictionary = store::load_dictionary(&root);
        let device = opt_str(args, "device")
            .map(|s| s.to_string())
            .unwrap_or_else(|| settings.device.clone());
        if !store::is_valid_device_setting(&device) {
            return Err(format!("Invalid device setting: {device}"));
        }
        let codec_decoder = opt_str(args, "codec_decoder")
            .map(|s| s.to_string())
            .unwrap_or_else(|| settings.codec_decoder.clone());
        if !matches!(codec_decoder.as_str(), "original" | "w768-48k" | "w384-48k") {
            return Err("codec_decoder must be one of: original, w768-48k, w384-48k.".to_string());
        }
        let save_results = args
            .get("save_results")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let auto_export = args
            .get("auto_export")
            .and_then(|v| v.as_bool())
            .unwrap_or(settings.auto_export);
        if let Some(ofmt) = opt_str(args, "output_format") {
            let ofmt = ofmt.trim().to_ascii_lowercase();
            if !matches!(ofmt.as_str(), "wav" | "mp3") {
                return Err("output_format must be 'wav' or 'mp3'.".to_string());
            }
            settings.output_format = ofmt;
        }
        let run_generation = match args.get("generation").filter(|v| !v.is_null()) {
            Some(gv) => merge_generation(&project.generation, gv)?,
            None => project.generation.clone(),
        };
        let mut sig_project = project.clone();
        sig_project.generation = run_generation.clone();

        let indices: Vec<usize> = match args.get("ordinals").filter(|v| !v.is_null()) {
            Some(v) => {
                let arr = v
                    .as_array()
                    .ok_or_else(|| "ordinals must be an array of 1-based integers.".to_string())?;
                let mut list = Vec::new();
                for (n, item) in arr.iter().enumerate() {
                    let o = item
                        .as_u64()
                        .ok_or_else(|| format!("ordinals[{n}] must be an integer."))?
                        as usize;
                    if o == 0 || o > project.cards.len() {
                        return Err(format!(
                            "ordinals[{n}]={o} is out of range (1-{}).",
                            project.cards.len()
                        ));
                    }
                    if !list.contains(&(o - 1)) {
                        list.push(o - 1);
                    }
                }
                if list.is_empty() {
                    return Err("ordinals must not be empty.".to_string());
                }
                list.sort_unstable();
                list
            }
            None => project
                .cards
                .iter()
                .enumerate()
                .filter(|(_, c)| !c.text.trim().is_empty())
                .map(|(i, _)| i)
                .collect(),
        };
        if indices.is_empty() {
            return Err("No non-empty cards to synthesize.".to_string());
        }
        let selected_set: HashSet<usize> = indices.iter().copied().collect();
        for &idx in &indices {
            let card = &project.cards[idx];
            let ordinal = idx + 1;
            if card.text.trim().is_empty() {
                return Err(format!("Card {ordinal} has empty text."));
            }
            if card.speaker_mode == "voice" {
                let voice = voices.iter().find(|v| v.id == card.voice_id).ok_or_else(|| {
                    format!(
                        "Card {ordinal}: voice is not registered (voice_id={:?}). Assign a registered voice with update_script.",
                        card.voice_id
                    )
                })?;
                if models::resolve_model(&root, &voice.model).is_none() {
                    return Err(format!(
                        "Card {ordinal}: voice model '{}' is not supported.",
                        voice.model
                    ));
                }
                let audio_path = root.join(&voice.audio);
                if !audio_path.is_file() {
                    return Err(format!(
                        "Card {ordinal}: reference audio not found for voice '{}': {}",
                        voice.name,
                        audio_path.display()
                    ));
                }
            } else {
                let mid = if card.model_id.trim().is_empty() {
                    models::DEFAULT_MODEL_ID.to_string()
                } else {
                    map_model_alias(&card.model_id)
                };
                let spec = models::resolve_model(&root, &mid).ok_or_else(|| {
                    format!("Card {ordinal}: unsupported model '{}'.", card.model_id)
                })?;
                if card.speaker_mode == "voice_caption" {
                    if !spec.supports_voice_design {
                        return Err(format!("Card {ordinal}: model '{}' does not support voice_caption.", spec.id));
                    }
                    if card.voice_caption.trim().is_empty() {
                        return Err(format!("Card {ordinal}: voice_caption is required when speaker_mode='voice_caption'."));
                    }
                }
            }
            if card.continuation {
                if idx == 0 {
                    return Err("Card 1 cannot use continuation.".to_string());
                }
                let prev = &project.cards[idx - 1];
                let prev_has_file = prev
                    .result
                    .as_ref()
                    .map(|r| {
                        (!r.raw_path.is_empty() && Path::new(&r.raw_path).is_file())
                            || (!r.path.is_empty() && Path::new(&r.path).is_file())
                    })
                    .unwrap_or(false);
                if !prev_has_file && !selected_set.contains(&(idx - 1)) {
                    return Err(format!(
                        "Card {ordinal} uses continuation but the previous card ({}) has no rendered audio yet. Generate the previous card first or include it in ordinals.",
                        idx
                    ));
                }
            }
            card.effects
                .validate()
                .map_err(|e| format!("Card {ordinal} effects: {e}"))?;
            if !card.speed.is_finite() || !(0.75..=1.5).contains(&card.speed) {
                return Err(format!(
                    "Card {ordinal}: speed must be between 0.75 and 1.5."
                ));
            }
            if !card.silence.is_finite() || !(0.0..=10.0).contains(&card.silence) {
                return Err(format!(
                    "Card {ordinal}: silence must be between 0 and 10 seconds."
                ));
            }
        }

        let run_id = store::uid();
        let folder = root.join("outputs/internal").join(&run_id);
        fs::create_dir_all(&folder)
            .map_err(|e| format!("Failed to create output folder: {e}"))?;
        let cancel = Arc::new(AtomicBool::new(false));
        let date = store::today_yyyymmdd();
        let mut generated: Vec<Value> = Vec::new();
        let mut failed: Vec<Value> = Vec::new();
        let mut last_generated: Option<(usize, PathBuf, String)> = None;

        for &idx in &indices {
            let card = project.cards[idx].clone();
            let ordinal = idx + 1;
            let (voice_name, spec, ref_wav, vc_text, base_style) = if card.speaker_mode == "voice" {
                let voice = match voices.iter().find(|v| v.id == card.voice_id) {
                    Some(v) => v.clone(),
                    None => {
                        let err = format!("Card {ordinal}: voice is not registered.");
                        let mut c = card.clone();
                        c.status = "失敗".to_string();
                        c.error = err.clone();
                        if save_results {
                            project.cards[idx] = c;
                        }
                        failed.push(json!({"ordinal": ordinal, "error": err}));
                        last_generated = None;
                        continue;
                    }
                };
                let spec = match models::resolve_model(&root, &voice.model) {
                    Some(s) => s,
                    None => {
                        let err = format!("Card {ordinal}: unsupported voice model '{}'.", voice.model);
                        let mut c = card.clone();
                        c.status = "失敗".to_string();
                        c.error = err.clone();
                        if save_results {
                            project.cards[idx] = c;
                        }
                        failed.push(json!({"ordinal": ordinal, "error": err}));
                        last_generated = None;
                        continue;
                    }
                };
                let st = if card.style_caption.trim().is_empty() {
                    voice.style().to_string()
                } else {
                    card.style_caption.clone()
                };
                (voice.name, spec, Some(root.join(&voice.audio)), String::new(), st)
            } else {
                let mid = if card.model_id.trim().is_empty() {
                    models::DEFAULT_MODEL_ID.to_string()
                } else {
                    map_model_alias(&card.model_id)
                };
                let spec = models::resolve_model(&root, &mid).expect("validated model");
                let is_vd = card.speaker_mode == "voice_caption";
                (
                    if is_vd { "voice_design" } else { "auto" }.to_string(),
                    spec,
                    None,
                    if is_vd { card.voice_caption.trim().to_string() } else { String::new() },
                    card.style_caption.clone(),
                )
            };
            let condition_text = if project.dictionary_enabled {
                store::apply_dictionary_preserving_tags(&card.text, &dictionary)
            } else {
                card.text.clone()
            };

            let mut prev_raw: Option<PathBuf> = None;
            let mut prev_text: Option<String> = None;
            if card.continuation {
                if let Some((lidx, lraw, ltext)) = &last_generated {
                    if *lidx == idx.saturating_sub(1) {
                        prev_raw = Some(lraw.clone());
                        prev_text = Some(ltext.clone());
                    }
                }
                if prev_raw.is_none() && idx > 0 {
                    let prev = &project.cards[idx - 1];
                    if let Some(res) = &prev.result {
                        if !res.raw_path.is_empty() && Path::new(&res.raw_path).is_file() {
                            prev_raw = Some(PathBuf::from(&res.raw_path));
                        } else if !res.path.is_empty() && Path::new(&res.path).is_file() {
                            prev_raw = Some(PathBuf::from(&res.path));
                        }
                    }
                    if prev_raw.is_some() {
                        let pt = if project.dictionary_enabled {
                            store::apply_dictionary_preserving_tags(&prev.text, &dictionary)
                        } else {
                            prev.text.clone()
                        };
                        prev_text = Some(pt);
                    }
                }
            }
            if card.continuation
                && (prev_raw.is_none()
                    || prev_text
                        .as_deref()
                        .map(|s| s.trim().is_empty())
                        .unwrap_or(true))
            {
                let err = "Continuation requires the previous card to be generated first."
                    .to_string();
                let mut c = card.clone();
                c.status = "失敗".to_string();
                c.error = err.clone();
                if save_results {
                    project.cards[idx] = c;
                }
                failed.push(json!({"ordinal": ordinal, "error": err}));
                last_generated = None;
                continue;
            }

            let mut style_caption = base_style;
            let fx_instruction = card.effects.instruction_suffix();
            if !fx_instruction.is_empty() {
                if !style_caption.trim().is_empty() {
                    style_caption.push('。');
                }
                style_caption.push_str(&fx_instruction);
            }
            let job = SynthJob {
                text: condition_text.clone(),
                model_id: spec.id.to_string(),
                device: device.clone(),
                voice_caption: vc_text,
                style_caption,
                reference_wav: ref_wav,
                reference_wavs: Vec::new(),
                ref_embed: None,
                ref_normalize_db: None,
                ref_keep_loudness: false,
                max_ref_seconds: run_generation.max_ref_seconds,
                extract_ref_voice: false,
                continuation_wav: prev_raw,
                original_text: prev_text,
                generation: run_generation.clone(),
                codec_decoder: codec_decoder.clone(),
                seed: run_generation.seed,
                max_seconds: run_generation.max_seconds.unwrap_or(spec.max_seconds),
                chunk_pause_seconds: settings.chunk_pause_seconds,
            };

            let synth_result = match self.engine() {
                Ok(engine) => longtext::synthesize_auto_joined(engine, &root, &job.text, &job, None, "", 0.0, 1.0, cancel.clone()).map(|(o, _)| o),
                Err(e) => Err(e),
            };
            let out = match synth_result {
                Ok(o) => o,
                Err(e) => {
                    let mut c = card.clone();
                    c.status = if crate::i18n::is_cancel_message(&e) {
                        "停止".to_string()
                    } else {
                        "失敗".to_string()
                    };
                    c.error = e.clone();
                    if save_results {
                        project.cards[idx] = c;
                    }
                    failed.push(json!({"ordinal": ordinal, "error": e}));
                    last_generated = None;
                    continue;
                }
            };
            let raw_path = folder.join(format!("{ordinal:02}.wav"));
            if let Err(e) = audio::write_wav_pcm24(&raw_path, &out.audio, out.sample_rate) {
                let mut c = card.clone();
                c.status = "失敗".to_string();
                c.error = e.clone();
                if save_results {
                    project.cards[idx] = c;
                }
                failed.push(json!({"ordinal": ordinal, "error": e}));
                last_generated = None;
                continue;
            }
            let final_path = match process_rendered_audio(
                &root,
                &raw_path,
                &folder,
                ordinal,
                &card.effects,
                card.speed,
                card.silence,
            ) {
                Ok(p) => p,
                Err(e) => {
                    let mut c = card.clone();
                    c.status = "失敗".to_string();
                    c.error = e.clone();
                    if save_results {
                        project.cards[idx] = c;
                    }
                    failed.push(json!({"ordinal": ordinal, "error": e}));
                    last_generated = None;
                    continue;
                }
            };

            let mut exported: Option<String> = None;
            let mut export_error: Option<String> = None;
            let mut status = "完了".to_string();
            let mut error_text = String::new();
            if auto_export {
                match store::export_audio(
                    &root,
                    &final_path,
                    &settings,
                    &card,
                    &voice_name,
                    ordinal,
                    &date,
                ) {
                    Ok(outcome) => {
                        exported = Some(outcome.path.to_string_lossy().into_owned());
                        export_error = outcome.error;
                    }
                    Err(e) => export_error = Some(e),
                }
                if let Some(e) = &export_error {
                    status = "生成完了・書き出し失敗".to_string();
                    error_text = e.clone();
                }
            }
            let signature =
                features::card_signature(&sig_project, idx, &card, &voices, &dictionary);
            let card_result = CardResult {
                path: final_path.to_string_lossy().into_owned(),
                raw_path: raw_path.to_string_lossy().into_owned(),
                seed: out.seed,
                record: run_id.clone(),
                exported: exported.clone(),
                export_error: export_error.clone(),
                signature,
                candidates: vec![final_path.to_string_lossy().into_owned()],
                timings: out.timings,
            };
            let mut updated_card = card.clone();
            updated_card.result = Some(card_result);
            updated_card.status = status.clone();
            updated_card.error = error_text;
            if save_results {
                project.cards[idx] = updated_card;
            }
            let tag_issues = tag_issue_messages(&condition_text);
            last_generated = Some((idx, raw_path.clone(), condition_text));

            let mut item = json!({
                "ordinal": ordinal,
                "card_id": card.id,
                "status": status,
                "path": final_path.to_string_lossy(),
                "raw_path": raw_path.to_string_lossy(),
                "seed": out.seed,
                "device": out.device,
                "exported": exported,
                "tag_issues": tag_issues
            });
            path_fields(&mut item, &root, &final_path);
            if let Some(e) = export_error {
                item["export_error"] = json!(e);
            }
            generated.push(item);
        }

        if save_results {
            // Regenerating a card changes the context of continuation lines after it; keep
            // unregenerated continuation results from looking current for bundle exports.
            let invalidated: Vec<usize> = project
                .cards
                .iter()
                .enumerate()
                .filter(|(i, c)| {
                    c.continuation
                        && c.result.is_some()
                        && !selected_set.contains(i)
                        && indices.iter().any(|&g| g < *i)
                })
                .map(|(i, _)| i)
                .collect();
            for i in invalidated {
                let mut c = project.cards[i].clone();
                c.result = None;
                c.status = "未生成".to_string();
                c.error.clear();
                project.cards[i] = c;
            }
            project.revision = project.revision.wrapping_add(1);
            store::save_project(&root, &project)?;
        }
        Ok(json!({
            "ok": failed.is_empty(),
            "script_id": project.id,
            "script_name": project.name,
            "run_id": run_id,
            "generated": generated,
            "failed": failed,
            "generated_count": generated.len(),
            "failed_count": failed.len(),
            "results_saved": save_results,
            "generation_overridden": args.get("generation").map(|v| !v.is_null()).unwrap_or(false)
        }))
    }

    fn tool_export_bundle(&mut self, args: &Value) -> Result<Value, String> {
        let root = self.root.clone();
        let settings = Settings::load(&root);
        let script_id = validate_script_id(req_str(args, "script_id")?)?;
        let project = store::load_project(&root, &script_id)
            .ok_or_else(|| format!("Script not found: {script_id}"))?;
        let voices = store::load_voices(&root);
        let dictionary = store::load_dictionary(&root);
        let format = args
            .get("format")
            .and_then(|v| v.as_str())
            .unwrap_or("wav")
            .trim()
            .to_ascii_lowercase();
        if !matches!(format.as_str(), "wav" | "mp3" | "zip") {
            return Err("format must be 'wav', 'mp3' or 'zip'.".to_string());
        }
        let mp3_opts = mp3_options_from_args(&settings, args)?;
        let gap_seconds = args
            .get("gap_seconds")
            .and_then(|v| v.as_f64())
            .unwrap_or(settings.bundle_gap_seconds as f64);
        if !gap_seconds.is_finite() || !(0.0..=10.0).contains(&gap_seconds) {
            return Err("gap_seconds must be between 0 and 10.".to_string());
        }
        if format == "zip" && gap_seconds > 0.0 {
            return Err("gap_seconds is only supported for WAV and MP3 bundles, not ZIP.".to_string());
        }
        let items = features::ready_bundle_items(&project, &voices, &dictionary)?;
        let ext = match format.as_str() {
            "zip" => "zip",
            "mp3" => "mp3",
            _ => "wav",
        };
        let out_path = match opt_str(args, "out") {
            Some(raw) => ensure_extension(resolve_path(&root, raw), ext),
            None => unique_export_path(
                &settings.export_folder(&root),
                &format!("bundle_{}_{}", &script_id[..8], store::today_yyyymmdd()),
                &format!(".{ext}"),
            ),
        };
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create output folder: {e}"))?;
        }
        let (size, duration) = if format == "zip" {
            features::write_bundle_zip(&out_path, &items, &settings)?;
            let size = fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0);
            (size, 0.0)
        } else if format == "mp3" {
            let info = features::write_bundle_mp3(&root, &out_path, &items, gap_seconds as f32, &mp3_opts)?;
            (info.size_bytes, info.duration_seconds)
        } else {
            if gap_seconds > 0.0 {
                features::write_bundle_wav_with_gap(&out_path, &items, gap_seconds as f32)?;
            } else {
                features::write_bundle_wav(&out_path, &items)?;
            }
            let size = fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0);
            let duration = audio::wav_duration_seconds(&out_path).unwrap_or(0.0);
            (size, duration)
        };
        let mut res = json!({
            "ok": true,
            "script_id": script_id,
            "format": format,
            "gap_seconds": gap_seconds,
            "duration_seconds": duration,
            "path": out_path.to_string_lossy(),
            "size_bytes": size,
            "item_count": items.len()
        });
        if format == "mp3" {
            res["mp3"] = serde_json::to_value(&mp3_opts).unwrap_or(Value::Null);
        }
        path_fields(&mut res, &root, &out_path);
        Ok(res)
    }

    fn tool_list_dictionary(&mut self) -> Result<Value, String> {
        let root = self.root.clone();
        let dict = store::load_dictionary(&root);
        let count = dict.len();
        Ok(json!({
            "entries": serde_json::to_value(&dict).unwrap_or(Value::Null),
            "count": count
        }))
    }

    fn tool_set_dictionary_entry(&mut self, args: &Value) -> Result<Value, String> {
        let root = self.root.clone();
        let word = req_str(args, "word")?.trim().to_string();
        let reading = req_str(args, "reading")?.trim().to_string();
        if word.is_empty() || reading.is_empty() {
            return Err("Both word and reading must not be empty.".to_string());
        }
        if word.chars().count() > 100 || reading.chars().count() > 200 {
            return Err("word must be at most 100 characters and reading at most 200 characters.".to_string());
        }
        if word.contains('\n') || reading.contains('\n') {
            return Err("word and reading must be single-line.".to_string());
        }
        let mut dict = store::load_dictionary(&root);
        let updated = dict.contains_key(&word);
        dict.insert(word.clone(), reading.clone());
        store::save_dictionary(&root, &dict)?;
        Ok(json!({
            "ok": true,
            "word": word,
            "reading": reading,
            "updated": updated,
            "count": dict.len()
        }))
    }

    fn tool_delete_dictionary_entry(&mut self, args: &Value) -> Result<Value, String> {
        let root = self.root.clone();
        let word = req_str(args, "word")?.trim().to_string();
        if word.is_empty() {
            return Err("word must not be empty.".to_string());
        }
        let mut dict = store::load_dictionary(&root);
        if dict.remove(&word).is_none() {
            return Err(format!("Dictionary entry not found: {word}"));
        }
        store::save_dictionary(&root, &dict)?;
        Ok(json!({"ok": true, "word": word, "count": dict.len()}))
    }

    fn tool_get_settings(&mut self) -> Result<Value, String> {
        let settings = self.settings();
        Ok(serde_json::to_value(&settings).unwrap_or(Value::Null))
    }

    fn tool_update_settings(&mut self, args: &Value) -> Result<Value, String> {
        let root = self.root.clone();
        let mut s = Settings::load(&root);
        let mut touched = false;
        if let Some(v) = args.get("device").and_then(|v| v.as_str()) {
            if !store::is_valid_device_setting(v) {
                return Err("Invalid device setting.".to_string());
            }
            s.device = v.trim().to_string();
            touched = true;
        }
        if let Some(v) = args.get("codec_decoder").and_then(|v| v.as_str()) {
            if !matches!(v, "original" | "w768-48k" | "w384-48k") {
                return Err("codec_decoder must be one of: original, w768-48k, w384-48k.".to_string());
            }
            s.codec_decoder = v.to_string();
            touched = true;
        }
        if let Some(v) = args.get("theme").and_then(|v| v.as_str()) {
            if !matches!(v, "light" | "dark" | "system") {
                return Err("theme must be one of: light, dark, system.".to_string());
            }
            s.theme = v.to_string();
            touched = true;
        }
        if let Some(v) = args.get("language").and_then(|v| v.as_str()) {
            if !crate::i18n::is_valid_language(v) {
                return Err("language must be one of: Japanese, English, ChineseSimp, ChineseTrad, French, Spanish.".to_string());
            }
            s.language = crate::i18n::LANG_NAMES[crate::i18n::lang_index(v)].to_string();
            touched = true;
        }
        if let Some(v) = args.get("bundle_gap_seconds").and_then(|v| v.as_f64()) {
            let v = v as f32;
            if !v.is_finite() || !(0.0..=5.0).contains(&v) {
                return Err("bundle_gap_seconds must be between 0.0 and 5.0.".to_string());
            }
            s.bundle_gap_seconds = v;
            touched = true;
        }
        if let Some(v) = args.get("chunk_pause_seconds").and_then(|v| v.as_f64()) {
            let v = v as f32;
            if !v.is_finite() || !(0.0..=2.0).contains(&v) {
                return Err("chunk_pause_seconds must be between 0.0 and 2.0.".to_string());
            }
            s.chunk_pause_seconds = v;
            touched = true;
        }
        if let Some(v) = args.get("ui_scale").and_then(|v| v.as_f64()) {
            let v = v as f32;
            if !v.is_finite() || !(0.8..=1.6).contains(&v) {
                return Err("ui_scale must be between 0.8 and 1.6.".to_string());
            }
            s.ui_scale = v;
            touched = true;
        }
        for (key, field) in [
            ("auto_export", &mut s.auto_export),
            ("custom_output", &mut s.custom_output),
            ("custom_pattern", &mut s.custom_pattern),
            ("txt", &mut s.txt),
            ("http_api_enabled", &mut s.http_api_enabled),
        ] {
            if let Some(v) = args.get(key).and_then(|v| v.as_bool()) {
                *field = v;
                touched = true;
            }
        }
        if let Some(v) = args.get("output_dir").and_then(|v| v.as_str()) {
            s.output_dir = v.trim().to_string();
            touched = true;
        }
        if let Some(v) = args.get("pattern").and_then(|v| v.as_str()) {
            let v = v.trim();
            if v.is_empty() || v.chars().count() > 300 {
                return Err("pattern must be 1-300 characters.".to_string());
            }
            s.pattern = v.to_string();
            touched = true;
        }
        if let Some(v) = args.get("http_api_port").and_then(|v| v.as_u64()) {
            if !(1024..=65535).contains(&v) {
                return Err("http_api_port must be between 1024 and 65535.".to_string());
            }
            s.http_api_port = v as u16;
            touched = true;
        }
        if let Some(v) = args.get("output_format").and_then(|v| v.as_str()) {
            let v = v.trim().to_ascii_lowercase();
            if !matches!(v.as_str(), "wav" | "mp3") {
                return Err("output_format must be 'wav' or 'mp3'.".to_string());
            }
            s.output_format = v;
            touched = true;
        }
        if let Some(v) = args.get("mp3_mode").and_then(|v| v.as_str()) {
            let v = v.trim().to_ascii_lowercase();
            if !matches!(v.as_str(), "vbr" | "cbr" | "abr") {
                return Err("mp3_mode must be one of: vbr, cbr, abr.".to_string());
            }
            s.mp3_mode = v;
            touched = true;
        }
        if let Some(v) = args.get("mp3_bitrate_kbps").and_then(|v| v.as_u64()) {
            if !(8..=320).contains(&v) {
                return Err("mp3_bitrate_kbps must be between 8 and 320.".to_string());
            }
            s.mp3_bitrate_kbps = v as u32;
            touched = true;
        }
        if let Some(v) = args.get("mp3_vbr_quality").and_then(|v| v.as_u64()) {
            if v > 9 {
                return Err("mp3_vbr_quality must be between 0 and 9.".to_string());
            }
            s.mp3_vbr_quality = v as u8;
            touched = true;
        }
        if let Some(v) = args.get("mp3_sample_rate").and_then(|v| v.as_u64()) {
            if v != 0 && !audio::MP3_SAMPLE_RATES.contains(&(v as u32)) {
                return Err(format!("mp3_sample_rate must be 0 (source) or one of {:?}", audio::MP3_SAMPLE_RATES));
            }
            s.mp3_sample_rate = v as u32;
            touched = true;
        }
        if let Some(v) = args.get("mp3_channels").and_then(|v| v.as_u64()) {
            if !matches!(v, 1 | 2) {
                return Err("mp3_channels must be 1 or 2.".to_string());
            }
            s.mp3_channels = v as u32;
            touched = true;
        }
        for (key, field) in [
            ("mp3_bit_reservoir", &mut s.mp3_bit_reservoir),
            ("mp3_joint_stereo", &mut s.mp3_joint_stereo),
        ] {
            if let Some(v) = args.get(key).and_then(|v| v.as_bool()) {
                *field = v;
                touched = true;
            }
        }
        audio::Mp3Options::from_settings(&s).validate()?;
        if !touched {
            return Err("Provide at least one setting to update.".to_string());
        }
        if s.custom_output && !s.output_dir.trim().is_empty() && !Path::new(s.output_dir.trim()).is_absolute() {
            return Err("output_dir must be an absolute path when custom_output is enabled.".to_string());
        }
        s.save(&root)?;
        Ok(serde_json::to_value(&s).unwrap_or(Value::Null))
    }

    fn tool_unload_model(&mut self) -> Result<Value, String> {
        if let Some(engine) = self.engine.as_mut() {
            engine.unload();
            Ok(json!({"ok": true, "unloaded": true}))
        } else {
            Ok(json!({"ok": true, "unloaded": false, "note": "The MCP server has not loaded the engine yet."}))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::uid;

    fn temp_root(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("irodori_mcp_test_{tag}_{}", uid()));
        store::ensure_workspace(&dir).unwrap();
        dir
    }

    fn rpc(server: &mut McpServer, method: &str, params: Value) -> Value {
        server
            .handle_message(&json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}))
            .unwrap()
    }

    fn call_tool_raw(server: &mut McpServer, name: &str, args: Value) -> (bool, String) {
        let resp = rpc(server, "tools/call", json!({"name": name, "arguments": args}));
        let result = &resp["result"];
        let is_error = result["isError"].as_bool().unwrap_or(false);
        let text = result["content"][0]["text"].as_str().unwrap_or("").to_string();
        (is_error, text)
    }

    fn call_tool_ok(server: &mut McpServer, name: &str, args: Value) -> Value {
        let (is_error, text) = call_tool_raw(server, name, args);
        assert!(!is_error, "tool {name} failed: {text}");
        serde_json::from_str(&text).unwrap()
    }

    #[test]
    fn protocol_and_tool_definitions() {
        let root = temp_root("proto");
        let mut server = McpServer::new(root.clone());
        let init = rpc(
            &mut server,
            "initialize",
            json!({"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test", "version": "1.0"}}),
        );
        assert_eq!(init["result"]["protocolVersion"], json!("2025-06-18"));
        assert_eq!(init["result"]["serverInfo"]["name"], json!("irodori-rust"));
        let list = rpc(&mut server, "tools/list", json!({}));
        let tools = list["result"]["tools"].as_array().unwrap();
        assert!(tools.len() >= 20);
        let mut names = HashSet::new();
        for t in tools {
            let name = t["name"].as_str().unwrap();
            assert!(names.insert(name.to_string()), "duplicate tool {name}");
            assert!(!t["description"].as_str().unwrap().is_empty());
            assert_eq!(t["inputSchema"]["type"], json!("object"));
        }
        let init2 = rpc(&mut server, "initialize", json!({"protocolVersion": "1999-01-01"}));
        assert_eq!(init2["result"]["protocolVersion"], json!(DEFAULT_PROTOCOL_VERSION));
        assert!(server
            .handle_message(&json!({"jsonrpc": "2.0", "method": "notifications/initialized"}))
            .is_none());
        assert!(server.handle_message(&json!({"jsonrpc": "2.0", "method": "ping"})).is_none());
        let ping = rpc(&mut server, "ping", json!({}));
        assert_eq!(ping["result"], json!({}));
        let unk = rpc(&mut server, "no/such", json!({}));
        assert_eq!(unk["error"]["code"], json!(-32601));
        let bad = rpc(&mut server, "tools/call", json!({"name": "nope", "arguments": {}}));
        assert_eq!(bad["error"]["code"], json!(-32602));
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn schema_validation_rejects_bad_arguments() {
        let root = temp_root("schema");
        let mut server = McpServer::new(root.clone());
        let (err, text) = call_tool_raw(&mut server, "get_status", json!({"bogus": true}));
        assert!(err);
        assert!(text.contains("Unknown argument: bogus"), "{text}");
        let (err, text) = call_tool_raw(&mut server, "synthesize", json!({}));
        assert!(err);
        assert!(text.contains("Missing required argument: text"), "{text}");
        let (err, text) = call_tool_raw(&mut server, "synthesize", json!({"text": "hi", "speed": 9.0}));
        assert!(err);
        assert!(text.contains("speed"), "{text}");
        let (err, text) = call_tool_raw(
            &mut server,
            "synthesize",
            json!({"text": "hi", "generation": {"bogus": 1}}),
        );
        assert!(err);
        assert!(text.contains("Unknown property: generation.bogus"), "{text}");
        let (err, text) = call_tool_raw(
            &mut server,
            "synthesize",
            json!({"text": "hi", "effects": {"volume": "loud"}}),
        );
        assert!(err);
        assert!(text.contains("effects.volume"), "{text}");
        let (err, text) = call_tool_raw(&mut server, "update_settings", json!({"theme": "neon"}));
        assert!(err);
        assert!(text.contains("not an allowed value"), "{text}");
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn script_dictionary_and_settings_tools() {
        let root = temp_root("workspace");
        let mut server = McpServer::new(root.clone());
        let created = call_tool_ok(
            &mut server,
            "create_script",
            json!({
                "name": "MCP test script",
                "dictionary_enabled": true,
                "generation": {"steps": 8, "seed": 42},
                "cards": [
                    {"text": "こんにちは。", "speed": 1.1, "effects": {"volume": 1.5, "joy": 0.5}},
                    {"text": "続きのセリフ。", "continuation": true, "silence": 0.5}
                ]
            }),
        );
        let script_id = created["script_id"].as_str().unwrap().to_string();
        assert_eq!(script_id.len(), 32);
        assert_eq!(created["script"]["cards"].as_array().unwrap().len(), 2);
        assert_eq!(created["script"]["cards"][0]["effects"]["volume"], json!(1.5));
        assert_eq!(created["script"]["cards"][1]["continuation"], json!(true));
        assert_eq!(created["script"]["generation"]["steps"], json!(8));

        let listed = call_tool_ok(&mut server, "list_scripts", json!({}));
        assert_eq!(listed["count"], json!(1));
        assert_eq!(listed["scripts"][0]["id"], json!(script_id));

        let got = call_tool_ok(&mut server, "get_script", json!({"script_id": script_id}));
        assert_eq!(got["script"]["name"], json!("MCP test script"));

        let updated = call_tool_ok(
            &mut server,
            "update_script",
            json!({
                "script_id": script_id,
                "name": "Renamed",
                "dictionary_enabled": false,
                "cards": [{"text": "one line"}]
            }),
        );
        assert_eq!(updated["script"]["name"], json!("Renamed"));
        assert_eq!(updated["script"]["dictionary_enabled"], json!(false));
        assert_eq!(updated["script"]["cards"].as_array().unwrap().len(), 1);
        assert!(updated["script"]["revision"].as_u64().unwrap() >= 1);

        let (err, text) = call_tool_raw(&mut server, "get_script", json!({"script_id": "bad"}));
        assert!(err);
        assert!(text.contains("Invalid script_id"), "{text}");

        let set = call_tool_ok(
            &mut server,
            "set_dictionary_entry",
            json!({"word": "今日", "reading": "きょう"}),
        );
        assert_eq!(set["updated"], json!(false));
        let set2 = call_tool_ok(
            &mut server,
            "set_dictionary_entry",
            json!({"word": "今日", "reading": "こんにち"}),
        );
        assert_eq!(set2["updated"], json!(true));
        let dict = call_tool_ok(&mut server, "list_dictionary", json!({}));
        assert_eq!(dict["count"], json!(1));
        assert_eq!(dict["entries"]["今日"], json!("こんにち"));
        let del = call_tool_ok(&mut server, "delete_dictionary_entry", json!({"word": "今日"}));
        assert_eq!(del["count"], json!(0));
        let (err, _) = call_tool_raw(&mut server, "delete_dictionary_entry", json!({"word": "今日"}));
        assert!(err);

        let settings = call_tool_ok(
            &mut server,
            "update_settings",
            json!({"theme": "dark", "auto_export": false, "ui_scale": 1.5}),
        );
        assert_eq!(settings["theme"], json!("dark"));
        assert_eq!(settings["auto_export"], json!(false));
        let stored = Settings::load(&root);
        assert_eq!(stored.theme, "dark");
        assert!(!stored.auto_export);
        let got_settings = call_tool_ok(&mut server, "get_settings", json!({}));
        assert_eq!(got_settings["theme"], json!("dark"));
        let (err, text) = call_tool_raw(
            &mut server,
            "update_settings",
            json!({"output_dir": "relative/path", "custom_output": true}),
        );
        assert!(err);
        assert!(text.contains("output_dir"), "{text}");

        let deleted = call_tool_ok(&mut server, "delete_script", json!({"script_id": script_id}));
        assert_eq!(deleted["deleted_script_id"], json!(script_id));
        let (err, _) = call_tool_raw(&mut server, "get_script", json!({"script_id": script_id}));
        assert!(err);
        // Partial generation update merges into existing settings instead of resetting them.
        let created2 = call_tool_ok(
            &mut server,
            "create_script",
            json!({"name": "Merge test", "generation": {"steps": 8, "seed": 99}}),
        );
        let id2 = created2["script_id"].as_str().unwrap().to_string();
        let upd2 = call_tool_ok(
            &mut server,
            "update_script",
            json!({"script_id": id2, "generation": {"steps": 12}}),
        );
        assert_eq!(upd2["script"]["generation"]["steps"], json!(12));
        assert_eq!(upd2["script"]["generation"]["seed"], json!(99));
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn voice_lifecycle_tools() {
        let root = temp_root("voices");
        let src = root.join("temp/ref.wav");
        audio::write_wav_pcm24(&src, &vec![0.0f32; 48000 * 2], 48000).unwrap();
        let mut server = McpServer::new(root.clone());
        let reg = call_tool_ok(
            &mut server,
            "register_voice",
            json!({"name": "Test Voice", "model": "irodori-tts-v5:q5_k", "audio_path": "temp/ref.wav", "style_caption": "Calm"}),
        );
        let voice_id = reg["voice"]["id"].as_str().unwrap().to_string();
        assert_eq!(voice_id.len(), 32);
        assert_eq!(reg["voice"]["name"], json!("Test Voice"));
        assert_eq!(reg["voice"]["audio_exists"], json!(true));
        let listed = call_tool_ok(&mut server, "list_voices", json!({}));
        assert_eq!(listed["count"], json!(1));

        let upd = call_tool_ok(
            &mut server,
            "update_voice",
            json!({"voice": "Test Voice", "name": "Renamed Voice", "style_caption": "Bright"}),
        );
        assert_eq!(upd["voice"]["name"], json!("Renamed Voice"));
        assert_eq!(upd["voice"]["style_caption"], json!("Bright"));
        assert_eq!(upd["voice"]["sound_revision"], upd["voice"]["revision"]);

        let src2 = root.join("temp/ref2.wav");
        audio::write_wav_pcm24(&src2, &vec![0.1f32; 48000 * 2], 48000).unwrap();
        let rep = call_tool_ok(
            &mut server,
            "replace_voice_audio",
            json!({"voice": voice_id, "audio_path": "temp/ref2.wav"}),
        );
        assert_eq!(rep["voice"]["audio_exists"], json!(true));
        assert_ne!(rep["voice"]["audio"], reg["voice"]["audio"]);

        let del = call_tool_ok(&mut server, "delete_voice", json!({"voice": "Renamed Voice"}));
        assert_eq!(del["deleted"]["id"], json!(voice_id));
        let listed = call_tool_ok(&mut server, "list_voices", json!({}));
        assert_eq!(listed["count"], json!(0));
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn status_without_engine_still_reports() {
        let root = temp_root("noengine");
        let mut server = McpServer::new(root.clone());
        let status = call_tool_ok(&mut server, "get_status", json!({}));
        assert_eq!(status["ok"], json!(true));
        assert!(status["engine"]["error"].is_string());
        assert_eq!(status["counts"]["voices"], json!(0));
        assert_eq!(status["counts"]["models_total"], json!(models::MODELS.len()));
        let (err, _) = call_tool_raw(&mut server, "list_devices", json!({}));
        assert!(err);
        let unload = call_tool_ok(&mut server, "unload_model", json!({}));
        assert_eq!(unload["unloaded"], json!(false));
        let models = call_tool_ok(&mut server, "list_models", json!({}));
        assert_eq!(models["models"].as_array().unwrap().len(), models::MODELS.len());
        assert!(models["catalog_error"].is_string());
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn model_alias_case_and_extensions() {
        assert_eq!(map_model_alias("IRODORI-TTS-V5:Q5_K"), "irodori-tts-v5:q5_k");
        assert_eq!(map_model_alias("Q5_K"), "irodori-tts-v5:q5_k");
        assert_eq!(map_model_alias("Q8"), "irodori-tts-v5:q8_0");
        assert_eq!(map_model_alias("PDD_4"), "irodori-tts-v5-pdd4:q8_0");
        assert_eq!(map_model_alias("PDD-2Step"), "irodori-tts-v5-pdd2:q8_0");
        assert_eq!(map_model_alias("PDD-4"), "irodori-tts-v5-pdd4:q8_0");
        assert_eq!(
            ensure_extension(PathBuf::from("temp/a"), "wav"),
            PathBuf::from("temp/a.wav")
        );
        assert_eq!(
            ensure_extension(PathBuf::from("temp/a.WAV"), "wav"),
            PathBuf::from("temp/a.WAV")
        );
    }

    #[test]
    fn bundle_gap_inserts_silence_and_generation_schema() {
        let root = temp_root("bundle_gap");
        let dir = root.join("temp/cards");
        fs::create_dir_all(&dir).unwrap();
        let a = dir.join("a.wav");
        let b = dir.join("b.wav");
        audio::write_wav_pcm24(&a, &vec![0.5f32; 2400], 48_000).unwrap();
        audio::write_wav_pcm24(&b, &vec![0.4f32; 2400], 48_000).unwrap();

        let v = Voice {
            id: "a".repeat(32),
            name: "SpeakerA".to_string(),
            audio: "voices/a/ref.wav".to_string(),
            ..Default::default()
        };
        let voices = vec![v.clone()];
        store::save_voices(&root, &voices).unwrap();
        let dict = store::load_dictionary(&root);
        let mut project = Project::new();
        project.id = "b".repeat(32);
        project.name = "Gap test".to_string();
        let mut cards = Vec::new();
        for (i, p) in [&a, &b].iter().enumerate() {
            let mut c = Card::new();
            c.id = format!("{:032x}", i + 100);
            c.text = format!("line {}", i + 1);
            c.voice_id = v.id.clone();
            c.result = Some(CardResult {
                path: p.to_string_lossy().into_owned(),
                signature: String::new(),
                ..Default::default()
            });
            c.result.as_mut().unwrap().signature =
                features::card_signature(&project, i, &c, &voices, &dict);
            cards.push(c);
        }
        project.cards = cards;
        store::save_project(&root, &project).unwrap();

        let mut server = McpServer::new(root.clone());
        let out_rel = "outputs/exports/gap_test";
        let res = call_tool_ok(
            &mut server,
            "export_bundle",
            json!({"script_id": project.id, "format": "wav", "gap_seconds": 0.25, "out": out_rel}),
        );
        assert_eq!(res["gap_seconds"], json!(0.25));
        let expected_frames = 2400 + 12_000 + 2400;
        assert!((res["duration_seconds"].as_f64().unwrap() - expected_frames as f64 / 48_000.0).abs() < 1e-4);
        let out_path = root.join("outputs/exports/gap_test.wav");
        assert!(out_path.is_file(), ".wav extension must be appended");

        let mut reader = hound::WavReader::open(&out_path).unwrap();
        let samples: Vec<i32> = reader.samples::<i32>().map(|s| s.unwrap()).collect();
        assert_eq!(samples.len(), expected_frames);
        assert!(samples[100].abs() > 0, "first segment has sound");
        assert!(samples[2400..2400 + 12000].iter().all(|&s| s == 0), "gap is silent");
        assert!(samples[expected_frames - 100].abs() > 0, "second segment has sound");

        let (err, text) = call_tool_raw(
            &mut server,
            "export_bundle",
            json!({"script_id": project.id, "format": "zip", "gap_seconds": 0.2}),
        );
        assert!(err);
        assert!(text.contains("WAV and MP3 bundles"), "{text}");

        let (err, text) = call_tool_raw(
            &mut server,
            "synthesize_script",
            json!({"script_id": project.id, "generation": {"steps": 4}}),
        );
        assert!(err);
        assert!(!text.contains("Unknown argument"), "{text}");
        assert!(text.contains("reference audio not found"), "{text}");
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn mp3_schema_and_options_validation() {
        assert!(validate_tool_arguments(
            "synthesize",
            &json!({
                "text": "hi", "format": "mp3", "mp3_mode": "cbr", "mp3_bitrate_kbps": 192,
                "mp3_sample_rate": 44100, "mp3_channels": 2, "mp3_bit_reservoir": true, "mp3_joint_stereo": false
            }),
        ).is_ok());
        assert!(validate_tool_arguments("synthesize", &json!({"text": "hi", "format": "flac"})).is_err());
        assert!(validate_tool_arguments("synthesize", &json!({"text": "hi", "mp3_vbr_quality": 10})).is_err());
        assert!(validate_tool_arguments("synthesize", &json!({"text": "hi", "mp3_sample_rate": 22051})).is_err());
        assert!(validate_tool_arguments("synthesize", &json!({"text": "hi", "mp3_channels": 3})).is_err());

        assert!(validate_tool_arguments(
            "export_bundle",
            &json!({"script_id": "a".repeat(32), "format": "mp3", "mp3_mode": "vbr", "mp3_vbr_quality": 0}),
        ).is_ok());
        assert!(validate_tool_arguments(
            "export_bundle",
            &json!({"script_id": "a".repeat(32), "format": "zip"}),
        ).is_ok());
        assert!(validate_tool_arguments("export_bundle", &json!({"script_id": "a".repeat(32), "format": "flac"})).is_err());

        assert!(validate_tool_arguments(
            "synthesize_script",
            &json!({"script_id": "a".repeat(32), "output_format": "mp3"}),
        ).is_ok());
        assert!(validate_tool_arguments("synthesize_script", &json!({"script_id": "a".repeat(32), "output_format": "flac"})).is_err());

        assert!(validate_tool_arguments(
            "update_settings",
            &json!({
                "output_format": "mp3", "mp3_mode": "abr", "mp3_bitrate_kbps": 160,
                "mp3_vbr_quality": 3, "mp3_sample_rate": 32000, "mp3_channels": 2,
                "mp3_bit_reservoir": false, "mp3_joint_stereo": false
            }),
        ).is_ok());
        assert!(validate_tool_arguments("update_settings", &json!({"mp3_mode": "mp3"})).is_err());

        let settings = Settings::default();
        let o = mp3_options_from_args(&settings, &json!({"mp3_mode": "cbr", "mp3_bitrate_kbps": 320, "mp3_channels": 2})).unwrap();
        assert_eq!(o.mode, "cbr");
        assert_eq!(o.bitrate_kbps, 320);
        assert_eq!(o.channels, 2);
        assert!(mp3_options_from_args(&settings, &json!({"mp3_vbr_quality": 99})).is_err());
    }

    #[test]
    fn tag_issue_warnings_in_script_tools() {
        assert!(tag_issue_messages("[calm, measured narration]こんにちは。<soft>やさしく</soft>").is_empty());
        assert_eq!(
            tag_issue_messages("<whisper>閉じ忘れ"),
            vec!["<whisper> is not closed (by the official specification, an opening tag without its closing tag applies to the rest of the text).".to_string()]
        );
        assert_eq!(
            tag_issue_messages("</soft>だけ"),
            vec!["</soft> has no matching opening tag <soft>.".to_string()]
        );
        assert_eq!(
            tag_issue_messages("<foo>x"),
            vec!["Unsupported tag <foo>. Scoped tags are the 7 kinds <whisper> <emphasis> <soft> <fast> <slow> <stress> <forceful>.".to_string()]
        );
        assert_eq!(
            tag_issue_messages("<soft><fast>x</soft></fast>"),
            vec![
                "<fast> contains a closing </soft> (nest tags correctly).".to_string(),
                "</fast> has no matching opening tag <fast>.".to_string()
            ]
        );
        assert_eq!(
            tag_issue_messages("<soft><fast><slow>x</soft>"),
            vec![
                "<slow> contains a closing </soft> (nest tags correctly).".to_string(),
                "<fast> is not closed (by the official specification, an opening tag without its closing tag applies to the rest of the text).".to_string()
            ]
        );

        let root = temp_root("tags");
        let mut server = McpServer::new(root.clone());
        let created = call_tool_ok(
            &mut server,
            "create_script",
            json!({
                "name": "tag warnings",
                "cards": [
                    {"text": "[calm, measured narration]こんにちは。<soft>やさしく</soft>"},
                    {"text": "<whisper>閉じ忘れの文"},
                    {"text": "未知タグ <foo> の文"}
                ]
            }),
        );
        let issues = created["tag_issues"].as_array().unwrap();
        assert_eq!(issues.len(), 2);
        assert_eq!(issues[0]["ordinal"], json!(2));
        assert_eq!(issues[0]["card_id"], created["script"]["cards"][1]["id"]);
        assert_eq!(
            issues[0]["issues"][0],
            json!("<whisper> is not closed (by the official specification, an opening tag without its closing tag applies to the rest of the text).")
        );
        assert_eq!(issues[1]["ordinal"], json!(3));
        let script_id = created["script_id"].as_str().unwrap().to_string();

        let got = call_tool_ok(&mut server, "get_script", json!({"script_id": script_id}));
        assert_eq!(got["tag_issues"].as_array().unwrap().len(), 2);

        let updated = call_tool_ok(
            &mut server,
            "update_script",
            json!({"script_id": script_id, "cards": [{"text": "<soft>なおった文</soft>"}]}),
        );
        assert_eq!(updated["tag_issues"], json!([]));
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn style_and_tag_guidance_use_store_constants() {
        let root = temp_root("guides");
        let mut server = McpServer::new(root.clone());
        let init = rpc(&mut server, "initialize", json!({"protocolVersion": "2025-06-18"}));
        let instr = init["result"]["instructions"].as_str().unwrap();
        assert!(instr.contains("Voice caption = who speaks"), "{instr}");
        assert!(instr.contains("Style caption = how the text is spoken"), "{instr}");
        for tag in store::SCOPED_TAGS {
            assert!(instr.contains(&format!("<{tag}>")), "instructions missing tag <{tag}>");
        }
        assert!(instr.contains(&style_example_list()), "{instr}");
        let tools = rpc(&mut server, "tools/list", json!({}));
        let list = tools["result"]["tools"].as_array().unwrap();
        let synth = list.iter().find(|t| t["name"] == "synthesize").unwrap();
        let style_desc = synth["inputSchema"]["properties"]["style_caption"]["description"]
            .as_str()
            .unwrap();
        let text_desc = synth["inputSchema"]["properties"]["text"]["description"]
            .as_str()
            .unwrap();
        assert!(text_desc.contains(&scoped_tag_list()), "{text_desc}");
        for preset in store::STYLE_CAPTION_EXAMPLES_JA.iter().chain(store::STYLE_CAPTION_EXAMPLES_EN.iter()) {
            assert!(style_desc.contains(preset), "synthesize style_caption missing example: {preset}");
            assert!(instr.contains(preset), "instructions missing example: {preset}");
        }
        let create = list.iter().find(|t| t["name"] == "create_script").unwrap();
        let card_props = &create["inputSchema"]["properties"]["cards"]["items"]["properties"];
        let card_style = card_props["style_caption"]["description"].as_str().unwrap();
        for preset in store::STYLE_CAPTION_EXAMPLES_JA.iter().chain(store::STYLE_CAPTION_EXAMPLES_EN.iter()) {
            assert!(card_style.contains(preset), "card style_caption missing example: {preset}");
        }
        let card_text = card_props["text"]["description"].as_str().unwrap();
        assert!(card_text.contains(&scoped_tag_list()), "{card_text}");
        let _ = fs::remove_dir_all(root);
    }
}
