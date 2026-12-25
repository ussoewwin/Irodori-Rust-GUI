//! Local HTTP API + phrase-level streaming for Irodori-Rust.
//!
//! Endpoints (loopback only):
//!   GET  /healthz | /health         -> JSON health
//!   GET  /devices                   -> JSON device list
//!   GET  /v1/models                 -> JSON curated model list
//!   GET  /v1/voices                 -> JSON registered voices
//!   GET  /                          -> plain-text endpoint summary
//!   POST /v1/irodori/synthesize     -> JSON request, WAV (or PCM24) response
//!   POST /v1/audio/speech           -> OpenAI-style JSON (input/instructions/speed), same backend
//!
//! Streaming: set `"stream": true` to synthesize phrase by phrase. With
//! `response_format: "wav"` (default) the response is chunked WAV: the first chunk carries
//! a 44-byte header with unknown-length sizes (0xFFFFFFFF) followed by PCM24 frames, later
//! chunks are raw PCM24 frames. `"response_format": "pcm"` returns raw PCM24 chunks.
//! `"stream_format": "framed"` prefixes each chunk with its 4-byte big-endian length.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{json, Value};
use tiny_http::{Header, Method, Request, Response};

use crate::audio;
use crate::i18n::t;
use crate::trf;
use crate::engine::{Engine, SynthJob};
use crate::models::{self, ResolvedModel};
use crate::longtext;
use crate::store::{self, Generation, Settings, StageTiming};

struct ServerState {
    root: PathBuf,
    engine: Arc<Mutex<Engine>>,
    speech_version: String,
    devices: Vec<crate::speech::Device>,
    token: String,
}

fn hdr(key: &str, value: impl ToString) -> Header {
    Header::from_bytes(key.as_bytes(), value.to_string().as_bytes()).unwrap()
}

fn respond_json(req: Request, status: u16, value: Value) {
    let body = value.to_string();
    let response = Response::from_string(body)
        .with_status_code(status)
        .with_header(hdr("Content-Type", "application/json; charset=utf-8"))
        .with_header(hdr("Cache-Control", "no-store"))
        .with_header(hdr("X-Content-Type-Options", "nosniff"));
    let _ = req.respond(response);
}

fn respond_error(req: Request, status: u16, message: impl Into<String>) {
    respond_json(req, status, json!({"error": message.into()}));
}

fn header_value<'a>(req: &'a Request, name: &str) -> Option<&'a str> {
    req.headers()
        .iter()
        .find(|h| h.field.as_str().as_str().eq_ignore_ascii_case(name))
        .map(|h| h.value.as_str().trim())
}

fn host_header_allowed(value: &str) -> bool {
    let value = value.trim();
    if value.is_empty() {
        return false;
    }
    if value.eq_ignore_ascii_case("::1") || value.eq_ignore_ascii_case("[::1]") {
        return true;
    }
    if let Some(rest) = value.strip_prefix('[') {
        let Some((host, tail)) = rest.split_once(']') else {
            return false;
        };
        if !host.eq_ignore_ascii_case("::1") {
            return false;
        }
        if tail.is_empty() {
            return true;
        }
        return tail
            .strip_prefix(':')
            .map(|port| !port.is_empty() && port.chars().all(|c| c.is_ascii_digit()))
            .unwrap_or(false);
    }
    let (host, port) = match value.rsplit_once(':') {
        Some((host, port)) => (host, Some(port)),
        None => (value, None),
    };
    if let Some(port) = port {
        if port.is_empty() || !port.chars().all(|c| c.is_ascii_digit()) {
            return false;
        }
    }
    host.eq_ignore_ascii_case("127.0.0.1") || host.eq_ignore_ascii_case("localhost")
}

fn origin_allowed(value: &str) -> bool {
    let value = value.trim();
    let Some(rest) = value.strip_prefix("http://") else {
        return false;
    };
    let authority = rest.split('/').next().unwrap_or("");
    host_header_allowed(authority)
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b) {
        diff |= x ^ y;
    }
    diff == 0
}

fn token_candidates(authorization: Option<&str>, x_token: Option<&str>) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(value) = authorization {
        if let Some((scheme, rest)) = value.trim().split_once(' ') {
            let token = rest.trim();
            if scheme.eq_ignore_ascii_case("Bearer") && !token.is_empty() {
                out.push(token.to_string());
            }
        }
    }
    if let Some(value) = x_token {
        let token = value.trim();
        if !token.is_empty() {
            out.push(token.to_string());
        }
    }
    out
}

fn authorized(req: &Request, token: &str) -> bool {
    let expected = token.as_bytes();
    let candidates = token_candidates(
        header_value(req, "Authorization"),
        header_value(req, "X-Irodori-Token"),
    );
    let mut ok = false;
    for candidate in candidates {
        if constant_time_eq(candidate.as_bytes(), expected) {
            ok = true;
        }
    }
    ok
}

fn validate_origin(req: &Request) -> Result<(), (u16, String)> {
    match header_value(req, "Host") {
        Some(host) if host_header_allowed(host) => {}
        _ => {
            return Err((
                403,
                "Forbidden: Host header must be loopback (127.0.0.1, localhost, or ::1).".to_string(),
            ))
        }
    }
    if let Some(origin) = header_value(req, "Origin") {
        if origin.is_empty() || !origin_allowed(origin) {
            return Err((403, "Forbidden: cross-origin requests are not allowed.".to_string()));
        }
    }
    Ok(())
}

fn respond_unauthorized(req: Request) {
    let body = json!({"error": "Unauthorized: send 'Authorization: Bearer <token>' or 'X-Irodori-Token: <token>'."}).to_string();
    let response = Response::from_string(body)
        .with_status_code(401)
        .with_header(hdr("Content-Type", "application/json; charset=utf-8"))
        .with_header(hdr("Cache-Control", "no-store"))
        .with_header(hdr("WWW-Authenticate", "Bearer"))
        .with_header(hdr("X-Content-Type-Options", "nosniff"));
    let _ = req.respond(response);
}

#[cfg(windows)]
fn fill_random(buf: &mut [u8]) -> bool {
    #[link(name = "bcrypt")]
    extern "system" {
        fn BCryptGenRandom(
            h_algorithm: *mut core::ffi::c_void,
            pb_buffer: *mut u8,
            cb_buffer: u32,
            dw_flags: u32,
        ) -> i32;
    }
    const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 0x0000_0002;
    unsafe {
        BCryptGenRandom(
            std::ptr::null_mut(),
            buf.as_mut_ptr(),
            buf.len() as u32,
            BCRYPT_USE_SYSTEM_PREFERRED_RNG,
        ) == 0
    }
}

#[cfg(not(windows))]
fn fill_random(buf: &mut [u8]) -> bool {
    use std::io::Read;
    match std::fs::File::open("/dev/urandom") {
        Ok(mut file) => file.read_exact(buf).is_ok(),
        Err(_) => false,
    }
}

fn generate_token() -> Result<String, String> {
    let mut bytes = [0u8; 32];
    if !fill_random(&mut bytes) {
        return Err("Failed to generate a secure authentication token.".to_string());
    }
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut token = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        token.push(HEX[(b >> 4) as usize] as char);
        token.push(HEX[(b & 0x0f) as usize] as char);
    }
    Ok(token)
}

fn read_body_json(req: &mut Request) -> Result<Value, (u16, String)> {
    const MAX_BODY: usize = 1024 * 1024;
    let mut reader = req.as_reader().take(MAX_BODY as u64 + 1);
    let mut buf = Vec::new();
    reader
        .read_to_end(&mut buf)
        .map_err(|e| (400, format!("Request body could not be read: {e}")))?;
    if buf.len() > MAX_BODY {
        return Err((413, "Request body is too large (max 1 MiB).".to_string()));
    }
    if buf.is_empty() {
        return Err((400, "Request body is empty (expected JSON).".to_string()));
    }
    serde_json::from_slice(&buf).map_err(|e| (400, format!("Invalid JSON: {e}")))
}

struct ParsedRequest {
    text: String,
    model: ResolvedModel,
    device: String,
    voice_caption: String,
    style_caption: String,
    reference_audio: Option<PathBuf>,
    reference_wavs: Vec<PathBuf>,
    ref_embed: Option<PathBuf>,
    ref_normalize_db: Option<f64>,
    ref_keep_loudness: bool,
    extract_ref_voice: bool,
    continuation_wav: Option<PathBuf>,
    original_text: Option<String>,
    generation: Generation,
    codec_decoder: String,
    speed: f32,
    response_format: String,
    mp3_opts: audio::Mp3Options,
    stream: bool,
    framed: bool,
    chunk_pause_seconds: f32,
}

fn field<'a>(body: &'a Value, extra: Option<&'a Value>, key: &str) -> Option<&'a Value> {
    body.get(key)
        .filter(|v| !v.is_null())
        .or_else(|| extra.and_then(|o| o.get(key)).filter(|v| !v.is_null()))
}

fn as_string(value: Option<&Value>, name: &str) -> Result<Option<String>, String> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        _ => Err(format!("Field '{name}' must be a string.")),
    }
}

fn as_f64(value: Option<&Value>, name: &str) -> Result<Option<f64>, String> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => n
            .as_f64()
            .map(Some)
            .ok_or_else(|| format!("Field '{name}' must be a number.")),
        Some(Value::String(s)) => s
            .trim()
            .parse::<f64>()
            .map(Some)
            .map_err(|_| format!("Field '{name}' must be a number.")),
        _ => Err(format!("Field '{name}' must be a number.")),
    }
}

fn as_i64(value: Option<&Value>, name: &str) -> Result<Option<i64>, String> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => n
            .as_i64()
            .map(Some)
            .ok_or_else(|| format!("Field '{name}' must be an integer.")),
        Some(Value::String(s)) => s
            .trim()
            .parse::<i64>()
            .map(Some)
            .map_err(|_| format!("Field '{name}' must be an integer.")),
        _ => Err(format!("Field '{name}' must be an integer.")),
    }
}

fn as_flag(value: Option<&Value>, name: &str) -> Result<bool, String> {
    match value {
        None | Some(Value::Null) => Ok(false),
        Some(Value::Bool(b)) => Ok(*b),
        Some(Value::Number(n)) => Ok(n.as_i64().unwrap_or(0) != 0),
        Some(Value::String(s)) => Ok(matches!(s.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes")),
        _ => Err(format!("Field '{name}' must be a boolean.")),
    }
}

fn path_field(root: &Path, value: Option<&Value>, name: &str) -> Result<Option<PathBuf>, String> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Array(items)) => {
            if items.is_empty() {
                return Ok(None);
            }
            if items.len() > 1 {
                return Err(format!("Field '{name}' accepts at most one audio path."));
            }
            path_field(root, items.first(), name)
        }
        Some(Value::String(s)) if s.trim().is_empty() => Ok(None),
        Some(Value::String(s)) => {
            let p = PathBuf::from(s);
            Ok(Some(if p.is_absolute() { p } else { root.join(p) }))
        }
        _ => Err(format!("Field '{name}' must be a path string.")),
    }
}

fn parse_generation(body: &Value, extra: Option<&Value>) -> Result<Generation, String> {
    let mut g = Generation::default();
    let set_f = |target: &mut f64, key: &str| -> Result<(), String> {
        if let Some(v) = as_f64(field(body, extra, key), key)? {
            *target = v;
        }
        Ok(())
    };
    set_f(&mut g.duration_scale, "duration_scale")?;
    set_f(&mut g.cfg_scale_text, "cfg_scale_text")?;
    set_f(&mut g.cfg_scale_speaker, "cfg_scale_speaker")?;
    set_f(&mut g.cfg_scale_voice, "cfg_scale_voice")?;
    set_f(&mut g.cfg_scale_style, "cfg_scale_style")?;
    set_f(&mut g.cfg_scale_tag, "cfg_scale_tag")?;
    set_f(&mut g.cfg_min_t, "cfg_min_t")?;
    set_f(&mut g.cfg_max_t, "cfg_max_t")?;
    set_f(&mut g.cfg_min_t_voice, "cfg_min_t_voice")?;
    set_f(&mut g.cfg_min_t_style, "cfg_min_t_style")?;
    set_f(&mut g.cfg_min_t_tag, "cfg_min_t_tag")?;
    set_f(&mut g.sway_coeff, "sway_coeff")?;
    if let Some(s) = as_string(field(body, extra, "cfg_guidance_mode"), "cfg_guidance_mode")? {
        g.cfg_guidance_mode = s;
    }
    if let Some(s) = as_string(field(body, extra, "t_schedule_mode"), "t_schedule_mode")? {
        g.t_schedule_mode = s;
    }
    if let Some(s) = as_string(field(body, extra, "speaker_uncond_mode"), "speaker_uncond_mode")? {
        g.speaker_uncond_mode = s;
    }
    let steps = as_i64(field(body, extra, "steps"), "steps")?.or(as_i64(field(body, extra, "num_steps"), "num_steps")?);
    if let Some(v) = steps {
        g.steps = Some(v);
    }
    if let Some(v) = as_i64(field(body, extra, "seed"), "seed")? {
        g.seed = Some(v);
    }
    if let Some(v) = as_f64(field(body, extra, "seconds"), "seconds")? {
        g.seconds = Some(v);
    }
    if let Some(v) = as_f64(field(body, extra, "max_seconds"), "max_seconds")? {
        g.max_seconds = Some(v);
    }
    if let Some(v) = field(body, extra, "split_long_text") {
        g.split_long_text = as_flag(Some(v), "split_long_text")?;
    }
    if let Some(v) = as_f64(field(body, extra, "max_ref_seconds"), "max_ref_seconds")? {
        g.max_ref_seconds = Some(v);
    }
    if let Some(v) = as_i64(field(body, extra, "max_text_len"), "max_text_len")? {
        if v <= 0 {
            return Err("max_text_len must be a positive integer.".to_string());
        }
        g.max_text_len = Some(v as usize);
    }
    if let Some(v) = as_i64(field(body, extra, "max_voice_len"), "max_voice_len")? {
        if v <= 0 {
            return Err("max_voice_len must be a positive integer.".to_string());
        }
        g.max_voice_len = Some(v as usize);
    }
    if let Some(v) = as_i64(field(body, extra, "max_style_len"), "max_style_len")? {
        if v <= 0 {
            return Err("max_style_len must be a positive integer.".to_string());
        }
        g.max_style_len = Some(v as usize);
    }
    if let Some(v) = as_f64(field(body, extra, "speaker_kv_scale"), "speaker_kv_scale")? {
        g.speaker_kv_scale = Some(v);
    }
    if let Some(v) = as_f64(field(body, extra, "speaker_kv_min_t"), "speaker_kv_min_t")? {
        g.speaker_kv_min_t = Some(v);
    }
    if let Some(v) = as_i64(field(body, extra, "speaker_kv_max_layers"), "speaker_kv_max_layers")? {
        g.speaker_kv_max_layers = Some(v);
    }
    if let Some(v) = as_f64(field(body, extra, "truncation_factor"), "truncation_factor")? {
        g.truncation_factor = Some(v);
    }
    if let Some(v) = as_f64(field(body, extra, "rescale_k"), "rescale_k")? {
        g.rescale_k = Some(v);
    }
    if let Some(v) = as_f64(field(body, extra, "rescale_sigma"), "rescale_sigma")? {
        g.rescale_sigma = Some(v);
    }
    if let Some(v) = field(body, extra, "trim_tail") {
        g.trim_tail = as_flag(Some(v), "trim_tail")?;
    } else if let Some(v) = field(body, extra, "keep_tail") {
        g.trim_tail = !as_flag(Some(v), "keep_tail")?;
    }
    if let Some(v) = as_i64(field(body, extra, "tail_window_size"), "tail_window_size")? {
        g.tail_window_size = v;
    }
    if let Some(v) = as_f64(field(body, extra, "tail_std_threshold"), "tail_std_threshold")? {
        g.tail_std_threshold = v;
    }
    if let Some(v) = as_f64(field(body, extra, "tail_mean_threshold"), "tail_mean_threshold")? {
        g.tail_mean_threshold = v;
    }
    g.validate()?;
    Ok(g)
}

fn map_model_alias(raw: &str) -> String {
    models::map_model_alias(raw)
}

fn parse_request(root: &Path, body: &Value) -> Result<ParsedRequest, String> {
    let obj = body
        .as_object()
        .ok_or_else(|| "Request body must be a JSON object.".to_string())?;
    let extra = obj.get("irodori").filter(|v| v.is_object());
    let settings = Settings::load(root);

    let raw_text = as_string(field(body, extra, "text"), "text")?
        .or(as_string(field(body, extra, "input"), "input")?)
        .unwrap_or_default();
    let text = raw_text.trim().to_string();
    if text.is_empty() || text.chars().count() > 200_000 {
        return Err("Field 'text' (or 'input') must be 1-200000 characters.".to_string());
    }

    let checkpoint_raw = as_string(field(body, extra, "checkpoint"), "checkpoint")?;
    let model_raw = checkpoint_raw.clone().or(as_string(field(body, extra, "model"), "model")?);
    let mut model_id = match model_raw.as_deref() {
        Some(m) if !m.trim().is_empty() => map_model_alias(m),
        _ => models::DEFAULT_MODEL_ID.to_string(),
    };
    let model_explicit = model_raw.is_some();

    let voice_caption =
        as_string(field(body, extra, "voice_caption"), "voice_caption")?.unwrap_or_default();
    let mut style_caption = as_string(field(body, extra, "style_caption"), "style_caption")?
        .or(as_string(field(body, extra, "instructions"), "instructions")?)
        .unwrap_or_default();
    let mut reference_wavs: Vec<PathBuf> = Vec::new();
    if let Some(Value::Array(arr)) = field(body, extra, "ref_wavs") {
        for item in arr {
            if let Some(p) = path_field(root, Some(item), "ref_wavs")? {
                reference_wavs.push(p);
            }
        }
    }
    let mut reference_audio = match field(body, extra, "reference_audio") {
        Some(Value::Array(arr)) if arr.len() > 1 => {
            for item in arr {
                if let Some(p) = path_field(root, Some(item), "reference_audio")? {
                    reference_wavs.push(p);
                }
            }
            None
        }
        other => path_field(root, other, "reference_audio")?,
    };
    if reference_audio.is_none() && reference_wavs.is_empty() {
        reference_audio = path_field(root, field(body, extra, "ref_wav"), "ref_wav")?;
    }
    let ref_embed = path_field(root, field(body, extra, "ref_embed"), "ref_embed")?;
    let (ref_normalize_db, ref_keep_loudness) = match field(body, extra, "ref_normalize_db") {
        None => (None, false),
        Some(Value::String(s)) if matches!(s.trim().to_ascii_lowercase().as_str(), "none" | "null" | "off" | "disable" | "disabled") => (None, true),
        Some(v) => (as_f64(Some(v), "ref_normalize_db")?, false),
    };
    let explicit_reference_audio = reference_audio.clone();

    let voice_key = as_string(field(body, extra, "voice_id"), "voice_id")?
        .or(as_string(field(body, extra, "voice"), "voice")?)
        .or(as_string(field(body, extra, "speaker"), "speaker")?);
    if let Some(key) = voice_key {
        let key = key.trim();
        if !key.is_empty() && !matches!(key.to_ascii_lowercase().as_str(), "none" | "default" | "alloy" | "nova" | "shimmer" | "echo" | "fable" | "onyx") {
            let voices = store::load_voices(root);
            if let Some(v) = voices.iter().find(|v| v.id == key || v.name == key) {
                reference_audio = Some(root.join(&v.audio));
                if !model_explicit {
                    model_id = v.model.clone();
                }
                if style_caption.trim().is_empty() {
                    style_caption = v.style().to_string();
                }
            } else {
                return Err(format!("Voice not found: {key}. Register it in the app first."));
            }
        }
    }

    let spec = models::resolve_model(root, &model_id)
        .ok_or_else(|| format!("Invalid model: {model_id}"))?;
    let has_any_ref = reference_audio.is_some() || !reference_wavs.is_empty() || ref_embed.is_some();
    if has_any_ref && !voice_caption.trim().is_empty() {
        return Err("Cannot combine reference audio and voice_caption.".to_string());
    }
    if !voice_caption.trim().is_empty() && !spec.supports_voice_design {
        return Err(format!("Model '{}' does not support voice_caption (voice design).", spec.id));
    }
    if let Some(path) = &reference_audio {
        if !path.is_file() {
            return Err(format!("Reference audio not found: {}", path.display()));
        }
    }
    for path in &reference_wavs {
        if !path.is_file() {
            return Err(format!("Reference audio not found: {}", path.display()));
        }
    }
    if let Some(path) = &ref_embed {
        if !path.is_file() {
            return Err(format!("Speaker embedding not found: {}", path.display()));
        }
    }

    let continuation_wav =
        path_field(root, field(body, extra, "continuation_wav"), "continuation_wav")?;
    if let Some(path) = &continuation_wav {
        if !path.is_file() {
            return Err(format!("Continuation audio not found: {}", path.display()));
        }
    }
    let original_text = as_string(field(body, extra, "original_text"), "original_text")?;
    if continuation_wav.is_some() && original_text.as_deref().unwrap_or("").trim().is_empty() {
        return Err("continuation_wav requires original_text.".to_string());
    }

    let generation = parse_generation(body, extra)?;

    let codec_decoder = as_string(field(body, extra, "codec_decoder"), "codec_decoder")?
        .unwrap_or_else(|| settings.codec_decoder.clone());
    if !matches!(codec_decoder.as_str(), "original" | "w768-48k" | "w384-48k") {
        return Err("codec_decoder must be one of: original, w768-48k, w384-48k.".to_string());
    }

    let device = as_string(field(body, extra, "device"), "device")?
        .unwrap_or_else(|| settings.device.clone());
    if !store::is_valid_device_setting(&device) {
        return Err("Invalid device.".to_string());
    }

    let speed = as_f64(field(body, extra, "speed"), "speed")?
        .or(as_f64(field(body, extra, "speed_factor"), "speed_factor")?)
        .unwrap_or(1.0);
    if !speed.is_finite() || !(0.75..=1.5).contains(&speed) {
        return Err("speed must be between 0.75 and 1.5.".to_string());
    }

    let response_format = as_string(body.get("response_format"), "response_format")?
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    let response_format = if response_format.is_empty() {
        "wav".to_string()
    } else {
        response_format
    };
    if !matches!(response_format.as_str(), "wav" | "pcm" | "mp3") {
        return Err("response_format must be 'wav', 'pcm' or 'mp3'.".to_string());
    }

    let stream = as_flag(body.get("stream"), "stream")?
        || as_flag(body.get("stream_mode"), "stream_mode")?
        || as_flag(body.get("streaming_mode"), "streaming_mode")?;
    let framed = as_string(body.get("stream_format"), "stream_format")?
        .map(|s| s.eq_ignore_ascii_case("framed"))
        .unwrap_or(false);

    let mut mp3_opts = audio::Mp3Options::from_settings(&settings);
    if let Some(v) = as_string(field(body, extra, "mp3_mode"), "mp3_mode")? {
        mp3_opts.mode = v.trim().to_ascii_lowercase();
    }
    if let Some(v) = as_i64(field(body, extra, "mp3_bitrate_kbps"), "mp3_bitrate_kbps")? {
        if !(0..=u32::MAX as i64).contains(&v) {
            return Err("mp3_bitrate_kbps must be a non-negative integer.".to_string());
        }
        mp3_opts.bitrate_kbps = v as u32;
    }
    if let Some(v) = as_i64(field(body, extra, "mp3_vbr_quality"), "mp3_vbr_quality")? {
        if !(0..=u8::MAX as i64).contains(&v) {
            return Err("mp3_vbr_quality must be between 0 and 9.".to_string());
        }
        mp3_opts.vbr_quality = v as u8;
    }
    if let Some(v) = as_i64(field(body, extra, "mp3_sample_rate"), "mp3_sample_rate")? {
        if !(0..=u32::MAX as i64).contains(&v) {
            return Err("mp3_sample_rate must be a non-negative integer (0 = source rate).".to_string());
        }
        mp3_opts.sample_rate = v as u32;
    }
    if let Some(v) = as_i64(field(body, extra, "mp3_channels"), "mp3_channels")? {
        if !(0..=u32::MAX as i64).contains(&v) {
            return Err("mp3_channels must be 1 or 2.".to_string());
        }
        mp3_opts.channels = v as u32;
    }
    if let Some(v) = field(body, extra, "mp3_bit_reservoir") {
        mp3_opts.bit_reservoir = as_flag(Some(v), "mp3_bit_reservoir")?;
    }
    if let Some(v) = field(body, extra, "mp3_joint_stereo") {
        mp3_opts.joint_stereo = as_flag(Some(v), "mp3_joint_stereo")?;
    }
    mp3_opts.validate()?;

    let chunk_pause_seconds = as_f64(field(body, extra, "chunk_pause_seconds"), "chunk_pause_seconds")?
        .unwrap_or(settings.chunk_pause_seconds as f64) as f32;
    if !chunk_pause_seconds.is_finite() || !(0.0..=2.0).contains(&chunk_pause_seconds) {
        return Err("chunk_pause_seconds must be between 0.0 and 2.0.".to_string());
    }

    Ok(ParsedRequest {
        text,
        model: spec,
        device,
        voice_caption: voice_caption.trim().to_string(),
        style_caption: style_caption.trim().to_string(),
        extract_ref_voice: {
            let has_voice_override = reference_audio.is_some() && explicit_reference_audio.is_none()
                || field(body, extra, "voice_id").is_some() || field(body, extra, "voice").is_some();
            if reference_audio.is_some() && !has_voice_override || (reference_audio.is_some() && field(body, extra, "extract_voice").is_some()) {
                match field(body, extra, "extract_voice") {
                    Some(v) => as_flag(Some(v), "extract_voice")?,
                    None => explicit_reference_audio.as_deref().map(crate::vocal_extract::default_extract_for_source).unwrap_or(false),
                }
            } else {
                false
            }
        },
        reference_audio,
        reference_wavs,
        ref_embed,
        ref_normalize_db,
        ref_keep_loudness,
        continuation_wav,
        original_text,
        generation,
        codec_decoder,
        speed: speed as f32,
        response_format,
        mp3_opts,
        stream,
        framed,
        chunk_pause_seconds,
    })
}

fn apply_speed(root: &Path, samples: &[f32], sample_rate: u32, speed: f32) -> Result<Vec<f32>, String> {
    if (speed - 1.0).abs() < 1e-6 {
        return Ok(samples.to_vec());
    }
    let tmp = root.join("temp").join(format!("api_{}.wav", &store::uid()[..12]));
    audio::write_wav_pcm24(&tmp, samples, sample_rate)?;
    let changed = match audio::change_speed(root, &tmp, speed) {
        Ok(p) => p,
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }
    };
    let result = audio::read_wav_mono(&changed);
    let _ = std::fs::remove_file(&tmp);
    if changed != tmp {
        let _ = std::fs::remove_file(&changed);
    }
    result.map(|(s, _)| s)
}

fn segment_phrases(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let stops = "。！？!?；;\n";
    let commas = "、，,";
    let quotes = "」』”\"";
    let mut phrases = Vec::new();
    let mut start = 0usize;
    while start < chars.len() {
        if chars[start].is_whitespace() {
            start += 1;
            continue;
        }
        let mut end = start;
        let mut limit_hit = false;
        while end < chars.len() && end - start < 40 {
            let c = chars[end];
            let next = chars.get(end + 1).copied();
            end += 1;
            if stops.contains(c) {
                while chars.get(end).map(|c| stops.contains(*c)).unwrap_or(false) {
                    end += 1;
                }
                while chars.get(end).map(|c| quotes.contains(*c)).unwrap_or(false) {
                    end += 1;
                }
                break;
            }
            if commas.contains(c)
                && end - start >= 6
                && !next.map(|c| c.is_ascii_digit()).unwrap_or(false)
            {
                break;
            }
            if end - start >= 40 {
                limit_hit = true;
            }
        }
        if end < chars.len() && limit_hit {
            if let Some(pos) = (start + 12..end).rev().find(|&i| chars[i] == ' ') {
                end = pos + 1;
            }
        }
        let phrase: String = chars[start..end].iter().collect();
        let trimmed = phrase.trim();
        if !trimmed.is_empty() && trimmed.chars().any(|c| c.is_alphanumeric()) {
            phrases.push(trimmed.to_string());
        }
        start = end;
    }
    phrases
}

fn make_job(parsed: &ParsedRequest, text: &str) -> SynthJob {
    SynthJob {
        text: text.to_string(),
        model_id: parsed.model.id.to_string(),
        device: parsed.device.clone(),
        voice_caption: parsed.voice_caption.clone(),
        style_caption: parsed.style_caption.clone(),
        reference_wav: parsed.reference_audio.clone(),
        reference_wavs: parsed.reference_wavs.clone(),
        ref_embed: parsed.ref_embed.clone(),
        ref_normalize_db: parsed.ref_normalize_db,
        ref_keep_loudness: parsed.ref_keep_loudness,
        max_ref_seconds: parsed.generation.max_ref_seconds,
        extract_ref_voice: parsed.extract_ref_voice,
        continuation_wav: parsed.continuation_wav.clone(),
        original_text: parsed.original_text.clone(),
        generation: parsed.generation.clone(),
        codec_decoder: parsed.codec_decoder.clone(),
        seed: None,
        max_seconds: parsed.generation.max_seconds.unwrap_or(parsed.model.max_seconds),
        chunk_pause_seconds: parsed.chunk_pause_seconds,
    }
}

fn synthesize_text(
    state: &ServerState,
    parsed: &ParsedRequest,
    text: &str,
) -> Result<(Vec<f32>, u32, i64, Vec<StageTiming>), String> {
    let job = make_job(parsed, text);
    let cancel = Arc::new(AtomicBool::new(false));
    let mut engine = state
        .engine
        .lock()
        .map_err(|e| trf!("エンジンのロックに失敗しました: {}", e))?;
    let (out, _chunks) = longtext::synthesize_auto_joined(&mut engine, &state.root, &job.text, &job, None, "", 0.0, 1.0, cancel)?;
    Ok((out.audio, out.sample_rate, out.seed, out.timings))
}

fn handle_oneshot(req: Request, state: &ServerState, parsed: ParsedRequest) {
    let (samples, sample_rate, seed, timings) = match synthesize_text(state, &parsed, &parsed.text) {
        Ok(v) => v,
        Err(e) => {
            respond_error(req, 500, e);
            return;
        }
    };
    let samples = match apply_speed(&state.root, &samples, sample_rate, parsed.speed) {
        Ok(s) => s,
        Err(e) => {
            respond_error(req, 500, e);
            return;
        }
    };
    let (bytes, mime, out_sr) = match parsed.response_format.as_str() {
        "wav" => (audio::wav_bytes_pcm24(&samples, sample_rate), "audio/wav", sample_rate),
        "mp3" => match audio::encode_mp3_to_bytes(&state.root, &samples, sample_rate, &parsed.mp3_opts) {
            Ok((b, sr)) => (b, "audio/mpeg", sr),
            Err(e) => {
                respond_error(req, 500, e);
                return;
            }
        },
        _ => (audio::pcm24_bytes(&samples), "audio/pcm", sample_rate),
    };
    let timings_hdr = timings
        .iter()
        .map(|t| format!("{}={:.1}", t.stage, t.ms))
        .collect::<Vec<_>>()
        .join(",");
    let response = Response::from_data(bytes)
        .with_status_code(200)
        .with_header(hdr("Content-Type", mime))
        .with_header(hdr("X-Sample-Rate", out_sr))
        .with_header(hdr("X-TTS-Seed", seed))
        .with_header(hdr("X-Irodori-Timings", timings_hdr))
        .with_header(hdr("Cache-Control", "no-store"))
        .with_header(hdr("X-Content-Type-Options", "nosniff"));
    let _ = req.respond(response);
}

fn encode_packet(
    samples: &[f32],
    sample_rate: u32,
    index: usize,
    total: usize,
    wav: bool,
    framed: bool,
) -> Vec<u8> {
    let mut bytes = if wav {
        audio::wav_bytes_pcm24(samples, sample_rate)
    } else {
        audio::pcm24_bytes(samples)
    };
    if wav && !framed {
        if index != 0 {
            bytes.drain(..44);
        } else if total > 1 {
            bytes[4..8].fill(0xFF);
            bytes[40..44].fill(0xFF);
        }
    }
    if framed {
        let mut out = Vec::with_capacity(4 + bytes.len());
        out.extend_from_slice(&(bytes.len() as u32).to_be_bytes());
        out.extend_from_slice(&bytes);
        out
    } else {
        bytes
    }
}

fn handle_stream(req: Request, state: &ServerState, parsed: ParsedRequest) {
    if (parsed.speed - 1.0).abs() > 1e-6 {
        respond_error(req, 400, "speed is not supported with stream=true.".to_string());
        return;
    }
    if parsed.response_format == "mp3" {
        respond_error(req, 400, "response_format 'mp3' is not supported with stream=true.".to_string());
        return;
    }
    let phrases = segment_phrases(&parsed.text);
    if phrases.is_empty() {
        respond_error(req, 400, "No spoken phrases found in text.".to_string());
        return;
    }
    if phrases.len() > 128 {
        respond_error(req, 400, format!("Too many phrases for streaming ({} > 128).", phrases.len()));
        return;
    }
    if phrases.len() > 1 && (parsed.generation.seconds.is_some() || parsed.continuation_wav.is_some()) {
        respond_error(
            req,
            400,
            "Whole-text 'seconds' or 'continuation_wav' requires non-streaming (stream=false).".to_string(),
        );
        return;
    }
    // Synthesize the first phrase before sending headers so early failures return JSON.
    let (first_samples, sample_rate, seed, _timings) = match synthesize_text(state, &parsed, &phrases[0]) {
        Ok(v) => v,
        Err(e) => {
            respond_error(req, 500, e);
            return;
        }
    };
    let wav = parsed.response_format == "wav";
    let total = phrases.len();
    let mime = if parsed.framed {
        "application/octet-stream"
    } else if wav {
        "audio/wav"
    } else {
        "audio/pcm"
    };
    let mut writer = req.into_writer();
    let header = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: {mime}\r\nX-Sample-Rate: {sample_rate}\r\nX-TTS-Segments: {total}\r\nX-TTS-Seed: {seed}\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
    );
    if writer.write_all(header.as_bytes()).is_err() {
        return;
    }
    let write_chunk = |writer: &mut Box<dyn Write + Send>, bytes: &[u8]| -> bool {
        if bytes.is_empty() {
            return true;
        }
        if write!(writer, "{:X}\r\n", bytes.len()).is_err() {
            return false;
        }
        if writer.write_all(bytes).is_err() || writer.write_all(b"\r\n").is_err() {
            return false;
        }
        writer.flush().is_ok()
    };
    let first = encode_packet(&first_samples, sample_rate, 0, total, wav, parsed.framed);
    if !write_chunk(&mut writer, &first) {
        return;
    }
    for (index, phrase) in phrases.iter().enumerate().skip(1) {
        match synthesize_text(state, &parsed, phrase) {
            Ok((samples, sr, _, _)) => {
                let packet = encode_packet(&samples, sr, index, total, wav, parsed.framed);
                if !write_chunk(&mut writer, &packet) {
                    return;
                }
            }
            Err(_) => break,
        }
    }
    let _ = writer.write_all(b"0\r\n\r\n");
    let _ = writer.flush();
}

fn handle_synth(mut req: Request, state: &ServerState) {
    let body = match read_body_json(&mut req) {
        Ok(v) => v,
        Err((status, msg)) => {
            respond_error(req, status, msg);
            return;
        }
    };
    let parsed = match parse_request(&state.root, &body) {
        Ok(p) => p,
        Err(e) => {
            respond_error(req, 400, e);
            return;
        }
    };
    if parsed.stream {
        handle_stream(req, state, parsed);
    } else {
        handle_oneshot(req, state, parsed);
    }
}

fn handle_request(mut req: Request, state: &ServerState) {
    if let Err((status, message)) = validate_origin(&req) {
        respond_error(req, status, message);
        return;
    }
    if !authorized(&req, &state.token) {
        respond_unauthorized(req);
        return;
    }
    let path = req
        .url()
        .split('?')
        .next()
        .unwrap_or("/")
        .to_string();
    let is_get = matches!(req.method(), Method::Get | Method::Head);
    let is_post = matches!(req.method(), Method::Post);

    if is_get {
        match path.as_str() {
            "/" => {
                let info = "Irodori-Rust local HTTP API\n\nEvery request requires a loopback Host header and the authentication token.\n  Host: 127.0.0.1 / localhost / ::1 (optional port)\n  Authorization: Bearer <token>   (or X-Irodori-Token: <token>)\nThe token is shown in the GUI Settings (Local HTTP API) and printed by `irodori-rust serve`.\n\nGET  /healthz\nGET  /devices\nGET  /v1/models\nGET  /v1/voices\nPOST /v1/irodori/synthesize\nPOST /v1/audio/speech\n\nPOST /v1/irodori/synthesize JSON example:\n{\n  \"text\": \"こんにちは。今日はいい天気ですね。\",\n  \"model\": \"irodori-tts-v5:q5_k\",\n  \"voice\": \"<registered voice name or id>\",\n  \"style_caption\": \"落ち着いたナレーション\",\n  \"seed\": 42,\n  \"response_format\": \"wav\",\n  \"stream\": false\n}\n\nPOST /v1/audio/speech JSON example (OpenAI-compatible):\n{\n  \"model\": \"irodori-tts-v5:q5_k\",\n  \"input\": \"こんにちは。\",\n  \"voice\": \"<registered voice name or id>\",\n  \"instructions\": \"明るく元気に\",\n  \"speed\": 1.0,\n  \"response_format\": \"wav\"\n}\n\nStreaming: \"stream\": true returns chunked WAV (or PCM24 with response_format=pcm). MP3: set response_format=\"mp3\" (stream=false) with optional mp3_mode (vbr/cbr/abr), mp3_bitrate_kbps, mp3_vbr_quality (0-9), mp3_sample_rate (0=source), mp3_channels (1|2), mp3_bit_reservoir, mp3_joint_stereo.\n";
                let resp = Response::from_string(info)
                    .with_status_code(200)
                    .with_header(hdr("Content-Type", "text/plain; charset=utf-8"));
                let _ = req.respond(resp);
            }
            "/healthz" | "/health" => respond_json(
                req,
                200,
                json!({
                    "status": "healthy",
                    "version": env!("CARGO_PKG_VERSION"),
                    "speech_cpp": state.speech_version,
                    "models": "standard v5 / v5-MF / PDD-4 / PDD-2",
                }),
            ),
            "/devices" => {
                let devices: Vec<Value> = state
                    .devices
                    .iter()
                    .map(|d| {
                        json!({
                            "name": d.name,
                            "kind": d.kind,
                            "description": d.description.trim(),
                            "total_bytes": d.total_bytes,
                            "free_bytes": d.free_bytes,
                        })
                    })
                    .collect();
                respond_json(req, 200, json!({"devices": devices}));
            }
            "/v1/models" => {
                let (statuses, _err) = models::all_statuses(&state.root);
                let data: Vec<Value> = statuses
                    .iter()
                    .map(|s| {
                        json!({
                            "id": s.spec.id,
                            "object": "model",
                            "owned_by": "irodori-rust",
                            "name": s.spec.name,
                            "steps": s.spec.steps,
                            "quant": s.spec.quant,
                            "size_bytes": s.size_bytes,
                            "fetched": s.fetched,
                            "supports_voice_design": s.spec.supports_voice_design,
                            "supports_cfg": s.spec.supports_cfg,
                        })
                    })
                    .collect();
                respond_json(req, 200, json!({"object": "list", "data": data}));
            }
            "/v1/voices" => {
                let voices = store::load_voices(&state.root);
                let data: Vec<Value> = voices
                    .iter()
                    .map(|v| {
                        json!({
                            "id": v.id,
                            "name": v.name,
                            "model": v.model,
                            "style_caption": v.style(),
                            "audio": v.audio,
                        })
                    })
                    .collect();
                respond_json(req, 200, json!({"object": "list", "data": data}));
            }
            _ => respond_error(req, 404, format!("Not found: {path}")),
        }
        return;
    }

    if is_post && matches!(path.as_str(), "/v1/irodori/synthesize" | "/v1/audio/speech" | "/") {
        handle_synth(req, state);
        return;
    }
    let _ = &mut req;
    respond_error(req, 404, format!("Not found: {path}"));
}

/// Start the local HTTP API on a loopback address. Returns the bound address and a cancel flag.
pub fn start_server(
    root: PathBuf,
    engine: Arc<Mutex<Engine>>,
    host: &str,
    port: u16,
) -> Result<(String, Arc<AtomicBool>, String), String> {
    let host_trim = host.trim();
    if !matches!(host_trim, "127.0.0.1" | "localhost" | "::1") {
        return Err(t("HTTP API はローカル接続専用です（host は 127.0.0.1 / localhost / ::1 のみ）。").to_string());
    }
    if port == 0 {
        return Err(t("ポート番号を 1～65535 で指定してください。").to_string());
    }
    let token = generate_token()?;
    let addr = if host_trim.contains(':') {
        format!("[{host_trim}]:{port}")
    } else {
        format!("{host_trim}:{port}")
    };
    let server = tiny_http::Server::http(&addr)
        .map_err(|e| trf!("HTTP サーバーを開始できません ({}): {}", addr, e))?;
    let bound = match server.server_addr() {
        tiny_http::ListenAddr::IP(addr) => addr.to_string(),
    };
    let (speech_version, devices) = {
        let eng = engine
            .lock()
            .map_err(|e| trf!("エンジンのロックに失敗しました: {}", e))?;
        (eng.library_version.clone(), eng.devices.clone())
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_bg = cancel.clone();
    let state = Arc::new(ServerState {
        root,
        engine,
        speech_version,
        devices,
        token: token.clone(),
    });
    std::thread::spawn(move || {
        while !cancel_bg.load(Ordering::Relaxed) {
            match server.recv_timeout(Duration::from_millis(200)) {
                Ok(Some(req)) => handle_request(req, &state),
                Ok(None) => {}
                Err(_) => break,
            }
        }
    });
    Ok((bound, cancel, token))
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segments_short_phrases() {
        let phrases = segment_phrases("こんにちは。今日はいい天気ですね。明日も晴れるといいですね。");
        assert_eq!(phrases.len(), 3);
        assert_eq!(phrases[0], "こんにちは。");
        assert!(phrases.iter().all(|p| p.chars().count() <= 40));
        let long = "あ".repeat(100);
        let parts = segment_phrases(&long);
        assert_eq!(parts.len(), 3);
        assert_eq!(parts.iter().map(|p| p.chars().count()).sum::<usize>(), 100);
        assert!(segment_phrases("、、、").is_empty());
    }

    #[test]
    fn parse_request_validates_fields() {
        let root = std::env::temp_dir().join(format!("irodori_api_test_{}", store::uid()));
        std::fs::create_dir_all(&root).unwrap();
        let ok = parse_request(&root, &json!({"text": "こんにちは"})).unwrap();
        assert_eq!(ok.model.id, models::DEFAULT_MODEL_ID);
        let ok_case = parse_request(&root, &json!({"text": "hi", "model": "IRODORI-TTS-V5:Q8_0"})).unwrap();
        assert_eq!(ok_case.model.id, "irodori-tts-v5:q8_0");
        let ok_f16_alias = parse_request(&root, &json!({"text": "hi", "model": "f16"})).unwrap();
        assert_eq!(ok_f16_alias.model.id, "irodori-tts-v5:f16");
        let ok_f16_pdd = parse_request(&root, &json!({"text": "hi", "model": "irodori-tts-v5-pdd4:f16"})).unwrap();
        assert_eq!(ok_f16_pdd.model.id, "irodori-tts-v5-pdd4:f16");
        assert_eq!(ok.response_format, "wav");
        assert!(!ok.stream);
        // OpenAI-style aliases.
        let ok2 = parse_request(
            &root,
            &json!({"input": "hi", "instructions": "元気に", "speed": 1.1, "response_format": "pcm"}),
        )
        .unwrap();
        assert_eq!(ok2.style_caption, "元気に");
        assert_eq!(ok2.response_format, "pcm");
        // Rejections.
        assert!(parse_request(&root, &json!({})).is_err());
        let ok_mp3 = parse_request(
            &root,
            &json!({"text": "x", "response_format": "mp3", "mp3_mode": "cbr", "mp3_bitrate_kbps": 192, "mp3_sample_rate": 44100, "mp3_channels": 2}),
        )
        .unwrap();
        assert_eq!(ok_mp3.response_format, "mp3");
        assert_eq!(ok_mp3.mp3_opts.mode, "cbr");
        assert_eq!(ok_mp3.mp3_opts.bitrate_kbps, 192);
        assert_eq!(ok_mp3.mp3_opts.sample_rate, 44100);
        assert_eq!(ok_mp3.mp3_opts.channels, 2);
        assert!(parse_request(&root, &json!({"text": "x", "response_format": "ogg"})).is_err());
        assert!(parse_request(&root, &json!({"text": "x", "response_format": "mp3", "mp3_vbr_quality": 15})).is_err());
        assert!(parse_request(&root, &json!({"text": "x", "response_format": "mp3", "mp3_channels": 5})).is_err());
        assert!(parse_request(&root, &json!({"text": "x", "speed": 9})).is_err());
        assert!(parse_request(&root, &json!({"text": "x", "model": "unknown"})).is_err());
        assert!(parse_request(&root, &json!({"text": "x", "voice": "no-such-voice"})).is_err());
        assert!(parse_request(
            &root,
            &json!({"text": "x", "reference_audio": "a.wav", "voice_caption": "明るい"})
        )
        .is_err());
        assert!(parse_request(&root, &json!({"text": "x", "continuation_wav": "a.wav"})).is_err());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn security_validation_helpers() {
        for ok in [
            "127.0.0.1",
            "127.0.0.1:9880",
            "localhost",
            "LOCALHOST:9880",
            "[::1]",
            "[::1]:9880",
            "::1",
        ] {
            assert!(host_header_allowed(ok), "host should be allowed: {ok}");
        }
        for bad in [
            "",
            "evil.com",
            "localhost.evil.com",
            "127.0.0.1.evil.com",
            "127.0.0.1:abc",
            "127.0.0.1:",
            "10.0.0.1:9880",
            "[2001:db8::1]:9880",
            "http://localhost",
        ] {
            assert!(!host_header_allowed(bad), "host should be rejected: {bad}");
        }
        for ok in [
            "http://127.0.0.1:9880",
            "http://localhost",
            "http://localhost:9880",
            "http://[::1]:9880",
        ] {
            assert!(origin_allowed(ok), "origin should be allowed: {ok}");
        }
        for bad in [
            "null",
            "https://evil.com",
            "http://localhost.evil.com",
            "http://127.0.0.1.evil.com:9880",
            "file://x",
            "",
        ] {
            assert!(!origin_allowed(bad), "origin should be rejected: {bad}");
        }
        assert!(constant_time_eq(b"same-token", b"same-token"));
        assert!(!constant_time_eq(b"short", b"longer-token"));
        assert!(!constant_time_eq(b"token-a", b"token-b"));
        assert_eq!(token_candidates(Some("Bearer abc"), None), vec!["abc".to_string()]);
        assert_eq!(
            token_candidates(Some("bearer  xyz "), Some("custom-token")),
            vec!["xyz".to_string(), "custom-token".to_string()]
        );
        assert!(token_candidates(Some("Basic abc"), Some("")).is_empty());
        assert!(token_candidates(Some("Bearer    "), None).is_empty());
        let token = generate_token().unwrap();
        assert_eq!(token.len(), 64);
        assert!(token.chars().all(|c| c.is_ascii_hexdigit()));
        assert_ne!(token, generate_token().unwrap());
    }
}
