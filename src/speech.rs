//! Safe-ish wrapper around the speech.cpp C ABI (speech.dll v4.7, speech.cpp 0.19.0)
//! covering model loading, voice registration, options, progress, cancellation and
//! audio callbacks.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::{Path, PathBuf};

use libloading::Library;

use crate::i18n::t;
use crate::trf;

pub const SPEECH_OK: c_int = 0;
pub const SPEECH_CANCELLED: c_int = 1;

pub const SPEECH_DEVICE_CPU: c_int = 0;
pub const SPEECH_DEVICE_GPU: c_int = 1;
pub const SPEECH_DEVICE_IGPU: c_int = 2;

pub type AudioCallback = unsafe extern "C" fn(*const f32, usize, *mut c_void) -> c_int;
pub type ProgressCallback = unsafe extern "C" fn(f64, *mut c_void) -> c_int;

#[derive(Debug, Clone)]
pub struct SpeechError {
    pub status: i32,
    pub message: String,
    pub option: Option<String>,
    pub cancelled: bool,
}

impl std::fmt::Display for SpeechError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.cancelled {
            return write!(f, "{}", self.message);
        }
        match &self.option {
            Some(opt) => write!(f, "{} (option: {})", self.message, opt),
            None => write!(f, "{}", self.message),
        }
    }
}

impl std::error::Error for SpeechError {}

#[derive(Debug, Clone)]
pub struct Device {
    pub name: String,
    pub description: String,
    pub kind: String,
    pub total_bytes: u64,
    pub free_bytes: u64,
}

#[derive(Debug, Clone)]
pub enum OptValue {
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
}

pub struct SynthOutput {
    pub audio: Vec<f32>,
    pub sample_rate: u32,
    pub seed: i64,
    pub device: String,
    pub stop_reason: i32,
}

/// Callback user data for `speech_synthesize`.
struct AudioCtx {
    samples: Vec<f32>,
}

unsafe extern "C" fn audio_trampoline(ptr: *const f32, n: usize, ud: *mut c_void) -> c_int {
    if ud.is_null() {
        return 0;
    }
    let ctx = &mut *(ud as *mut AudioCtx);
    if !ptr.is_null() && n > 0 {
        let slice = std::slice::from_raw_parts(ptr, n);
        ctx.samples.extend_from_slice(slice);
    }
    0
}

/// Callback user data for `speech_request_set_progress`.
struct ProgressCtx {
    cancel: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    on_progress: Option<Box<dyn Fn(f64) + Send>>,
}

unsafe extern "C" fn progress_trampoline(done: f64, ud: *mut c_void) -> c_int {
    if ud.is_null() {
        return 0;
    }
    let ctx = &*(ud as *const ProgressCtx);
    if let Some(cancel) = &ctx.cancel {
        if cancel.load(std::sync::atomic::Ordering::Relaxed) {
            return 1;
        }
    }
    if let Some(cb) = &ctx.on_progress {
        cb(done);
    }
    0
}

type FnVersion = unsafe extern "C" fn() -> *const c_char;
type FnApiMajor = unsafe extern "C" fn() -> c_int;
type FnLastError = unsafe extern "C" fn() -> *const c_char;
type FnDeviceCount = unsafe extern "C" fn() -> usize;
type FnDeviceName = unsafe extern "C" fn(usize) -> *const c_char;
type FnDeviceKind = unsafe extern "C" fn(usize, *mut c_int) -> c_int;
type FnDeviceMemory = unsafe extern "C" fn(usize, *mut u64, *mut u64) -> c_int;
type FnOptionFromName = unsafe extern "C" fn(*const c_char, *mut c_int) -> c_int;
type FnLoadParamsNew = unsafe extern "C" fn(*mut *mut c_void) -> c_int;
type FnLoadParamsFree = unsafe extern "C" fn(*mut c_void);
type FnLoadParamsSet = unsafe extern "C" fn(*mut c_void, *const c_char) -> c_int;
type FnLoadParamsSetWarmup = unsafe extern "C" fn(*mut c_void, c_int) -> c_int;
type FnModelLoad =
    unsafe extern "C" fn(*const c_char, *mut c_void, *mut *mut c_void) -> c_int;
type FnModelFree = unsafe extern "C" fn(*mut c_void);
type FnModelGetInfo = unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> c_int;
type FnModelInfoOpen = unsafe extern "C" fn(*const c_char, *mut *mut c_void) -> c_int;
type FnModelInfoFree = unsafe extern "C" fn(*mut c_void);
type FnModelInfoU32 = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnModelInfoStr = unsafe extern "C" fn(*mut c_void) -> *const c_char;
type FnModelInfoUsize = unsafe extern "C" fn(*mut c_void) -> usize;
type FnModelInfoTextTokens =
    unsafe extern "C" fn(*mut c_void, *const c_char, *mut usize) -> c_int;
type FnModelInfoTakes = unsafe extern "C" fn(*mut c_void, c_int) -> c_int;
type FnModelInfoChoiceCount = unsafe extern "C" fn(*mut c_void, c_int) -> usize;
type FnModelInfoChoice = unsafe extern "C" fn(*mut c_void, c_int, usize) -> *const c_char;
type FnVoiceAdd = unsafe extern "C" fn(*mut c_void, *const c_char, *const c_char) -> c_int;
type FnRequestNew = unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> c_int;
type FnRequestFree = unsafe extern "C" fn(*mut c_void);
type FnRequestSetText = unsafe extern "C" fn(*mut c_void, *const c_char) -> c_int;
type FnRequestSetAudio = unsafe extern "C" fn(*mut c_void, *const f32, usize, c_int) -> c_int;
type FnRequestSetString = unsafe extern "C" fn(*mut c_void, c_int, *const c_char) -> c_int;
type FnRequestSetInt = unsafe extern "C" fn(*mut c_void, c_int, i64) -> c_int;
type FnRequestSetFloat = unsafe extern "C" fn(*mut c_void, c_int, f64) -> c_int;
type FnRequestSetBool = unsafe extern "C" fn(*mut c_void, c_int, c_int) -> c_int;
type FnRequestSetProgress =
    unsafe extern "C" fn(*mut c_void, ProgressCallback, *mut c_void) -> c_int;
type FnRequestCancel = unsafe extern "C" fn(*mut c_void);
type FnSynthesize = unsafe extern "C" fn(*mut c_void, AudioCallback, *mut c_void) -> c_int;
type FnRequestResult = unsafe extern "C" fn(*mut c_void) -> *mut c_void;
type FnResultSeed = unsafe extern "C" fn(*mut c_void) -> i64;
type FnResultStop = unsafe extern "C" fn(*mut c_void) -> c_int;

struct Api {
    version: FnVersion,
    api_major: FnApiMajor,
    api_minor: FnApiMajor,
    last_error: FnLastError,
    last_error_option: FnLastError,
    device_count: FnDeviceCount,
    device_name: FnDeviceName,
    device_description: FnDeviceName,
    device_kind: FnDeviceKind,
    device_memory: FnDeviceMemory,
    option_from_name: FnOptionFromName,
    load_params_new: FnLoadParamsNew,
    load_params_free: FnLoadParamsFree,
    load_params_set_device: FnLoadParamsSet,
    load_params_set_warmup: FnLoadParamsSetWarmup,
    model_load: FnModelLoad,
    model_free: FnModelFree,
    model_get_info: FnModelGetInfo,
    model_info_open: Option<FnModelInfoOpen>,
    model_info_free: FnModelInfoFree,
    model_info_sample_rate: FnModelInfoU32,
    model_info_device: FnModelInfoStr,
    model_info_max_text_tokens: FnModelInfoUsize,
    model_info_text_tokens: FnModelInfoTextTokens,
    model_info_takes: FnModelInfoTakes,
    model_info_choice_count: FnModelInfoChoiceCount,
    model_info_choice: FnModelInfoChoice,
    voice_add: FnVoiceAdd,
    request_new: FnRequestNew,
    request_free: FnRequestFree,
    request_set_text: FnRequestSetText,
    request_set_audio: FnRequestSetAudio,
    request_set_string: FnRequestSetString,
    request_set_int: FnRequestSetInt,
    request_set_float: FnRequestSetFloat,
    request_set_bool: FnRequestSetBool,
    request_set_progress: FnRequestSetProgress,
    request_cancel: FnRequestCancel,
    synthesize: FnSynthesize,
    request_result: FnRequestResult,
    result_seed: FnResultSeed,
    result_stop: FnResultStop,
}

pub struct SpeechLib {
    _library: Library,
    api: Api,
    option_cache: RefCell<HashMap<String, i32>>,
}

#[cfg(windows)]
fn set_dll_directory(dir: &Path) {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    extern "system" {
        fn SetDllDirectoryW(lp_path_name: *const u16) -> i32;
    }
    let mut wide: Vec<u16> = dir.as_os_str().encode_wide().collect();
    wide.push(0);
    unsafe {
        SetDllDirectoryW(wide.as_ptr());
    }
}

#[cfg(not(windows))]
fn set_dll_directory(_dir: &Path) {}

impl SpeechLib {
    pub fn load(speech_dir: &Path) -> Result<Self, String> {
        let speech_dir = speech_dir
            .canonicalize()
            .map_err(|e| trf!("speech ディレクトリが見つかりません: {} ({})", speech_dir.display(), e))?;
        let dll_path: PathBuf = speech_dir.join("speech.dll");
        if !dll_path.is_file() {
            return Err(trf!("speech.dll が見つかりません: {}", dll_path.display()));
        }
        set_dll_directory(&speech_dir);
        let library = unsafe { Library::new(&dll_path) }
            .map_err(|e| trf!("speech.dll を読み込めません: {}", e))?;

        macro_rules! sym {
            ($lib:expr, $name:literal, $ty:ty) => {{
                let sym: libloading::Symbol<$ty> = unsafe { $lib.get(concat!($name, "\0").as_bytes()) }
                    .map_err(|e| trf!("speech.dll のシンボル {} が見つかりません: {}", $name, e))?;
                *sym
            }};
        }

        let api = Api {
            version: sym!(library, "speech_version", FnVersion),
            api_major: sym!(library, "speech_api_version_major", FnApiMajor),
            api_minor: sym!(library, "speech_api_version_minor", FnApiMajor),
            last_error: sym!(library, "speech_last_error", FnLastError),
            last_error_option: sym!(library, "speech_last_error_option", FnLastError),
            device_count: sym!(library, "speech_device_count", FnDeviceCount),
            device_name: sym!(library, "speech_device_name", FnDeviceName),
            device_description: sym!(library, "speech_device_description", FnDeviceName),
            device_kind: sym!(library, "speech_device_get_kind", FnDeviceKind),
            device_memory: sym!(library, "speech_device_memory", FnDeviceMemory),
            option_from_name: sym!(library, "speech_option_from_name", FnOptionFromName),
            load_params_new: sym!(library, "speech_load_params_new", FnLoadParamsNew),
            load_params_free: sym!(library, "speech_load_params_free", FnLoadParamsFree),
            load_params_set_device: sym!(library, "speech_load_params_set_device", FnLoadParamsSet),
            load_params_set_warmup: sym!(
                library,
                "speech_load_params_set_warmup",
                FnLoadParamsSetWarmup
            ),
            model_load: sym!(library, "speech_model_load", FnModelLoad),
            model_free: sym!(library, "speech_model_free", FnModelFree),
            model_get_info: sym!(library, "speech_model_get_info", FnModelGetInfo),
            model_info_open: unsafe { library.get::<FnModelInfoOpen>(b"speech_model_info_open\0") }.ok().map(|s| *s),
            model_info_free: sym!(library, "speech_model_info_free", FnModelInfoFree),
            model_info_sample_rate: sym!(
                library,
                "speech_model_info_sample_rate",
                FnModelInfoU32
            ),
            model_info_device: sym!(library, "speech_model_info_device", FnModelInfoStr),
            model_info_max_text_tokens: sym!(
                library,
                "speech_model_info_max_text_tokens",
                FnModelInfoUsize
            ),
            model_info_text_tokens: sym!(
                library,
                "speech_model_info_text_tokens",
                FnModelInfoTextTokens
            ),
            model_info_takes: sym!(library, "speech_model_info_takes", FnModelInfoTakes),
            model_info_choice_count: sym!(
                library,
                "speech_model_info_option_choice_count",
                FnModelInfoChoiceCount
            ),
            model_info_choice: sym!(library, "speech_model_info_option_choice", FnModelInfoChoice),
            voice_add: sym!(library, "speech_voice_add", FnVoiceAdd),
            request_new: sym!(library, "speech_request_new", FnRequestNew),
            request_free: sym!(library, "speech_request_free", FnRequestFree),
            request_set_text: sym!(library, "speech_request_set_text", FnRequestSetText),
            request_set_audio: sym!(library, "speech_request_set_audio", FnRequestSetAudio),
            request_set_string: sym!(library, "speech_request_set_string", FnRequestSetString),
            request_set_int: sym!(library, "speech_request_set_int", FnRequestSetInt),
            request_set_float: sym!(library, "speech_request_set_float", FnRequestSetFloat),
            request_set_bool: sym!(library, "speech_request_set_bool", FnRequestSetBool),
            request_set_progress: sym!(
                library,
                "speech_request_set_progress",
                FnRequestSetProgress
            ),
            request_cancel: sym!(library, "speech_request_cancel", FnRequestCancel),
            synthesize: sym!(library, "speech_synthesize", FnSynthesize),
            request_result: sym!(library, "speech_request_result", FnRequestResult),
            result_seed: sym!(library, "speech_result_seed", FnResultSeed),
            result_stop: sym!(library, "speech_result_stop", FnResultStop),
        };

        Ok(Self {
            _library: library,
            api,
            option_cache: RefCell::new(HashMap::new()),
        })
    }

    fn decode(raw: *const c_char) -> String {
        if raw.is_null() {
            return String::new();
        }
        unsafe { CStr::from_ptr(raw) }.to_string_lossy().into_owned()
    }

    pub fn last_error_strings(&self) -> (String, Option<String>) {
        let msg = Self::decode(unsafe { (self.api.last_error)() });
        let opt = Self::decode(unsafe { (self.api.last_error_option)() });
        (msg, if opt.is_empty() { None } else { Some(opt) })
    }

    pub fn error(&self, status: c_int) -> SpeechError {
        if status == SPEECH_CANCELLED {
            return SpeechError {
                status: status as i32,
                message: t("音声生成を中止しました。").to_string(),
                option: None,
                cancelled: true,
            };
        }
        let (msg, option) = self.last_error_strings();
        let msg = if msg.is_empty() {
            trf!("speech.cpp エラー (code={})", status)
        } else {
            msg
        };
        SpeechError {
            status: status as i32,
            message: msg,
            option,
            cancelled: false,
        }
    }

    pub fn check(&self, status: c_int, context: &str) -> Result<(), SpeechError> {
        if status == SPEECH_OK {
            Ok(())
        } else {
            let mut e = self.error(status);
            if !context.is_empty() && !e.cancelled {
                e.message = format!("{context}: {}", e.message);
            }
            Err(e)
        }
    }

    pub fn version(&self) -> String {
        Self::decode(unsafe { (self.api.version)() })
    }

    pub fn api_version(&self) -> (i32, i32) {
        unsafe { ((self.api.api_major)(), (self.api.api_minor)()) }
    }

    pub fn list_devices(&self) -> Vec<Device> {
        let count = unsafe { (self.api.device_count)() };
        let mut out = Vec::new();
        for i in 0..count {
            let name = Self::decode(unsafe { (self.api.device_name)(i) });
            let description = Self::decode(unsafe { (self.api.device_description)(i) });
            let mut kind = 0 as c_int;
            unsafe {
                (self.api.device_kind)(i, &mut kind);
            }
            let kind_name = match kind {
                SPEECH_DEVICE_CPU => "cpu",
                SPEECH_DEVICE_GPU => "gpu",
                SPEECH_DEVICE_IGPU => "igpu",
                _ => "unknown",
            };
            let mut total = 0u64;
            let mut free = 0u64;
            unsafe {
                (self.api.device_memory)(i, &mut total, &mut free);
            }
            out.push(Device {
                name,
                description,
                kind: kind_name.to_string(),
                total_bytes: total,
                free_bytes: free,
            });
        }
        out
    }

    pub fn option_id(&self, name: &str) -> Result<i32, SpeechError> {
        if let Some(id) = self.option_cache.borrow().get(name) {
            return Ok(*id);
        }
        let c_name = CString::new(name).map_err(|e| SpeechError {
            status: -1,
            message: format!("invalid option name: {e}"),
            option: Some(name.to_string()),
            cancelled: false,
        })?;
        let mut id = 0 as c_int;
        let status = unsafe { (self.api.option_from_name)(c_name.as_ptr(), &mut id) };
        self.check(status, &format!("option {name}"))?;
        self.option_cache.borrow_mut().insert(name.to_string(), id);
        Ok(id)
    }

    pub fn load_model(
        &self,
        model_path: &Path,
        device: &str,
        warmup: bool,
    ) -> Result<*mut c_void, SpeechError> {
        let mut params: *mut c_void = std::ptr::null_mut();
        let status = unsafe { (self.api.load_params_new)(&mut params) };
        self.check(status, "load_params_new")?;
        let result = (|| -> Result<*mut c_void, SpeechError> {
            let dev = CString::new(device).map_err(|e| SpeechError {
                status: -1,
                message: format!("invalid device: {e}"),
                option: None,
                cancelled: false,
            })?;
            let status = unsafe { (self.api.load_params_set_device)(params, dev.as_ptr()) };
            self.check(status, "set_device")?;
            let status = unsafe { (self.api.load_params_set_warmup)(params, if warmup { 1 } else { 0 }) };
            self.check(status, "set_warmup")?;
            let path_str = model_path.to_string_lossy();
            let c_path = CString::new(path_str.as_ref()).map_err(|e| SpeechError {
                status: -1,
                message: format!("invalid model path: {e}"),
                option: None,
                cancelled: false,
            })?;
            let mut model: *mut c_void = std::ptr::null_mut();
            let status = unsafe { (self.api.model_load)(c_path.as_ptr(), params, &mut model) };
            self.check(status, "model_load")?;
            if model.is_null() {
                return Err(SpeechError {
                    status: -1,
                    message: t("model_load が空のハンドルを返しました").to_string(),
                    option: None,
                    cancelled: false,
                });
            }
            Ok(model)
        })();
        unsafe { (self.api.load_params_free)(params) };
        result
    }

    pub fn free_model(&self, model: *mut c_void) {
        if !model.is_null() {
            unsafe { (self.api.model_free)(model) };
        }
    }

    pub fn model_info(&self, model: *mut c_void) -> Result<ModelInfo<'_>, SpeechError> {
        let mut info: *mut c_void = std::ptr::null_mut();
        let status = unsafe { (self.api.model_get_info)(model, &mut info) };
        self.check(status, "model_get_info")?;
        Ok(ModelInfo { lib: self, ptr: info })
    }

    pub fn add_voice(&self, model: *mut c_void, name: &str, path: &Path) -> Result<(), SpeechError> {
        let c_name = CString::new(name).map_err(|e| SpeechError {
            status: -1,
            message: format!("invalid voice name: {e}"),
            option: None,
            cancelled: false,
        })?;
        let path_str = path.to_string_lossy();
        let c_path = CString::new(path_str.as_ref()).map_err(|e| SpeechError {
            status: -1,
            message: format!("invalid voice path: {e}"),
            option: None,
            cancelled: false,
        })?;
        let status = unsafe { (self.api.voice_add)(model, c_name.as_ptr(), c_path.as_ptr()) };
        self.check(status, &format!("voice_add({name})"))
    }

    /// Synthesize one utterance. `options` uses speech.cpp option names.
    /// `continuation_audio` is (mono f32 samples, sample rate) of the preceding audio.
    pub fn synthesize(
        &mut self,
        model: *mut c_void,
        text: &str,
        options: &[(String, OptValue)],
        continuation_audio: Option<(&[f32], u32)>,
        cancel: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
        on_progress: Option<Box<dyn Fn(f64) + Send>>,
    ) -> Result<SynthOutput, SpeechError> {
        let info = self.model_info(model)?;
        let sample_rate = info.sample_rate();
        let device = info.device();
        let mut req: *mut c_void = std::ptr::null_mut();
        let status = unsafe { (self.api.request_new)(model, &mut req) };
        self.check(status, "request_new")?;

        let result = (|| -> Result<SynthOutput, SpeechError> {
            let c_text = CString::new(text).map_err(|e| SpeechError {
                status: -1,
                message: format!("invalid text: {e}"),
                option: None,
                cancelled: false,
            })?;
            let status = unsafe { (self.api.request_set_text)(req, c_text.as_ptr()) };
            self.check(status, "set_text")?;

            let continuation_owned: Option<Vec<f32>> = continuation_audio.map(|(s, _)| s.to_vec());
            if let (Some(samples), Some((_, sr))) = (&continuation_owned, continuation_audio) {
                let status = unsafe {
                    (self.api.request_set_audio)(req, samples.as_ptr(), samples.len(), sr as c_int)
                };
                self.check(status, "set_audio")?;
            }

            for (name, value) in options {
                if !self.takes_option(&info, name) {
                    continue;
                }
                if name == "codec_decoder" {
                    if let OptValue::Str(v) = value {
                        if v.is_empty() || v == "original" {
                            continue;
                        }
                        let choices = self.option_choices(&info, name);
                        if !choices.is_empty() && !choices.iter().any(|c| c == v) {
                            continue;
                        }
                    }
                }
                let opt = self.option_id(name)?;
                let status = match value {
                    OptValue::Bool(v) => unsafe {
                        (self.api.request_set_bool)(req, opt, if *v { 1 } else { 0 })
                    },
                    OptValue::Int(v) => unsafe { (self.api.request_set_int)(req, opt, *v) },
                    OptValue::Float(v) => unsafe { (self.api.request_set_float)(req, opt, *v) },
                    OptValue::Str(v) => {
                        let c = CString::new(v.as_str()).map_err(|e| SpeechError {
                            status: -1,
                            message: format!("invalid option value for {name}: {e}"),
                            option: Some(name.clone()),
                            cancelled: false,
                        })?;
                        unsafe { (self.api.request_set_string)(req, opt, c.as_ptr()) }
                    }
                };
                self.check(status, &format!("set_{name}"))?;
            }

            let progress_ctx = Box::new(ProgressCtx { cancel, on_progress });
            let use_progress = progress_ctx.cancel.is_some() || progress_ctx.on_progress.is_some();
            let mut progress_ctx = progress_ctx;
            if use_progress {
                let status = unsafe {
                    (self.api.request_set_progress)(
                        req,
                        progress_trampoline,
                        &mut *progress_ctx as *mut ProgressCtx as *mut c_void,
                    )
                };
                self.check(status, "set_progress")?;
            }

            let mut audio_ctx = AudioCtx { samples: Vec::new() };
            let status = unsafe {
                (self.api.synthesize)(
                    req,
                    audio_trampoline,
                    &mut audio_ctx as *mut AudioCtx as *mut c_void,
                )
            };
            self.check(status, "synthesize")?;

            let result_ptr = unsafe { (self.api.request_result)(req) };
            let mut stop_reason = 0;
            let mut used_seed = -1;
            if !result_ptr.is_null() {
                stop_reason = unsafe { (self.api.result_stop)(result_ptr) };
                used_seed = unsafe { (self.api.result_seed)(result_ptr) };
            }
            if stop_reason == 1 || stop_reason == 2 {
                return Err(SpeechError {
                    status: -1,
                    message: t("音声が生成上限で途切れました。文章を分割してください。").to_string(),
                    option: None,
                    cancelled: false,
                });
            }
            Ok(SynthOutput {
                audio: audio_ctx.samples,
                sample_rate: sample_rate as u32,
                seed: used_seed,
                device,
                stop_reason,
            })
        })();

        unsafe {
            (self.api.request_free)(req);
        }
        drop(info);
        result
    }

    fn takes_option(&self, info: &ModelInfo<'_>, name: &str) -> bool {
        let Ok(opt) = self.option_id(name) else {
            return false;
        };
        unsafe { (self.api.model_info_takes)(info.ptr, opt) != 0 }
    }

    fn option_choices(&self, info: &ModelInfo<'_>, name: &str) -> Vec<String> {
        let Ok(opt) = self.option_id(name) else {
            return Vec::new();
        };
        if unsafe { (self.api.model_info_takes)(info.ptr, opt) } == 0 {
            return Vec::new();
        }
        let count = unsafe { (self.api.model_info_choice_count)(info.ptr, opt) };
        let mut out = Vec::new();
        for idx in 0..count {
            let s = Self::decode(unsafe { (self.api.model_info_choice)(info.ptr, opt, idx) });
            if !s.is_empty() {
                out.push(s);
            }
        }
        out
    }

    pub fn cancel_request(&self, req: *mut c_void) {
        if !req.is_null() {
            unsafe { (self.api.request_cancel)(req) };
        }
    }
}

pub struct ModelInfo<'a> {
    lib: &'a SpeechLib,
    ptr: *mut c_void,
}

impl<'a> ModelInfo<'a> {
    pub fn sample_rate(&self) -> i32 {
        unsafe { (self.lib.api.model_info_sample_rate)(self.ptr) }
    }

    pub fn device(&self) -> String {
        SpeechLib::decode(unsafe { (self.lib.api.model_info_device)(self.ptr) })
    }

    pub fn max_text_tokens(&self) -> usize {
        unsafe { (self.lib.api.model_info_max_text_tokens)(self.ptr) }
    }

    pub fn text_tokens(&self, text: &str) -> Result<(usize, usize), SpeechError> {
        let c_text = CString::new(text).map_err(|e| SpeechError {
            status: -1,
            message: format!("invalid text: {e}"),
            option: None,
            cancelled: false,
        })?;
        let mut count: usize = 0;
        let status =
            unsafe { (self.lib.api.model_info_text_tokens)(self.ptr, c_text.as_ptr(), &mut count) };
        self.lib.check(status, "text_tokens")?;
        Ok((count, self.max_text_tokens()))
    }

    pub fn takes_option(&self, name: &str) -> bool {
        let Ok(opt) = self.lib.option_id(name) else {
            return false;
        };
        unsafe { (self.lib.api.model_info_takes)(self.ptr, opt) != 0 }
    }

    pub fn option_choices(&self, name: &str) -> Vec<String> {
        self.lib.option_choices(self, name)
    }
}

impl Drop for ModelInfo<'_> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { (self.lib.api.model_info_free)(self.ptr) };
        }
    }
}

/// Lightweight metadata/tokenizer handle from `speech_model_info_open`: reads GGUF metadata
/// and counts tokens without loading model weights onto GPU/CPU memory.
pub struct FileModelInfo<'a> {
    lib: &'a SpeechLib,
    ptr: *mut c_void,
}

impl SpeechLib {
    pub fn open_model_info(&self, model_path: &Path) -> Result<FileModelInfo<'_>, SpeechError> {
        let open = self.api.model_info_open.ok_or_else(|| SpeechError {
            status: -1,
            message: t("この speech.dll は軽量モデル情報 API に対応していません。").to_string(),
            option: None,
            cancelled: false,
        })?;
        let path_c = CString::new(model_path.to_string_lossy().as_bytes()).map_err(|e| SpeechError {
            status: -1,
            message: format!("invalid model path: {e}"),
            option: None,
            cancelled: false,
        })?;
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let status = unsafe { open(path_c.as_ptr(), &mut ptr) };
        self.check(status, "model_info_open")?;
        if ptr.is_null() {
            return Err(SpeechError {
                status: -1,
                message: t("モデル情報ハンドルが空です。").to_string(),
                option: None,
                cancelled: false,
            });
        }
        Ok(FileModelInfo { lib: self, ptr })
    }
}

impl FileModelInfo<'_> {
    pub fn max_text_tokens(&self) -> usize {
        unsafe { (self.lib.api.model_info_max_text_tokens)(self.ptr) }
    }

    pub fn text_tokens(&self, text: &str) -> Result<(usize, usize), SpeechError> {
        let c_text = CString::new(text).map_err(|e| SpeechError {
            status: -1,
            message: format!("invalid text: {e}"),
            option: None,
            cancelled: false,
        })?;
        let mut count: usize = 0;
        let status = unsafe {
            (self.lib.api.model_info_text_tokens)(self.ptr, c_text.as_ptr(), &mut count)
        };
        self.lib.check(status, "text_tokens")?;
        Ok((count, self.max_text_tokens()))
    }

}

impl Drop for FileModelInfo<'_> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { (self.lib.api.model_info_free)(self.ptr) };
        }
    }
}
