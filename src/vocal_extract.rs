//! Dedicated vocal-separation circuit (fully independent from the TTS engine).
//!
//! Extracts vocals only (removes music / BGM) from an audio or video source file
//! using an ONNX model (HT-Demucs FT vocals specialist, MIT) running on official
//! ONNX Runtime (`onnxruntime.dll`, MIT) loaded dynamically via `libloading`.
//! The separation runs in its own child process (`irodori-rust.exe vocal-extract`)
//! so model memory is released on exit and the TTS engine state is never touched.

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};

use crate::i18n::t;
use crate::trf;

#[cfg(windows)]
use std::os::windows::ffi::OsStrExt;
#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

// Pinned model: StemSplitio/htdemucs-ft-vocals-onnx (MIT, vocals specialist of HT-Demucs FT).
pub const VOCAL_MODEL_FILENAME: &str = "htdemucs_ft_vocals.onnx";
pub const VOCAL_MODEL_URL: &str =
    "https://huggingface.co/StemSplitio/htdemucs-ft-vocals-onnx/resolve/2ef0d757d3e226d0da85fb8c71514f464fcabdd0/htdemucs_ft_vocals.onnx";
pub const VOCAL_MODEL_SIZE: u64 = 316_446_953;
pub const VOCAL_MODEL_SHA256: &str =
    "8c5d5e2da1f27050240bb80236673307ee3b40d4b064066d9350f4d64bfd544d";

// Official ONNX Runtime NuGet package (MIT), pinned version and verified hashes.
pub const ORT_VERSION: &str = "1.23.2";
pub const ORT_NUGET_URL: &str =
    "https://www.nuget.org/api/v2/package/Microsoft.ML.OnnxRuntime/1.23.2";
pub const ORT_NUGET_SIZE: u64 = 123_371_574;
pub const ORT_NUGET_SHA256: &str =
    "25fe172f7fcdf34f2b5b02c8b997f6b88abc282956849d4af4335af23d0c4e4a";

pub const ORT_DLL_SIZE: u64 = 14_186_016;
pub const ORT_DLL_SHA256: &str =
    "dec964ab1ee36cc9b0ae247d13b376627992fc57dec0454354017ab8fd84f1ea";
pub const ORT_SHARED_DLL_SIZE: u64 = 22_088;
pub const ORT_SHARED_DLL_SHA256: &str =
    "a2b3a50956aa75a9879c8472bc7df4f7a8072bcd2db19a1b7d988e7688f293ef";


const SEGMENT_SAMPLES: usize = 343_980; // 7.8 s * 44100 Hz
const STEMS_COUNT: usize = 4;
const VOCALS_INDEX: usize = 3;
const MAX_INPUT_SECONDS: u32 = 120;
const SUBPROCESS_TIMEOUT_SECS: u64 = 300;

// OrtApi indices from onnxruntime_c_api.h v1.23.2 (ORT_API_VERSION = 23).
// The OrtApi layout for a given API version is frozen by the ONNX Runtime ABI contract.
const IDX_GET_ERR_MSG: usize = 2;
const IDX_RELEASE_STATUS: usize = 93;
const IDX_CREATE_ENV: usize = 3;
const IDX_RELEASE_ENV: usize = 92;
const IDX_CREATE_SESSION_OPTIONS: usize = 10;
const IDX_RELEASE_SESSION_OPTIONS: usize = 100;
const IDX_SET_SESSION_GRAPH_OPT: usize = 23;
const IDX_SET_INTRA_OP_THREADS: usize = 24;
const IDX_CREATE_SESSION: usize = 7;
const IDX_RELEASE_SESSION: usize = 95;
const IDX_SESSION_GET_INPUT_COUNT: usize = 30;
const IDX_SESSION_GET_OUTPUT_COUNT: usize = 31;
const IDX_SESSION_GET_INPUT_NAME: usize = 36;
const IDX_SESSION_GET_OUTPUT_NAME: usize = 37;
const IDX_GET_ALLOCATOR_DEFAULT: usize = 78;
const IDX_CREATE_CPU_MEMORY_INFO: usize = 69;
const IDX_RELEASE_MEMORY_INFO: usize = 94;
const IDX_CREATE_TENSOR_WITH_DATA: usize = 49;
const IDX_RUN: usize = 9;
const IDX_GET_TENSOR_MUTABLE_DATA: usize = 51;
const IDX_GET_TENSOR_TYPE_AND_SHAPE: usize = 65;
const IDX_GET_DIMENSIONS_COUNT: usize = 61;
const IDX_GET_DIMENSIONS: usize = 62;
const IDX_RELEASE_TENSOR_TYPE_AND_SHAPE: usize = 99;
const IDX_RELEASE_VALUE: usize = 96;

const ORT_API_VERSION_TO_LOAD: u32 = 23;
const ORT_LOGGING_LEVEL_WARNING: c_int = 2;
const ORT_ENABLE_ALL: c_int = 99;
const ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: c_int = 1;
const ORT_DEVICE_ALLOCATOR: c_int = 0;
const ORT_MEM_TYPE_DEFAULT: c_int = 0;

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn SetDllDirectoryW(lp_path_name: *const u16) -> i32;
}

pub fn model_path(root: &Path) -> PathBuf {
    root.join("models")
        .join("vocal-extract")
        .join(VOCAL_MODEL_FILENAME)
}

pub fn ort_dir(root: &Path) -> PathBuf {
    root.join("models").join("vocal-extract").join("ort")
}

pub fn ort_dll_path(root: &Path) -> PathBuf {
    ort_dir(root).join("onnxruntime.dll")
}

fn ort_shared_dll_path(root: &Path) -> PathBuf {
    ort_dir(root).join("onnxruntime_providers_shared.dll")
}

fn sha256_bytes(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    format!("{:x}", h.finalize())
}

fn verify_file(path: &Path, expected_size: u64, expected_sha: &str, cancel: &AtomicBool) -> bool {
    if !path.is_file() {
        return false;
    }
    let meta = match fs::metadata(path) {
        Ok(m) => m,
        Err(_) => return false,
    };
    if meta.len() != expected_size {
        return false;
    }
    match crate::models::sha256_file(path, cancel) {
        Ok(digest) => digest.eq_ignore_ascii_case(expected_sha),
        Err(_) => false,
    }
}

fn run_curl_download(
    partial: &Path,
    url: &str,
    expected_size: u64,
    resume: bool,
    label: &'static str,
    on_progress: &mut (dyn FnMut(&str, f32) + '_),
    cancel: &AtomicBool,
) -> Result<(), String> {
    crate::models::run_curl_once(
        partial,
        url,
        expected_size,
        resume,
        &mut |done: u64, total: u64| {
            let f = if total > 0 { (done as f64 / total as f64) as f32 } else { 0.0 };
            on_progress(t(label), f.clamp(0.0, 1.0));
        },
        cancel,
    )
    .map(|_| ())
}

fn download_verified(
    url: &str,
    target: &Path,
    expected_size: u64,
    expected_sha: &str,
    label: &'static str,
    on_progress: &mut (dyn FnMut(&str, f32) + '_),
    cancel: &AtomicBool,
) -> Result<(), String> {
    if verify_file(target, expected_size, expected_sha, cancel) {
        return Ok(());
    }
    if let Some(parent) = target.parent() {
        fs::create_dir_all(parent).map_err(|e| trf!("保存先を作成できません: {}", e))?;
    }
    let partial = crate::models::partial_path(target);
    let mut existing = fs::metadata(&partial).map(|m| m.len()).unwrap_or(0);
    if existing > expected_size {
        let _ = fs::remove_file(&partial);
        existing = 0;
    }
    if existing > 0 {
        if let Err(e) = run_curl_download(&partial, url, expected_size, true, label, on_progress, cancel) {
            if crate::i18n::is_cancel_message(&e) {
                let _ = fs::remove_file(&partial);
                return Err(e);
            }
            let _ = fs::remove_file(&partial);
            run_curl_download(&partial, url, expected_size, false, label, on_progress, cancel)?;
        }
    } else {
        run_curl_download(&partial, url, expected_size, false, label, on_progress, cancel)?;
    }
    if !verify_file(&partial, expected_size, expected_sha, cancel) {
        let _ = fs::remove_file(&partial);
        return Err(trf!(
            "ダウンロードしたファイルの検証（サイズ・SHA-256）に失敗しました: {}",
            target.display()
        ));
    }
    if target.is_file() {
        let _ = fs::remove_file(target);
    }
    fs::rename(&partial, target).map_err(|e| trf!("ファイルを保存できません: {}", e))?;
    Ok(())
}

/// Ensure ONNX Runtime DLLs and the vocal-separation ONNX model exist under `root`.
/// Paths are strictly relative to `root` (no hidden cwd / environment fallbacks).
pub fn ensure_assets(
    root: &Path,
    on_progress: &mut dyn FnMut(&str, f32),
    cancel: &AtomicBool,
) -> Result<(), String> {
    let cb_ref: &mut dyn FnMut(&str, f32) = &mut *on_progress;

    let ort_ok = verify_file(&ort_dll_path(root), ORT_DLL_SIZE, ORT_DLL_SHA256, cancel)
        && verify_file(&ort_shared_dll_path(root), ORT_SHARED_DLL_SIZE, ORT_SHARED_DLL_SHA256, cancel);
    if !ort_ok {
        let nupkg_path = root
            .join("cache")
            .join("vocal-extract")
            .join(format!("onnxruntime-{ORT_VERSION}.nupkg"));
        download_verified(
            ORT_NUGET_URL,
            &nupkg_path,
            ORT_NUGET_SIZE,
            ORT_NUGET_SHA256,
            "人声分離ランタイムをダウンロード中…",
            cb_ref,
            cancel,
        )?;

        let dir = ort_dir(root);
        fs::create_dir_all(&dir).map_err(|e| trf!("保存先を作成できません: {}", e))?;
        let extract_one = |entry_name: &str, out_path: &Path, size: u64, sha: &str| -> Result<(), String> {
            let f = fs::File::open(&nupkg_path).map_err(|e| trf!("ランタイムの展開に失敗しました: {}", e))?;
            let mut archive = zip::ZipArchive::new(f).map_err(|e| trf!("ランタイムの展開に失敗しました: {}", e))?;
            let mut entry = archive
                .by_name(entry_name)
                .map_err(|e| trf!("ランタイム内に {} が見つかりません: {}", entry_name, e))?;
            let mut buf = Vec::with_capacity(size as usize);
            entry.read_to_end(&mut buf).map_err(|e| trf!("ランタイムの展開に失敗しました: {}", e))?;
            if buf.len() as u64 != size || sha256_bytes(&buf).to_ascii_lowercase() != sha.to_ascii_lowercase() {
                return Err(trf!("展開した {} の整合性（SHA-256）検証に失敗しました。", entry_name));
            }
            let tmp_out = out_path.with_extension("dll.extracting");
            fs::write(&tmp_out, &buf).map_err(|e| trf!("ファイルを保存できません: {}", e))?;
            if out_path.is_file() {
                let _ = fs::remove_file(out_path);
            }
            fs::rename(&tmp_out, out_path).map_err(|e| trf!("ファイルを保存できません: {}", e))?;
            Ok(())
        };
        extract_one(
            "runtimes/win-x64/native/onnxruntime.dll",
            &ort_dll_path(root),
            ORT_DLL_SIZE,
            ORT_DLL_SHA256,
        )?;
        extract_one(
            "runtimes/win-x64/native/onnxruntime_providers_shared.dll",
            &ort_shared_dll_path(root),
            ORT_SHARED_DLL_SIZE,
            ORT_SHARED_DLL_SHA256,
        )?;
        // Remove downloaded NuGet archive once both DLLs are verified and placed.
        let _ = fs::remove_file(&nupkg_path);
        if let Some(parent) = nupkg_path.parent() {
            let _ = fs::remove_dir(parent);
        }
    }

    download_verified(
        VOCAL_MODEL_URL,
        &model_path(root),
        VOCAL_MODEL_SIZE,
        VOCAL_MODEL_SHA256,
        "人声分離モデルをダウンロード中…",
        cb_ref,
        cancel,
    )?;
    Ok(())
}

/// Returns true when omitting the option should trigger vocal extraction by default.
/// Video inputs default to vocal separation (music/BGM removal); plain audio inputs default
/// to the simple extraction unless explicitly requested.
pub fn default_extract_for_source(source: &Path) -> bool {
    source
        .extension()
        .and_then(|e| e.to_str())
        .map(|ext| crate::audio::REFERENCE_VIDEO_EXTS.iter().any(|v| v.eq_ignore_ascii_case(ext)))
        .unwrap_or(false)
}

fn overlap_window(segment: usize) -> Vec<f32> {
    let transition = (segment as f64 * 0.25) as usize;
    let mut w = vec![1.0_f32; segment];
    if transition > 1 {
        for i in 0..transition {
            let f = i as f32 / (transition - 1) as f32;
            w[i] = f;
            w[segment - 1 - i] = f;
        }
    }
    w
}

fn chunk_count(total_len: usize, stride: usize) -> usize {
    if total_len == 0 || stride == 0 {
        0
    } else {
        (total_len + stride - 1) / stride
    }
}

// ---------------------------------------------------------------------------
// ONNX Runtime C ABI wrapper (only used inside the child process)
// ---------------------------------------------------------------------------

type FnCreateEnv = unsafe extern "system" fn(c_int, *const c_char, *mut *mut c_void) -> *mut c_void;
type FnGetErrorMessage = unsafe extern "system" fn(*mut c_void) -> *const c_char;
type FnReleaseHandle = unsafe extern "system" fn(*mut c_void);
type FnCreateSessionOptions = unsafe extern "system" fn(*mut *mut c_void) -> *mut c_void;
type FnSetSessionOptInt = unsafe extern "system" fn(*mut c_void, c_int) -> *mut c_void;
type FnCreateSession =
    unsafe extern "system" fn(*mut c_void, *const u16, *mut c_void, *mut *mut c_void) -> *mut c_void;
type FnSessionGetCount = unsafe extern "system" fn(*mut c_void, *mut usize) -> *mut c_void;
type FnSessionGetName =
    unsafe extern "system" fn(*mut c_void, usize, *mut c_void, *mut *mut c_char) -> *mut c_void;
type FnGetAllocatorDefault = unsafe extern "system" fn(*mut *mut c_void) -> *mut c_void;
type FnCreateCpuMemoryInfo =
    unsafe extern "system" fn(c_int, c_int, *mut *mut c_void) -> *mut c_void;
type FnCreateTensor = unsafe extern "system" fn(
    *mut c_void,
    *mut c_void,
    usize,
    *const i64,
    usize,
    c_int,
    *mut *mut c_void,
) -> *mut c_void;
type FnRun = unsafe extern "system" fn(
    *mut c_void,
    *mut c_void,
    *const *const c_char,
    *const *mut c_void,
    usize,
    *const *const c_char,
    usize,
    *mut *mut c_void,
) -> *mut c_void;
type FnGetTensorData = unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> *mut c_void;
type FnGetTypeShape = unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> *mut c_void;
type FnGetDimCount = unsafe extern "system" fn(*mut c_void, *mut usize) -> *mut c_void;
type FnGetDims = unsafe extern "system" fn(*mut c_void, *mut i64, usize) -> *mut c_void;

#[repr(C)]
struct OrtAllocatorPrefix {
    version: u32,
    alloc_fn: usize,
    free_fn: unsafe extern "system" fn(*mut c_void, *mut c_void),
}

struct OrtRuntime {
    _lib: libloading::Library,
    api: *const *const c_void,
    env: *mut c_void,
    session_opts: *mut c_void,
    session: *mut c_void,
    mem_info: *mut c_void,
    allocator: *mut c_void,
}

impl OrtRuntime {
    unsafe fn fn_at<T: Copy>(&self, idx: usize) -> T {
        let ptr = *self.api.add(idx);
        std::mem::transmute_copy::<*const c_void, T>(&ptr)
    }

    unsafe fn check(&self, status: *mut c_void) -> Result<(), String> {
        if status.is_null() {
            return Ok(());
        }
        let msg_fn: FnGetErrorMessage = self.fn_at(IDX_GET_ERR_MSG);
        let rel_fn: FnReleaseHandle = self.fn_at(IDX_RELEASE_STATUS);
        let p = msg_fn(status);
        let msg = if p.is_null() {
            "Unknown ONNX Runtime error".to_string()
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        };
        rel_fn(status);
        Err(msg)
    }

    unsafe fn release_allocator_string(&self, ptr: *mut c_char) {
        if ptr.is_null() || self.allocator.is_null() {
            return;
        }
        let alloc = &*(self.allocator as *const OrtAllocatorPrefix);
        (alloc.free_fn)(self.allocator, ptr as *mut c_void);
    }

    fn new(root: &Path) -> Result<Self, String> {
        #[cfg(windows)]
        unsafe {
            let ort_dir_w: Vec<u16> = ort_dir(root)
                .as_os_str()
                .encode_wide()
                .chain(std::iter::once(0))
                .collect();
            SetDllDirectoryW(ort_dir_w.as_ptr());
        }
        let dll = ort_dll_path(root);
        let lib = unsafe { libloading::Library::new(&dll) }
            .map_err(|e| trf!("onnxruntime.dll を読み込めません ({}): {}", dll.display(), e))?;
        let get_base: unsafe extern "system" fn() -> *mut c_void = unsafe {
            let sym = lib.get::<unsafe extern "system" fn() -> *mut c_void>(b"OrtGetApiBase\0")
                .map_err(|e| trf!("OrtGetApiBase が見つかりません: {}", e))?;
            *sym
        };
        let base_ptr = unsafe { get_base() };
        if base_ptr.is_null() {
            return Err("OrtGetApiBase returned null".to_string());
        }
        unsafe {
            let get_api: unsafe extern "system" fn(u32) -> *const *const c_void =
                std::mem::transmute_copy::<*const c_void, _>(&*(base_ptr as *const *const c_void));
            let api = get_api(ORT_API_VERSION_TO_LOAD);
            if api.is_null() {
                return Err(format!(
                    "OrtGetApiBase()->GetApi({}) returned null (incompatible onnxruntime.dll)",
                    ORT_API_VERSION_TO_LOAD
                ));
            }

            let mut rt = OrtRuntime {
                _lib: lib,
                api,
                env: std::ptr::null_mut(),
                session_opts: std::ptr::null_mut(),
                session: std::ptr::null_mut(),
                mem_info: std::ptr::null_mut(),
                allocator: std::ptr::null_mut(),
            };

            let create_env: FnCreateEnv = rt.fn_at(IDX_CREATE_ENV);
            let logid = CString::new("irodori-vocal-extract").unwrap();
            let st = create_env(ORT_LOGGING_LEVEL_WARNING, logid.as_ptr(), &mut rt.env);
            rt.check(st)?;

            let create_sopts: FnCreateSessionOptions = rt.fn_at(IDX_CREATE_SESSION_OPTIONS);
            let st = create_sopts(&mut rt.session_opts);
            rt.check(st)?;

            let set_threads: FnSetSessionOptInt = rt.fn_at(IDX_SET_INTRA_OP_THREADS);
            rt.check(set_threads(rt.session_opts, 0))?;
            let set_opt: FnSetSessionOptInt = rt.fn_at(IDX_SET_SESSION_GRAPH_OPT);
            rt.check(set_opt(rt.session_opts, ORT_ENABLE_ALL))?;

            let create_mem: FnCreateCpuMemoryInfo = rt.fn_at(IDX_CREATE_CPU_MEMORY_INFO);
            let st = create_mem(ORT_DEVICE_ALLOCATOR, ORT_MEM_TYPE_DEFAULT, &mut rt.mem_info);
            rt.check(st)?;

            let get_alloc: FnGetAllocatorDefault = rt.fn_at(IDX_GET_ALLOCATOR_DEFAULT);
            let st = get_alloc(&mut rt.allocator);
            rt.check(st)?;

            Ok(rt)
        }
    }

    fn load_session(&mut self, model: &Path) -> Result<(), String> {
        #[cfg(windows)]
        let wide: Vec<u16> = model.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
        #[cfg(not(windows))]
        let wide: Vec<u16> = model
            .to_string_lossy()
            .encode_utf16()
            .chain(std::iter::once(0))
            .collect();
        unsafe {
            let create_session: FnCreateSession = self.fn_at(IDX_CREATE_SESSION);
            let st = create_session(self.env, wide.as_ptr(), self.session_opts, &mut self.session);
            self.check(st)?;
            let get_in_cnt: FnSessionGetCount = self.fn_at(IDX_SESSION_GET_INPUT_COUNT);
            let get_out_cnt: FnSessionGetCount = self.fn_at(IDX_SESSION_GET_OUTPUT_COUNT);
            let mut in_cnt = 0usize;
            let mut out_cnt = 0usize;
            self.check(get_in_cnt(self.session, &mut in_cnt))?;
            self.check(get_out_cnt(self.session, &mut out_cnt))?;
            if in_cnt != 1 || out_cnt != 1 {
                return Err(format!(
                    "Unexpected vocal model signature: inputs={in_cnt}, outputs={out_cnt}"
                ));
            }
            Ok(())
        }
    }

    fn io_names(&self) -> Result<(String, String), String> {
        unsafe {
            let mut allocator = std::ptr::null_mut();
            let get_alloc: FnGetAllocatorDefault = self.fn_at(IDX_GET_ALLOCATOR_DEFAULT);
            self.check(get_alloc(&mut allocator))?;
            let mut in_ptr: *mut c_char = std::ptr::null_mut();
            let mut out_ptr: *mut c_char = std::ptr::null_mut();
            let get_in: FnSessionGetName = self.fn_at(IDX_SESSION_GET_INPUT_NAME);
            let get_out: FnSessionGetName = self.fn_at(IDX_SESSION_GET_OUTPUT_NAME);
            self.check(get_in(self.session, 0, allocator, &mut in_ptr))?;
            self.check(get_out(self.session, 0, allocator, &mut out_ptr))?;
            let in_name = CStr::from_ptr(in_ptr).to_string_lossy().into_owned();
            let out_name = CStr::from_ptr(out_ptr).to_string_lossy().into_owned();
            self.release_allocator_string(in_ptr);
            self.release_allocator_string(out_ptr);
            Ok((in_name, out_name))
        }
    }

    /// Run vocal separation on 44.1 kHz stereo (L, R) and return mono vocals at 44.1 kHz.
    fn separate_stereo<F: Fn(f64)>(
        &self,
        l: &[f32],
        r: &[f32],
        on_progress: F,
    ) -> Result<Vec<f32>, String> {
        if l.len() != r.len() || l.is_empty() {
            return Err("Invalid stereo input to vocal separation".to_string());
        }
        let total = l.len();
        let n_samples = SEGMENT_SAMPLES;
        let overlap = n_samples / 4;
        let stride = n_samples - overlap;
        let n_chunks = chunk_count(total, stride).max(1);
        let window = overlap_window(n_samples);

        let (in_name, out_name) = self.io_names()?;
        let in_c = CString::new(in_name).map_err(|e| e.to_string())?;
        let out_c = CString::new(out_name).map_err(|e| e.to_string())?;

        let mut out_l = vec![0.0_f32; total];
        let mut out_r = vec![0.0_f32; total];
        let mut w_sum = vec![0.0_f32; total];
        let mut mix = vec![0.0_f32; 2 * n_samples];
        let in_shape: [i64; 3] = [1, 2, n_samples as i64];

        unsafe {
            let create_tensor: FnCreateTensor = self.fn_at(IDX_CREATE_TENSOR_WITH_DATA);
            let run: FnRun = self.fn_at(IDX_RUN);
            let get_data: FnGetTensorData = self.fn_at(IDX_GET_TENSOR_MUTABLE_DATA);
            let get_ts: FnGetTypeShape = self.fn_at(IDX_GET_TENSOR_TYPE_AND_SHAPE);
            let get_dc: FnGetDimCount = self.fn_at(IDX_GET_DIMENSIONS_COUNT);
            let get_dims: FnGetDims = self.fn_at(IDX_GET_DIMENSIONS);
            let rel_ts: FnReleaseHandle = self.fn_at(IDX_RELEASE_TENSOR_TYPE_AND_SHAPE);
            let rel_val: FnReleaseHandle = self.fn_at(IDX_RELEASE_VALUE);

            for c in 0..n_chunks {
                let start = c * stride;
                let end = (start + n_samples).min(total);
                let clen = end - start;
                mix.fill(0.0);
                mix[..clen].copy_from_slice(&l[start..end]);
                mix[n_samples..n_samples + clen].copy_from_slice(&r[start..end]);

                let mut input_val: *mut c_void = std::ptr::null_mut();
                self.check(create_tensor(
                    self.mem_info,
                    mix.as_mut_ptr() as *mut c_void,
                    mix.len() * std::mem::size_of::<f32>(),
                    in_shape.as_ptr(),
                    in_shape.len(),
                    ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                    &mut input_val,
                ))?;

                let input_names: [*const c_char; 1] = [in_c.as_ptr()];
                let input_vals: [*mut c_void; 1] = [input_val];
                let output_names: [*const c_char; 1] = [out_c.as_ptr()];
                let mut output_vals: [*mut c_void; 1] = [std::ptr::null_mut()];

                let run_res = self.check(run(
                    self.session,
                    std::ptr::null_mut(),
                    input_names.as_ptr(),
                    input_vals.as_ptr(),
                    1,
                    output_names.as_ptr(),
                    1,
                    output_vals.as_mut_ptr(),
                ));
                if let Err(e) = run_res {
                    if !input_val.is_null() {
                        rel_val(input_val);
                    }
                    return Err(trf!("人声分離の推論に失敗しました: {}", e));
                }
                let out_val = output_vals[0];
                let mut ti: *mut c_void = std::ptr::null_mut();
                self.check(get_ts(out_val, &mut ti))?;
                let mut dc: usize = 0;
                self.check(get_dc(ti, &mut dc))?;
                let mut dims = [0_i64; 8];
                if dc > dims.len() {
                    rel_ts(ti);
                    rel_val(out_val);
                    rel_val(input_val);
                    return Err(format!("Unexpected output rank {dc}"));
                }
                self.check(get_dims(ti, dims.as_mut_ptr(), dc))?;
                if dc != 4
                    || dims[0] != 1
                    || dims[1] != STEMS_COUNT as i64
                    || dims[2] != 2
                    || dims[3] != n_samples as i64
                {
                    rel_ts(ti);
                    rel_val(out_val);
                    rel_val(input_val);
                    return Err(format!(
                        "Unexpected stems tensor dims: {:?}",
                        &dims[..dc]
                    ));
                }
                rel_ts(ti);

                let mut data_ptr: *mut c_void = std::ptr::null_mut();
                self.check(get_data(out_val, &mut data_ptr))?;
                let base = VOCALS_INDEX * 2 * n_samples;
                let all: &[f32] =
                    std::slice::from_raw_parts(data_ptr as *const f32, STEMS_COUNT * 2 * n_samples);
                let v_l = &all[base..base + n_samples];
                let v_r = &all[base + n_samples..base + 2 * n_samples];
                for k in 0..clen {
                    let w = window[k];
                    out_l[start + k] += v_l[k] * w;
                    out_r[start + k] += v_r[k] * w;
                    w_sum[start + k] += w;
                }

                rel_val(out_val);
                rel_val(input_val);
                on_progress((c + 1) as f64 / n_chunks as f64);
            }
        }

        let mut mono = Vec::with_capacity(total);
        for i in 0..total {
            let w = w_sum[i].max(1e-8);
            mono.push(0.5 * (out_l[i] / w + out_r[i] / w));
        }
        Ok(mono)
    }
}

impl Drop for OrtRuntime {
    fn drop(&mut self) {
        unsafe {
            if !self.session.is_null() {
                let rel: FnReleaseHandle = self.fn_at(IDX_RELEASE_SESSION);
                rel(self.session);
                self.session = std::ptr::null_mut();
            }
            if !self.mem_info.is_null() {
                let rel: FnReleaseHandle = self.fn_at(IDX_RELEASE_MEMORY_INFO);
                rel(self.mem_info);
                self.mem_info = std::ptr::null_mut();
            }
            if !self.session_opts.is_null() {
                let rel: FnReleaseHandle = self.fn_at(IDX_RELEASE_SESSION_OPTIONS);
                rel(self.session_opts);
                self.session_opts = std::ptr::null_mut();
            }
            if !self.env.is_null() {
                let rel: FnReleaseHandle = self.fn_at(IDX_RELEASE_ENV);
                rel(self.env);
                self.env = std::ptr::null_mut();
            }
        }
    }
}

fn decode_stereo_44k_f32(root: &Path, source: &Path) -> Result<(Vec<f32>, Vec<f32>), String> {
    let ffmpeg = crate::audio::find_ffmpeg(root).ok_or_else(|| {
        t("ffmpeg が見つかりません。WAV 以外の音声を読み込むには ffmpeg が必要です。")
            .to_string()
    })?;
    let mut cmd = Command::new(&ffmpeg);
    cmd.args(["-v", "error", "-nostdin"])
        .arg("-i")
        .arg(source)
        .args(["-map", "0:a:0", "-t", &MAX_INPUT_SECONDS.to_string(), "-vn", "-sn", "-dn", "-ac", "2", "-ar", "44100", "-f", "f32le", "pipe:1"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);
    let out = cmd
        .output()
        .map_err(|e| trf!("ffmpeg を起動できません: {}", e))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        let low = err.to_ascii_lowercase();
        if low.contains("matches no streams") || low.contains("does not contain any stream") {
            return Err(trf!("{}に音声トラックがありません（動画の場合は音声が含まれるものを選んでください）。 {}", source.display(), err.trim()));
        }
        return Err(trf!("音声を変換できません: {}", format!("{} ({})", err.trim(), source.display())));
    }
    let frames = out.stdout.len() / 8;
    if frames == 0 {
        return Err(trf!("{}から音声を抽出できませんでした（音声データが空です）。", source.display()));
    }
    let mut l = Vec::with_capacity(frames);
    let mut r = Vec::with_capacity(frames);
    for ch in out.stdout.chunks_exact(8) {
        l.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
        r.push(f32::from_le_bytes([ch[4], ch[5], ch[6], ch[7]]));
    }
    Ok((l, r))
}

fn write_mono_48k_24bit_wav(
    root: &Path,
    dest: &Path,
    mono_44k: &[f32],
) -> Result<(), String> {
    let ffmpeg = crate::audio::find_ffmpeg(root).ok_or_else(|| {
        t("ffmpeg が見つかりません。WAV 以外の音声を読み込むには ffmpeg が必要です。")
            .to_string()
    })?;
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent).map_err(|e| trf!("保存先を作成できません: {}", e))?;
    }
    let partial = dest.with_file_name(format!(
        ".vocal_{}.partial.wav",
        crate::store::uid()
    ));
    let mut bytes = Vec::with_capacity(mono_44k.len() * 4);
    for &v in mono_44k {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let mut cmd = Command::new(&ffmpeg);
    cmd.args(["-v", "error", "-y", "-f", "f32le", "-ar", "44100", "-ac", "1", "-i", "pipe:0", "-ar", "48000", "-ac", "1", "-c:a", "pcm_s24le"])
        .arg(&partial)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);
    let mut child = cmd
        .spawn()
        .map_err(|e| trf!("ffmpeg を起動できません: {}", e))?;
    if let Some(mut stdin) = child.stdin.take() {
        if let Err(e) = stdin.write_all(&bytes) {
            let _ = child.kill();
            let _ = child.wait();
            let _ = fs::remove_file(&partial);
            return Err(trf!("音声を変換できません: {}", e));
        }
    }
    let output = child
        .wait_with_output()
        .map_err(|e| trf!("ffmpeg の完了待機に失敗しました: {}", e))?;
    if !output.status.success() {
        let _ = fs::remove_file(&partial);
        let err = String::from_utf8_lossy(&output.stderr);
        return Err(trf!("音声を変換できません: {}", err.trim()));
    }
    match crate::audio::read_wav_mono(&partial) {
        Ok((samples, _sr)) if !samples.is_empty() => {
            if dest.is_file() {
                fs::remove_file(dest).map_err(|e| trf!("ファイルを置き換えできません: {}", e))?;
            }
            fs::rename(&partial, dest).map_err(|e| trf!("ファイルを保存できません: {}", e))?;
            Ok(())
        }
        Ok(_) => {
            let _ = fs::remove_file(&partial);
            Err(trf!("{}から音声を抽出できませんでした（音声データが空です）。", dest.display()))
        }
        Err(e) => {
            let _ = fs::remove_file(&partial);
            Err(trf!("音声を変換できません: {}", e))
        }
    }
}

// ---------------------------------------------------------------------------
// Subprocess entry (the dedicated separation process, separate from TTS)
// ---------------------------------------------------------------------------

pub fn main_entry(args: &[String], root: &Path) -> i32 {
    if let Ok(settings) = load_lang_only(root) {
        crate::i18n::set_lang(crate::i18n::lang_index(&settings));
    }
    let mut source: Option<PathBuf> = None;
    let mut dest: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--root" => {
                i += 2;
            }
            "--in" => {
                source = args.get(i + 1).map(PathBuf::from);
                i += 2;
            }
            "--out" => {
                dest = args.get(i + 1).map(PathBuf::from);
                i += 2;
            }
            _ => {
                eprintln!("error: unexpected argument {}", args[i]);
                return 2;
            }
        }
    }
    let (Some(source), Some(dest)) = (source, dest) else {
        eprintln!("error: --in and --out are required");
        return 2;
    };
    match run_subprocess(root, &source, &dest) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("error: {e}");
            1
        }
    }
}

fn load_lang_only(root: &Path) -> Result<String, ()> {
    let s = std::fs::read_to_string(root.join("config").join("settings.json")).map_err(|_| ())?;
    let v: serde_json::Value = serde_json::from_str(&s).map_err(|_| ())?;
    v.get("language")
        .and_then(|x| x.as_str())
        .map(|s| s.to_string())
        .ok_or(())
}

fn run_subprocess(root: &Path, source: &Path, dest: &Path) -> Result<(), String> {
    if !source.is_file() {
        return Err(trf!("音声ファイルが見つかりません: {}", source.display()));
    }
    if !model_path(root).is_file() || !ort_dll_path(root).is_file() {
        return Err("Vocal separation model or ONNX Runtime DLL is missing (parent must run ensure_assets first).".to_string());
    }
    let (l, r) = decode_stereo_44k_f32(root, source)?;
    let mut rt = OrtRuntime::new(root)?;
    rt.load_session(&model_path(root))?;
    let mono = rt.separate_stereo(&l, &r, |p| {
        eprintln!("vocal-progress:{p:.4}");
    })?;
    drop(rt);
    write_mono_48k_24bit_wav(root, dest, &mono)
}

// ---------------------------------------------------------------------------
// Parent-side orchestration (asset download + isolated child process)
// ---------------------------------------------------------------------------

/// Run the dedicated vocal extraction circuit and produce `dest` (48 kHz mono 24-bit WAV).
/// `on_progress` receives `(label, fraction_in_0_1)`.
pub fn extract_clean_voice(
    root: &Path,
    source: &Path,
    dest: &Path,
    on_progress: &mut dyn FnMut(&str, f32),
    cancel: &AtomicBool,
) -> Result<(), String> {
    if !source.is_file() {
        return Err(trf!("音声ファイルが見つかりません: {}", source.display()));
    }
    on_progress(t("人声分離の準備中…"), 0.0);
    ensure_assets(root, &mut |label: &str, f: f32| on_progress(label, f * 0.35), cancel)?;
    if cancel.load(Ordering::Relaxed) {
        return Err(t("中止しました。").to_string());
    }

    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent).map_err(|e| trf!("保存先を作成できません: {}", e))?;
    }
    let exe = std::env::current_exe().map_err(|e| trf!("実行ファイルパスを取得できません: {}", e))?;
    let mut cmd = Command::new(exe);
    cmd.arg("vocal-extract")
        .arg("--root")
        .arg(root)
        .arg("--in")
        .arg(source)
        .arg("--out")
        .arg(dest)
        .env("IRODORI_ROOT", root)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let mut child = cmd
        .spawn()
        .map_err(|e| trf!("人声分離プロセスを起動できません: {}", e))?;
    let progress_milli = Arc::new(AtomicU32::new(0));
    let err_text = Arc::new(Mutex::new(String::new()));
    if let Some(stderr) = child.stderr.take() {
        let pm = progress_milli.clone();
        let et = err_text.clone();
        std::thread::spawn(move || {
            let reader = BufReader::new(stderr);
            for line in reader.lines() {
                let Ok(line) = line else { break };
                if let Some(rest) = line.strip_prefix("vocal-progress:") {
                    if let Ok(f) = rest.trim().parse::<f64>() {
                        pm.store((f.clamp(0.0, 1.0) * 1000.0) as u32, Ordering::Relaxed);
                    }
                } else {
                    let mut guard = et.lock().unwrap_or_else(|p| p.into_inner());
                    if guard.len() < 16_384 {
                        if !guard.is_empty() {
                            guard.push('\n');
                        }
                        guard.push_str(&line);
                    }
                }
            }
        });
    }

    let start = Instant::now();
    let exit_status = loop {
        if cancel.load(Ordering::Relaxed) {
            let _ = child.kill();
            let _ = child.wait();
            let _ = fs::remove_file(dest);
            on_progress(t("中止しました。"), 0.0);
            return Err(t("中止しました。").to_string());
        }
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if start.elapsed().as_secs() > SUBPROCESS_TIMEOUT_SECS {
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = fs::remove_file(dest);
                    return Err(trf!("人声分離がタイムアウトしました（{}秒）。", SUBPROCESS_TIMEOUT_SECS));
                }
                let f = progress_milli.load(Ordering::Relaxed) as f32 / 1000.0;
                on_progress(t("人声のみ抽出中（BGM・音楽を除去）…"), 0.35 + f * 0.6);
                std::thread::sleep(Duration::from_millis(100));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(trf!("人声分離プロセスの監視に失敗しました: {}", e));
            }
        }
    };

    std::thread::sleep(Duration::from_millis(50));
    let stderr_txt = err_text.lock().map(|s| s.clone()).unwrap_or_default();
    if !exit_status.success() {
        // Clean partial output if the child wrote one before failing.
        for entry in fs::read_dir(dest.parent().unwrap_or(Path::new(".")))
            .into_iter()
            .flatten()
            .flatten()
        {
            let p = entry.path();
            if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                if name.starts_with(".vocal_") && name.ends_with(".partial.wav") {
                    let _ = fs::remove_file(p);
                }
            }
        }
        let msg = stderr_txt
            .lines()
            .find(|l| l.starts_with("error: "))
            .map(|l| l["error: ".len()..].to_string())
            .unwrap_or_else(|| {
                if stderr_txt.trim().is_empty() {
                    format!("vocal-extract exited with code {:?}", exit_status.code())
                } else {
                    stderr_txt.trim().to_string()
                }
            });
        return Err(msg);
    }
    on_progress(t("人声のみの音声を検証中…"), 0.96);
    let dur = crate::audio::wav_duration_seconds(dest)
        .map_err(|e| trf!("抽出された人声音声ファイルを確認できません: {}", e))?;
    if dur <= 0.0 {
        let _ = fs::remove_file(dest);
        return Err(t("参照音声は 1～120 秒にしてください。").to_string());
    }
    on_progress(t("人声のみ抽出が完了しました"), 1.0);
    Ok(())
}

pub(crate) fn extract_voice_arg_present(args: &[String], name: &str) -> Option<bool> {
    if args.iter().any(|a| a == name) {
        Some(true)
    } else if args.iter().any(|a| a == &format!("--no-{}", &name[2..])) {
        Some(false)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlap_window_and_chunk_plan_match_reference() {
        let n = SEGMENT_SAMPLES;
        assert_eq!(n, SEGMENT_SAMPLES);
        assert_eq!(n, 343_980);
        let stride = n - n / 4;
        assert_eq!(stride, 257_985);
        let w = overlap_window(n);
        assert_eq!(w.len(), n);
        assert!((w[0] - 0.0).abs() < 1e-6);
        assert!((w[n - 1] - 0.0).abs() < 1e-6);
        assert!((w[85_995] - 1.0).abs() < 1e-6);
        // window plus shifted neighbor covers 1.0 in overlap region
        assert!(w[42_998] > 0.49 && w[42_998] < 0.51);

        // 63.99 s @ 44.1 kHz -> ceil(2822156 / 257985) = 11? compute exact
        let total = 64 * 44_100;
        let n_chunks = chunk_count(total, stride);
        let last_start = (n_chunks - 1) * stride;
        assert!(last_start < total);
        assert!(n_chunks >= 2);
        assert_eq!(chunk_count(0, stride), 0);
        assert_eq!(chunk_count(1, stride), 1);
    }

    #[test]
    fn video_inputs_default_to_vocal_extraction_audio_not() {
        assert!(default_extract_for_source(Path::new("clip.mp4")));
        assert!(default_extract_for_source(Path::new("movie.MKV")));
        assert!(!default_extract_for_source(Path::new("voice.wav")));
        assert!(!default_extract_for_source(Path::new("voice.mp3")));
    }

    #[test]
    fn pinned_asset_hashes_are_well_formed() {
        assert_eq!(VOCAL_MODEL_SHA256.len(), 64);
        assert_eq!(ORT_NUGET_SHA256.len(), 64);
        assert_eq!(ORT_DLL_SHA256.len(), 64);
        assert_eq!(ORT_SHARED_DLL_SHA256.len(), 64);
        assert!(VOCAL_MODEL_URL.starts_with("https://huggingface.co/"));
        assert!(ORT_NUGET_URL.starts_with("https://www.nuget.org/"));
    }
}
