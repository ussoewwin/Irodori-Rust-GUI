//! Dedicated vocal-separation circuit (fully independent from the TTS engine).
//!
//! Extracts vocals only (removes music / BGM) from an audio or video source file
//! using KimberleyJSN Mel-Band-RoFormer (Kim Vocal 2, FP16 fused-Attention ONNX, MIT)
//! running on official ONNX Runtime GPU (`onnxruntime.dll`, MIT) CUDA Execution Provider
//! loaded dynamically via `libloading` with automatic CPU fallback.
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

// Pinned model: nyatori/mel-band-roformer-vocals-onnx (MIT, KimberleyJSN Kim Vocal 2,
// FP16 weights with FP32 STFT/mask/iSTFT and Opset 23 fused Attention).
pub const VOCAL_MODEL_FILENAME: &str = "melband_roformer_vocals_fp16_fused.onnx";
pub const VOCAL_MODEL_URL: &str =
    "https://huggingface.co/nyatori/mel-band-roformer-vocals-onnx/resolve/a4bf2639781cafb8b9f91bbda55c3ec625131695/melband_roformer_vocals_fp16_fused.onnx";
pub const VOCAL_MODEL_SIZE: u64 = 494_813_618;
pub const VOCAL_MODEL_SHA256: &str =
    "04f378a96be92607dc918ce21f5bb94096edb9737ac744a50c250fb3aa09eba6";

// Official ONNX Runtime GPU NuGet package (MIT), pinned version and verified hashes.
pub const ORT_VERSION: &str = "1.32.0";
pub const ORT_NUGET_URL: &str =
    "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.gpu.windows/1.32.0/microsoft.ml.onnxruntime.gpu.windows.1.32.0.nupkg";
pub const ORT_NUGET_SIZE: u64 = 155_209_053;
pub const ORT_NUGET_SHA256: &str =
    "485c1af4e5719d7336c2f1cdf6d3342a3fcec88d3bad9621e33a283fff77c4c7";

pub const ORT_DLL_SIZE: u64 = 21_034_296;
pub const ORT_DLL_SHA256: &str =
    "482ef0ced4d3dd035e61066e8672bae02b32ab835dc49a2ffc154809c94149c6";
pub const ORT_SHARED_DLL_SIZE: u64 = 21_816;
pub const ORT_SHARED_DLL_SHA256: &str =
    "c65bec36d453ae3439c6eeac993d6c989c1328a0ae11e079c9cdd9f7fbc6eec9";
pub const ORT_CUDA_DLL_SIZE: u64 = 195_548_512;
pub const ORT_CUDA_DLL_SHA256: &str =
    "a101b256c0dc39280542b517d911e006bde3719aaf5b3e7ad8b5af74642b967f";

const SAMPLE_RATE_INTERNAL: u32 = 44_100;
const SEGMENT_SAMPLES: usize = 352_800; // 8.0 s * 44100 Hz
const STEMS_COUNT: usize = 2; // [vocals, accompaniment]
const VOCALS_INDEX: usize = 0;
const ACCOMP_INDEX: usize = 1;
const SUBPROCESS_TIMEOUT_SECS: u64 = 1800;

// OrtApi indices from onnxruntime_c_api.h v1.32.0 (ORT_API_VERSION = 32).
// The OrtApi layout for a given API version is frozen by the ONNX Runtime ABI contract.
const IDX_GET_ERR_MSG: usize = 2;
const IDX_RELEASE_STATUS: usize = 93;
const IDX_CREATE_ENV: usize = 3;
const IDX_RELEASE_ENV: usize = 92;
const IDX_CREATE_SESSION_OPTIONS: usize = 10;
const IDX_RELEASE_SESSION_OPTIONS: usize = 100;
const IDX_DISABLE_MEM_PATTERN: usize = 17;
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
const IDX_GET_TENSOR_ELEMENT_TYPE: usize = 60;
const IDX_GET_DIMENSIONS_COUNT: usize = 61;
const IDX_GET_DIMENSIONS: usize = 62;
const IDX_RELEASE_TENSOR_TYPE_AND_SHAPE: usize = 99;
const IDX_RELEASE_VALUE: usize = 96;
const IDX_APPEND_CUDA_V2: usize = 204;
const IDX_CREATE_CUDA_OPTIONS: usize = 205;
const IDX_RELEASE_CUDA_OPTIONS: usize = 208;

const ORT_API_VERSION_TO_LOAD: u32 = 32;
const ORT_LOGGING_LEVEL_ERROR: c_int = 3;
const ORT_ENABLE_ALL: c_int = 99;
const ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: c_int = 1;
const ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16: c_int = 10;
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

fn ort_cuda_dll_path(root: &Path) -> PathBuf {
    ort_dir(root).join("onnxruntime_providers_cuda.dll")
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
        && verify_file(&ort_shared_dll_path(root), ORT_SHARED_DLL_SIZE, ORT_SHARED_DLL_SHA256, cancel)
        && verify_file(&ort_cuda_dll_path(root), ORT_CUDA_DLL_SIZE, ORT_CUDA_DLL_SHA256, cancel);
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
        extract_one(
            "runtimes/win-x64/native/onnxruntime_providers_cuda.dll",
            &ort_cuda_dll_path(root),
            ORT_CUDA_DLL_SIZE,
            ORT_CUDA_DLL_SHA256,
        )?;
        // Remove downloaded NuGet archive once all DLLs are verified and placed.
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

/// Strictly positive periodic Hann window (COLA-exact at 50% and 75% overlap).
fn hann_window(segment: usize) -> Vec<f32> {
    if segment == 0 {
        return Vec::new();
    }
    let denom = segment as f64;
    (0..segment)
        .map(|k| (0.5 * (1.0 - (2.0 * std::f64::consts::PI * (k as f64 + 0.5) / denom).cos())) as f32)
        .collect()
}

/// Mirror-reflect an out-of-bounds index into `0..len` (handles arbitrary `pad >= len`).
fn reflect_index(idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let period = (2 * (len - 1)) as isize;
    let mut m = idx.rem_euclid(period);
    if m >= len as isize {
        m = period - m;
    }
    m as usize
}

fn reflect_pad_stereo(l: &[f32], r: &[f32], pad: usize) -> (Vec<f32>, Vec<f32>) {
    let n = l.len();
    let out_len = n + pad * 2;
    let mut pl = Vec::with_capacity(out_len);
    let mut pr = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src = reflect_index(i as isize - pad as isize, n);
        pl.push(l[src]);
        pr.push(r[src]);
    }
    (pl, pr)
}

/// Gentle V/A residual bleed suppression using exact time-aligned vocals & accompaniment stems.
/// Attenuates only deep non-speech regions (`v_db < v_ref_db - 32` AND `a_db - v_db > 10`) down
/// to `-24 dB` with fast `30 ms` attack and smooth `200 ms` release; active speech stays at `1.0`.
fn suppress_residual_bgm_bleed(
    v_l: &mut [f32],
    v_r: &mut [f32],
    a_l: &[f32],
    a_r: &[f32],
    sr: u32,
) {
    let total = v_l.len().min(v_r.len()).min(a_l.len()).min(a_r.len());
    let win = (sr as usize / 50).max(1); // 20 ms
    if total < win || sr == 0 {
        return;
    }
    let n_frames = (total + win - 1) / win;
    let mut v_dbs = Vec::with_capacity(n_frames);
    let mut a_dbs = Vec::with_capacity(n_frames);
    let mut active_v = Vec::new();
    for f in 0..n_frames {
        let s = f * win;
        let e = (s + win).min(total);
        let cnt = (e - s) as f64;
        let mut vsq = 0.0_f64;
        let mut asq = 0.0_f64;
        for i in s..e {
            vsq += 0.5 * ((v_l[i] as f64).powi(2) + (v_r[i] as f64).powi(2));
            asq += 0.5 * ((a_l[i] as f64).powi(2) + (a_r[i] as f64).powi(2));
        }
        let vdb = 20.0 * (vsq / cnt).sqrt().max(1e-9).log10();
        let adb = 20.0 * (asq / cnt).sqrt().max(1e-9).log10();
        v_dbs.push(vdb);
        a_dbs.push(adb);
        if vdb > -80.0 {
            active_v.push(vdb);
        }
    }
    if active_v.is_empty() {
        return;
    }
    active_v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let p85_idx = ((active_v.len() - 1) as f64 * 0.85).round() as usize;
    let v_ref_db = active_v[p85_idx].clamp(-36.0, -6.0);
    let floor_gain = 10.0_f64.powf(-24.0 / 20.0); // ~0.063 (-24 dB)
    let speech_gate_db = v_ref_db - 32.0;

    let mut targets = vec![1.0_f64; n_frames];
    for f in 0..n_frames {
        if v_dbs[f] < speech_gate_db && (a_dbs[f] - v_dbs[f]) > 10.0 {
            // Smooth ramp over 12 dB below gate down to floor_gain.
            let deficit = ((speech_gate_db - v_dbs[f]) / 12.0).clamp(0.0, 1.0);
            let ratio_scale = (((a_dbs[f] - v_dbs[f]) - 10.0) / 10.0).clamp(0.0, 1.0);
            let atten = deficit * ratio_scale;
            targets[f] = 1.0 - atten * (1.0 - floor_gain);
        }
    }

    // Smooth gain per sample: fast 30 ms attack (opening toward 1.0), 200 ms release (closing).
    let attack_coeff = (-1.0 / (0.030 * sr as f64)).exp();
    let release_coeff = (-1.0 / (0.200 * sr as f64)).exp();
    let mut gain = 1.0_f64;
    for i in 0..total {
        let tgt = targets[i / win];
        let coeff = if tgt > gain { attack_coeff } else { release_coeff };
        gain = coeff * gain + (1.0 - coeff) * tgt;
        let g = gain as f32;
        v_l[i] *= g;
        v_r[i] *= g;
    }
}

/// Phase-coherent stereo-to-mono downmix: inverts right polarity on anti-phase stereo
/// (`corr < -0.25`) and preserves level on strongly panned speech.
fn coherent_stereo_to_mono(l: &[f32], r: &[f32]) -> Vec<f32> {
    let n = l.len().min(r.len());
    if n == 0 {
        return Vec::new();
    }
    let mut e_l = 0.0_f64;
    let mut e_r = 0.0_f64;
    let mut dot = 0.0_f64;
    for i in 0..n {
        let lv = l[i] as f64;
        let rv = r[i] as f64;
        e_l += lv * lv;
        e_r += rv * rv;
        dot += lv * rv;
    }
    let r_sign = if e_l > 1e-12 && e_r > 1e-12 {
        let corr = dot / (e_l * e_r).sqrt();
        if corr < -0.25 { -1.0_f32 } else { 1.0_f32 }
    } else {
        1.0_f32
    };
    let (w_l, w_r) = if e_l > 4.0 * e_r && e_l > 1e-12 {
        let tot = e_l + e_r;
        let raw_l = e_l / tot;
        let raw_r = e_r / tot;
        // Blend energy-weighted sum toward unity-RMS preservation on panned mono speech.
        let norm = (raw_l + raw_r).max(1e-9);
        ((raw_l / norm) as f32, (raw_r / norm) as f32)
    } else if e_r > 4.0 * e_l && e_r > 1e-12 {
        let tot = e_l + e_r;
        let raw_l = e_l / tot;
        let raw_r = e_r / tot;
        let norm = (raw_l + raw_r).max(1e-9);
        ((raw_l / norm) as f32, (raw_r / norm) as f32)
    } else {
        (0.5_f32, 0.5_f32)
    };
    let mut mono = Vec::with_capacity(n);
    for i in 0..n {
        let s = w_l * l[i] + w_r * r_sign * r[i];
        mono.push(if s.is_finite() { s } else { 0.0 });
    }
    mono
}

/// Zero-phase 2nd-order Butterworth high-pass filter at 55 Hz (forward-backward pass).
fn highpass_subbass_55hz(samples: &mut [f32], sr: u32) {
    if samples.len() < 16 || sr < 1000 {
        return;
    }
    let fc = 55.0_f64;
    let w0 = 2.0 * std::f64::consts::PI * fc / sr as f64;
    let cos_w0 = w0.cos();
    let alpha = w0.sin() / std::f64::consts::SQRT_2;
    let a0 = 1.0 + alpha;
    let b0 = ((1.0 + cos_w0) * 0.5) / a0;
    let b1 = (-(1.0 + cos_w0)) / a0;
    let b2 = ((1.0 + cos_w0) * 0.5) / a0;
    let a1 = (-2.0 * cos_w0) / a0;
    let a2 = (1.0 - alpha) / a0;

    let run_biquad = |buf: &mut [f32]| {
        let mut x1 = 0.0_f64;
        let mut x2 = 0.0_f64;
        let mut y1 = 0.0_f64;
        let mut y2 = 0.0_f64;
        for s in buf.iter_mut() {
            let x0 = *s as f64;
            let y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
            x2 = x1;
            x1 = x0;
            y2 = y1;
            y1 = y0;
            *s = if y0.is_finite() { y0 as f32 } else { 0.0 };
        }
    };

    run_biquad(samples);
    samples.reverse();
    run_biquad(samples);
    samples.reverse();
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
/// Convert IEEE-754 binary16 (`float16`) bits to `f32` (handles zero, subnormals, normals, Inf, NaN).
#[inline]
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    let out_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal: normalize mantissa into IEEE-754 float32.
            let mut m = mant;
            let mut e: i32 = 127 - 15 + 1;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | ((e as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(out_bits)
}

type FnGetTensorData = unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> *mut c_void;
type FnGetTypeShape = unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> *mut c_void;
type FnGetElemType = unsafe extern "system" fn(*mut c_void, *mut c_int) -> *mut c_void;
type FnGetDimCount = unsafe extern "system" fn(*mut c_void, *mut usize) -> *mut c_void;
type FnGetDims = unsafe extern "system" fn(*mut c_void, *mut i64, usize) -> *mut c_void;

type FnDisableMemPattern = unsafe extern "system" fn(*mut c_void) -> *mut c_void;
type FnCreateCudaOptions = unsafe extern "system" fn(*mut *mut c_void) -> *mut c_void;
type FnAppendCudaV2 = unsafe extern "system" fn(*mut c_void, *const c_void) -> *mut c_void;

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
    using_gpu: bool,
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
                using_gpu: false,
            };

            let create_env: FnCreateEnv = rt.fn_at(IDX_CREATE_ENV);
            let logid = CString::new("irodori-vocal-extract").unwrap();
            let st = create_env(ORT_LOGGING_LEVEL_ERROR, logid.as_ptr(), &mut rt.env);
            rt.check(st)?;

            let create_mem: FnCreateCpuMemoryInfo = rt.fn_at(IDX_CREATE_CPU_MEMORY_INFO);
            let st = create_mem(ORT_DEVICE_ALLOCATOR, ORT_MEM_TYPE_DEFAULT, &mut rt.mem_info);
            rt.check(st)?;

            let get_alloc: FnGetAllocatorDefault = rt.fn_at(IDX_GET_ALLOCATOR_DEFAULT);
            let st = get_alloc(&mut rt.allocator);
            rt.check(st)?;

            Ok(rt)
        }
    }

    fn build_session_opts(&self, enable_cuda: bool) -> Result<(*mut c_void, bool), String> {
        unsafe {
            let create_sopts: FnCreateSessionOptions = self.fn_at(IDX_CREATE_SESSION_OPTIONS);
            let mut opts: *mut c_void = std::ptr::null_mut();
            self.check(create_sopts(&mut opts))?;

            let set_threads: FnSetSessionOptInt = self.fn_at(IDX_SET_INTRA_OP_THREADS);
            let _ = self.check(set_threads(opts, 0));
            let set_opt: FnSetSessionOptInt = self.fn_at(IDX_SET_SESSION_GRAPH_OPT);
            let _ = self.check(set_opt(opts, ORT_ENABLE_ALL));

            let mut using_gpu = false;
            if enable_cuda {
                let disable_mem: FnDisableMemPattern = self.fn_at(IDX_DISABLE_MEM_PATTERN);
                let _ = self.check(disable_mem(opts));

                let create_cuda: FnCreateCudaOptions = self.fn_at(IDX_CREATE_CUDA_OPTIONS);
                let append_cuda: FnAppendCudaV2 = self.fn_at(IDX_APPEND_CUDA_V2);
                let release_cuda: FnReleaseHandle = self.fn_at(IDX_RELEASE_CUDA_OPTIONS);
                let mut cuda_opts: *mut c_void = std::ptr::null_mut();
                match self.check(create_cuda(&mut cuda_opts)) {
                    Ok(()) if !cuda_opts.is_null() => {
                        match self.check(append_cuda(opts, cuda_opts)) {
                            Ok(()) => using_gpu = true,
                            Err(e) => {
                                eprintln!("vocal-warn: CUDA EP init failed ({e}); falling back to CPU");
                            }
                        }
                        release_cuda(cuda_opts);
                    }
                    Ok(()) => {
                        eprintln!("vocal-warn: CUDA EP options returned null; falling back to CPU");
                    }
                    Err(e) => {
                        eprintln!("vocal-warn: CUDA EP options create failed ({e}); falling back to CPU");
                    }
                }
            }
            Ok((opts, using_gpu))
        }
    }

    fn recreate_session_internal(&mut self, model: &Path, try_cuda: bool) -> Result<(), String> {
        unsafe {
            if !self.session.is_null() {
                let rel: FnReleaseHandle = self.fn_at(IDX_RELEASE_SESSION);
                rel(self.session);
                self.session = std::ptr::null_mut();
            }
            if !self.session_opts.is_null() {
                let rel: FnReleaseHandle = self.fn_at(IDX_RELEASE_SESSION_OPTIONS);
                rel(self.session_opts);
                self.session_opts = std::ptr::null_mut();
            }
        }
        let (opts, gpu_active) = self.build_session_opts(try_cuda)?;
        self.session_opts = opts;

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
        }
        self.using_gpu = gpu_active;
        Ok(())
    }

    fn load_session(&mut self, model: &Path) -> Result<(), String> {
        let force_cpu = std::env::var("IRODORI_VOCAL_CPU")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        if !force_cpu {
            match self.recreate_session_internal(model, true) {
                Ok(()) => {
                    eprintln!(
                        "vocal-device:{}",
                        if self.using_gpu { "CUDA GPU" } else { "CPU" }
                    );
                    return Ok(());
                }
                Err(e) => {
                    eprintln!("vocal-warn: CUDA session create failed ({e}); retrying on CPU");
                }
            }
        }
        self.recreate_session_internal(model, false)?;
        eprintln!("vocal-device:CPU");
        Ok(())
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

    /// Run a single `[1, 2, SEGMENT_SAMPLES]` chunk and write vocals + accompaniment stems into caller buffers.
    fn run_chunk(
        &self,
        in_c: &CString,
        out_c: &CString,
        mix: &mut [f32],
        v_l_out: &mut [f32],
        v_r_out: &mut [f32],
        a_l_out: &mut [f32],
        a_r_out: &mut [f32],
    ) -> Result<(), String> {
        let n_samples = SEGMENT_SAMPLES;
        let in_shape: [i64; 3] = [1, 2, n_samples as i64];
        unsafe {
            let create_tensor: FnCreateTensor = self.fn_at(IDX_CREATE_TENSOR_WITH_DATA);
            let run: FnRun = self.fn_at(IDX_RUN);
            let get_data: FnGetTensorData = self.fn_at(IDX_GET_TENSOR_MUTABLE_DATA);
            let get_ts: FnGetTypeShape = self.fn_at(IDX_GET_TENSOR_TYPE_AND_SHAPE);
            let get_et: FnGetElemType = self.fn_at(IDX_GET_TENSOR_ELEMENT_TYPE);
            let get_dc: FnGetDimCount = self.fn_at(IDX_GET_DIMENSIONS_COUNT);
            let get_dims: FnGetDims = self.fn_at(IDX_GET_DIMENSIONS);
            let rel_ts: FnReleaseHandle = self.fn_at(IDX_RELEASE_TENSOR_TYPE_AND_SHAPE);
            let rel_val: FnReleaseHandle = self.fn_at(IDX_RELEASE_VALUE);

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
                return Err(e);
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
            let mut elem_type: c_int = 0;
            self.check(get_et(ti, &mut elem_type))?;
            rel_ts(ti);

            let mut data_ptr: *mut c_void = std::ptr::null_mut();
            self.check(get_data(out_val, &mut data_ptr))?;
            let total_elems = STEMS_COUNT * 2 * n_samples;
            let v_base = VOCALS_INDEX * 2 * n_samples;
            let a_base = ACCOMP_INDEX * 2 * n_samples;
            match elem_type {
                ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT => {
                    let all: &[f32] = std::slice::from_raw_parts(data_ptr as *const f32, total_elems);
                    for k in 0..n_samples {
                        let vl = all[v_base + k];
                        let vr = all[v_base + n_samples + k];
                        let al = all[a_base + k];
                        let ar = all[a_base + n_samples + k];
                        v_l_out[k] = if vl.is_finite() { vl } else { 0.0 };
                        v_r_out[k] = if vr.is_finite() { vr } else { 0.0 };
                        a_l_out[k] = if al.is_finite() { al } else { 0.0 };
                        a_r_out[k] = if ar.is_finite() { ar } else { 0.0 };
                    }
                }
                ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 => {
                    let all: &[u16] = std::slice::from_raw_parts(data_ptr as *const u16, total_elems);
                    for k in 0..n_samples {
                        let vl = f16_to_f32(all[v_base + k]);
                        let vr = f16_to_f32(all[v_base + n_samples + k]);
                        let al = f16_to_f32(all[a_base + k]);
                        let ar = f16_to_f32(all[a_base + n_samples + k]);
                        v_l_out[k] = if vl.is_finite() { vl } else { 0.0 };
                        v_r_out[k] = if vr.is_finite() { vr } else { 0.0 };
                        a_l_out[k] = if al.is_finite() { al } else { 0.0 };
                        a_r_out[k] = if ar.is_finite() { ar } else { 0.0 };
                    }
                }
                other => {
                    rel_val(out_val);
                    rel_val(input_val);
                    return Err(format!("Unsupported vocal model output element type: {other}"));
                }
            }

            rel_val(out_val);
            rel_val(input_val);
            Ok(())
        }
    }

    /// Run vocal separation on 44.1 kHz stereo (L, R) with reflection padding, center-weighted
    /// Hann overlap-add (75% on GPU / 50% on CPU), gentle V/A bleed suppression, phase-coherent
    /// stereo-to-mono downmix, and 55 Hz zero-phase sub-bass high-pass.
    fn separate_stereo<F: Fn(f64)>(
        &mut self,
        model: &Path,
        l: &[f32],
        r: &[f32],
        on_progress: F,
    ) -> Result<Vec<f32>, String> {
        if l.len() != r.len() || l.is_empty() {
            return Err("Invalid stereo input to vocal separation".to_string());
        }
        let total = l.len();
        let n_samples = SEGMENT_SAMPLES;
        let pad = n_samples / 2;
        let (pad_l, pad_r) = reflect_pad_stereo(l, r, pad);
        let pad_len = pad_l.len();

        let (mut in_name, mut out_name) = self.io_names()?;
        let mut in_c = CString::new(in_name).map_err(|e| e.to_string())?;
        let mut out_c = CString::new(out_name).map_err(|e| e.to_string())?;
        let window = hann_window(n_samples);

        let mut stride = if self.using_gpu { n_samples / 4 } else { n_samples / 2 };
        let mut n_chunks = chunk_count(pad_len.saturating_sub(n_samples), stride) + 1;
        if pad_len <= n_samples {
            n_chunks = 1;
        }

        let mut out_vl = vec![0.0_f32; pad_len];
        let mut out_vr = vec![0.0_f32; pad_len];
        let mut out_al = vec![0.0_f32; pad_len];
        let mut out_ar = vec![0.0_f32; pad_len];
        let mut w_sum = vec![0.0_f32; pad_len];

        let mut mix = vec![0.0_f32; 2 * n_samples];
        let mut tmp_vl = vec![0.0_f32; n_samples];
        let mut tmp_vr = vec![0.0_f32; n_samples];
        let mut tmp_al = vec![0.0_f32; n_samples];
        let mut tmp_ar = vec![0.0_f32; n_samples];

        let mut c = 0usize;
        while c < n_chunks {
            let start = if pad_len <= n_samples {
                0
            } else {
                (c * stride).min(pad_len - n_samples)
            };
            mix[..n_samples].copy_from_slice(&pad_l[start..start + n_samples]);
            mix[n_samples..2 * n_samples].copy_from_slice(&pad_r[start..start + n_samples]);

            let run_t0 = Instant::now();
            if let Err(e) = self.run_chunk(
                &in_c,
                &out_c,
                &mut mix,
                &mut tmp_vl,
                &mut tmp_vr,
                &mut tmp_al,
                &mut tmp_ar,
            ) {
                if self.using_gpu && c == 0 {
                    eprintln!("vocal-warn: CUDA inference failed on first chunk ({e}); retrying on CPU");
                    self.recreate_session_internal(model, false)?;
                    eprintln!("vocal-device:CPU");
                    let names = self.io_names()?;
                    in_name = names.0;
                    out_name = names.1;
                    in_c = CString::new(in_name).map_err(|e2| e2.to_string())?;
                    out_c = CString::new(out_name).map_err(|e2| e2.to_string())?;
                    stride = n_samples / 2;
                    n_chunks = if pad_len <= n_samples {
                        1
                    } else {
                        chunk_count(pad_len.saturating_sub(n_samples), stride) + 1
                    };
                    out_vl.fill(0.0);
                    out_vr.fill(0.0);
                    out_al.fill(0.0);
                    out_ar.fill(0.0);
                    w_sum.fill(0.0);
                    c = 0;
                    continue;
                }
                return Err(trf!("人声分離の推論に失敗しました: {}", e));
            }
            if c == 0 {
                eprintln!(
                    "vocal-chunk0-ms:{} device:{} overlap:{}",
                    run_t0.elapsed().as_millis(),
                    if self.using_gpu { "CUDA" } else { "CPU" },
                    if stride == n_samples / 4 { "75%" } else { "50%" }
                );
            }

            for k in 0..n_samples {
                let w = window[k];
                out_vl[start + k] += tmp_vl[k] * w;
                out_vr[start + k] += tmp_vr[k] * w;
                out_al[start + k] += tmp_al[k] * w;
                out_ar[start + k] += tmp_ar[k] * w;
                w_sum[start + k] += w;
            }
            on_progress((c + 1) as f64 / n_chunks as f64);
            c += 1;
        }

        let mut v_l = Vec::with_capacity(total);
        let mut v_r = Vec::with_capacity(total);
        let mut a_l = Vec::with_capacity(total);
        let mut a_r = Vec::with_capacity(total);
        for i in 0..total {
            let p = pad + i;
            let w = w_sum[p].max(1e-8);
            v_l.push(out_vl[p] / w);
            v_r.push(out_vr[p] / w);
            a_l.push(out_al[p] / w);
            a_r.push(out_ar[p] / w);
        }

        suppress_residual_bgm_bleed(&mut v_l, &mut v_r, &a_l, &a_r, SAMPLE_RATE_INTERNAL);
        let mut mono = coherent_stereo_to_mono(&v_l, &v_r);
        highpass_subbass_55hz(&mut mono, SAMPLE_RATE_INTERNAL);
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
    let run_decode = |use_soxr: bool| -> Result<std::process::Output, String> {
        let mut cmd = Command::new(&ffmpeg);
        cmd.args(["-v", "error", "-nostdin"])
            .arg("-i")
            .arg(source)
            .args(["-map", "0:a:0", "-vn", "-sn", "-dn"]);
        if use_soxr {
            cmd.args(["-af", "aresample=resampler=soxr:precision=33:cheby=1"]);
        }
        cmd.args(["-ac", "2", "-ar", "44100", "-f", "f32le", "pipe:1"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(windows)]
        cmd.creation_flags(CREATE_NO_WINDOW);
        cmd.output()
            .map_err(|e| trf!("ffmpeg を起動できません: {}", e))
    };
    let mut out = run_decode(true)?;
    if !out.status.success() {
        let err_low = String::from_utf8_lossy(&out.stderr).to_ascii_lowercase();
        if err_low.contains("soxr") || err_low.contains("resampler") {
            out = run_decode(false)?;
        }
    }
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
    let run_encode = |use_soxr: bool| -> Result<std::process::Output, String> {
        let mut cmd = Command::new(&ffmpeg);
        cmd.args(["-v", "error", "-y", "-f", "f32le", "-ar", "44100", "-ac", "1", "-i", "pipe:0"]);
        if use_soxr {
            cmd.args(["-af", "aresample=resampler=soxr:precision=33:cheby=1"]);
        }
        cmd.args(["-ar", "48000", "-ac", "1", "-c:a", "pcm_s24le"])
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
        child
            .wait_with_output()
            .map_err(|e| trf!("ffmpeg の完了待機に失敗しました: {}", e))
    };
    let mut output = run_encode(true)?;
    if !output.status.success() {
        let err_low = String::from_utf8_lossy(&output.stderr).to_ascii_lowercase();
        if err_low.contains("soxr") || err_low.contains("resampler") {
            let _ = fs::remove_file(&partial);
            output = run_encode(false)?;
        }
    }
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
    let model = model_path(root);
    let mut rt = OrtRuntime::new(root)?;
    rt.load_session(&model)?;
    let mono = rt.separate_stereo(&model, &l, &r, |p| {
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
        return Err(t("抽出された音声が空です。").to_string());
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
    fn hann_window_is_strictly_positive_and_cola() {
        let n = SEGMENT_SAMPLES;
        assert_eq!(n, 352_800);
        let w = hann_window(n);
        assert_eq!(w.len(), n);
        assert!(w[0] > 0.0 && w[n - 1] > 0.0);
        assert!((w[n / 2] - 1.0).abs() < 1e-4);
        // 50% overlap COLA sum == 1.0
        for i in [0, 1234, n / 4, n / 2 - 1] {
            let sum = w[i] + w[i + n / 2];
            assert!((sum - 1.0).abs() < 1e-4, "50% COLA mismatch at {i}: {sum}");
        }
        // 75% overlap COLA sum == 2.0
        let hop = n / 4;
        for i in [0, 777, hop - 1] {
            let sum = w[i] + w[i + hop] + w[i + hop * 2] + w[i + hop * 3];
            assert!((sum - 2.0).abs() < 1e-4, "75% COLA mismatch at {i}: {sum}");
        }
    }

    #[test]
    fn reflect_pad_handles_short_and_normal_clips() {
        let l = vec![1.0_f32, 2.0, 3.0, 4.0];
        let r = vec![10.0_f32, 20.0, 30.0, 40.0];
        let (pl, pr) = reflect_pad_stereo(&l, &r, 6);
        assert_eq!(pl.len(), 16);
        assert_eq!(pr.len(), 16);
        assert_eq!(&pl[6..10], &l[..]);
        assert_eq!(pl[5], 2.0);
        assert_eq!(pl[4], 3.0);
        assert_eq!(pl[10], 3.0);
        assert_eq!(pl[11], 2.0);
        assert_eq!(pr[5], 20.0);
    }

    #[test]
    fn coherent_stereo_to_mono_handles_center_panned_and_antiphase() {
        let n = 1024;
        let sig: Vec<f32> = (0..n).map(|i| 0.3 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 44_100.0).sin()).collect();
        // Centered stereo
        let mono_c = coherent_stereo_to_mono(&sig, &sig);
        assert!((mono_c[100] - sig[100]).abs() < 1e-5);
        // Anti-phase stereo must NOT cancel to zero
        let neg: Vec<f32> = sig.iter().map(|x| -x).collect();
        let mono_a = coherent_stereo_to_mono(&sig, &neg);
        assert!((mono_a[100] - sig[100]).abs() < 1e-5);
        // Hard-panned left must preserve full amplitude
        let zeros = vec![0.0_f32; n];
        let mono_p = coherent_stereo_to_mono(&sig, &zeros);
        assert!((mono_p[100] - sig[100]).abs() < 1e-5);
    }

    #[test]
    fn suppress_residual_bgm_bleed_preserves_speech_and_attenuates_bgm_only_gaps() {
        let sr = 44_100u32;
        let len = sr as usize * 3;
        let mut v_l = vec![0.0_f32; len];
        let mut v_r = vec![0.0_f32; len];
        let mut a_l = vec![0.0_f32; len];
        let mut a_r = vec![0.0_f32; len];
        for i in 0..len {
            let t = i as f32 / sr as f32;
            let bgm = 0.25 * (2.0 * std::f32::consts::PI * 150.0 * t).sin();
            a_l[i] = bgm;
            a_r[i] = bgm;
            if i < sr as usize {
                // Active speech
                let sp = 0.30 * (2.0 * std::f32::consts::PI * 300.0 * t).sin();
                v_l[i] = sp;
                v_r[i] = sp;
            } else {
                // Faint residual BGM bleed (-46 dB below speech)
                let bleed = 0.0015 * (2.0 * std::f32::consts::PI * 150.0 * t).sin();
                v_l[i] = bleed;
                v_r[i] = bleed;
            }
        }
        let orig_speech_rms: f64 = (v_l[..sr as usize].iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / sr as f64).sqrt();
        let orig_bleed_rms: f64 = (v_l[sr as usize * 2..].iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / sr as f64).sqrt();
        suppress_residual_bgm_bleed(&mut v_l, &mut v_r, &a_l, &a_r, sr);
        let new_speech_rms: f64 = (v_l[..sr as usize].iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / sr as f64).sqrt();
        let new_bleed_rms: f64 = (v_l[sr as usize * 2..].iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / sr as f64).sqrt();
        assert!((new_speech_rms - orig_speech_rms).abs() / orig_speech_rms < 0.01);
        assert!(new_bleed_rms < orig_bleed_rms * 0.25, "bleed not attenuated: {orig_bleed_rms} -> {new_bleed_rms}");
    }

    #[test]
    fn highpass_subbass_55hz_cuts_rumble_and_preserves_voice_band() {
        let sr = 44_100u32;
        let len = sr as usize * 2;
        let mk = |f: f32| -> Vec<f32> {
            (0..len).map(|i| 0.3 * (2.0 * std::f32::consts::PI * f * i as f32 / sr as f32).sin()).collect()
        };
        let mut sub = mk(20.0);
        let mut voice = mk(300.0);
        highpass_subbass_55hz(&mut sub, sr);
        highpass_subbass_55hz(&mut voice, sr);
        let rms = |xs: &[f32]| (xs.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / xs.len() as f64).sqrt();
        assert!(rms(&sub[sr as usize / 4..len - sr as usize / 4]) < 0.03);
        assert!(rms(&voice[sr as usize / 4..len - sr as usize / 4]) > 0.20);
    }

    #[test]
    fn video_inputs_default_to_vocal_extraction_audio_not() {
        assert!(default_extract_for_source(Path::new("clip.mp4")));
        assert!(default_extract_for_source(Path::new("movie.MKV")));
        assert!(!default_extract_for_source(Path::new("voice.wav")));
        assert!(!default_extract_for_source(Path::new("voice.mp3")));
    }

    #[test]
    fn f16_to_f32_decodes_normals_subnormals_zero_and_negatives() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x8000), -0.0);
        assert!((f16_to_f32(0x3C00) - 1.0).abs() < 1e-6);
        assert!((f16_to_f32(0xBC00) - (-1.0)).abs() < 1e-6);
        assert!((f16_to_f32(0x3800) - 0.5).abs() < 1e-6);
        assert!((f16_to_f32(0x0001) - 5.960_464_5e-8).abs() < 1e-11);
        assert!(f16_to_f32(0x7C00).is_infinite());
        assert!(f16_to_f32(0x7E00).is_nan());
    }

    #[test]
    fn pinned_asset_hashes_are_well_formed() {
        assert_eq!(VOCAL_MODEL_SHA256.len(), 64);
        assert_eq!(ORT_NUGET_SHA256.len(), 64);
        assert_eq!(ORT_DLL_SHA256.len(), 64);
        assert_eq!(ORT_SHARED_DLL_SHA256.len(), 64);
        assert_eq!(ORT_CUDA_DLL_SHA256.len(), 64);
        assert!(VOCAL_MODEL_URL.starts_with("https://huggingface.co/"));
        assert!(ORT_NUGET_URL.starts_with("https://api.nuget.org/"));
    }
}
