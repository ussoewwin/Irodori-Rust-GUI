//! WAV I/O (PCM 24-bit output) and FFmpeg-based helpers.

use std::fs;

use crate::i18n::t;
use crate::trf;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

fn hidden(command: &mut Command) {
    #[cfg(windows)]
    {
        command.creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(not(windows))]
    let _ = command;
}

pub fn find_ffmpeg(root: &Path) -> Option<PathBuf> {
    if let Ok(value) = std::env::var("IRODORI_FFMPEG") {
        let p = PathBuf::from(value);
        if p.is_file() {
            return Some(p);
        }
    }
    let bundled = root.join("runtime/ffmpeg/bin/ffmpeg.exe");
    if bundled.is_file() {
        return Some(bundled);
    }
    let which = Command::new("where")
        .arg("ffmpeg.exe")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8_lossy(&o.stdout).lines().next().map(|s| s.trim().to_string()))
        .map(PathBuf::from)
        .filter(|p| p.is_file());
    if which.is_some() {
        return which;
    }
    let win = PathBuf::from(r"C:\Program Files\ffmpeg\bin\ffmpeg.exe");
    if win.is_file() {
        return Some(win);
    }
    None
}

/// Raw 24-bit little-endian PCM bytes of mono f32 samples.
pub fn pcm24_bytes(samples: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 3);
    for &s in samples {
        let v = (s.clamp(-1.0, 1.0) * 8_388_607.0).round() as i32;
        let v = v.clamp(-8_388_608, 8_388_607);
        let b = v.to_le_bytes();
        out.push(b[0]);
        out.push(b[1]);
        out.push(b[2]);
    }
    out
}

/// In-memory mono 24-bit PCM WAV bytes.
pub fn wav_bytes_pcm24(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    let pcm = pcm24_bytes(samples);
    let data_len = pcm.len() as u64;
    let riff_size = 36u64 + data_len;
    let mut out: Vec<u8> = Vec::with_capacity(44 + pcm.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(riff_size as u32).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 3).to_le_bytes());
    out.extend_from_slice(&3u16.to_le_bytes());
    out.extend_from_slice(&24u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(data_len as u32).to_le_bytes());
    out.extend_from_slice(&pcm);
    out
}

/// Write mono f32 samples as 24-bit PCM WAV.
pub fn write_wav_pcm24(path: &Path, samples: &[f32], sample_rate: u32) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| trf!("フォルダを作成できません {}: {}", parent.display(), e))?;
    }
    fs::write(path, wav_bytes_pcm24(samples, sample_rate))
        .map_err(|e| trf!("WAV を書き込めません {}: {}", path.display(), e))
}

/// Read a WAV as mono f32 (channels are averaged) and its sample rate.
pub fn read_wav_mono(path: &Path) -> Result<(Vec<f32>, u32), String> {
    let mut reader = hound::WavReader::open(path)
        .map_err(|e| trf!("WAV を読み込めません {}: {}", path.display(), e))?;
    let spec = reader.spec();
    let channels = spec.channels.max(1) as usize;
    let bits = spec.bits_per_sample;
    let mut mono: Vec<f32> = Vec::new();
    match spec.sample_format {
        hound::SampleFormat::Float => {
            let mut acc = 0.0f32;
            let mut n = 0usize;
            for (i, s) in reader.samples::<f32>().enumerate() {
                let v = s.map_err(|e| trf!("WAV 読み込みエラー: {}", e))?;
                acc += v;
                n += 1;
                if n == channels {
                    mono.push(acc / channels as f32);
                    acc = 0.0;
                    n = 0;
                }
                let _ = i;
            }
        }
        hound::SampleFormat::Int => {
            let scale = match bits {
                8 => 128.0,
                16 => 32768.0,
                24 => 8_388_608.0,
                32 => 2_147_483_648.0,
                _ => 32768.0,
            } as f32;
            let mut acc = 0.0f32;
            let mut n = 0usize;
            for s in reader.samples::<i32>() {
                let v = s.map_err(|e| trf!("WAV 読み込みエラー: {}", e))? as f32 / scale;
                acc += v;
                n += 1;
                if n == channels {
                    mono.push(acc / channels as f32);
                    acc = 0.0;
                    n = 0;
                }
            }
        }
    }
    Ok((mono, spec.sample_rate))
}

pub fn wav_duration_seconds(path: &Path) -> Result<f64, String> {
    let reader = hound::WavReader::open(path)
        .map_err(|e| trf!("WAV を開けません {}: {}", path.display(), e))?;
    let spec = reader.spec();
    let frames = reader.len() as f64 / spec.channels.max(1) as f64;
    Ok(frames / spec.sample_rate.max(1) as f64)
}

/// Decode any FFmpeg-readable audio file to mono 48 kHz WAV (used for uploads / references).
pub fn normalize_to_wav(root: &Path, source: &Path, dest: &Path) -> Result<(), String> {
    if !source.is_file() {
        return Err(trf!("音声ファイルが見つかりません: {}", source.display()));
    }
    let is_wav = source
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("wav"))
        .unwrap_or(false);
    if is_wav {
        if let Ok((samples, sr)) = read_wav_mono(source) {
            if !samples.is_empty() {
                return write_wav_pcm24(dest, &samples, sr);
            }
        }
    }
    let ffmpeg = find_ffmpeg(root).ok_or_else(|| {
        t("ffmpeg が見つかりません。WAV 以外の音声を読み込むには ffmpeg が必要です。").to_string()
    })?;
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let mut cmd = Command::new(ffmpeg);
    cmd.args(["-v", "error", "-nostdin", "-y", "-i"])
        .arg(source)
        .args(["-t", "121", "-vn", "-ac", "1", "-ar", "48000", "-c:a", "pcm_s24le"])
        .arg(dest);
    hidden(&mut cmd);
    let output = cmd.output().map_err(|e| trf!("ffmpeg を起動できません: {}", e))?;
    if !output.status.success() {
        let err = String::from_utf8_lossy(&output.stderr);
        return Err(trf!("音声を変換できません: {}", err.trim()));
    }
    Ok(())
}

/// Pitch-preserving tempo change through FFmpeg `atempo`.
pub fn change_speed(root: &Path, source: &Path, speed: f32) -> Result<PathBuf, String> {
    if !speed.is_finite() || !(0.75..=1.5).contains(&speed) {
        return Err(t("話速は 0.75～1.50 倍で指定してください。").to_string());
    }
    if (speed - 1.0).abs() < 1e-6 {
        return Ok(source.to_path_buf());
    }
    let ffmpeg = find_ffmpeg(root)
        .ok_or_else(|| t("話速変更には ffmpeg が必要です（PATH または runtime/ffmpeg/bin）。").to_string())?;
    let stem = source.file_stem().and_then(|s| s.to_str()).unwrap_or("audio");
    let dir = source.parent().unwrap_or_else(|| Path::new("."));
    let target = dir.join(format!(
        "{stem}_speed_{:.2}_{}.wav",
        speed,
        &crate::store::uid()[..8]
    ));
    let partial = target.with_extension("partial.wav");
    let mut cmd = Command::new(ffmpeg);
    cmd.args(["-hide_banner", "-loglevel", "error", "-nostdin", "-n", "-i"])
        .arg(source)
        .args([
            "-map",
            "0:a:0",
            "-af",
            &format!("atempo={speed:.4}"),
            "-c:a",
            "pcm_s24le",
        ])
        .arg(&partial);
    hidden(&mut cmd);
    let output = cmd.output().map_err(|e| trf!("ffmpeg を起動できません: {}", e))?;
    if !output.status.success() {
        let _ = fs::remove_file(&partial);
        let err = String::from_utf8_lossy(&output.stderr);
        return Err(trf!("話速の変更に失敗しました: {}", err.trim()));
    }
    fs::rename(&partial, &target).map_err(|e| {
        let _ = fs::remove_file(&partial);
        trf!("話速変更後のファイルを保存できません: {}", e)
    })?;
    Ok(target)
}

/// Append trailing silence (0..=10 s) to a generated WAV.
pub fn add_silence(source: &Path, seconds: f32) -> Result<PathBuf, String> {
    if !seconds.is_finite() || !(0.0..=10.0).contains(&seconds) {
        return Err(t("終了無音は 0～10 秒で指定してください。").to_string());
    }
    if seconds <= 0.0 {
        return Ok(source.to_path_buf());
    }
    let (mut samples, sr) = read_wav_mono(source)?;
    let extra = (seconds * sr as f32).round() as usize;
    samples.extend(std::iter::repeat(0.0f32).take(extra));
    let dir = source.parent().unwrap_or_else(|| Path::new("."));
    let stem = source.file_stem().and_then(|s| s.to_str()).unwrap_or("audio");
    let target = dir.join(format!("{stem}_tail_{}.wav", &crate::store::uid()[..8]));
    write_wav_pcm24(&target, &samples, sr)?;
    Ok(target)
}

/// Write a minimal WAV header (kept separate so tests can verify the layout).
pub fn wav_header(sample_rate: u32, data_len: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(44);
    out.extend_from_slice(b"RIFF");
    out.write_all(&(36u32 + data_len).to_le_bytes()).unwrap();
    out.extend_from_slice(b"WAVEfmt ");
    out.write_all(&16u32.to_le_bytes()).unwrap();
    out.write_all(&1u16.to_le_bytes()).unwrap();
    out.write_all(&1u16.to_le_bytes()).unwrap();
    out.write_all(&sample_rate.to_le_bytes()).unwrap();
    out.write_all(&(sample_rate * 3).to_le_bytes()).unwrap();
    out.write_all(&3u16.to_le_bytes()).unwrap();
    out.write_all(&24u16.to_le_bytes()).unwrap();
    out.extend_from_slice(b"data");
    out.write_all(&data_len.to_le_bytes()).unwrap();
    out
}


// ------------------------------------------------------------ voice effects (DSP)

/// Multiply samples by a gain factor, clamping to [-1, 1].
pub fn apply_volume(samples: &mut [f32], volume: f32) {
    if !volume.is_finite() || (volume - 1.0).abs() < 1e-6 {
        return;
    }
    for s in samples.iter_mut() {
        *s = (*s * volume).clamp(-1.0, 1.0);
    }
}

/// Adjust interior silence gaps of the rendered speech.
///
/// Gaps shorter than 280 ms are treated as short pauses and set to `short_ms`; longer gaps
/// are treated as long pauses and set to `long_ms`. Leading and trailing silence are left
/// untouched. When both values are at their defaults (150 / 370 ms) the audio is returned
/// as-is to keep the model's natural pauses.
pub fn adjust_pauses(
    samples: &[f32],
    sample_rate: u32,
    short_ms: f32,
    long_ms: f32,
) -> Vec<f32> {
    if samples.is_empty()
        || ((short_ms - 150.0).abs() <= 0.5 && (long_ms - 370.0).abs() <= 0.5)
    {
        return samples.to_vec();
    }
    let sr = sample_rate as f32;
    let peak = samples.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
    if peak <= 1e-6 {
        return samples.to_vec();
    }
    let threshold = (peak * 0.01).max(0.0005);
    let min_gap = ((sr * 0.04).round() as usize).max(1);
    let Some(first) = samples.iter().position(|s| s.abs() >= threshold) else {
        return samples.to_vec();
    };
    let Some(last) = samples.iter().rposition(|s| s.abs() >= threshold) else {
        return samples.to_vec();
    };
    let mut out: Vec<f32> = Vec::with_capacity(samples.len());
    out.extend_from_slice(&samples[..first]);
    let mut last_copied = first;
    let mut i = first;
    while i <= last {
        if samples[i].abs() >= threshold {
            i += 1;
            continue;
        }
        let start = i;
        while i <= last && samples[i].abs() < threshold {
            i += 1;
        }
        let end = i;
        if end - start < min_gap {
            continue;
        }
        out.extend_from_slice(&samples[last_copied..start]);
        let run_ms = (end - start) as f32 * 1000.0 / sr;
        let target_ms = if run_ms < 280.0 { short_ms } else { long_ms };
        let target_len = (target_ms.max(0.0) / 1000.0 * sr).round() as usize;
        out.extend(std::iter::repeat(0.0f32).take(target_len));
        last_copied = end;
    }
    out.extend_from_slice(&samples[last_copied..]);
    out
}

/// Approximate intonation control: expand (factor > 1) or flatten (factor < 1) the
/// short-time loudness envelope around its mean. 1.0 is a no-op.
pub fn apply_intonation_dynamics(samples: &mut [f32], sample_rate: u32, intonation: f32) {
    if samples.is_empty() || !intonation.is_finite() || (intonation - 1.0).abs() <= 0.02 {
        return;
    }
    let hop = ((sample_rate as f32 * 0.01).round() as usize).max(1);
    let windows = samples.len().div_ceil(hop);
    let mut env = Vec::with_capacity(windows);
    for w in 0..windows {
        let start = w * hop;
        let end = ((w + 1) * hop).min(samples.len());
        let rms = (samples[start..end].iter().map(|s| s * s).sum::<f32>()
            / (end - start) as f32)
            .sqrt();
        env.push(rms);
    }
    let mean = env.iter().sum::<f32>() / windows as f32;
    if mean <= 1e-6 {
        return;
    }
    let gains: Vec<f32> = env
        .iter()
        .map(|&e| {
            let n = e / mean;
            (1.0 + (intonation - 1.0) * (n - 1.0) * 0.5).clamp(0.25, 2.5)
        })
        .collect();
    for (i, s) in samples.iter_mut().enumerate() {
        let w = i / hop;
        let pos = i % hop;
        let g = if w + 1 < gains.len() {
            let frac = pos as f32 / hop as f32;
            gains[w] * (1.0 - frac) + gains[w + 1] * frac
        } else {
            gains[w]
        };
        *s = (*s * g).clamp(-1.0, 1.0);
    }
}

/// Pitch shift preserving duration and formants using FFmpeg's rubberband filter.
pub fn change_pitch(root: &Path, source: &Path, pitch: f32) -> Result<PathBuf, String> {
    if !pitch.is_finite() || !(0.5..=2.0).contains(&pitch) {
        return Err(t("高さは 0.50～2.00 倍で指定してください。").to_string());
    }
    if (pitch - 1.0).abs() < 1e-3 {
        return Ok(source.to_path_buf());
    }
    let ffmpeg = find_ffmpeg(root)
        .ok_or_else(|| t("高さ変更には ffmpeg（rubberband 対応）が必要です。").to_string())?;
    let stem = source.file_stem().and_then(|s| s.to_str()).unwrap_or("audio");
    let dir = source.parent().unwrap_or_else(|| Path::new("."));
    let target = dir.join(format!(
        "{stem}_pitch_{:.2}_{}.wav",
        pitch,
        &crate::store::uid()[..8]
    ));
    let partial = target.with_extension("partial.wav");
    let mut cmd = Command::new(ffmpeg);
    cmd.args(["-hide_banner", "-loglevel", "error", "-nostdin", "-n", "-i"])
        .arg(source)
        .args([
            "-map",
            "0:a:0",
            "-af",
            &format!("rubberband=pitch={pitch:.4}:formant=preserved"),
            "-c:a",
            "pcm_s24le",
        ])
        .arg(&partial);
    hidden(&mut cmd);
    let output = cmd.output().map_err(|e| trf!("ffmpeg を起動できません: {}", e))?;
    if !output.status.success() {
        let _ = fs::remove_file(&partial);
        let err = String::from_utf8_lossy(&output.stderr);
        return Err(trf!("高さの変更に失敗しました: {}", err.trim()));
    }
    fs::rename(&partial, &target).map_err(|e| {
        let _ = fs::remove_file(&partial);
        trf!("高さ変更後のファイルを保存できません: {}", e)
    })?;
    Ok(target)
}

#[cfg(test)]
mod effect_tests {
    use super::*;

    #[test]
    fn pauses_are_adjusted_only_when_changed() {
        let sr = 1000u32;
        let mut samples = Vec::new();
        samples.extend(std::iter::repeat(0.5f32).take(100));
        samples.extend(std::iter::repeat(0.0f32).take(100)); // 100 ms -> short
        samples.extend(std::iter::repeat(0.5f32).take(100));
        samples.extend(std::iter::repeat(0.0f32).take(500)); // 500 ms -> long
        samples.extend(std::iter::repeat(0.5f32).take(100));
        let unchanged = adjust_pauses(&samples, sr, 150.0, 370.0);
        assert_eq!(unchanged, samples);
        let adjusted = adjust_pauses(&samples, sr, 50.0, 300.0);
        assert_eq!(adjusted.len(), 100 + 50 + 100 + 300 + 100);
        assert!((adjusted[0] - 0.5).abs() < 1e-6);
        assert_eq!(adjusted[120], 0.0);
        // silence removal (0 ms)
        let removed = adjust_pauses(&samples, sr, 0.0, 0.0);
        assert_eq!(removed.len(), 300);
    }

    #[test]
    fn intonation_expands_and_flattens_envelope() {
        let sr = 1000u32;
        let mut samples = Vec::new();
        for i in 0..10 {
            let amp = if i % 2 == 0 { 0.5f32 } else { 0.1f32 };
            samples.extend(std::iter::repeat(amp).take(100));
        }
        let original = samples.clone();
        let mut expanded = samples.clone();
        apply_intonation_dynamics(&mut expanded, sr, 1.5);
        let mut flattened = samples.clone();
        apply_intonation_dynamics(&mut flattened, sr, 0.5);
        let peak = |v: &[f32]| v.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let quiet = |v: &[f32]| v.iter().skip(100).take(100).fold(0.0f32, |m, &x| m.max(x.abs()));
        let ratio = |v: &[f32]| peak(v) / quiet(v);
        assert!(ratio(&expanded) > ratio(&original));
        assert!(ratio(&flattened) < ratio(&original));
        let mut same = samples.clone();
        apply_intonation_dynamics(&mut same, sr, 1.0);
        assert_eq!(same, samples);
    }

    #[test]
    fn volume_scales_and_clamps() {
        let mut s = vec![0.5f32, -0.25, 0.8];
        apply_volume(&mut s, 2.0);
        assert_eq!(s[0], 1.0);
        assert_eq!(s[1], -0.5);
        assert_eq!(s[2], 1.0);
    }
}

// ---------------------------------------------------------------------- playback

/// Encode mono f32 samples as a 16-bit stereo PCM WAV (duplicated to L/R).
pub fn wav_bytes_pcm16_stereo(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    let data_len = samples.len() as u32 * 4;
    let mut out = Vec::with_capacity(44 + data_len as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36u32 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&2u16.to_le_bytes()); // stereo
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 4).to_le_bytes());
    out.extend_from_slice(&4u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for &s in samples {
        let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        let b = v.to_le_bytes();
        out.extend_from_slice(&b);
        out.extend_from_slice(&b);
    }
    out
}

#[cfg(windows)]
mod playback {
    use std::ffi::{c_void, OsStr};
    use std::fs;

use crate::i18n::t;
use crate::trf;
    use std::num::NonZero;
    use std::os::windows::ffi::OsStrExt;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc;
    use std::sync::{Arc, Mutex};
    use std::thread::{self, JoinHandle};
    use std::time::Duration;

    enum Active {
        Rodio {
            stop: Arc<AtomicBool>,
            thread: Option<JoinHandle<()>>,
        },
        Mci {
            temp: PathBuf,
        },
    }

    static ACTIVE: Mutex<Option<Active>> = Mutex::new(None);

    #[link(name = "winmm")]
    extern "system" {
        fn mciSendStringW(
            lp_cmd: *const u16,
            lp_ret: *mut u16,
            u_cch: u32,
            hwnd: *mut c_void,
        ) -> u32;
        fn mciGetErrorStringW(code: u32, buf: *mut u16, len: u32) -> i32;
    }

    fn mci_error(code: u32) -> String {
        let mut buf = [0u16; 256];
        let ok = unsafe { mciGetErrorStringW(code, buf.as_mut_ptr(), buf.len() as u32) };
        if ok != 0 {
            String::from_utf16_lossy(&buf)
                .trim_matches('\0')
                .trim()
                .to_string()
        } else {
            format!("MCI error {code}")
        }
    }

    fn send(cmd: &str) -> Result<String, String> {
        let wide: Vec<u16> = OsStr::new(cmd)
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        let mut ret = [0u16; 512];
        let code = unsafe {
            mciSendStringW(
                wide.as_ptr(),
                ret.as_mut_ptr(),
                ret.len() as u32,
                std::ptr::null_mut(),
            )
        };
        if code != 0 {
            return Err(mci_error(code));
        }
        let end = ret.iter().position(|&c| c == 0).unwrap_or(ret.len());
        Ok(String::from_utf16_lossy(&ret[..end]))
    }

    fn mci_stop() {
        let _ = send("stop irplay");
        let _ = send("close irplay");
    }

    pub fn stop() {
        let active = ACTIVE.lock().ok().and_then(|mut g| g.take());
        if let Some(active) = active {
            match active {
                Active::Rodio { stop, thread } => {
                    stop.store(true, Ordering::Relaxed);
                    if let Some(t) = thread {
                        let _ = t.join();
                    }
                }
                Active::Mci { temp } => {
                    mci_stop();
                    let _ = fs::remove_file(temp);
                }
            }
        }
    }

    fn play_mci_fallback(samples: &[f32], sample_rate: u32) -> Result<PathBuf, String> {
        let temp = std::env::temp_dir().join(format!(
            "irodori_preview_{}.wav",
            std::process::id()
        ));
        fs::write(&temp, super::wav_bytes_pcm16_stereo(samples, sample_rate))
            .map_err(|e| trf!("一時 WAV を作成できません: {}", e))?;
        let path_str = temp.to_string_lossy().to_string();
        let open = format!("open \"{path_str}\" type waveaudio alias irplay");
        if let Err(first) = send(&open) {
            let _ = fs::remove_file(&temp);
            return Err(trf!("音声を開けません: {}", first));
        }
        if let Err(e) = send("play irplay") {
            mci_stop();
            let _ = fs::remove_file(&temp);
            return Err(trf!("再生を開始できません: {}", e));
        }
        Ok(temp)
    }

    pub fn play(path: &Path) -> Result<(), String> {
        if !path.is_file() {
            return Err(trf!("音声ファイルが見つかりません: {}", path.display()));
        }
        let (samples, sample_rate) = super::read_wav_mono(path)?;
        if samples.is_empty() {
            return Err(t("音声が空です。").to_string());
        }
        stop();

        // Preferred path: WASAPI (cpal/rodio) with a stereo buffer (mono duplicated to
        // L/R so 5.1 USB devices such as Sound Blaster route to the front speakers).
        let stop_flag = Arc::new(AtomicBool::new(false));
        let stop_thread = stop_flag.clone();
        let (ready_tx, ready_rx) = mpsc::channel::<Result<(), String>>();
        let thread_samples = samples.clone();
        let thread = thread::spawn(move || {
            let mut sink = match rodio::DeviceSinkBuilder::open_default_sink() {
                Ok(s) => s,
                Err(e) => {
                    let _ = ready_tx.send(Err(trf!("音声デバイスを開けません: {}", e)));
                    return;
                }
            };
            sink.log_on_drop(false);
            let channels = match NonZero::new(2u16) {
                Some(v) => v,
                None => {
                    let _ = ready_tx.send(Err(t("チャンネル数が不正です。").to_string()));
                    return;
                }
            };
            let rate = match NonZero::new(sample_rate) {
                Some(v) => v,
                None => {
                    let _ = ready_tx.send(Err(t("サンプルレートが不正です。").to_string()));
                    return;
                }
            };
            let mut stereo = Vec::with_capacity(thread_samples.len() * 2);
            for s in &thread_samples {
                let v = s.clamp(-1.0, 1.0);
                stereo.push(v);
                stereo.push(v);
            }
            let player = rodio::Player::connect_new(sink.mixer());
            player.append(rodio::buffer::SamplesBuffer::new(channels, rate, stereo));
            let _ = ready_tx.send(Ok(()));
            while !stop_thread.load(Ordering::Relaxed) {
                if player.empty() {
                    break;
                }
                thread::sleep(Duration::from_millis(50));
            }
            player.stop();
            drop(player);
            drop(sink);
        });

        match ready_rx.recv_timeout(Duration::from_secs(3)) {
            Ok(Ok(())) => {
                if let Ok(mut g) = ACTIVE.lock() {
                    *g = Some(Active::Rodio {
                        stop: stop_flag,
                        thread: Some(thread),
                    });
                }
                return Ok(());
            }
            Ok(Err(e)) => {
                stop_flag.store(true, Ordering::Relaxed);
                let _ = thread.join();
                // Fall through to the legacy MCI path with a 16-bit stereo WAV.
                let temp = play_mci_fallback(&samples, sample_rate)
                    .map_err(|fallback_err| format!("{e} / {fallback_err}"))?;
                if let Ok(mut g) = ACTIVE.lock() {
                    *g = Some(Active::Mci { temp });
                }
                return Ok(());
            }
            Err(_) => {
                stop_flag.store(true, Ordering::Relaxed);
                let _ = thread.join();
                let temp = play_mci_fallback(&samples, sample_rate)
                    .map_err(|fallback_err| trf!("音声デバイスの初期化がタイムアウトしました / {}", fallback_err))?;
                if let Ok(mut g) = ACTIVE.lock() {
                    *g = Some(Active::Mci { temp });
                }
                return Ok(());
            }
        }
    }
}

#[cfg(not(windows))]
mod playback {
    use std::path::Path;
    pub fn stop() {}
    pub fn play(_path: &Path) -> Result<(), String> {
        Err(t("音声再生は Windows のみ対応しています。").to_string())
    }
}

/// Play a WAV file asynchronously through WASAPI (stereo 16-bit/float via rodio).
/// Falls back to MCI with a 16-bit stereo WAV if WASAPI initialization fails.
pub fn play_audio(path: &Path) -> Result<(), String> {
    playback::play(path)
}

/// Stop the current preview playback.
pub fn stop_playback() {
    playback::stop();
}
