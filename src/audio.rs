//! WAV I/O (PCM 24-bit output) and FFmpeg-based helpers.

use std::fs;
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
        fs::create_dir_all(parent).map_err(|e| format!("フォルダを作成できません {}: {e}", parent.display()))?;
    }
    fs::write(path, wav_bytes_pcm24(samples, sample_rate))
        .map_err(|e| format!("WAV を書き込めません {}: {e}", path.display()))
}

/// Read a WAV as mono f32 (channels are averaged) and its sample rate.
pub fn read_wav_mono(path: &Path) -> Result<(Vec<f32>, u32), String> {
    let mut reader = hound::WavReader::open(path)
        .map_err(|e| format!("WAV を読み込めません {}: {e}", path.display()))?;
    let spec = reader.spec();
    let channels = spec.channels.max(1) as usize;
    let bits = spec.bits_per_sample;
    let mut mono: Vec<f32> = Vec::new();
    match spec.sample_format {
        hound::SampleFormat::Float => {
            let mut acc = 0.0f32;
            let mut n = 0usize;
            for (i, s) in reader.samples::<f32>().enumerate() {
                let v = s.map_err(|e| format!("WAV 読み込みエラー: {e}"))?;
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
                let v = s.map_err(|e| format!("WAV 読み込みエラー: {e}"))? as f32 / scale;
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
        .map_err(|e| format!("WAV を開けません {}: {e}", path.display()))?;
    let spec = reader.spec();
    let frames = reader.len() as f64 / spec.channels.max(1) as f64;
    Ok(frames / spec.sample_rate.max(1) as f64)
}

/// Decode any FFmpeg-readable audio file to mono 48 kHz WAV (used for uploads / references).
pub fn normalize_to_wav(root: &Path, source: &Path, dest: &Path) -> Result<(), String> {
    if !source.is_file() {
        return Err(format!("音声ファイルが見つかりません: {}", source.display()));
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
        "ffmpeg が見つかりません。WAV 以外の音声を読み込むには ffmpeg が必要です。".to_string()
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
    let output = cmd.output().map_err(|e| format!("ffmpeg を起動できません: {e}"))?;
    if !output.status.success() {
        let err = String::from_utf8_lossy(&output.stderr);
        return Err(format!("音声を変換できません: {}", err.trim()));
    }
    Ok(())
}

/// Pitch-preserving tempo change through FFmpeg `atempo`.
pub fn change_speed(root: &Path, source: &Path, speed: f32) -> Result<PathBuf, String> {
    if !speed.is_finite() || !(0.75..=1.5).contains(&speed) {
        return Err("話速は 0.75～1.50 倍で指定してください。".to_string());
    }
    if (speed - 1.0).abs() < 1e-6 {
        return Ok(source.to_path_buf());
    }
    let ffmpeg = find_ffmpeg(root)
        .ok_or_else(|| "話速変更には ffmpeg が必要です（PATH または runtime/ffmpeg/bin）。".to_string())?;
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
    let output = cmd.output().map_err(|e| format!("ffmpeg を起動できません: {e}"))?;
    if !output.status.success() {
        let _ = fs::remove_file(&partial);
        let err = String::from_utf8_lossy(&output.stderr);
        return Err(format!("話速の変更に失敗しました: {}", err.trim()));
    }
    fs::rename(&partial, &target).map_err(|e| {
        let _ = fs::remove_file(&partial);
        format!("話速変更後のファイルを保存できません: {e}")
    })?;
    Ok(target)
}

/// Append trailing silence (0..=10 s) to a generated WAV.
pub fn add_silence(source: &Path, seconds: f32) -> Result<PathBuf, String> {
    if !seconds.is_finite() || !(0.0..=10.0).contains(&seconds) {
        return Err("終了無音は 0～10 秒で指定してください。".to_string());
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
            .map_err(|e| format!("一時 WAV を作成できません: {e}"))?;
        let path_str = temp.to_string_lossy().to_string();
        let open = format!("open \"{path_str}\" type waveaudio alias irplay");
        if let Err(first) = send(&open) {
            let _ = fs::remove_file(&temp);
            return Err(format!("音声を開けません: {first}"));
        }
        if let Err(e) = send("play irplay") {
            mci_stop();
            let _ = fs::remove_file(&temp);
            return Err(format!("再生を開始できません: {e}"));
        }
        Ok(temp)
    }

    pub fn play(path: &Path) -> Result<(), String> {
        if !path.is_file() {
            return Err(format!("音声ファイルが見つかりません: {}", path.display()));
        }
        let (samples, sample_rate) = super::read_wav_mono(path)?;
        if samples.is_empty() {
            return Err("音声が空です。".to_string());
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
                    let _ = ready_tx.send(Err(format!("音声デバイスを開けません: {e}")));
                    return;
                }
            };
            sink.log_on_drop(false);
            let channels = match NonZero::new(2u16) {
                Some(v) => v,
                None => {
                    let _ = ready_tx.send(Err("チャンネル数が不正です。".to_string()));
                    return;
                }
            };
            let rate = match NonZero::new(sample_rate) {
                Some(v) => v,
                None => {
                    let _ = ready_tx.send(Err("サンプルレートが不正です。".to_string()));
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
                    .map_err(|fallback_err| format!("音声デバイスの初期化がタイムアウトしました / {fallback_err}"))?;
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
        Err("音声再生は Windows のみ対応しています。".to_string())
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
