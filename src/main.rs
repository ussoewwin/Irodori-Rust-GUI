#![recursion_limit = "256"]

mod app;
mod audio;
mod engine;
mod features;
mod i18n;
mod longtext;
mod mcp;
mod models;
mod server;
mod speech;
mod store;
mod train;
mod vocal_extract;

use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::{Duration, Instant};

use engine::{device_label, Engine, SynthJob};
use store::{Generation, VoiceEffects};

fn usage() {
    println!(
        concat!("Irodori-Rust v", env!("CARGO_PKG_VERSION"), " — Irodori-TTS v5 native Windows app (speech.cpp)\n\
         \n\
         使い方:\n\
           irodori-rust --mcp                    MCP サーバー（stdio）を起動\n\
           irodori-rust                        GUI を起動（既定）\n\
           irodori-rust devices                利用可能な実行機器を表示\n\
           irodori-rust models                 モデル一覧と取得状況を表示\n\
           irodori-rust pull <model_id>        モデルをダウンロード\n\
           irodori-rust synth --model <id|path.gguf> [--checkpoint <path.gguf>] --text <text> [--out out.wav]\n\
               [--voice-id <id>] [--ref-wav <path>] [--ref-wavs <path>...] [--ref-embed <path>] [--ref-normalize-db <F|none>] [--max-ref-seconds F] [--voice-caption <text>]\n\
               [--extract-voice / --no-extract-voice]  参照音声の人声抽出（BGM除去）を強制/無効化（省略時は動画なら有効）\n\
               [--style-caption <text>] [--continuation-wav <path>] [--original-text <text>]\n\
               [--steps N] [--seed N] [--num-candidates N] [--seconds F] [--max-seconds F] [--duration-scale F] [--chunk-pause F]\n\
               [--split-long-text / --no-split-long-text] [--max-text-len N] [--max-voice-len N] [--max-style-len N]\n\
               [--cfg-guidance-mode independent|alternating] [--cfg-scale-text F] [--cfg-scale-speaker F] [--cfg-scale-voice F] [--cfg-scale-style F] [--cfg-scale-tag F]\n\
               [--cfg-min-t F] [--cfg-max-t F] [--cfg-min-t-voice F] [--cfg-min-t-style F] [--cfg-min-t-tag F]\n\
               [--truncation-factor F] [--rescale-k F] [--rescale-sigma F]\n\
               [--t-schedule-mode linear|sway] [--sway-coeff F] [--speaker-uncond-mode mask|noise]\n\
               [--speaker-kv-scale F] [--speaker-kv-min-t F] [--speaker-kv-max-layers N]\n\
               [--trim-tail / --no-trim-tail] [--tail-window-size N] [--tail-std-threshold F] [--tail-mean-threshold F]\n\
               [--codec-decoder original|w768-48k|w384-48k] [--show-timings / --no-show-timings]\n\
               [--device auto|gpu|cpu|<name>] [--volume F] [--pitch F] [--intonation F] [--short-pause MS] [--long-pause MS] [--joy F] [--anger F] [--sadness F]\n\
               [--format wav|mp3] [--mp3-mode vbr|cbr|abr] [--mp3-bitrate KBPS] [--mp3-vbr-quality 0-9]\n\
               [--mp3-sample-rate Hz(0=元のまま)] [--mp3-channels 1|2] [--mp3-bit-reservoir 0|1] [--mp3-joint-stereo 0|1]\n\
         \n\
         モデル id: irodori-tts-v5:q5_k (既定), irodori-tts-v5:q8_0, irodori-tts-v5-mf:q8_0,\n\
                    irodori-tts-v5-pdd4:q8_0, irodori-tts-v5-pdd2:q8_0")
    );
}

fn fail(message: impl std::fmt::Display) -> ! {
    eprintln!("エラー: {message}");
    std::process::exit(1);
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(|s| s.as_str()) == Some("vocal-extract") {
        let mut root = None;
        let mut i = 1;
        while i + 1 < args.len() {
            if args[i] == "--root" {
                root = Some(PathBuf::from(&args[i + 1]));
                break;
            }
            i += 1;
        }
        let root = root.unwrap_or_else(store::workspace_root);
        std::process::exit(vocal_extract::main_entry(&args[1..], &root));
    }
    let root = store::workspace_root();
    let startup_settings = store::Settings::load(&root);
    i18n::set_lang(i18n::lang_index(&startup_settings.language));
    if let Err(e) = store::ensure_workspace(&root) {
        fail(e);
    }
    if args.iter().any(|a| a == "--mcp") || args.first().map(|s| s.as_str()) == Some("mcp") {
        std::process::exit(mcp::run(root));
    }
    let speech_dir = store::speech_dir(&root);
    match args.first().map(|s| s.as_str()) {
        None => {
            if let Err(e) = app::run_gui(root) {
                fail(e);
            }
        }
        Some("help" | "--help" | "-h") => usage(),
        Some("version" | "--version" | "-V") => println!("irodori-rust {}", env!("CARGO_PKG_VERSION")),
        Some("devices") => {
            let engine = Engine::new(&speech_dir).unwrap_or_else(|e| fail(e));
            println!("speech.cpp {}", engine.library_version);
            if engine.devices.is_empty() {
                println!("(デバイスが見つかりません)");
            }
            for d in &engine.devices {
                println!(
                    "{}\t{}\t{}\t{:.1} GB total / {:.1} GB free",
                    d.name,
                    d.kind,
                    d.description.trim(),
                    d.total_bytes as f64 / 1e9,
                    d.free_bytes as f64 / 1e9
                );
            }
        }
        Some("models") => {
            let (statuses, err) = models::all_statuses(&root);
            if let Some(e) = err {
                eprintln!("警告: {e}");
            }
            for s in &statuses {
                let state = if s.fetched {
                    "取得済み".to_string()
                } else if s.partial_bytes > 0 {
                    format!("途中 {:.1} MB", s.partial_bytes as f64 / 1_048_576.0)
                } else if s.size_bytes > 0 {
                    format!("未取得（{:.1} MB）", s.size_bytes as f64 / 1_048_576.0)
                } else {
                    "未取得".to_string()
                };
                println!("{}\t{}\t{} steps\t{}", s.spec.id, s.spec.name, s.spec.steps, state);
                if !s.path.as_os_str().is_empty() {
                    println!("\t{}", s.path.display());
                }
            }
        }
        Some("pull") => {
            let id = args.get(1).unwrap_or_else(|| fail("pull には model_id が必要です"));
            let resolved_id = models::map_model_alias(id);
            let spec = models::find_model(&resolved_id).unwrap_or_else(|| fail(format!("未知のモデル: {id}")));
            let cancel = Arc::new(AtomicBool::new(false));
            let started = Instant::now();
            let mut last = Instant::now();
            let mut cb = |done: u64, total: u64| {
                if last.elapsed() >= Duration::from_millis(250) || done == total {
                    last = Instant::now();
                    let pct = if total > 0 { done as f64 / total as f64 * 100.0 } else { 0.0 };
                    println!(
                        "  {:.1}%  {:.1} / {:.1} MB  ({:.1} MB/s)",
                        pct,
                        done as f64 / 1_048_576.0,
                        total as f64 / 1_048_576.0,
                        done as f64 / 1_048_576.0 / started.elapsed().as_secs_f64().max(0.01)
                    );
                }
            };
            match models::ensure_model(&root, spec, Some(&mut cb), &cancel) {
                Ok(path) => println!("取得完了: {}", path.display()),
                Err(e) => fail(e),
            }
        }
        Some("synth") => run_synth_cli(&root, &speech_dir, &args[1..]),
        Some("serve") => run_serve(root.clone(), &speech_dir, &args[1..]),
        Some("play") => {
            let path = args.get(1).unwrap_or_else(|| fail("play には音声ファイルのパスが必要です"));
            let path = PathBuf::from(path);
            audio::play_audio(&path).unwrap_or_else(|e| fail(e));
            println!("再生中: {}", path.display());
            let secs = audio::wav_duration_seconds(&path).unwrap_or(2.0).min(10.0);
            std::thread::sleep(std::time::Duration::from_secs_f64(secs + 0.3));
            audio::stop_playback();
            println!("再生終了");
        }
        Some(other) => {
            eprintln!("未知のコマンド: {other}");
            usage();
            std::process::exit(2);
        }
    }
}

fn arg_value(args: &[String], name: &str) -> Option<String> {
    let mut i = 0;
    while i < args.len() {
        if args[i] == name {
            return args.get(i + 1).cloned();
        }
        if let Some(rest) = args[i].strip_prefix(&format!("{name}=")) {
            return Some(rest.to_string());
        }
        i += 1;
    }
    None
}

fn arg_values(args: &[String], name: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if args[i] == name {
            i += 1;
            while i < args.len() && !args[i].starts_with("--") {
                out.push(args[i].clone());
                i += 1;
            }
            continue;
        }
        if let Some(rest) = args[i].strip_prefix(&format!("{name}=")) {
            out.push(rest.to_string());
        }
        i += 1;
    }
    out
}

fn run_synth_cli(root: &std::path::Path, speech_dir: &std::path::Path, args: &[String]) {
    let text = arg_value(args, "--text").unwrap_or_else(|| fail("--text は必須です"));
    let out_path = PathBuf::from(arg_value(args, "--out").unwrap_or_else(|| "output.wav".to_string()));
    let mut generation = Generation::default();
    if let Some(v) = arg_value(args, "--steps") {
        generation.steps = Some(v.parse().unwrap_or_else(|_| fail("--steps が不正です")));
    }
    if let Some(v) = arg_value(args, "--seed") {
        generation.seed = Some(v.parse().unwrap_or_else(|_| fail("--seed が不正です")));
    }
    if let Some(v) = arg_value(args, "--num-candidates") {
        generation.num_candidates = v.parse().unwrap_or_else(|_| fail("--num-candidates が不正です"));
    }
    if let Some(v) = arg_value(args, "--seconds") {
        generation.seconds = Some(v.parse().unwrap_or_else(|_| fail("--seconds が不正です")));
    }
    if let Some(v) = arg_value(args, "--max-seconds") {
        generation.max_seconds = Some(v.parse().unwrap_or_else(|_| fail("--max-seconds が不正です")));
    }
    if args.iter().any(|a| a == "--no-split-long-text") {
        generation.split_long_text = false;
    } else if args.iter().any(|a| a == "--split-long-text") {
        generation.split_long_text = true;
    }
    if let Some(v) = arg_value(args, "--max-ref-seconds") {
        generation.max_ref_seconds = Some(v.parse().unwrap_or_else(|_| fail("--max-ref-seconds が不正です")));
    }
    if let Some(v) = arg_value(args, "--max-text-len") {
        generation.max_text_len = Some(v.parse().unwrap_or_else(|_| fail("--max-text-len が不正です")));
    }
    if let Some(v) = arg_value(args, "--max-voice-len") {
        generation.max_voice_len = Some(v.parse().unwrap_or_else(|_| fail("--max-voice-len が不正です")));
    }
    if let Some(v) = arg_value(args, "--max-style-len") {
        generation.max_style_len = Some(v.parse().unwrap_or_else(|_| fail("--max-style-len が不正です")));
    }
    if let Some(v) = arg_value(args, "--duration-scale") {
        generation.duration_scale = v.parse().unwrap_or_else(|_| fail("--duration-scale が不正です"));
    }
    if let Some(v) = arg_value(args, "--cfg-guidance-mode") {
        generation.cfg_guidance_mode = v;
    }
    for (flag, target) in [
        ("--cfg-scale-text", &mut generation.cfg_scale_text),
        ("--cfg-scale-speaker", &mut generation.cfg_scale_speaker),
        ("--cfg-scale-voice", &mut generation.cfg_scale_voice),
        ("--cfg-scale-style", &mut generation.cfg_scale_style),
        ("--cfg-scale-tag", &mut generation.cfg_scale_tag),
        ("--cfg-min-t", &mut generation.cfg_min_t),
        ("--cfg-max-t", &mut generation.cfg_max_t),
        ("--cfg-min-t-voice", &mut generation.cfg_min_t_voice),
        ("--cfg-min-t-style", &mut generation.cfg_min_t_style),
        ("--cfg-min-t-tag", &mut generation.cfg_min_t_tag),
    ] {
        if let Some(v) = arg_value(args, flag) {
            *target = v.parse().unwrap_or_else(|_| fail(format!("{flag} が不正です")));
        }
    }
    if let Some(v) = arg_value(args, "--truncation-factor") {
        generation.truncation_factor = Some(v.parse().unwrap_or_else(|_| fail("--truncation-factor が不正です")));
    }
    if let Some(v) = arg_value(args, "--rescale-k") {
        generation.rescale_k = Some(v.parse().unwrap_or_else(|_| fail("--rescale-k が不正です")));
    }
    if let Some(v) = arg_value(args, "--rescale-sigma") {
        generation.rescale_sigma = Some(v.parse().unwrap_or_else(|_| fail("--rescale-sigma が不正です")));
    }
    if let Some(v) = arg_value(args, "--t-schedule-mode") {
        generation.t_schedule_mode = v;
    }
    if let Some(v) = arg_value(args, "--sway-coeff") {
        generation.sway_coeff = v.parse().unwrap_or_else(|_| fail("--sway-coeff が不正です"));
    }
    if let Some(v) = arg_value(args, "--speaker-uncond-mode") {
        generation.speaker_uncond_mode = v;
    }
    if let Some(v) = arg_value(args, "--speaker-kv-scale") {
        generation.speaker_kv_scale = Some(v.parse().unwrap_or_else(|_| fail("--speaker-kv-scale が不正です")));
    }
    if let Some(v) = arg_value(args, "--speaker-kv-min-t") {
        generation.speaker_kv_min_t = Some(v.parse().unwrap_or_else(|_| fail("--speaker-kv-min-t が不正です")));
    }
    if let Some(v) = arg_value(args, "--speaker-kv-max-layers") {
        generation.speaker_kv_max_layers = Some(v.parse().unwrap_or_else(|_| fail("--speaker-kv-max-layers が不正です")));
    }
    if args.iter().any(|a| a == "--no-trim-tail") {
        generation.trim_tail = false;
    } else if args.iter().any(|a| a == "--trim-tail") {
        generation.trim_tail = true;
    }
    if let Some(v) = arg_value(args, "--tail-window-size") {
        generation.tail_window_size = v.parse().unwrap_or_else(|_| fail("--tail-window-size が不正です"));
    }
    if let Some(v) = arg_value(args, "--tail-std-threshold") {
        generation.tail_std_threshold = v.parse().unwrap_or_else(|_| fail("--tail-std-threshold が不正です"));
    }
    if let Some(v) = arg_value(args, "--tail-mean-threshold") {
        generation.tail_mean_threshold = v.parse().unwrap_or_else(|_| fail("--tail-mean-threshold が不正です"));
    }
    if let Err(e) = generation.validate() {
        fail(e);
    }
    let mut effects = VoiceEffects::default();
    for (flag, field) in [
        ("--volume", &mut effects.volume),
        ("--pitch", &mut effects.pitch),
        ("--intonation", &mut effects.intonation),
        ("--short-pause", &mut effects.short_pause_ms),
        ("--long-pause", &mut effects.long_pause_ms),
        ("--joy", &mut effects.joy),
        ("--anger", &mut effects.anger),
        ("--sadness", &mut effects.sadness),
    ] {
        if let Some(v) = arg_value(args, flag) {
            *field = v.parse().unwrap_or_else(|_| fail(format!("{flag} が不正です")));
        }
    }
    if let Err(e) = effects.validate() {
        fail(e);
    }

    let settings = store::Settings::load(root);
    let chunk_pause_seconds = match arg_value(args, "--chunk-pause") {
        Some(v) => v.parse::<f32>().unwrap_or_else(|_| fail("--chunk-pause が不正です")).clamp(0.0, 2.0),
        None => settings.chunk_pause_seconds,
    };
    let (ref_normalize_db, ref_keep_loudness) = match arg_value(args, "--ref-normalize-db") {
        Some(v) => {
            let low = v.trim().to_ascii_lowercase();
            if matches!(low.as_str(), "none" | "null" | "off" | "disable" | "disabled") {
                (None, true)
            } else {
                let db = v.parse::<f64>().unwrap_or_else(|_| fail("--ref-normalize-db が不正です"));
                (Some(db), false)
            }
        }
        None => (None, false),
    };

    let voices = store::load_voices(root);
    let voice_id = arg_value(args, "--voice-id");
    let checkpoint = arg_value(args, "--checkpoint");
    let mut model_id = checkpoint
        .clone()
        .or_else(|| arg_value(args, "--model"))
        .unwrap_or_else(|| models::DEFAULT_MODEL_ID.to_string());
    let mut ref_wav = arg_value(args, "--ref-wav").map(PathBuf::from);
    let ref_wavs: Vec<PathBuf> = arg_values(args, "--ref-wavs").into_iter().map(PathBuf::from).collect();
    let ref_embed = arg_value(args, "--ref-embed").map(PathBuf::from);
    let mut style_caption = arg_value(args, "--style-caption").unwrap_or_default();
    if let Some(id) = &voice_id {
        let voice = voices
            .iter()
            .find(|v| v.id == *id)
            .unwrap_or_else(|| fail(format!("話者 id が見つかりません: {id}")));
        if checkpoint.is_none() && arg_value(args, "--model").is_none() {
            model_id = voice.model.clone();
        }
        ref_wav = Some(root.join(&voice.audio));
        if style_caption.trim().is_empty() {
            style_caption = voice.style().to_string();
        }
    }
    model_id = models::map_model_alias(&model_id);
    let spec = models::resolve_model(root, &model_id).unwrap_or_else(|| fail(format!("未知のモデル: {model_id}")));
    let codec_decoder = arg_value(args, "--codec-decoder").unwrap_or_else(|| settings.codec_decoder.clone());
    if !matches!(codec_decoder.as_str(), "original" | "w768-48k" | "w384-48k") {
        fail(format!("--codec-decoder が不正です: {codec_decoder}"));
    }
    let show_timings = !args.iter().any(|a| a == "--no-show-timings");
    let device = arg_value(args, "--device").unwrap_or_else(|| "auto".to_string());
    let voice_caption = arg_value(args, "--voice-caption").unwrap_or_default();
    let has_any_ref = ref_wav.is_some() || !ref_wavs.is_empty() || ref_embed.is_some();
    if has_any_ref && !voice_caption.trim().is_empty() {
        fail("お手本音声と声の説明（Voice Caption）は同時に指定できません。");
    }
    if !voice_caption.trim().is_empty() && !spec.supports_voice_design {
        fail("公式高速版（v5-MF）は Voice Caption に対応していません。");
    }
    let fx_instruction = effects.instruction_suffix();
    if !fx_instruction.is_empty() {
        if !style_caption.trim().is_empty() {
            style_caption.push('。');
        }
        style_caption.push_str(&fx_instruction);
    }

    let mut engine = Engine::new(speech_dir).unwrap_or_else(|e| fail(e));
    let resolved = engine::resolve_device(&device, &engine.devices);
    println!("モデル: {} / 実行機器: {}", spec.name, device_label(&resolved, &engine.devices));
    let extract_ref_voice = crate::vocal_extract::extract_voice_arg_present(args, "--extract-voice")
        .unwrap_or_else(|| ref_wav.as_deref().map(crate::vocal_extract::default_extract_for_source).unwrap_or(false));
    let continuation_wav = arg_value(args, "--continuation-wav").map(PathBuf::from);
    let original_text = arg_value(args, "--original-text");
    let num_candidates = generation.num_candidates.clamp(1, 32) as usize;

    let explicit_format = arg_value(args, "--format").map(|v| v.trim().to_ascii_lowercase());
    if let Some(f) = &explicit_format {
        if !matches!(f.as_str(), "wav" | "mp3") {
            fail(format!("--format は wav または mp3 を指定してください: {f}"));
        }
    }
    let ext_mp3 = out_path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("mp3"))
        .unwrap_or(false);
    let format = if let Some(f) = explicit_format {
        f
    } else if out_path.extension().is_some() {
        if ext_mp3 { "mp3".to_string() } else { "wav".to_string() }
    } else {
        settings.output_format.clone()
    };
    let mut first_seed: i64 = -1;

    for cand in 0..num_candidates {
        let seed = if cand == 0 {
            generation.seed
        } else {
            let base = generation.seed.or_else(|| (first_seed >= 0).then_some(first_seed));
            base.map(|s| (s.saturating_add((cand as i64) * 100_000)).rem_euclid(store::MAX_SEED + 1))
        };
        let job = SynthJob {
            text: text.clone(),
            model_id: model_id.clone(),
            device: device.clone(),
            voice_caption: voice_caption.clone(),
            style_caption: style_caption.clone(),
            extract_ref_voice,
            reference_wav: ref_wav.clone(),
            reference_wavs: ref_wavs.clone(),
            ref_embed: ref_embed.clone(),
            ref_normalize_db,
            ref_keep_loudness,
            max_ref_seconds: generation.max_ref_seconds,
            continuation_wav: continuation_wav.clone(),
            original_text: original_text.clone(),
            generation: generation.clone(),
            codec_decoder: codec_decoder.clone(),
            seed,
            max_seconds: generation.max_seconds.unwrap_or(spec.max_seconds),
            chunk_pause_seconds,
        };
        let cancel = Arc::new(AtomicBool::new(false));
        let (result, chunk_count) = match longtext::synthesize_auto_joined(&mut engine, root, &job.text, &job, None, "", 0.0, 1.0, cancel) {
            Ok(v) => v,
            Err(e) => fail(e),
        };
        if cand == 0 {
            first_seed = result.seed;
        }
        if chunk_count > 1 && cand == 0 {
            println!("長文をモデル上限に合わせて {} チャンクに分割し、順番に生成して結合しました。", chunk_count);
        }
        let mut timings = result.timings;
        let pp_started = Instant::now();
        let mut samples = result.audio;
        let sr = result.sample_rate;
        if effects.pause_adjust_active() {
            samples = audio::adjust_pauses(
                &samples,
                sr,
                effects.short_pause_ms,
                effects.long_pause_ms,
            );
        }
        if (effects.intonation - 1.0).abs() > 0.02 {
            audio::apply_intonation_dynamics(&mut samples, sr, effects.intonation);
        }
        if (effects.volume - 1.0).abs() > 1e-4 {
            audio::apply_volume(&mut samples, effects.volume);
        }
        if (effects.pitch - 1.0).abs() > 1e-3 {
            let tmp = root.join("temp").join(format!("cli_pitch_{}.wav", &store::uid()[..12]));
            if let Err(e) = audio::write_wav_pcm24(&tmp, &samples, sr) {
                fail(e);
            }
            let shifted = match audio::change_pitch(root, &tmp, effects.pitch) {
                Ok(p) => p,
                Err(e) => {
                    let _ = std::fs::remove_file(&tmp);
                    fail(e);
                }
            };
            let shifted_samples = match audio::read_wav_mono(&shifted) {
                Ok(v) => v.0,
                Err(e) => {
                    let _ = std::fs::remove_file(&tmp);
                    let _ = std::fs::remove_file(&shifted);
                    fail(e);
                }
            };
            samples = shifted_samples;
            let _ = std::fs::remove_file(&tmp);
            if shifted != tmp {
                let _ = std::fs::remove_file(&shifted);
            }
        }
        let target_path = if num_candidates == 1 {
            out_path.clone()
        } else {
            let stem = out_path.file_stem().and_then(|s| s.to_str()).unwrap_or("output");
            let ext = if format == "mp3" { "mp3" } else { "wav" };
            out_path.with_file_name(format!("{stem}_{:03}.{ext}", cand + 1))
        };
        if format == "mp3" {
            let mut mp3_opts = audio::Mp3Options::from_settings(&settings);
            if let Some(v) = arg_value(args, "--mp3-mode") {
                mp3_opts.mode = v.trim().to_ascii_lowercase();
            }
            if let Some(v) = arg_value(args, "--mp3-bitrate") {
                mp3_opts.bitrate_kbps = v.parse().unwrap_or_else(|_| fail("--mp3-bitrate の値が不正です。"));
            }
            if let Some(v) = arg_value(args, "--mp3-vbr-quality") {
                mp3_opts.vbr_quality = v.parse().unwrap_or_else(|_| fail("--mp3-vbr-quality (0〜9) の値が不正です。"));
            }
            if let Some(v) = arg_value(args, "--mp3-sample-rate") {
                mp3_opts.sample_rate = v.parse().unwrap_or_else(|_| fail("--mp3-sample-rate (0 または Hz) の値が不正です。"));
            }
            if let Some(v) = arg_value(args, "--mp3-channels") {
                mp3_opts.channels = v.parse().unwrap_or_else(|_| fail("--mp3-channels (1 または 2) の値が不正です。"));
            }
            if let Some(v) = arg_value(args, "--mp3-bit-reservoir") {
                mp3_opts.bit_reservoir = matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes");
            }
            if let Some(v) = arg_value(args, "--mp3-joint-stereo") {
                mp3_opts.joint_stereo = matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes");
            }
            let mp3_path = if target_path.extension().and_then(|e| e.to_str()).map(|e| e.eq_ignore_ascii_case("mp3")).unwrap_or(false) {
                target_path
            } else {
                target_path.with_extension("mp3")
            };
            let info = audio::write_mp3_pcm(root, &mp3_path, &samples, sr, &mp3_opts).unwrap_or_else(|e| fail(e));
            println!(
                "Saved: {} (mp3, mode={}, bitrate={} kbps, vbr_quality={}, sample_rate={} Hz, channels={}, seed={}, device={})",
                info.path.display(),
                mp3_opts.mode,
                mp3_opts.bitrate_kbps,
                mp3_opts.vbr_quality,
                info.sample_rate,
                info.channels,
                result.seed,
                result.device
            );
        } else {
            if let Err(e) = audio::write_wav_pcm24(&target_path, &samples, sr) {
                fail(e);
            }
            println!(
                "Saved: {} (seed={}, device={}, sample_rate={} Hz)",
                target_path.display(),
                result.seed,
                result.device,
                sr
            );
        }
        if show_timings {
            timings.push(store::StageTiming {
                stage: "post_process".to_string(),
                ms: pp_started.elapsed().as_secs_f64() * 1000.0,
            });
            let formatted: Vec<String> = timings
                .iter()
                .map(|t| format!("{}={:.1}ms", t.stage, t.ms))
                .collect();
            println!("[timings] {}", formatted.join(", "));
        }
    }
}


fn run_serve(root: PathBuf, speech_dir: &std::path::Path, args: &[String]) {
    let host = arg_value(args, "--host").unwrap_or_else(|| "127.0.0.1".to_string());
    let port: u16 = arg_value(args, "--port")
        .unwrap_or_else(|| "9880".to_string())
        .parse()
        .unwrap_or_else(|_| fail("--port が不正です"));
    let engine = Engine::new(speech_dir).unwrap_or_else(|e| fail(e));
    let engine = Arc::new(std::sync::Mutex::new(engine));
    match server::start_server(root, engine, &host, port) {
        Ok((addr, cancel, token)) => {
            println!("Irodori-Rust local HTTP API: http://{addr}");
            println!("  Auth token: {token}");
            println!("  Send header: Authorization: Bearer {token}  (or X-Irodori-Token: {token})");
            println!("  GET  /healthz  /devices  /v1/models  /v1/voices");
            println!("  POST /v1/irodori/synthesize  /v1/audio/speech  (stream=true で句単位ストリーミング)");
            println!("Ctrl+C で終了します。");
            while !cancel.load(std::sync::atomic::Ordering::Relaxed) {
                std::thread::sleep(std::time::Duration::from_secs(1));
            }
        }
        Err(e) => fail(e),
    }
}
