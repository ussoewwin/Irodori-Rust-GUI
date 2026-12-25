mod dit;
mod duration;
mod gguf_loader;
mod gguf_merge;
mod lora;
mod lora_job;
mod optimizer;
mod pyrandom;
mod modernbert;
mod speaker_enc;
mod tokenizer;

use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use candle_core::{Device, Result, Tensor, Var};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use serde::Deserialize;

use crate::dit::{
    interleaved_rope_cos_sin, load_speaker_safetensors, save_speaker_safetensors, FrozenDit,
    SingleVarAdamW,
};
use crate::gguf_loader::{load_voice_latent_f32, GgufModel};
use crate::modernbert::ModernBertTextEncoder;
use crate::speaker_enc::SpeakerEncoder;
use crate::tokenizer::IrodoriTokenizer;

const MAX_CLIP_FRAMES: usize = 750;
const WARM_START_WINDOW_FRAMES: usize = 1500;
const PROBE_MAX_CLIPS: usize = 16;
const PROBE_TS: [f32; 3] = [0.25, 0.5, 0.75];

#[derive(Debug, Deserialize)]
struct TrainClipJob {
    text: String,
    latent_gguf: String,
    #[serde(default)]
    voice_captions: Vec<String>,
    #[serde(default)]
    style_captions: Vec<String>,
    /// Original row index in the source dataset (used for the official item seed).
    #[serde(default)]
    sample_index: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct TrainJob {
    model_gguf: String,
    output_safetensors: String,
    #[serde(default)]
    init_embed: Option<String>,
    #[serde(default = "default_tokens")]
    tokens: usize,
    #[serde(default = "default_steps")]
    steps: usize,
    #[serde(default = "default_lr")]
    lr: f64,
    #[serde(default = "default_batch")]
    batch_size: usize,
    #[serde(default)]
    seed: u64,
    #[serde(default)]
    stop_file: Option<String>,
    #[serde(default)]
    random_init: bool,
    #[serde(default)]
    debug_clip0: bool,
    // ---- LoRA fine-tuning mode ----
    #[serde(default)]
    mode: String,
    #[serde(default)]
    output_gguf: Option<String>,
    #[serde(default)]
    adapter_dir: Option<String>,
    #[serde(default)]
    lora_preset: Option<String>,
    #[serde(default = "default_lora_r")]
    lora_r: usize,
    #[serde(default = "default_lora_alpha")]
    lora_alpha: f64,
    #[serde(default = "default_grad_accum")]
    grad_accum: usize,
    #[serde(default)]
    warmup_steps: usize,
    #[serde(default)]
    stable_steps: usize,
    #[serde(default = "default_min_lr_scale")]
    min_lr_scale: f64,
    #[serde(default = "default_wd")]
    weight_decay: f64,
    #[serde(default = "default_true")]
    train_duration: bool,
    #[serde(default = "default_dur_weight")]
    duration_loss_weight: f64,
    #[serde(default = "default_dur_delta")]
    duration_huber_delta: f64,
    #[serde(default = "default_drop")]
    text_condition_dropout: f64,
    #[serde(default = "default_drop")]
    tag_dropout: f64,
    #[serde(default = "default_drop")]
    speaker_condition_dropout: f64,
    #[serde(default = "default_drop")]
    #[allow(dead_code)]
    voice_condition_dropout: f64,
    #[serde(default = "default_drop")]
    style_condition_dropout: f64,
    #[serde(default = "default_style_tagged")]
    style_condition_dropout_tagged: f64,
    #[serde(default = "default_drop")]
    duration_speaker_dropout: f64,
    #[serde(default = "default_drop")]
    duration_voice_dropout: f64,
    #[serde(default = "default_drop")]
    duration_style_dropout: f64,
    #[serde(default = "default_valid_ratio")]
    valid_ratio: f64,
    #[serde(default = "default_valid_every")]
    valid_every: usize,
    #[serde(default = "default_max_clip_frames")]
    max_clip_frames: usize,
    #[serde(default = "default_max_prefix_frames")]
    max_prefix_frames: usize,
    #[serde(default = "default_pretrained_lr")]
    pretrained_text_encoder_lr: f64,
    #[serde(default = "default_drop")]
    duration_dropout: f64,
    #[serde(default = "default_lora_dropout")]
    lora_dropout: f64,
    #[serde(default = "default_lora_bias")]
    lora_bias: String,
    #[serde(default = "default_optimizer")]
    optimizer: String,
    #[serde(default = "default_optimizer")]
    pretrained_text_encoder_optimizer: String,
    #[serde(default = "default_muon_momentum")]
    muon_momentum: f64,
    #[serde(default = "default_true")]
    muon_nesterov: bool,
    #[serde(default = "default_muon_ns_steps")]
    muon_ns_steps: usize,
    #[serde(default = "default_muon_adjust_lr_fn")]
    muon_adjust_lr_fn: Option<String>,
    #[serde(default = "default_save_every")]
    save_every: usize,
    #[serde(default = "default_checkpoint_best_n")]
    checkpoint_best_n: usize,
    #[serde(default)]
    checkpoint_dir: Option<String>,
    #[serde(default = "default_length_repeat")]
    length_repeat: Vec<[usize; 2]>,
    #[serde(default = "default_voice_prob_ref")]
    voice_probability_with_reference: f64,
    #[serde(default)]
    gradient_checkpointing: bool,
    #[serde(default)]
    resume: Option<String>,
    #[serde(default = "default_length_bucket_window")]
    length_bucket_window_batches: usize,
    #[serde(default = "default_true")]
    length_bucket_enabled: bool,
    #[serde(default = "default_full_prob")]
    full_probability: f64,
    #[serde(default = "default_start_prob")]
    start_probability: f64,
    #[serde(default = "default_target_max")]
    target_max_probability: f64,
    #[serde(default = "default_prefix_max")]
    prefix_max_probability: f64,
    #[serde(default = "default_ref_min")]
    ref_min_frames: usize,
    #[serde(default = "default_ref_max")]
    ref_max_frames: usize,
    #[serde(default)]
    #[allow(dead_code)]
    style_caption: Option<String>,
    clips: Vec<TrainClipJob>,
}

fn default_lora_r() -> usize { 16 }
fn default_lora_alpha() -> f64 { 32.0 }
fn default_grad_accum() -> usize { 1 }
fn default_min_lr_scale() -> f64 { 0.01 }
fn default_wd() -> f64 { 0.01 }
fn default_true() -> bool { true }
fn default_dur_weight() -> f64 { 1.0 }
fn default_dur_delta() -> f64 { 0.1 }
fn default_drop() -> f64 { 0.1 }
fn default_style_tagged() -> f64 { 0.3 }
fn default_valid_ratio() -> f64 { 0.01 }
fn default_valid_every() -> usize { 100 }
fn default_max_clip_frames() -> usize { 1500 }
fn default_max_prefix_frames() -> usize { 1500 }
fn default_pretrained_lr() -> f64 { 1e-5 }
fn default_lora_dropout() -> f64 { 0.0 }
fn default_lora_bias() -> String { "none".to_string() }
fn default_optimizer() -> String { "adamw".to_string() }
fn default_muon_momentum() -> f64 { 0.95 }
fn default_muon_adjust_lr_fn() -> Option<String> { Some("match_rms_adamw".to_string()) }
fn default_muon_ns_steps() -> usize { 5 }
fn default_save_every() -> usize { 1000 }
fn default_checkpoint_best_n() -> usize { 5 }
fn default_length_repeat() -> Vec<[usize; 2]> { vec![[750, 4]] }
fn default_voice_prob_ref() -> f64 { 0.25 }
fn default_length_bucket_window() -> usize { 64 }
fn default_full_prob() -> f64 { 0.9 }
fn default_start_prob() -> f64 { 0.1 }
fn default_target_max() -> f64 { 0.5 }
fn default_prefix_max() -> f64 { 0.5 }
fn default_ref_min() -> usize { 25 }
fn default_ref_max() -> usize { 3000 }

fn default_tokens() -> usize {
    16
}
fn default_steps() -> usize {
    600
}
fn default_lr() -> f64 {
    0.005
}
fn default_batch() -> usize {
    8
}

fn erfinv(x: f64) -> f64 {
    let x = x.clamp(-0.999_999, 0.999_999);
    let a = 0.147_f64;
    let ln1mx2 = (1.0 - x * x).ln();
    let t1 = 2.0 / (std::f64::consts::PI * a) + ln1mx2 * 0.5;
    let t2 = ln1mx2 / a;
    let mut y = x.signum() * ((t1 * t1 - t2).sqrt() - t1).sqrt();
    for _ in 0..2 {
        let e = erf_approx(y) - x;
        let deriv = 2.0 / std::f64::consts::PI.sqrt() * (-y * y).exp();
        y -= e / deriv;
    }
    y
}

fn erf_approx(x: f64) -> f64 {
    let sign = x.signum();
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = t
        * (0.254829592
            + t * (-0.284496736
                + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    sign * (1.0 - poly * (-ax * ax).exp())
}

fn sample_stratified_logit_normal_t(batch_size: usize, rng: &mut StdRng) -> Vec<f32> {
    if batch_size == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(batch_size);
    for i in 0..batch_size {
        let r: f64 = rng.gen();
        let u = ((i as f64) + r) / (batch_size as f64);
        let u = u.clamp(1e-6, 1.0 - 1e-6);
        let z = erfinv(2.0 * u - 1.0) * std::f64::consts::SQRT_2;
        let t = (1.0 / (1.0 + (-z).exp())).clamp(1e-3, 0.999);
        out.push(t as f32);
    }
    out.shuffle(rng);
    out
}

fn sample_normal_vec(len: usize, std_dev: f32, rng: &mut StdRng) -> Vec<f32> {
    let mut out = Vec::with_capacity(len);
    let mut i = 0;
    while i < len {
        let u1: f64 = rng.gen::<f64>().max(1e-12);
        let u2: f64 = rng.gen::<f64>();
        let mag = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        out.push((mag * theta.cos()) as f32 * std_dev);
        i += 1;
        if i < len {
            out.push((mag * theta.sin()) as f32 * std_dev);
            i += 1;
        }
    }
    out
}

fn pairwise_cos_mean(t: &Tensor) -> Result<f32> {
    let cpu = t.to_device(&Device::Cpu)?;
    let (n, d) = cpu.dims2()?;
    if n < 2 {
        return Ok(0.0);
    }
    let vals: Vec<f32> = cpu.flatten_all()?.to_vec1()?;
    let mut norms = vec![0.0_f64; n];
    for r in 0..n {
        let row = &vals[r * d..(r + 1) * d];
        norms[r] = row.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt().max(1e-12);
    }
    let mut sum = 0.0_f64;
    let mut count = 0usize;
    for i in 0..n {
        for j in (i + 1)..n {
            let mut dot = 0.0_f64;
            for c in 0..d {
                dot += (vals[i * d + c] as f64) * (vals[j * d + c] as f64);
            }
            sum += dot / (norms[i] * norms[j]);
            count += 1;
        }
    }
    Ok((sum / count.max(1) as f64) as f32)
}

fn cosine_lr(base_lr: f64, step: usize, total_steps: usize) -> f64 {
    if total_steps <= 1 {
        return base_lr;
    }
    let warmup = ((total_steps as f64) * 0.05).round() as usize;
    let warmup = warmup.clamp(1, 30.min(total_steps));
    if step <= warmup {
        return base_lr * (step as f64) / (warmup as f64);
    }
    let progress = ((step - warmup) as f64) / ((total_steps - warmup).max(1) as f64);
    let progress = progress.clamp(0.0, 1.0);
    let cosine = 0.5 * (1.0 + (std::f64::consts::PI * progress).cos());
    base_lr * (0.1 + 0.9 * cosine)
}

fn emit(line: &str) {
    println!("{line}");
    let _ = io::stdout().flush();
}

struct PrecomputedClip {
    x0_cpu: Tensor,
    text_cpu: Tensor,
    frames: usize,
}

struct ProbeItem {
    x0_cpu: Tensor,
    text_cpu: Tensor,
    noise_cpu: Tensor,
    t_len: usize,
}

fn eval_probe(
    dit: &FrozenDit,
    speaker_var: &Var,
    probes: &[ProbeItem],
    cos_full: &Tensor,
    sin_full: &Tensor,
    device: &Device,
) -> Result<f64> {
    if probes.is_empty() {
        return Ok(0.0);
    }
    let mut sum = 0.0_f64;
    let mut n = 0usize;
    for p in probes {
        let x0 = p.x0_cpu.unsqueeze(0)?.to_device(device)?;
        let text = p.text_cpu.to_device(device)?;
        let noise = p.noise_cpu.unsqueeze(0)?.to_device(device)?;
        let cos_t = cos_full.narrow(1, 0, p.t_len)?;
        let sin_t = sin_full.narrow(1, 0, p.t_len)?;
        for &tv in &PROBE_TS {
            let loss = dit.rf_loss_single(&x0, &text, speaker_var, tv, &noise, &cos_t, &sin_t)?;
            sum += loss.to_scalar::<f32>()? as f64;
            n += 1;
        }
    }
    Ok(sum / n.max(1) as f64)
}

fn run_job(job_path: &Path) -> Result<()> {
    let raw = fs::read_to_string(job_path)
        .map_err(|e| candle_core::Error::Msg(format!("Cannot read job file: {e}")))?;
    let job: TrainJob = serde_json::from_str(&raw)
        .map_err(|e| candle_core::Error::Msg(format!("Invalid job JSON: {e}")))?;
    if job.clips.is_empty() {
        return Err(candle_core::Error::Msg("No training clips in job".to_string()));
    }
    if job.mode.eq_ignore_ascii_case("lora") {
        return crate::lora_job::run_lora_job(&job);
    }

    let force_cpu = std::env::var("IRODORI_TRAIN_CPU")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let device = if force_cpu {
        Device::Cpu
    } else {
        Device::cuda_if_available(0).unwrap_or(Device::Cpu)
    };
    let dev_name = if device.is_cuda() { "CUDA" } else { "CPU" };
    emit(&format!("train-device:{dev_name}"));

    emit("train-stage:Opening base model GGUF...");
    let model_path = PathBuf::from(&job.model_gguf);
    let mut gguf = GgufModel::open(&model_path)?;
    gguf.validate_rf_v5()?;
    let latent_dim = gguf.meta_u32("irodori-tts.latent_dim")? as usize;
    let speaker_dim = gguf.meta_u32("irodori-tts.speaker.dim")? as usize;

    emit("train-stage:Loading tokenizer & ModernBERT text encoder...");
    let tok = IrodoriTokenizer::from_gguf(&gguf)?;
    let text_enc = ModernBertTextEncoder::load(&mut gguf, &device)?;

    let mut dataset: Vec<PrecomputedClip> = Vec::with_capacity(job.clips.len());
    for (idx, clip) in job.clips.iter().enumerate() {
        let ids = tok.encode(&clip.text, 1024);
        if ids.is_empty() {
            continue;
        }
        let text_cpu = text_enc.encode_ids(&ids)?;
        let x0_cpu = load_voice_latent_f32(Path::new(&clip.latent_gguf), latent_dim)?;
        let frames = x0_cpu.dim(0)?;
        if frames < 5 {
            continue;
        }
        dataset.push(PrecomputedClip {
            x0_cpu,
            text_cpu,
            frames,
        });
        if (idx + 1) % 10 == 0 || idx + 1 == job.clips.len() {
            emit(&format!(
                "train-stage:Precomputed text & latents ({}/{})",
                idx + 1,
                job.clips.len()
            ));
        }
    }
    if dataset.is_empty() {
        return Err(candle_core::Error::Msg(
            "No valid training clips remained after encoding".to_string(),
        ));
    }
    drop(text_enc);

    let tokens = job.tokens.clamp(1, 128);
    let mut rng = StdRng::seed_from_u64(job.seed);

    let user_init = job
        .init_embed
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty() && Path::new(s).is_file())
        .map(PathBuf::from);

    let init_tensor = if let Some(ref p) = user_init {
        emit(&format!("train-stage:Loading initial embedding from {}", p.display()));
        load_speaker_safetensors(p, tokens, speaker_dim, &device)?
    } else if job.random_init || job.debug_clip0 {
        let v = sample_normal_vec(tokens * speaker_dim, 0.02, &mut rng);
        Tensor::from_vec(v, (tokens, speaker_dim), &device)?
    } else {
        emit("train-stage:Warm-starting embedding from pretrained speaker encoder...");
        let spk_enc = SpeakerEncoder::load(&mut gguf, "speaker", &device)?;
        let latents: Vec<Tensor> = dataset.iter().map(|c| c.x0_cpu.clone()).collect();
        let warm_cpu = spk_enc.build_warm_start(&latents, tokens, WARM_START_WINDOW_FRAMES)?;
        drop(spk_enc);
        let warm_cos = pairwise_cos_mean(&warm_cpu).unwrap_or(0.0);
        emit(&format!(
            "train-stage:Warm-start ready (tokens={tokens}, pair_cos={warm_cos:.4})"
        ));
        warm_cpu.to_device(&device)?
    };

    emit("train-stage:Loading 12-layer DiT weights...");
    let dit = FrozenDit::load(&mut gguf, &device)?;
    drop(gguf);

    let (cos_full, sin_full) =
        interleaved_rope_cos_sin(MAX_CLIP_FRAMES, dit.head_dim, dit.rope_theta, &device)?;

    if job.debug_clip0 {
        let c0 = &dataset[0];
        let t_len = c0.frames.min(MAX_CLIP_FRAMES);
        let x0 = c0.x0_cpu.narrow(0, 0, t_len)?.unsqueeze(0)?.to_device(&device)?;
        let text = c0.text_cpu.to_device(&device)?;
        let mut spk_v = vec![0.02_f32; tokens * speaker_dim];
        spk_v[0] = 0.05;
        let spk_var = Var::from_tensor(&Tensor::from_vec(spk_v, (tokens, speaker_dim), &device)?)?;
        let mut nz_v = vec![0.0_f32; t_len * latent_dim];
        nz_v[0] = 1.0;
        let noise = Tensor::from_vec(nz_v, (1, t_len, latent_dim), &device)?;
        let cos_t = cos_full.narrow(1, 0, t_len)?;
        let sin_t = sin_full.narrow(1, 0, t_len)?;
        let loss = dit.rf_loss_single(&x0, &text, &spk_var, 0.5, &noise, &cos_t, &sin_t)?;
        let loss_val = loss.to_scalar::<f32>()?;
        let grads = loss.backward()?;
        let g = grads
            .get(spk_var.as_tensor())
            .ok_or_else(|| candle_core::Error::Msg("Missing grad".to_string()))?
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let gnorm: f64 = g.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
        emit(&format!(
            "debug-clip0: loss={loss_val:.6} grad_norm={gnorm:.6} grad[0,:4]=[{:.7}, {:.7}, {:.7}, {:.7}]",
            g[0], g[1], g[2], g[3]
        ));
        return Ok(());
    }

    let speaker_var = Var::from_tensor(&init_tensor)?;
    let mut opt = SingleVarAdamW::new(tokens * speaker_dim, job.lr);

    // Deterministic fixed probe set for best-embedding tracking.
    let mut probe_rng = StdRng::seed_from_u64(0x5EED_CAFE);
    let probe_count = dataset.len().min(PROBE_MAX_CLIPS);
    let mut probes: Vec<ProbeItem> = Vec::with_capacity(probe_count);
    for i in 0..probe_count {
        let idx = if probe_count <= 1 || dataset.len() <= 1 {
            0
        } else {
            (i * (dataset.len() - 1)) / (probe_count - 1)
        };
        let c = &dataset[idx];
        let t_len = c.frames.min(MAX_CLIP_FRAMES);
        let x0_cpu = c.x0_cpu.narrow(0, 0, t_len)?;
        let nv = sample_normal_vec(t_len * latent_dim, 1.0, &mut probe_rng);
        let noise_cpu = Tensor::from_vec(nv, (t_len, latent_dim), &Device::Cpu)?;
        probes.push(ProbeItem {
            x0_cpu,
            text_cpu: c.text_cpu.clone(),
            noise_cpu,
            t_len,
        });
    }

    let out_path = PathBuf::from(&job.output_safetensors);
    let stop_path = job.stop_file.as_ref().map(PathBuf::from);
    let total_steps = job.steps.max(1);
    let batch_size = job.batch_size.clamp(1, 32);

    let init_probe = eval_probe(&dit, &speaker_var, &probes, &cos_full, &sin_full, &device)?;
    let init_cos = pairwise_cos_mean(speaker_var.as_tensor()).unwrap_or(0.0);
    let mut best_probe = init_probe;
    let mut best_step = 0usize;
    let mut best_cpu = speaker_var.as_tensor().to_device(&Device::Cpu)?;
    emit(&format!(
        "train-probe:step=0 loss={init_probe:.5} best={best_probe:.5} pair_cos={init_cos:.4}"
    ));

    let save_best = |path: &Path, best: &Tensor| -> Result<()> {
        let best_var = Var::from_tensor(best)?;
        save_speaker_safetensors(path, &best_var)
    };
    save_best(&out_path, &best_cpu)?;

    emit("train-stage:Training Speaker Inversion embedding...");
    let start_time = Instant::now();
    let mut ema_loss = 0.0_f64;
    let mut order: Vec<usize> = (0..dataset.len()).collect();
    order.shuffle(&mut rng);
    let mut cursor = 0usize;

    for step in 1..=total_steps {
        if let Some(ref sp) = stop_path {
            if sp.is_file() {
                save_best(&out_path, &best_cpu)?;
                emit(&format!("train-saved:{}", out_path.display()));
                emit("train-stopped:saved");
                return Ok(());
            }
        }

        opt.set_lr(cosine_lr(job.lr, step, total_steps));
        let ts = sample_stratified_logit_normal_t(batch_size, &mut rng);
        let mut grad_accum = vec![0.0_f32; tokens * speaker_dim];
        let mut step_loss_sum = 0.0_f64;

        for b in 0..batch_size {
            if cursor >= order.len() {
                order.shuffle(&mut rng);
                cursor = 0;
            }
            let clip = &dataset[order[cursor]];
            cursor += 1;

            let (x0_slice, t_len) = if clip.frames > MAX_CLIP_FRAMES {
                let off = rng.gen_range(0..=(clip.frames - MAX_CLIP_FRAMES));
                (clip.x0_cpu.narrow(0, off, MAX_CLIP_FRAMES)?, MAX_CLIP_FRAMES)
            } else {
                (clip.x0_cpu.clone(), clip.frames)
            };

            let x0 = x0_slice.unsqueeze(0)?.to_device(&device)?;
            let text = clip.text_cpu.to_device(&device)?;
            let noise_v = sample_normal_vec(t_len * latent_dim, 1.0, &mut rng);
            let noise = Tensor::from_vec(noise_v, (1, t_len, latent_dim), &device)?;
            let cos_t = cos_full.narrow(1, 0, t_len)?;
            let sin_t = sin_full.narrow(1, 0, t_len)?;

            let loss = dit.rf_loss_single(&x0, &text, &speaker_var, ts[b], &noise, &cos_t, &sin_t)?;
            let loss_val = loss.to_scalar::<f32>()? as f64;
            if !loss_val.is_finite() {
                return Err(candle_core::Error::Msg(format!(
                    "Non-finite loss detected at step {step}: {loss_val}"
                )));
            }
            step_loss_sum += loss_val;

            let grads = loss.backward()?;
            let g_tensor = grads.get(speaker_var.as_tensor()).ok_or_else(|| {
                candle_core::Error::Msg("Missing gradient for speaker_embedding".to_string())
            })?;
            let g_vec: Vec<f32> = g_tensor.to_device(&Device::Cpu)?.flatten_all()?.to_vec1()?;
            for (dst, &src) in grad_accum.iter_mut().zip(g_vec.iter()) {
                *dst += src;
            }
        }

        let inv_b = 1.0 / (batch_size as f32);
        for g in &mut grad_accum {
            *g *= inv_b;
        }
        let _gnorm = opt.step_var(&speaker_var, &grad_accum)?;

        let step_loss = step_loss_sum / (batch_size as f64);
        ema_loss = if step == 1 {
            step_loss
        } else {
            0.95 * ema_loss + 0.05 * step_loss
        };
        let elapsed = start_time.elapsed().as_secs_f64().max(1e-6);
        let sps = (step as f64) / elapsed;

        emit(&format!(
            "train-step:{step}/{total_steps} loss:{step_loss:.5} avg_loss:{ema_loss:.5} sps:{sps:.2}"
        ));

        if step % 50 == 0 || step == total_steps {
            let p_loss = eval_probe(&dit, &speaker_var, &probes, &cos_full, &sin_full, &device)?;
            let p_cos = pairwise_cos_mean(speaker_var.as_tensor()).unwrap_or(0.0);
            if p_loss < best_probe {
                best_probe = p_loss;
                best_step = step;
                best_cpu = speaker_var.as_tensor().to_device(&Device::Cpu)?;
                save_best(&out_path, &best_cpu)?;
            }
            emit(&format!(
                "train-probe:step={step} loss={p_loss:.5} best={best_probe:.5} best_step={best_step} pair_cos={p_cos:.4}"
            ));
        }
    }

    save_best(&out_path, &best_cpu)?;
    emit(&format!(
        "train-best:step={best_step} loss={best_probe:.5} init_loss={init_probe:.5}"
    ));
    emit(&format!("train-saved:{}", out_path.display()));
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut job_path: Option<PathBuf> = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--job" => {
                job_path = args.get(i + 1).map(PathBuf::from);
                i += 2;
            }
            "--version" => {
                println!("irodori-trainer 0.3.0");
                return;
            }
            other => {
                eprintln!("error: unexpected argument {other}");
                std::process::exit(2);
            }
        }
    }
    let Some(jp) = job_path else {
        eprintln!("error: --job <train_job.json> is required");
        std::process::exit(2);
    };
    if let Err(e) = run_job(&jp) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dit::{apply_half_interleaved_rope, load_speaker_safetensors, save_speaker_safetensors};
    use crate::modernbert::{apply_neox_rope, neox_rope_cos_sin};

    #[test]
    fn erfinv_and_stratified_t_are_accurate() {
        for x in [-0.9, -0.5, 0.0, 0.5, 0.9] {
            let y = erfinv(x);
            let back = erf_approx(y);
            assert!((back - x).abs() < 1e-5, "x={x}, y={y}, back={back}");
        }
        let mut rng = StdRng::seed_from_u64(42);
        let ts = sample_stratified_logit_normal_t(16, &mut rng);
        assert_eq!(ts.len(), 16);
        assert!(ts.iter().all(|&t| t >= 1e-3 && t <= 0.999));
    }

    #[test]
    fn neox_and_interleaved_rope_preserve_norm() {
        let dev = Device::Cpu;
        let x = Tensor::ones((1, 4, 8, 16), candle_core::DType::F32, &dev).unwrap();
        let (c, s) = neox_rope_cos_sin(8, 16, 10000.0, &dev).unwrap();
        let y = apply_neox_rope(&x, &c, &s).unwrap();
        let n_in = x.sqr().unwrap().sum_all().unwrap().to_scalar::<f32>().unwrap();
        let n_out = y.sqr().unwrap().sum_all().unwrap().to_scalar::<f32>().unwrap();
        assert!((n_in - n_out).abs() < 1e-3);

        let x2 = Tensor::ones((1, 8, 20, 64), candle_core::DType::F32, &dev).unwrap();
        let (ci, si) = interleaved_rope_cos_sin(8, 64, 10000.0, &dev).unwrap();
        let y2 = apply_half_interleaved_rope(&x2, 10, &ci, &si).unwrap();
        let n_in2 = x2.sqr().unwrap().sum_all().unwrap().to_scalar::<f32>().unwrap();
        let n_out2 = y2.sqr().unwrap().sum_all().unwrap().to_scalar::<f32>().unwrap();
        assert!((n_in2 - n_out2).abs() < 1e-2);
    }

    #[test]
    fn differentiable_softmax_matches_finite_difference_on_keys() {
        let dev = Device::Cpu;
        let q = Tensor::from_vec(vec![0.3_f32, -0.5, 0.2, 0.8], (1, 1, 2, 2), &dev).unwrap();
        let k_vals = vec![0.4_f32, 0.1, -0.2, 0.7, 0.5, -0.3];
        let v = Tensor::from_vec(vec![1.0_f32, 0.0, 0.0, 1.0, 0.5, 0.5], (1, 1, 3, 2), &dev).unwrap();
        let target = Tensor::from_vec(vec![0.2_f32, 0.8, 0.9, 0.1], (1, 1, 2, 2), &dev).unwrap();

        let eval = |kv: &[f32]| -> (f32, Option<Vec<f32>>) {
            let k_var = Var::from_tensor(&Tensor::from_vec(kv.to_vec(), (1, 1, 3, 2), &dev).unwrap()).unwrap();
            let scores = q.matmul(&k_var.as_tensor().transpose(2, 3).unwrap()).unwrap();
            let max = scores.max_keepdim(candle_core::D::Minus1).unwrap().detach();
            let exp = scores.broadcast_sub(&max).unwrap().exp().unwrap();
            let probs = exp.broadcast_div(&exp.sum_keepdim(candle_core::D::Minus1).unwrap()).unwrap();
            let out = probs.matmul(&v).unwrap();
            let loss = (out - &target).unwrap().sqr().unwrap().mean_all().unwrap();
            let lv = loss.to_scalar::<f32>().unwrap();
            let grads = loss.backward().unwrap();
            let g = grads.get(k_var.as_tensor()).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
            (lv, Some(g))
        };

        let (_, g_opt) = eval(&k_vals);
        let grad = g_opt.unwrap();
        let eps = 1e-3_f32;
        for i in 0..k_vals.len() {
            let mut kp = k_vals.clone();
            kp[i] += eps;
            let mut km = k_vals.clone();
            km[i] -= eps;
            let fd = (eval(&kp).0 - eval(&km).0) / (2.0 * eps);
            assert!(
                (grad[i] - fd).abs() < 1e-3,
                "k grad[{i}] analytic={} fd={}",
                grad[i],
                fd
            );
        }
        assert!(grad.iter().any(|&x| x.abs() > 1e-4), "key gradient must be non-zero");
    }

    #[test]
    fn cosine_lr_warms_up_and_decays() {
        assert!(cosine_lr(0.01, 1, 100) < cosine_lr(0.01, 5, 100));
        assert!((cosine_lr(0.01, 5, 100) - 0.01).abs() < 1e-9);
        assert!((cosine_lr(0.01, 100, 100) - 0.001).abs() < 1e-9);
    }

    #[test]
    fn safetensors_roundtrip_matches_exact_values() {
        let dev = Device::Cpu;
        let vals: Vec<f32> = (0..(16 * 768)).map(|i| (i as f32) * 1e-4 - 0.5).collect();
        let t = Tensor::from_vec(vals.clone(), (16, 768), &dev).unwrap();
        let var = Var::from_tensor(&t).unwrap();
        let p = std::env::temp_dir().join("irodori_trainer_test.speaker.safetensors");
        save_speaker_safetensors(&p, &var).unwrap();
        let loaded = load_speaker_safetensors(&p, 16, 768, &dev).unwrap();
        let got: Vec<f32> = loaded.flatten_all().unwrap().to_vec1().unwrap();
        assert_eq!(got, vals);
        let _ = fs::remove_file(&p);
    }
}
