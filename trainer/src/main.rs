mod dit;
mod gguf_loader;
mod modernbert;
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
use crate::tokenizer::IrodoriTokenizer;

const MAX_CLIP_FRAMES: usize = 500;

#[derive(Debug, Deserialize)]
struct TrainClipJob {
    text: String,
    latent_gguf: String,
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
    clips: Vec<TrainClipJob>,
}

fn default_tokens() -> usize {
    16
}
fn default_steps() -> usize {
    600
}
fn default_lr() -> f64 {
    0.01
}
fn default_batch() -> usize {
    4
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

fn emit(line: &str) {
    println!("{line}");
    let _ = io::stdout().flush();
}

fn run_job(job_path: &Path) -> Result<()> {
    let raw = fs::read_to_string(job_path)
        .map_err(|e| candle_core::Error::Msg(format!("Cannot read job file: {e}")))?;
    let job: TrainJob = serde_json::from_str(&raw)
        .map_err(|e| candle_core::Error::Msg(format!("Invalid job JSON: {e}")))?;
    if job.clips.is_empty() {
        return Err(candle_core::Error::Msg("No training clips in job".to_string()));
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

    struct PrecomputedClip {
        x0_cpu: Tensor,
        text_cpu: Tensor,
        frames: usize,
    }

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

    emit("train-stage:Loading 12-layer DiT weights...");
    let dit = FrozenDit::load(&mut gguf, &device)?;
    drop(gguf);

    let tokens = job.tokens.clamp(1, 128);
    let mut rng = StdRng::seed_from_u64(job.seed);

    let init_tensor = if let Some(ref p) = job.init_embed {
        if !p.trim().is_empty() && Path::new(p).is_file() {
            emit(&format!("train-stage:Loading initial embedding from {p}"));
            load_speaker_safetensors(Path::new(p), tokens, speaker_dim, &device)?
        } else {
            let v = sample_normal_vec(tokens * speaker_dim, 0.02, &mut rng);
            Tensor::from_vec(v, (tokens, speaker_dim), &device)?
        }
    } else {
        let v = sample_normal_vec(tokens * speaker_dim, 0.02, &mut rng);
        Tensor::from_vec(v, (tokens, speaker_dim), &device)?
    };
    let speaker_var = Var::from_tensor(&init_tensor)?;
    let mut opt = SingleVarAdamW::new(tokens * speaker_dim, job.lr);

    let (cos_full, sin_full) =
        interleaved_rope_cos_sin(MAX_CLIP_FRAMES, dit.head_dim, dit.rope_theta, &device)?;

    let out_path = PathBuf::from(&job.output_safetensors);
    let stop_path = job.stop_file.as_ref().map(PathBuf::from);
    let total_steps = job.steps.max(1);
    let batch_size = job.batch_size.clamp(1, 32);

    emit("train-stage:Training Speaker Inversion embedding...");
    let start_time = Instant::now();
    let mut ema_loss = 0.0_f64;
    let mut order: Vec<usize> = (0..dataset.len()).collect();
    order.shuffle(&mut rng);
    let mut cursor = 0usize;

    for step in 1..=total_steps {
        if let Some(ref sp) = stop_path {
            if sp.is_file() {
                save_speaker_safetensors(&out_path, &speaker_var)?;
                emit(&format!("train-saved:{}", out_path.display()));
                emit("train-stopped:saved");
                return Ok(());
            }
        }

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

        if step % 250 == 0 && step < total_steps {
            save_speaker_safetensors(&out_path, &speaker_var)?;
        }
    }

    save_speaker_safetensors(&out_path, &speaker_var)?;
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
                println!("irodori-trainer 0.1.0");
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
