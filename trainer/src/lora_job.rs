//! LoRA fine-tuning job: official `train_v5_small_lora.yaml`-equivalent recipe on the
//! frozen v5 GGUF: LoRA on the diffusion attention (or wider presets), full-trained
//! Duration Predictor, dynamic same-speaker reference sampling, condition dropout,
//! WSD schedule + gradient accumulation, hold-out validation with best checkpointing,
//! merged GGUF + PEFT-style adapter export.

use std::path::{Path, PathBuf};
use std::time::Instant;

use candle_core::{Device, Result, Tensor};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};

use crate::dit::{interleaved_rope_cos_sin, CondInputs, FrozenDit};
use crate::duration::{bracket_codes_from_tokens, build_layout, DurationPredictor};
use crate::gguf_loader::{load_voice_latent_f32, GgufModel};
use crate::gguf_merge::{merge_lora_to_gguf, write_adapter_dir};
use crate::lora::{wsd_lr, LoraBank, MultiVarAdamW};
use crate::modernbert::ModernBertTextEncoder;
use crate::speaker_enc::LatentEncoder;
use crate::tokenizer::IrodoriTokenizer;
use crate::{emit, sample_stratified_logit_normal_t, TrainJob};

struct LoraClip {
    text_ids: Vec<i32>,
    text_cpu: Tensor,
    text_ids_notag: Option<Vec<i32>>,
    text_notag: Option<Tensor>,
    has_scoped_tag: bool,
    style_cpu: Option<Tensor>,
    latent: Tensor, // [T, 32] CPU
    frames: usize,
}

struct ValProbe {
    clip_idx: usize,
    ref_idx: usize,
    noise_cpu: Tensor,
    t: f32,
}

fn huber_scalar(pred: &Tensor, target: f32, delta: f64) -> Result<Tensor> {
    DurationPredictor::huber_loss(pred, target, delta)
}

pub fn run_lora_job(job: &TrainJob) -> Result<()> {
    let force_cpu = std::env::var("IRODORI_TRAIN_CPU")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let device = if force_cpu {
        Device::Cpu
    } else {
        Device::cuda_if_available(0).unwrap_or(Device::Cpu)
    };
    emit(&format!(
        "train-device:{}",
        if device.is_cuda() { "CUDA" } else { "CPU" }
    ));

    emit("train-stage:Opening base model GGUF...");
    let model_path = PathBuf::from(&job.model_gguf);
    let mut gguf = GgufModel::open(&model_path)?;
    gguf.validate_rf_v5()?;
    let latent_dim = gguf.meta_u32("irodori-tts.latent_dim")? as usize;
    let dit_layers = gguf.meta_u32("irodori-tts.dit.num_layers")? as usize;

    let preset = job
        .lora_preset
        .clone()
        .unwrap_or_else(|| "diffusion_attn".to_string());
    let lora_r = job.lora_r.max(1);
    let lora_alpha = job.lora_alpha;
    let steps = job.steps.max(1);
    let batch = job.batch_size.max(1);
    let grad_accum = job.grad_accum.max(1);
    let samples_per_step = (batch * grad_accum).min(64);
    let max_clip_frames = job.max_clip_frames.max(25);
    let min_frames = 25usize;
    let mut rng = StdRng::seed_from_u64(job.seed);

    emit("train-stage:Loading tokenizer, text encoder, caption encoder, encoders...");
    let tok = IrodoriTokenizer::from_gguf(&gguf)?;
    let bracket_codes = bracket_codes_from_tokens(tok.tokens());
    let scope_open = gguf
        .meta_i32_array("irodori-tts.duration.scope_open_ids")
        .unwrap_or_default();
    let scope_close = gguf
        .meta_i32_array("irodori-tts.duration.scope_close_ids")
        .unwrap_or_default();
    let text_enc = ModernBertTextEncoder::load(&mut gguf, &device)?;
    let style_enc = ModernBertTextEncoder::load_with(&mut gguf, "caption", "style", &device)?;
    let spk_enc = LatentEncoder::load_kind(&mut gguf, "speaker", &device)?;
    let prefix_enc = LatentEncoder::load_kind(&mut gguf, "prefix", &device)?;
    let dit = FrozenDit::load(&mut gguf, &device)?;
    let duration = DurationPredictor::load(&mut gguf, &device)?;
    let prefix_patch = prefix_enc.patch_size;
    let caption_dim =
        gguf.meta_u32("irodori-tts.caption.dim").ok().unwrap_or(512) as usize;
    let bank = LoraBank::build(&gguf, &preset, dit_layers, lora_r, lora_alpha, &mut rng, &device)?;
    drop(gguf);
    emit(&format!(
        "train-stage:LoRA preset={preset} r={lora_r} alpha={lora_alpha} targets={}",
        bank.order.len()
    ));
    let total_lora_params: usize = bank
        .slots
        .values()
        .map(|s| s.r * (s.in_dim + s.out_dim))
        .sum();
    let duration_params: usize = if job.train_duration {
        duration.named_vars().iter().map(|(_, v)| v.as_tensor().elem_count()).sum()
    } else {
        0
    };
    emit(&format!(
        "train-stage:trainable params lora={total_lora_params} duration={duration_params}"
    ));

    let style_prefix = "Style: ";
    let max_text_len = 1024usize;
    let max_style_len = 256usize;

    // ---------------------------------------------------------------- precompute clips
    let mut clips: Vec<LoraClip> = Vec::with_capacity(job.clips.len());
    for (idx, c) in job.clips.iter().enumerate() {
        let text = c.text.trim();
        if text.is_empty() {
            continue;
        }
        let ids_u32 = tok.encode(text, max_text_len);
        if ids_u32.is_empty() {
            continue;
        }
        let latent = load_voice_latent_f32(Path::new(&c.latent_gguf), latent_dim)?;
        let frames = latent.dim(0)?;
        if frames < min_frames || frames > max_clip_frames {
            continue;
        }
        let text_cpu = text_enc.encode_ids(&ids_u32)?;
        let has_scoped_tag = ids_u32.iter().any(|id| scope_open.contains(&(*id as i32)));
        let (text_ids_notag, text_notag) = if has_scoped_tag {
            let stripped: Vec<u32> = ids_u32
                .iter()
                .copied()
                .filter(|id| {
                    !scope_open.contains(&(*id as i32)) && !scope_close.contains(&(*id as i32))
                })
                .collect();
            if stripped.is_empty() {
                (None, None)
            } else {
                let enc = text_enc.encode_ids(&stripped)?;
                (Some(stripped.iter().map(|&x| x as i32).collect()), Some(enc))
            }
        } else {
            (None, None)
        };
        let style_cpu = match job.style_caption.as_deref().map(str::trim) {
            Some(s) if !s.is_empty() => {
                let sid = tok.encode(&format!("{style_prefix}{s}"), max_style_len);
                Some(style_enc.encode_ids(&sid)?)
            }
            _ => None,
        };
        clips.push(LoraClip {
            text_ids: ids_u32.iter().map(|&x| x as i32).collect(),
            text_cpu,
            text_ids_notag,
            text_notag,
            has_scoped_tag,
            style_cpu,
            latent,
            frames,
        });
        if (idx + 1) % 25 == 0 || idx + 1 == job.clips.len() {
            emit(&format!(
                "train-stage:Precomputed clips ({}/{})",
                idx + 1,
                job.clips.len()
            ));
        }
    }
    if clips.len() < 2 {
        return Err(candle_core::Error::Msg(format!(
            "LoRA training needs at least 2 clips (got {})",
            clips.len()
        )));
    }
    drop(text_enc);
    drop(style_enc);

    // ---------------------------------------------------------------- train / val split
    let n = clips.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.shuffle(&mut rng);
    let n_val = (((n as f64) * job.valid_ratio).round() as usize).max(1).min(n - 1);
    let val_idx: Vec<usize> = order[..n_val].to_vec();
    let train_idx: Vec<usize> = order[n_val..].to_vec();

    // Validation probes (fixed noise / t).
    let mut probe_rng = StdRng::seed_from_u64(job.seed ^ 0x5eed);
    let mut probes: Vec<ValProbe> = Vec::new();
    for (k, &vi) in val_idx.iter().enumerate() {
        let t_len = clips[vi].frames.min(max_clip_frames);
        let mut nv = vec![0.0_f32; t_len * latent_dim];
        for v in nv.iter_mut() {
            let u1: f64 = probe_rng.gen::<f64>().max(1e-9);
            let u2: f64 = probe_rng.gen();
            *v = ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32;
        }
        let noise_cpu = Tensor::from_vec(nv, (t_len, latent_dim), &Device::Cpu)?;
        let ref_idx = train_idx[k % train_idx.len()];
        probes.push(ValProbe {
            clip_idx: vi,
            ref_idx,
            noise_cpu,
            t: 0.5,
        });
    }

    // ---------------------------------------------------------------- optimizer
    let mut opt = MultiVarAdamW::new(job.lr, 1.0);
    let wd = job.weight_decay;
    for name in &bank.order {
        let slot = &bank.slots[name];
        opt.add_var(&slot.a, wd)?;
        opt.add_var(&slot.b, wd)?;
    }
    if job.train_duration {
        for (name, var) in duration.named_vars() {
            let is_norm_or_bias =
                name.contains("norm") || name.ends_with(".bias") || name.ends_with("null_speaker");
            let dims = var.as_tensor().dims().len();
            let w = if is_norm_or_bias || dims < 2 { 0.0 } else { wd };
            opt.add_var(&var, w)?;
        }
    }
    emit(&format!(
        "train-stage:AdamW params={} elems={}",
        opt.num_params(),
        opt.total_elems()
    ));

    let max_rope = max_clip_frames.max(1500);
    let (cos_full, sin_full) =
        interleaved_rope_cos_sin(max_rope, dit.head_dim, dit.rope_theta, &device)?;
    let mut gen_rng = StdRng::seed_from_u64(job.seed.wrapping_add(0x9e3779b9));

    // ------------------------------------------------------------------ eval helper
    let eval_probe = |bank: &LoraBank, duration: &DurationPredictor| -> Result<(f32, f32, f32)> {
        let mut rf_sum = 0.0_f64;
        let mut dur_sum = 0.0_f64;
        let mut mae_sum = 0.0_f64;
        let n_p = probes.len().max(1);
        for pr in &probes {
            let c = &clips[pr.clip_idx];
            let t_len = c.frames.min(max_clip_frames);
            let x0 = c.latent.narrow(0, 0, t_len)?.unsqueeze(0)?.to_device(&device)?;
            let noise = pr.noise_cpu.clone().unsqueeze(0)?.to_device(&device)?;
            let text_g = c.text_cpu.to_device(&device)?;
            let style_g = match &c.style_cpu {
                Some(s) => Some(s.to_device(&device)?),
                None => None,
            };
            // reference: same-speaker other clip
            let rc = &clips[pr.ref_idx];
            let ref_g = spk_enc.encode_reference_ctx(&rc.latent, Some(bank))?.unsqueeze(0)?.to_device(&device)?;
            let cond = CondInputs {
                text: Some(&text_g),
                speaker: Some(&ref_g),
                voice: None,
                style: style_g.as_ref(),
                prefix: None,
                prefix_positions: None,
                target_start: 0,
            };
            let rf = dit.rf_loss_cond(&x0, pr.t, &noise, &cos_full, &sin_full, &cond, Some(bank))?;
            rf_sum += rf.to_scalar::<f32>()? as f64;

            if job.train_duration {
                let layout = build_layout(&c.text_ids, &bracket_codes, &scope_open, &scope_close);
                let speaker_vec = ref_g.squeeze(0)?.narrow(0, 0, 1)?.squeeze(0)?;
                let voice_zero = Tensor::zeros((caption_dim,), candle_core::DType::F32, &device)?;
                let style_vec = match &style_g {
                    Some(s) => s.squeeze(0)?.mean(0)?.detach(),
                    None => Tensor::zeros((caption_dim,), candle_core::DType::F32, &device)?,
                };
                let (pred_log, _total) = duration.forward(
                    &text_g.detach(),
                    &speaker_vec.detach(),
                    &voice_zero,
                    &style_vec,
                    &layout,
                )?;
                let target = (c.frames as f64 + 1.0).ln() as f32;
                let h = huber_scalar(&pred_log, target, job.duration_huber_delta)?.to_scalar::<f32>()?;
                let pred_frames = (pred_log.exp()? - 1.0)?.clamp(0.0, f64::INFINITY)?;
                let mae = (pred_frames - c.frames as f64)?.abs()?.to_scalar::<f32>()?;
                dur_sum += h as f64;
                mae_sum += mae as f64;
            }
        }
        Ok((
            (rf_sum / n_p as f64) as f32,
            (dur_sum / n_p as f64) as f32,
            (mae_sum / n_p as f64) as f32,
        ))
    };

    let (init_rf, init_dur, init_mae) = eval_probe(&bank, &duration)?;
    let init_val = init_rf + (job.duration_loss_weight as f32) * init_dur;
    emit(&format!(
        "train-lora-probe:step=0 rf={init_rf:.5} dur_huber={init_dur:.5} dur_mae={init_mae:.2} val={init_val:.5} best_step=0 best={init_val:.5}"
    ));
    let mut best_val = init_val;
    let mut best_step = 0usize;
    let mut best_snap = opt.snapshot()?;

    let start = Instant::now();
    let mut ema_rf = 0.0_f64;
    let mut ema_dur = 0.0_f64;

    emit("train-stage:Training LoRA adapter...");
    for step in 1..=steps {
        if let Some(ref sp) = job.stop_file {
            if !sp.trim().is_empty() && Path::new(sp).is_file() {
                emit(&format!("train-lora-stopped:step={step}"));
                break;
            }
        }
        let lr = wsd_lr(
            job.lr,
            step,
            steps,
            job.warmup_steps,
            job.stable_steps,
            job.min_lr_scale,
        );
        opt.set_lr(lr);
        let mut rf_step_sum = 0.0_f64;
        let mut dur_step_sum = 0.0_f64;
        for _ in 0..samples_per_step {
            // ---- sample clip (official length_repeat: >750 frames read 4x per epoch)
            let weights: Vec<usize> = train_idx
                .iter()
                .map(|&i| if clips[i].frames > 750 { 4 } else { 1 })
                .collect();
            let total_w: usize = weights.iter().sum();
            let mut roll = gen_rng.gen_range(0..total_w.max(1));
            let mut pick = train_idx[0];
            for (k, &i) in train_idx.iter().enumerate() {
                if roll < weights[k] {
                    pick = i;
                    break;
                }
                roll -= weights[k];
            }
            let c = &clips[pick];
            let length = c.frames;
            // ---- sample window (official sample_window)
            let (w_start, w_target, w_prefix) = sample_window(
                length,
                &mut gen_rng,
                min_frames,
                job.full_probability,
                job.start_probability,
                job.target_max_probability,
                job.prefix_max_probability,
                max_clip_frames.min(1500),
            );
            let t_len = w_target.min(max_clip_frames);
            let x0 = c
                .latent
                .narrow(0, w_start, t_len)?
                .unsqueeze(0)?
                .to_device(&device)?;
            let mut nv = vec![0.0_f32; t_len * latent_dim];
            for v in nv.iter_mut() {
                let u1: f64 = gen_rng.gen::<f64>().max(1e-9);
                let u2: f64 = gen_rng.gen();
                *v = ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32;
            }
            let noise = Tensor::from_vec(nv, (1, t_len, latent_dim), &device)?;
            let t = sample_stratified_logit_normal_t(1, &mut gen_rng)[0];

            // ---- tag dropout (dataset augmentation): strip scoped tags from the text
            let tag_dropped =
                c.text_notag.is_some() && gen_rng.gen::<f64>() < job.tag_dropout;
            let (text_src, text_ids): (&Tensor, &Vec<i32>) = if tag_dropped {
                (
                    c.text_notag.as_ref().unwrap(),
                    c.text_ids_notag.as_ref().unwrap(),
                )
            } else {
                (&c.text_cpu, &c.text_ids)
            };
            let has_tag_now = text_ids.iter().any(|id| scope_open.contains(id));
            // ---- condition dropout (velocity branch); tagged rows drop style at 0.3
            let drop_text = gen_rng.gen::<f64>() < job.text_condition_dropout;
            let drop_speaker = gen_rng.gen::<f64>() < job.speaker_condition_dropout;
            let style_threshold = if has_tag_now {
                job.style_condition_dropout_tagged
            } else {
                job.style_condition_dropout
            };
            let drop_style = gen_rng.gen::<f64>() < style_threshold;
            let text_g = if drop_text {
                None
            } else {
                Some(text_src.to_device(&device)?)
            };
            let style_g = if drop_style {
                None
            } else {
                match &c.style_cpu {
                    Some(s) => Some(s.to_device(&device)?),
                    None => None,
                }
            };

            // ---- dynamic same-speaker reference (other clips, 25..3000 frames)
            let ref_latent = build_reference_latent(
                &clips,
                &train_idx,
                pick,
                &mut gen_rng,
                job.ref_min_frames.max(min_frames),
                job.ref_max_frames.max(3000),
            )?;
            let spk_g = if drop_speaker {
                None
            } else {
                Some(
                    spk_enc
                        .encode_reference_ctx(&ref_latent, Some(&bank))?
                        .unsqueeze(0)?
                        .to_device(&device)?,
                )
            };

            // ---- prefix (preceding audio continuation)
            let (prefix_g, prefix_positions): (Option<Tensor>, Option<Vec<u32>>) =
                if w_prefix >= min_frames && w_start >= w_prefix {
                    let pl = &c.latent.narrow(0, w_start - w_prefix, w_prefix)?;
                    let pg = prefix_enc
                        .encode_latent_ctx(pl, Some(&bank))?
                        .unsqueeze(0)?
                        .to_device(&device)?;
                    let p_len = pg.dim(1)?;
                    let pos: Vec<u32> = (0..p_len).map(|i| (i * prefix_patch) as u32).collect();
                    (Some(pg), Some(pos))
                } else {
                    (None, None)
                };

            let in_cond = CondInputs {
                text: text_g.as_ref(),
                speaker: spk_g.as_ref(),
                voice: None,
                style: style_g.as_ref(),
                prefix: prefix_g.as_ref(),
                prefix_positions: prefix_positions.as_deref(),
                target_start: w_prefix,
            };
            let rf_loss = dit.rf_loss_cond(
                &x0,
                t,
                &noise,
                &cos_full,
                &sin_full,
                &in_cond,
                Some(&bank),
            )?;
            let mut loss = rf_loss.clone();

            if job.train_duration {
                // duration condition drops (independent flags)
                let d_drop_speaker = gen_rng.gen::<f64>() < job.duration_speaker_dropout;
                let d_drop_style = gen_rng.gen::<f64>() < job.duration_style_dropout;
                let layout = build_layout(text_ids, &bracket_codes, &scope_open, &scope_close);
                let null_spk = duration.null_speaker_vec().to_device(&device)?.detach();
                let speaker_vec = if d_drop_speaker {
                    null_spk
                } else {
                    match &spk_g {
                        Some(s) => s.squeeze(0)?.narrow(0, 0, 1)?.squeeze(0)?.detach(),
                        None => null_spk,
                    }
                };
                let voice_zero = Tensor::zeros((caption_dim,), candle_core::DType::F32, &device)?;
                let style_vec = if d_drop_style {
                    Tensor::zeros((caption_dim,), candle_core::DType::F32, &device)?
                } else {
                    match &style_g {
                        Some(s) => s.squeeze(0)?.mean(0)?.detach(),
                        None => Tensor::zeros((512,), candle_core::DType::F32, &device)?,
                    }
                };
                let text_det = text_src.to_device(&device)?.detach();
                let (pred_log, _) = duration.forward(&text_det, &speaker_vec, &voice_zero, &style_vec, &layout)?;
                let target = (c.frames as f64 + 1.0).ln() as f32;
                let dur_loss = huber_scalar(&pred_log, target, job.duration_huber_delta)?;
                dur_step_sum += dur_loss.to_scalar::<f32>()? as f64;
                loss = (&loss + (&dur_loss * job.duration_loss_weight)?)?;
            }
            rf_step_sum += rf_loss.to_scalar::<f32>()? as f64;

            let grads = loss.backward()?;
            opt.accumulate(&grads)?;
        }
        let gnorm = opt.step()?;
        let rf_avg = rf_step_sum / samples_per_step as f64;
        let dur_avg = if job.train_duration {
            dur_step_sum / samples_per_step as f64
        } else {
            0.0
        };
        ema_rf = if step == 1 { rf_avg } else { 0.9 * ema_rf + 0.1 * rf_avg };
        ema_dur = if step == 1 { dur_avg } else { 0.9 * ema_dur + 0.1 * dur_avg };
        let sps = step as f64 / start.elapsed().as_secs_f64().max(1e-9);
        emit(&format!(
            "train-lora-step:step={step}/{steps} rf={rf_avg:.5} rf_avg={ema_rf:.5} dur_huber={dur_avg:.5} dur_avg={ema_dur:.5} lr={lr:.6} gnorm={gnorm:.3} sps={sps:.2}"
        ));

        if step % job.valid_every.max(1) == 0 || step == steps {
            let (v_rf, v_dur, v_mae) = eval_probe(&bank, &duration)?;
            let v_loss = v_rf + (job.duration_loss_weight as f32) * v_dur;
            let mut improved = false;
            if v_loss < best_val {
                best_val = v_loss;
                best_step = step;
                best_snap = opt.snapshot()?;
                improved = true;
            }
            emit(&format!(
                "train-lora-probe:step={step} rf={v_rf:.5} dur_huber={v_dur:.5} dur_mae={v_mae:.2} val={v_loss:.5} best_step={best_step} best={best_val:.5} improved={improved}"
            ));
        }
    }

    // ------------------------------------------------------- restore best & export
    opt.restore(&best_snap)?;
    let (b_rf, b_dur, b_mae) = eval_probe(&bank, &duration)?;
    emit(&format!(
        "train-lora-best:step={best_step} rf={b_rf:.5} dur_huber={b_dur:.5} dur_mae={b_mae:.2} val={:.5}",
        b_rf + (job.duration_loss_weight as f32) * b_dur
    ));

    let out_gguf = job
        .output_gguf
        .clone()
        .map(PathBuf::from)
        .ok_or_else(|| candle_core::Error::Msg("LoRA job needs output_gguf".to_string()))?;
    let adapter_dir = job
        .adapter_dir
        .clone()
        .map(PathBuf::from)
        .unwrap_or_else(|| out_gguf.with_extension("adapter"));

    emit("train-stage:Exporting trained duration tensors...");
    let duration_tensors: Vec<(String, Vec<f32>)> = if job.train_duration {
        let mut out = Vec::new();
        for (name, var) in duration.named_vars() {
            let vals: Vec<f32> = var
                .as_tensor()
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1()?;
            out.push((name, vals));
        }
        out
    } else {
        Vec::new()
    };

    emit("train-stage:Merging LoRA into GGUF (FP32 merge -> original dtype)...");
    merge_lora_to_gguf(&model_path, &out_gguf, &bank, &duration_tensors)?;
    emit(&format!(
        "train-stage:Writing adapter to {}",
        adapter_dir.display()
    ));
    write_adapter_dir(&adapter_dir, &bank, lora_r, lora_alpha, &preset, &duration_tensors)?;
    emit(&format!("train-lora-done:gguf={}", out_gguf.display()));
    emit(&format!("train-lora-done:adapter={}", adapter_dir.display()));
    Ok(())
}

/// Official `sample_window`: (start, target, prefix) in raw latent frames.
fn sample_window(
    length: usize,
    rng: &mut StdRng,
    min_frames: usize,
    full_probability: f64,
    start_probability: f64,
    target_max_probability: f64,
    prefix_max_probability: f64,
    max_prefix_frames: usize,
) -> (usize, usize, usize) {
    if length <= min_frames || rng.gen::<f64>() < full_probability {
        return (0, length, 0);
    }
    let start = if rng.gen::<f64>() < start_probability {
        0
    } else {
        rng.gen_range(1..=(length - min_frames))
    };
    let maximum = length - start;
    let target = if rng.gen::<f64>() < target_max_probability {
        maximum
    } else {
        rng.gen_range(min_frames..=maximum)
    };
    let maximum = max_prefix_frames.min(start);
    let mut prefix = maximum;
    if maximum >= min_frames && rng.gen::<f64>() >= prefix_max_probability {
        prefix = rng.gen_range(min_frames..=maximum);
    }
    (start, target, prefix)
}

fn build_reference_latent(
    clips: &[LoraClip],
    train_idx: &[usize],
    target_idx: usize,
    rng: &mut StdRng,
    ref_min_frames: usize,
    ref_max_frames: usize,
) -> Result<Tensor> {
    let mut cands: Vec<usize> = train_idx.iter().copied().filter(|&i| i != target_idx).collect();
    cands.shuffle(rng);
    let want = rng.gen_range(ref_min_frames..=ref_max_frames);
    let mut chosen: Vec<usize> = Vec::new();
    let mut total = 0usize;
    for &i in &cands {
        chosen.push(i);
        total += clips[i].frames;
        if total >= want {
            break;
        }
    }
    if chosen.is_empty() {
        chosen.push(train_idx[0]);
    }
    let mut pieces: Vec<Tensor> = Vec::new();
    let mut acc = 0usize;
    for &i in &chosen {
        let lat = &clips[i].latent;
        let take = (ref_max_frames.saturating_sub(acc)).min(clips[i].frames);
        if take == 0 {
            break;
        }
        pieces.push(lat.narrow(0, 0, take)?);
        acc += take;
        if acc >= ref_max_frames {
            break;
        }
    }
    let refs: Vec<&Tensor> = pieces.iter().collect();
    Tensor::cat(&refs, 0)
}

fn strip_scope_tags(ids: &[i32], opens: &[i32], closes: &[i32]) -> Vec<i32> {
    ids.iter()
        .copied()
        .filter(|id| !opens.contains(id) && !closes.contains(id))
        .collect()
}

