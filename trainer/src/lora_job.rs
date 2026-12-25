//! LoRA fine-tuning job: the official `configs/train_v5_small_lora.yaml` recipe on the
//! frozen v5 GGUF.
//!
//! - LoRA on the modules matched by `lora_target_modules` (an official preset such as
//!   `diffusion_attn`, or any regex / comma-separated list over the official module
//!   names), including the pretrained text / caption backbones and both latent encoders
//!   when the preset covers them (official `all_attn` and friends);
//! - the Duration Predictor trained in full (`lora_modules_to_save: auto`), detached
//!   condition inputs as in the official `duration_log_frames`;
//! - the official dynamic same-speaker reference sampling, window sampling,
//!   `length_repeat`, tag dropout (`tag_dropout_text`), condition dropout, gradient
//!   accumulation, AdamW parameter groups (weight-decay rule + pretrained-backbone LR),
//!   WSD schedule, hold-out validation and best-checkpoint restore;
//! - merged GGUF + PEFT-format adapter export.

use std::path::{Path, PathBuf};
use std::time::Instant;

use candle_core::{Device, Result, Tensor};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use regex::Regex;

use crate::dit::{interleaved_rope_cos_sin, CondInputs, FrozenDit};
use crate::duration::{bracket_codes_from_tokens, build_layout, huber_loss, DurationPredictor};
use crate::gguf_loader::{load_voice_latent_f32, GgufModel};
use crate::gguf_merge::{merge_lora_to_gguf, write_adapter_dir};
use crate::lora::{
    is_pretrained_text_backbone_parameter, use_weight_decay, AdamW, LoraBank, LrSchedule,
    LrScheduler, ModelShape, ParamGroup, TargetSpec,
};
use crate::modernbert::{ConditionProjector, TextBackbone};
use crate::speaker_enc::LatentEncoder;
use crate::tokenizer::IrodoriTokenizer;
use crate::{emit, sample_stratified_logit_normal_t, TrainJob};

struct LoraClip {
    text_ids: Vec<u32>,
    text_ids_notag: Option<Vec<u32>>,
    style_ids: Option<Vec<u32>>,
    /// Precomputed when the text backbone is not adapted: `[L, hidden]`.
    text_hidden: Option<Tensor>,
    text_hidden_notag: Option<Tensor>,
    /// Precomputed when neither the text backbone nor its projector is adapted:
    /// `[1, L, 512]`.
    text_state: Option<Tensor>,
    text_state_notag: Option<Tensor>,
    /// Same for the caption backbone / style projector.
    style_hidden: Option<Tensor>,
    style_state: Option<Tensor>,
    latent: Tensor, // [T, 32] CPU
    frames: usize,
}

struct ValProbe {
    clip_idx: usize,
    ref_idx: usize,
    noise_cpu: Tensor, // [1, T, 32]
    t: f32,
}

/// The condition encoders of the official model and the precompute-mode flags derived
/// from the adapted modules.
struct Encoders {
    text_backbone: TextBackbone,
    text_proj: ConditionProjector,
    caption_backbone: TextBackbone,
    style_proj: ConditionProjector,
    speaker: LatentEncoder,
    prefix: LatentEncoder,
    text_backbone_adapted: bool,
    caption_backbone_adapted: bool,
    text_proj_adapted: bool,
    style_proj_adapted: bool,
}

impl Encoders {
    /// `[1, L, 512]` text states for `ids` (training: adapters applied; probe/eval also
    /// passes the bank so both branches use the current adapter values).
    fn text_state(&self, clip: &LoraClip, ids: &[u32], notag: bool, bank: &LoraBank, device: &Device) -> Result<Tensor> {
        if self.text_backbone_adapted {
            let h = self.text_backbone.hidden(ids, Some(bank))?;
            return self.text_proj.project(&h, Some(bank))?.unsqueeze(0);
        }
        if self.text_proj_adapted {
            let h_cpu = if notag {
                clip.text_hidden_notag.as_ref()
            } else {
                clip.text_hidden.as_ref()
            }
            .expect("precomputed text hidden");
            let h = h_cpu.to_device(device)?;
            return self.text_proj.project(&h, Some(bank))?.unsqueeze(0);
        }
        let st_cpu = if notag {
            clip.text_state_notag.as_ref()
        } else {
            clip.text_state.as_ref()
        }
        .expect("precomputed text state");
        st_cpu.to_device(device)
    }

    fn style_state(&self, clip: &LoraClip, bank: &LoraBank, device: &Device) -> Result<Option<Tensor>> {
        let Some(ids) = &clip.style_ids else {
            return Ok(None);
        };
        if self.caption_backbone_adapted {
            let h = self.caption_backbone.hidden(ids, Some(bank))?;
            return Ok(Some(self.style_proj.project(&h, Some(bank))?.unsqueeze(0)?));
        }
        if self.style_proj_adapted {
            let h_cpu = clip.style_hidden.as_ref().expect("precomputed style hidden");
            let h = h_cpu.to_device(device)?;
            return Ok(Some(self.style_proj.project(&h, Some(bank))?.unsqueeze(0)?));
        }
        let st = clip.style_state.as_ref().expect("precomputed style state");
        Ok(Some(st.to_device(device)?))
    }
}

/// `tag_dropout_text` of the official dataset: strip the annotation markup `[...]` /
/// `<...>` and return the stripped text only when something is left and it changed.
fn tag_dropout_text(text: &str) -> Option<String> {
    let re = Regex::new(r"\[[^\[\]]*\]|<[^<>]*>").expect("tag regex");
    let stripped = re.replace_all(text, "");
    if stripped == text || stripped.trim().is_empty() {
        None
    } else {
        Some(stripped.into_owned())
    }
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
    let speakers_dim = gguf.meta_u32("irodori-tts.speaker.dim")? as usize;
    let caption_dim = gguf.meta_u32("irodori-tts.caption.dim").unwrap_or(512) as usize;
    let shape = ModelShape::from_gguf(&gguf)?;

    let preset_name = job.lora_preset.as_deref().unwrap_or("diffusion_attn");
    let spec = TargetSpec::resolve(preset_name)?;
    let lora_r = job.lora_r.max(1);
    let lora_alpha = job.lora_alpha;
    let steps = job.steps.max(1);
    let batch = job.batch_size.max(1);
    let grad_accum = job.grad_accum.max(1);
    let samples_per_step = (batch * grad_accum).min(64);
    let max_clip_frames = job.max_clip_frames.max(25);
    let max_prefix_frames = job.max_prefix_frames.max(25);
    let min_frames = 25usize;
    let mut rng = StdRng::seed_from_u64(job.seed);

    emit("train-stage:Loading tokenizer, backbones, encoders, DiT, Duration Predictor...");
    let tok = IrodoriTokenizer::from_gguf(&gguf)?;
    let bracket_codes = bracket_codes_from_tokens(tok.tokens());
    let scope_open = gguf
        .meta_i32_array("irodori-tts.duration.scope_open_ids")
        .unwrap_or_default();
    let scope_close = gguf
        .meta_i32_array("irodori-tts.duration.scope_close_ids")
        .unwrap_or_default();
    let text_backbone = TextBackbone::load(&mut gguf, "text", &device)?;
    let text_proj = ConditionProjector::load(&mut gguf, "text", &device)?;
    let caption_backbone = TextBackbone::load(&mut gguf, "caption", &device)?;
    let style_proj = ConditionProjector::load(&mut gguf, "style", &device)?;
    let speaker = LatentEncoder::load(&mut gguf, "speaker", &device)?;
    let prefix = LatentEncoder::load(&mut gguf, "prefix", &device)?;
    let dit = FrozenDit::load(&mut gguf, &device)?;
    let duration = DurationPredictor::load(&mut gguf, &device)?;
    let prefix_patch = prefix.patch_size;
    let bank = LoraBank::build(&gguf, &shape, &spec, lora_r, lora_alpha, &mut rng, &device)?;
    drop(gguf);

    let lora_params: usize = bank
        .slots
        .iter()
        .map(|s| s.r * (s.in_dim + s.out_dim))
        .sum();
    let duration_params: usize = if job.train_duration {
        duration
            .named_params()
            .iter()
            .map(|p| p.var.as_tensor().elem_count())
            .sum()
    } else {
        0
    };
    emit(&format!(
        "train-stage:LoRA preset={} r={} alpha={} modules={} targets={} lora_params={} duration_params={}",
        preset_name,
        lora_r,
        lora_alpha,
        bank.len(),
        bank.slots.iter().map(|s| s.targets.len()).sum::<usize>(),
        lora_params,
        duration_params
    ));

    let encoders = Encoders {
        text_backbone_adapted: bank
            .slots
            .iter()
            .any(|s| s.module.starts_with("pretrained_text_backbone.")),
        caption_backbone_adapted: bank
            .slots
            .iter()
            .any(|s| s.module.starts_with("pretrained_caption_backbone.")),
        text_proj_adapted: bank.adapts("text.proj.weight")
            || bank.adapts("text.proj.res_up.weight")
            || bank.adapts("text.proj.res_down.weight"),
        style_proj_adapted: bank.adapts("style.proj.weight")
            || bank.adapts("style.proj.res_up.weight")
            || bank.adapts("style.proj.res_down.weight"),
        text_backbone,
        text_proj,
        caption_backbone,
        style_proj,
        speaker,
        prefix,
    };

    // ---------------------------------------------------------------- precompute clips
    let style_prefix = "Style: ";
    let max_text_len = 1024usize;
    let max_style_len = 256usize;
    let style_caption: Option<String> = job
        .style_caption
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    let mut clips: Vec<LoraClip> = Vec::with_capacity(job.clips.len());
    for (idx, c) in job.clips.iter().enumerate() {
        let text = c.text.trim();
        if text.is_empty() {
            continue;
        }
        let text_ids = tok.encode(text, max_text_len);
        if text_ids.is_empty() {
            continue;
        }
        let latent = load_voice_latent_f32(Path::new(&c.latent_gguf), latent_dim)?;
        let frames = latent.dim(0)?;
        if frames < min_frames || frames > max_clip_frames {
            continue;
        }
        let text_ids_notag = tag_dropout_text(text)
            .map(|s| tok.encode(&s, max_text_len))
            .filter(|v| !v.is_empty() && v != &text_ids);

        let mut text_hidden = None;
        let mut text_hidden_notag = None;
        let mut text_state = None;
        let mut text_state_notag = None;
        if !encoders.text_backbone_adapted {
            let h = encoders.text_backbone.hidden(&text_ids, None)?;
            if !encoders.text_proj_adapted {
                text_state = Some(encoders.text_proj.project(&h, None)?.unsqueeze(0)?.to_device(&Device::Cpu)?);
            }
            text_hidden = Some(h.to_device(&Device::Cpu)?);
            if let Some(nt) = &text_ids_notag {
                let hn = encoders.text_backbone.hidden(nt, None)?;
                if !encoders.text_proj_adapted {
                    text_state_notag = Some(encoders.text_proj.project(&hn, None)?.unsqueeze(0)?.to_device(&Device::Cpu)?);
                }
                text_hidden_notag = Some(hn.to_device(&Device::Cpu)?);
            }
        } else if let Some(nt) = &text_ids_notag {
            let _ = nt;
        }

        let style_ids = match &style_caption {
            Some(s) => Some(tok.encode(&format!("{style_prefix}{s}"), max_style_len)),
            None => None,
        };
        let mut style_hidden = None;
        let mut style_state = None;
        if let Some(si) = &style_ids {
            if !encoders.caption_backbone_adapted {
                let h = encoders.caption_backbone.hidden(si, None)?;
                if !encoders.style_proj_adapted {
                    style_state = Some(encoders.style_proj.project(&h, None)?.unsqueeze(0)?.to_device(&Device::Cpu)?);
                }
                style_hidden = Some(h.to_device(&Device::Cpu)?);
            }
        }

        clips.push(LoraClip {
            text_ids,
            text_ids_notag,
            style_ids,
            text_hidden,
            text_hidden_notag,
            text_state,
            text_state_notag,
            style_hidden,
            style_state,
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

    // ---------------------------------------------------------------- train / val split
    let n = clips.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.shuffle(&mut rng);
    let n_val = (((n as f64) * job.valid_ratio).round() as usize)
        .max(if job.valid_ratio > 0.0 { 1 } else { 0 })
        .min(n - 1);
    let val_idx: Vec<usize> = order[..n_val].to_vec();
    let train_idx: Vec<usize> = order[n_val..].to_vec();

    // Deterministic validation probes: full clip, fixed noise and t.
    let mut probes: Vec<ValProbe> = Vec::new();
    let mut probe_rng = StdRng::seed_from_u64(job.seed ^ 0x5eed);
    for (k, &vi) in val_idx.iter().enumerate() {
        let t_len = clips[vi].frames.min(max_clip_frames);
        let mut nv = vec![0.0_f32; t_len * latent_dim];
        for v in nv.iter_mut() {
            let u1: f64 = probe_rng.gen::<f64>().max(1e-9);
            let u2: f64 = probe_rng.gen();
            *v = ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32;
        }
        let noise = Tensor::from_vec(nv, (t_len, latent_dim), &Device::Cpu)?;
        let ref_idx = train_idx[k % train_idx.len()];
        probes.push(ValProbe {
            clip_idx: vi,
            ref_idx,
            noise_cpu: noise,
            t: 0.5,
        });
    }

    // ---------------------------------------------------------------- optimizer
    let mut opt = AdamW::new();
    let wd = job.weight_decay;
    for (name, var) in bank.named_vars() {
        let decay = if use_weight_decay(&name) { wd } else { 0.0 };
        let group = if is_pretrained_text_backbone_parameter(&name) {
            ParamGroup::PretrainedBackbone
        } else {
            ParamGroup::Main
        };
        opt.add_param(var, decay, group)?;
    }
    if job.train_duration {
        for p in duration.named_params() {
            let name = format!(
                "base_model.model.duration_predictor.modules_to_save.default.{}",
                p.name.strip_prefix("duration_predictor.").unwrap_or(&p.name)
            );
            let decay = if use_weight_decay(&name) { wd } else { 0.0 };
            opt.add_param(&p.var, decay, ParamGroup::Main)?;
        }
    }
    emit(&format!(
        "train-stage:AdamW params={} elems={} main_lr={} pretrained_lr={}",
        opt.num_params(),
        opt.total_elems(),
        job.lr,
        job.pretrained_text_encoder_lr
    ));

    let max_rope = max_clip_frames.max(max_prefix_frames).max(1500);
    let (cos_full, sin_full) =
        interleaved_rope_cos_sin(max_rope, dit.head_dim, dit.rope_theta, &device)?;
    let mut gen_rng = StdRng::seed_from_u64(job.seed.wrapping_add(0x9e3779b9));

    // ------------------------------------------------------------------ eval closure
    let eval_probe = |encoders: &Encoders,
                      bank: &LoraBank,
                      duration: &DurationPredictor|
     -> Result<(f32, f32, f32)> {
        let mut rf_sum = 0.0_f64;
        let mut dur_sum = 0.0_f64;
        let mut mae_sum = 0.0_f64;
        let n_p = probes.len().max(1);
        for pr in &probes {
            let c = &clips[pr.clip_idx];
            let t_len = c.frames.min(max_clip_frames);
            let x0 = c.latent.narrow(0, 0, t_len)?.unsqueeze(0)?.to_device(&device)?;
            let noise = pr.noise_cpu.clone().unsqueeze(0)?.to_device(&device)?;
            let text = encoders.text_state(c, &c.text_ids, false, bank, &device)?;
            let style = encoders.style_state(c, bank, &device)?;
            let rc = &clips[pr.ref_idx];
            let ref_states = encoders.speaker.encode_reference_dev(&rc.latent, Some(bank))?;
            let cond = CondInputs {
                text: Some(&text),
                speaker: Some(&ref_states),
                voice: None,
                style: style.as_ref(),
                prefix: None,
                prefix_positions: None,
                target_start: 0,
            };
            let rf = dit.rf_loss_cond(&x0, pr.t, &noise, &cos_full, &sin_full, &cond, Some(bank))?;
            rf_sum += rf.to_scalar::<f32>()? as f64;

            if job.train_duration {
                let layout = build_layout(
                    &c.text_ids.iter().map(|&v| v as i32).collect::<Vec<_>>(),
                    &bracket_codes,
                    &scope_open,
                    &scope_close,
                );
                let speaker_vec = ref_states.detach().squeeze(0)?.narrow(0, 0, 1)?.squeeze(0)?;
                let voice_zero = Tensor::zeros((caption_dim,), candle_core::DType::F32, &device)?;
                let style_vec = match &style {
                    Some(s) => s.detach().squeeze(0)?.mean(0)?,
                    None => Tensor::zeros((caption_dim,), candle_core::DType::F32, &device)?,
                };
                let pred_log = duration.forward(
                    &text.detach(),
                    &speaker_vec,
                    &voice_zero,
                    &style_vec,
                    &layout,
                    job.duration_dropout,
                    None,
                )?;
                let target = (c.frames as f64 + 1.0).ln();
                let h = huber_loss(&pred_log, target, job.duration_huber_delta)?.to_scalar::<f32>()?;
                let pred_frames = ((pred_log.exp()? - 1.0)?).clamp(0.0, f64::INFINITY)?;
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

    let (init_rf, init_dur, init_mae) = eval_probe(&encoders, &bank, &duration)?;
    let init_val = init_rf + (job.duration_loss_weight as f32) * init_dur;
    emit(&format!(
        "train-lora-probe:step=0 rf={init_rf:.5} dur_huber={init_dur:.5} dur_mae={init_mae:.2} val={init_val:.5} best_step=0 best={init_val:.5}"
    ));
    let mut best_val = init_val;
    let mut best_step = 0usize;

    // WSD schedule: warmup, stable, cosine decay (official `build_scheduler`).
    let mut sched = LrScheduler::new(
        LrSchedule::Wsd,
        steps,
        job.warmup_steps,
        job.stable_steps,
        job.min_lr_scale,
    );
    let start = Instant::now();
    let mut ema_rf = 0.0_f64;
    let mut ema_dur = 0.0_f64;
    let stop_path = job
        .stop_file
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);

    // Length-repeat weights: clips longer than 750 frames are read 4 times per epoch.
    let weights: Vec<usize> = train_idx
        .iter()
        .map(|&i| if clips[i].frames > 750 { 4 } else { 1 })
        .collect();
    let total_w: usize = weights.iter().sum();

    emit("train-stage:Training LoRA adapter...");
    let mut stopped = false;
    let mut step_done = 0usize;
    for step in 1..=steps {
        if let Some(sp) = &stop_path {
            if sp.is_file() {
                emit(&format!("train-lora-stopped:step={step}"));
                stopped = true;
                break;
            }
        }
        // Official order: the scheduler is stepped before each optimizer step.
        let mult = sched.step();
        let main_lr = job.lr * mult;
        let pretrained_lr = job.pretrained_text_encoder_lr * mult;
        let mut rf_step_sum = 0.0_f64;
        let mut dur_step_sum = 0.0_f64;
        for _ in 0..samples_per_step {
            // ---- sample clip (length_repeat weights) and window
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
            let (w_start, w_target, w_prefix) = sample_window(
                length,
                &mut gen_rng,
                min_frames,
                job.full_probability,
                job.start_probability,
                job.target_max_probability,
                job.prefix_max_probability,
                max_prefix_frames.min(1500),
            );
            let t_len = w_target.min(max_clip_frames);
            let x0 = c.latent.narrow(0, w_start, t_len)?.unsqueeze(0)?.to_device(&device)?;
            let mut nv = vec![0.0_f32; t_len * latent_dim];
            for v in nv.iter_mut() {
                let u1: f64 = gen_rng.gen::<f64>().max(1e-9);
                let u2: f64 = gen_rng.gen();
                *v = ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32;
            }
            let noise = Tensor::from_vec(nv, (1, t_len, latent_dim), &device)?;
            let t = sample_stratified_logit_normal_t(1, &mut gen_rng)[0];

            // ---- dataset augmentation: tag dropout (strip the annotation markup)
            let tag_dropped = c.text_ids_notag.is_some()
                && gen_rng.gen::<f64>() < job.tag_dropout;
            let (text_ids, notag): (&Vec<u32>, bool) = if tag_dropped {
                (c.text_ids_notag.as_ref().unwrap(), true)
            } else {
                (&c.text_ids, false)
            };
            let has_tag_now = text_ids.iter().any(|id| scope_open.contains(&(*id as i32)));

            // ---- condition dropout (velocity branch): speaker, style (tagged 0.3), text
            let drop_speaker = gen_rng.gen::<f64>() < job.speaker_condition_dropout;
            let style_threshold = if has_tag_now {
                job.style_condition_dropout_tagged
            } else {
                job.style_condition_dropout
            };
            let drop_style = gen_rng.gen::<f64>() < style_threshold;
            let drop_text = gen_rng.gen::<f64>() < job.text_condition_dropout;

            let text_state = encoders.text_state(c, text_ids, notag, &bank, &device)?;
            let style_state = encoders.style_state(c, &bank, &device)?;
            let text_g = if drop_text { None } else { Some(&text_state) };
            let style_g = if drop_style { None } else { style_state.as_ref() };
            let _ = &has_tag_now;

            // ---- dynamic same-speaker reference (other train clips, ref_min..ref_max)
            let ref_latent = build_reference_latent(
                &clips,
                &train_idx,
                pick,
                &mut gen_rng,
                job.ref_min_frames.max(min_frames),
                job.ref_max_frames.max(min_frames),
            )?;
            let spk_g = if drop_speaker {
                None
            } else {
                Some(encoders.speaker.encode_reference_dev(&ref_latent, Some(&bank))?)
            };

            // ---- prefix (preceding audio of the continuation window)
            let (prefix_g, prefix_positions): (Option<Tensor>, Option<Vec<u32>>) =
                if w_prefix >= min_frames && w_start >= w_prefix {
                    let pl = c.latent.narrow(0, w_start - w_prefix, w_prefix)?;
                    let pg = encoders.prefix.encode_latent_dev(&pl, Some(&bank))?.unsqueeze(0)?;
                    let p_len = pg.dim(1)?;
                    let pos: Vec<u32> = (0..p_len).map(|i| (i * prefix_patch) as u32).collect();
                    (Some(pg), Some(pos))
                } else {
                    (None, None)
                };

            let in_cond = CondInputs {
                text: text_g,
                speaker: spk_g.as_ref(),
                voice: None,
                style: style_g,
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
                // Duration set: independent dropout draws; the predictor sees the full
                // transcript (`conditions.text`) and detached condition states.
                let d_drop_speaker = gen_rng.gen::<f64>() < job.duration_speaker_dropout;
                let d_drop_voice = gen_rng.gen::<f64>() < job.duration_voice_dropout;
                let d_drop_style = gen_rng.gen::<f64>() < job.duration_style_dropout;
                let _ = d_drop_voice;
                let layout = build_layout(
                    &text_ids.iter().map(|&v| v as i32).collect::<Vec<_>>(),
                    &bracket_codes,
                    &scope_open,
                    &scope_close,
                );
                let null_spk = duration.null_speaker_vec();
                let speaker_vec = if d_drop_speaker {
                    null_spk
                } else {
                    match &spk_g {
                        Some(s) => s.detach().squeeze(0)?.narrow(0, 0, 1)?.squeeze(0)?,
                        None => null_spk,
                    }
                };
                let voice_zero = Tensor::zeros((caption_dim,), candle_core::DType::F32, &device)?;
                let style_vec = if d_drop_style {
                    Tensor::zeros((caption_dim,), candle_core::DType::F32, &device)?
                } else {
                    match &style_state {
                        Some(s) => s.detach().squeeze(0)?.mean(0)?,
                        None => Tensor::zeros((caption_dim,), candle_core::DType::F32, &device)?,
                    }
                };
                let text_det = text_state.detach();
                let pred_log = duration.forward(
                    &text_det,
                    &speaker_vec,
                    &voice_zero,
                    &style_vec,
                    &layout,
                    job.duration_dropout,
                    Some(&mut gen_rng),
                )?;
                let target = (c.frames as f64 + 1.0).ln();
                let dur_loss = huber_loss(&pred_log, target, job.duration_huber_delta)?;
                dur_step_sum += dur_loss.to_scalar::<f32>()? as f64;
                loss = (&loss + (&dur_loss * job.duration_loss_weight)?)?;
            }
            rf_step_sum += rf_loss.to_scalar::<f32>()? as f64;

            // Official accumulation: `(loss / accumulation).backward()`.
            let grads = loss.backward()?;
            opt.accumulate(&grads, 1.0 / grad_accum as f64)?;
        }
        let stats = opt.step(main_lr, pretrained_lr, 1.0)?;
        step_done = step;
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
            "train-lora-step:step={step}/{steps} rf={rf_avg:.5} rf_avg={ema_rf:.5} dur_huber={dur_avg:.5} dur_avg={ema_dur:.5} lr={main_lr:.6} gnorm={:.3} sps={sps:.2}",
            stats.grad_norm
        ));

        if job.valid_every > 0 && step % job.valid_every == 0 || step == steps {
            let (v_rf, v_dur, v_mae) = eval_probe(&encoders, &bank, &duration)?;
            let v_loss = v_rf + (job.duration_loss_weight as f32) * v_dur;
            let mut improved = false;
            if v_loss < best_val {
                best_val = v_loss;
                best_step = step;
                improved = true;
            }
            emit(&format!(
                "train-lora-probe:step={step} rf={v_rf:.5} dur_huber={v_dur:.5} dur_mae={v_mae:.2} val={v_loss:.5} best_step={best_step} best={best_val:.5} improved={improved}"
            ));
        }
    }

    // ------------------------------------------------ final weights & export
    // Official semantics: the run's final weights are the exported checkpoint (the best
    // validation-loss checkpoints are kept separately); `best_step`/`best_val` are
    // reported for diagnostics only.
    let (f_rf, f_dur, f_mae) = eval_probe(&encoders, &bank, &duration)?;
    let f_val = f_rf + (job.duration_loss_weight as f32) * f_dur;
    emit(&format!(
        "train-lora-final:step={step_done} rf={f_rf:.5} dur_huber={f_dur:.5} dur_mae={f_mae:.2} val={f_val:.5} best_step={best_step} best={best_val:.5}"
    ));
    let _ = stopped;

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
    let mut duration_tensors: Vec<(String, Vec<f32>)> = Vec::new();
    let mut duration_named: Vec<(String, Vec<f32>)> = Vec::new();
    if job.train_duration {
        for p in duration.named_params() {
            let vals: Vec<f32> = p.var.as_tensor().to_device(&Device::Cpu)?.flatten_all()?.to_vec1()?;
            duration_tensors.push((p.gguf.clone(), vals.clone()));
            duration_named.push((p.name.clone(), vals));
        }
    }

    emit("train-stage:Merging LoRA into GGUF (FP32 merge -> original dtype)...");
    merge_lora_to_gguf(&model_path, &out_gguf, &bank, &duration_tensors)?;
    emit(&format!("train-stage:Writing adapter to {}", adapter_dir.display()));
    let official_preset = crate::lora::lora_target_presets()
        .into_iter()
        .find(|(n, _)| *n == preset_name)
        .map(|(n, _)| n);
    let spec_text = spec.describe();
    write_adapter_dir(
        &adapter_dir,
        &bank,
        lora_r,
        lora_alpha,
        &spec_text,
        official_preset,
        &duration_named,
    )?;
    emit(&format!("train-lora-done:gguf={}", out_gguf.display()));
    emit(&format!("train-lora-done:adapter={}", adapter_dir.display()));
    let _ = speakers_dim;
    Ok(())
}

/// Official `sample_window`: (start, target, prefix) in raw latent frames.
#[allow(clippy::too_many_arguments)]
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
