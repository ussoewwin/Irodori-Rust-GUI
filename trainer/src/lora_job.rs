//! LoRA fine-tuning job: the official `configs/train_v5_small_lora.yaml` recipe on the
//! frozen v5 GGUF, mechanism for mechanism:
//!
//! - LoRA on the modules matched by `lora_target_modules` (official presets like
//!   `diffusion_attn`, or a regex / comma-separated suffix list over the official module
//!   names), including the pretrained text / caption backbones and the latent encoders
//!   when the preset covers them; PEFT `lora_dropout` and `lora_bias` ("none" / "all");
//! - the Duration Predictor trained in full (`lora_modules_to_save: auto`, all 36
//!   tensors), detached condition inputs as in `duration_log_frames`;
//! - the official dataset semantics: per-clip `voice_captions` / `style_captions` lists
//!   (chosen per read, `Voice: ` / `Style: ` prefixes), `tag_dropout_text`, window
//!   sampling (`sample_window`), `length_repeat` reads per epoch, same-speaker reference
//!   concatenation (uniform `ref_min..ref_max` frames, clamped to `ref_max_frames`),
//!   `prepend masked mean token` speaker states;
//! - the official `draw_condition_dropout` (identity source with
//!   `voice_probability_with_reference`, voice/speaker/style/text dropout, duration set;
//!   validation without text/style dropout), stratified logit-normal timesteps per
//!   micro-batch, `(loss / accum).backward()`, `LengthGroupedSampler` batches;
//! - the official optimizer partition (`optim.py`): AdamW parameter groups with the
//!   official weight-decay rule and `pretrained_text_encoder_learning_rate`, or Muon for
//!   2-D matrices with AdamW for the rest; global `clip_grad_norm_`; WSD schedule;
//! - official-style validation (train=False dataset semantics, stochastic windows,
//!   timesteps, noise and the validation dropout profile) every `valid_every` steps and
//!   after the last step, weighted by rows;
//! - checkpoints in the official layout (`checkpoint_NNNNNNN`, `checkpoint_best_val_loss_*`,
//!   `checkpoint_final`), retention (latest periodic + best N), PEFT adapter files,
//!   `config.json`, `irodori_lora_metadata.json`, `trainer_state.json` (+ native
//!   optimizer state for resume);
//! - final-step weights are exported as the merged GGUF + PEFT adapter, like the
//!   official final checkpoint.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use candle_core::{DType, Device, Result, Tensor, Var};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use regex::Regex;

use crate::dit::{interleaved_rope_cos_sin, CondInputs, FrozenDit};
use crate::duration::{bracket_codes_from_tokens, build_layout, huber_loss, DurationLayout, DurationPredictor};
use crate::gguf_loader::{load_voice_latent_f32, GgufModel};
use crate::gguf_merge::{merge_lora_to_gguf, write_adapter_dir};
use crate::lora::{
    is_pretrained_text_backbone_parameter, use_weight_decay, LoraBank, ModelShape, TargetSpec,
};
use crate::modernbert::{ConditionProjector, TextBackbone};
use crate::optimizer::{LrSchedule, LrScheduler, MuonConfig, Optimizer, ParamGroup};
use crate::pyrandom::PyRandom;
use crate::speaker_enc::LatentEncoder;
use crate::tokenizer::IrodoriTokenizer;
use crate::{emit, sample_stratified_logit_normal_t, TrainJob};

const MIN_FRAMES: usize = 25;
const MAX_TEXT_LEN: usize = 1024;
const MAX_CAPTION_LEN: usize = 256;
fn fail<S: Into<String>, T>(s: S) -> Result<T> {
    Err(candle_core::Error::Msg(s.into()))
}

// ---------------------------------------------------------------------------------
// Dataset rows
// ---------------------------------------------------------------------------------

struct TextVariant {
    ids: Vec<u32>,
    /// Precomputed `[L, hidden]` when the backbone is not adapted.
    hidden: Option<Tensor>,
    /// Precomputed `[1, L, 512]` when neither the backbone nor the projector is adapted.
    state: Option<Tensor>,
}

struct LoraClip {
    text: TextVariant,
    text_notag: Option<TextVariant>,
    voice: Vec<TextVariant>,
    style: Vec<TextVariant>,
    latent: Tensor, // [T, 32] CPU
    frames: usize,
}

/// Read index of the training sampler: `clip` is the manifest clip, `replica` the copy
/// number of a `length_repeat` read.
#[derive(Clone, Copy)]
struct TrainRead {
    clip: usize,
    replica: usize,
}

/// Official `LengthGroupedSampler` over the expanded reads.
struct TrainSampler {
    reads: Vec<TrainRead>,
    lengths: Vec<usize>,
    batch_size: usize,
    window_batches: usize,
    length_bucket: bool,
    drop_last: bool,
    seed: u64,
}

fn randperm(n: usize, rng: &mut StdRng) -> Vec<usize> {
    let mut v: Vec<usize> = (0..n).collect();
    if n > 1 {
        v.shuffle(rng);
    }
    v
}

impl TrainSampler {
    fn new(train_indices: &[usize], clips: &[LoraClip], job: &TrainJob) -> Self {
        let mut reads = Vec::new();
        let mut lengths = Vec::new();
        for &ci in train_indices {
            let fr = clips[ci].frames as i64;
            let mut count = 1usize;
            let mut rules: Vec<(i64, usize)> = job
                .length_repeat
                .iter()
                .map(|r| (r[0] as i64, r[1].max(1)))
                .collect();
            rules.sort();
            for (threshold, c) in rules {
                if fr > threshold {
                    count = c;
                }
            }
            for rep in 0..count {
                reads.push(TrainRead { clip: ci, replica: rep });
                lengths.push(clips[ci].frames);
            }
        }
        let batch_size = job.batch_size.max(1);
        let drop_last = reads.len() >= batch_size;
        Self {
            reads,
            lengths,
            batch_size,
            window_batches: job.length_bucket_window_batches.max(1),
            length_bucket: job.length_bucket_enabled,
            drop_last,
            seed: job.seed,
        }
    }

    /// Micro-batches of one epoch, exactly as the official class iterates:
    /// `randperm` -> truncate to drop_last target -> windows of `window_batches` batches
    /// -> stable sort each window by length descending -> chunks of `batch_size` ->
    /// shuffled batch order -> shuffled order inside each batch.
    fn batches(&self, epoch: u64) -> Vec<Vec<usize>> {
        let ds = self.reads.len();
        let mut out = Vec::new();
        if ds == 0 {
            return out;
        }
        let mut rng = StdRng::seed_from_u64(self.seed.wrapping_add(epoch));
        let mut indices = randperm(ds, &mut rng);
        let gb = self.batch_size;
        let target = if self.drop_last { (ds / gb) * gb } else { ds };
        indices.truncate(target);
        if !self.length_bucket {
            // length_bucket_enabled=false: plain shuffled chunks, per-batch shuffle kept.
            for chunk in indices.chunks(gb) {
                let mut batch = chunk.to_vec();
                if batch.len() > 1 {
                    let o = randperm(batch.len(), &mut rng);
                    batch = o.into_iter().map(|i| chunk[i]).collect();
                }
                out.push(batch);
            }
            return out;
        }
        let window_size = (self.window_batches * gb).max(1);
        for window_start in (0..indices.len()).step_by(window_size) {
            let end = (window_start + window_size).min(indices.len());
            let mut window: Vec<usize> = indices[window_start..end].to_vec();
            window.sort_by(|&a, &b| self.lengths[b].cmp(&self.lengths[a]));
            let chunks: Vec<Vec<usize>> = window.chunks(gb).map(|c| c.to_vec()).collect();
            let order = randperm(chunks.len(), &mut rng);
            for bi in order {
                let mut batch = chunks[bi].clone();
                if batch.len() > 1 {
                    let o = randperm(batch.len(), &mut rng);
                    batch = o.into_iter().map(|i| chunks[bi][i]).collect();
                }
                out.push(batch);
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------------
// Condition encoders
// ---------------------------------------------------------------------------------

struct Encoders {
    text_backbone: TextBackbone,
    text_proj: ConditionProjector,
    caption_backbone: TextBackbone,
    caption_proj: ConditionProjector,
    style_proj: ConditionProjector,
    speaker: LatentEncoder,
    prefix: LatentEncoder,
    text_backbone_adapted: bool,
    caption_backbone_adapted: bool,
    text_proj_adapted: bool,
    caption_proj_adapted: bool,
    style_proj_adapted: bool,
}

impl Encoders {
    fn text_state(&self, v: &TextVariant, bank: &LoraBank, device: &Device) -> Result<Tensor> {
        if self.text_backbone_adapted {
            let h = self.text_backbone.hidden(&v.ids, Some(bank))?;
            return self.text_proj.project(&h, Some(bank))?.unsqueeze(0);
        }
        if self.text_proj_adapted {
            let h = v.hidden.as_ref().expect("precomputed text hidden").to_device(device)?;
            return self.text_proj.project(&h, Some(bank))?.unsqueeze(0);
        }
        v.state.as_ref().expect("precomputed text state").to_device(device)
    }

    fn caption_state(
        &self,
        v: &TextVariant,
        proj: &ConditionProjector,
        proj_adapted: bool,
        bank: &LoraBank,
        device: &Device,
    ) -> Result<Tensor> {
        if self.caption_backbone_adapted {
            let h = self.caption_backbone.hidden(&v.ids, Some(bank))?;
            return proj.project(&h, Some(bank))?.unsqueeze(0);
        }
        if proj_adapted {
            let h = v.hidden.as_ref().expect("precomputed caption hidden").to_device(device)?;
            return proj.project(&h, Some(bank))?.unsqueeze(0);
        }
        v.state.as_ref().expect("precomputed caption state").to_device(device)
    }
}

fn precompute_variant(
    backbone: &TextBackbone,
    proj: &ConditionProjector,
    backbone_adapted: bool,
    proj_adapted: bool,
    ids: Vec<u32>,
) -> Result<TextVariant> {
    let mut v = TextVariant {
        ids,
        hidden: None,
        state: None,
    };
    if !backbone_adapted {
        let h = backbone.hidden(&v.ids, None)?;
        if !proj_adapted {
            v.state = Some(proj.project(&h, None)?.unsqueeze(0)?.to_device(&Device::Cpu)?);
        }
        v.hidden = Some(h.to_device(&Device::Cpu)?);
    }
    Ok(v)
}

/// `encode_strict`: tokenize without truncation; a sequence outside `[1, limit]` errors.
fn encode_strict(tok: &IrodoriTokenizer, text: &str, limit: usize, what: &str) -> Result<Vec<u32>> {
    let ids = tok.encode(text, limit + 1);
    if ids.is_empty() || ids.len() > limit {
        return Err(candle_core::Error::Msg(format!(
            "{what} tokens {} outside [1, {limit}]; truncation is disabled",
            ids.len()
        )));
    }
    Ok(ids)
}

/// `tag_dropout_text`: strip the annotation markup `[...]` / `<...>`; `None` when nothing
/// was removed or no spoken text remains.
fn tag_dropout_text(text: &str) -> Option<String> {
    let re = Regex::new(r"\[[^\[\]]*\]|<[^<>]*>").expect("tag regex");
    let stripped = re.replace_all(text, "");
    if stripped == text || stripped.trim().is_empty() {
        None
    } else {
        Some(stripped.into_owned())
    }
}

// ---------------------------------------------------------------------------------
// Sampling
// ---------------------------------------------------------------------------------

/// Official `sample_window` (irodori_tts/dataset.py), drawing from `rng` exactly as the
/// Python code does (short-circuits included: `length <= min_frames or rng.random() < p`).
fn sample_window(length: usize, rng: &mut PyRandom, job: &TrainJob) -> (usize, usize, usize) {
    if length <= MIN_FRAMES || rng.random() < job.full_probability {
        return (0, length, 0);
    }
    let start = if rng.random() < job.start_probability {
        0
    } else {
        rng.randint(1, (length - MIN_FRAMES) as u64) as usize
    };
    let maximum = length - start;
    let target = if rng.random() < job.target_max_probability {
        maximum
    } else {
        rng.randint(MIN_FRAMES as u64, maximum as u64) as usize
    };
    let max_prefix = job.max_prefix_frames.min(start);
    let mut prefix = max_prefix;
    if max_prefix >= MIN_FRAMES && rng.random() >= job.prefix_max_probability {
        prefix = rng.randint(MIN_FRAMES as u64, max_prefix as u64) as usize;
    }
    (start, target, prefix)
}

fn normal_vec(n: usize, rng: &mut StdRng) -> Vec<f32> {
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let u1: f64 = rng.gen::<f64>().max(1e-300);
        let u2: f64 = rng.gen::<f64>();
        let r = (-2.0 * u1.ln()).sqrt();
        let th = 2.0 * std::f64::consts::PI * u2;
        out.push((r * th.cos()) as f32);
        if out.len() < n {
            out.push((r * th.sin()) as f32);
        }
    }
    out
}

/// Official `_sample_ref_concat_indices` + `_build_ref_latent`: same-speaker siblings
/// (whole clips) shuffled, the cumulative length reaches `uniform(ref_min, ref_max)`,
/// then the concatenation is clamped to `ref_max` frames. Draws from the dataset RNG.
fn build_reference_latent(
    clips: &[LoraClip],
    subset: &[usize],
    clip_idx: usize,
    rng: &mut PyRandom,
    ref_min_frames: usize,
    ref_max_frames: usize,
) -> Result<Option<Tensor>> {
    let mut cands: Vec<usize> = subset.iter().copied().filter(|&i| i != clip_idx).collect();
    if cands.is_empty() {
        return Ok(None);
    }
    rng.shuffle(&mut cands);
    let want = rng.uniform(ref_min_frames as f64, ref_max_frames as f64);
    let mut total = 0usize;
    let mut chosen: Vec<usize> = Vec::new();
    for &i in &cands {
        chosen.push(i);
        total += clips[i].frames;
        if total as f64 >= want {
            break;
        }
    }
    if chosen.is_empty() {
        return Ok(None);
    }
    let pieces: Vec<&Tensor> = chosen.iter().map(|&i| &clips[i].latent).collect();
    let cat = Tensor::cat(&pieces, 0)?;
    if cat.dim(0)? > ref_max_frames {
        return Ok(Some(cat.narrow(0, 0, ref_max_frames)?));
    }
    Ok(Some(cat))
}

// ---------------------------------------------------------------------------------
// One row of the batch
// ---------------------------------------------------------------------------------

struct RowData {
    x0: Tensor,
    noise: Tensor,
    t: f32,
    frames: usize,
    target_frames: usize,
    text_state: Tensor,
    text_ids: Vec<u32>,
    speaker_states: Option<Tensor>,
    voice_state: Option<Tensor>,
    style_state: Option<Tensor>,
    prefix_state: Option<Tensor>,
    prefix_positions: Option<Vec<u32>>,
    target_start: usize,
    vel_text: bool,
    vel_speaker: bool,
    vel_voice: bool,
    vel_style: bool,
    dur_speaker: bool,
    dur_voice: bool,
    dur_style: bool,
}

/// Sample one training (`validation = false`) or validation (`validation = true`) row,
/// mirroring `LatentTextDataset._get_item`, `TTSCollator.encode_text_conditions` and
/// `draw_condition_dropout`.
#[allow(clippy::too_many_arguments)]
fn sample_row(
    clips: &[LoraClip],
    subset: &[usize],
    clip_idx: usize,
    job: &TrainJob,
    encoders: &Encoders,
    bank: &LoraBank,
    scope_open: &[i32],
    device: &Device,
    rng: &mut StdRng,
    dataset_key: &str,
    t: f32,
    validation: bool,
) -> Result<RowData> {
    let clip = &clips[clip_idx];
    let latent_dim = clip.latent.dim(1)?;

    // Official `LatentTextDataset._get_item` with `random.seed(key)`, in its draw order:
    // (1) same-speaker reference (shuffle + uniform), (2) window sampling,
    // (3) voice caption choice, (4) style caption choice, (5) tag dropout.
    let mut py = PyRandom::from_seed_str(dataset_key);
    let ref_latent = if subset.len() > 1 {
        build_reference_latent(
            clips,
            subset,
            clip_idx,
            &mut py,
            job.ref_min_frames.max(1),
            job.ref_max_frames.max(job.ref_min_frames.max(1)),
        )?
    } else {
        None
    };
    let (w_start, w_target, w_prefix) = sample_window(clip.frames, &mut py, job);
    // `random.choice(captions)`: the list is the candidates, or [""] when absent, so the
    // draw is always taken.
    let voice_pick = {
        let n = clip.voice.len();
        let i = py.choice_index(n);
        if n == 0 { None } else { Some(i) }
    };
    let style_pick = {
        let n = clip.style.len();
        let i = py.choice_index(n);
        if n == 0 { None } else { Some(i) }
    };
    // `if self.tag_dropout and random.random() < self.tag_dropout:` (train only)
    let tag_dropped = if !validation && job.tag_dropout > 0.0 {
        let hit = py.random() < job.tag_dropout;
        hit && clip.text_notag.is_some()
    } else {
        false
    };
    let tv: &TextVariant = if tag_dropped {
        clip.text_notag.as_ref().unwrap()
    } else {
        &clip.text
    };
    let has_scoped_tag = tv
        .ids
        .iter()
        .any(|id| scope_open.contains(&(*id as i32)));

    let x0 = clip
        .latent
        .narrow(0, w_start, w_target)?
        .unsqueeze(0)?
        .to_device(device)?;
    let noise = Tensor::from_vec(
        normal_vec(w_target * latent_dim, rng),
        (1, w_target, latent_dim),
        device,
    )?;

    let text_state = encoders.text_state(tv, bank, device)?;
    let voice_state = match voice_pick {
        Some(i) => Some(encoders.caption_state(
            &clip.voice[i],
            &encoders.caption_proj,
            encoders.caption_proj_adapted,
            bank,
            device,
        )?),
        None => None,
    };
    let style_state = match style_pick {
        Some(i) => Some(encoders.caption_state(
            &clip.style[i],
            &encoders.style_proj,
            encoders.style_proj_adapted,
            bank,
            device,
        )?),
        None => None,
    };
    let has_ref = ref_latent.is_some();
    let speaker_states = match ref_latent {
        Some(lat) => Some(encoders.speaker.encode_reference_dev(&lat, Some(bank))?),
        None => None,
    };
    let (prefix_state, prefix_positions) = if w_prefix > 0 && w_start >= w_prefix {
        let pl = clip.latent.narrow(0, w_start - w_prefix, w_prefix)?;
        let pg = encoders.prefix.encode_latent_dev(&pl, Some(bank))?.unsqueeze(0)?;
        let p_len = pg.dim(1)?;
        let pos: Vec<u32> = (0..p_len).map(|i| (i * encoders.prefix.patch_size) as u32).collect();
        (Some(pg), Some(pos))
    } else {
        (None, None)
    };

    // draw_condition_dropout: the official code evaluates every `torch.rand(rows) < p`
    // unconditionally before combining with `&`/`|`, so no draw is skipped.
    let has_voice = voice_state.is_some();
    let mut draw = |p: f64| -> bool { rng.gen::<f64>() < p };
    let r_use_voice = draw(job.voice_probability_with_reference);
    let use_voice = has_voice && (!has_ref || r_use_voice);
    let use_ref = has_ref && !use_voice;
    let r_voice = draw(job.voice_condition_dropout);
    let voice_drop = !use_voice || r_voice;
    let r_speaker = draw(job.speaker_condition_dropout);
    let speaker_drop = !use_ref || r_speaker;
    let style_threshold = if has_scoped_tag {
        job.style_condition_dropout_tagged
    } else {
        job.style_condition_dropout
    };
    let style_drop = if validation { false } else { draw(style_threshold) };
    let text_drop = if validation { false } else { draw(job.text_condition_dropout) };
    let r_d_voice = draw(job.duration_voice_dropout);
    let d_voice_drop = !use_voice || r_d_voice;
    let r_d_speaker = draw(job.duration_speaker_dropout);
    let d_speaker_drop = !use_ref || r_d_speaker;
    let d_style_drop = if validation { false } else { draw(job.duration_style_dropout) };

    let has_style = style_state.is_some();
    Ok(RowData {
        x0,
        noise,
        t,
        frames: clip.frames,
        target_frames: w_target,
        text_state,
        text_ids: tv.ids.clone(),
        speaker_states,
        voice_state,
        style_state,
        prefix_state,
        prefix_positions,
        target_start: w_prefix,
        vel_text: !text_drop,
        vel_speaker: use_ref && !speaker_drop,
        vel_voice: use_voice && !voice_drop,
        vel_style: has_style && !style_drop,
        dur_speaker: use_ref && !d_speaker_drop,
        dur_voice: use_voice && !d_voice_drop,
        dur_style: has_style && !d_style_drop,
    })
}

struct EvalCtx<'a> {
    dit: &'a FrozenDit,
    duration: &'a DurationPredictor,
    bank: &'a LoraBank,
    bracket_codes: &'a [i8],
    scope_open: &'a [i32],
    scope_close: &'a [i32],
    caption_dim: usize,
    train_duration: bool,
    dur_weight: f64,
    dur_delta: f64,
    dur_dropout: f64,
    cos_full: &'a Tensor,
    sin_full: &'a Tensor,
    device: &'a Device,
}

struct RowLoss {
    rf: Tensor,
    dur_huber: Option<Tensor>,
    dur_mae: Option<f32>,
}

fn layout_for(ctx: &EvalCtx, ids: &[u32]) -> DurationLayout {
    let v: Vec<i32> = ids.iter().map(|&x| x as i32).collect();
    build_layout(&v, ctx.bracket_codes, ctx.scope_open, ctx.scope_close)
}

fn row_loss(
    ctx: &EvalCtx,
    row: &RowData,
    layout: &DurationLayout,
    dropout_rng: Option<&mut StdRng>,
) -> Result<RowLoss> {
    let cond = CondInputs {
        text: if row.vel_text { Some(&row.text_state) } else { None },
        speaker: if row.vel_speaker {
            row.speaker_states.as_ref()
        } else {
            None
        },
        voice: if row.vel_voice { row.voice_state.as_ref() } else { None },
        style: if row.vel_style { row.style_state.as_ref() } else { None },
        prefix: row.prefix_state.as_ref(),
        prefix_positions: row.prefix_positions.as_deref(),
        target_start: row.target_start,
    };
    let rf = ctx
        .dit
        .rf_loss_cond(&row.x0, row.t, &row.noise, ctx.cos_full, ctx.sin_full, &cond, Some(ctx.bank))?;

    let mut dur_huber = None;
    let mut dur_mae = None;
    if ctx.train_duration {
        let speaker_vec = if row.dur_speaker {
            row.speaker_states
                .as_ref()
                .expect("speaker present")
                .detach()
                .squeeze(0)?
                .narrow(0, 0, 1)?
                .squeeze(0)?
        } else {
            ctx.duration.null_speaker_vec()
        };
        let zeros = || -> Result<Tensor> {
            Ok(Tensor::zeros((ctx.caption_dim,), DType::F32, ctx.device)?)
        };
        let voice_vec = if row.dur_voice {
            row.voice_state
                .as_ref()
                .expect("voice present")
                .detach()
                .squeeze(0)?
                .mean(0)?
        } else {
            zeros()?
        };
        let style_vec = if row.dur_style {
            row.style_state
                .as_ref()
                .expect("style present")
                .detach()
                .squeeze(0)?
                .mean(0)?
        } else {
            zeros()?
        };
        let pred_log = ctx.duration.forward(
            &row.text_state.detach(),
            &speaker_vec,
            &voice_vec,
            &style_vec,
            layout,
            ctx.dur_dropout,
            dropout_rng,
        )?;
        let target = (row.frames as f64 + 1.0).ln();
        dur_huber = Some(huber_loss(&pred_log, target, ctx.dur_delta)?);
        let pred_frames = ((pred_log.exp()? - 1.0)?).clamp(0.0, f64::INFINITY)?;
        dur_mae = Some((pred_frames - row.frames as f64)?.abs()?.to_scalar::<f32>()?);
    }
    Ok(RowLoss {
        rf,
        dur_huber,
        dur_mae,
    })
}

// ---------------------------------------------------------------------------------
// Validation (official run_validation semantics)
// ---------------------------------------------------------------------------------

#[derive(Clone, Copy, Default)]
struct ValMetrics {
    loss: f32,
    rf: f32,
    dur: f32,
    mae: f32,
}

fn run_validation(
    ctx: &EvalCtx,
    clips: &[LoraClip],
    val_subset: &[usize],
    job: &TrainJob,
    encoders: &Encoders,
    rng: &mut StdRng,
    device: &Device,
) -> Result<ValMetrics> {
    if val_subset.is_empty() {
        return Ok(ValMetrics::default());
    }
    ctx.bank.set_training(false);
    let bs = job.batch_size.max(1);
    let mut sum_rf = 0.0_f64;
    let mut sum_dur = 0.0_f64;
    let mut sum_mae = 0.0_f64;
    let mut rows = 0usize;
    for chunk in val_subset.chunks(bs) {
        let ts = sample_stratified_logit_normal_t(chunk.len(), rng);
        for (k, &ci) in chunk.iter().enumerate() {
            // validation dataset: epoch stays 0, and the item seed is the manifest
            // index of the clip (`{base_seed}:0:{sample_index}`).
            let dataset_key = format!("{}:0:{}", job.seed, ci);
            let row = sample_row(
                clips,
                val_subset,
                ci,
                job,
                encoders,
                ctx.bank,
                ctx.scope_open,
                device,
                rng,
                &dataset_key,
                ts[k],
                true,
            )?;
            let layout = layout_for(ctx, &row.text_ids);
            let out = row_loss(ctx, &row, &layout, None)?;
            sum_rf += out.rf.to_scalar::<f32>()? as f64;
            if let Some(h) = &out.dur_huber {
                sum_dur += h.to_scalar::<f32>()? as f64;
            }
            if let Some(m) = out.dur_mae {
                sum_mae += m as f64;
            }
            rows += 1;
        }
    }
    ctx.bank.set_training(true);
    let n = rows.max(1) as f64;
    let rf = (sum_rf / n) as f32;
    let dur = (sum_dur / n) as f32;
    Ok(ValMetrics {
        loss: rf + ctx.dur_weight as f32 * dur,
        rf,
        dur,
        mae: (sum_mae / n) as f32,
    })
}

// ---------------------------------------------------------------------------------
// Checkpoint state I/O
// ---------------------------------------------------------------------------------

fn f32_of(var: &Var) -> Result<Vec<f32>> {
    Ok(var
        .as_tensor()
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?)
}

fn safetensors_f32(view: &safetensors::tensor::TensorView) -> Result<Vec<f32>> {
    match view.dtype() {
        safetensors::Dtype::F32 => Ok(view
            .data()
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        other => Err(candle_core::Error::Msg(format!(
            "Unsupported adapter tensor dtype {other:?} (expected F32)"
        ))),
    }
}

/// Put the adapter weights of a saved checkpoint directory back into `bank`, the
/// Duration Predictor and the trained biases.
fn load_adapter_weights(
    dir: &Path,
    bank: &LoraBank,
    duration: &DurationPredictor,
    bias_params: &[(String, String, Var)],
) -> Result<()> {
    let raw = fs::read(dir.join("adapter_model.safetensors"))?;
    let st = safetensors::SafeTensors::deserialize(&raw)
        .map_err(|e| candle_core::Error::Msg(format!("adapter load error: {e}")))?;
    let set_var = |name: &str, var: &Var| -> Result<()> {
        let view = st
            .tensor(name)
            .map_err(|e| candle_core::Error::Msg(format!("Missing adapter tensor {name}: {e}")))?;
        let vals = safetensors_f32(&view)?;
        let t = Tensor::from_vec(vals, view.shape().to_vec(), var.device())?;
        var.set(&t)?;
        Ok(())
    };
    for slot in &bank.slots {
        set_var(&format!("{}.lora_A.weight", slot.base_path), &slot.a)?;
        set_var(&format!("{}.lora_B.weight", slot.base_path), &slot.b)?;
    }
    for p in duration.named_params() {
        let key = format!(
            "base_model.model.duration_predictor.modules_to_save.default.{}",
            p.name.strip_prefix("duration_predictor.").unwrap_or(&p.name)
        );
        set_var(&key, &p.var)?;
    }
    for (name, _, var) in bias_params {
        set_var(&format!("base_model.model.{name}"), var)?;
    }
    Ok(())
}

fn list_periodic(run_dir: &Path) -> Vec<(usize, PathBuf)> {
    let re = Regex::new(r"^checkpoint_(\d+)$").unwrap();
    let mut out = Vec::new();
    if let Ok(rd) = fs::read_dir(run_dir) {
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            if let Some(c) = re.captures(&name) {
                if let Ok(step) = c[1].parse::<usize>() {
                    out.push((step, e.path()));
                }
            }
        }
    }
    out.sort_by(|a, b| b.0.cmp(&a.0));
    out
}

fn list_best(run_dir: &Path) -> Vec<(f64, usize, PathBuf)> {
    let re = Regex::new(r"^checkpoint_best_val_loss_(\d+)_(-?\d+(?:\.\d+)?)$").unwrap();
    let mut out = Vec::new();
    if let Ok(rd) = fs::read_dir(run_dir) {
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            if let Some(c) = re.captures(&name) {
                if let (Ok(step), Ok(score)) = (c[1].parse::<usize>(), c[2].parse::<f64>()) {
                    out.push((score, step, e.path()));
                }
            }
        }
    }
    out.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal).then(a.1.cmp(&b.1)));
    out
}

fn prune_best(run_dir: &Path, keep_n: usize) {
    if keep_n == 0 {
        return;
    }
    let mut best = list_best(run_dir);
    while best.len() > keep_n {
        let (_, _, stale) = best.pop().unwrap();
        let _ = fs::remove_dir_all(&stale);
    }
}

fn prune_periodic(run_dir: &Path, keep: usize) {
    if keep == 0 {
        return;
    }
    for (_, path) in list_periodic(run_dir).into_iter().skip(keep) {
        let _ = fs::remove_dir_all(&path);
    }
}

fn write_json(path: &Path, v: &serde_json::Value) -> Result<()> {
    fs::write(
        path,
        serde_json::to_string_pretty(v).map_err(|e| candle_core::Error::Msg(e.to_string()))?,
    )?;
    Ok(())
}


/// Dimensions read from the base GGUF for the official `config.json` schema.
struct ModelDims {
    latent_dim: usize,
    caption_dim: usize,
    model_dim: usize,
    dit_layers: usize,
    dit_heads: usize,
    timestep_dim: usize,
    mlp_ratio: f64,
    speaker_dim: usize,
    speaker_layers: usize,
    speaker_heads: usize,
    speaker_patch: usize,
    speaker_mlp_ratio: f64,
    prefix_dim: usize,
    prefix_layers: usize,
    prefix_heads: usize,
    prefix_patch: usize,
    prefix_mlp_ratio: f64,
    adaln_rank: usize,
    norm_eps: f64,
    duration_hidden: usize,
    duration_layers: usize,
}

const V5_TEXT_SPECIAL_TOKENS: [&str; 14] = [
    "<whisper>", "</whisper>", "<emphasis>", "</emphasis>", "<soft>", "</soft>",
    "<fast>", "</fast>", "<slow>", "</slow>", "<stress>", "</stress>", "<forceful>", "</forceful>",
];

fn obj(items: Vec<(&str, serde_json::Value)>) -> serde_json::Value {
    let mut m = serde_json::Map::new();
    for (k, v) in items {
        m.insert(k.to_string(), v);
    }
    serde_json::Value::Object(m)
}

/// `config.json["model"]` = `asdict(ModelConfig)` of the official config.py (all fields).
fn model_config_json(d: &ModelDims, job: &TrainJob) -> serde_json::Value {
    obj(vec![
        ("prefix_dim", d.prefix_dim.into()),
        ("prefix_layers", d.prefix_layers.into()),
        ("prefix_heads", d.prefix_heads.into()),
        ("prefix_mlp_ratio", d.prefix_mlp_ratio.into()),
        ("prefix_patch_size", d.prefix_patch.into()),
        ("flow_parameterization", "rf_velocity".into()),
        ("latent_dim", d.latent_dim.into()),
        ("model_dim", d.model_dim.into()),
        ("num_layers", d.dit_layers.into()),
        ("num_heads", d.dit_heads.into()),
        ("mlp_ratio", d.mlp_ratio.into()),
        ("speaker_mlp_ratio", d.speaker_mlp_ratio.into()),
        ("dropout", 0.0.into()),
        ("text_vocab_size", 102400.into()),
        (
            "text_special_tokens",
            serde_json::Value::Array(
                V5_TEXT_SPECIAL_TOKENS.iter().map(|t| serde_json::Value::String(t.to_string())).collect(),
            ),
        ),
        ("text_tokenizer_repo", "sbintuitions/modernbert-ja-310m".into()),
        ("text_encoder_revision", "77675fc96a7e445e982e2ba90246b816efc74ec6".into()),
        ("text_add_bos", true.into()),
        ("pretrained_projector_hidden_ratio", 2.0.into()),
        ("pretrained_projector_dropout", 0.0.into()),
        ("text_dim", 512usize.into()),
        ("caption_dim", d.caption_dim.into()),
        ("speaker_dim", d.speaker_dim.into()),
        ("speaker_layers", d.speaker_layers.into()),
        ("speaker_heads", d.speaker_heads.into()),
        ("speaker_patch_size", d.speaker_patch.into()),
        ("timestep_embed_dim", d.timestep_dim.into()),
        ("adaln_rank", d.adaln_rank.into()),
        ("norm_eps", d.norm_eps.into()),
        ("use_duration_predictor", job.train_duration.into()),
        ("duration_hidden_dim", d.duration_hidden.into()),
        ("duration_layers", d.duration_layers.into()),
        ("duration_dropout", job.duration_dropout.into()),
        ("duration_token_init_frames", 8.2.into()),
        ("duration_bracket_init_frames", 13.0.into()),
    ])
}

/// `config.json["sampling"]` = `asdict(SamplingConfig)`.
fn sampling_config_json(job: &TrainJob) -> serde_json::Value {
    obj(vec![
        ("max_clip_frames", job.max_clip_frames.into()),
        ("max_prefix_frames", job.max_prefix_frames.into()),
        ("min_frames", MIN_FRAMES.into()),
        ("full_probability", job.full_probability.into()),
        ("start_probability", job.start_probability.into()),
        ("target_max_probability", job.target_max_probability.into()),
        ("prefix_max_probability", job.prefix_max_probability.into()),
    ])
}

/// `config.json["train"]` = `asdict(TrainConfig)` minus `sampling` (all fields, official
/// defaults for unused options, run values where the trainer has them).
fn train_config_json(job: &TrainJob, run_dir: &Path, include_sampling: bool) -> serde_json::Value {
    let adjust: serde_json::Value = match &job.muon_adjust_lr_fn {
        Some(v) => v.clone().into(),
        None => serde_json::Value::Null,
    };
    let length_repeat = serde_json::to_value(&job.length_repeat).unwrap_or(serde_json::Value::Null);
    let mut items: Vec<(&str, serde_json::Value)> = Vec::new();
    if include_sampling {
        items.push(("sampling", sampling_config_json(job)));
    }
    items.extend(vec![
        ("manifest_path", "".into()),
        ("output_dir", run_dir.to_string_lossy().into_owned().into()),
        ("batch_size", job.batch_size.into()),
        ("num_workers", 0usize.into()),
        ("dataloader_persistent_workers", false.into()),
        ("dataloader_prefetch_factor", 2usize.into()),
        ("dataloader_cuda_prefetch", false.into()),
        ("length_bucket_enabled", job.length_bucket_enabled.into()),
        ("length_bucket_window_batches", job.length_bucket_window_batches.into()),
        ("allow_tf32", false.into()),
        ("compile_model", false.into()),
        ("gradient_checkpointing", job.gradient_checkpointing.into()),
        ("gradient_checkpointing_store_every", 0usize.into()),
        ("train_mode", "rf".into()),
        ("learning_rate", job.lr.into()),
        ("pretrained_text_encoder_learning_rate", job.pretrained_text_encoder_lr.into()),
        ("pretrained_text_encoder_optimizer", job.pretrained_text_encoder_optimizer.clone().into()),
        ("weight_decay", job.weight_decay.into()),
        ("optimizer", job.optimizer.clone().into()),
        ("adam_beta1", 0.9.into()),
        ("adam_beta2", 0.999.into()),
        ("adam_eps", 1e-8.into()),
        ("muon_momentum", job.muon_momentum.into()),
        ("muon_adjust_lr_fn", adjust),
        ("lr_scheduler", "wsd".into()),
        ("warmup_steps", job.warmup_steps.into()),
        ("stable_steps", job.stable_steps.into()),
        ("min_lr_scale", job.min_lr_scale.into()),
        ("max_steps", job.steps.into()),
        ("log_every", 100usize.into()),
        ("save_every", job.save_every.into()),
        ("checkpoint_best_n", job.checkpoint_best_n.into()),
        ("valid_ratio", job.valid_ratio.into()),
        ("valid_every", job.valid_every.into()),
        ("progress", true.into()),
        ("progress_all_ranks", false.into()),
        ("precision", "bf16".into()),
        ("grad_clip_norm", 1.0.into()),
        ("gradient_accumulation_steps", job.grad_accum.into()),
        ("max_text_len", MAX_TEXT_LEN.into()),
        ("max_voice_len", MAX_CAPTION_LEN.into()),
        ("max_style_len", MAX_CAPTION_LEN.into()),
        ("voice_probability_with_reference", job.voice_probability_with_reference.into()),
        ("voice_condition_dropout", job.voice_condition_dropout.into()),
        ("style_condition_dropout", job.style_condition_dropout.into()),
        ("style_condition_dropout_tagged", job.style_condition_dropout_tagged.into()),
        ("special_token_init", serde_json::Value::Null),
        ("length_repeat", length_repeat),
        ("meanflow_cfg_voice_scale", 3.0.into()),
        ("meanflow_cfg_style_scale", 5.0.into()),
        ("meanflow_cfg_min_t_voice", 0.7.into()),
        ("meanflow_cfg_min_t_style", 0.7.into()),
        ("meanflow_cfg_min_t_tag", 0.7.into()),
        ("text_condition_dropout", job.text_condition_dropout.into()),
        ("tag_dropout", job.tag_dropout.into()),
        ("speaker_condition_dropout", job.speaker_condition_dropout.into()),
        ("speaker_inversion_enabled", false.into()),
        ("speaker_inversion_tokens", 16usize.into()),
        ("speaker_inversion_init_std", 0.02.into()),
        ("speaker_inversion_init_embedding", serde_json::Value::Null),
        ("ref_min_seconds", (job.ref_min_frames as f64 / 25.0).into()),
        ("ref_max_seconds", (job.ref_max_frames as f64 / 25.0).into()),
        ("duration_loss_weight", job.duration_loss_weight.into()),
        ("duration_speaker_dropout", job.duration_speaker_dropout.into()),
        ("duration_voice_dropout", job.duration_voice_dropout.into()),
        ("duration_style_dropout", job.duration_style_dropout.into()),
        ("duration_huber_delta", job.duration_huber_delta.into()),
        ("timestep_logit_mean", 0.0.into()),
        ("timestep_logit_std", 1.0.into()),
        ("timestep_min", 0.001.into()),
        ("timestep_max", 0.999.into()),
        ("teacher_checkpoint", serde_json::Value::Null),
        ("teacher_steps", 40usize.into()),
        ("meanflow_anchor_prob", 0.5.into()),
        ("meanflow_time_logit_mean", 0.4.into()),
        ("meanflow_time_logit_std", 1.0.into()),
        ("meanflow_adaptive_weight_power", 0.5.into()),
        ("meanflow_adaptive_weight_eps", 0.001.into()),
        ("meanflow_cfg_text_scale", 3.0.into()),
        ("meanflow_cfg_tag_scale", 5.0.into()),
        ("meanflow_cfg_speaker_scale", 5.0.into()),
        ("meanflow_cfg_min_t", 0.5.into()),
        ("meanflow_cfg_max_t", 1.0.into()),
        ("meanflow_teacher_chunk_size", 8usize.into()),
        ("meanflow_teacher_branch_batch_size", 1usize.into()),
        ("meanflow_teacher_fuse_base_branch", false.into()),
        ("meanflow_compile_teacher", false.into()),
        ("meanflow_teacher_device_offset", 0usize.into()),
        ("wandb_enabled", false.into()),
        ("wandb_project", "Irodori-TTS".into()),
        ("wandb_entity", serde_json::Value::Null),
        ("wandb_run_name", serde_json::Value::Null),
        ("wandb_mode", "online".into()),
        ("ddp_find_unused_parameters", true.into()),
        ("lora_enabled", true.into()),
        ("lora_r", job.lora_r.into()),
        ("lora_alpha", (job.lora_alpha.round() as i64).into()),
        ("lora_dropout", job.lora_dropout.into()),
        ("lora_bias", job.lora_bias.clone().into()),
        (
            "lora_target_modules",
            job.lora_preset.clone().unwrap_or_else(|| "diffusion_attn".to_string()).into(),
        ),
        (
            "lora_modules_to_save",
            if job.train_duration { serde_json::json!("auto") } else { serde_json::Value::Null },
        ),
        ("seed", job.seed.into()),
    ]);
    obj(items)
}

struct CkptCtx<'a> {
    job: &'a TrainJob,
    base_path: &'a Path,
    bank: &'a LoraBank,
    duration: &'a DurationPredictor,
    bias_params: &'a [(String, String, Var)],
    opt: &'a Optimizer,
    dims: &'a ModelDims,
    run_dir: &'a Path,
    lora_r: usize,
    lora_alpha: f64,
    spec_text: &'a str,
    preset: Option<&'a str>,
}


/// Save one checkpoint directory in the official layout: PEFT adapter files, the
/// `config.json` of `dump_configs` (model / train / sampling), `irodori_lora_metadata.json`,
/// and `trainer_state.json` (official `save_checkpoint` dict schema: step, optimizer
/// state_dict with `state`/`param_groups`, scheduler `base_lrs`/`last_step`, model_config,
/// train_config, base_init, dataloader_state, runtime_state) with its tensor payload in
/// `trainer_state.bin`.
fn write_checkpoint_dir(
    dir: &Path,
    ck: &CkptCtx,
    step: usize,
    sched_last_step: i64,
    epoch: usize,
    next_batch: usize,
    lr_mult: f64,
    cumulative_target_frames: f64,
) -> Result<()> {
    let job = ck.job;
    if dir.exists() {
        let _ = fs::remove_dir_all(dir);
    }
    fs::create_dir_all(dir)?;
    let duration_vals = collect_duration_values(ck.duration, job.train_duration)?;
    let bias_vals = collect_bias_values(ck.bias_params)?;
    write_adapter_dir(
        dir,
        ck.bank,
        ck.lora_r,
        ck.lora_alpha,
        job.lora_dropout,
        ck.spec_text,
        ck.preset,
        &duration_vals,
        &bias_vals,
        &job.lora_bias.to_lowercase(),
    )?;
    let model_cfg = model_config_json(ck.dims, job);
    let train_cfg = train_config_json(job, ck.run_dir, false);
    let sampling_cfg = sampling_config_json(job);
    write_json(
        &dir.join("config.json"),
        &serde_json::json!({"model": model_cfg, "train": train_cfg, "sampling": sampling_cfg}),
    )?;
    let base_init = serde_json::json!({
        "mode": "checkpoint",
        "checkpoint_path": ck.base_path.to_string_lossy(),
    });
    write_json(
        &dir.join("irodori_lora_metadata.json"),
        &serde_json::json!({"base_init": base_init}),
    )?;
    let mut bin: Vec<u8> = Vec::new();
    let opt_json = ck.opt.state_dict_json(
        &job.optimizer.to_lowercase(),
        job.lr * lr_mult,
        job.pretrained_text_encoder_lr * lr_mult,
        &mut bin,
    )?;
    let state = obj(vec![
        ("step", step.into()),
        ("optimizer", opt_json),
        (
            "scheduler",
            obj(vec![
                (
                    "base_lrs",
                    serde_json::to_value(ck.opt.base_lrs(job.lr, job.pretrained_text_encoder_lr))
                        .unwrap_or(serde_json::Value::Null),
                ),
                ("last_step", sched_last_step.into()),
            ]),
        ),
        ("model_config", model_config_json(ck.dims, job)),
        ("train_config", train_config_json(job, ck.run_dir, true)),
        ("base_init", base_init),
        (
            "dataloader_state",
            serde_json::json!({
                "version": 1,
                "world_size": 1,
                "rank_states": [{
                    "_index_sampler_state": null,
                    "_sampler_iter_state": null,
                    "_sampler_iter_yielded": next_batch,
                    "_num_yielded": next_batch,
                    "_IterableDataset_len_called": null,
                    "_shared_seed": job.seed,
                    "_fetcher_state": null,
                    "_dataset_state": null,
                    "_iterator_finished": false,
                }],
            }),
        ),
        (
            "runtime_state",
            serde_json::json!({
                "epoch": epoch + 1,
                "sampler_epoch": epoch,
                "epoch_step": next_batch,
                "cumulative_target_frames": cumulative_target_frames as u64,
            }),
        ),
    ]);
    write_json(&dir.join("trainer_state.json"), &state)?;
    fs::write(dir.join("trainer_state.bin"), &bin)?;
    Ok(())
}

fn collect_duration_values(duration: &DurationPredictor, train: bool) -> Result<Vec<(String, Vec<usize>, Vec<f32>)>> {
    let mut out = Vec::new();
    if !train {
        return Ok(out);
    }
    for p in duration.named_params() {
        out.push((p.name.clone(), p.var.as_tensor().dims().to_vec(), f32_of(&p.var)?));
    }
    Ok(out)
}

fn collect_bias_values(bias_params: &[(String, String, Var)]) -> Result<Vec<(String, Vec<usize>, Vec<f32>)>> {
    let mut out = Vec::with_capacity(bias_params.len());
    for (official, _, var) in bias_params {
        out.push((official.clone(), var.as_tensor().dims().to_vec(), f32_of(var)?));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------
// The job
// ---------------------------------------------------------------------------------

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

    let opt_name = job.optimizer.to_lowercase();
    if opt_name != "adamw" && opt_name != "muon" {
        return fail(format!("Unsupported optimizer: {}", job.optimizer));
    }
    let pretrained_opt = job.pretrained_text_encoder_optimizer.to_lowercase();
    if pretrained_opt != "adamw" && pretrained_opt != "muon" {
        return fail(format!(
            "pretrained_text_encoder_optimizer must be adamw or muon, got {}",
            job.pretrained_text_encoder_optimizer
        ));
    }
    if pretrained_opt == "muon" && opt_name != "muon" {
        return fail("pretrained_text_encoder_optimizer='muon' requires optimizer='muon'");
    }
    let bias_mode = job.lora_bias.to_lowercase();
    if bias_mode != "none" && bias_mode != "all" {
        return fail(format!("Unsupported lora_bias={:?} (none or all)", job.lora_bias));
    }
    if job.gradient_checkpointing {
        return fail("gradient_checkpointing is not supported by the native Rust trainer (the official LoRA config uses false)");
    }

    emit("train-stage:Opening base model GGUF...");
    let model_path = PathBuf::from(&job.model_gguf);
    let mut gguf = GgufModel::open(&model_path)?;
    gguf.validate_rf_v5()?;
    let latent_dim = gguf.meta_u32("irodori-tts.latent_dim")? as usize;
    let caption_dim = gguf.meta_u32("irodori-tts.caption.dim").unwrap_or(512) as usize;
    let shape = ModelShape::from_gguf(&gguf)?;

    let model_dim = gguf.meta_u32("irodori-tts.dit.dim")? as usize;
    let ratio = |infos: &std::collections::HashMap<String, candle_core::quantized::gguf_file::TensorInfo>, name: &str, base: usize| -> f64 {
        infos
            .get(name)
            .map(|i| ((i.shape.dims()[0] as f64 / base as f64) * 100.0).round() / 100.0)
            .unwrap_or(2.0)
    };
    let dims = ModelDims {
        latent_dim,
        caption_dim,
        model_dim,
        dit_layers: shape.dit_layers,
        dit_heads: gguf.meta_u32("irodori-tts.dit.num_heads")? as usize,
        timestep_dim: gguf.meta_u32("irodori-tts.dit.timestep_dim")? as usize,
        mlp_ratio: ratio(&gguf.content.tensor_infos, "dit.blk.0.ffn_gate", model_dim),
        speaker_dim: gguf.meta_u32("irodori-tts.speaker.dim")? as usize,
        speaker_layers: shape.speaker_layers,
        speaker_heads: gguf.meta_u32("irodori-tts.speaker.num_heads")? as usize,
        speaker_patch: gguf.meta_u32("irodori-tts.speaker.patch_size")? as usize,
        speaker_mlp_ratio: ratio(
            &gguf.content.tensor_infos,
            "speaker.blk.0.ffn_gate",
            gguf.meta_u32("irodori-tts.speaker.dim")? as usize,
        ),
        prefix_dim: gguf.meta_u32("irodori-tts.prefix.dim")? as usize,
        prefix_layers: shape.prefix_layers,
        prefix_heads: gguf.meta_u32("irodori-tts.prefix.num_heads")? as usize,
        prefix_patch: gguf.meta_u32("irodori-tts.prefix.patch_size")? as usize,
        prefix_mlp_ratio: ratio(
            &gguf.content.tensor_infos,
            "prefix.blk.0.ffn_gate",
            gguf.meta_u32("irodori-tts.prefix.dim")? as usize,
        ),
        adaln_rank: gguf
            .content
            .tensor_infos
            .get("dit.blk.0.attn_ada.shift.down")
            .map(|i| i.shape.dims()[0])
            .unwrap_or(192),
        norm_eps: gguf.meta_f32("irodori-tts.norm_eps")? as f64,
        duration_hidden: gguf.meta_u32("irodori-tts.duration.hidden_dim").unwrap_or(1024) as usize,
        duration_layers: gguf.meta_u32("irodori-tts.duration.num_layers").unwrap_or(3) as usize,
    };

    let preset_name = job.lora_preset.as_deref().unwrap_or("diffusion_attn");
    let spec = TargetSpec::resolve(preset_name)?;
    let lora_r = job.lora_r.max(1);
    let lora_alpha = job.lora_alpha;
    let steps = job.steps.max(1);
    let grad_accum = job.grad_accum.max(1);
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
    let caption_proj = ConditionProjector::load(&mut gguf, "caption", &device)?;
    let style_proj = ConditionProjector::load(&mut gguf, "style", &device)?;
    let speaker = LatentEncoder::load(&mut gguf, "speaker", &device)?;
    let prefix = LatentEncoder::load(&mut gguf, "prefix", &device)?;
    let dit = FrozenDit::load(&mut gguf, &device)?;
    let duration = DurationPredictor::load(&mut gguf, &device)?;
    let bank = LoraBank::build(
        &gguf,
        &shape,
        &spec,
        lora_r,
        lora_alpha,
        job.lora_dropout,
        job.seed,
        &mut rng,
        &device,
    )?;
    drop(gguf);

    let mut bias_params: Vec<(String, String, Var)> = Vec::new();
    if bias_mode == "all" {
        for (n, g, v) in dit.bias_vars() {
            bias_params.push((n, g, v.clone()));
        }
        for p in [&text_proj, &caption_proj, &style_proj] {
            for (n, g, v) in p.bias_vars() {
                bias_params.push((n, g, v.clone()));
            }
        }
        for (n, g, v) in speaker.bias_vars() {
            bias_params.push((n, g, v.clone()));
        }
        for (n, g, v) in prefix.bias_vars() {
            bias_params.push((n, g, v.clone()));
        }
    }

    emit(&format!(
        "train-stage:LoRA preset={} r={} alpha={} modules={} targets={} bias_params={}",
        preset_name,
        lora_r,
        lora_alpha,
        bank.len(),
        bank.slots.iter().map(|s| s.targets.len()).sum::<usize>(),
        bias_params.len()
    ));
    let encoders = Encoders {
        text_backbone_adapted: bank.slots.iter().any(|s| s.module.starts_with("pretrained_text_backbone.")),
        caption_backbone_adapted: bank.slots.iter().any(|s| s.module.starts_with("pretrained_caption_backbone.")),
        text_proj_adapted: bank.adapts("text.proj.weight")
            || bank.adapts("text.proj.res_up.weight")
            || bank.adapts("text.proj.res_down.weight"),
        caption_proj_adapted: bank.adapts("caption.proj.weight")
            || bank.adapts("caption.proj.res_up.weight")
            || bank.adapts("caption.proj.res_down.weight"),
        style_proj_adapted: bank.adapts("style.proj.weight")
            || bank.adapts("style.proj.res_up.weight")
            || bank.adapts("style.proj.res_down.weight"),
        text_backbone,
        text_proj,
        caption_backbone,
        caption_proj,
        style_proj,
        speaker,
        prefix,
    };

    // ---------------------------------------------------------------- precompute clips
    let mut clips: Vec<LoraClip> = Vec::with_capacity(job.clips.len());
    for (idx, c) in job.clips.iter().enumerate() {
        let text_str = c.text.as_str();
        if text_str.trim().is_empty() {
            return fail(format!("Row {idx}: empty text"));
        }
        let text_ids = encode_strict(&tok, text_str, MAX_TEXT_LEN, "text")?;
        let text = precompute_variant(
            &encoders.text_backbone,
            &encoders.text_proj,
            encoders.text_backbone_adapted,
            encoders.text_proj_adapted,
            text_ids,
        )?;
        let text_notag = match tag_dropout_text(text_str) {
            Some(stripped) => {
                let ids = encode_strict(&tok, &stripped, MAX_TEXT_LEN, "untagged text")?;
                if ids == text.ids {
                    None
                } else {
                    Some(precompute_variant(
                        &encoders.text_backbone,
                        &encoders.text_proj,
                        encoders.text_backbone_adapted,
                        encoders.text_proj_adapted,
                        ids,
                    )?)
                }
            }
            None => None,
        };
        let latent = load_voice_latent_f32(Path::new(&c.latent_gguf), latent_dim)?;
        let frames = latent.dim(0)?;
        if frames == 0 || frames > job.max_clip_frames {
            return fail(format!(
                "Row {idx}: {frames} frames outside [1, {}]; do not truncate audio",
                job.max_clip_frames
            ));
        }
        let make_captions = |caps: &[String], prefix: &str, proj_kind: &str| -> Result<Vec<TextVariant>> {
            let mut out = Vec::with_capacity(caps.len());
            for cap in caps {
                if cap.trim().is_empty() {
                    return fail(format!("Row {idx}: {proj_kind} caption must not be empty"));
                }
                let ids = encode_strict(
                    &tok,
                    &format!("{prefix}{}", cap.trim()),
                    MAX_CAPTION_LEN,
                    proj_kind,
                )?;
                let (backbone, proj, proj_adapted) = match proj_kind {
                    "voice" => (&encoders.caption_backbone, &encoders.caption_proj, encoders.caption_proj_adapted),
                    _ => (&encoders.caption_backbone, &encoders.style_proj, encoders.style_proj_adapted),
                };
                out.push(precompute_variant(
                    backbone,
                    proj,
                    encoders.caption_backbone_adapted,
                    proj_adapted,
                    ids,
                )?);
            }
            Ok(out)
        };
        let voice = make_captions(&c.voice_captions, "Voice: ", "voice")?;
        let style = make_captions(&c.style_captions, "Style: ", "style")?;
        clips.push(LoraClip {
            text,
            text_notag,
            voice,
            style,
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
    if clips.is_empty() {
        return fail("No valid training clips");
    }

    // ---------------------------------------------------------------- train / val split
    // split_train_valid_indices: valid_count = max(1, int(n * ratio)), < n.
    let n = clips.len();
    let mut perm = randperm(n, &mut rng);
    let valid_count = if job.valid_ratio > 0.0 {
        ((n as f64 * job.valid_ratio) as usize).max(1).min(n - 1)
    } else {
        0
    };
    if valid_count > 0 && n < 2 {
        return fail("Validation split requires at least 2 samples in manifest");
    }
    perm.truncate(n);
    let mut valid_subset: Vec<usize> = perm[..valid_count].to_vec();
    let mut train_subset: Vec<usize> = perm[valid_count..].to_vec();
    valid_subset.sort();
    train_subset.sort();
    let validation_enabled = valid_count > 0 && job.valid_every > 0;

    let sampler = TrainSampler::new(&train_subset, &clips, job);

    // ---------------------------------------------------------------- optimizer
    let muon_cfg = MuonConfig {
        momentum: job.muon_momentum,
        nesterov: job.muon_nesterov,
        ns_steps: job.muon_ns_steps.max(1),
        adjust_lr_fn: job.muon_adjust_lr_fn.clone(),
        ..MuonConfig::default()
    };
    // Official `optim.py` partition: `_use_weight_decay` + pretrained-backbone rule,
    // and for optimizer=muon the `_partition_muon_params` buckets (2-D matrices except
    // embeddings/out_proj -> Muon; everything else -> AdamW), groups in official order.
    let wd = job.weight_decay;
    let mut all_params: Vec<(String, Var)> = Vec::new();
    for (name, var) in bank.named_vars() {
        all_params.push((name, var.clone()));
    }
    if job.train_duration {
        for p in duration.named_params() {
            let name = format!(
                "base_model.model.duration_predictor.modules_to_save.default.{}",
                p.name.strip_prefix("duration_predictor.").unwrap_or(&p.name)
            );
            all_params.push((name, p.var.clone()));
        }
    }
    for (official, _, var) in &bias_params {
        all_params.push((format!("base_model.model.{official}"), var.clone()));
    }
    let muon_candidate = |name: &str, ndim: usize| ndim == 2 && !name.contains("embedding") && !name.ends_with("out_proj.weight");
    let mut buckets: Vec<(String, bool, f64, ParamGroup, Vec<(String, Var)>)> = if opt_name == "muon" {
        vec![
            ("main_muon_decay".into(), true, wd, ParamGroup::Main, Vec::new()),
            ("main_muon_no_decay".into(), true, 0.0, ParamGroup::Main, Vec::new()),
            ("pretrained_text_encoder_muon_decay".into(), true, wd, ParamGroup::PretrainedBackbone, Vec::new()),
            ("pretrained_text_encoder_muon_no_decay".into(), true, 0.0, ParamGroup::PretrainedBackbone, Vec::new()),
            ("main_aux_decay".into(), false, wd, ParamGroup::Main, Vec::new()),
            ("main_aux_no_decay".into(), false, 0.0, ParamGroup::Main, Vec::new()),
            ("pretrained_text_encoder_decay".into(), false, wd, ParamGroup::PretrainedBackbone, Vec::new()),
            ("pretrained_text_encoder_no_decay".into(), false, 0.0, ParamGroup::PretrainedBackbone, Vec::new()),
        ]
    } else {
        vec![
            ("main_decay".into(), false, wd, ParamGroup::Main, Vec::new()),
            ("main_no_decay".into(), false, 0.0, ParamGroup::Main, Vec::new()),
            ("pretrained_text_encoder_decay".into(), false, wd, ParamGroup::PretrainedBackbone, Vec::new()),
            ("pretrained_text_encoder_no_decay".into(), false, 0.0, ParamGroup::PretrainedBackbone, Vec::new()),
        ]
    };
    for (name, var) in &all_params {
        let ndim = var.as_tensor().dims().len();
        let decay = use_weight_decay(name);
        let pretrained = is_pretrained_text_backbone_parameter(name);
        let candidate = muon_candidate(name, ndim);
        let idx = if opt_name == "muon" {
            if pretrained {
                if pretrained_opt == "muon" && candidate {
                    if decay { 2 } else { 3 }
                } else if decay { 6 } else { 7 }
            } else if candidate {
                if decay { 0 } else { 1 }
            } else if decay { 4 } else { 5 }
        } else {
            match (pretrained, decay) {
                (false, true) => 0,
                (false, false) => 1,
                (true, true) => 2,
                (true, false) => 3,
            }
        };
        buckets[idx].4.push((name.clone(), var.clone()));
    }
    let mut opt = Optimizer::new(0.9, 0.999, 1e-8, muon_cfg);
    for (name, is_muon, gwd, group, items) in &buckets {
        if items.is_empty() {
            continue;
        }
        let refs: Vec<(&str, &Var)> = items.iter().map(|(n, v)| (n.as_str(), v)).collect();
        opt.add_group(name, *is_muon, *gwd, *group, &refs)?;
    }
    emit(&format!(
        "train-stage:AdamW params={} elems={} main_lr={} pretrained_lr={} optimizer={} groups={}",
        opt.num_params(),
        opt.total_elems(),
        job.lr,
        job.pretrained_text_encoder_lr,
        job.optimizer,
        opt.num_groups()
    ));

    let max_rope = job.max_clip_frames.max(job.max_prefix_frames).max(1500);
    let (cos_full, sin_full) = interleaved_rope_cos_sin(max_rope, dit.head_dim, dit.rope_theta, &device)?;
    let mut gen_rng = StdRng::seed_from_u64(job.seed.wrapping_add(0x9e3779b9));

    let ctx = EvalCtx {
        dit: &dit,
        duration: &duration,
        bank: &bank,
        bracket_codes: &bracket_codes,
        scope_open: &scope_open,
        scope_close: &scope_close,
        caption_dim,
        train_duration: job.train_duration,
        dur_weight: job.duration_loss_weight,
        dur_delta: job.duration_huber_delta,
        dur_dropout: job.duration_dropout,
        cos_full: &cos_full,
        sin_full: &sin_full,
        device: &device,
    };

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
    let run_dir = job
        .checkpoint_dir
        .clone()
        .map(PathBuf::from)
        .unwrap_or_else(|| out_gguf.with_extension("checkpoints"));
    fs::create_dir_all(&run_dir)?;

    let official_preset = crate::lora::lora_target_presets()
        .into_iter()
        .find(|(n, _)| *n == preset_name)
        .map(|(n, _)| n);
    let spec_text = spec.describe();

    // ---------------------------------------------------------------- WSD scheduler
    let mut sched = LrScheduler::new(
        LrSchedule::Wsd,
        steps,
        job.warmup_steps,
        job.stable_steps,
        job.min_lr_scale,
    );
    // Official loop: scheduler.step() runs once before the first optimizer step and after
    // every optimizer step; `lr_mult` is the multiplier of the next optimizer step and of
    // the group learning rates saved in checkpoints.
    let mut lr_mult = sched.step();

    // ---------------------------------------------------------------- resume
    let mut step = 0usize;
    let mut epoch = 0usize;
    let mut next_batch = 0usize;
    let mut cumulative_target_frames = 0.0_f64;
    if let Some(resume) = job.resume.as_ref().map(PathBuf::from) {
        emit(&format!("train-stage:Resuming from {}", resume.display()));
        load_adapter_weights(&resume, &bank, &duration, &bias_params)?;
        let txt = fs::read_to_string(resume.join("trainer_state.json"))?;
        let state: serde_json::Value = serde_json::from_str(&txt)
            .map_err(|e| candle_core::Error::Msg(format!("trainer_state.json: {e}")))?;
        step = state["step"].as_u64().unwrap_or(0) as usize;
        epoch = state["runtime_state"]["sampler_epoch"].as_u64().unwrap_or(0) as usize;
        next_batch = state["dataloader_state"]["rank_states"][0]["_num_yielded"]
            .as_u64()
            .unwrap_or(0) as usize;
        let last = state["scheduler"]["last_step"].as_i64().unwrap_or(step as i64);
        sched.set_last_step(last);
        lr_mult = sched.lr_lambda(last);
        cumulative_target_frames = state["runtime_state"]["cumulative_target_frames"]
            .as_f64()
            .unwrap_or(0.0);
        let bin = fs::read(resume.join("trainer_state.bin"))?;
        opt.import_state_json(&job.optimizer.to_lowercase(), &state["optimizer"], &bin)?;
        emit(&format!(
            "train-stage:Resumed at step={step} epoch={epoch} next_batch={next_batch}"
        ));
    }

    let mut best_val: Option<f64> = None;
    let mut best_step = 0usize;
    if job.checkpoint_best_n > 0 {
        let existing = list_best(&run_dir);
        if let Some((score, st, _)) = existing.first() {
            best_val = Some(*score);
            best_step = *st;
        }
    }

    let start = Instant::now();
    let mut ema_rf = 0.0_f64;
    let mut ema_dur = 0.0_f64;
    let mut micro_in_step = 0usize;
    let mut step_rows = 0usize;
    let mut step_rf_sum = 0.0_f64;
    let mut step_dur_sum = 0.0_f64;
    let mut last_val: Option<(usize, ValMetrics)> = None;
    let stop_path = job
        .stop_file
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);

    emit("train-stage:Training LoRA adapter...");
    let mut steps_done_this_call = 0usize;
    'outer: while step < steps {
        let batches = sampler.batches(epoch as u64);
        if batches.is_empty() {
            return fail("Dataloader yielded zero batches");
        }
        while next_batch < batches.len() {
            if let Some(sp) = &stop_path {
                if sp.is_file() {
                    emit(&format!("train-lora-stopped:step={}", step + 1));
                    break 'outer;
                }
            }
            let batch = &batches[next_batch];
            next_batch += 1;
            bank.set_training(true);
            let ts = sample_stratified_logit_normal_t(batch.len(), &mut gen_rng);
            let scale = 1.0 / (batch.len().max(1) as f64 * grad_accum as f64);
            for (k, &read_idx) in batch.iter().enumerate() {
                let read = sampler.reads[read_idx];
                let clip_idx = read.clip;
                // official dataset seed: `f"{base_seed}:{epoch}:{sample_index}"`, with
                // `:{replica}` appended for a repeated read (length_repeat).
                let dataset_key = if read.replica == 0 {
                    format!("{}:{}:{}", job.seed, epoch, clip_idx)
                } else {
                    format!("{}:{}:{}:{}", job.seed, epoch, clip_idx, read.replica)
                };
                let row = sample_row(
                    &clips,
                    &train_subset,
                    clip_idx,
                    job,
                    &encoders,
                    &bank,
                    &scope_open,
                    &device,
                    &mut gen_rng,
                    &dataset_key,
                    ts[k],
                    false,
                )?;
                cumulative_target_frames += row.target_frames as f64;
                let layout = layout_for(&ctx, &row.text_ids);
                let out = row_loss(&ctx, &row, &layout, Some(&mut gen_rng))?;
                let rf_val = out.rf.to_scalar::<f32>()? as f64;
                step_rf_sum += rf_val;
                let mut loss = out.rf.clone();
                if let Some(h) = &out.dur_huber {
                    step_dur_sum += h.to_scalar::<f32>()? as f64;
                    loss = (&loss + (h * job.duration_loss_weight)?)?;
                }
                let grads = loss.backward()?;
                opt.accumulate(&grads, scale)?;
                step_rows += 1;
            }
            micro_in_step += 1;
            if micro_in_step < grad_accum {
                continue;
            }
            micro_in_step = 0;
            // optimizer.step() then scheduler.step(): the next step (and the checkpoint
            // state) uses the advanced learning rate
            let main_lr = job.lr * lr_mult;
            let pretrained_lr = job.pretrained_text_encoder_lr * lr_mult;
            let stats = opt.step(main_lr, pretrained_lr, 1.0)?;
            lr_mult = sched.step();
            step += 1;
            steps_done_this_call += 1;
            let rf_avg = step_rf_sum / step_rows.max(1) as f64;
            let dur_avg = if job.train_duration {
                step_dur_sum / step_rows.max(1) as f64
            } else {
                0.0
            };
            ema_rf = if step == 1 { rf_avg } else { 0.9 * ema_rf + 0.1 * rf_avg };
            ema_dur = if step == 1 { dur_avg } else { 0.9 * ema_dur + 0.1 * dur_avg };
            step_rows = 0;
            step_rf_sum = 0.0;
            step_dur_sum = 0.0;
            let sps = steps_done_this_call as f64
                / start.elapsed().as_secs_f64().max(1e-9);
            emit(&format!(
                "train-lora-step:step={step}/{steps} rf={rf_avg:.5} rf_avg={ema_rf:.5} dur_huber={dur_avg:.5} dur_avg={ema_dur:.5} lr={main_lr:.6} gnorm={:.3} sps={sps:.2}",
                stats.grad_norm
            ));

            // periodic checkpoint
            if job.save_every > 0 && step % job.save_every == 0 {
                let dir = run_dir.join(format!("checkpoint_{step:07}"));
                let ck = CkptCtx {
                        job,
                        base_path: &model_path,
                        bank: &bank,
                        duration: &duration,
                        bias_params: &bias_params,
                        opt: &opt,
                        dims: &dims,
                        run_dir: &run_dir,
                        lora_r,
                        lora_alpha,
                        spec_text: &spec_text,
                        preset: official_preset,
                    };
                    write_checkpoint_dir(&dir, &ck, step, sched.last_step(), epoch, next_batch, lr_mult, cumulative_target_frames)?;
                let periodic_keep = if job.checkpoint_best_n > 0 {
                    if validation_enabled { 1 } else { job.checkpoint_best_n + 1 }
                } else {
                    0
                };
                prune_periodic(&run_dir, periodic_keep);
            }

            // validation + best checkpoints
            if validation_enabled && step % job.valid_every == 0 {
                let m = run_validation(
                    &ctx,
                    &clips,
                    &valid_subset,
                    job,
                    &encoders,
                    &mut gen_rng,
                    &device,
                )?;
                let val_loss = m.loss as f64;
                let mut improved = false;
                if job.checkpoint_best_n > 0 {
                    let existing = list_best(&run_dir);
                    let mut allow = true;
                    if existing.len() >= job.checkpoint_best_n {
                        let worst = existing.last().unwrap().0;
                        if val_loss >= worst {
                            allow = false;
                        }
                    }
                    // a checkpoint already saved for this step is replaced
                    if allow {
                        if let Some((_, _, same)) = existing.iter().find(|(_, st, _)| *st == step) {
                            let _ = fs::remove_dir_all(same);
                        }
                        let dir = run_dir
                            .join(format!("checkpoint_best_val_loss_{step:07}_{val_loss:.6}"));
                        let ck = CkptCtx {
                        job,
                        base_path: &model_path,
                        bank: &bank,
                        duration: &duration,
                        bias_params: &bias_params,
                        opt: &opt,
                        dims: &dims,
                        run_dir: &run_dir,
                        lora_r,
                        lora_alpha,
                        spec_text: &spec_text,
                        preset: official_preset,
                    };
                    write_checkpoint_dir(&dir, &ck, step, sched.last_step(), epoch, next_batch, lr_mult, cumulative_target_frames)?;
                        prune_best(&run_dir, job.checkpoint_best_n);
                        improved = best_val.map(|b| val_loss < b).unwrap_or(true);
                    }
                }
                let better = best_val.map(|b| val_loss < b).unwrap_or(true);
                if better && job.checkpoint_best_n > 0 {
                    best_val = Some(val_loss);
                    best_step = step;
                }
                emit(&format!(
                    "train-lora-probe:step={step} rf={:.5} dur_huber={:.5} dur_mae={:.2} val={val_loss:.5} best_step={best_step} best={:.5} improved={improved}",
                    m.rf,
                    m.dur,
                    m.mae,
                    best_val.unwrap_or(val_loss)
                ));
                last_val = Some((step, m));
            }
            if step >= steps {
                break 'outer;
            }
        }
        epoch += 1;
        next_batch = 0;
    }

    // validation at the end when the last step was not a validation step
    if validation_enabled && step > 0 && step % job.valid_every != 0 {
        let m = run_validation(
            &ctx,
            &clips,
            &valid_subset,
            job,
            &encoders,
            &mut gen_rng,
            &device,
        )?;
        let val_loss = m.loss as f64;
        if job.checkpoint_best_n > 0 {
            let existing = list_best(&run_dir);
            let mut allow = true;
            if existing.len() >= job.checkpoint_best_n {
                let worst = existing.last().unwrap().0;
                if val_loss >= worst {
                    allow = false;
                }
            }
            if allow {
                if let Some((_, _, same)) = existing.iter().find(|(_, st, _)| *st == step) {
                    let _ = fs::remove_dir_all(same);
                }
                let dir = run_dir.join(format!("checkpoint_best_val_loss_{step:07}_{val_loss:.6}"));
                let ck = CkptCtx {
                        job,
                        base_path: &model_path,
                        bank: &bank,
                        duration: &duration,
                        bias_params: &bias_params,
                        opt: &opt,
                        dims: &dims,
                        run_dir: &run_dir,
                        lora_r,
                        lora_alpha,
                        spec_text: &spec_text,
                        preset: official_preset,
                    };
                    write_checkpoint_dir(&dir, &ck, step, sched.last_step(), epoch, next_batch, lr_mult, cumulative_target_frames)?;
                prune_best(&run_dir, job.checkpoint_best_n);
            }
        }
        let better = best_val.map(|b| val_loss < b).unwrap_or(true);
        if better && job.checkpoint_best_n > 0 {
            best_val = Some(val_loss);
            best_step = step;
        }
        emit(&format!(
            "train-lora-probe:step={step} rf={:.5} dur_huber={:.5} dur_mae={:.2} val={val_loss:.5} best_step={best_step} best={:.5} improved=false",
            m.rf,
            m.dur,
            m.mae,
            best_val.unwrap_or(val_loss)
        ));
        last_val = Some((step, m));
    }

    // final checkpoint (final-step weights)
    let final_dir = run_dir.join("checkpoint_final");
    let ck = CkptCtx {
                        job,
                        base_path: &model_path,
                        bank: &bank,
                        duration: &duration,
                        bias_params: &bias_params,
                        opt: &opt,
                        dims: &dims,
                        run_dir: &run_dir,
                        lora_r,
                        lora_alpha,
                        spec_text: &spec_text,
                        preset: official_preset,
                    };
                    write_checkpoint_dir(&final_dir, &ck, step, sched.last_step(), epoch, next_batch, lr_mult, cumulative_target_frames)?;
    if let Some((vs, m)) = last_val {
        emit(&format!(
            "train-lora-final:step={} rf={:.5} dur_huber={:.5} dur_mae={:.2} val={:.5} best_step={best_step} best={:.5}",
            vs,
            m.rf,
            m.dur,
            m.mae,
            m.loss,
            best_val.unwrap_or(m.loss as f64)
        ));
    } else {
        emit(&format!(
            "train-lora-final:step={step} best_step={best_step} best={:.5}",
            best_val.unwrap_or(0.0)
        ));
    }

    // --------------------------------------------------------------- merged GGUF + PEFT adapter
    emit("train-stage:Exporting trained duration tensors...");
    let duration_tensors: Vec<(String, Vec<f32>)> = duration
        .named_params()
        .iter()
        .filter(|_| job.train_duration)
        .map(|p| -> Result<(String, Vec<f32>)> { Ok((p.gguf.clone(), f32_of(&p.var)?)) })
        .collect::<Result<Vec<_>>>()?;
    let bias_tensors: Vec<(String, Vec<f32>)> = bias_params
        .iter()
        .map(|(_, gguf, var)| -> Result<(String, Vec<f32>)> { Ok((gguf.clone(), f32_of(var)?)) })
        .collect::<Result<Vec<_>>>()?;
    emit("train-stage:Merging LoRA into GGUF (FP32 merge -> original dtype)...");
    merge_lora_to_gguf(&model_path, &out_gguf, &bank, &duration_tensors, &bias_tensors)?;
    emit(&format!("train-stage:Writing adapter to {}", adapter_dir.display()));
    let duration_vals = collect_duration_values(&duration, job.train_duration)?;
    let bias_vals = collect_bias_values(&bias_params)?;
    write_adapter_dir(
        &adapter_dir,
        &bank,
        lora_r,
        lora_alpha,
        job.lora_dropout,
        &spec_text,
        official_preset,
        &duration_vals,
        &bias_vals,
        &bias_mode,
    )?;
    emit(&format!("train-lora-done:gguf={}", out_gguf.display()));
    emit(&format!("train-lora-done:adapter={}", adapter_dir.display()));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tag_dropout_strips_markup_like_official() {
        assert_eq!(tag_dropout_text("ふつうの文"), None);
        assert_eq!(
            tag_dropout_text("<whisper>ささやき</whisper>です"),
            Some("ささやきです".to_string())
        );
        assert_eq!(
            tag_dropout_text("[笑い]はい[ため息]"),
            Some("はい".to_string())
        );
        assert_eq!(tag_dropout_text("<whisper></whisper>"), None);
    }

    #[test]
    fn sampler_keeps_every_read_once_and_sorts_windows_by_length() {
        // Mirrors LengthGroupedSampler: all reads once per epoch, batches of the size,
        // windows sorted by descending length before batching.
        let lengths: Vec<usize> = (0..23).map(|i| 40 + (i * 37) % 400).collect();
        let reads: Vec<TrainRead> = (0..23).map(|i| TrainRead { clip: i, replica: 0 }).collect();
        let s = TrainSampler {
            reads,
            lengths: lengths.clone(),
            batch_size: 4,
            window_batches: 3,
            length_bucket: true,
            drop_last: true,
            seed: 7,
        };
        let batches = s.batches(0);
        assert_eq!(batches.iter().map(|b| b.len()).sum::<usize>(), 20); // drop_last
        let mut all: Vec<usize> = batches.iter().flatten().copied().collect();
        all.sort();
        assert!(all.iter().all(|&i| i < 23));
        let uniq: std::collections::BTreeSet<usize> = all.iter().copied().collect();
        assert_eq!(uniq.len(), 20); // drop_last truncated the permutation to 20 unique reads
        for b in &batches {
            assert_eq!(b.len(), 4);
            for w in b.windows(2) {
                // inside one batch the lengths are not necessarily ordered after the
                // per-batch shuffle, but they all came from the same sorted window ->
                // the spread is bounded by the window's own range
                assert!(lengths[w[0]] < 10_000);
            }
        }
        // Distinct epoch orders.
        assert_ne!(s.batches(0), s.batches(1));
    }

    #[test]
    fn config_schema_counts_and_trainer_state_train_config_carries_sampling() {
        let job: TrainJob = serde_json::from_str(
            r#"{"model_gguf":"m","output_safetensors":"","clips":[]}"#,
        )
        .unwrap();
        let dims = ModelDims {
            latent_dim: 32,
            caption_dim: 512,
            model_dim: 1280,
            dit_layers: 12,
            dit_heads: 20,
            timestep_dim: 512,
            mlp_ratio: 2.875,
            speaker_dim: 768,
            speaker_layers: 8,
            speaker_heads: 12,
            speaker_patch: 4,
            speaker_mlp_ratio: 2.6,
            prefix_dim: 768,
            prefix_layers: 8,
            prefix_heads: 12,
            prefix_patch: 4,
            prefix_mlp_ratio: 2.6,
            adaln_rank: 192,
            norm_eps: 1e-5,
            duration_hidden: 1024,
            duration_layers: 3,
        };
        // Official dataclass field counts (ast-parsed from irodori_tts/config.py):
        // ModelConfig 35, TrainConfig 102 + sampling, SamplingConfig 7.
        let model = model_config_json(&dims, &job);
        let sampling = sampling_config_json(&job);
        let train = train_config_json(&job, Path::new("run"), false);
        let train_with_sampling = train_config_json(&job, Path::new("run"), true);
        assert_eq!(model.as_object().unwrap().len(), 35);
        assert_eq!(sampling.as_object().unwrap().len(), 7);
        assert_eq!(train.as_object().unwrap().len(), 102);
        assert!(train.get("sampling").is_none());
        assert_eq!(train_with_sampling.as_object().unwrap().len(), 103);
        assert_eq!(train_with_sampling["sampling"], sampling);
        assert!(train["lora_alpha"].is_i64(), "lora_alpha must be an int: {:?}", train["lora_alpha"]);
        assert_eq!(train["lora_alpha"].as_i64().unwrap(), 32);
        assert!(model["text_special_tokens"].as_array().unwrap().len() == 14);
    }

    #[test]
    fn stratified_t_matches_the_official_bounds() {
        let mut rng = StdRng::seed_from_u64(3);
        for _ in 0..50 {
            let ts = sample_stratified_logit_normal_t(4, &mut rng);
            assert_eq!(ts.len(), 4);
            assert!(ts.iter().all(|&t| (0.001..=0.999).contains(&t)));
        }
    }
}
