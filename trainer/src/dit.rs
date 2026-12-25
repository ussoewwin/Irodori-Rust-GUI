use std::fs;
use std::path::Path;

use candle_core::{DType, Device, Result, Tensor, Var, D};
use candle_nn::ops::{sigmoid, silu};

use crate::gguf_loader::GgufModel;
use crate::lora::LoraBank;

struct AdaPart {
    down_t: Tensor,
    up_w_t: Tensor,
    up_b: Var,
    down_name: String,
    up_name: String,
}

struct AdaLN {
    shift: AdaPart,
    scale: AdaPart,
    gate: AdaPart,
}

/// GGUF tensor names of the LoRA targets of one diffusion block.
struct BlockNames {
    wq: String,
    wk: String,
    wv: String,
    wo: String,
    gate: String,
    wk_text: String,
    wv_text: String,
    wk_speaker: String,
    wv_speaker: String,
    wk_caption: String,
    wv_caption: String,
    wk_style: String,
    wv_style: String,
    wk_prefix: String,
    wv_prefix: String,
    ffn_gate: String,
    ffn_up: String,
    ffn_down: String,
}

struct DitBlock {
    attn_ada: AdaLN,
    ffn_ada: AdaLN,
    wq_t: Tensor,
    wk_t: Tensor,
    wv_t: Tensor,
    wo_t: Tensor,
    gate_t: Tensor,
    wk_text_t: Tensor,
    wv_text_t: Tensor,
    wk_speaker_t: Tensor,
    wv_speaker_t: Tensor,
    wk_caption_t: Tensor,
    wv_caption_t: Tensor,
    wk_style_t: Tensor,
    wv_style_t: Tensor,
    wk_prefix_t: Tensor,
    wv_prefix_t: Tensor,
    q_norm: Tensor,
    k_norm: Tensor,
    ffn_gate_t: Tensor,
    ffn_up_t: Tensor,
    ffn_down_t: Tensor,
    names: BlockNames,
}

/// Optional per-row condition states (None = the row does not have, or dropped, the
/// condition: an all-False mask row of the official `Conditions`).
pub struct CondInputs<'a> {
    pub text: Option<&'a Tensor>,    // [1, L, 512]
    pub speaker: Option<&'a Tensor>, // [1, T, 768]
    pub voice: Option<&'a Tensor>,   // [1, V, 512]  (Voice caption)
    pub style: Option<&'a Tensor>,   // [1, S, 512]  (Style caption)
    pub prefix: Option<&'a Tensor>,  // [1, P, 768]  (preceding audio patches)
    pub prefix_positions: Option<&'a [u32]>,
    pub target_start: usize,
}

/// Frozen 12-layer Irodori-TTS v5 RF DiT (1:1 port of `speech.cpp/dit.cpp` and of the
/// official `model.py`); every linear reads its optional LoRA delta through a `LoraBank`.
pub struct FrozenDit {
    cond_t: [Tensor; 3],
    cond_names: [&'static str; 3],
    in_proj_w_t: Tensor,
    in_proj_b: Var,
    blocks: Vec<DitBlock>,
    out_norm: Tensor,
    out_proj_w_t: Tensor,
    out_proj_b: Var,
    pub dim: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub timestep_dim: usize,
    pub rope_theta: f64,
    pub eps: f64,
    pub device: Device,
}

fn load_ada_part(m: &mut GgufModel, prefix: &str, device: &Device) -> Result<AdaPart> {
    Ok(AdaPart {
        down_t: m.load_f32(&format!("{prefix}.down"), device)?.t()?.contiguous()?,
        up_w_t: m.load_f32(&format!("{prefix}.up.weight"), device)?.t()?.contiguous()?,
        up_b: Var::from_tensor(&m.load_f32(&format!("{prefix}.up.bias"), device)?)?,
        down_name: format!("{prefix}.down"),
        up_name: format!("{prefix}.up.weight"),
    })
}

fn load_adaln(m: &mut GgufModel, prefix: &str, device: &Device) -> Result<AdaLN> {
    Ok(AdaLN {
        shift: load_ada_part(m, &format!("{prefix}.shift"), device)?,
        scale: load_ada_part(m, &format!("{prefix}.scale"), device)?,
        gate: load_ada_part(m, &format!("{prefix}.gate"), device)?,
    })
}

/// `x @ W^T (+ LoRA delta)`.
fn lin(lora: Option<&LoraBank>, x: &Tensor, name: &str, w_t: &Tensor) -> Result<Tensor> {
    match lora {
        Some(bank) => bank.apply(x, name, w_t),
        None => x.broadcast_matmul(w_t),
    }
}

impl FrozenDit {
    pub fn load(m: &mut GgufModel, device: &Device) -> Result<Self> {
        let dim = m.meta_u32("irodori-tts.dit.dim")? as usize;
        let heads = m.meta_u32("irodori-tts.dit.num_heads")? as usize;
        let layers = m.meta_u32("irodori-tts.dit.num_layers")? as usize;
        let timestep_dim = m.meta_u32("irodori-tts.dit.timestep_dim")? as usize;
        let eps = m.meta_f32("irodori-tts.norm_eps")? as f64;
        let rope_theta = m.meta_f32("irodori-tts.rope_theta")? as f64;

        let cond0_t = m.load_f32("dit.cond.0", device)?.t()?.contiguous()?;
        let cond1_t = m.load_f32("dit.cond.1", device)?.t()?.contiguous()?;
        let cond2_t = m.load_f32("dit.cond.2", device)?.t()?.contiguous()?;
        let in_proj_w_t = m.load_f32("dit.in_proj.weight", device)?.t()?.contiguous()?;
        let in_proj_b = Var::from_tensor(&m.load_f32("dit.in_proj.bias", device)?)?;

        let mut blocks = Vec::with_capacity(layers);
        for i in 0..layers {
            let p = format!("dit.blk.{i}.");
            let n = |s: &str| format!("{p}{s}");
            blocks.push(DitBlock {
                attn_ada: load_adaln(m, &format!("{p}attn_ada"), device)?,
                ffn_ada: load_adaln(m, &format!("{p}ffn_ada"), device)?,
                wq_t: m.load_f32(&n("attn_q"), device)?.t()?.contiguous()?,
                wk_t: m.load_f32(&n("attn_k"), device)?.t()?.contiguous()?,
                wv_t: m.load_f32(&n("attn_v"), device)?.t()?.contiguous()?,
                wo_t: m.load_f32(&n("attn_o"), device)?.t()?.contiguous()?,
                gate_t: m.load_f32(&n("attn_gate"), device)?.t()?.contiguous()?,
                wk_text_t: m.load_f32(&n("attn_k_text"), device)?.t()?.contiguous()?,
                wv_text_t: m.load_f32(&n("attn_v_text"), device)?.t()?.contiguous()?,
                wk_speaker_t: m.load_f32(&n("attn_k_speaker"), device)?.t()?.contiguous()?,
                wv_speaker_t: m.load_f32(&n("attn_v_speaker"), device)?.t()?.contiguous()?,
                wk_caption_t: m.load_f32(&n("attn_k_caption"), device)?.t()?.contiguous()?,
                wv_caption_t: m.load_f32(&n("attn_v_caption"), device)?.t()?.contiguous()?,
                wk_style_t: m.load_f32(&n("attn_k_style"), device)?.t()?.contiguous()?,
                wv_style_t: m.load_f32(&n("attn_v_style"), device)?.t()?.contiguous()?,
                wk_prefix_t: m.load_f32(&n("attn_k_prefix"), device)?.t()?.contiguous()?,
                wv_prefix_t: m.load_f32(&n("attn_v_prefix"), device)?.t()?.contiguous()?,
                q_norm: m.load_f32(&n("q_norm"), device)?,
                k_norm: m.load_f32(&n("k_norm"), device)?,
                ffn_gate_t: m.load_f32(&n("ffn_gate"), device)?.t()?.contiguous()?,
                ffn_up_t: m.load_f32(&n("ffn_up"), device)?.t()?.contiguous()?,
                ffn_down_t: m.load_f32(&n("ffn_down"), device)?.t()?.contiguous()?,
                names: BlockNames {
                    wq: n("attn_q"),
                    wk: n("attn_k"),
                    wv: n("attn_v"),
                    wo: n("attn_o"),
                    gate: n("attn_gate"),
                    wk_text: n("attn_k_text"),
                    wv_text: n("attn_v_text"),
                    wk_speaker: n("attn_k_speaker"),
                    wv_speaker: n("attn_v_speaker"),
                    wk_caption: n("attn_k_caption"),
                    wv_caption: n("attn_v_caption"),
                    wk_style: n("attn_k_style"),
                    wv_style: n("attn_v_style"),
                    wk_prefix: n("attn_k_prefix"),
                    wv_prefix: n("attn_v_prefix"),
                    ffn_gate: n("ffn_gate"),
                    ffn_up: n("ffn_up"),
                    ffn_down: n("ffn_down"),
                },
            });
        }

        let out_norm = m.load_f32("dit.out_norm", device)?;
        let out_proj_w_t = m.load_f32("dit.out_proj.weight", device)?.t()?.contiguous()?;
        let out_proj_b = Var::from_tensor(&m.load_f32("dit.out_proj.bias", device)?)?;

        Ok(Self {
            cond_t: [cond0_t, cond1_t, cond2_t],
            cond_names: ["dit.cond.0", "dit.cond.1", "dit.cond.2"],
            in_proj_w_t,
            in_proj_b,
            blocks,
            out_norm,
            out_proj_w_t,
            out_proj_b,
            dim,
            heads,
            head_dim: dim / heads,
            timestep_dim,
            rope_theta,
            eps,
            device: device.clone(),
        })
    }

    /// Every bias parameter of the official DiT (for PEFT `lora_bias="all"`):
    /// `(official parameter name, GGUF tensor name, variable)`.
    pub fn bias_vars(&self) -> Vec<(String, String, &Var)> {
        let mut out: Vec<(String, String, &Var)> = vec![
            ("in_proj.bias".to_string(), "dit.in_proj.bias".to_string(), &self.in_proj_b),
            ("out_proj.bias".to_string(), "dit.out_proj.bias".to_string(), &self.out_proj_b),
        ];
        for (i, blk) in self.blocks.iter().enumerate() {
            for &part in &["shift", "scale", "gate"] {
                let attn_up = match part {
                    "shift" => &blk.attn_ada.shift.up_b,
                    "scale" => &blk.attn_ada.scale.up_b,
                    _ => &blk.attn_ada.gate.up_b,
                };
                let mlp_up = match part {
                    "shift" => &blk.ffn_ada.shift.up_b,
                    "scale" => &blk.ffn_ada.scale.up_b,
                    _ => &blk.ffn_ada.gate.up_b,
                };
                let gguf_attn = format!("dit.blk.{i}.attn_ada.{part}.up.bias");
                let gguf_mlp = format!("dit.blk.{i}.ffn_ada.{part}.up.bias");
                out.push((format!("blocks.{i}.attention_adaln.{part}_up.bias"), gguf_attn, attn_up));
                out.push((format!("blocks.{i}.mlp_adaln.{part}_up.bias"), gguf_mlp, mlp_up));
            }
        }
        out
    }

    /// Official `get_timestep_embedding` + `cond_module`: the shift / scale / gate base
    /// `[1, 1, dim]` shared by every block.
    fn timestep_cond(&self, t: f32, lora: Option<&LoraBank>) -> Result<(Tensor, Tensor, Tensor)> {
        let half = self.timestep_dim / 2;
        let log_base = 10000.0_f64.ln();
        let mut emb = vec![0.0_f32; self.timestep_dim];
        for i in 0..half {
            let freq = 1000.0 * (-log_base * (i as f64) / (half as f64)).exp();
            let arg = (t as f64) * freq;
            emb[i] = arg.cos() as f32;
            emb[half + i] = arg.sin() as f32;
        }
        let te = Tensor::from_vec(emb, (1, self.timestep_dim), &self.device)?;
        let h = silu(&lin(lora, &te, self.cond_names[0], &self.cond_t[0])?)?;
        let h = silu(&lin(lora, &h, self.cond_names[1], &self.cond_t[1])?)?;
        let c = lin(lora, &h, self.cond_names[2], &self.cond_t[2])?.unsqueeze(1)?;
        let s0 = c.narrow(2, 0, self.dim)?;
        let s1 = c.narrow(2, self.dim, self.dim)?;
        let s2 = c.narrow(2, self.dim * 2, self.dim)?;
        Ok((s0, s1, s2))
    }

    /// Official `LowRankAdaLN`: `up(down(silu(base))) + base`, then RMS-normed `x`
    /// scaled by `1 + scale`, shifted, and the tanh gate.
    #[allow(clippy::too_many_arguments)]
    fn apply_adaln(
        &self,
        x: &Tensor,
        base_shift: &Tensor,
        base_scale: &Tensor,
        base_gate: &Tensor,
        ada: &AdaLN,
        lora: Option<&LoraBank>,
    ) -> Result<(Tensor, Tensor)> {
        let part = |base: &Tensor, ap: &AdaPart| -> Result<Tensor> {
            let low = lin(lora, &silu(base)?, &ap.down_name, &ap.down_t)?;
            let up = lin(lora, &low, &ap.up_name, &ap.up_w_t)?;
            Ok((up.broadcast_add(ap.up_b.as_tensor())? + base)?)
        };
        let shift = part(base_shift, &ada.shift)?;
        let scale = part(base_scale, &ada.scale)?;
        let gate = part(base_gate, &ada.gate)?.tanh()?;

        let sq = x.sqr()?.mean_keepdim(D::Minus1)?;
        let inv = (sq + self.eps)?.sqrt()?.recip()?;
        let xn = x.broadcast_mul(&inv)?;
        let one_plus_scale = (scale + 1.0)?;
        let h = xn.broadcast_mul(&one_plus_scale)?.broadcast_add(&shift)?;
        Ok((h, gate))
    }

    /// Velocity loss of one clip under all its conditions and the optional LoRA bank.
    /// `cos_full`/`sin_full`: RoPE tables `[1, max_frames, 1, head_dim/2]`.
    pub fn rf_loss_cond(
        &self,
        x0: &Tensor,
        t: f32,
        noise: &Tensor,
        cos_full: &Tensor,
        sin_full: &Tensor,
        cond: &CondInputs,
        lora: Option<&LoraBank>,
    ) -> Result<Tensor> {
        let t_len = x0.dim(1)?;
        let x_t = ((x0 * ((1.0 - t) as f64))? + (noise * (t as f64))?)?;
        let v_target = (noise - x0)?;

        let (base_shift, base_scale, base_gate) = self.timestep_cond(t, lora)?;
        let mut x = lin(lora, &x_t, "dit.in_proj.weight", &self.in_proj_w_t)?
            .broadcast_add(self.in_proj_b.as_tensor())?;

        let attn_scale = 1.0 / (self.head_dim as f64).sqrt();
        let half_heads = self.heads / 2;
        let target_cos = cos_full.narrow(1, cond.target_start, t_len)?;
        let target_sin = sin_full.narrow(1, cond.target_start, t_len)?;
        let prefix_rope = match (cond.prefix, cond.prefix_positions) {
            (Some(_), Some(pos)) => {
                let idx = Tensor::from_slice(pos, (pos.len(),), &self.device)?;
                Some((cos_full.index_select(&idx, 1)?, sin_full.index_select(&idx, 1)?))
            }
            _ => None,
        };

        for blk in &self.blocks {
            let nm = &blk.names;
            let (h, attn_gate) =
                self.apply_adaln(&x, &base_shift, &base_scale, &base_gate, &blk.attn_ada, lora)?;

            let q_normed = rms_norm_weighted(
                &lin(lora, &h, &nm.wq, &blk.wq_t)?.reshape((1, t_len, self.heads, self.head_dim))?,
                &blk.q_norm,
                self.eps,
            )?;
            let q = apply_half_interleaved_rope(&q_normed, half_heads, &target_cos, &target_sin)?;

            let k_self_normed = rms_norm_weighted(
                &lin(lora, &h, &nm.wk, &blk.wk_t)?.reshape((1, t_len, self.heads, self.head_dim))?,
                &blk.k_norm,
                self.eps,
            )?;
            let k_self =
                apply_half_interleaved_rope(&k_self_normed, half_heads, &target_cos, &target_sin)?;
            let v_self =
                lin(lora, &h, &nm.wv, &blk.wv_t)?.reshape((1, t_len, self.heads, self.head_dim))?;

            // Official key/value order: self, text, speaker, voice, style, prefix.
            let mut k_list: Vec<Tensor> = vec![k_self];
            let mut v_list: Vec<Tensor> = vec![v_self];

            macro_rules! push {
                ($state:expr, $k_name:expr, $w_k:expr, $v_name:expr, $w_v:expr) => {{
                    let state: &Tensor = $state;
                    let n_len = state.dim(1)?;
                    let head_shape = (1, n_len, self.heads, self.head_dim);
                    let k = rms_norm_weighted(
                        &lin(lora, state, &$k_name, &$w_k)?.reshape(head_shape)?,
                        &blk.k_norm,
                        self.eps,
                    )?;
                    let v = lin(lora, state, &$v_name, &$w_v)?.reshape(head_shape)?;
                    k_list.push(k);
                    v_list.push(v);
                }};
            }
            if let Some(text) = cond.text {
                push!(text, nm.wk_text, blk.wk_text_t, nm.wv_text, blk.wv_text_t);
            }
            if let Some(spk) = cond.speaker {
                push!(spk, nm.wk_speaker, blk.wk_speaker_t, nm.wv_speaker, blk.wv_speaker_t);
            }
            if let Some(voice) = cond.voice {
                push!(voice, nm.wk_caption, blk.wk_caption_t, nm.wv_caption, blk.wv_caption_t);
            }
            if let Some(style) = cond.style {
                push!(style, nm.wk_style, blk.wk_style_t, nm.wv_style, blk.wv_style_t);
            }
            if let Some(prefix) = cond.prefix {
                let n_len = prefix.dim(1)?;
                let head_shape = (1, n_len, self.heads, self.head_dim);
                let k_p = rms_norm_weighted(
                    &lin(lora, prefix, &nm.wk_prefix, &blk.wk_prefix_t)?.reshape(head_shape)?,
                    &blk.k_norm,
                    self.eps,
                )?;
                let k_p = match &prefix_rope {
                    Some((c, s)) => apply_half_interleaved_rope(&k_p, half_heads, c, s)?,
                    None => k_p,
                };
                let v_p = lin(lora, prefix, &nm.wv_prefix, &blk.wv_prefix_t)?.reshape(head_shape)?;
                k_list.push(k_p);
                v_list.push(v_p);
            }

            let k_refs: Vec<&Tensor> = k_list.iter().collect();
            let v_refs: Vec<&Tensor> = v_list.iter().collect();
            let k_all = Tensor::cat(&k_refs, 1)?;
            let v_all = Tensor::cat(&v_refs, 1)?;

            let qh = q.transpose(1, 2)?.contiguous()?;
            let kh = k_all.transpose(1, 2)?.contiguous()?;
            let vh = v_all.transpose(1, 2)?.contiguous()?;

            let scores = (qh.matmul(&kh.transpose(2, 3)?.contiguous()?)? * attn_scale)?;
            let probs = softmax_last_dim_diff(&scores)?;
            let y = probs
                .matmul(&vh)?
                .transpose(1, 2)?
                .contiguous()?
                .reshape((1, t_len, self.dim))?;
            let y = (y * sigmoid(&lin(lora, &h, &nm.gate, &blk.gate_t)?)?)?;
            let out = lin(lora, &y, &nm.wo, &blk.wo_t)?;
            x = (&x + out.broadcast_mul(&attn_gate)?)?;

            let (h_mlp, mlp_gate) = self.apply_adaln(
                &x,
                &base_shift,
                &base_scale,
                &base_gate,
                &blk.ffn_ada,
                lora,
            )?;
            let gated = (silu(&lin(lora, &h_mlp, &nm.ffn_gate, &blk.ffn_gate_t)?)?
                * lin(lora, &h_mlp, &nm.ffn_up, &blk.ffn_up_t)?)?;
            let mlp_out = lin(lora, &gated, &nm.ffn_down, &blk.ffn_down_t)?;
            x = (&x + mlp_out.broadcast_mul(&mlp_gate)?)?;
        }

        let x_out = rms_norm_weighted(&x, &self.out_norm, self.eps)?;
        let v_pred = lin(lora, &x_out, "dit.out_proj.weight", &self.out_proj_w_t)?
            .broadcast_add(self.out_proj_b.as_tensor())?;
        (v_pred - v_target)?.sqr()?.mean_all()
    }

    /// Backwards-compatible Speaker Inversion entry point (text + speaker tokens only).
    pub fn rf_loss_single(
        &self,
        x0: &Tensor,
        text: &Tensor,
        speaker_var: &Var,
        t: f32,
        noise: &Tensor,
        cos_half: &Tensor,
        sin_half: &Tensor,
    ) -> Result<Tensor> {
        let spk = speaker_var.as_tensor().unsqueeze(0)?;
        let cond = CondInputs {
            text: Some(text),
            speaker: Some(&spk),
            voice: None,
            style: None,
            prefix: None,
            prefix_positions: None,
            target_start: 0,
        };
        self.rf_loss_cond(x0, t, noise, cos_half, sin_half, &cond, None)
    }
}

/// exp(x - max) / sum with a backward (the detached max only shifts the values).
pub fn softmax_last_dim_diff(xs: &Tensor) -> Result<Tensor> {
    let max = xs.max_keepdim(D::Minus1)?.detach();
    let exp = xs.broadcast_sub(&max)?.exp()?;
    exp.broadcast_div(&exp.sum_keepdim(D::Minus1)?)
}

fn rms_norm_weighted(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    let sq = x.sqr()?.mean_keepdim(D::Minus1)?;
    let inv = (sq + eps)?.sqrt()?.recip()?;
    x.broadcast_mul(&inv)?.broadcast_mul(weight)
}

pub fn interleaved_rope_cos_sin(
    seq_len: usize,
    head_dim: usize,
    theta: f64,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let half = head_dim / 2;
    let mut cos_v = Vec::with_capacity(seq_len * half);
    let mut sin_v = Vec::with_capacity(seq_len * half);
    for pos in 0..seq_len {
        for i in 0..half {
            let inv_freq = theta.powf(-(2.0 * i as f64) / head_dim as f64);
            let angle = (pos as f64) * inv_freq;
            cos_v.push(angle.cos() as f32);
            sin_v.push(angle.sin() as f32);
        }
    }
    let cos = Tensor::from_vec(cos_v, (1, seq_len, 1, half), device)?;
    let sin = Tensor::from_vec(sin_v, (1, seq_len, 1, half), device)?;
    Ok((cos, sin))
}

pub fn apply_half_interleaved_rope(
    x: &Tensor,
    half_heads: usize,
    cos: &Tensor,
    sin: &Tensor,
) -> Result<Tensor> {
    let (_, t_len, total_heads, dh) = x.dims4()?;
    let half_dh = dh / 2;
    let turned = x.narrow(2, 0, half_heads)?.contiguous()?;
    let kept = x.narrow(2, half_heads, total_heads - half_heads)?;
    let pairs = turned.reshape((1, t_len, half_heads, half_dh, 2))?;
    let a = pairs.narrow(4, 0, 1)?.squeeze(4)?;
    let b = pairs.narrow(4, 1, 1)?.squeeze(4)?;
    let r0 = (a.broadcast_mul(cos)? - b.broadcast_mul(sin)?)?;
    let r1 = (a.broadcast_mul(sin)? + b.broadcast_mul(cos)?)?;
    let rotated = Tensor::stack(&[&r0, &r1], 4)?.reshape((1, t_len, half_heads, dh))?;
    Tensor::cat(&[&rotated, &kept], 2)
}

pub fn save_speaker_safetensors(path: &Path, var: &Var) -> Result<()> {
    let cpu = var.as_tensor().to_device(&Device::Cpu)?.to_dtype(DType::F32)?.contiguous()?;
    let (tokens, dim) = cpu.dims2()?;
    let vals: Vec<f32> = cpu.flatten_all()?.to_vec1()?;
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let view = safetensors::tensor::TensorView::new(
        safetensors::Dtype::F32,
        vec![tokens, dim],
        &bytes,
    )
    .map_err(|e| candle_core::Error::Msg(format!("safetensors view error: {e}")))?;
    let serialized = safetensors::serialize([("speaker_embedding", view)], &None)
        .map_err(|e| candle_core::Error::Msg(format!("safetensors serialize error: {e}")))?;
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("safetensors.tmp");
    fs::write(&tmp, &serialized)?;
    if path.is_file() {
        let _ = fs::remove_file(path);
    }
    fs::rename(&tmp, path)?;
    Ok(())
}

pub fn load_speaker_safetensors(path: &Path, expected_tokens: usize, expected_dim: usize, device: &Device) -> Result<Tensor> {
    let raw = fs::read(path)?;
    let st = safetensors::SafeTensors::deserialize(&raw)
        .map_err(|e| candle_core::Error::Msg(format!("safetensors load error: {e}")))?;
    let view = st
        .tensor("speaker_embedding")
        .map_err(|e| candle_core::Error::Msg(format!("Missing 'speaker_embedding': {e}")))?;
    let shape = view.shape();
    let (rows, cols) = if shape.len() == 3 && shape[0] == 1 {
        (shape[1], shape[2])
    } else if shape.len() == 2 {
        (shape[0], shape[1])
    } else {
        return Err(candle_core::Error::Msg(format!(
            "Invalid speaker_embedding shape: {shape:?}"
        )));
    };
    if rows != expected_tokens || cols != expected_dim {
        return Err(candle_core::Error::Msg(format!(
            "Initial speaker_embedding shape mismatch: got [{rows}, {cols}], expected [{expected_tokens}, {expected_dim}]"
        )));
    }
    let data = view.data();
    let vals: Vec<f32> = match view.dtype() {
        safetensors::Dtype::F32 => data
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        other => {
            return Err(candle_core::Error::Msg(format!(
                "Unsupported speaker_embedding dtype {other:?} (expected F32)"
            )));
        }
    };
    Tensor::from_vec(vals, (expected_tokens, expected_dim), device)
}

pub struct SingleVarAdamW {
    m: Vec<f32>,
    v: Vec<f32>,
    step: u64,
    lr: f64,
    beta1: f64,
    beta2: f64,
    eps: f64,
    wd: f64,
    max_grad_norm: f64,
}

impl SingleVarAdamW {
    pub fn new(numel: usize, lr: f64) -> Self {
        Self {
            m: vec![0.0_f32; numel],
            v: vec![0.0_f32; numel],
            step: 0,
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            wd: 0.0,
            max_grad_norm: 1.0,
        }
    }

    pub fn set_lr(&mut self, lr: f64) {
        self.lr = lr;
    }

    pub fn step_var(&mut self, var: &Var, grad_cpu: &[f32]) -> Result<f32> {
        self.step += 1;
        let shape = var.shape().clone();
        let dev = var.device().clone();
        let mut params: Vec<f32> = var.as_tensor().to_device(&Device::Cpu)?.flatten_all()?.to_vec1()?;
        if params.len() != grad_cpu.len() || params.len() != self.m.len() {
            return Err(candle_core::Error::Msg("AdamW parameter/grad length mismatch".to_string()));
        }

        let mut norm_sq = 0.0_f64;
        for &g in grad_cpu {
            if g.is_finite() {
                norm_sq += (g as f64) * (g as f64);
            }
        }
        let grad_norm = norm_sq.sqrt();
        let clip_scale = if grad_norm > self.max_grad_norm {
            self.max_grad_norm / grad_norm
        } else {
            1.0
        };

        let b1 = self.beta1;
        let b2 = self.beta2;
        let bc1 = 1.0 - b1.powi(self.step as i32);
        let bc2 = 1.0 - b2.powi(self.step as i32);

        for i in 0..params.len() {
            let g = if grad_cpu[i].is_finite() {
                (grad_cpu[i] as f64) * clip_scale
            } else {
                0.0
            };
            let mi = b1 * (self.m[i] as f64) + (1.0 - b1) * g;
            let vi = b2 * (self.v[i] as f64) + (1.0 - b2) * g * g;
            self.m[i] = mi as f32;
            self.v[i] = vi as f32;
            let m_hat = mi / bc1;
            let v_hat = vi / bc2;
            let mut p = params[i] as f64;
            if self.wd > 0.0 {
                p *= 1.0 - self.lr * self.wd;
            }
            p -= self.lr * m_hat / (v_hat.sqrt() + self.eps);
            params[i] = p as f32;
        }
        let next = Tensor::from_vec(params, shape, &dev)?;
        var.set(&next)?;
        Ok(grad_norm as f32)
    }
}
