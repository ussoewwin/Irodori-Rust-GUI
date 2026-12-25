//! The pretrained ModernBERT backbones (`text.*`, `caption.*` of the GGUF: forward-only
//! 1:1 port of `speech.cpp/src/common/modernbert.cpp`) and the condition projectors that
//! follow them (`text.proj.*`, `caption.proj.*`, `style.proj.*`: the official
//! `PretrainedConditionProjector` + its output RMS norm).
//!
//! With a `LoraBank` the forward stays differentiable, so the attention and MLP adapters
//! of the official `pretrained_*_backbone.backbone.layers.N.{attn.Wqkv, attn.Wo, mlp.Wi,
//! mlp.Wo}` train.
//!
//! Module correspondence (official -> GGUF):
//! - `attn.Wqkv` [3h, h]      -> `attn_q` (rows 0..h), `attn_k` (h..2h), `attn_v` (2h..3h)
//! - `attn.Wo`                -> `attn_out`
//! - `mlp.Wi` [2i, h]         -> `ffn_act` (rows 0..i), `ffn_gate` (rows i..2i)
//! - `mlp.Wo`                 -> `ffn_down`

use candle_core::{Device, Result, Tensor, Var, D};
use candle_nn::ops::silu;

use crate::gguf_loader::GgufModel;
use crate::lora::LoraBank;

struct BertLayer {
    attn_norm: Option<Tensor>,
    attn_q: Tensor,
    attn_k: Tensor,
    attn_v: Tensor,
    attn_out: Tensor,
    ffn_norm: Tensor,
    ffn_act: Tensor,
    ffn_gate: Tensor,
    ffn_down: Tensor,
    global: bool,
    nq: String,
    nk: String,
    nv: String,
    nout: String,
    nact: String,
    ngate: String,
    ndown: String,
}

/// One ModernBERT backbone. Weights are stored transposed ([in, out]).
pub struct TextBackbone {
    embd: Tensor,
    embd_norm: Tensor,
    layers: Vec<BertLayer>,
    final_norm: Tensor,
    hidden_size: usize,
    num_heads: usize,
    head_dim: usize,
    theta_global: f64,
    theta_local: f64,
    window: usize,
    bert_eps: f64,
    device: Device,
}

/// Official `PretrainedConditionProjector` (projector + zero-initialized residual MLP)
/// followed by the condition's output norm (`text.norm` / `caption.norm`).
pub struct ConditionProjector {
    proj_prefix: String,
    n_proj: String,
    n_up: String,
    n_down: String,
    proj_w: Tensor,
    proj_b: Var,
    res_norm: Tensor,
    res_up_w: Tensor,
    res_up_b: Var,
    res_down_w: Tensor,
    res_down_b: Var,
    out_norm: Tensor,
    norm_eps: f64,
}

impl TextBackbone {
    pub fn load(m: &mut GgufModel, backbone: &str, device: &Device) -> Result<Self> {
        let hidden_size = m.meta_u32("irodori-tts.text.hidden_size")? as usize;
        let num_heads = m.meta_u32("irodori-tts.text.num_heads")? as usize;
        let num_layers = m.meta_u32("irodori-tts.text.num_layers")? as usize;
        let layer_global = m.meta_i32_array("irodori-tts.text.layer_global")?;
        let theta_global = m.meta_f32("irodori-tts.text.rope_theta_global")? as f64;
        let theta_local = m.meta_f32("irodori-tts.text.rope_theta_local")? as f64;
        let bert_eps = m.meta_f32("irodori-tts.text.norm_eps")? as f64;
        let window = m.meta_u32("irodori-tts.text.window")? as usize;

        let embd = m.load_f32(&format!("{backbone}.embd"), device)?;
        let embd_norm = m.load_f32(&format!("{backbone}.embd_norm"), device)?;
        let mut layers = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let p = format!("{backbone}.blk.{l}.");
            // ModernBERT's first layer normalizes the embeddings only.
            let attn_norm = if l == 0 {
                None
            } else {
                Some(m.load_f32(&format!("{p}attn_norm"), device)?)
            };
            layers.push(BertLayer {
                attn_norm,
                attn_q: m.load_f32(&format!("{p}attn_q"), device)?.t()?.contiguous()?,
                attn_k: m.load_f32(&format!("{p}attn_k"), device)?.t()?.contiguous()?,
                attn_v: m.load_f32(&format!("{p}attn_v"), device)?.t()?.contiguous()?,
                attn_out: m.load_f32(&format!("{p}attn_out"), device)?.t()?.contiguous()?,
                ffn_norm: m.load_f32(&format!("{p}ffn_norm"), device)?,
                ffn_act: m.load_f32(&format!("{p}ffn_act"), device)?.t()?.contiguous()?,
                ffn_gate: m.load_f32(&format!("{p}ffn_gate"), device)?.t()?.contiguous()?,
                ffn_down: m.load_f32(&format!("{p}ffn_down"), device)?.t()?.contiguous()?,
                global: layer_global.get(l).copied().unwrap_or(0) != 0,
                nq: format!("{p}attn_q"),
                nk: format!("{p}attn_k"),
                nv: format!("{p}attn_v"),
                nout: format!("{p}attn_out"),
                nact: format!("{p}ffn_act"),
                ngate: format!("{p}ffn_gate"),
                ndown: format!("{p}ffn_down"),
            });
        }
        let final_norm = m.load_f32(&format!("{backbone}.final_norm"), device)?;

        Ok(Self {
            embd,
            embd_norm,
            layers,
            final_norm,
            hidden_size,
            num_heads,
            head_dim: hidden_size / num_heads,
            theta_global,
            theta_local,
            window,
            bert_eps,
            device: device.clone(),
        })
    }

    /// Last hidden states `[L, hidden]` of one unpadded token sequence `[L]`.
    pub fn hidden(&self, ids: &[u32], lora: Option<&LoraBank>) -> Result<Tensor> {
        let n = ids.len();
        if n == 0 {
            return Err(candle_core::Error::Msg("TextBackbone::hidden: empty token sequence".to_string()));
        }
        let idx = Tensor::from_slice(ids, (n,), &self.device)?;
        let mut x = self.embd.index_select(&idx, 0)?;
        x = layer_norm_no_bias(&x, &self.embd_norm, self.bert_eps)?;

        let (cos_g, sin_g) = neox_rope_cos_sin(n, self.head_dim, self.theta_global, &self.device)?;
        let (cos_l, sin_l) = neox_rope_cos_sin(n, self.head_dim, self.theta_local, &self.device)?;

        let mut mask_vals = vec![0.0_f32; n * n];
        for q in 0..n {
            for k in 0..n {
                if q.abs_diff(k) > self.window {
                    mask_vals[q * n + k] = -1e9;
                }
            }
        }
        let local_mask = Tensor::from_vec(mask_vals, (1, 1, n, n), &self.device)?;
        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let shape = (1, n, self.num_heads, self.head_dim);

        for layer in &self.layers {
            let h = match &layer.attn_norm {
                Some(w) => layer_norm_no_bias(&x, w, self.bert_eps)?,
                None => x.clone(),
            };
            let head = |v: Tensor| -> Result<Tensor> {
                Ok(v.reshape(shape)?.transpose(1, 2)?.contiguous()?)
            };
            let q = match lora {
                Some(b) => head(b.apply(&h, &layer.nq, &layer.attn_q)?)?,
                None => head(h.matmul(&layer.attn_q)?)?,
            };
            let k = match lora {
                Some(b) => head(b.apply(&h, &layer.nk, &layer.attn_k)?)?,
                None => head(h.matmul(&layer.attn_k)?)?,
            };
            let v = match lora {
                Some(b) => head(b.apply(&h, &layer.nv, &layer.attn_v)?)?,
                None => head(h.matmul(&layer.attn_v)?)?,
            };

            let (cos, sin) = if layer.global {
                (&cos_g, &sin_g)
            } else {
                (&cos_l, &sin_l)
            };
            let q = apply_neox_rope(&q, cos, sin)?;
            let k = apply_neox_rope(&k, cos, sin)?;

            let mut scores = (q.matmul(&k.transpose(2, 3)?.contiguous()?)? * scale)?;
            if !layer.global {
                scores = scores.broadcast_add(&local_mask)?;
            }
            // candle-nn's softmax_last_dim has no backward; keep this one differentiable.
            let probs = softmax_last_dim_diff(&scores)?;
            let o = probs
                .matmul(&v)?
                .transpose(1, 2)?
                .contiguous()?
                .reshape((n, self.hidden_size))?;
            x = match lora {
                Some(b) => (&x + b.apply(&o, &layer.nout, &layer.attn_out)?)?,
                None => (&x + o.matmul(&layer.attn_out)?)?,
            };

            let h = layer_norm_no_bias(&x, &layer.ffn_norm, self.bert_eps)?;
            let a = match lora {
                Some(b) => b.apply(&h, &layer.nact, &layer.ffn_act)?,
                None => h.matmul(&layer.ffn_act)?,
            };
            let g = match lora {
                Some(b) => b.apply(&h, &layer.ngate, &layer.ffn_gate)?,
                None => h.matmul(&layer.ffn_gate)?,
            };
            let m = (a.gelu_erf()? * g)?;
            x = match lora {
                Some(b) => (&x + b.apply(&m, &layer.ndown, &layer.ffn_down)?)?,
                None => (&x + m.matmul(&layer.ffn_down)?)?,
            };
        }

        layer_norm_no_bias(&x, &self.final_norm, self.bert_eps)
    }
}

impl ConditionProjector {
    /// `proj` is `text`, `caption` or `style`.
    pub fn load(m: &mut GgufModel, proj: &str, device: &Device) -> Result<Self> {
        let norm_eps = m.meta_f32("irodori-tts.norm_eps")? as f64;
        Ok(Self {
            proj_prefix: proj.to_string(),
            n_proj: format!("{proj}.proj.weight"),
            n_up: format!("{proj}.proj.res_up.weight"),
            n_down: format!("{proj}.proj.res_down.weight"),
            proj_w: m.load_f32(&format!("{proj}.proj.weight"), device)?.t()?.contiguous()?,
            proj_b: Var::from_tensor(&m.load_f32(&format!("{proj}.proj.bias"), device)?)?,
            res_norm: m.load_f32(&format!("{proj}.proj.res_norm"), device)?,
            res_up_w: m.load_f32(&format!("{proj}.proj.res_up.weight"), device)?.t()?.contiguous()?,
            res_up_b: Var::from_tensor(&m.load_f32(&format!("{proj}.proj.res_up.bias"), device)?)?,
            res_down_w: m.load_f32(&format!("{proj}.proj.res_down.weight"), device)?.t()?.contiguous()?,
            res_down_b: Var::from_tensor(&m.load_f32(&format!("{proj}.proj.res_down.bias"), device)?)?,
            out_norm: m.load_f32(&format!("{proj}.norm"), device)?,
            norm_eps,
        })
    }

    /// The three bias parameters of the official `PretrainedConditionProjector`.
    pub fn bias_vars(&self) -> Vec<(String, String, &Var)> {
        let e = format!("{}_encoder", self.proj_prefix);
        let g = &self.proj_prefix;
        vec![
            (format!("{e}.projector.bias"), format!("{g}.proj.bias"), &self.proj_b),
            (format!("{e}.residual_up.bias"), format!("{g}.proj.res_up.bias"), &self.res_up_b),
            (format!("{e}.residual_down.bias"), format!("{g}.proj.res_down.bias"), &self.res_down_b),
        ]
    }

    /// `text_norm(projector(state) + residual_down(silu(residual_up(residual_norm(state)))))`
    /// for `state` `[..., in]`; returns `[..., out]`.
    pub fn project(&self, state: &Tensor, lora: Option<&LoraBank>) -> Result<Tensor> {
        let lin = |x: &Tensor, name: &str, w: &Tensor| -> Result<Tensor> {
            match lora {
                Some(b) => b.apply_t(x, name, w),
                None => x.matmul(w),
            }
        };
        let p = lin(state, &self.n_proj, &self.proj_w)?.broadcast_add(&self.proj_b)?;
        let r = rms_norm(state, &self.res_norm, self.norm_eps)?;
        let r_up = lin(&r, &self.n_up, &self.res_up_w)?.broadcast_add(&self.res_up_b)?;
        let r = silu(&r_up)?;
        let r_down = lin(&r, &self.n_down, &self.res_down_w)?;
        let out = (p + r_down.broadcast_add(&self.res_down_b)?)?;
        rms_norm(&out, &self.out_norm, self.norm_eps)
    }
}

/// Official `encode_text` / `_encode_tokens`: backbone states -> projector -> norm, as
/// `[1, L, out]` on the device.
pub fn encode_condition(
    backbone: &TextBackbone,
    projector: &ConditionProjector,
    ids: &[u32],
    lora: Option<&LoraBank>,
) -> Result<Tensor> {
    let state = backbone.hidden(ids, lora)?;
    let out = projector.project(&state, lora)?;
    out.unsqueeze(0)
}

/// The text encoder of the Speaker Inversion trainer: `text` backbone + `text` projector.
pub struct ModernBertTextEncoder {
    backbone: TextBackbone,
    projector: ConditionProjector,
}

impl ModernBertTextEncoder {
    pub fn load(m: &mut GgufModel, device: &Device) -> Result<Self> {
        Ok(Self {
            backbone: TextBackbone::load(m, "text", device)?,
            projector: ConditionProjector::load(m, "text", device)?,
        })
    }

    /// Encode one token sequence `[L]` into projected text states `[1, L, 512]` on CPU RAM.
    pub fn encode_ids(&self, ids: &[u32]) -> Result<Tensor> {
        encode_condition(&self.backbone, &self.projector, ids, None)?.to_device(&Device::Cpu)
    }
}

fn layer_norm_no_bias(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    let mean = x.mean_keepdim(D::Minus1)?;
    let centered = x.broadcast_sub(&mean)?;
    let var = centered.sqr()?.mean_keepdim(D::Minus1)?;
    let inv = (var + eps)?.sqrt()?.recip()?;
    centered.broadcast_mul(&inv)?.broadcast_mul(weight)
}

fn rms_norm(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    let sq = x.sqr()?.mean_keepdim(D::Minus1)?;
    let inv = (sq + eps)?.sqrt()?.recip()?;
    x.broadcast_mul(&inv)?.broadcast_mul(weight)
}

/// exp(x - max) / sum, with a backward (the max is a constant shift).
fn softmax_last_dim_diff(xs: &Tensor) -> Result<Tensor> {
    let max = xs.max_keepdim(D::Minus1)?.detach();
    let exp = xs.broadcast_sub(&max)?.exp()?;
    exp.broadcast_div(&exp.sum_keepdim(D::Minus1)?)
}

pub fn neox_rope_cos_sin(seq_len: usize, head_dim: usize, theta: f64, device: &Device) -> Result<(Tensor, Tensor)> {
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
    let cos = Tensor::from_vec(cos_v, (1, 1, seq_len, half), device)?;
    let sin = Tensor::from_vec(sin_v, (1, 1, seq_len, half), device)?;
    Ok((cos, sin))
}

pub fn apply_neox_rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let dh = x.dim(3)?;
    let half = dh / 2;
    let x1 = x.narrow(3, 0, half)?;
    let x2 = x.narrow(3, half, half)?;
    let r1 = (x1.broadcast_mul(cos)? - x2.broadcast_mul(sin)?)?;
    let r2 = (x1.broadcast_mul(sin)? + x2.broadcast_mul(cos)?)?;
    Tensor::cat(&[&r1, &r2], 3)
}
