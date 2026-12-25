use candle_core::{Device, Result, Tensor, D};
use candle_nn::ops::{silu, softmax_last_dim};

use crate::gguf_loader::GgufModel;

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
}

/// Forward-only 1:1 port of `speech.cpp/src/common/modernbert.cpp` + `text-encoder.cpp` projector.
/// Also used for the caption backbone (`caption.*` keys) with a caption/style projector.
pub struct ModernBertTextEncoder {
    prefix: String,
    embd: Tensor,
    embd_norm: Tensor,
    layers: Vec<BertLayer>,
    final_norm: Tensor,
    proj_w: Tensor,
    proj_b: Tensor,
    proj_res_norm: Tensor,
    proj_res_up_w: Tensor,
    proj_res_up_b: Tensor,
    proj_res_down_w: Tensor,
    proj_res_down_b: Tensor,
    text_norm: Tensor,
    hidden_size: usize,
    num_heads: usize,
    head_dim: usize,
    theta_global: f64,
    theta_local: f64,
    window: usize,
    bert_eps: f64,
    norm_eps: f64,
    device: Device,
}

impl ModernBertTextEncoder {
    pub fn load(m: &mut GgufModel, device: &Device) -> Result<Self> {
        Self::load_with(m, "text", "text", device)
    }

    /// Load with an arbitrary backbone key prefix (`text` or `caption`) and projector
    /// prefix (`text`, `caption`, or `style`).
    pub fn load_with(m: &mut GgufModel, backbone: &str, proj: &str, device: &Device) -> Result<Self> {
        let hidden_size = m.meta_u32("irodori-tts.text.hidden_size")? as usize;
        let num_heads = m.meta_u32("irodori-tts.text.num_heads")? as usize;
        let num_layers = m.meta_u32("irodori-tts.text.num_layers")? as usize;
        let layer_global = m.meta_i32_array("irodori-tts.text.layer_global")?;
        let theta_global = m.meta_f32("irodori-tts.text.rope_theta_global")? as f64;
        let theta_local = m.meta_f32("irodori-tts.text.rope_theta_local")? as f64;
        let bert_eps = m.meta_f32("irodori-tts.text.norm_eps")? as f64;
        let norm_eps = m.meta_f32("irodori-tts.norm_eps")? as f64;
        let window = m.meta_u32("irodori-tts.text.window")? as usize;

        let embd = m.load_f32(&format!("{backbone}.embd"), device)?;
        let embd_norm = m.load_f32(&format!("{backbone}.embd_norm"), device)?;
        let mut layers = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let p = format!("{backbone}.blk.{l}.");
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
            });
        }
        let final_norm = m.load_f32(&format!("{backbone}.final_norm"), device)?;
        let proj_w = m.load_f32(&format!("{proj}.proj.weight"), device)?.t()?.contiguous()?;
        let proj_b = m.load_f32(&format!("{proj}.proj.bias"), device)?;
        let proj_res_norm = m.load_f32(&format!("{proj}.proj.res_norm"), device)?;
        let proj_res_up_w = m.load_f32(&format!("{proj}.proj.res_up.weight"), device)?.t()?.contiguous()?;
        let proj_res_up_b = m.load_f32(&format!("{proj}.proj.res_up.bias"), device)?;
        let proj_res_down_w = m.load_f32(&format!("{proj}.proj.res_down.weight"), device)?.t()?.contiguous()?;
        let proj_res_down_b = m.load_f32(&format!("{proj}.proj.res_down.bias"), device)?;
        let text_norm = m.load_f32(&format!("{proj}.norm"), device)?;

        Ok(Self {
            prefix: backbone.to_string(),
            embd,
            embd_norm,
            layers,
            final_norm,
            proj_w,
            proj_b,
            proj_res_norm,
            proj_res_up_w,
            proj_res_up_b,
            proj_res_down_w,
            proj_res_down_b,
            text_norm,
            hidden_size,
            num_heads,
            head_dim: hidden_size / num_heads,
            theta_global,
            theta_local,
            window,
            bert_eps,
            norm_eps,
            device: device.clone(),
        })
    }

    /// Encode one token sequence `[L]` into projected text states `[1, L, 512]` on CPU RAM.
    pub fn encode_ids(&self, ids: &[u32]) -> Result<Tensor> {
        self.encode_ids_ctx(ids, None)
    }

    /// Same as `encode_ids`, with optional LoRA adapters on the backbone attention.
    pub fn encode_ids_ctx(&self, ids: &[u32], lora: Option<&crate::lora::LoraBank>) -> Result<Tensor> {
        let n = ids.len();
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

        for (li, layer) in self.layers.iter().enumerate() {
            let lp = format!("{}.blk.{li}.", self.prefix);
            let apply = |x: &Tensor, name: &str, w: &Tensor| -> Result<Tensor> {
                match lora {
                    Some(bank) if bank.get(name).is_some() => bank.apply(x, name, w),
                    _ => x.matmul(w),
                }
            };
            let h = match &layer.attn_norm {
                Some(w) => layer_norm_no_bias(&x, w, self.bert_eps)?,
                None => x.clone(),
            };
            let q = apply(&h, &format!("{lp}attn_q"), &layer.attn_q)?
                .reshape((1, n, self.num_heads, self.head_dim))?
                .transpose(1, 2)?
                .contiguous()?;
            let k = apply(&h, &format!("{lp}attn_k"), &layer.attn_k)?
                .reshape((1, n, self.num_heads, self.head_dim))?
                .transpose(1, 2)?
                .contiguous()?;
            let v = apply(&h, &format!("{lp}attn_v"), &layer.attn_v)?
                .reshape((1, n, self.num_heads, self.head_dim))?
                .transpose(1, 2)?
                .contiguous()?;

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
            let probs = softmax_last_dim(&scores)?;
            let o = probs
                .matmul(&v)?
                .transpose(1, 2)?
                .contiguous()?
                .reshape((n, self.hidden_size))?;
            x = (&x + apply(&o, &format!("{lp}attn_out"), &layer.attn_out)?)?;

            let h = layer_norm_no_bias(&x, &layer.ffn_norm, self.bert_eps)?;
            let act = apply(&h, &format!("{lp}ffn_act"), &layer.ffn_act)?.gelu_erf()?;
            let gate = apply(&h, &format!("{lp}ffn_gate"), &layer.ffn_gate)?;
            x = (&x + apply(&(act * gate)?, &format!("{lp}ffn_down"), &layer.ffn_down)?)?;
        }

        x = layer_norm_no_bias(&x, &self.final_norm, self.bert_eps)?;

        let p = x.matmul(&self.proj_w)?.broadcast_add(&self.proj_b)?;
        let r = rms_norm(&x, &self.proj_res_norm, self.norm_eps)?;
        let r = silu(&r.matmul(&self.proj_res_up_w)?.broadcast_add(&self.proj_res_up_b)?)?;
        let p = (&p + r.matmul(&self.proj_res_down_w)?.broadcast_add(&self.proj_res_down_b)?)?;
        let out = rms_norm(&p, &self.text_norm, self.norm_eps)?;
        out.unsqueeze(0)?.to_device(&Device::Cpu)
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
