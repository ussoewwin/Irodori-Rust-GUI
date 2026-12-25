//! Latent encoders (`speaker.*` and `prefix.*` of the GGUF): the official `LatentEncoder`
//! (`irodori_tts/encoders.py`) followed by the encoder's output norm (`speaker.norm` /
//! `prefix.norm`: the model's `speaker_norm` / `prefix_norm`): Linear in_proj, /6.0,
//! gated-attention SwiGLU blocks with full-head interleaved RoPE, RMSNorm output.
//!
//! LoRA targets (`<enc>.in_proj.weight`, `<enc>.blk.N.attention.{wq,wk,wv,wo,gate}`,
//! `<enc>.blk.N.mlp.{w1,w2,w3}`) are read through a `LoraBank`; the forward stays
//! differentiable when one is given.

use candle_core::{Device, Result, Tensor, Var, D};
use candle_nn::ops::{sigmoid, silu};

use crate::gguf_loader::GgufModel;
use crate::lora::LoraBank;

struct LatentBlock {
    attn_norm: Tensor,
    wq_t: Tensor,
    wk_t: Tensor,
    wv_t: Tensor,
    wo_t: Tensor,
    gate_t: Tensor,
    q_norm: Tensor,
    k_norm: Tensor,
    ffn_norm: Tensor,
    ffn_gate_t: Tensor,
    ffn_up_t: Tensor,
    ffn_down_t: Tensor,
    nq: String,
    nk: String,
    nv: String,
    no: String,
    ngate: String,
    ng1: String,
    ng3: String,
    ng2: String,
}

pub struct LatentEncoder {
    kind: String,
    in_name: String,
    in_proj_w_t: Tensor,
    in_proj_b: Var,
    blocks: Vec<LatentBlock>,
    out_norm: Tensor,
    pub dim: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub patch_size: usize,
    pub rope_theta: f64,
    pub eps: f64,
    pub device: Device,
}

pub type SpeakerEncoder = LatentEncoder;

fn lin(lora: Option<&LoraBank>, x: &Tensor, name: &str, w_t: &Tensor) -> Result<Tensor> {
    match lora {
        Some(bank) => bank.apply(x, name, w_t),
        None => x.broadcast_matmul(w_t),
    }
}

impl LatentEncoder {
    /// `kind` is `speaker` or `prefix`.
    pub fn load(m: &mut GgufModel, kind: &str, device: &Device) -> Result<Self> {
        let dim = m.meta_u32(&format!("irodori-tts.{kind}.dim"))? as usize;
        let heads = m.meta_u32(&format!("irodori-tts.{kind}.num_heads"))? as usize;
        let layers = m.meta_u32(&format!("irodori-tts.{kind}.num_layers"))? as usize;
        let patch_size = m.meta_u32(&format!("irodori-tts.{kind}.patch_size"))? as usize;
        let eps = m.meta_f32("irodori-tts.norm_eps")? as f64;
        let rope_theta = m.meta_f32("irodori-tts.rope_theta")? as f64;

        let in_proj_w_t =
            m.load_f32(&format!("{kind}.in_proj.weight"), device)?.t()?.contiguous()?;
        let in_proj_b = Var::from_tensor(&m.load_f32(&format!("{kind}.in_proj.bias"), device)?)?;
        let out_norm = m.load_f32(&format!("{kind}.norm"), device)?;

        let mut blocks = Vec::with_capacity(layers);
        for i in 0..layers {
            let p = format!("{kind}.blk.{i}.");
            let n = |s: &str| format!("{p}{s}");
            blocks.push(LatentBlock {
                attn_norm: m.load_f32(&n("attn_norm"), device)?,
                wq_t: m.load_f32(&n("attn_q"), device)?.t()?.contiguous()?,
                wk_t: m.load_f32(&n("attn_k"), device)?.t()?.contiguous()?,
                wv_t: m.load_f32(&n("attn_v"), device)?.t()?.contiguous()?,
                wo_t: m.load_f32(&n("attn_o"), device)?.t()?.contiguous()?,
                gate_t: m.load_f32(&n("attn_gate"), device)?.t()?.contiguous()?,
                q_norm: m.load_f32(&n("q_norm"), device)?,
                k_norm: m.load_f32(&n("k_norm"), device)?,
                ffn_norm: m.load_f32(&n("ffn_norm"), device)?,
                ffn_gate_t: m.load_f32(&n("ffn_gate"), device)?.t()?.contiguous()?,
                ffn_up_t: m.load_f32(&n("ffn_up"), device)?.t()?.contiguous()?,
                ffn_down_t: m.load_f32(&n("ffn_down"), device)?.t()?.contiguous()?,
                nq: n("attn_q"),
                nk: n("attn_k"),
                nv: n("attn_v"),
                no: n("attn_o"),
                ngate: n("attn_gate"),
                ng1: n("ffn_gate"),
                ng3: n("ffn_up"),
                ng2: n("ffn_down"),
            });
        }

        Ok(Self {
            kind: kind.to_string(),
            in_name: format!("{kind}.in_proj.weight"),
            in_proj_w_t,
            in_proj_b,
            blocks,
            out_norm,
            dim,
            heads,
            head_dim: dim / heads,
            patch_size: patch_size.max(1),
            rope_theta,
            eps,
            device: device.clone(),
        })
    }

    /// The in_proj bias of the official `LatentEncoder`.
    pub fn bias_vars(&self) -> Vec<(String, String, &Var)> {
        vec![(
            format!("{}_encoder.in_proj.bias", self.kind),
            format!("{}.in_proj.bias", self.kind),
            &self.in_proj_b,
        )]
    }

    /// Patch states `[P, dim]` (on the encoder's device) of one contiguous latent
    /// sequence `[T, latent_dim]` (CPU). Every patch is valid: an incomplete last patch is
    /// zero-padded, as in the official `patch_sequence_with_mask`.
    pub fn encode_latent_dev(&self, latent_cpu: &Tensor, lora: Option<&LoraBank>) -> Result<Tensor> {
        let (t_len, latent_dim) = latent_cpu.dims2()?;
        if t_len == 0 {
            return Err(candle_core::Error::Msg("LatentEncoder: empty latent sequence".to_string()));
        }
        let pad = (self.patch_size - (t_len % self.patch_size)) % self.patch_size;
        let x0 = if pad > 0 {
            let zeros = Tensor::zeros((pad, latent_dim), latent_cpu.dtype(), &self.device)?;
            Tensor::cat(&[&latent_cpu.to_device(&self.device)?, &zeros], 0)?
        } else {
            latent_cpu.to_device(&self.device)?
        };
        let p_len = (t_len + pad) / self.patch_size;
        let patched = x0.reshape((1, p_len, self.patch_size * latent_dim))?;
        let mut x = lin(lora, &patched, &self.in_name, &self.in_proj_w_t)?;
        x = (x.broadcast_add(&self.in_proj_b)? / 6.0)?;

        let (cos, sin) =
            interleaved_rope_cos_sin(p_len, self.head_dim, self.rope_theta, &self.device)?;
        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let head_shape = (1, p_len, self.heads, self.head_dim);

        for blk in &self.blocks {
            let h = rms_norm(&x, &blk.attn_norm, self.eps)?;
            let q = rms_norm_headwise(
                &lin(lora, &h, &blk.nq, &blk.wq_t)?.reshape(head_shape)?,
                &blk.q_norm,
                self.eps,
            )?;
            let k = rms_norm_headwise(
                &lin(lora, &h, &blk.nk, &blk.wk_t)?.reshape(head_shape)?,
                &blk.k_norm,
                self.eps,
            )?;
            let v = lin(lora, &h, &blk.nv, &blk.wv_t)?.reshape(head_shape)?;
            let g = sigmoid(&lin(lora, &h, &blk.ngate, &blk.gate_t)?)?;

            let q = apply_full_interleaved_rope(&q, &cos, &sin)?;
            let k = apply_full_interleaved_rope(&k, &cos, &sin)?;

            let qh = q.transpose(1, 2)?.contiguous()?;
            let kh = k.transpose(1, 2)?.contiguous()?;
            let vh = v.transpose(1, 2)?.contiguous()?;
            let scores = (qh.matmul(&kh.transpose(2, 3)?.contiguous()?)? * scale)?;
            // Every key is valid here; this softmax keeps a backward.
            let probs = softmax_last_dim_diff(&scores)?;
            let y = probs
                .matmul(&vh)?
                .transpose(1, 2)?
                .contiguous()?
                .reshape((1, p_len, self.dim))?;
            x = (&x + lin(lora, &(y * g)?, &blk.no, &blk.wo_t)?)?;

            let hm = rms_norm(&x, &blk.ffn_norm, self.eps)?;
            let m = (silu(&lin(lora, &hm, &blk.ng1, &blk.ffn_gate_t)?)?
                * lin(lora, &hm, &blk.ng3, &blk.ffn_up_t)?)?;
            x = (&x + lin(lora, &m, &blk.ng2, &blk.ffn_down_t)?)?;
        }

        rms_norm(&x, &self.out_norm, self.eps)?.squeeze(0)
    }

    /// `encode_latent_dev` without adapters, on CPU (Speaker Inversion).
    pub fn encode_latent(&self, latent_cpu: &Tensor) -> Result<Tensor> {
        Ok(self.encode_latent_dev(latent_cpu, None)?.to_device(&Device::Cpu)?)
    }

    /// Official `_encode_speaker`: the normed patch states with one summary token in
    /// front, the mean over all valid patches (`_prepend_masked_mean_token`); `[1, 1+P, dim]`.
    pub fn encode_reference_dev(&self, latent_cpu: &Tensor, lora: Option<&LoraBank>) -> Result<Tensor> {
        let states = self.encode_latent_dev(latent_cpu, lora)?;
        let mean = states.mean_keepdim(0)?;
        Ok(Tensor::cat(&[&mean, &states], 0)?.unsqueeze(0)?)
    }

    /// Encode concatenated dataset latent windows (up to `window_frames` per window)
    /// and select `num_tokens` diverse full-norm real speaker tokens:
    /// row 0 = global mean token, rows 1..num_tokens = evenly spaced real patch tokens.
    pub fn build_warm_start(
        &self,
        latents: &[Tensor],
        num_tokens: usize,
        window_frames: usize,
    ) -> Result<Tensor> {
        let mut all_chunks: Vec<Tensor> = Vec::new();
        let mut buf: Vec<Tensor> = Vec::new();
        let mut buf_frames = 0usize;

        for lat in latents {
            let frames = lat.dim(0)?;
            buf.push(lat.clone());
            buf_frames += frames;
            if buf_frames >= window_frames {
                let refs: Vec<&Tensor> = buf.iter().collect();
                let cat = Tensor::cat(&refs, 0)?;
                all_chunks.push(self.encode_latent(&cat)?);
                buf.clear();
                buf_frames = 0;
            }
        }
        if !buf.is_empty() {
            let refs: Vec<&Tensor> = buf.iter().collect();
            let cat = Tensor::cat(&refs, 0)?;
            all_chunks.push(self.encode_latent(&cat)?);
        }
        if all_chunks.is_empty() {
            return Err(candle_core::Error::Msg(
                "No latents available for speaker_encoder warm-start".to_string(),
            ));
        }
        let chunk_refs: Vec<&Tensor> = all_chunks.iter().collect();
        let all_toks = Tensor::cat(&chunk_refs, 0)?;
        let (total_toks, dim) = all_toks.dims2()?;
        let mean_tok = all_toks.mean_keepdim(0)?;
        if num_tokens <= 1 {
            return Ok(mean_tok);
        }

        let k = num_tokens - 1;
        let mut rows: Vec<Tensor> = Vec::with_capacity(num_tokens);
        rows.push(mean_tok);
        for i in 0..k {
            let idx = if k == 1 || total_toks <= 1 {
                0
            } else {
                (i * (total_toks - 1)) / (k - 1)
            };
            rows.push(all_toks.narrow(0, idx, 1)?);
        }
        let row_refs: Vec<&Tensor> = rows.iter().collect();
        let out = Tensor::cat(&row_refs, 0)?;
        let (r, c) = out.dims2()?;
        if r != num_tokens || c != dim {
            return Err(candle_core::Error::Msg(format!(
                "Warm-start shape mismatch: [{r}, {c}] vs [{num_tokens}, {dim}]"
            )));
        }
        Ok(out)
    }
}

fn rms_norm(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    let sq = x.sqr()?.mean_keepdim(D::Minus1)?;
    let inv = (sq + eps)?.sqrt()?.recip()?;
    x.broadcast_mul(&inv)?.broadcast_mul(weight)
}

/// `RMSNorm((heads, head_dim))` over the last dimension of `[.., heads, head_dim]`.
fn rms_norm_headwise(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    let sq = x.sqr()?.mean_keepdim(D::Minus1)?;
    let inv = (sq + eps)?.sqrt()?.recip()?;
    x.broadcast_mul(&inv)?.broadcast_mul(weight)
}

/// exp(x - max) / sum with a backward (the detached max only shifts the values).
fn softmax_last_dim_diff(xs: &Tensor) -> Result<Tensor> {
    let max = xs.max_keepdim(D::Minus1)?.detach();
    let exp = xs.broadcast_sub(&max)?.exp()?;
    exp.broadcast_div(&exp.sum_keepdim(D::Minus1)?)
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

/// Official `rotary`: every head, interleaved pairs (even = a, odd = b).
pub fn apply_full_interleaved_rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let (_, t_len, heads, dh) = x.dims4()?;
    let half_dh = dh / 2;
    let pairs = x.contiguous()?.reshape((1, t_len, heads, half_dh, 2))?;
    let a = pairs.narrow(4, 0, 1)?.squeeze(4)?;
    let b = pairs.narrow(4, 1, 1)?.squeeze(4)?;
    let r0 = (a.broadcast_mul(cos)? - b.broadcast_mul(sin)?)?;
    let r1 = (a.broadcast_mul(sin)? + b.broadcast_mul(cos)?)?;
    Ok(Tensor::stack(&[&r0, &r1], 4)?.reshape((1, t_len, heads, dh))?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_interleaved_rope_preserves_norm() {
        let dev = Device::Cpu;
        let x = Tensor::ones((1, 12, 12, 64), candle_core::DType::F32, &dev).unwrap();
        let (c, s) = interleaved_rope_cos_sin(12, 64, 10000.0, &dev).unwrap();
        let y = apply_full_interleaved_rope(&x, &c, &s).unwrap();
        let n_in = x.sqr().unwrap().sum_all().unwrap().to_scalar::<f32>().unwrap();
        let n_out = y.sqr().unwrap().sum_all().unwrap().to_scalar::<f32>().unwrap();
        assert!((n_in - n_out).abs() < 1e-2, "in={n_in} out={n_out}");
    }
}
