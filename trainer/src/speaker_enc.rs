//! Latent encoders (`speaker.*` and `prefix.*`): forward-only port of the official
//! `LatentEncoder` (`irodori_tts/encoders.py`): Linear in_proj, /6.0, 8 gated-attention
//! SwiGLU blocks with full-head interleaved RoPE, RMSNorm output.

use candle_core::{Device, Result, Tensor, D};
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
}

pub struct LatentEncoder {
    kind: String,
    in_proj_w_t: Tensor,
    in_proj_b: Tensor,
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

impl LatentEncoder {
    pub fn load(m: &mut GgufModel, device: &Device) -> Result<Self> {
        Self::load_kind(m, "speaker", device)
    }

    pub fn load_kind(m: &mut GgufModel, kind: &str, device: &Device) -> Result<Self> {
        let dim = m.meta_u32(&format!("irodori-tts.{kind}.dim"))? as usize;
        let heads = m.meta_u32(&format!("irodori-tts.{kind}.num_heads"))? as usize;
        let layers = m.meta_u32(&format!("irodori-tts.{kind}.num_layers"))? as usize;
        let patch_size = m.meta_u32(&format!("irodori-tts.{kind}.patch_size"))? as usize;
        let eps = m.meta_f32("irodori-tts.norm_eps")? as f64;
        let rope_theta = m.meta_f32("irodori-tts.rope_theta")? as f64;

        let in_proj_w_t = m.load_f32(&format!("{kind}.in_proj.weight"), device)?.t()?.contiguous()?;
        let in_proj_b = m.load_f32(&format!("{kind}.in_proj.bias"), device)?;
        let out_norm = m.load_f32(&format!("{kind}.norm"), device)?;

        let mut blocks = Vec::with_capacity(layers);
        for i in 0..layers {
            let p = format!("{kind}.blk.{i}.");
            blocks.push(LatentBlock {
                attn_norm: m.load_f32(&format!("{p}attn_norm"), device)?,
                wq_t: m.load_f32(&format!("{p}attn_q"), device)?.t()?.contiguous()?,
                wk_t: m.load_f32(&format!("{p}attn_k"), device)?.t()?.contiguous()?,
                wv_t: m.load_f32(&format!("{p}attn_v"), device)?.t()?.contiguous()?,
                wo_t: m.load_f32(&format!("{p}attn_o"), device)?.t()?.contiguous()?,
                gate_t: m.load_f32(&format!("{p}attn_gate"), device)?.t()?.contiguous()?,
                q_norm: m.load_f32(&format!("{p}q_norm"), device)?,
                k_norm: m.load_f32(&format!("{p}k_norm"), device)?,
                ffn_norm: m.load_f32(&format!("{p}ffn_norm"), device)?,
                ffn_gate_t: m.load_f32(&format!("{p}ffn_gate"), device)?.t()?.contiguous()?,
                ffn_up_t: m.load_f32(&format!("{p}ffn_up"), device)?.t()?.contiguous()?,
                ffn_down_t: m.load_f32(&format!("{p}ffn_down"), device)?.t()?.contiguous()?,
            });
        }

        Ok(Self {
            kind: kind.to_string(),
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

    /// Encode one contiguous latent sequence `[T, latent_dim]` into `[P, speaker_dim]` on CPU.
    pub fn encode_latent(&self, latent_cpu: &Tensor) -> Result<Tensor> {
        self.encode_latent_ctx(latent_cpu, None)
    }

    pub fn encode_latent_ctx(&self, latent_cpu: &Tensor, lora: Option<&LoraBank>) -> Result<Tensor> {
        let (t_len, latent_dim) = latent_cpu.dims2()?;
        let pad = (self.patch_size - (t_len % self.patch_size)) % self.patch_size;
        let x0 = if pad > 0 {
            let zeros = Tensor::zeros((pad, latent_dim), latent_cpu.dtype(), &self.device)?;
            Tensor::cat(&[&latent_cpu.to_device(&self.device)?, &zeros], 0)?
        } else {
            latent_cpu.to_device(&self.device)?
        };
        let p_len = (t_len + pad) / self.patch_size;
        let patched = x0.reshape((1, p_len, latent_dim * self.patch_size))?;
        let in_name = format!("{}.in_proj.weight", self.kind);
        let mut x = match lora.and_then(|b| b.get(&in_name)) {
            Some(slot) => slot.apply(&patched, &self.in_proj_w_t)?,
            None => patched.broadcast_matmul(&self.in_proj_w_t)?,
        };
        x = (x.broadcast_add(&self.in_proj_b)? / 6.0)?;

        let (cos, sin) = interleaved_rope_cos_sin(p_len, self.head_dim, self.rope_theta, &self.device)?;
        let scale = 1.0 / (self.head_dim as f64).sqrt();

        for (bi, blk) in self.blocks.iter().enumerate() {
            let p = format!("{}.blk.{bi}.", self.kind);
            let h = rms_norm(&x, &blk.attn_norm, self.eps)?;
            let q = apply_interleaved_rope(
                &rms_norm(
                    &apply(lora, &h, &format!("{p}attn_q"), &blk.wq_t)?
                        .reshape((1, p_len, self.heads, self.head_dim))?,
                    &blk.q_norm,
                    self.eps,
                )?,
                &cos,
                &sin,
            )?;
            let k = apply_interleaved_rope(
                &rms_norm(
                    &apply(lora, &h, &format!("{p}attn_k"), &blk.wk_t)?
                        .reshape((1, p_len, self.heads, self.head_dim))?,
                    &blk.k_norm,
                    self.eps,
                )?,
                &cos,
                &sin,
            )?;
            let v = apply(lora, &h, &format!("{p}attn_v"), &blk.wv_t)?
                .reshape((1, p_len, self.heads, self.head_dim))?;
            let g = sigmoid(&apply(lora, &h, &format!("{p}attn_gate"), &blk.gate_t)?)?;

            let qh = q.transpose(1, 2)?.contiguous()?;
            let kh = k.transpose(1, 2)?.contiguous()?;
            let vh = v.transpose(1, 2)?.contiguous()?;
            let scores = (qh.matmul(&kh.transpose(2, 3)?.contiguous()?)? * scale)?;
            let probs = softmax_stable(&scores)?;
            let y = probs
                .matmul(&vh)?
                .transpose(1, 2)?
                .contiguous()?
                .reshape((1, p_len, self.dim))?;
            let y = (y * g)?;
            x = (&x + apply(lora, &y, &format!("{p}attn_o"), &blk.wo_t)?)?;

            let hm = rms_norm(&x, &blk.ffn_norm, self.eps)?;
            let m = (silu(&apply(lora, &hm, &format!("{p}ffn_gate"), &blk.ffn_gate_t)?)?
                * apply(lora, &hm, &format!("{p}ffn_up"), &blk.ffn_up_t)?)?;
            x = (&x + apply(lora, &m, &format!("{p}ffn_down"), &blk.ffn_down_t)?)?;
        }

        let out = rms_norm(&x, &self.out_norm, self.eps)?.squeeze(0)?;
        out.to_device(&Device::Cpu)
    }

    /// Encode a reference latent sequence and prepend the masked-mean summary token,
    /// matching the official `_prepend_masked_mean_token` around the speaker encoder.
    pub fn encode_reference(&self, latent_cpu: &Tensor) -> Result<Tensor> {
        self.encode_reference_ctx(latent_cpu, None)
    }

    pub fn encode_reference_ctx(&self, latent_cpu: &Tensor, lora: Option<&LoraBank>) -> Result<Tensor> {
        let states = self.encode_latent_ctx(latent_cpu, lora)?; // [P, dim] on CPU
        let mean = states.mean_keepdim(0)?; // [1, dim]
        let out = Tensor::cat(&[&mean, &states], 0)?;
        Ok(out)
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

fn apply(lora: Option<&LoraBank>, x: &Tensor, name: &str, w_t: &Tensor) -> Result<Tensor> {
    match lora {
        Some(bank) if bank.get(name).is_some() => bank.apply(x, name, w_t),
        _ => x.broadcast_matmul(w_t),
    }
}

fn rms_norm(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    let sq = x.sqr()?.mean_keepdim(D::Minus1)?;
    let inv = (sq + eps)?.sqrt()?.recip()?;
    x.broadcast_mul(&inv)?.broadcast_mul(weight)
}

fn softmax_stable(xs: &Tensor) -> Result<Tensor> {
    let max = xs.max_keepdim(D::Minus1)?;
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

pub fn apply_interleaved_rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let (_, t_len, heads, dh) = x.dims4()?;
    let half_dh = dh / 2;
    let pairs = x.contiguous()?.reshape((1, t_len, heads, half_dh, 2))?;
    let a = pairs.narrow(4, 0, 1)?.squeeze(4)?;
    let b = pairs.narrow(4, 1, 1)?.squeeze(4)?;
    let r0 = (a.broadcast_mul(cos)? - b.broadcast_mul(sin)?)?;
    let r1 = (a.broadcast_mul(sin)? + b.broadcast_mul(cos)?)?;
    Tensor::stack(&[&r0, &r1], 4)?.reshape((1, t_len, heads, dh))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_interleaved_rope_preserves_norm() {
        let dev = Device::Cpu;
        let x = Tensor::ones((1, 12, 12, 64), candle_core::DType::F32, &dev).unwrap();
        let (c, s) = interleaved_rope_cos_sin(12, 64, 10000.0, &dev).unwrap();
        let y = apply_interleaved_rope(&x, &c, &s).unwrap();
        let n_in = x.sqr().unwrap().sum_all().unwrap().to_scalar::<f32>().unwrap();
        let n_out = y.sqr().unwrap().sum_all().unwrap().to_scalar::<f32>().unwrap();
        assert!((n_in - n_out).abs() < 1e-2, "in={n_in} out={n_out}");
    }
}
