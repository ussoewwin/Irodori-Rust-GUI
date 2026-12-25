//! LoRA adapters for the Irodori-TTS v5 DiT / latent encoders / backbones.
//!
//! Mirrors the official `irodori_tts/lora.py` presets (`diffusion_attn` etc.):
//! per target linear layer a low-rank pair A (r x in, Kaiming uniform) and B (out x r,
//! zero init) with the PEFT scaling alpha / r.  Delta = scale * (x @ A^T @ B^T).

use std::collections::HashMap;

use candle_core::backprop::GradStore;
use candle_core::{DType, Device, Result, Tensor, Var};
use rand::rngs::StdRng;
use rand::Rng;

use crate::gguf_loader::GgufModel;

pub const LORA_PRESETS: &[&str] = &[
    "diffusion_attn",
    "diffusion_attn_mlp",
    "diffusion_full",
    "all_attn",
];

/// GGUF tensor names (12-block DiT) for one preset.  `layers` is the DiT depth.
pub fn preset_targets(preset: &str, layers: usize) -> Result<Vec<String>> {
    let attn_names = [
        "attn_q", "attn_k", "attn_v", "attn_o", "attn_gate",
        "attn_k_text", "attn_v_text", "attn_k_speaker", "attn_v_speaker",
        "attn_k_caption", "attn_v_caption", "attn_k_style", "attn_v_style",
        "attn_k_prefix", "attn_v_prefix",
    ];
    let mlp_names = ["ffn_gate", "ffn_up", "ffn_down"];
    let ada_names = [
        "attn_ada.shift.down", "attn_ada.shift.up.weight",
        "attn_ada.scale.down", "attn_ada.scale.up.weight",
        "attn_ada.gate.down", "attn_ada.gate.up.weight",
        "ffn_ada.shift.down", "ffn_ada.shift.up.weight",
        "ffn_ada.scale.down", "ffn_ada.scale.up.weight",
        "ffn_ada.gate.down", "ffn_ada.gate.up.weight",
    ];
    let mut out = Vec::new();
    match preset {
        "diffusion_attn" => {
            for i in 0..layers {
                for n in attn_names {
                    out.push(format!("dit.blk.{i}.{n}"));
                }
            }
        }
        "diffusion_attn_mlp" => {
            for i in 0..layers {
                for n in attn_names.iter().chain(mlp_names.iter()) {
                    out.push(format!("dit.blk.{i}.{n}"));
                }
            }
        }
        "diffusion_full" => {
            for i in 0..layers {
                for n in attn_names.iter().chain(mlp_names.iter()).chain(ada_names.iter()) {
                    out.push(format!("dit.blk.{i}.{n}"));
                }
            }
            out.push("dit.in_proj.weight".to_string());
            out.push("dit.out_proj.weight".to_string());
            out.push("dit.cond.0".to_string());
            out.push("dit.cond.1".to_string());
            out.push("dit.cond.2".to_string());
        }
        "all_attn" => {
            for i in 0..layers {
                for n in attn_names {
                    out.push(format!("dit.blk.{i}.{n}"));
                }
            }
            for enc in ["speaker", "prefix"] {
                for i in 0..8 {
                    for n in ["attn_q", "attn_k", "attn_v", "attn_o", "attn_gate"] {
                        out.push(format!("{enc}.blk.{i}.{n}"));
                    }
                }
            }
        }
        other => {
            return Err(candle_core::Error::Msg(format!(
                "Unknown LoRA preset '{other}' (expected one of: {})",
                LORA_PRESETS.join(", ")
            )));
        }
    }
    Ok(out)
}

pub struct LoraSlot {
    pub a: Var,
    pub b: Var,
    pub scale: f64,
    pub in_dim: usize,
    pub out_dim: usize,
    pub r: usize,
}

impl LoraSlot {
    pub fn new(in_dim: usize, out_dim: usize, r: usize, alpha: f64, rng: &mut StdRng, device: &Device) -> Result<Self> {
        // PEFT LoRA: A ~ kaiming_uniform(a=sqrt(5)) => U(-1/sqrt(in), +1/sqrt(in)); B = 0.
        let bound = 1.0 / (in_dim.max(1) as f64).sqrt();
        let mut a_vals = Vec::with_capacity(r * in_dim);
        for _ in 0..(r * in_dim) {
            a_vals.push(rng.gen_range(-bound..bound) as f32);
        }
        let a = Var::from_tensor(&Tensor::from_vec(a_vals, (r, in_dim), device)?)?;
        let b = Var::from_tensor(&Tensor::zeros((out_dim, r), DType::F32, device)?)?;
        Ok(Self {
            a,
            b,
            scale: alpha / (r as f64),
            in_dim,
            out_dim,
            r,
        })
    }

    /// x: [1, n, in] (or [n, in]) -> [1, n, out]
    pub fn delta(&self, x: &Tensor) -> Result<Tensor> {
        let xa = x.broadcast_matmul(&self.a.as_tensor().t()?)?;
        let xa = (xa * self.scale)?;
        xa.broadcast_matmul(&self.b.as_tensor().t()?)
    }

    pub fn apply(&self, x: &Tensor, w_t: &Tensor) -> Result<Tensor> {
        let base = x.broadcast_matmul(w_t)?;
        let d = self.delta(x)?;
        base + d
    }
}

pub struct LoraBank {
    pub slots: HashMap<String, LoraSlot>,
    pub order: Vec<String>,
}

impl LoraBank {
    pub fn build(
        gguf: &GgufModel,
        preset: &str,
        layers: usize,
        r: usize,
        alpha: f64,
        rng: &mut StdRng,
        device: &Device,
    ) -> Result<Self> {
        let names = preset_targets(preset, layers)?;
        let mut slots = HashMap::new();
        let mut order = Vec::new();
        for name in names {
            let Some(info) = gguf.content.tensor_infos.get(&name) else {
                // Tensor missing from this model (e.g. encoder absent): skip.
                continue;
            };
            let dims = info.shape.dims();
            if dims.len() != 2 {
                continue;
            }
            // Candle tensor dims are in PyTorch order [out, in] for linear weights.
            let out_dim = dims[0];
            let in_dim = dims[1];
            let slot = LoraSlot::new(in_dim, out_dim, r, alpha, rng, device)?;
            slots.insert(name.clone(), slot);
            order.push(name);
        }
        Ok(Self { slots, order })
    }

    pub fn get(&self, name: &str) -> Option<&LoraSlot> {
        self.slots.get(name)
    }

    /// Apply an adapted matmul (x @ w_t + LoRA delta when this name is targeted).
    pub fn apply(&self, x: &Tensor, name: &str, w_t: &Tensor) -> Result<Tensor> {
        match self.slots.get(name) {
            Some(slot) => slot.apply(x, w_t),
            None => x.broadcast_matmul(w_t),
        }
    }

    pub fn any(&self) -> bool {
        !self.slots.is_empty()
    }
}

/// AdamW over many variables (LoRA A/B + full-trained Duration Predictor), FP32 master
/// weights and moments, global gradient-norm clipping.
pub struct MultiVarAdamW {
    params: Vec<ParamState>,
    pub lr: f64,
    beta1: f64,
    beta2: f64,
    eps: f64,
    pub max_grad_norm: f64,
    step: u64,
}

struct ParamState {
    var: Var,
    m: Vec<f32>,
    v: Vec<f32>,
    wd: f64,
    acc: Vec<f32>,
}

impl MultiVarAdamW {
    pub fn new(lr: f64, max_grad_norm: f64) -> Self {
        Self {
            params: Vec::new(),
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            max_grad_norm,
            step: 0,
        }
    }

    pub fn set_lr(&mut self, lr: f64) {
        self.lr = lr;
    }

    pub fn add_var(&mut self, var: &Var, wd: f64) -> Result<()> {
        let n = var.as_tensor().elem_count();
        self.params.push(ParamState {
            var: Var::from_tensor(&var.as_tensor().clone())?,
            m: vec![0.0; n],
            v: vec![0.0; n],
            wd,
            acc: vec![0.0; n],
        });
        Ok(())
    }

    pub fn num_params(&self) -> usize {
        self.params.len()
    }

    pub fn total_elems(&self) -> usize {
        self.params.iter().map(|p| p.acc.len()).sum()
    }

    /// Add the gradients of one backward pass into the accumulation buffers.
    pub fn accumulate(&mut self, grads: &GradStore) -> Result<()> {
        for p in self.params.iter_mut() {
            let g = grads.get(p.var.as_tensor());
            if let Some(g) = g {
                let gv: Vec<f32> = g.to_device(&Device::Cpu)?.flatten_all()?.to_vec1()?;
                for (a, &b) in p.acc.iter_mut().zip(gv.iter()) {
                    *a += b;
                }
            }
        }
        Ok(())
    }

    /// AdamW step over all accumulated gradients (global norm clip), then clear accumulators.
    /// Returns the pre-clip global gradient norm.
    pub fn step(&mut self) -> Result<f32> {
        self.step += 1;
        let mut norm_sq = 0.0_f64;
        for p in &self.params {
            for &g in &p.acc {
                if g.is_finite() {
                    norm_sq += (g as f64) * (g as f64);
                }
            }
        }
        let grad_norm = norm_sq.sqrt();
        let clip = if grad_norm > self.max_grad_norm {
            self.max_grad_norm / grad_norm
        } else {
            1.0
        };
        let b1 = self.beta1;
        let b2 = self.beta2;
        let bc1 = 1.0 - b1.powi(self.step as i32);
        let bc2 = 1.0 - b2.powi(self.step as i32);
        for p in self.params.iter_mut() {
            let dev = p.var.device().clone();
            let shape = p.var.shape().clone();
            let mut params: Vec<f32> = p.var.as_tensor().to_device(&Device::Cpu)?.flatten_all()?.to_vec1()?;
            for i in 0..params.len() {
                let g = if p.acc[i].is_finite() {
                    (p.acc[i] as f64) * clip
                } else {
                    0.0
                };
                let mi = b1 * (p.m[i] as f64) + (1.0 - b1) * g;
                let vi = b2 * (p.v[i] as f64) + (1.0 - b2) * g * g;
                p.m[i] = mi as f32;
                p.v[i] = vi as f32;
                let m_hat = mi / bc1;
                let v_hat = vi / bc2;
                let mut w = params[i] as f64;
                if p.wd > 0.0 {
                    w *= 1.0 - self.lr * p.wd;
                }
                w -= self.lr * m_hat / (v_hat.sqrt() + self.eps);
                params[i] = w as f32;
            }
            let next = Tensor::from_vec(params, shape, &dev)?;
            p.var.set(&next)?;
            for a in p.acc.iter_mut() {
                *a = 0.0;
            }
        }
        Ok(grad_norm as f32)
    }

    pub fn zero_accum(&mut self) {
        for p in self.params.iter_mut() {
            for a in p.acc.iter_mut() {
                *a = 0.0;
            }
        }
    }

    /// Snapshot all trainable parameters (CPU vectors), keyed by position.
    pub fn snapshot(&self) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(self.params.len());
        for p in &self.params {
            out.push(p.var.as_tensor().to_device(&Device::Cpu)?.flatten_all()?.to_vec1()?);
        }
        Ok(out)
    }

    pub fn restore(&mut self, snap: &[Vec<f32>]) -> Result<()> {
        for (p, vals) in self.params.iter().zip(snap.iter()) {
            let dev = p.var.device().clone();
            let shape = p.var.shape().clone();
            let t = Tensor::from_vec(vals.clone(), shape, &dev)?;
            p.var.set(&t)?;
        }
        Ok(())
    }
}

/// Warmup-Stable-Decay learning rate: linear warmup, flat stable phase, cosine decay to
/// `min_lr_scale * base_lr` over the remaining steps.
pub fn wsd_lr(base_lr: f64, step: usize, total: usize, warmup: usize, stable: usize, min_lr_scale: f64) -> f64 {
    if total == 0 {
        return base_lr;
    }
    let warmup = warmup.min(total);
    let stable_end = (warmup + stable).min(total);
    if step <= warmup {
        if warmup == 0 {
            return base_lr;
        }
        return base_lr * (step as f64) / (warmup as f64);
    }
    if step <= stable_end {
        return base_lr;
    }
    let decay = (total - stable_end).max(1);
    let p = ((step - stable_end) as f64 / decay as f64).clamp(0.0, 1.0);
    let cos = 0.5 * (1.0 + (std::f64::consts::PI * p).cos());
    base_lr * (min_lr_scale + (1.0 - min_lr_scale) * cos)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diffusion_attn_has_180_targets() {
        let names = preset_targets("diffusion_attn", 12).unwrap();
        assert_eq!(names.len(), 180);
        assert!(names.contains(&"dit.blk.0.attn_q".to_string()));
        assert!(names.contains(&"dit.blk.11.attn_v_prefix".to_string()));
        let names = preset_targets("diffusion_attn_mlp", 12).unwrap();
        assert_eq!(names.len(), 12 * 18);
        let names = preset_targets("diffusion_full", 12).unwrap();
        assert_eq!(names.len(), 12 * 30 + 5);
    }

    #[test]
    fn wsd_schedule_shape() {
        let lr = wsd_lr(1e-4, 0, 1000, 100, 400, 0.01);
        assert_eq!(lr, 0.0);
        let lr = wsd_lr(1e-4, 50, 1000, 100, 400, 0.01);
        assert!((lr - 0.5e-4).abs() < 1e-12);
        let lr = wsd_lr(1e-4, 500, 1000, 100, 400, 0.01);
        assert!((lr - 1e-4).abs() < 1e-12);
        let lr = wsd_lr(1e-4, 1000, 1000, 100, 400, 0.01);
        assert!((lr - 1e-6).abs() < 1e-10);
    }
}
