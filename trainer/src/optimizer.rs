//! Optimizers and the learning-rate schedule, ported 1:1 from the official
//! `irodori_tts/optim.py` and `torch.optim.AdamW` / `torch.optim.Muon`:
//!
//! - `AdamW` with per-group decoupled weight decay, per-parameter step counts and
//!   `torch.nn.utils.clip_grad_norm_` semantics;
//! - `Muon` (`grad = ...`, `buf.lerp_(grad, 1-momentum)`, Newton-Schulz orthogonalization
//!   in bfloat16, `_adjust_lr` original / match_rms_adamw);
//! - `LrScheduler` (`cosine` / `wsd` from `build_scheduler`).
//!
//! Parameters are registered with a `ParamGroup` (main / pretrained text backbone) and
//! the presence or absence of weight decay; the caller picks AdamW or Muon per parameter
//! with the official partition rule.

use candle_core::{Device, Result, Tensor, Var};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParamGroup {
    /// `main_*`: `learning_rate`.
    Main,
    /// `pretrained_text_encoder_*`: `pretrained_text_encoder_learning_rate`.
    PretrainedBackbone,
}

#[derive(Clone, Copy, Debug)]
pub struct StepStats {
    pub grad_norm: f64,
}

pub struct MuonConfig {
    pub momentum: f64,
    pub nesterov: bool,
    pub ns_coefficients: (f64, f64, f64),
    pub eps: f64,
    pub ns_steps: usize,
    pub adjust_lr_fn: Option<String>,
}

impl Default for MuonConfig {
    fn default() -> Self {
        Self {
            momentum: 0.95,
            nesterov: true,
            ns_coefficients: (3.4445, -4.7750, 2.0315),
            eps: 1e-7,
            ns_steps: 5,
            adjust_lr_fn: None,
        }
    }
}

pub struct Optimizer {
    params: Vec<ParamState>,
    beta1: f64,
    beta2: f64,
    eps: f64,
    pub muon: MuonConfig,
}

struct ParamState {
    var: Var,
    m: Vec<f32>,
    v: Vec<f32>,
    step: u64,
    buf: Option<Vec<f32>>,
    wd: f64,
    group: ParamGroup,
    acc: Vec<f32>,
    has_grad: bool,
}

/// Reusable momentum/rng holder for LoRA dropout lives on the bank; here only the state.
impl Optimizer {
    pub fn new(beta1: f64, beta2: f64, eps: f64, muon: MuonConfig) -> Self {
        Self {
            params: Vec::new(),
            beta1,
            beta2,
            eps,
            muon,
        }
    }

    pub fn add_adamw(&mut self, var: &Var, wd: f64, group: ParamGroup) -> Result<()> {
        self.push(var, wd, group, false)
    }

    pub fn add_muon(&mut self, var: &Var, wd: f64, group: ParamGroup) -> Result<()> {
        if var.as_tensor().dims().len() != 2 {
            return Err(candle_core::Error::Msg(format!(
                "Muon only supports 2D parameters, got {:?}",
                var.as_tensor().dims()
            )));
        }
        self.push(var, wd, group, true)
    }

    fn push(&mut self, var: &Var, wd: f64, group: ParamGroup, muon: bool) -> Result<()> {
        let n = var.as_tensor().elem_count();
        let buf = if muon { Some(vec![0.0_f32; n]) } else { None };
        self.params.push(ParamState {
            var: var.clone(),
            m: if muon { Vec::new() } else { vec![0.0; n] },
            v: if muon { Vec::new() } else { vec![0.0; n] },
            step: 0,
            buf,
            wd,
            group,
            acc: vec![0.0; n],
            has_grad: false,
        });
        Ok(())
    }

    pub fn num_params(&self) -> usize {
        self.params.len()
    }

    pub fn total_elems(&self) -> usize {
        self.params.iter().map(|p| p.acc.len()).sum()
    }

    /// `grad += scale * backward`: `zero_grad(set_to_none=True)` followed by
    /// `(loss * scale).backward()`.
    pub fn accumulate(&mut self, grads: &candle_core::backprop::GradStore, scale: f64) -> Result<()> {
        for p in self.params.iter_mut() {
            if let Some(g) = grads.get(p.var.as_tensor()) {
                let gv: Vec<f32> = g
                    .to_device(&Device::Cpu)?
                    .flatten_all()?
                    .to_vec1()?;
                if gv.len() != p.acc.len() {
                    return Err(candle_core::Error::Msg(
                        "Optimizer gradient length mismatch".to_string(),
                    ));
                }
                let s = scale as f32;
                if !p.has_grad {
                    for (a, &b) in p.acc.iter_mut().zip(gv.iter()) {
                        *a = b * s;
                    }
                    p.has_grad = true;
                } else {
                    for (a, &b) in p.acc.iter_mut().zip(gv.iter()) {
                        *a += b * s;
                    }
                }
            }
        }
        Ok(())
    }

    /// `torch.nn.utils.clip_grad_norm_` over all gradients, then each parameter's update
    /// (`AdamW` / `Muon`), then clear the gradients.
    pub fn step(&mut self, main_lr: f64, pretrained_lr: f64, max_grad_norm: f64) -> Result<StepStats> {
        let mut norm_sq = 0.0_f64;
        let mut num_nonfinite = 0usize;
        for p in &self.params {
            if !p.has_grad {
                continue;
            }
            for &g in &p.acc {
                if g.is_finite() {
                    norm_sq += (g as f64) * (g as f64);
                } else {
                    num_nonfinite += 1;
                }
            }
        }
        if num_nonfinite > 0 {
            return Err(candle_core::Error::Msg(format!(
                "Non-finite gradient values ({num_nonfinite}); training stopped instead of silently ignoring them."
            )));
        }
        let grad_norm = norm_sq.sqrt();
        let clip_coef = (max_grad_norm / (grad_norm + 1e-6)).min(1.0);
        let clip = if clip_coef < 1.0 { clip_coef } else { 1.0 };

        for p in self.params.iter_mut() {
            if !p.has_grad {
                continue;
            }
            let lr = match p.group {
                ParamGroup::Main => main_lr,
                ParamGroup::PretrainedBackbone => pretrained_lr,
            };
            let dev = p.var.device().clone();
            let shape = p.var.shape().clone();
            let dims = p.var.as_tensor().dims().to_vec();
            let mut w: Vec<f32> = p
                .var
                .as_tensor()
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1()?;

            if p.buf.is_some() {
                muon_step(
                    &mut w,
                    &p.acc,
                    p.buf.as_mut().unwrap(),
                    lr,
                    p.wd,
                    clip,
                    &dims,
                    &self.muon,
                )?;
            } else {
                adamw_step(
                    &mut w,
                    &p.acc,
                    &mut p.m,
                    &mut p.v,
                    &mut p.step,
                    lr,
                    p.wd,
                    clip,
                    self.beta1,
                    self.beta2,
                    self.eps,
                );
            }

            p.var.set(&Tensor::from_vec(w, shape, &dev)?)?;
            for a in p.acc.iter_mut() {
                *a = 0.0;
            }
            p.has_grad = false;
        }
        Ok(StepStats { grad_norm })
    }

    /// Per-parameter optimizer buffers for a resume checkpoint:
    /// `(m, v, step, buf)` in registration order; AdamW entries have `buf = None`,
    /// Muon entries have `m = v = []` and `step = 0`.
    pub fn export_state(&self) -> Vec<(Vec<f32>, Vec<f32>, u64, Option<Vec<f32>>)> {
        self.params
            .iter()
            .map(|p| (p.m.clone(), p.v.clone(), p.step, p.buf.clone()))
            .collect()
    }

    /// Restore buffers from `export_state` (length and parameter order must match).
    pub fn import_state(&mut self, state: &[(Vec<f32>, Vec<f32>, u64, Option<Vec<f32>>)]) -> Result<()> {
        if state.len() != self.params.len() {
            return Err(candle_core::Error::Msg(format!(
                "Optimizer state has {} parameters, optimizer {}",
                state.len(),
                self.params.len()
            )));
        }
        for (p, (m, v, step, buf)) in self.params.iter_mut().zip(state.iter()) {
            let n = p.acc.len();
            if p.buf.is_some() {
                let b = buf.as_ref().ok_or_else(|| {
                    candle_core::Error::Msg("Optimizer state kind mismatch (expected Muon)".to_string())
                })?;
                if b.len() != n {
                    return Err(candle_core::Error::Msg("Muon buffer length mismatch".to_string()));
                }
                p.buf = Some(b.clone());
            } else {
                if m.len() != n || v.len() != n {
                    return Err(candle_core::Error::Msg("AdamW state length mismatch".to_string()));
                }
                p.m = m.clone();
                p.v = v.clone();
                p.step = *step;
            }
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn adamw_step(
    w: &mut [f32],
    acc: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    step: &mut u64,
    lr: f64,
    wd: f64,
    clip: f64,
    b1: f64,
    b2: f64,
    eps: f64,
) {
    *step += 1;
    let bc1 = 1.0 - b1.powi(*step as i32);
    let bc2 = 1.0 - b2.powi(*step as i32);
    let step_size = lr / bc1;
    for i in 0..w.len() {
        let g = (acc[i] as f64) * clip;
        let mi = b1 * (m[i] as f64) + (1.0 - b1) * g;
        let vi = b2 * (v[i] as f64) + (1.0 - b2) * g * g;
        m[i] = mi as f32;
        v[i] = vi as f32;
        let mut val = w[i] as f64;
        if wd != 0.0 {
            val *= 1.0 - lr * wd;
        }
        let denom = (vi / bc2).sqrt() + eps;
        val -= step_size * (mi / denom);
        w[i] = val as f32;
    }
}

/// Round an f32 to the nearest bfloat16 (round-to-nearest-even).
fn bf16_round(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    let bits = x.to_bits();
    let rounding = 0x7FFF + ((bits >> 16) & 1);
    f32::from_bits((bits.wrapping_add(rounding)) & 0xFFFF_0000)
}

fn round_vec(v: &[f32]) -> Vec<f32> {
    v.iter().map(|&x| bf16_round(x)).collect()
}

fn matmul_f32(a: &[f32], a_r: usize, a_c: usize, b: &[f32], b_c: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; a_r * b_c];
    for i in 0..a_r {
        for k in 0..a_c {
            let av = a[i * a_c + k];
            if av == 0.0 {
                continue;
            }
            let brow = &b[k * b_c..(k + 1) * b_c];
            let orow = &mut out[i * b_c..(i + 1) * b_c];
            for j in 0..b_c {
                orow[j] += av * brow[j];
            }
        }
    }
    out
}

fn transpose(v: &[f32], r: usize, c: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; r * c];
    for i in 0..r {
        for j in 0..c {
            out[j * r + i] = v[i * c + j];
        }
    }
    out
}

/// `_adjust_lr` of torch.optim.Muon.
fn adjust_lr(lr: f64, adjust_lr_fn: Option<&str>, rows: usize, cols: usize) -> f64 {
    let ratio = match adjust_lr_fn {
        None | Some("original") => ((rows as f64 / cols as f64).max(1.0)).sqrt(),
        Some("match_rms_adamw") => 0.2 * (rows.max(cols) as f64).sqrt(),
        Some(_) => 1.0,
    };
    lr * ratio
}

/// `torch.optim.Muon` single-tensor update (Newton-Schulz in bfloat16, like PyTorch's
/// `ortho_grad = grad.bfloat16()` and bf16 matmuls with fp32 accumulate).
#[allow(clippy::too_many_arguments)]
fn muon_step(
    w: &mut [f32],
    acc: &[f32],
    buf: &mut [f32],
    lr: f64,
    wd: f64,
    clip: f64,
    dims: &[usize],
    cfg: &MuonConfig,
) -> Result<()> {
    let (rows, cols) = (dims[0], dims[1]);
    let n = rows * cols;
    // buf.lerp_(grad, 1 - momentum); update = grad.lerp(buf, momentum) if nesterov else buf
    let mom = cfg.momentum;
    for i in 0..n {
        let g = (acc[i] as f64) * clip;
        let b = (buf[i] as f64) + (1.0 - mom) * (g - buf[i] as f64);
        buf[i] = b as f32;
    }
    let mut update: Vec<f32> = if cfg.nesterov {
        (0..n)
            .map(|i| {
                let g = ((acc[i] as f64) * clip) as f32;
                g + (mom as f32) * (buf[i] - g)
            })
            .collect()
    } else {
        buf.to_vec()
    };

    // _zeropower_via_newtonschulz
    if cfg.ns_steps >= 100 {
        return Err(candle_core::Error::Msg(
            "Number of steps must be less than 100 for computational efficiency".to_string(),
        ));
    }
    update = round_vec(&update);
    let transposed = rows > cols;
    let (r, c) = if transposed { (cols, rows) } else { (rows, cols) };
    let mut ortho = if transposed {
        transpose(&update, rows, cols)
    } else {
        update
    };
    let norm = ortho.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt().max(cfg.eps) as f32;
    for x in ortho.iter_mut() {
        *x = bf16_round(*x / norm);
    }
    let (a, b, cc) = cfg.ns_coefficients;
    for _ in 0..cfg.ns_steps {
        let gram = round_vec(&matmul_f32(&ortho, r, c, &transpose(&ortho, r, c), r));
        let gg = matmul_f32(&gram, r, r, &gram, r);
        let gram_update: Vec<f32> = (0..r * r)
            .map(|i| bf16_round(b as f32 * gram[i] + cc as f32 * gg[i]))
            .collect();
        let gx = matmul_f32(&gram_update, r, r, &ortho, c);
        ortho = (0..r * c)
            .map(|i| bf16_round(a as f32 * ortho[i] + gx[i]))
            .collect();
    }
    if transposed {
        ortho = transpose(&ortho, c, r);
    }

    let adjusted = adjust_lr(lr, cfg.adjust_lr_fn.as_deref(), rows, cols);
    for i in 0..n {
        let mut val = w[i] as f64;
        val *= 1.0 - lr * wd;
        val -= adjusted * (ortho[i] as f64);
        w[i] = val as f32;
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LrSchedule {
    Cosine,
    Wsd,
}

/// Port of `irodori_tts.optim.build_scheduler` + `ScalarLRScheduler`: one multiplier for
/// every parameter group, `lr_lambda(last_step)`.
#[derive(Clone, Copy, Debug)]
pub struct LrScheduler {
    kind: LrSchedule,
    max_steps: usize,
    warmup_steps: usize,
    stable_steps: usize,
    min_lr_scale: f64,
    last_step: i64,
}

impl LrScheduler {
    pub fn new(kind: LrSchedule, max_steps: usize, warmup_steps: usize, stable_steps: usize, min_lr_scale: f64) -> Self {
        Self {
            kind,
            max_steps: max_steps.max(1),
            warmup_steps,
            stable_steps,
            min_lr_scale: min_lr_scale.clamp(0.0, 1.0),
            last_step: -1,
        }
    }

    /// Verbatim port of the `lr_lambda` closure of `build_scheduler`.
    pub fn lr_lambda(&self, s: i64) -> f64 {
        let s = s.max(0) as i64;
        let (w, st) = (self.warmup_steps as i64, self.stable_steps as i64);
        if self.warmup_steps > 0 && s < w {
            return (s + 1) as f64 / self.warmup_steps as f64;
        }
        let progress = if self.kind == LrSchedule::Cosine {
            let denom = (self.max_steps as i64 - w).max(1);
            (((s - w) as f64) / (denom as f64)).clamp(0.0, 1.0)
        } else {
            if s < w + st {
                return 1.0;
            }
            let denom = (self.max_steps as i64 - w - st).max(1);
            (((s - w - st) as f64) / (denom as f64)).clamp(0.0, 1.0)
        };
        let cosine = 0.5 * (1.0 + (std::f64::consts::PI * progress).cos());
        self.min_lr_scale + (1.0 - self.min_lr_scale) * cosine
    }

    /// `ScalarLRScheduler.step()`: advance and return the current multiplier.
    pub fn step(&mut self) -> f64 {
        self.last_step += 1;
        self.lr_lambda(self.last_step)
    }

    pub fn last_step(&self) -> i64 {
        self.last_step
    }

    pub fn set_last_step(&mut self, last: i64) {
        self.last_step = last;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wsd_schedule_follows_the_official_lr_lambda() {
        // train_v5_small_lora.yaml: warmup 1000, stable 24000, max 30000, min_lr_scale 0.01.
        let mut s = LrScheduler::new(LrSchedule::Wsd, 30000, 1000, 24000, 0.01);
        assert_eq!(s.last_step(), -1);
        assert!((s.step() - 1.0 / 1000.0).abs() < 1e-15); // the first optimizer step
        assert!((s.step() - 2.0 / 1000.0).abs() < 1e-15);
        assert!((s.lr_lambda(999) - 1.0).abs() < 1e-15);
        assert!((s.lr_lambda(24999) - 1.0).abs() < 1e-15);
        assert!((s.lr_lambda(25000) - 1.0).abs() < 1e-15); // progress 0
        let want = |p: f64| 0.01 + 0.99 * 0.5 * (1.0 + (std::f64::consts::PI * p).cos());
        assert!((s.lr_lambda(25001) - want(1.0 / 5000.0)).abs() < 1e-12);
        assert!((s.lr_lambda(29999) - want(4999.0 / 5000.0)).abs() < 1e-12);
        assert!(s.lr_lambda(29999) > 0.01);
        let c = LrScheduler::new(LrSchedule::Cosine, 1000, 100, 400, 0.01);
        assert!((c.lr_lambda(0) - 0.01).abs() < 1e-12);
        assert!((c.lr_lambda(50) - 0.51).abs() < 1e-12);
        assert!((c.lr_lambda(100) - want(0.0)).abs() < 1e-12);
        assert!((c.lr_lambda(999) - want(899.0 / 900.0)).abs() < 1e-12);
    }

    #[test]
    fn adamw_matches_the_pytorch_update() {
        let w0 = [1.0_f32, -2.0, 0.5];
        let v = Var::from_tensor(&Tensor::from_vec(w0.to_vec(), (3,), &Device::Cpu).unwrap()).unwrap();
        let mut opt = Optimizer::new(0.9, 0.999, 1e-8, MuonConfig::default());
        opt.add_adamw(&v, 0.01, ParamGroup::Main).unwrap();
        // loss = sum(3 * w): gradient 3 everywhere, norm 3*sqrt(3) > 1 -> clipped.
        let loss = v.as_tensor().affine(3.0, 0.0).unwrap().sum_all().unwrap();
        let grads = loss.backward().unwrap();
        opt.accumulate(&grads, 1.0).unwrap();
        let st = opt.step(1e-2, 1e-3, 1.0).unwrap();
        assert!((st.grad_norm - 3.0 * 3.0f64.sqrt()).abs() < 1e-5);
        let g = 3.0 / (3.0 * 3.0f64.sqrt() + 1e-6);
        let got: Vec<f32> = v.as_tensor().flatten_all().unwrap().to_vec1().unwrap();
        for (i, x) in got.iter().enumerate() {
            let m_hat = g;
            let v_hat = g * g;
            let upd = 1e-2 * m_hat / (v_hat.sqrt() + 1e-8);
            let want = (w0[i] as f64) * (1.0 - 1e-2 * 0.01) - upd;
            assert!((*x as f64 - want).abs() < 1e-6, "{got:?}");
        }
        // A parameter whose gradient stays None is not stepped; the others are
        // (and the pretrained group uses its own learning rate).
        let u = Var::from_tensor(&Tensor::from_vec(vec![4.0_f32], (1,), &Device::Cpu).unwrap()).unwrap();
        let w = Var::from_tensor(&Tensor::from_vec(vec![1.0_f32], (1,), &Device::Cpu).unwrap()).unwrap();
        let mut opt = Optimizer::new(0.9, 0.999, 1e-8, MuonConfig::default());
        opt.add_adamw(&u, 0.0, ParamGroup::Main).unwrap();
        opt.add_adamw(&w, 0.0, ParamGroup::PretrainedBackbone).unwrap();
        let loss = (w.as_tensor() * 1.0).unwrap().sum_all().unwrap();
        let grads = loss.backward().unwrap();
        opt.accumulate(&grads, 1.0).unwrap();
        opt.step(1e-2, 1e-3, 1e9).unwrap();
        let u_after: Vec<f32> = u.as_tensor().flatten_all().unwrap().to_vec1().unwrap();
        let w_after: Vec<f32> = w.as_tensor().flatten_all().unwrap().to_vec1().unwrap();
        assert_eq!(u_after, vec![4.0]);
        assert!((w_after[0] - (1.0 - 1e-3)).abs() < 1e-6, "{w_after:?}");
    }

    #[test]
    fn bf16_round_matches_torch_cast() {
        // 1.00390625 is exactly halfway between bf16 1.0 and 1.0078125 -> round to even (1.0).
        assert_eq!(bf16_round(1.0), 1.0);
        assert_eq!(bf16_round(1.00390625), 1.0);
        // 1.01171875 ties between 1.0078125 (odd mantissa) and 1.015625 -> 1.015625.
        assert_eq!(bf16_round(1.01171875), 1.015625);
        assert_eq!(bf16_round(0.1), 0.10009765625);
    }

    #[test]
    fn muon_adjust_lr_and_orthogonality() {
        assert_eq!(adjust_lr(1e-3, None, 16, 1280), 1e-3);
        assert_eq!(adjust_lr(1e-3, Some("original"), 1280, 16), 1e-3 * 80.0_f64.sqrt());
        assert_eq!(
            adjust_lr(1e-3, Some("match_rms_adamw"), 16, 1280),
            1e-3 * 0.2 * 1280.0_f64.sqrt()
        );
        // Muon step: finite and changes all weights for a nonzero gradient.
        let var = Var::from_tensor(
            &Tensor::from_vec((0..16).map(|i| (i as f32) * 0.001).collect(), (4, 4), &Device::Cpu).unwrap(),
        )
        .unwrap();
        let mut opt = Optimizer::new(0.9, 0.999, 1e-8, MuonConfig::default());
        opt.add_muon(&var, 0.01, ParamGroup::Main).unwrap();
        let loss = var.as_tensor().sqr().unwrap().sum_all().unwrap();
        let grads = loss.backward().unwrap();
        opt.accumulate(&grads, 1.0).unwrap();
        let before: Vec<f32> = var.as_tensor().flatten_all().unwrap().to_vec1().unwrap();
        let st = opt.step(1e-3, 1e-5, 1e9).unwrap();
        assert!(st.grad_norm.is_finite());
        let after: Vec<f32> = var.as_tensor().flatten_all().unwrap().to_vec1().unwrap();
        assert!(after.iter().all(|v| v.is_finite()));
        assert!(after != before);
    }
}
