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
    groups: Vec<GroupInfo>,
    beta1: f64,
    beta2: f64,
    eps: f64,
    pub muon: MuonConfig,
}

/// One official parameter group (`irodori_tts/optim.py` partition).
struct GroupInfo {
    name: String,
    is_muon: bool,
    wd: f64,
    group: ParamGroup,
    params: Vec<usize>,
}

struct ParamState {
    var: Var,
    shape: Vec<usize>,
    is_muon: bool,
    m: Vec<f32>,
    v: Vec<f32>,
    step: u64,
    buf: Option<Vec<f32>>,
    wd: f64,
    group: ParamGroup,
    acc: Vec<f32>,
    has_grad: bool,
}

impl Optimizer {
    pub fn new(beta1: f64, beta2: f64, eps: f64, muon: MuonConfig) -> Self {
        Self {
            params: Vec::new(),
            groups: Vec::new(),
            beta1,
            beta2,
            eps,
            muon,
        }
    }

    /// Register one official parameter group in `param_groups` order.
    pub fn add_group(
        &mut self,
        name: &str,
        is_muon: bool,
        wd: f64,
        group: ParamGroup,
        vars: &[(&str, &Var)],
    ) -> Result<()> {
        if vars.is_empty() {
            return Ok(());
        }
        let mut indices = Vec::with_capacity(vars.len());
        for &(_pname, var) in vars {
            let shape = var.as_tensor().dims().to_vec();
            if is_muon && shape.len() != 2 {
                return Err(candle_core::Error::Msg(format!(
                    "Muon only supports 2D parameters, got {:?}",
                    shape
                )));
            }
            let n = var.as_tensor().elem_count();
            indices.push(self.params.len());
            self.params.push(ParamState {
                var: var.clone(),
                shape,
                is_muon,
                m: if is_muon { Vec::new() } else { vec![0.0; n] },
                v: if is_muon { Vec::new() } else { vec![0.0; n] },
                step: 0,
                buf: if is_muon { Some(vec![0.0; n]) } else { None },
                wd,
                group,
                acc: vec![0.0; n],
                has_grad: false,
            });
        }
        self.groups.push(GroupInfo {
            name: name.to_string(),
            is_muon,
            wd,
            group,
            params: indices,
        });
        Ok(())
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn add_adamw(&mut self, var: &Var, wd: f64, group: ParamGroup) -> Result<()> {
        let name = format!("group_{}", self.groups.len());
        self.add_group(&name, false, wd, group, &[("p", var)])
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn add_muon(&mut self, var: &Var, wd: f64, group: ParamGroup) -> Result<()> {
        let name = format!("group_{}", self.groups.len());
        self.add_group(&name, true, wd, group, &[("p", var)])
    }

    pub fn num_groups(&self) -> usize {
        self.groups.len()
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

    /// `ScalarLRScheduler.state_dict()["base_lrs"]`: one entry per parameter group, in
    /// `param_groups` order (muon groups then aux groups for `MuonWithAuxAdamW`).
    pub fn base_lrs(&self, main_lr: f64, pretrained_lr: f64) -> Vec<f64> {
        self.groups
            .iter()
            .map(|g| match g.group {
                ParamGroup::Main => main_lr,
                ParamGroup::PretrainedBackbone => pretrained_lr,
            })
            .collect()
    }

    /// `optimizer.state_dict()` in the exact structure of torch's `AdamW.state_dict()` /
    /// `MuonWithAuxAdamW.state_dict()`: `{"state": {index: {...}}, "param_groups": [...]}`
    /// (or `{"muon": {...}, "aux": {...}|null}`). Each (sub-)optimizer numbers its own
    /// parameters from 0, as torch's `Optimizer.state_dict()` does
    /// (`param_mappings` / `start_index` per optimizer). Tensors are appended to `bin`
    /// (little-endian F32) and referenced from the JSON as
    /// `{"dtype":"float32","shape":[...],"offset":N,"numel":K}`.
    pub fn state_dict_json(
        &self,
        optimizer_name: &str,
        main_lr_now: f64,
        pretrained_lr_now: f64,
        bin: &mut Vec<u8>,
    ) -> Result<serde_json::Value> {
        let lr_of = |g: &GroupInfo| match g.group {
            ParamGroup::Main => main_lr_now,
            ParamGroup::PretrainedBackbone => pretrained_lr_now,
        };
        let adamw_group = |g: &GroupInfo, params: &[usize]| -> serde_json::Value {
            serde_json::json!({
                "lr": lr_of(g),
                "weight_decay": g.wd,
                "betas": [self.beta1, self.beta2],
                "eps": self.eps,
                "amsgrad": false,
                "maximize": false,
                "foreach": null,
                "capturable": false,
                "differentiable": false,
                "fused": null,
                "params": params,
                "group_name": g.name,
            })
        };
        let muon_group = |g: &GroupInfo, params: &[usize]| -> serde_json::Value {
            serde_json::json!({
                "lr": lr_of(g),
                "weight_decay": g.wd,
                "momentum": self.muon.momentum,
                "nesterov": self.muon.nesterov,
                "ns_coefficients": [self.muon.ns_coefficients.0, self.muon.ns_coefficients.1, self.muon.ns_coefficients.2],
                "eps": self.muon.eps,
                "ns_steps": self.muon.ns_steps,
                "adjust_lr_fn": self.muon.adjust_lr_fn,
                "params": params,
                "group_name": g.name,
            })
        };
        if optimizer_name == "adamw" {
            let mut state = serde_json::Map::new();
            let mut groups: Vec<serde_json::Value> = Vec::new();
            let mut next = 0usize;
            for g in &self.groups {
                let mut local = Vec::with_capacity(g.params.len());
                for &idx in &g.params {
                    let k = next;
                    next += 1;
                    local.push(k);
                    state.insert(k.to_string(), adamw_state_entry(&self.params[idx], bin));
                }
                groups.push(adamw_group(g, &local));
            }
            Ok(serde_json::json!({"state": serde_json::Value::Object(state), "param_groups": groups}))
        } else {
            // MuonWithAuxAdamW.state_dict() = {"muon": muon_opt.state_dict(), "aux":
            // aux_opt.state_dict()}: two independent optimizers, each numbering its own
            // parameters 0..n-1.
            let mut muon_state = serde_json::Map::new();
            let mut muon_groups = Vec::new();
            let mut muon_next = 0usize;
            let mut aux_state = serde_json::Map::new();
            let mut aux_groups = Vec::new();
            let mut aux_next = 0usize;
            for g in &self.groups {
                if g.is_muon {
                    let mut local = Vec::with_capacity(g.params.len());
                    for &idx in &g.params {
                        let k = muon_next;
                        muon_next += 1;
                        local.push(k);
                        muon_state.insert(k.to_string(), muon_state_entry(&self.params[idx], bin));
                    }
                    muon_groups.push(muon_group(g, &local));
                } else {
                    let mut local = Vec::with_capacity(g.params.len());
                    for &idx in &g.params {
                        let k = aux_next;
                        aux_next += 1;
                        local.push(k);
                        aux_state.insert(k.to_string(), adamw_state_entry(&self.params[idx], bin));
                    }
                    aux_groups.push(adamw_group(g, &local));
                }
            }
            let aux = if aux_groups.is_empty() {
                serde_json::Value::Null
            } else {
                serde_json::json!({"state": serde_json::Value::Object(aux_state), "param_groups": aux_groups})
            };
            Ok(serde_json::json!({
                "muon": {"state": serde_json::Value::Object(muon_state), "param_groups": muon_groups},
                "aux": aux,
            }))
        }
    }

    /// Restore optimizer buffers from `state_dict_json` + its tensor buffer.
    pub fn import_state_json(&mut self, optimizer_name: &str, v: &serde_json::Value, bin: &[u8]) -> Result<()> {
        let read = |t: &serde_json::Value| -> Result<Vec<f32>> {
            let off = t["offset"].as_u64().unwrap_or(0) as usize;
            let n = t["numel"].as_u64().unwrap_or(0) as usize;
            if off + n * 4 > bin.len() {
                return Err(candle_core::Error::Msg("trainer_state.bin: tensor out of bounds".to_string()));
            }
            Ok(bin[off..off + n * 4]
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        };
        let (muon_state, aux_state) = if optimizer_name == "adamw" {
            (None, Some(&v["state"]))
        } else {
            (Some(&v["muon"]["state"]), if v["aux"].is_null() { None } else { Some(&v["aux"]["state"]) })
        };
        let mut muon_local = 0usize;
        let mut aux_local = 0usize;
        for (idx, p) in self.params.iter_mut().enumerate() {
            // torch numbers each optimizer's parameters from 0 in param_groups order.
            let key: usize = if optimizer_name == "adamw" {
                idx
            } else if p.is_muon {
                let k = muon_local;
                muon_local += 1;
                k
            } else {
                let k = aux_local;
                aux_local += 1;
                k
            };
            let entry = if p.is_muon {
                muon_state.and_then(|st| st.as_object()).and_then(|m| m.get(&key.to_string()))
            } else {
                aux_state.and_then(|st| st.as_object()).and_then(|m| m.get(&key.to_string()))
            };
            let Some(e) = entry else {
                return Err(candle_core::Error::Msg(format!(
                    "trainer_state optimizer state is missing parameter {key}"
                )));
            };
            let n = p.acc.len();
            if p.is_muon {
                let b = read(&e["momentum_buffer"])?;
                if b.len() != n {
                    return Err(candle_core::Error::Msg("Muon momentum_buffer length mismatch".to_string()));
                }
                p.buf = Some(b);
            } else {
                let step = read(&e["step"])?;
                let m = read(&e["exp_avg"])?;
                let vv = read(&e["exp_avg_sq"])?;
                if m.len() != n || vv.len() != n {
                    return Err(candle_core::Error::Msg("AdamW state length mismatch".to_string()));
                }
                p.step = step.first().copied().unwrap_or(0.0).round() as u64;
                p.m = m;
                p.v = vv;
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


fn append_tensor(bin: &mut Vec<u8>, shape: &[usize], vals: &[f32]) -> serde_json::Value {
    let offset = bin.len() as u64;
    for x in vals {
        bin.extend_from_slice(&x.to_le_bytes());
    }
    serde_json::json!({
        "dtype": "float32",
        "shape": shape,
        "offset": offset,
        "numel": vals.len(),
    })
}

fn adamw_state_entry(p: &ParamState, bin: &mut Vec<u8>) -> serde_json::Value {
    let step = append_tensor(bin, &[], &[p.step as f32]);
    let exp_avg = append_tensor(bin, &p.shape, &p.m);
    let exp_avg_sq = append_tensor(bin, &p.shape, &p.v);
    serde_json::json!({"step": step, "exp_avg": exp_avg, "exp_avg_sq": exp_avg_sq})
}

fn muon_state_entry(p: &ParamState, bin: &mut Vec<u8>) -> serde_json::Value {
    serde_json::json!({"momentum_buffer": append_tensor(bin, &p.shape, p.buf.as_ref().unwrap())})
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

    fn sample_opt(muon_name: &str) -> (Optimizer, Vec<Var>) {
        let dev = Device::Cpu;
        let mk = |dims: &[usize]| {
            Var::from_tensor(&Tensor::zeros(dims, candle_core::DType::F32, &dev).unwrap()).unwrap()
        };
        let m1 = mk(&[4, 8]);
        let m2 = mk(&[3, 5]);
        let a1 = mk(&[6]);
        let a2 = mk(&[4, 4]);
        let mut opt = Optimizer::new(0.9, 0.999, 1e-8, MuonConfig::default());
        if muon_name == "adamw" {
            opt.add_group("main_decay", false, 0.01, ParamGroup::Main, &[("a", &m1), ("b", &a2)]).unwrap();
            opt.add_group("main_no_decay", false, 0.0, ParamGroup::Main, &[("c", &a1)]).unwrap();
            opt.add_group("pretrained_text_encoder_decay", false, 0.01, ParamGroup::PretrainedBackbone, &[("d", &m2)]).unwrap();
        } else {
            opt.add_group("main_muon_decay", true, 0.01, ParamGroup::Main, &[("a", &m1)]).unwrap();
            opt.add_group("main_muon_no_decay", true, 0.0, ParamGroup::Main, &[("b", &m2)]).unwrap();
            opt.add_group("main_aux_decay", false, 0.01, ParamGroup::Main, &[("c", &a1)]).unwrap();
            opt.add_group("main_aux_no_decay", false, 0.0, ParamGroup::Main, &[("d", &a2)]).unwrap();
        }
        // non-zero state so the round trip is meaningful
        for (i, p) in opt.params.iter_mut().enumerate() {
            let n = p.acc.len();
            if p.is_muon {
                let b = p.buf.as_mut().unwrap();
                for (j, x) in b.iter_mut().enumerate() {
                    *x = 0.1 * (i + 1) as f32 + j as f32 * 1e-3;
                }
            } else {
                p.step = (i + 1) as u64;
                for j in 0..n {
                    p.m[j] = 0.2 * (i + 1) as f32 + j as f32 * 1e-3;
                    p.v[j] = 0.3 * (i + 1) as f32 + j as f32 * 1e-4;
                }
            }
        }
        (opt, vec![m1, m2, a1, a2])
    }

    #[test]
    fn state_dict_json_matches_torch_layout_and_roundtrips() {
        // AdamW: one state dict with params numbered 0.. across groups.
        let (opt, _) = sample_opt("adamw");
        let mut bin = Vec::new();
        let j = opt.state_dict_json("adamw", 1e-4, 1e-5, &mut bin).unwrap();
        assert_eq!(j.as_object().unwrap().len(), 2);
        let groups = j["param_groups"].as_array().unwrap();
        assert_eq!(groups.len(), 3);
        assert_eq!(groups[0]["params"], serde_json::json!([0, 1]));
        assert_eq!(groups[1]["params"], serde_json::json!([2]));
        assert_eq!(groups[2]["params"], serde_json::json!([3]));
        assert_eq!(groups[2]["lr"].as_f64().unwrap(), 1e-5);
        let st = j["state"].as_object().unwrap();
        for k in 0..4 {
            let e = &st[&k.to_string()];
            assert_eq!(e["step"]["shape"], serde_json::json!([]));
            assert_eq!(e["step"]["numel"], 1);
            assert!(e["exp_avg"]["numel"].as_u64().unwrap() > 0);
        }
        // group keys follow torch AdamW
        for key in ["lr", "weight_decay", "betas", "eps", "amsgrad", "maximize", "foreach", "capturable", "differentiable", "fused", "params", "group_name"] {
            assert!(groups[0].get(key).is_some(), "missing {key}");
        }
        let (mut opt2, _) = sample_opt("adamw");
        opt2.import_state_json("adamw", &j, &bin).unwrap();
        for (a, b) in opt.params.iter().zip(opt2.params.iter()) {
            assert_eq!(a.step, b.step);
            assert_eq!(a.m, b.m);
            assert_eq!(a.v, b.v);
        }

        // MuonWithAuxAdamW: {"muon": ..., "aux": ...}; each numbers its params from 0.
        let (opt, _) = sample_opt("muon");
        let mut bin = Vec::new();
        let j = opt.state_dict_json("muon", 1e-4, 1e-5, &mut bin).unwrap();
        assert_eq!(j.as_object().unwrap().len(), 2);
        let mg = j["muon"]["param_groups"].as_array().unwrap();
        let ag = j["aux"]["param_groups"].as_array().unwrap();
        assert_eq!(mg[0]["params"], serde_json::json!([0]));
        assert_eq!(mg[1]["params"], serde_json::json!([1]));
        assert_eq!(ag[0]["params"], serde_json::json!([0]));
        assert_eq!(ag[1]["params"], serde_json::json!([1]));
        let ms = j["muon"]["state"].as_object().unwrap();
        assert!(ms.contains_key("0") && ms.contains_key("1") && !ms.contains_key("2"));
        assert!(ms["0"].get("momentum_buffer").is_some());
        assert!(ms["0"].get("exp_avg").is_none());
        let as_ = j["aux"]["state"].as_object().unwrap();
        assert!(as_.contains_key("0") && as_.contains_key("1") && !as_.contains_key("2"));
        assert!(as_["0"].get("exp_avg").is_some() && as_["0"].get("step").is_some());
        for key in ["lr", "weight_decay", "momentum", "nesterov", "ns_coefficients", "eps", "ns_steps", "adjust_lr_fn", "params", "group_name"] {
            assert!(mg[0].get(key).is_some(), "missing muon group key {key}");
        }
        let (mut opt2, _) = sample_opt("muon");
        opt2.import_state_json("muon", &j, &bin).unwrap();
        for (a, b) in opt.params.iter().zip(opt2.params.iter()) {
            assert_eq!(a.buf, b.buf);
            assert_eq!(a.step, b.step);
            assert_eq!(a.m, b.m);
            assert_eq!(a.v, b.v);
        }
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
