//! Duration Predictor (`duration.*` 36 tensors): port of the official
//! `irodori_tts/duration_predictor.py` + `duration_units.py` (single-clip, no padding).
//! Trained in full during LoRA fine-tuning (`lora_modules_to_save: auto`).

use candle_core::{Device, Result, Tensor, Var, D};
use candle_nn::ops::silu;

use crate::gguf_loader::GgufModel;

pub const DURATION_MAX_LOG_RATE: f64 = 3.0;

struct DurationBlock {
    norm: Var,
    mod_w: Var, // [3*dim, speaker_dim]
    mod_b: Var, // [3*dim]
    caption_mod_w: Var, // [3*dim, caption_dim] (no bias)
    style_mod_w: Var,
    ffn_gate: Var,
    ffn_up: Var,
    ffn_down: Var,
}

pub struct DurationPredictor {
    in_proj_w: Var, // [dim, text_dim]
    in_proj_b: Var,
    blocks: Vec<DurationBlock>,
    out_norm: Var,
    out_proj_w: Var, // [1, dim]
    out_proj_b: Var,
    scope_norm: Var,
    scope_proj_w: Var,
    scope_proj_b: Var,
    unit_norm: Var,
    unit_proj_w: Var,
    unit_proj_b: Var,
    null_speaker: Var,
    pub eps: f64,
    pub dim: usize,
}

/// Per-token layout for one clip (no padding): port of `build_duration_token_layout`.
/// `scope_sources[i][k]` is the flat index of the enclosing open tag of pair type `k`
/// (-1 if none): a token inside nested tags of different types sums all their rates.
#[derive(Debug, Clone)]
pub struct DurationLayout {
    pub silent: Vec<bool>,
    pub unit: Vec<i64>,               // -1 outside bracket units
    pub scope_sources: Vec<Vec<i64>>, // [token][pair type]
    pub num_units: usize,
}

fn bracket_code(token: &str) -> i8 {
    let brackets: Vec<char> = token.chars().filter(|c| *c == '[' || *c == ']').collect();
    if brackets.is_empty() {
        return 0;
    }
    let mut code = 0i8;
    if let Some(pos) = brackets.iter().position(|c| *c == '[') {
        code |= 1; // BRACKET_OPEN
        if brackets[pos + 1..].iter().any(|c| *c == ']') {
            code |= 8; // BRACKET_SELF_CLOSED
        }
    }
    if brackets[0] == ']' {
        code |= 2; // BRACKET_CLOSE_FIRST
    }
    if *brackets.last().unwrap() == '[' {
        code |= 4; // BRACKET_INSIDE_AFTER
    }
    code
}

/// Per-token-id bracket codes computed from the GGUF tokenizer vocabulary.
pub fn bracket_codes_from_tokens(tokens: &[String]) -> Vec<i8> {
    tokens.iter().map(|t| bracket_code(t)).collect()
}

/// 1-D port of the official layout builder (all tokens valid).
pub fn build_layout(
    ids: &[i32],
    bracket_codes: &[i8],
    scope_open: &[i32],
    scope_close: &[i32],
) -> DurationLayout {
    let n = ids.len();
    let mut code = vec![0i8; n];
    for (i, &id) in ids.iter().enumerate() {
        if id >= 0 && (id as usize) < bracket_codes.len() {
            code[i] = bracket_codes[id as usize];
        }
    }
    let has_bracket: Vec<bool> = code.iter().map(|&c| c != 0).collect();
    let opens: Vec<bool> = code.iter().map(|&c| (c & 1) != 0).collect();
    let close_first: Vec<bool> = code.iter().map(|&c| (c & 2) != 0).collect();
    let inside_after: Vec<bool> = code.iter().map(|&c| (c & 4) != 0).collect();
    let self_closed: Vec<bool> = code.iter().map(|&c| (c & 8) != 0).collect();

    let mut last_bracket = vec![-1i64; n];
    let mut cur = -1i64;
    for i in 0..n {
        if has_bracket[i] {
            cur = i as i64;
        }
        last_bracket[i] = cur;
    }
    let mut state_after = vec![false; n];
    for i in 0..n {
        let lb = last_bracket[i];
        state_after[i] = lb >= 0 && inside_after[lb as usize];
    }
    let mut inside_before = vec![false; n];
    for i in 1..n {
        inside_before[i] = state_after[i - 1];
    }
    let mut next_bracket = vec![n; n];
    let mut nb = n;
    for i in (0..n).rev() {
        next_bracket[i] = nb;
        if has_bracket[i] {
            nb = i;
        }
    }
    let mut closed_at_open = vec![false; n];
    for i in 0..n {
        if opens[i] {
            let nb_i = next_bracket[i];
            let next_closes = nb_i < n && close_first[nb_i];
            closed_at_open[i] = if inside_after[i] { next_closes } else { self_closed[i] };
        }
    }
    let mut last_open = vec![-1i64; n];
    let mut lo = -1i64;
    for i in 0..n {
        if opens[i] {
            lo = i as i64;
        }
        last_open[i] = lo;
    }
    let mut member = vec![false; n];
    let mut start = vec![false; n];
    let mut silent = vec![false; n];
    for i in 0..n {
        let lo_i = last_open[i];
        let unit_closed = lo_i >= 0 && closed_at_open[lo_i as usize];
        member[i] = (inside_before[i] || opens[i]) && unit_closed;
        start[i] = member[i] && opens[i];
        silent[i] = member[i];
    }

    // Scope tags (<whisper> etc.): per pair type, track the currently open tag of that
    // type (stacks); a token inside nested tags of different types sees all of them.
    let k_pairs = scope_open.len();
    let mut scope_sources = vec![vec![-1i64; k_pairs]; n];
    let mut stacks: Vec<Vec<usize>> = vec![Vec::new(); k_pairs];
    for i in 0..n {
        let mut open_k: Option<usize> = None;
        let mut close_k: Option<usize> = None;
        for (k, &oid) in scope_open.iter().enumerate() {
            if ids[i] == oid {
                open_k = Some(k);
            }
        }
        for (k, &cid) in scope_close.iter().enumerate() {
            if ids[i] == cid {
                close_k = Some(k);
            }
        }
        if open_k.is_some() || close_k.is_some() {
            silent[i] = true;
        }
        if let Some(k) = open_k {
            stacks[k].push(i);
        }
        if let Some(k) = close_k {
            stacks[k].pop();
        }
        if open_k.is_none() && close_k.is_none() {
            for (k, st) in stacks.iter().enumerate() {
                if let Some(&j) = st.last() {
                    scope_sources[i][k] = j as i64;
                }
            }
        }
    }

    let mut unit = vec![-1i64; n];
    let mut uid: i64 = -1;
    for i in 0..n {
        if start[i] {
            uid += 1;
        }
        if member[i] {
            unit[i] = uid;
        }
    }
    DurationLayout {
        silent,
        unit,
        scope_sources,
        num_units: (uid + 1).max(0) as usize,
    }
}

fn rms(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    let sq = x.sqr()?.mean_keepdim(D::Minus1)?;
    let inv = (sq + eps)?.sqrt()?.recip()?;
    x.broadcast_mul(&inv)?.broadcast_mul(weight)
}

fn linear(x: &Tensor, w_out_in: &Tensor, b: Option<&Tensor>) -> Result<Tensor> {
    let y = x.matmul(&w_out_in.t()?)?;
    match b {
        Some(b) => y.broadcast_add(b),
        None => Ok(y),
    }
}

impl DurationPredictor {
    pub fn load(m: &mut GgufModel, device: &Device) -> Result<Self> {
        let eps = m.meta_f32("irodori-tts.norm_eps")? as f64;
        let mut var = |name: &str| -> Result<Var> {
            let t = m.load_f32(name, device)?;
            Var::from_tensor(&t)
        };
        let in_proj_w = var("duration.in_proj.weight")?;
        let in_proj_b = var("duration.in_proj.bias")?;
        let mut blocks = Vec::with_capacity(3);
        for i in 0..3 {
            let p = format!("duration.blk.{i}.");
            blocks.push(DurationBlock {
                norm: var(&format!("{p}norm"))?,
                mod_w: var(&format!("{p}mod.weight"))?,
                mod_b: var(&format!("{p}mod.bias"))?,
                caption_mod_w: var(&format!("{p}caption_mod.weight"))?,
                style_mod_w: var(&format!("{p}style_mod.weight"))?,
                ffn_gate: var(&format!("{p}ffn_gate"))?,
                ffn_up: var(&format!("{p}ffn_up"))?,
                ffn_down: var(&format!("{p}ffn_down"))?,
            });
        }
        let out_norm = var("duration.out_norm")?;
        let out_proj_w = var("duration.out_proj.weight")?;
        let out_proj_b = var("duration.out_proj.bias")?;
        let scope_norm = var("duration.scope_norm")?;
        let scope_proj_w = var("duration.scope_proj.weight")?;
        let scope_proj_b = var("duration.scope_proj.bias")?;
        let unit_norm = var("duration.unit_norm")?;
        let unit_proj_w = var("duration.unit_proj.weight")?;
        let unit_proj_b = var("duration.unit_proj.bias")?;
        let null_speaker = var("duration.null_speaker")?;
        let dim = m.meta_u32("irodori-tts.duration.hidden_dim").unwrap_or(1024) as usize;
        Ok(Self {
            in_proj_w,
            in_proj_b,
            blocks,
            out_norm,
            out_proj_w,
            out_proj_b,
            scope_norm,
            scope_proj_w,
            scope_proj_b,
            unit_norm,
            unit_proj_w,
            unit_proj_b,
            null_speaker,
            eps,
            dim,
        })
    }

    /// All 36 trainable variables with their GGUF tensor names.
    pub fn named_vars(&self) -> Vec<(String, Var)> {
        let mut out: Vec<(String, Var)> = vec![
            ("duration.in_proj.weight".into(), self.in_proj_w.clone()),
            ("duration.in_proj.bias".into(), self.in_proj_b.clone()),
        ];
        for (i, b) in self.blocks.iter().enumerate() {
            let p = format!("duration.blk.{i}.");
            out.extend([
                (format!("{p}norm"), b.norm.clone()),
                (format!("{p}mod.weight"), b.mod_w.clone()),
                (format!("{p}mod.bias"), b.mod_b.clone()),
                (format!("{p}caption_mod.weight"), b.caption_mod_w.clone()),
                (format!("{p}style_mod.weight"), b.style_mod_w.clone()),
                (format!("{p}ffn_gate"), b.ffn_gate.clone()),
                (format!("{p}ffn_up"), b.ffn_up.clone()),
                (format!("{p}ffn_down"), b.ffn_down.clone()),
            ]);
        }
        out.extend([
            ("duration.out_norm".into(), self.out_norm.clone()),
            ("duration.out_proj.weight".into(), self.out_proj_w.clone()),
            ("duration.out_proj.bias".into(), self.out_proj_b.clone()),
            ("duration.scope_norm".into(), self.scope_norm.clone()),
            ("duration.scope_proj.weight".into(), self.scope_proj_w.clone()),
            ("duration.scope_proj.bias".into(), self.scope_proj_b.clone()),
            ("duration.unit_norm".into(), self.unit_norm.clone()),
            ("duration.unit_proj.weight".into(), self.unit_proj_w.clone()),
            ("duration.unit_proj.bias".into(), self.unit_proj_b.clone()),
            ("duration.null_speaker".into(), self.null_speaker.clone()),
        ]);
        out
    }

    pub fn null_speaker_vec(&self) -> Tensor {
        self.null_speaker.as_tensor().clone()
    }

    /// `(log1p(frames) scalar tensor, frames_total scalar)`. Single clip, all tokens valid.
    /// `text_state`: `[1, S, 512]`; `speaker_vec`: `[768]`; `voice_vec`/`style_vec`: `[512]`.
    pub fn forward(
        &self,
        text_state: &Tensor,
        speaker_vec: &Tensor,
        voice_vec: &Tensor,
        style_vec: &Tensor,
        layout: &DurationLayout,
    ) -> Result<(Tensor, Tensor)> {
        let text = text_state.squeeze(0)?; // [S, 512]
        let s_len = text.dim(0)?;
        let mut h = linear(&text, &self.in_proj_w.as_tensor(), Some(&self.in_proj_b.as_tensor()))?;

        let silu_speaker = silu(speaker_vec)?.unsqueeze(0)?; // [1, 768]
        let silu_voice = silu(voice_vec)?.unsqueeze(0)?; // [1, 512]
        let silu_style = silu(style_vec)?.unsqueeze(0)?;
        for blk in &self.blocks {
            let hn = rms(&h, &blk.norm.as_tensor(), self.eps)?;
            let modulation = (
                linear(&silu_speaker, &blk.mod_w.as_tensor(), Some(&blk.mod_b.as_tensor()))?
                    + linear(&silu_voice, &blk.caption_mod_w.as_tensor(), None)?
                    + linear(&silu_style, &blk.style_mod_w.as_tensor(), None)?
            )?; // [1, 3*dim]
            let shift = modulation.narrow(1, 0, self.dim)?;
            let scale = modulation.narrow(1, self.dim, self.dim)?;
            let gate = modulation.narrow(1, 2 * self.dim, self.dim)?;
            let h_shift = hn.broadcast_mul(&(scale + 1.0)?)?.broadcast_add(&shift)?;

            let gate_act = silu(&linear(&h_shift, &blk.ffn_gate.as_tensor(), None)?)?;
            let up = linear(&h_shift, &blk.ffn_up.as_tensor(), None)?;
            let m = (gate_act * up)?;
            let mlp = linear(&m, &blk.ffn_down.as_tensor(), None)?;
            let g = gate.tanh()?;
            h = (&h + mlp.broadcast_mul(&g)?)?;
        }

        // Token frames: softplus(token_out_proj(token_out_norm(h))).
        let hn = rms(&h, &self.out_norm.as_tensor(), self.eps)?;
        let logits = linear(&hn, &self.out_proj_w.as_tensor(), Some(&self.out_proj_b.as_tensor()))?; // [S, 1]
        // softplus(x) = log(1 + exp(x)) (stable: max(x,0) + log1p(exp(-|x|)))
        let frames = softplus(&logits)?;

        // Scope rate scaling: sum the alpha of every enclosing open tag (per pair type).
        let sn = rms(&h, &self.scope_norm.as_tensor(), self.eps)?;
        let alpha = linear(&sn, &self.scope_proj_w.as_tensor(), Some(&self.scope_proj_b.as_tensor()))?; // [S, 1]
        let alpha_flat = alpha.squeeze(1)?; // [S]
        let mut log_rate = Tensor::zeros((s_len,), candle_core::DType::F32, h.device())?;
        for k in 0..layout.scope_sources.first().map(|r| r.len()).unwrap_or(0) {
            let col: Vec<i64> = layout.scope_sources.iter().map(|row| row[k]).collect();
            let idx: Vec<u32> = col.iter().map(|&v| if v < 0 { 0u32 } else { v as u32 }).collect();
            let ind: Vec<f32> = col.iter().map(|&v| if v < 0 { 0.0 } else { 1.0 }).collect();
            let idx_t = Tensor::from_vec(idx, (s_len,), h.device())?;
            let gathered = alpha_flat.index_select(&idx_t, 0)?; // [S]
            let ind_t = Tensor::from_vec(ind, (s_len,), h.device())?;
            log_rate = (&log_rate + (gathered * ind_t)?)?;
        }
        let log_rate = log_rate.clamp(-DURATION_MAX_LOG_RATE, DURATION_MAX_LOG_RATE)?;
        let frames = (frames * log_rate.exp()?.unsqueeze(1)?)?;

        // Silent tokens add no frames.
        let keep: Vec<f32> = layout.silent.iter().map(|&s| if s { 0.0 } else { 1.0 }).collect();
        let keep_t = Tensor::from_vec(keep, (s_len, 1), h.device())?;
        let mut frames = (frames * keep_t)?;

        // Bracket units: pooled mean token state → one frame count shared across members.
        let un = rms(&h, &self.unit_norm.as_tensor(), self.eps)?;
        for u in 0..layout.num_units {
            let members: Vec<usize> = (0..s_len).filter(|&i| layout.unit[i] == u as i64).collect();
            if members.is_empty() {
                continue;
            }
            let mut mean_h: Option<Tensor> = None;
            for &i in &members {
                let row = un.narrow(0, i, 1)?;
                mean_h = Some(match mean_h {
                    None => row,
                    Some(acc) => (acc + row)?,
                });
            }
            let cnt = members.len() as f64;
            let mean_h = (mean_h.unwrap() / cnt)?;
            let logit = linear(&mean_h, &self.unit_proj_w.as_tensor(), Some(&self.unit_proj_b.as_tensor()))?;
            let share = (softplus(&logit)? / cnt)?; // [1, 1]
            let mut mask = vec![0.0_f32; s_len];
            for &i in &members {
                mask[i] = 1.0;
            }
            let mask_t = Tensor::from_vec(mask, (s_len, 1), h.device())?;
            frames = (&frames + share.broadcast_mul(&mask_t)?)?;
        }

        let total = frames.sum_all()?; // scalar
        let total_clamped = total.clamp(0.0, f64::INFINITY)?;
        let log_frames = (total_clamped + 1.0)?.log()?;
        Ok((log_frames, total))
    }

    /// Huber loss (delta) between predicted `log1p(frames)` and target log1p(num_frames).
    pub fn huber_loss(pred_log: &Tensor, target_log: f32, delta: f64) -> Result<Tensor> {
        let diff = (pred_log - target_log as f64)?;
        let abs = diff.abs()?;
        let over = (abs - delta)?.relu()?;
        let quad = (diff.sqr()? * 0.5)?;
        let lin = (over.sqr()? * 0.5)?;
        quad - lin
    }
}

fn softplus(x: &Tensor) -> Result<Tensor> {
    // max(x, 0) + log(1 + exp(-|x|))
    let zero = Tensor::zeros_like(x)?;
    let pos = x.broadcast_maximum(&zero)?;
    let abs = x.abs()?;
    let neg_abs = (abs * -1.0)?;
    let inner = ((neg_abs.exp()? + 1.0)?.log())?;
    pos + inner
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bracket_layout_basic() {
        // ids: [ "[", "a", "b", "]" ] with bracket codes 1,0,0,2
        let tokens: Vec<String> = vec!["[".into(), "a".into(), "b".into(), "]".into(), "<w>".into(), "</w>".into()];
        let codes = bracket_codes_from_tokens(&tokens);
        assert_eq!(codes[0], 5); // OPEN | INSIDE_AFTER (last bracket char is "[")
        assert_eq!(codes[3], 2);
        let ids = [0i32, 1, 2, 3];
        let layout = build_layout(&ids, &codes, &[4], &[5]);
        assert_eq!(layout.unit, vec![0, 0, 0, 0]);
        assert_eq!(layout.num_units, 1);
        assert!(layout.silent.iter().all(|&s| s));
        assert!(layout.scope_sources.iter().all(|row| row.iter().all(|&v| v == -1)));
    }

    #[test]
    fn scope_layout_basic() {
        let tokens: Vec<String> = vec!["<w>".into(), "a".into(), "b".into(), "</w>".into()];
        let codes = bracket_codes_from_tokens(&tokens);
        let ids = [0i32, 1, 2, 3];
        let layout = build_layout(&ids, &codes, &[0], &[3]);
        assert_eq!(layout.scope_sources[1][0], 0);
        assert_eq!(layout.scope_sources[2][0], 0);
        assert!(layout.scope_sources[0].iter().all(|&v| v == -1));
        assert!(layout.silent[0] && layout.silent[3]);
        assert!(!layout.silent[1]);
    }

    #[test]
    fn scope_layout_nested_different_types() {
        // <w><s>a</s>b</w>: 'a' inside both, 'b' inside w only.
        let tokens: Vec<String> = vec!["<w>".into(), "<s>".into(), "a".into(), "</s>".into(), "b".into(), "</w>".into()];
        let codes = bracket_codes_from_tokens(&tokens);
        let ids = [0i32, 1, 2, 3, 4, 5];
        let layout = build_layout(&ids, &codes, &[0, 1], &[5, 3]);
        assert_eq!(layout.scope_sources[2], vec![0, 1]);
        assert_eq!(layout.scope_sources[4], vec![0, -1]);
        assert!(layout.silent[0] && layout.silent[1] && layout.silent[3] && layout.silent[5]);
    }
}
