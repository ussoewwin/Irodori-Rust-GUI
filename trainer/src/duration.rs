//! Duration Predictor (`duration.*`, 36 tensors): the official
//! `irodori_tts/duration_predictor.py` + `duration_units.py` for one unpadded clip.
//! Trained in full during LoRA fine-tuning (`lora_modules_to_save: auto`), with the
//! official block dropout (`duration_dropout`, training only).

use candle_core::{Device, Result, Tensor, Var, D};
use candle_nn::ops::silu;
use rand::rngs::StdRng;
use rand::Rng;

use crate::gguf_loader::GgufModel;
use crate::lora::official_duration_parameters;

pub const DURATION_MAX_LOG_RATE: f64 = 3.0;

// Bit flags of the bracket characters of a token string (duration_units.py).
pub const BRACKET_OPEN: i8 = 1;
pub const BRACKET_CLOSE_FIRST: i8 = 2;
pub const BRACKET_INSIDE_AFTER: i8 = 4;
pub const BRACKET_SELF_CLOSED: i8 = 8;

/// One trainable parameter: `(official name, GGUF tensor, value)`.
pub struct NamedParam {
    pub name: String,
    pub gguf: String,
    pub var: Var,
}

struct DurationBlock {
    norm: Var,
    mod_w: Var, // modulation: [3*dim, speaker_dim]
    mod_b: Var,
    caption_mod_w: Var, // voice_modulation: [3*dim, caption_dim], no bias
    style_mod_w: Var,
    ffn_gate: Var, // mlp.w1
    ffn_up: Var,   // mlp.w3
    ffn_down: Var, // mlp.w2
}

pub struct DurationPredictor {
    params: Vec<NamedParam>,
    in_proj_w: Var,
    in_proj_b: Var,
    blocks: Vec<DurationBlock>,
    out_norm: Var,
    out_proj_w: Var,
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

/// Per-token layout of one clip: port of `build_duration_token_layout`.
/// `scope_sources[i][k]` is the flat index of the open tag of pair type `k` that encloses
/// token `i` (-1 if none); a token inside tags of several types sums all of their rates.
#[derive(Debug, Clone)]
pub struct DurationLayout {
    pub silent: Vec<bool>,
    pub unit: Vec<i64>,               // bracket unit of the token, -1 outside units
    pub scope_sources: Vec<Vec<i64>>, // [token][pair type]
    pub num_units: usize,
}

/// Verbatim port of `bracket_code`.
pub fn bracket_code(token: &str) -> i8 {
    let brackets: Vec<char> = token.chars().filter(|c| *c == '[' || *c == ']').collect();
    if brackets.is_empty() {
        return 0;
    }
    let mut code = 0i8;
    if let Some(pos) = brackets.iter().position(|c| *c == '[') {
        code |= BRACKET_OPEN;
        if brackets[pos + 1..].iter().any(|c| *c == ']') {
            code |= BRACKET_SELF_CLOSED;
        }
    }
    if brackets[0] == ']' {
        code |= BRACKET_CLOSE_FIRST;
    }
    if *brackets.last().unwrap() == '[' {
        code |= BRACKET_INSIDE_AFTER;
    }
    code
}

/// Per-token-ID bracket codes computed from the GGUF tokenizer vocabulary.
pub fn bracket_codes_from_tokens(tokens: &[String]) -> Vec<i8> {
    tokens.iter().map(|t| bracket_code(t)).collect()
}

/// Port of `build_duration_token_layout` for one clip whose tokens are all valid.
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
    let opens: Vec<bool> = code.iter().map(|&c| (c & BRACKET_OPEN) != 0).collect();
    let close_first: Vec<bool> = code.iter().map(|&c| (c & BRACKET_CLOSE_FIRST) != 0).collect();
    let inside_after: Vec<bool> = code.iter().map(|&c| (c & BRACKET_INSIDE_AFTER) != 0).collect();
    let self_closed: Vec<bool> = code.iter().map(|&c| (c & BRACKET_SELF_CLOSED) != 0).collect();

    // last_bracket = where(has_bracket, pos, -1).cummax
    let mut last_bracket = vec![-1i64; n];
    let mut cur = -1i64;
    for i in 0..n {
        if has_bracket[i] {
            cur = i as i64;
        }
        last_bracket[i] = cur;
    }
    let state_after: Vec<bool> = (0..n)
        .map(|i| last_bracket[i] >= 0 && inside_after[last_bracket[i] as usize])
        .collect();
    let mut inside_before = vec![false; n];
    for i in 1..n {
        inside_before[i] = state_after[i - 1];
    }

    // First bracket token at or after each position (seq_len when none).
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
    // last_open = where(opens, pos, -1).cummax
    let mut last_open = vec![-1i64; n];
    let mut lo = -1i64;
    for i in 0..n {
        if opens[i] {
            lo = i as i64;
        }
        last_open[i] = lo;
    }

    let mut silent = vec![false; n];
    let mut unit = vec![-1i64; n];
    let mut uid: i64 = -1;
    let mut start_seen = false;
    for i in 0..n {
        let unit_closed = last_open[i] >= 0 && closed_at_open[last_open[i] as usize];
        let member = (inside_before[i] || opens[i]) && unit_closed;
        if member && opens[i] {
            uid += 1;
            start_seen = true;
        }
        if member {
            unit[i] = uid;
            silent[i] = true;
        }
    }

    // Scope tags, one independent nesting per pair type: source[i][k] is the last open
    // tag of type k that is still open at token i.
    let k_pairs = scope_open.len().min(scope_close.len());
    let mut scope_sources: Vec<Vec<i64>> = vec![vec![-1i64; k_pairs]; n];
    let mut stacks: Vec<Vec<usize>> = vec![Vec::new(); k_pairs];
    for i in 0..n {
        let mut tag = false;
        for k in 0..k_pairs {
            if ids[i] == scope_open[k] {
                tag = true;
                stacks[k].push(i);
            }
            if ids[i] == scope_close[k] {
                tag = true;
                stacks[k].pop();
            }
        }
        if tag {
            silent[i] = true;
            continue;
        }
        for (k, st) in stacks.iter().enumerate() {
            if let Some(&j) = st.last() {
                scope_sources[i][k] = j as i64;
            }
        }
    }

    DurationLayout {
        silent,
        unit,
        scope_sources,
        num_units: if start_seen { (uid + 1) as usize } else { 0 },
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

/// `nn.Dropout(p)` in training mode: kept with probability 1-p, scaled by 1/(1-p).
fn dropout(x: &Tensor, p: f64, rng: &mut StdRng) -> Result<Tensor> {
    if p <= 0.0 {
        return Ok(x.clone());
    }
    let keep = 1.0 - p;
    let scale = (1.0 / keep) as f32;
    let mask: Vec<f32> = (0..x.elem_count())
        .map(|_| if rng.gen_bool(keep) { scale } else { 0.0 })
        .collect();
    let shape = x.shape().clone();
    let dev = x.device();
    x.broadcast_mul(&Tensor::from_vec(mask, shape, &dev)?)
}

/// softplus(x) = log(1 + exp(x)), evaluated stably.
fn softplus(x: &Tensor) -> Result<Tensor> {
    let zero = Tensor::zeros_like(x)?;
    let pos = x.broadcast_maximum(&zero)?;
    let neg_abs = (x.abs()? * -1.0)?;
    let inner = (neg_abs.exp()? + 1.0)?.log()?;
    pos + inner
}

impl DurationPredictor {
    pub fn load(m: &mut GgufModel, device: &Device) -> Result<Self> {
        let eps = m.meta_f32("irodori-tts.norm_eps")? as f64;
        let layers = m.meta_u32("irodori-tts.duration.num_layers").unwrap_or(3) as usize;
        let dim = m.meta_u32("irodori-tts.duration.hidden_dim").unwrap_or(1024) as usize;
        let mut params: Vec<NamedParam> = Vec::new();
        let mut vars: Vec<Var> = Vec::new();
        for (name, gguf) in official_duration_parameters(layers) {
            let var = Var::from_tensor(&m.load_f32(&gguf, device)?)?;
            vars.push(var.clone());
            params.push(NamedParam { name, gguf, var });
        }
        let mut it = vars.into_iter();
        let mut next = || it.next().expect("official_duration_parameters lists all 36 tensors");
        let null_speaker = next();
        let in_proj_w = next();
        let in_proj_b = next();
        let mut blocks = Vec::with_capacity(layers);
        for _ in 0..layers {
            blocks.push(DurationBlock {
                norm: next(),
                ffn_gate: next(),
                ffn_up: next(),
                ffn_down: next(),
                mod_w: next(),
                mod_b: next(),
                caption_mod_w: next(),
                style_mod_w: next(),
            });
        }
        let out_norm = next();
        let out_proj_w = next();
        let out_proj_b = next();
        let scope_norm = next();
        let scope_proj_w = next();
        let scope_proj_b = next();
        let unit_norm = next();
        let unit_proj_w = next();
        let unit_proj_b = next();
        debug_assert!(it.next().is_none());
        Ok(Self {
            params,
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

    pub fn named_params(&self) -> &[NamedParam] {
        &self.params
    }

    pub fn null_speaker_vec(&self) -> Tensor {
        self.null_speaker.as_tensor().clone()
    }

    /// Official `forward`: `log1p(frames)` (a 0-dim tensor) of one clip.
    /// `text_state`: `[S, 512]` (one row per token of `layout`); `speaker_vec`: `[768]`
    /// (the learned null vector when the row has no speaker); `voice_vec` / `style_vec`:
    /// `[512]` (zero when absent). `dropout_rng`: Some while training (applies the
    /// official `duration_dropout`), None to evaluate.
    pub fn forward(
        &self,
        text_state: &Tensor,
        speaker_vec: &Tensor,
        voice_vec: &Tensor,
        style_vec: &Tensor,
        layout: &DurationLayout,
        dropout_p: f64,
        dropout_rng: Option<&mut StdRng>,
    ) -> Result<Tensor> {
        let text = text_state.squeeze(0)?; // [S, 512]
        let s_len = text.dim(0)?;
        let dev = text.device();
        if layout.silent.len() != s_len {
            return Err(candle_core::Error::Msg(format!(
                "Duration layout covers {} tokens, text state has {s_len}",
                layout.silent.len()
            )));
        }
        let mut h = linear(&text, self.in_proj_w.as_tensor(), Some(self.in_proj_b.as_tensor()))?;

        let silu_speaker = silu(speaker_vec)?.unsqueeze(0)?;
        let silu_voice = silu(voice_vec)?.unsqueeze(0)?;
        let silu_style = silu(style_vec)?.unsqueeze(0)?;
        let mut rng = dropout_rng;
        for blk in &self.blocks {
            let hn = rms(&h, blk.norm.as_tensor(), self.eps)?;
            let modulation = (linear(&silu_speaker, blk.mod_w.as_tensor(), Some(blk.mod_b.as_tensor()))?
                + linear(&silu_voice, blk.caption_mod_w.as_tensor(), None)?
                + linear(&silu_style, blk.style_mod_w.as_tensor(), None)?)?; // [1, 3*dim]
            let shift = modulation.narrow(1, 0, self.dim)?;
            let scale = modulation.narrow(1, self.dim, self.dim)?;
            let gate = modulation.narrow(1, 2 * self.dim, self.dim)?;
            let h_shift = hn.broadcast_mul(&(scale + 1.0)?)?.broadcast_add(&shift)?;

            // SwiGLU: w2(silu(w1(h)) * w3(h))
            let m = (silu(&linear(&h_shift, blk.ffn_gate.as_tensor(), None)?)?
                * linear(&h_shift, blk.ffn_up.as_tensor(), None)?)?;
            let mlp = linear(&m, blk.ffn_down.as_tensor(), None)?;
            let out = mlp.broadcast_mul(&gate.tanh()?)?;
            let out = match rng.as_deref_mut() {
                Some(r) => dropout(&out, dropout_p, r)?,
                None => out,
            };
            h = (&h + out)?;
        }

        // Token frames: softplus(token_out_proj(token_out_norm(h))).
        let hn = rms(&h, self.out_norm.as_tensor(), self.eps)?;
        let logits = linear(&hn, self.out_proj_w.as_tensor(), Some(self.out_proj_b.as_tensor()))?;
        let mut frames = softplus(&logits)?; // [S, 1]

        // Scope rates: alpha of every enclosing open tag, one per pair type, summed.
        let k_pairs = layout.scope_sources.first().map(|r| r.len()).unwrap_or(0);
        if k_pairs > 0 {
            let sn = rms(&h, self.scope_norm.as_tensor(), self.eps)?;
            let alpha = linear(&sn, self.scope_proj_w.as_tensor(), Some(self.scope_proj_b.as_tensor()))?.squeeze(1)?; // [S]
            let mut log_rate = Tensor::zeros((s_len,), candle_core::DType::F32, &dev)?;
            for k in 0..k_pairs {
                let col: Vec<i64> = layout.scope_sources.iter().map(|row| row[k]).collect();
                let idx: Vec<u32> = col.iter().map(|&v| v.max(0) as u32).collect();
                let ind: Vec<f32> = col.iter().map(|&v| if v < 0 { 0.0 } else { 1.0 }).collect();
                let gathered = alpha.index_select(&Tensor::from_vec(idx, (s_len,), &dev)?, 0)?;
                log_rate = (&log_rate + (gathered * Tensor::from_vec(ind, (s_len,), &dev)?)?)?;
            }
            let exp_rate = log_rate.clamp(-DURATION_MAX_LOG_RATE, DURATION_MAX_LOG_RATE)?.exp()?;
            frames = (frames * exp_rate.unsqueeze(1)?)?;
        }

        // Scope tags and bracket members add no frames on their own.
        let keep: Vec<f32> = layout.silent.iter().map(|&s| if s { 0.0 } else { 1.0 }).collect();
        frames = (frames * Tensor::from_vec(keep, (s_len, 1), &dev)?)?;

        // Each closed [...] span is one unit: its mean token state predicts one count,
        // split evenly over the members.
        for u in 0..layout.num_units {
            let members: Vec<usize> = (0..s_len).filter(|&i| layout.unit[i] == u as i64).collect();
            if members.is_empty() {
                continue;
            }
            let rows: Vec<Tensor> = members
                .iter()
                .map(|&i| h.narrow(0, i, 1))
                .collect::<Result<_>>()?;
            let count = members.len() as f64;
            let refs: Vec<&Tensor> = rows.iter().collect();
            let mean = Tensor::cat(&refs, 0)?.mean(0)?.unsqueeze(0)?; // [1, dim] = sum / count
            let logits = linear(
                &rms(&mean, self.unit_norm.as_tensor(), self.eps)?,
                self.unit_proj_w.as_tensor(),
                Some(self.unit_proj_b.as_tensor()),
            )?;
            let share = (softplus(&logits)? / count)?; // [1, 1]
            let mut mask = vec![0.0_f32; s_len];
            for &i in &members {
                mask[i] = 1.0;
            }
            frames = (frames + share.broadcast_mul(&Tensor::from_vec(mask, (s_len, 1), &dev)?)?)?;
        }

        let total = frames.sum_all()?;
        let total = total.clamp(0.0, f64::INFINITY)?;
        Ok((total + 1.0)?.log()?)
    }
}

/// Official duration loss: Huber (delta) between the predicted and the target log1p(frames).
pub fn huber_loss(pred_log: &Tensor, target_log: f64, delta: f64) -> Result<Tensor> {
    let diff = (pred_log - target_log)?;
    let abs = diff.abs()?;
    let over = (abs - delta)?.relu()?;
    let quad = (diff.sqr()? * 0.5)?;
    let lin = (over.sqr()? * 0.5)?;
    quad - lin
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bracket_codes_follow_the_official_flags() {
        let codes = bracket_codes_from_tokens(&["[".into(), "]".into(), "[]".into(), "a]b".into(), "a[b".into(), "[a".into(), "ab".into()]);
        assert_eq!(codes[0], BRACKET_OPEN | BRACKET_INSIDE_AFTER); // "[" is last -> INSIDE_AFTER
        assert_eq!(codes[1], BRACKET_CLOSE_FIRST);
        assert_eq!(codes[2], BRACKET_OPEN | BRACKET_SELF_CLOSED);
        assert_eq!(codes[3], BRACKET_CLOSE_FIRST);
        assert_eq!(codes[4], BRACKET_OPEN | BRACKET_INSIDE_AFTER);
        assert_eq!(codes[5], BRACKET_OPEN | BRACKET_INSIDE_AFTER); // "[a"
        assert_eq!(codes[6], 0);
    }

    #[test]
    fn bracket_layout_basic() {
        // ids: [ "[", "a", "b", "]" ]
        let tokens: Vec<String> = vec!["[".into(), "a".into(), "b".into(), "]".into(), "<w>".into(), "</w>".into()];
        let codes = bracket_codes_from_tokens(&tokens);
        let ids = [0i32, 1, 2, 3];
        let layout = build_layout(&ids, &codes, &[4], &[5]);
        assert_eq!(layout.unit, vec![0, 0, 0, 0]);
        assert_eq!(layout.num_units, 1);
        assert!(layout.silent.iter().all(|&s| s));
        assert!(layout.scope_sources.iter().all(|row| row.iter().all(|&v| v == -1)));
        // An unclosed "[" opens no unit: everything stays a plain token.
        let ids = [0i32, 1, 2];
        let layout = build_layout(&ids, &codes, &[4], &[5]);
        assert_eq!(layout.unit, vec![-1, -1, -1]);
        assert_eq!(layout.num_units, 0);
        assert!(!layout.silent.iter().any(|&s| s));
    }

    #[test]
    fn scope_layout_basic() {
        let tokens: Vec<String> = vec!["<w>".into(), "a".into(), "b".into(), "</w>".into()];
        let codes = bracket_codes_from_tokens(&tokens);
        let ids = [0i32, 1, 2, 3];
        let layout = build_layout(&ids, &codes, &[0], &[3]);
        assert_eq!(layout.scope_sources[1], vec![0]);
        assert_eq!(layout.scope_sources[2], vec![0]);
        assert!(layout.scope_sources[0].iter().all(|&v| v == -1));
        assert!(layout.silent[0] && layout.silent[3]);
        assert!(!layout.silent[1]);
    }

    #[test]
    fn scope_layout_nested_different_types() {
        // <w><s>a</s>b</w>: 'a' inside both, 'b' inside w only.
        let tokens: Vec<String> = vec![
            "<w>".into(),
            "<s>".into(),
            "a".into(),
            "</s>".into(),
            "b".into(),
            "</w>".into(),
        ];
        let codes = bracket_codes_from_tokens(&tokens);
        let ids = [0i32, 1, 2, 3, 4, 5];
        let layout = build_layout(&ids, &codes, &[0, 1], &[5, 3]);
        assert_eq!(layout.scope_sources[2], vec![0, 1]);
        assert_eq!(layout.scope_sources[4], vec![0, -1]);
        assert!(layout.silent[0] && layout.silent[1] && layout.silent[3] && layout.silent[5]);
    }

    #[test]
    fn softplus_is_stable_and_matches_log1p_exp() {
        let x = Tensor::from_vec(vec![-30.0_f32, -1.0, 0.0, 1.0, 30.0], (5,), &Device::Cpu).unwrap();
        let y: Vec<f32> = softplus(&x).unwrap().flatten_all().unwrap().to_vec1().unwrap();
        assert!(y[0].abs() < 1e-6);
        assert!((y[1] - 0.313_261_68).abs() < 1e-6);
        assert!((y[2] - 0.693_147_2).abs() < 1e-6);
        assert!((y[3] - 1.313_261_6).abs() < 1e-6);
        assert!((y[4] - 30.0).abs() < 1e-4);
    }
}
