//! LoRA fine-tuning, equivalent to the official PEFT wrapping of Irodori-TTS
//! (`irodori_tts/lora.py`, `irodori_tts/optim.py`):
//!
//! - the target-module presets, as the regular expressions published by the official
//!   repository, matched against the official module names;
//! - the mapping from every official `nn.Linear` / `nn.Parameter` of the model to the
//!   tensor(s) of the speech.cpp GGUF that hold its weights;
//! - one adapter pair (A: r x in, Kaiming uniform; B: out x r, zero; scale alpha / r) per
//!   adapted module, exactly as PEFT's `LoraLayer` parameterizes a `nn.Linear`;
//! - AdamW over the trainable parameters with the official parameter groups, and the
//!   official WSD / cosine learning-rate schedule.

use std::collections::HashMap;

use candle_core::backprop::GradStore;
use candle_core::{Result, Tensor, Var};
use rand::rngs::StdRng;
use rand::Rng;
use regex::Regex;

use crate::gguf_loader::GgufModel;

// ---------------------------------------------------------------------------------
// Presets: verbatim from irodori_tts/lora.py
// ---------------------------------------------------------------------------------

const MODERNBERT_BACKBONE_ATTN_TARGET: &str =
    r"pretrained_(text|caption)_backbone\.backbone\.layers\.\d+\.attn\.(Wqkv|Wo)";
const MODERNBERT_BACKBONE_MLP_TARGET: &str =
    r"pretrained_(text|caption)_backbone\.backbone\.layers\.\d+\.mlp\.(Wi|Wo)";
const T5GEMMA2_BACKBONE_ATTN_TARGET: &str =
    r"pretrained_(text|caption)_backbone\.backbone\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)";
const T5GEMMA2_BACKBONE_MLP_TARGET: &str =
    r"pretrained_(text|caption)_backbone\.backbone\.layers\.\d+\.mlp\.(gate_proj|up_proj|down_proj)";

fn pretrained_backbone_attn_target() -> String {
    format!("({MODERNBERT_BACKBONE_ATTN_TARGET}|{T5GEMMA2_BACKBONE_ATTN_TARGET})")
}

fn pretrained_backbone_attn_mlp_target() -> String {
    format!(
        "({}|{MODERNBERT_BACKBONE_MLP_TARGET}|{T5GEMMA2_BACKBONE_MLP_TARGET})",
        pretrained_backbone_attn_target()
    )
}

const ENCODER_ATTN: &str = r"attention\.(wq|wk|wv|wo|gate)";
const DIFFUSION_MLP: &str = r"mlp\.(w1|w2|w3)";
const CONDITION_KV: &str =
    r"wk_text|wv_text|wk_speaker|wv_speaker|w[kv]_(?:voice|style)|wk_latent|wv_latent";
const ADALN_PROJECTIONS: &str = r"(shift_down|scale_down|gate_down|shift_up|scale_up|gate_up)";
const TIMESTEP_MODULES: &str = r"(?:delta_)?cond_module\.(0|2|4)";
const CONDITION_PROJECTORS: &str =
    r"(?:text|caption|style)_encoder\.(projector|residual_up|residual_down)";

fn encoder_block() -> String {
    format!("({ENCODER_ATTN}|{DIFFUSION_MLP})")
}

fn diffusion_attn() -> String {
    format!(r"attention\.(wq|wk|wv|wo|{CONDITION_KV}|gate)")
}

fn diffusion_adaln() -> String {
    format!(r"attention_adaln\.{ADALN_PROJECTIONS}|mlp_adaln\.{ADALN_PROJECTIONS}")
}

/// `(preset name, regular expression over official module names)`: the same table as
/// `LORA_TARGET_PRESETS` of the official repository, in its order.
pub fn lora_target_presets() -> Vec<(&'static str, String)> {
    let diffusion_attn = diffusion_attn();
    let diffusion_adaln = diffusion_adaln();
    let encoder_block = encoder_block();
    vec![
        (
            "speaker_attn_mlp",
            r"^(speaker_encoder\.in_proj|speaker_encoder\.blocks\.\d+\.(attention\.(wq|wk|wv|wo|gate)|mlp\.(w1|w2|w3)))$"
                .to_string(),
        ),
        ("diffusion_attn", format!(r"^blocks\.\d+\.{diffusion_attn}$")),
        (
            "diffusion_attn_mlp",
            format!(r"^blocks\.\d+\.({diffusion_attn}|{DIFFUSION_MLP})$"),
        ),
        (
            "all_attn",
            format!(
                r"^((?:speaker|prefix)_encoder\.blocks\.\d+\.{ENCODER_ATTN}|blocks\.\d+\.{diffusion_attn}|{})$",
                pretrained_backbone_attn_target()
            ),
        ),
        (
            "diffusion_full",
            format!(
                r"^({TIMESTEP_MODULES}|in_proj|out_proj|blocks\.\d+\.({diffusion_attn}|{DIFFUSION_MLP}|{diffusion_adaln}))$"
            ),
        ),
        ("adaln", format!(r"^blocks\.\d+\.({diffusion_adaln})$")),
        (
            "conditioning",
            format!(
                r"^({TIMESTEP_MODULES}|(?:speaker|prefix)_encoder\.in_proj|{CONDITION_PROJECTORS}|blocks\.\d+\.attention\.({CONDITION_KV}))$"
            ),
        ),
        (
            "all_attn_mlp",
            format!(
                r"^((?:speaker|prefix)_encoder\.in_proj|(?:speaker|prefix)_encoder\.blocks\.\d+\.{encoder_block}|blocks\.\d+\.({diffusion_attn}|{DIFFUSION_MLP})|{})$",
                pretrained_backbone_attn_mlp_target()
            ),
        ),
        (
            "all_linear",
            format!(
                r"^({TIMESTEP_MODULES}|in_proj|out_proj|(?:speaker|prefix)_encoder\.in_proj|(?:speaker|prefix)_encoder\.blocks\.\d+\.{encoder_block}|{CONDITION_PROJECTORS}|blocks\.\d+\.({diffusion_attn}|{DIFFUSION_MLP}|{diffusion_adaln})|{})$",
                pretrained_backbone_attn_mlp_target()
            ),
        ),
        (
            "pretrained_backbone_attn",
            format!(r"^{}$", pretrained_backbone_attn_target()),
        ),
        (
            "pretrained_backbone_attn_mlp",
            format!(r"^{}$", pretrained_backbone_attn_mlp_target()),
        ),
    ]
}

/// `LoraConfig.target_modules` resolved the way `resolve_lora_target_modules` does: a
/// preset name, a regular expression, or a comma-separated list of module name suffixes.
#[derive(Clone, Debug)]
pub enum TargetSpec {
    Regex(Regex),
    Suffixes(Vec<String>),
}

impl TargetSpec {
    pub fn resolve(spec: &str) -> Result<Self> {
        let value = spec.trim();
        if value.is_empty() {
            return Err(candle_core::Error::Msg("lora_target_modules must not be empty.".to_string()));
        }
        if let Some((_, pattern)) = lora_target_presets()
            .into_iter()
            .find(|(name, _)| *name == value)
        {
            return Ok(Self::Regex(compile(&pattern)?));
        }
        if value.contains(',') {
            let modules: Vec<String> = value
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect();
            if modules.is_empty() {
                return Err(candle_core::Error::Msg(format!("Invalid LoRA target_modules list: {spec:?}")));
            }
            return Ok(Self::Suffixes(modules));
        }
        Ok(Self::Regex(compile(value)?))
    }

    /// The spec as PEFT stores it in `adapter_config.json` (`target_modules`).
    pub fn describe(&self) -> String {
        match self {
            Self::Regex(re) => re.as_str().to_string(),
            Self::Suffixes(list) => list.join(","),
        }
    }

    /// PEFT `check_target_module_exists` for one module name.
    pub fn matches(&self, key: &str) -> bool {
        match self {
            Self::Regex(re) => re.is_match(key),
            Self::Suffixes(list) => list
                .iter()
                .any(|t| key == t || key.ends_with(&format!(".{t}"))),
        }
    }
}

fn compile(pattern: &str) -> Result<Regex> {
    Regex::new(pattern).map_err(|e| {
        candle_core::Error::Msg(format!(
            "Invalid LoRA target_modules pattern {pattern:?}: {e}"
        ))
    })
}

// ---------------------------------------------------------------------------------
// Official module names -> GGUF tensors
// ---------------------------------------------------------------------------------

/// Dimensions the module list depends on, read from the GGUF metadata.
#[derive(Clone, Copy, Debug)]
pub struct ModelShape {
    pub dit_layers: usize,
    pub speaker_layers: usize,
    pub prefix_layers: usize,
    pub backbone_layers: usize,
    pub backbone_hidden: usize,
    pub backbone_intermediate: usize,
}

impl ModelShape {
    pub fn from_gguf(m: &GgufModel) -> Result<Self> {
        let dit_layers = m.meta_u32("irodori-tts.dit.num_layers")? as usize;
        let speaker_layers = m.meta_u32("irodori-tts.speaker.num_layers")? as usize;
        let prefix_layers = m.meta_u32("irodori-tts.prefix.num_layers")? as usize;
        let backbone_hidden = m.meta_u32("irodori-tts.text.hidden_size")? as usize;
        // The caption backbone has no layer-count key of its own; count its tensors.
        let mut backbone_layers = 0usize;
        while m
            .content
            .tensor_infos
            .contains_key(&format!("caption.blk.{backbone_layers}.attn_q"))
        {
            backbone_layers += 1;
        }
        if backbone_layers == 0 {
            return Err(candle_core::Error::Msg("GGUF holds no caption backbone (caption.blk.*.attn_q)".to_string()));
        }
        let info = m
            .content
            .tensor_infos
            .get("text.blk.0.ffn_act")
            .ok_or_else(|| candle_core::Error::Msg("GGUF holds no text.blk.0.ffn_act".to_string()))?;
        let backbone_intermediate = info.shape.dims()[0];
        Ok(Self {
            dit_layers,
            speaker_layers,
            prefix_layers,
            backbone_layers,
            backbone_hidden,
            backbone_intermediate,
        })
    }
}

/// Where the weights of one official module live in the GGUF. A module fused in the
/// official model but split in the GGUF (`attn.Wqkv` into q/k/v, `mlp.Wi` into act/gate)
/// has several targets; `row_offset..row_offset+row_len` are its rows of the module's
/// output dimension.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Target {
    pub gguf: String,
    pub row_offset: usize,
    pub row_len: usize,
}

fn one(gguf: &str) -> Vec<Target> {
    vec![Target {
        gguf: gguf.to_string(),
        row_offset: 0,
        row_len: 0,
    }]
}

fn split(ggufs: &[&str], piece: usize) -> Vec<Target> {
    ggufs
        .iter()
        .enumerate()
        .map(|(i, g)| Target {
            gguf: g.to_string(),
            row_offset: i * piece,
            row_len: piece,
        })
        .collect()
}

/// Every `nn.Linear` of the official model outside the Duration Predictor, in the
/// order in which `TextToLatentRFDiT.__init__` registers its submodules. `row_len == 0`
/// means "the whole tensor"; it is filled in from the GGUF shape when the adapter is built.
pub fn official_linear_modules(shape: &ModelShape) -> Vec<(String, Vec<Target>)> {
    let mut out: Vec<(String, Vec<Target>)> = Vec::new();
    let mut push = |name: String, targets: Vec<Target>| out.push((name, targets));

    let h = shape.backbone_hidden;
    let inter = shape.backbone_intermediate;
    for cond in ["text", "caption"] {
        for l in 0..shape.backbone_layers {
            let base = format!("pretrained_{cond}_backbone.backbone.layers.{l}");
            push(
                format!("{base}.attn.Wqkv"),
                split(
                    &[
                        &format!("{cond}.blk.{l}.attn_q"),
                        &format!("{cond}.blk.{l}.attn_k"),
                        &format!("{cond}.blk.{l}.attn_v"),
                    ],
                    h,
                ),
            );
            push(format!("{base}.attn.Wo"), one(&format!("{cond}.blk.{l}.attn_out")));
            push(
                format!("{base}.mlp.Wi"),
                split(
                    &[
                        &format!("{cond}.blk.{l}.ffn_act"),
                        &format!("{cond}.blk.{l}.ffn_gate"),
                    ],
                    inter,
                ),
            );
            push(format!("{base}.mlp.Wo"), one(&format!("{cond}.blk.{l}.ffn_down")));
        }
    }
    for (enc, gguf) in [
        ("text_encoder", "text"),
        ("caption_encoder", "caption"),
        ("style_encoder", "style"),
    ] {
        push(format!("{enc}.projector"), one(&format!("{gguf}.proj.weight")));
        push(format!("{enc}.residual_up"), one(&format!("{gguf}.proj.res_up.weight")));
        push(format!("{enc}.residual_down"), one(&format!("{gguf}.proj.res_down.weight")));
    }
    for (enc, layers) in [
        ("speaker_encoder", shape.speaker_layers),
        ("prefix_encoder", shape.prefix_layers),
    ] {
        let gguf = enc.trim_end_matches("_encoder").to_string();
        push(format!("{enc}.in_proj"), one(&format!("{gguf}.in_proj.weight")));
        for l in 0..layers {
            let base = format!("{enc}.blocks.{l}");
            for (w, g) in [("wq", "attn_q"), ("wk", "attn_k"), ("wv", "attn_v"), ("wo", "attn_o")] {
                push(format!("{base}.attention.{w}"), one(&format!("{gguf}.blk.{l}.{g}")));
            }
            push(
                format!("{base}.attention.gate"),
                one(&format!("{gguf}.blk.{l}.attn_gate")),
            );
            // SwiGLU registers w1, w2, w3 in that order.
            for (w, g) in [("w1", "ffn_gate"), ("w2", "ffn_down"), ("w3", "ffn_up")] {
                push(format!("{base}.mlp.{w}"), one(&format!("{gguf}.blk.{l}.{g}")));
            }
        }
    }
    for i in [0usize, 2, 4] {
        push(format!("cond_module.{i}"), one(&format!("dit.cond.{}", i / 2)));
    }
    for b in 0..shape.dit_layers {
        let base = format!("blocks.{b}");
        let g = format!("dit.blk.{b}");
        for (w, t) in [
            ("wq", "attn_q"),
            ("wk", "attn_k"),
            ("wv", "attn_v"),
            ("wk_text", "attn_k_text"),
            ("wv_text", "attn_v_text"),
            ("wk_speaker", "attn_k_speaker"),
            ("wv_speaker", "attn_v_speaker"),
            ("wk_voice", "attn_k_caption"),
            ("wv_voice", "attn_v_caption"),
            ("wk_style", "attn_k_style"),
            ("wv_style", "attn_v_style"),
            ("wk_latent", "attn_k_prefix"),
            ("wv_latent", "attn_v_prefix"),
            ("gate", "attn_gate"),
            ("wo", "attn_o"),
        ] {
            push(format!("{base}.attention.{w}"), one(&format!("{g}.{t}")));
        }
        for (w, t) in [("w1", "ffn_gate"), ("w2", "ffn_down"), ("w3", "ffn_up")] {
            push(format!("{base}.mlp.{w}"), one(&format!("{g}.{t}")));
        }
        for (ada, g_ada) in [("attention_adaln", "attn_ada"), ("mlp_adaln", "ffn_ada")] {
            for part in ["shift", "scale", "gate"] {
                push(
                    format!("{base}.{ada}.{part}_down"),
                    one(&format!("{g}.{g_ada}.{part}.down")),
                );
                push(
                    format!("{base}.{ada}.{part}_up"),
                    one(&format!("{g}.{g_ada}.{part}.up.weight")),
                );
            }
        }
    }
    push("in_proj".to_string(), one("dit.in_proj.weight"));
    push("out_proj".to_string(), one("dit.out_proj.weight"));
    out
}

/// The 36 parameters of the official `duration_predictor`, as
/// `(official parameter name, GGUF tensor)` in registration order.
pub fn official_duration_parameters(layers: usize) -> Vec<(String, String)> {
    let mut out = vec![(
        "duration_predictor.null_speaker".to_string(),
        "duration.null_speaker".to_string(),
    )];
    for (p, g) in [("weight", "weight"), ("bias", "bias")] {
        out.push((
            format!("duration_predictor.token_input_proj.{p}"),
            format!("duration.in_proj.{g}"),
        ));
    }
    for l in 0..layers {
        let base = format!("duration_predictor.token_blocks.{l}");
        let g = format!("duration.blk.{l}");
        out.push((format!("{base}.norm.weight"), format!("{g}.norm")));
        out.push((format!("{base}.mlp.w1.weight"), format!("{g}.ffn_gate")));
        out.push((format!("{base}.mlp.w3.weight"), format!("{g}.ffn_up")));
        out.push((format!("{base}.mlp.w2.weight"), format!("{g}.ffn_down")));
        out.push((format!("{base}.modulation.weight"), format!("{g}.mod.weight")));
        out.push((format!("{base}.modulation.bias"), format!("{g}.mod.bias")));
        out.push((
            format!("{base}.voice_modulation.weight"),
            format!("{g}.caption_mod.weight"),
        ));
        out.push((
            format!("{base}.style_modulation.weight"),
            format!("{g}.style_mod.weight"),
        ));
    }
    for (p, g) in [
        ("token_out_norm.weight", "out_norm"),
        ("token_out_proj.weight", "out_proj.weight"),
        ("token_out_proj.bias", "out_proj.bias"),
        ("scope_rate_norm.weight", "scope_norm"),
        ("scope_rate_out_proj.weight", "scope_proj.weight"),
        ("scope_rate_out_proj.bias", "scope_proj.bias"),
        ("unit_out_norm.weight", "unit_norm"),
        ("unit_out_proj.weight", "unit_proj.weight"),
        ("unit_out_proj.bias", "unit_proj.bias"),
    ] {
        out.push((format!("duration_predictor.{p}"), format!("duration.{g}")));
    }
    out
}

/// Verbatim port of `irodori_tts.optim._use_weight_decay`, over a `named_parameters()` key
/// of the PEFT-wrapped model.
pub fn use_weight_decay(name: &str) -> bool {
    let lname = name.to_lowercase();
    if lname.ends_with(".bias") {
        return false;
    }
    if lname.ends_with(".weight") && lname.contains("norm") {
        return false;
    }
    if (lname.contains(".attention_adaln.") || lname.contains(".mlp_adaln."))
        && ["shift", "scale", "gate"].iter().any(|t| lname.contains(t))
    {
        return false;
    }
    if lname.contains("out_proj") {
        return false;
    }
    true
}

/// Verbatim port of `irodori_tts.optim._is_pretrained_text_backbone_parameter`.
pub fn is_pretrained_text_backbone_parameter(name: &str) -> bool {
    ["pretrained_text_backbone", "pretrained_caption_backbone"].iter().any(|prefix| {
        name.starts_with(&format!("{prefix}.")) || name.contains(&format!(".{prefix}."))
    })
}

// ---------------------------------------------------------------------------------
// Adapter
// ---------------------------------------------------------------------------------

/// One adapted official module: PEFT `LoraLayer` over a `nn.Linear(in_dim, out_dim)`.
pub struct LoraSlot {
    pub module: String,
    pub a: Var, // [r, in_dim]
    pub b: Var, // [out_dim, r]
    pub scale: f64,
    pub r: usize,
    pub in_dim: usize,
    pub out_dim: usize,
    pub targets: Vec<Target>,
    /// Module path of the adapter weights in the PEFT-wrapped model
    /// (`base_model.model.<module>`), the prefix PEFT strips when it saves.
    pub base_path: String,
}

pub struct LoraBank {
    pub slots: Vec<LoraSlot>,
    /// GGUF tensor name -> (slot, row offset, row length).
    index: HashMap<String, (usize, usize, usize)>,
}

impl LoraBank {
    /// Build the adapters of `spec` over the modules that exist in `gguf`.
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        gguf: &GgufModel,
        shape: &ModelShape,
        spec: &TargetSpec,
        r: usize,
        alpha: f64,
        rng: &mut StdRng,
        device: &candle_core::Device,
    ) -> Result<Self> {
        if r == 0 {
            return Err(candle_core::Error::Msg("lora_r must be > 0".to_string()));
        }
        let mut slots = Vec::new();
        let mut index = HashMap::new();
        for (module, mut targets) in official_linear_modules(shape) {
            if !spec.matches(&module) {
                continue;
            }
            // PEFT only wraps the modules the model actually has.
            if targets
                .iter()
                .any(|t| !gguf.content.tensor_infos.contains_key(&t.gguf))
            {
                continue;
            }
            let mut in_dim = None;
            for t in targets.iter_mut() {
                let info = &gguf.content.tensor_infos[&t.gguf];
                let dims = info.shape.dims();
                if dims.len() != 2 {
                    return Err(candle_core::Error::Msg(format!(
                        "LoRA target {} is not a matrix ({dims:?})",
                        t.gguf
                    )));
                }
                // GGUF ne[] is reversed: candle dims are [rows, cols] = [out, in].
                if t.row_len == 0 {
                    t.row_len = dims[0];
                    t.row_offset = 0;
                } else if dims[0] != t.row_len {
                    return Err(candle_core::Error::Msg(format!(
                        "LoRA target {} has {} rows, expected {}",
                        t.gguf, dims[0], t.row_len
                    )));
                }
                match in_dim {
                    None => in_dim = Some(dims[1]),
                    Some(d) if d == dims[1] => {}
                    Some(d) => {
                        return Err(candle_core::Error::Msg(format!(
                            "LoRA targets of {module} disagree on the input dimension ({d} vs {})",
                            dims[1]
                        )))
                    }
                }
            }
            let in_dim = in_dim.ok_or_else(|| candle_core::Error::Msg(format!("LoRA target {module} has no tensors")))?;
            let out_dim: usize = targets.iter().map(|t| t.row_len).sum();
            let slot = LoraSlot::new(module, in_dim, out_dim, r, alpha, targets, rng, device)?;
            for t in &slot.targets {
                index.insert(t.gguf.clone(), (slots.len(), t.row_offset, t.row_len));
            }
            slots.push(slot);
        }
        if slots.is_empty() {
            return Err(candle_core::Error::Msg(
                "The LoRA target_modules spec adapts no module of this model.".to_string(),
            ));
        }
        Ok(Self { slots, index })
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    /// Whether any adapter writes into this GGUF tensor.
    pub fn adapts(&self, gguf_name: &str) -> bool {
        self.index.contains_key(gguf_name)
    }

    /// `x @ W + delta` for the GGUF tensor `gguf_name` whose weights are stored
    /// transposed as [in, out].
    pub fn apply_t(&self, x: &Tensor, gguf_name: &str, w_in_out: &Tensor) -> Result<Tensor> {
        let base = x.matmul(w_in_out)?;
        match self.delta(x, gguf_name)? {
            Some(d) => Ok((base + d)?),
            None => Ok(base),
        }
    }

    /// `x @ W^T + delta` for the GGUF tensor `gguf_name` whose weights are stored as
    /// [out, in].
    pub fn apply(&self, x: &Tensor, gguf_name: &str, w_t: &Tensor) -> Result<Tensor> {
        let base = x.broadcast_matmul(w_t)?;
        match self.delta(x, gguf_name)? {
            Some(d) => Ok((base + d)?),
            None => Ok(base),
        }
    }

    /// `delta = (x @ A^T * scale) @ B[rows]^T`, or None when the tensor is not adapted.
    pub fn delta(&self, x: &Tensor, gguf_name: &str) -> Result<Option<Tensor>> {
        let Some(&(si, row_offset, row_len)) = self.index.get(gguf_name) else {
            return Ok(None);
        };
        let slot = &self.slots[si];
        let xa = x
            .broadcast_matmul(&slot.a.as_tensor().t()?)?
            .affine(slot.scale, 0.0)?;
        let b_rows = slot.b.as_tensor().narrow(0, row_offset, row_len)?;
        Ok(Some(xa.broadcast_matmul(&b_rows.t()?)?))
    }

    /// `(parameter name of the PEFT-wrapped model, variable)` for every adapter weight.
    pub fn named_vars(&self) -> Vec<(String, &Var)> {
        let mut out = Vec::with_capacity(self.slots.len() * 2);
        for s in &self.slots {
            out.push((format!("{}.lora_A.weight", s.base_path), &s.a));
            out.push((format!("{}.lora_B.weight", s.base_path), &s.b));
        }
        out
    }
}

impl LoraSlot {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        module: String,
        in_dim: usize,
        out_dim: usize,
        r: usize,
        alpha: f64,
        targets: Vec<Target>,
        rng: &mut StdRng,
        device: &candle_core::Device,
    ) -> Result<Self> {
        // PEFT reset_lora_parameters: A ~ kaiming_uniform(a=sqrt(5)) on [r, in], i.e.
        // U(-1/sqrt(in), +1/sqrt(in)); B = 0.
        let bound = 1.0 / (in_dim.max(1) as f64).sqrt();
        let a_vals: Vec<f32> = (0..r * in_dim)
            .map(|_| rng.gen_range(-bound..bound) as f32)
            .collect();
        let a = Var::from_tensor(&Tensor::from_vec(a_vals, (r, in_dim), device)?)?;
        let b = Var::from_tensor(&Tensor::zeros(
            (out_dim, r),
            candle_core::DType::F32,
            device,
        )?)?;
        Ok(Self {
            base_path: format!("base_model.model.{module}"),
            module,
            a,
            b,
            scale: alpha / (r as f64),
            r,
            in_dim,
            out_dim,
            targets,
        })
    }

    /// Rows `row_offset..row_offset+row_len` of `W + scale * B @ A` (FP32), the
    /// orientation of the GGUF tensor.
    pub fn merged_rows(&self, base_out_in: &Tensor, row_offset: usize, row_len: usize) -> Result<Tensor> {
        let dev = base_out_in.device();
        let a = self.a.as_tensor().to_device(dev)?;
        let b = self.b.as_tensor().to_device(dev)?;
        let b_rows = b.narrow(0, row_offset, row_len)?;
        let delta = (b_rows.matmul(&a)? * self.scale)?;
        Ok((base_out_in + delta)?)
    }
}

// ---------------------------------------------------------------------------------
// AdamW (torch.optim.AdamW over parameter groups) and the LR schedule
// ---------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParamGroup {
    /// `main_decay` / `main_no_decay`: `learning_rate`.
    Main,
    /// `pretrained_text_encoder_*`: `pretrained_text_encoder_learning_rate`.
    PretrainedBackbone,
}

struct ParamState {
    var: Var,
    m: Vec<f32>,
    v: Vec<f32>,
    step: u64,
    wd: f64,
    group: ParamGroup,
    acc: Vec<f32>,
    has_grad: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct StepStats {
    pub grad_norm: f64,
}

/// `torch.optim.AdamW(param_groups, weight_decay=0.0, betas=(0.9, 0.999), eps=1e-8)`:
/// decoupled weight decay per group, a step count per parameter (a parameter whose
/// gradient stayed `None` is skipped, as in PyTorch), preceded by `clip_grad_norm_`
/// over all gradients.
pub struct AdamW {
    params: Vec<ParamState>,
    beta1: f64,
    beta2: f64,
    eps: f64,
}

impl Default for AdamW {
    fn default() -> Self {
        Self::new()
    }
}

impl AdamW {
    pub fn new() -> Self {
        Self {
            params: Vec::new(),
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
        }
    }

    /// Register a trainable parameter; `wd` is the `weight_decay` of its group.
    pub fn add_param(&mut self, var: &Var, wd: f64, group: ParamGroup) -> Result<()> {
        let n = var.as_tensor().elem_count();
        self.params.push(ParamState {
            var: var.clone(),
            m: vec![0.0; n],
            v: vec![0.0; n],
            step: 0,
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
    pub fn accumulate(&mut self, grads: &GradStore, scale: f64) -> Result<()> {
        for p in self.params.iter_mut() {
            if let Some(g) = grads.get(p.var.as_tensor()) {
                let gv: Vec<f32> = g
                    .to_device(&candle_core::Device::Cpu)?
                    .flatten_all()?
                    .to_vec1()?;
                if gv.len() != p.acc.len() {
                    return Err(candle_core::Error::Msg("AdamW gradient length mismatch".to_string()));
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

    /// Clip the global gradient norm to `max_grad_norm`, run one AdamW update, clear the
    /// gradients. `main_lr` / `pretrained_lr` are the current group learning rates.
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
        // torch.nn.utils.clip_grad_norm_: coef = max_norm / (total_norm + 1e-6), applied
        // to the gradients only when it is below 1.
        let clip_coef = (max_grad_norm / (grad_norm + 1e-6)).min(1.0);
        let clip = if clip_coef < 1.0 { clip_coef } else { 1.0 };

        let (b1, b2, eps) = (self.beta1, self.beta2, self.eps);
        for p in self.params.iter_mut() {
            if !p.has_grad {
                continue;
            }
            p.step += 1;
            let lr = match p.group {
                ParamGroup::Main => main_lr,
                ParamGroup::PretrainedBackbone => pretrained_lr,
            };
            let bc1 = 1.0 - b1.powi(p.step as i32);
            let bc2 = 1.0 - b2.powi(p.step as i32);
            let step_size = lr / bc1;
            let dev = p.var.device().clone();
            let shape = p.var.shape().clone();
            let mut w: Vec<f32> = p
                .var
                .as_tensor()
                .to_device(&candle_core::Device::Cpu)?
                .flatten_all()?
                .to_vec1()?;
            for i in 0..w.len() {
                let g = (p.acc[i] as f64) * clip;
                let mi = b1 * (p.m[i] as f64) + (1.0 - b1) * g;
                let vi = b2 * (p.v[i] as f64) + (1.0 - b2) * g * g;
                p.m[i] = mi as f32;
                p.v[i] = vi as f32;
                let mut val = w[i] as f64;
                if p.wd != 0.0 {
                    val *= 1.0 - lr * p.wd;
                }
                let denom = (vi / bc2).sqrt() + eps;
                val -= step_size * (mi / denom);
                w[i] = val as f32;
            }
            p.var.set(&Tensor::from_vec(w, shape, &dev)?)?;
            for a in p.acc.iter_mut() {
                *a = 0.0;
            }
            p.has_grad = false;
        }
        let _ = clip_coef;
        Ok(StepStats { grad_norm })
    }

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
    pub fn new(
        kind: LrSchedule,
        max_steps: usize,
        warmup_steps: usize,
        stable_steps: usize,
        min_lr_scale: f64,
    ) -> Self {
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

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn last_step(&self) -> i64 {
        self.last_step
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    fn names(shape: &ModelShape, spec: &str) -> Vec<String> {
        let spec = TargetSpec::resolve(spec).unwrap();
        official_linear_modules(shape)
            .into_iter()
            .filter(|(n, _)| spec.matches(n))
            .map(|(n, _)| n)
            .collect()
    }

    /// The tiny model of tests/test_lora.py: 2 diffusion blocks, one block per latent
    /// encoder, two backbone layers.
    fn tiny() -> ModelShape {
        ModelShape {
            dit_layers: 2,
            speaker_layers: 1,
            prefix_layers: 1,
            backbone_layers: 2,
            backbone_hidden: 24,
            backbone_intermediate: 32,
        }
    }

    fn set(v: &[String]) -> BTreeSet<String> {
        v.iter().cloned().collect()
    }

    fn concat(parts: &[Vec<String>]) -> Vec<String> {
        parts.iter().flatten().cloned().collect()
    }

    /// The module lists spelled out by tests/test_lora.py.
    fn official_lists() -> Vec<(String, Vec<String>)> {
        let mut lists: Vec<(String, Vec<String>)> = Vec::new();
        let mut kv = Vec::new();
        for c in ["text", "speaker", "voice", "style", "latent"] {
            for k in ["wk", "wv"] {
                kv.push(format!("{k}_{c}"));
            }
        }
        lists.push(("CONDITION_KV".into(), kv.clone()));
        let mut d_attn = vec!["wq", "wk", "wv", "wo", "gate"].iter().map(|s| s.to_string()).collect::<Vec<_>>();
        d_attn.extend(kv.iter().cloned());
        lists.push((
            "DIFFUSION_ATTN".into(),
            (0..2).flat_map(|b| d_attn.iter().map(move |n| format!("blocks.{b}.attention.{n}"))).collect(),
        ));
        lists.push((
            "DIFFUSION_MLP".into(),
            (0..2).flat_map(|b| ["w1", "w2", "w3"].map(|n| format!("blocks.{b}.mlp.{n}"))).collect(),
        ));
        lists.push((
            "ADALN".into(),
            (0..2).flat_map(|b| {
                ["attention_adaln", "mlp_adaln"].into_iter().flat_map(move |a| {
                    ["shift", "scale", "gate"].into_iter().flat_map(move |p| {
                        ["down", "up"].into_iter().map(move |s| format!("blocks.{b}.{a}.{p}_{s}"))
                    })
                })
            })
            .collect(),
        ));
        lists.push((
            "TIMESTEP".into(),
            ["cond_module.0", "cond_module.2", "cond_module.4"].iter().map(|s| s.to_string()).collect(),
        ));
        lists.push((
            "PROJECTORS".into(),
            ["text", "caption", "style"].into_iter().flat_map(|e| {
                ["projector", "residual_up", "residual_down"].into_iter().map(move |n| format!("{e}_encoder.{n}"))
            })
            .collect(),
        ));
        let enc_attn = |e: &str| ["wq", "wk", "wv", "wo", "gate"].iter().map(|n| format!("{e}.blocks.0.attention.{n}")).collect::<Vec<_>>();
        let enc_mlp = |e: &str| ["w1", "w2", "w3"].iter().map(|n| format!("{e}.blocks.0.mlp.{n}")).collect::<Vec<_>>();
        lists.push(("LATENT_ENCODER_ATTN".into(), concat(&[enc_attn("speaker_encoder"), enc_attn("prefix_encoder")])));
        lists.push(("LATENT_ENCODER_MLP".into(), concat(&[enc_mlp("speaker_encoder"), enc_mlp("prefix_encoder")])));
        lists.push((
            "LATENT_ENCODER_IN".into(),
            vec!["speaker_encoder.in_proj".to_string(), "prefix_encoder.in_proj".to_string()],
        ));
        let backbone = |parts: &[&str]| {
            ["text", "caption"].into_iter().flat_map(|c| {
                (0..2).flat_map(move |l| parts.iter().map(move |p| format!("pretrained_{c}_backbone.backbone.layers.{l}.{p}")))
            })
            .collect::<Vec<_>>()
        };
        lists.push(("BACKBONE_ATTN".into(), backbone(&["attn.Wqkv", "attn.Wo"])));
        lists.push(("BACKBONE_MLP".into(), backbone(&["mlp.Wi", "mlp.Wo"])));
        lists
    }

    #[test]
    fn presets_adapt_the_expected_modules_of_the_official_test() {
        let l = official_lists();
        let get = |k: &str| l.iter().find(|(n, _)| n == k).unwrap().1.clone();
        let mut speaker = vec!["speaker_encoder.in_proj".to_string()];
        speaker.extend(get("LATENT_ENCODER_ATTN").iter().filter(|n| n.starts_with("speaker_encoder")).cloned());
        speaker.extend(get("LATENT_ENCODER_MLP").iter().filter(|n| n.starts_with("speaker_encoder")).cloned());
        let mut conditioning = get("TIMESTEP");
        conditioning.extend(get("LATENT_ENCODER_IN"));
        conditioning.extend(get("PROJECTORS"));
        for b in 0..2 {
            for n in get("CONDITION_KV") {
                conditioning.push(format!("blocks.{b}.attention.{n}"));
            }
        }
        let mut all_attn_mlp = concat(&[get("DIFFUSION_ATTN"), get("DIFFUSION_MLP")]);
        all_attn_mlp.extend(get("LATENT_ENCODER_IN"));
        all_attn_mlp.extend(get("LATENT_ENCODER_ATTN"));
        all_attn_mlp.extend(get("LATENT_ENCODER_MLP"));
        all_attn_mlp.extend(get("BACKBONE_ATTN"));
        all_attn_mlp.extend(get("BACKBONE_MLP"));
        let all_linear = concat(&[
            get("TIMESTEP"),
            vec!["in_proj".to_string(), "out_proj".to_string()],
            get("DIFFUSION_ATTN"),
            get("DIFFUSION_MLP"),
            get("ADALN"),
            get("LATENT_ENCODER_IN"),
            get("LATENT_ENCODER_ATTN"),
            get("LATENT_ENCODER_MLP"),
            get("PROJECTORS"),
            get("BACKBONE_ATTN"),
            get("BACKBONE_MLP"),
        ]);
        let expected: Vec<(&str, Vec<String>)> = vec![
            ("speaker_attn_mlp", speaker),
            ("diffusion_attn", get("DIFFUSION_ATTN")),
            ("diffusion_attn_mlp", concat(&[get("DIFFUSION_ATTN"), get("DIFFUSION_MLP")])),
            ("pretrained_backbone_attn", get("BACKBONE_ATTN")),
            ("pretrained_backbone_attn_mlp", concat(&[get("BACKBONE_ATTN"), get("BACKBONE_MLP")])),
            (
                "all_attn",
                concat(&[get("DIFFUSION_ATTN"), get("LATENT_ENCODER_ATTN"), get("BACKBONE_ATTN")]),
            ),
            (
                "diffusion_full",
                concat(&[
                    get("TIMESTEP"),
                    vec!["in_proj".to_string(), "out_proj".to_string()],
                    get("DIFFUSION_ATTN"),
                    get("DIFFUSION_MLP"),
                    get("ADALN"),
                ]),
            ),
            ("adaln", get("ADALN")),
            ("conditioning", conditioning),
            ("all_attn_mlp", all_attn_mlp),
            ("all_linear", all_linear.clone()),
        ];
        assert_eq!(lora_target_presets().len(), 11);
        for (preset, want) in &expected {
            let got = names(&tiny(), preset);
            assert_eq!(got.len(), got.iter().collect::<BTreeSet<_>>().len(), "duplicate in {preset}");
            assert_eq!(set(&got), set(want), "preset {preset}");
        }
        // test_all_linear_leaves_only_the_duration_predictor
        let adapted: BTreeSet<String> = all_linear.iter().cloned().collect();
        let left: Vec<String> = official_linear_modules(&tiny())
            .into_iter()
            .filter(|(n, _)| !adapted.contains(n))
            .map(|(n, _)| n)
            .collect();
        assert!(left.is_empty(), "{left:?}");
    }

    #[test]
    fn all_attn_on_the_released_v5_small_model() {
        // 12 diffusion blocks x 15, 2 latent encoders x 8 blocks x 5, 2 backbones x 25 layers x 2.
        let shape = ModelShape {
            dit_layers: 12,
            speaker_layers: 8,
            prefix_layers: 8,
            backbone_layers: 25,
            backbone_hidden: 768,
            backbone_intermediate: 3072,
        };
        let got = names(&shape, "all_attn");
        assert_eq!(got.len(), 180 + 80 + 100);
        for m in [
            "blocks.11.attention.wk_latent",
            "speaker_encoder.blocks.7.attention.gate",
            "prefix_encoder.blocks.0.attention.wq",
            "pretrained_text_backbone.backbone.layers.24.attn.Wqkv",
            "pretrained_caption_backbone.backbone.layers.24.attn.Wo",
        ] {
            assert!(got.iter().any(|g| g == m), "{m}");
        }
        assert!(!got.iter().any(|g| g.contains(".mlp.")));
        assert_eq!(names(&shape, "diffusion_attn").len(), 180);
        assert_eq!(names(&shape, "diffusion_attn_mlp").len(), 216);
        assert_eq!(names(&shape, "diffusion_full").len(), 365);
        assert_eq!(names(&shape, "adaln").len(), 144);
        assert_eq!(names(&shape, "conditioning").len(), 3 + 2 + 9 + 120);
        assert_eq!(names(&shape, "speaker_attn_mlp").len(), 1 + 8 * 8);
        assert_eq!(names(&shape, "pretrained_backbone_attn").len(), 100);
        assert_eq!(names(&shape, "pretrained_backbone_attn_mlp").len(), 200);
        assert_eq!(names(&shape, "all_attn_mlp").len(), 180 + 36 + 2 + 80 + 48 + 200);
    }

    #[test]
    fn fused_modules_map_to_the_split_gguf_tensors() {
        let mods = official_linear_modules(&tiny());
        let find = |n: &str| mods.iter().find(|(m, _)| m == n).unwrap().1.clone();
        assert_eq!(
            find("pretrained_text_backbone.backbone.layers.1.attn.Wqkv"),
            vec![
                Target { gguf: "text.blk.1.attn_q".into(), row_offset: 0, row_len: 24 },
                Target { gguf: "text.blk.1.attn_k".into(), row_offset: 24, row_len: 24 },
                Target { gguf: "text.blk.1.attn_v".into(), row_offset: 48, row_len: 24 },
            ]
        );
        let wi = find("pretrained_caption_backbone.backbone.layers.0.mlp.Wi");
        assert_eq!(
            wi,
            vec![
                Target { gguf: "caption.blk.0.ffn_act".into(), row_offset: 0, row_len: 32 },
                Target { gguf: "caption.blk.0.ffn_gate".into(), row_offset: 32, row_len: 32 },
            ]
        );
        assert_eq!(find("pretrained_caption_backbone.backbone.layers.0.mlp.Wo")[0].gguf, "caption.blk.0.ffn_down");
        assert_eq!(find("pretrained_text_backbone.backbone.layers.0.attn.Wo")[0].gguf, "text.blk.0.attn_out");
        assert_eq!(find("blocks.1.attention.wk_voice")[0].gguf, "dit.blk.1.attn_k_caption");
        assert_eq!(find("blocks.1.attention.wv_style")[0].gguf, "dit.blk.1.attn_v_style");
        assert_eq!(find("blocks.1.attention.wk_latent")[0].gguf, "dit.blk.1.attn_k_prefix");
        assert_eq!(find("blocks.1.mlp.w1")[0].gguf, "dit.blk.1.ffn_gate");
        assert_eq!(find("blocks.1.mlp.w2")[0].gguf, "dit.blk.1.ffn_down");
        assert_eq!(find("blocks.1.mlp.w3")[0].gguf, "dit.blk.1.ffn_up");
        assert_eq!(find("blocks.1.mlp_adaln.gate_up")[0].gguf, "dit.blk.1.ffn_ada.gate.up.weight");
        assert_eq!(find("blocks.1.attention_adaln.shift_down")[0].gguf, "dit.blk.1.attn_ada.shift.down");
        assert_eq!(find("cond_module.0")[0].gguf, "dit.cond.0");
        assert_eq!(find("cond_module.2")[0].gguf, "dit.cond.1");
        assert_eq!(find("cond_module.4")[0].gguf, "dit.cond.2");
        assert_eq!(find("text_encoder.residual_down")[0].gguf, "text.proj.res_down.weight");
        assert_eq!(find("caption_encoder.projector")[0].gguf, "caption.proj.weight");
        assert_eq!(find("style_encoder.residual_up")[0].gguf, "style.proj.res_up.weight");
        assert_eq!(find("speaker_encoder.in_proj")[0].gguf, "speaker.in_proj.weight");
        assert_eq!(find("prefix_encoder.blocks.0.attention.gate")[0].gguf, "prefix.blk.0.attn_gate");
        assert_eq!(find("speaker_encoder.blocks.0.mlp.w3")[0].gguf, "speaker.blk.0.ffn_up");
        let dur = official_duration_parameters(3);
        assert_eq!(dur.len(), 36);
        assert_eq!(dur[0], ("duration_predictor.null_speaker".to_string(), "duration.null_speaker".to_string()));
        assert!(dur.contains(&("duration_predictor.token_out_proj.weight".to_string(), "duration.out_proj.weight".to_string())));
        assert!(dur.contains(&("duration_predictor.token_blocks.2.voice_modulation.weight".to_string(), "duration.blk.2.caption_mod.weight".to_string())));
        // Every Linear maps to a distinct GGUF tensor.
        let all: Vec<String> = mods.iter().flat_map(|(_, t)| t.iter().map(|x| x.gguf.clone())).collect();
        assert_eq!(all.len(), all.iter().collect::<BTreeSet<_>>().len());
        let dgg: Vec<String> = dur.into_iter().map(|(_, g)| g).collect();
        assert_eq!(dgg.len(), dgg.iter().collect::<BTreeSet<_>>().len());
    }

    #[test]
    fn weight_decay_and_pretrained_rules_follow_the_official_function() {
        let p = "base_model.model.duration_predictor.modules_to_save.default.";
        assert!(use_weight_decay("base_model.model.blocks.0.attention.wq.lora_A.weight"));
        assert!(use_weight_decay("base_model.model.in_proj.lora_A.weight"));
        assert!(!use_weight_decay("base_model.model.blocks.0.attention_adaln.shift_down.lora_A.weight"));
        assert!(!use_weight_decay("base_model.model.blocks.0.mlp_adaln.gate_up.lora_B.weight"));
        assert!(!use_weight_decay("base_model.model.out_proj.lora_A.weight"));
        assert!(!use_weight_decay(&format!("{p}token_out_proj.weight")));
        assert!(!use_weight_decay(&format!("{p}token_blocks.0.norm.weight")));
        assert!(!use_weight_decay(&format!("{p}token_out_norm.weight")));
        assert!(!use_weight_decay(&format!("{p}token_input_proj.bias")));
        assert!(!use_weight_decay(&format!("{p}scope_rate_out_proj.bias")));
        assert!(!use_weight_decay(&format!("{p}scope_rate_out_proj.weight")));
        assert!(use_weight_decay(&format!("{p}token_input_proj.weight")));
        assert!(use_weight_decay(&format!("{p}token_blocks.0.modulation.weight")));
        assert!(use_weight_decay(&format!("{p}null_speaker")));
        assert!(is_pretrained_text_backbone_parameter("base_model.model.pretrained_text_backbone.backbone.layers.0.attn.Wqkv.lora_A.weight"));
        assert!(is_pretrained_text_backbone_parameter("base_model.model.pretrained_caption_backbone.backbone.layers.0.mlp.Wo.lora_B.weight"));
        assert!(!is_pretrained_text_backbone_parameter("base_model.model.blocks.0.attention.wq.lora_A.weight"));
        assert!(!is_pretrained_text_backbone_parameter(&format!("{p}null_speaker")));
    }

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
        use candle_core::Device;
        let w0 = [1.0_f32, -2.0, 0.5];
        let v = Var::from_tensor(&Tensor::from_vec(w0.to_vec(), (3,), &Device::Cpu).unwrap()).unwrap();
        let mut opt = AdamW::new();
        opt.add_param(&v, 0.01, ParamGroup::Main).unwrap();
        // loss = sum(3 * w): gradient 3 everywhere, norm 3*sqrt(3) > 1 -> clipped.
        let loss = v.as_tensor().affine(3.0, 0.0).unwrap().sum_all().unwrap();
        let grads = loss.backward().unwrap();
        opt.accumulate(&grads, 1.0).unwrap();
        let st = opt.step(1e-2, 1e-3, 1.0).unwrap();
        assert!((st.grad_norm - 3.0 * 3.0f64.sqrt()).abs() < 1e-5);
        let g = 3.0 / (3.0 * 3.0f64.sqrt() + 1e-6);
        let got: Vec<f32> = v.as_tensor().flatten_all().unwrap().to_vec1().unwrap();
        for (i, x) in got.iter().enumerate() {
            let m_hat = g; // m / (1 - beta1) with m = 0.1 g
            let v_hat = g * g; // v / (1 - beta2) with v = 0.001 g^2
            let upd = 1e-2 * m_hat / (v_hat.sqrt() + 1e-8);
            let want = (w0[i] as f64) * (1.0 - 1e-2 * 0.01) - upd;
            assert!((*x as f64 - want).abs() < 1e-6, "{got:?}");
        }
        // A parameter whose gradient stays None is not stepped; the others are
        // (and the pretrained group uses its own learning rate).
        let u = Var::from_tensor(&Tensor::from_vec(vec![4.0_f32], (1,), &Device::Cpu).unwrap()).unwrap();
        let w = Var::from_tensor(&Tensor::from_vec(vec![1.0_f32], (1,), &Device::Cpu).unwrap()).unwrap();
        let mut opt = AdamW::new();
        opt.add_param(&u, 0.0, ParamGroup::Main).unwrap();
        opt.add_param(&w, 0.0, ParamGroup::PretrainedBackbone).unwrap();
        let loss = (w.as_tensor() * 1.0).unwrap().sum_all().unwrap();
        let grads = loss.backward().unwrap();
        opt.accumulate(&grads, 1.0).unwrap();
        opt.step(1e-2, 1e-3, 1e9).unwrap();
        let u_after: Vec<f32> = u.as_tensor().flatten_all().unwrap().to_vec1().unwrap();
        let w_after: Vec<f32> = w.as_tensor().flatten_all().unwrap().to_vec1().unwrap();
        assert_eq!(u_after, vec![4.0]);
        // First step reaches the group LR: w - lr_pretrained.
        assert!((w_after[0] - (1.0 - 1e-3)).abs() < 1e-6, "{w_after:?}");
    }
}
