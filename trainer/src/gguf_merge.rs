//! GGUF merge writer and PEFT-style adapter export for LoRA fine-tuning.
//!
//! The merged model keeps every metadata entry / tokenizer / codec tensor of the base
//! GGUF untouched; adapted tensors are rewritten in place (`W' = W + alpha/r * B @ A`
//! in FP32, converted back to the original ggml dtype) and the fully trained
//! `duration.*` tensors are replaced.  Because all replacements keep the same shape and
//! dtype, the base file is copied and the tensor bytes are patched at their existing
//! offsets (no header rewrite needed).

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::path::Path;

use candle_core::quantized::GgmlDType;
use candle_core::{Device, Result, Tensor};
use half::f16;

use crate::gguf_loader::GgufModel;
use crate::lora::LoraBank;

#[derive(Clone)]
pub struct TensorLoc {
    pub abs_offset: u64,
    pub dtype: GgmlDType,
    pub elems: usize,
}

pub fn tensor_locations(m: &GgufModel) -> HashMap<String, TensorLoc> {
    let mut out = HashMap::new();
    for (name, info) in &m.content.tensor_infos {
        out.insert(
            name.clone(),
            TensorLoc {
                abs_offset: m.content.tensor_data_offset + info.offset,
                dtype: info.ggml_dtype,
                elems: info.shape.elem_count(),
            },
        );
    }
    out
}

fn encode_f32(vals: &[f32], dtype: GgmlDType) -> Result<Vec<u8>> {
    match dtype {
        GgmlDType::F32 => {
            let mut b = Vec::with_capacity(vals.len() * 4);
            for v in vals {
                b.extend_from_slice(&v.to_le_bytes());
            }
            Ok(b)
        }
        GgmlDType::F16 => {
            let mut b = Vec::with_capacity(vals.len() * 2);
            for v in vals {
                let h = f16::from_f32(*v);
                b.extend_from_slice(&h.to_bits().to_le_bytes());
            }
            Ok(b)
        }
        GgmlDType::BF16 => {
            let mut b = Vec::with_capacity(vals.len() * 2);
            for v in vals {
                b.extend_from_slice(&half::bf16::from_f32(*v).to_bits().to_le_bytes());
            }
            Ok(b)
        }
        other => Err(candle_core::Error::Msg(format!(
            "Cannot write merged tensor in ggml dtype {other:?} (only F32/F16/BF16 supported)"
        ))),
    }
}

fn write_at(f: &mut File, loc: &TensorLoc, name: &str, vals: &[f32]) -> Result<()> {
    if vals.len() != loc.elems {
        return Err(candle_core::Error::Msg(format!(
            "merge: tensor {name} has {} values, expected {}",
            vals.len(),
            loc.elems
        )));
    }
    let bytes = encode_f32(vals, loc.dtype)?;
    f.seek(SeekFrom::Start(loc.abs_offset))?;
    f.write_all(&bytes)?;
    Ok(())
}

fn f32_vec(t: &Tensor) -> Result<Vec<f32>> {
    t.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()
}

/// Patch a copy of `src` GGUF with the LoRA deltas and the full-trained `duration.*`
/// tensors, writing the merged model to `out`.
pub fn merge_lora_to_gguf(
    src: &Path,
    out: &Path,
    lora: &LoraBank,
    duration_tensors: &[(String, Vec<f32>)],
) -> Result<()> {
    if let Some(parent) = out.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = out.with_extension("gguf.tmp");
    fs::copy(src, &tmp)?;
    let mut gguf = GgufModel::open(src)?;
    let locs = tensor_locations(&gguf);

    let mut f = OpenOptions::new().write(true).open(&tmp)?;
    let cpu = Device::Cpu;
    for name in &lora.order {
        let slot = &lora.slots[name];
        let Some(loc) = locs.get(name) else { continue };
        let base = gguf.load_f32(name, &cpu)?; // [out, in] (GGUF / PyTorch orientation)
        let a_cpu = slot.a.as_tensor().to_device(&cpu)?;
        let b_cpu = slot.b.as_tensor().to_device(&cpu)?;
        let delta = (b_cpu.matmul(&a_cpu)? * slot.scale)?;
        let merged = (&base + delta)?;
        let vals = f32_vec(&merged)?;
        write_at(&mut f, loc, name, &vals)?;
    }
    for (name, vals) in duration_tensors {
        let Some(loc) = locs.get(name) else {
            return Err(candle_core::Error::Msg(format!(
                "merge: unknown duration tensor {name}"
            )));
        };
        write_at(&mut f, loc, name, vals)?;
    }
    f.flush()?;
    drop(f);
    if out.is_file() {
        let _ = fs::remove_file(out);
    }
    fs::rename(&tmp, out)?;
    Ok(())
}

/// Map a GGUF tensor name to the official PEFT module name (best effort, for the
/// PEFT-compatible adapter export).
fn peft_module_name(gguf_name: &str) -> Option<String> {
    if let Some(rest) = gguf_name.strip_prefix("dit.blk.") {
        let (idx, suffix) = rest.split_once('.')?;
        let module = match suffix {
            "attn_q" => "attention.wq",
            "attn_k" => "attention.wk",
            "attn_v" => "attention.wv",
            "attn_o" => "attention.wo",
            "attn_gate" => "attention.gate",
            "attn_k_text" => "attention.wk_text",
            "attn_v_text" => "attention.wv_text",
            "attn_k_speaker" => "attention.wk_speaker",
            "attn_v_speaker" => "attention.wv_speaker",
            "attn_k_caption" => "attention.wk_voice",
            "attn_v_caption" => "attention.wv_voice",
            "attn_k_style" => "attention.wk_style",
            "attn_v_style" => "attention.wv_style",
            "attn_k_prefix" => "attention.wk_latent",
            "attn_v_prefix" => "attention.wv_latent",
            "ffn_gate" => "mlp.w1",
            "ffn_up" => "mlp.w3",
            "ffn_down" => "mlp.w2",
            "attn_ada.shift.down" => "attention_adaln.shift_down",
            "attn_ada.shift.up.weight" => "attention_adaln.shift_up",
            "attn_ada.scale.down" => "attention_adaln.scale_down",
            "attn_ada.scale.up.weight" => "attention_adaln.scale_up",
            "attn_ada.gate.down" => "attention_adaln.gate_down",
            "attn_ada.gate.up.weight" => "attention_adaln.gate_up",
            "ffn_ada.shift.down" => "mlp_adaln.shift_down",
            "ffn_ada.shift.up.weight" => "mlp_adaln.shift_up",
            "ffn_ada.scale.down" => "mlp_adaln.scale_down",
            "ffn_ada.scale.up.weight" => "mlp_adaln.scale_up",
            "ffn_ada.gate.down" => "mlp_adaln.gate_down",
            "ffn_ada.gate.up.weight" => "mlp_adaln.gate_up",
            _ => return None,
        };
        return Some(format!("base_model.model.blocks.{idx}.{module}"));
    }
    if gguf_name == "dit.in_proj.weight" || gguf_name == "dit.out_proj.weight" {
        return Some(format!(
            "base_model.model.{}",
            gguf_name.replace("dit.", "").replace(".weight", "")
        ));
    }
    if let Some(rest) = gguf_name.strip_prefix("dit.cond.") {
        return Some(format!("base_model.model.cond_module.{rest}"));
    }
    if let Some(rest) = gguf_name.strip_prefix("speaker.blk.") {
        let (idx, suffix) = rest.split_once('.')?;
        let module = match suffix {
            "attn_q" => "attention.wq",
            "attn_k" => "attention.wk",
            "attn_v" => "attention.wv",
            "attn_o" => "attention.wo",
            "attn_gate" => "attention.gate",
            _ => return None,
        };
        return Some(format!("base_model.model.speaker_encoder.blocks.{idx}.{module}"));
    }
    if let Some(rest) = gguf_name.strip_prefix("prefix.blk.") {
        let (idx, suffix) = rest.split_once('.')?;
        let module = match suffix {
            "attn_q" => "attention.wq",
            "attn_k" => "attention.wk",
            "attn_v" => "attention.wv",
            "attn_o" => "attention.wo",
            "attn_gate" => "attention.gate",
            _ => return None,
        };
        return Some(format!("base_model.model.prefix_encoder.blocks.{idx}.{module}"));
    }
    None
}

/// Write `adapter_model.safetensors` + `adapter_config.json` next to the merged model.
pub fn write_adapter_dir(
    dir: &Path,
    lora: &LoraBank,
    r: usize,
    alpha: f64,
    preset: &str,
    duration_tensors: &[(String, Vec<f32>)],
) -> Result<()> {
    fs::create_dir_all(dir)?;
    // Collect owned buffers first, then build TensorViews borrowing them.
    let mut names: Vec<String> = Vec::new();
    let mut shapes: Vec<Vec<usize>> = Vec::new();
    let mut buffers: Vec<Vec<u8>> = Vec::new();

    for name in &lora.order {
        let slot = &lora.slots[name];
        let Some(modname) = peft_module_name(name) else { continue };
        for (suffix, var, dims) in [
            ("lora_A.weight", &slot.a, vec![slot.r, slot.in_dim]),
            ("lora_B.weight", &slot.b, vec![slot.out_dim, slot.r]),
        ] {
            let vals = f32_vec(var.as_tensor())?;
            let mut bytes = Vec::with_capacity(vals.len() * 4);
            for v in &vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            names.push(format!("{modname}.{suffix}"));
            shapes.push(dims);
            buffers.push(bytes);
        }
    }
    for (name, vals) in duration_tensors {
        let pname = format!("base_model.model.{name}");
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        names.push(pname);
        shapes.push(vec![vals.len()]);
        buffers.push(bytes);
    }

    let views: Vec<(String, safetensors::tensor::TensorView)> = names
        .iter()
        .zip(shapes.iter().zip(buffers.iter()))
        .map(|(n, (sh, buf))| {
            let view = safetensors::tensor::TensorView::new(safetensors::Dtype::F32, sh.clone(), buf)
                .map_err(|e| candle_core::Error::Msg(format!("adapter view error: {e}")))?;
            Ok::<_, candle_core::Error>((n.clone(), view))
        })
        .collect::<Result<Vec<_>>>()?;
    let serialized = safetensors::serialize(views, &None)
        .map_err(|e| candle_core::Error::Msg(format!("adapter serialize error: {e}")))?;
    fs::write(dir.join("adapter_model.safetensors"), serialized)?;

    let cfg = serde_json::json!({
        "peft_type": "LORA",
        "task_type": null,
        "r": r,
        "lora_alpha": alpha,
        "lora_dropout": 0.0,
        "bias": "none",
        "target_modules": preset,
        "modules_to_save": ["duration_predictor"],
        "base_model_name_or_path": "",
        "irodori_tts_adapter": true,
    });
    fs::write(
        dir.join("adapter_config.json"),
        serde_json::to_string_pretty(&cfg).map_err(|e| candle_core::Error::Msg(e.to_string()))?,
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peft_name_mapping() {
        assert_eq!(
            peft_module_name("dit.blk.3.attn_k_caption").as_deref(),
            Some("base_model.model.blocks.3.attention.wk_voice")
        );
        assert_eq!(
            peft_module_name("dit.blk.11.attn_q").as_deref(),
            Some("base_model.model.blocks.11.attention.wq")
        );
    }

    #[test]
    fn f16_encode_roundtrip() {
        let vals = [0.5_f32, -1.25, 3.0];
        let b = encode_f32(&vals, GgmlDType::F16).unwrap();
        assert_eq!(b.len(), 6);
        for (i, v) in vals.iter().enumerate() {
            let bits = u16::from_le_bytes([b[i * 2], b[i * 2 + 1]]);
            assert_eq!(f16::from_bits(bits).to_f32(), *v);
        }
    }
}
