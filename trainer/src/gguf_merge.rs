//! GGUF merge writer and PEFT-format adapter export for LoRA fine-tuning.
//!
//! The merged model keeps every metadata entry / tokenizer / codec tensor of the base
//! GGUF untouched; every adapted tensor is rewritten in place
//! (`W' = W + alpha/r * B @ A` in FP32, converted back to the original ggml dtype) and
//! the fully trained `duration.*` tensors are replaced.  All replacements keep the same
//! shape and dtype, so the base file is copied and the tensor bytes are patched at their
//! existing offsets (no header rewrite needed).
//!
//! Adapter keys follow PEFT's `save_pretrained`: `base_model.model.<module>.lora_A.weight`
//! / `...lora_B.weight`, and the fully trained Duration Predictor under
//! `base_model.model.duration_predictor.modules_to_save.default.<official parameter name>`.

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::path::Path;

use candle_core::quantized::GgmlDType;
use candle_core::{Device, Result};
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
                b.extend_from_slice(&f16::from_f32(*v).to_bits().to_le_bytes());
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

fn f32_vec(t: &candle_core::Tensor) -> Result<Vec<f32>> {
    t.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()
}

/// Patch a copy of `src` GGUF with the LoRA deltas and the full-trained `duration.*`
/// tensors, writing the merged model to `out`.
/// `duration_tensors`: `(GGUF tensor name, FP32 values in the tensor's own layout)`.
pub fn merge_lora_to_gguf(
    src: &Path,
    out: &Path,
    bank: &LoraBank,
    duration_tensors: &[(String, Vec<f32>)],
    bias_tensors: &[(String, Vec<f32>)],
) -> Result<()> {
    if let Some(parent) = out.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = out.with_extension("gguf.tmp");
    fs::copy(src, &tmp)?;
    let mut gguf = GgufModel::open(src)?;
    let locs = tensor_locations(&gguf);

    // Every adapted GGUF tensor: base tensor + scale * B[row_offset..+row_len] @ A.
    let mut patched: HashMap<String, Vec<f32>> = HashMap::new();
    for slot in &bank.slots {
        for t in &slot.targets {
            let entry = patched
                .entry(t.gguf.clone())
                .or_insert_with(|| Vec::new());
            if !entry.is_empty() {
                // A GGUF tensor is the target of at most one module (asserted by tests).
                return Err(candle_core::Error::Msg(format!(
                    "merge: GGUF tensor {} is targeted twice",
                    t.gguf
                )));
            }
            let base = gguf.load_f32(&t.gguf, &Device::Cpu)?;
            let merged = slot.merged_rows(&base, t.row_offset, t.row_len)?;
            *entry = f32_vec(&merged)?;
        }
    }

    let mut f = OpenOptions::new().write(true).open(&tmp)?;
    for (name, vals) in &patched {
        let loc = locs.get(name).ok_or_else(|| {
            candle_core::Error::Msg(format!("merge: unknown adapted tensor {name}"))
        })?;
        write_at(&mut f, loc, name, vals)?;
    }
    for (name, vals) in duration_tensors {
        let loc = locs.get(name).ok_or_else(|| {
            candle_core::Error::Msg(format!("merge: unknown duration tensor {name}"))
        })?;
        write_at(&mut f, loc, name, vals)?;
    }
    for (name, vals) in bias_tensors {
        let loc = locs.get(name).ok_or_else(|| {
            candle_core::Error::Msg(format!("merge: unknown bias tensor {name}"))
        })?;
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

/// Write `adapter_model.safetensors` + `adapter_config.json` (PEFT layout) to `dir`.
/// `duration_params`: `(official parameter name, FP32 values)` for all 36 tensors.
#[allow(clippy::too_many_arguments)]
pub fn write_adapter_dir(
    dir: &Path,
    bank: &LoraBank,
    r: usize,
    alpha: f64,
    dropout_p: f64,
    target_modules: &str,
    preset_name: Option<&str>,
    duration_params: &[(String, Vec<usize>, Vec<f32>)],
    bias_params: &[(String, Vec<usize>, Vec<f32>)],
    bias_mode: &str,
) -> Result<()> {
    fs::create_dir_all(dir)?;
    let mut names: Vec<String> = Vec::new();
    let mut shapes: Vec<Vec<usize>> = Vec::new();
    let mut buffers: Vec<Vec<u8>> = Vec::new();

    let mut push_f32 = |name: String, dims: Vec<usize>, vals: &[f32]| {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        names.push(name);
        shapes.push(dims);
        buffers.push(bytes);
    };

    for slot in &bank.slots {
        // PEFT saves the adapter weights under the wrapped module path.
        let a_vals = f32_vec(slot.a.as_tensor())?;
        let b_vals = f32_vec(slot.b.as_tensor())?;
        push_f32(
            format!("{}.lora_A.weight", slot.base_path),
            vec![slot.r, slot.in_dim],
            &a_vals,
        );
        push_f32(
            format!("{}.lora_B.weight", slot.base_path),
            vec![slot.out_dim, slot.r],
            &b_vals,
        );
    }
    for (name, shape, vals) in duration_params {
        let pname = format!(
            "base_model.model.duration_predictor.modules_to_save.default.{}",
            name.strip_prefix("duration_predictor.").unwrap_or(name)
        );
        push_f32(pname, shape.clone(), vals);
    }
    // PEFT `bias != "none"`: the trained biases are saved with the adapter state.
    for (name, shape, vals) in bias_params {
        push_f32(format!("base_model.model.{name}"), shape.clone(), vals);
    }

    let views: Vec<(String, safetensors::tensor::TensorView)> = names
        .iter()
        .zip(shapes.iter().zip(buffers.iter()))
        .map(|(n, (sh, buf))| {
            let view =
                safetensors::tensor::TensorView::new(safetensors::Dtype::F32, sh.clone(), buf)
                    .map_err(|e| {
                        candle_core::Error::Msg(format!("adapter view error: {e}"))
                    })?;
            Ok::<_, candle_core::Error>((n.clone(), view))
        })
        .collect::<Result<Vec<_>>>()?;
    let serialized = safetensors::serialize(views, &None)
        .map_err(|e| candle_core::Error::Msg(format!("adapter serialize error: {e}")))?;
    fs::write(dir.join("adapter_model.safetensors"), serialized)?;

    let mut cfg = serde_json::json!({
        "peft_type": "LORA",
        "task_type": null,
        "r": r,
        "lora_alpha": alpha,
        "lora_dropout": dropout_p,
        "bias": bias_mode,
        "fan_in_fan_out": false,
        "inference_mode": true,
        "target_modules": target_modules,
        "modules_to_save": ["duration_predictor"],
        "base_model_name_or_path": "",
        "irodori_tts_adapter": true,
    });
    if let Some(p) = preset_name {
        cfg["irodori_tts_preset"] = serde_json::Value::String(p.to_string());
    }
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
    fn merged_rows_add_the_scaled_product_and_f16_roundtrips() {
        use crate::lora::{LoraSlot, Target};
        let dev = Device::Cpu;
        let base = candle_core::Tensor::from_vec(
            vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0],
            (3, 2),
            &dev,
        )
        .unwrap();
        // r = 2: A = I, B has every row [1, 0] -> delta = [[1, 0], [1, 0], [1, 0]] * scale.
        let a = candle_core::Var::from_tensor(
            &candle_core::Tensor::from_vec(vec![1.0_f32, 0.0, 0.0, 1.0], (2, 2), &dev).unwrap(),
        )
        .unwrap();
        let b = candle_core::Var::from_tensor(
            &candle_core::Tensor::from_vec(vec![1.0_f32, 0.0, 1.0, 0.0, 1.0, 0.0], (3, 2), &dev)
                .unwrap(),
        )
        .unwrap();
        let slot = LoraSlot {
            base_path: "base_model.model.x".into(),
            module: "x".into(),
            a,
            b,
            scale: 2.0,
            r: 2,
            in_dim: 2,
            out_dim: 3,
            targets: vec![Target { gguf: "t".into(), row_offset: 0, row_len: 3 }],
        };
        let merged = slot.merged_rows(&base, 0, 3).unwrap();
        let vals = super::f32_vec(&merged).unwrap();
        assert_eq!(vals, vec![3.0, 2.0, 5.0, 4.0, 7.0, 6.0]);
        let enc = encode_f32(&vals, GgmlDType::F16).unwrap();
        assert_eq!(enc.len(), 12);
        for (i, v) in vals.iter().enumerate() {
            let bits = u16::from_le_bytes([enc[i * 2], enc[i * 2 + 1]]);
            assert_eq!(f16::from_bits(bits).to_f32(), *v);
        }
    }
}
