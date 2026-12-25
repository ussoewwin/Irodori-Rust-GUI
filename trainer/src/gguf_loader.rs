use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use candle_core::quantized::gguf_file::{Content, Value};
use candle_core::{DType, Device, Result, Tensor};

pub struct GgufModel {
    pub content: Content,
    pub reader: BufReader<File>,
}

impl GgufModel {
    pub fn open(path: &Path) -> Result<Self> {
        let f = File::open(path)?;
        let mut reader = BufReader::new(f);
        let content = Content::read(&mut reader)?;
        Ok(Self { content, reader })
    }

    pub fn meta_str(&self, key: &str) -> Result<String> {
        let v = self
            .content
            .metadata
            .get(key)
            .ok_or_else(|| candle_core::Error::Msg(format!("Missing GGUF metadata key: {key}")))?;
        v.to_string().cloned()
    }

    pub fn meta_u32(&self, key: &str) -> Result<u32> {
        let v = self
            .content
            .metadata
            .get(key)
            .ok_or_else(|| candle_core::Error::Msg(format!("Missing GGUF metadata key: {key}")))?;
        match v {
            Value::U32(x) => Ok(*x),
            Value::I32(x) => Ok(*x as u32),
            Value::U64(x) => Ok(*x as u32),
            Value::I64(x) => Ok(*x as u32),
            _ => v.to_u32(),
        }
    }

    pub fn meta_f32(&self, key: &str) -> Result<f32> {
        let v = self
            .content
            .metadata
            .get(key)
            .ok_or_else(|| candle_core::Error::Msg(format!("Missing GGUF metadata key: {key}")))?;
        match v {
            Value::F32(x) => Ok(*x),
            Value::F64(x) => Ok(*x as f32),
            _ => v.to_f32(),
        }
    }

    pub fn meta_str_array(&self, key: &str) -> Result<Vec<String>> {
        let v = self
            .content
            .metadata
            .get(key)
            .ok_or_else(|| candle_core::Error::Msg(format!("Missing GGUF metadata key: {key}")))?;
        let arr = v.to_vec()?;
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            out.push(item.to_string()?.clone());
        }
        Ok(out)
    }

    pub fn meta_i32_array(&self, key: &str) -> Result<Vec<i32>> {
        let v = self
            .content
            .metadata
            .get(key)
            .ok_or_else(|| candle_core::Error::Msg(format!("Missing GGUF metadata key: {key}")))?;
        let arr = v.to_vec()?;
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            match item {
                Value::I32(x) => out.push(*x),
                Value::U32(x) => out.push(*x as i32),
                Value::I8(x) => out.push(*x as i32),
                Value::U8(x) => out.push(*x as i32),
                Value::Bool(b) => out.push(if *b { 1 } else { 0 }),
                _ => out.push(item.to_i32()?),
            }
        }
        Ok(out)
    }

    pub fn meta_f64_array(&self, key: &str) -> Result<Vec<f64>> {
        let v = self
            .content
            .metadata
            .get(key)
            .ok_or_else(|| candle_core::Error::Msg(format!("Missing GGUF metadata key: {key}")))?;
        let arr = v.to_vec()?;
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            match item {
                Value::F64(x) => out.push(*x),
                Value::F32(x) => out.push(*x as f64),
                _ => out.push(item.to_f64()?),
            }
        }
        Ok(out)
    }

    pub fn load_f32(&mut self, name: &str, device: &Device) -> Result<Tensor> {
        let qt = self.content.tensor(&mut self.reader, name, device)?;
        let t = qt.dequantize(device)?;
        if t.dtype() != DType::F32 {
            t.to_dtype(DType::F32)
        } else {
            Ok(t)
        }
    }

    pub fn validate_rf_v5(&self) -> Result<()> {
        let arch = self.meta_str("general.architecture")?;
        if arch != "irodori-tts" {
            return Err(candle_core::Error::Msg(format!(
                "Unsupported GGUF architecture '{arch}' (expected 'irodori-tts')"
            )));
        }
        let flow = self.meta_str("irodori-tts.flow")?;
        if flow != "rf_velocity" {
            return Err(candle_core::Error::Msg(format!(
                "Speaker Inversion requires a standard RF v5 model (irodori-tts.flow='rf_velocity'), got '{flow}'. MeanFlow/PDD models are not supported as Speaker Inversion base checkpoints."
            )));
        }
        Ok(())
    }
}

/// Load the DACVAE `[T, latent_dim]` FP32 latent tensor from a voice `.gguf` built by `speech.exe voice`.
pub fn load_voice_latent_f32(path: &Path, expected_latent_dim: usize) -> Result<Tensor> {
    let mut gguf = GgufModel::open(path)?;
    let t = gguf.load_f32("latent", &Device::Cpu)?;
    let dims = t.dims();
    if dims.len() != 2 || dims[1] != expected_latent_dim {
        return Err(candle_core::Error::Msg(format!(
            "Unexpected latent shape in {}: {:?} (expected [T, {}])",
            path.display(),
            dims,
            expected_latent_dim
        )));
    }
    Ok(t)
}
