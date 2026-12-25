# Third-Party Notices

Irodori-Rust-GUI is licensed under the MIT License (see `../LICENSE`).

## Bundled components

### speech.cpp v0.19.0 (inference engine)
- Repository: https://github.com/nyosegawa/speech.cpp
- Files: `runtime/speech/*` (`speech.exe`, `speech.dll`, `ggml*.dll`)
- License: MIT License (full text: `LICENSE-speech.cpp-MIT.txt`)

### Zen Maru Gothic (font)
- Files: `assets/fonts/ZenMaruGothic-Medium.ttf`, `assets/fonts/ZenMaruGothic-Bold.ttf`
- License: SIL Open Font License 1.1 (full text: `ZenMaruGothic-OFL.txt`)

### Irodori-TTS tag list (tags.csv)
- Repository: https://github.com/Aratako/Irodori-TTS
- Files: `assets/tags.csv` (copied from `docs/tags.csv`)
- License: MIT License

## Used at runtime (not bundled)

### FFmpeg
- Used for tempo changes (`atempo`), pitch shifting (`rubberband`), non-WAV audio and video audio-track extraction, vocal-extraction decoding and MP3 encoding (`libmp3lame`) when present on `PATH`, at `runtime/ffmpeg/bin/ffmpeg.exe` or via `IRODORI_FFMPEG`
- License: LGPL build (full text: `LICENSE-FFmpeg-LGPL.txt`)

### Models (downloaded separately into `models/`)
- Aratako / Irodori-TTS-v5-Small and Irodori-TTS-v5-Small-MF — MIT License
- DeNA / Irodori-TTS-v5-Small-PDD-4step and PDD-2step — MIT License (some codec-derived components are Apache License 2.0)
- GGUF conversions by sakasegawa — MIT License
- Model repositories:
  - https://huggingface.co/Aratako/Irodori-TTS-v5-Small
  - https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF
  - https://huggingface.co/dena-ai/Irodori-TTS-v5-Small-PDD-4step
  - https://huggingface.co/dena-ai/Irodori-TTS-v5-Small-PDD-2step
  - https://huggingface.co/sakasegawa/Irodori-TTS-v5-Small-GGUF
  - https://huggingface.co/sakasegawa/Irodori-TTS-v5-Small-MF-GGUF
  - https://huggingface.co/sakasegawa/Irodori-TTS-v5-Small-PDD-4step-GGUF
  - https://huggingface.co/sakasegawa/Irodori-TTS-v5-Small-PDD-2step-GGUF

### Vocal separation model and runtime (downloaded at first use of vocal extraction into `models/vocal-extract/`)
- Mel-Band-RoFormer vocals ONNX model (`nyatori/mel-band-roformer-vocals-onnx`, FP16 fused-Attention conversion of `smank/mel-band-roformer-vocals-onnx` / `KimberleyJSN/melbandroformer`) — MIT License
  - Files: `models/vocal-extract/melband_roformer_vocals_fp16_fused.onnx`
  - Repositories:
    - https://huggingface.co/nyatori/mel-band-roformer-vocals-onnx
    - https://huggingface.co/smank/mel-band-roformer-vocals-onnx
    - https://huggingface.co/KimberleyJSN/melbandroformer
- ONNX Runtime GPU 1.32.0 (`Microsoft.ML.OnnxRuntime.Gpu.Windows`) — MIT License
  - Files: `models/vocal-extract/ort/onnxruntime.dll`, `models/vocal-extract/ort/onnxruntime_providers_shared.dll`, `models/vocal-extract/ort/onnxruntime_providers_cuda.dll`
  - Package: https://www.nuget.org/packages/Microsoft.ML.OnnxRuntime.Gpu.Windows/1.32.0

## Rust dependencies

The application depends on crates from crates.io (see `Cargo.lock`). Their licenses are
listed in their respective package metadata.

## Standalone Speaker Inversion trainer (`trainer/` → `irodori-trainer.exe`)

- `candle-core` / `candle-nn` 0.11 (Hugging Face) — MIT OR Apache-2.0
- `safetensors` 0.5 (Hugging Face) — Apache-2.0
- Optional dataset-prep models via `speech.exe`: Silero VAD (MIT), ReazonSpeech NeMo v2 (Apache-2.0), NVIDIA NemotronLabs RE-USE (CC-BY-4.0 / NVIDIA Open Model License)
