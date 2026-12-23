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
- HT-Demucs FT vocals ONNX model (`StemSplitio/htdemucs-ft-vocals-onnx`) — MIT License
  - Files: `models/vocal-extract/htdemucs_ft_vocals.onnx`
  - Repository: https://huggingface.co/StemSplitio/htdemucs-ft-vocals-onnx
- ONNX Runtime 1.23.2 (`Microsoft.ML.OnnxRuntime`) — MIT License
  - Files: `models/vocal-extract/ort/onnxruntime.dll`, `models/vocal-extract/ort/onnxruntime_providers_shared.dll`
  - Package: https://www.nuget.org/packages/Microsoft.ML.OnnxRuntime/1.23.2

## Rust dependencies

The application depends on crates from crates.io (see `Cargo.lock`). Their licenses are
listed in their respective package metadata.
