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
- Used for tempo changes (`atempo`) and non-WAV audio conversion when present on `PATH` or at `runtime/ffmpeg/bin/ffmpeg.exe`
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

## Rust dependencies

The application depends on crates from crates.io (see `Cargo.lock`). Their licenses are
listed in their respective package metadata.
