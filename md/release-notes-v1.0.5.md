# Irodori-Rust-GUI v1.0.5 — Native Rust Speaker Inversion Training, Local Dataset Pipeline & CUDA RE-USE Acceleration

## Overview

**Irodori-Rust-GUI** is a native Windows desktop voice studio for **Irodori-TTS v5**, written in **Rust** with **eframe / egui 0.38.1 (glow)**. It runs the local inference engine **speech.cpp v0.19.0** (GGML / Vulkan / CPU, plus a bundled CUDA FlashAttention + `GGML_OP_MAMBA1` + accelerated FP32 `CONV_2D` build for NVIDIA GPUs, MIT License) through the C ABI of `speech.dll`, and is distributed under the **MIT License**.

- Release tag: **`v1.0.5`** (`main`, includes commits `72455de` through `bcfc623` plus version bump and release documentation; post-tag updates `948e281`, `53432e5`, `7713faf` on `main`)
- Previous tag: **`v1.0.4`** → commit `94682c2cc116c5c75036502519829cb513574238`
- Version reported by the GUI top-bar badge, CLI `--version`, `--help`, HTTP `/healthz`, and MCP `serverInfo.version`: **`1.0.5`** (`Cargo.toml` / `Cargo.lock` package version is `1.0.5`)
- Bundled inference runtimes: `runtime/speech/` (Vulkan/CPU) and `runtime/speech-cuda/` (CUDA FlashAttention + native CUDA `GGML_OP_MAMBA1` + chunked FP32 `im2col` / cuBLAS TF32 `CONV_2D`)
- Model weights (TTS GGUF files, vocal-separation ONNX model, ReazonSpeech v2, Silero VAD, RE-USE, ONNX Runtime) and CUDA 13 runtime DLLs are **not bundled** in the repository or source archives.

### Highlights since v1.0.4

- **Native Rust Speaker Inversion Training (`Train` tab, `72455de`)**: added the left-navigation `Train` tab (`Tab::Train`), dataset/training orchestrator (`src/train.rs`), and standalone `trainer/` crate (`irodori-trainer.exe`, `candle-core 0.11` with CUDA 13.4 + `sm_120`) that trains `.speaker.safetensors` embeddings directly from `Irodori-TTS-1.3B-v5-*.gguf` without Python.
- **End-to-End Local Dataset Preparation Pipeline (`72455de`, `2460490`)**: supports multi-file audio/video input (drag-and-drop and file picker), optional Mel-Band-RoFormer vocal extraction, Silero VAD utterance slicing (`1–25 s` clips), optional post-VAD batched `RE-USE` noise/reverb enhancement, ReazonSpeech v2 Japanese batch transcription on `CUDA0`, and `dataset.json` save/reload.
- **Transcript Editor & UI Usability (`e84a7e2`, `948e281`, `7713faf`, `61430ac`, `790cdd6`)**: moved Step 2 clip & transcript editing into a full-height resizable right-side panel (`egui::Panel::right("train_clips_panel")`, default `480 px`, resizable `340–760 px`) matching the 3-pane studio layout, with multiline 2-row wrapping `TextEdit`, `#index` badges, right-aligned delete buttons, stop control, auto-clearing stale error banners, a full-width vertical Step 3 layout (`7713faf`), and generic placeholder/example labels across UI/i18n and usage docs.
- **Native CUDA `GGML_OP_MAMBA1` & Accelerated FP32 `CONV_2D` (`215a943`, `bcfc623`)**: added native CUDA `GGML_OP_MAMBA1` (`mamba1.cu`) and chunked FP32 `im2col` + cuBLAS TF32 `CONV_2D` (`conv2d.cu`, preserving full FP32 range up to `7.07e4`) to `runtime/speech-cuda/ggml-cuda.dll` while keeping `GGML_CUDA_FA=ON` (`1,016` FlashAttention kernel symbols and `speech.dll` `bc595a7` CUDA FlashAttention patch intact), enabling `RE-USE` to run directly on `CUDA0` (`RTFx 3.79` uncontended vs `1.39` previously and `2.80` on `Vulkan1`, `corr=0.99999975`).

---

## Detailed Changes

### 1. Native Rust Speaker Inversion Trainer (`trainer/` & `irodori-trainer.exe`)

- Added standalone crate `trainer/` (`candle-core 0.11` with CUDA 13.4 + `sm_120`, zero Python dependencies) reading `Irodori-TTS-1.3B-v5-*.gguf` weights directly (`Q8_0` / `F16` / `F32` / quantized tensors).
- Pre-encodes DACVAE speaker latents on CPU via `speech.exe voice` with SHA-256 content caching (`training/<slug>/latents/`) and unloads the active TTS model before launching `irodori-trainer.exe` to free GPU VRAM.
- Exposes configurable hyperparameters in the GUI: token count (`16` default, `4–64`), training steps (`600` default), learning rate (`0.010` default), batch size (`4` default, `1–16`), seed (`0`), optional initial `.speaker.safetensors` checkpoint for continued training, and automatic speaker registration upon completion.
- Supports graceful stop-and-save via `train_job.stop` (`train-stopped:saved`) and live stdout telemetry (`train-device:`, `train-stage:`, `train-step:`) with `irodori-rust.exe` progress updates.
- Updated `licenses/THIRD-PARTY-NOTICES.md` with `candle` / `safetensors` notices.

### 2. Local Dataset Pipeline (`src/train.rs`)

- **Multi-file input**: accepts multiple audio/video files via `+ Add files…` and drag-and-drop, plus loading existing `dataset.json` files.
- **BGM / Vocal Separation**: optional Mel-Band-RoFormer vocal extraction (`vocal_extract::extract_clean_voice`) per source file, or FFmpeg WAV normalization when disabled.
- **Silero VAD Slicing**: slices clean vocals via `speech.exe vad --split` with configurable `min_speech_ms`, `max_speech_s`, `min_silence_ms`, and `speech_pad_ms`, retaining valid `1.0–25.0 s` speech clips (`clip_0001.wav` …).
- **Post-VAD Batched `RE-USE` Enhancement**: runs optional `RE-USE` noise/reverb removal **after** VAD slicing so only valid speech clips are processed, in 32-clip `-o <dir>` batches with `--chunk-size-in-seconds 30` (single-pass without 2× overlap), reporting per-clip progress with the active device tag (`[CUDA0]` / `[Vulkan1]`).
- **Cancelable Subprocess Execution**: `run_speech_cmd_with_progress` polls `child.try_wait()` every `80 ms` and kills `speech.exe` immediately when the user clicks Stop (`停止`), cleaning up `work/` temporary files.
- **ReazonSpeech v2 Japanese ASR**: batch-transcribes clips (16 clips per invocation) on `runtime/speech-cuda/speech.exe` (`CUDA0`) via `speech.exe asr --format json` and populates `dataset.json`.

### 3. Train Tab UI & Transcript Editor (`src/app.rs`, `src/i18n/`)

- Added `Tab::Train` (`学習`) to the left navigation sidebar with all new UI and backend strings translated across all 6 languages (Japanese, English, Simplified Chinese, Traditional Chinese, French, Spanish).
- Expanded Step 2 clip & transcript editing (`e84a7e2`, `948e281`, `7713faf`):
  - Full-height resizable right-side panel (`egui::Panel::right("train_clips_panel")`, default `480 px`, resizable `340–760 px`) matching the 3-pane `Editor` layout, leaving Steps 1 and 3 in the center pane (`948e281`, `7713faf`); the panel is shown at the top-level `ui()` alongside the center `CentralPanel` so it no longer overlaps the center content (`7713faf`).
  - Previously expanded inline to a `480 px` scrollable card list (`e84a7e2`), now filling the full available panel height.
  - Multiline 2-row wrapping `TextEdit` (`desired_rows(2)`) for long Japanese transcripts, `#index` badge, duration, audio preview button, enable checkbox, and right-aligned `×` delete button.
  - Step 3 controls reflowed to a full-width vertical layout (wrapping model selector row, full-width Style Caption and initial `.speaker.safetensors` fields) and the Step 1 name field made responsive (`7713faf`).
  - Stop (`停止` / `中止`) controls during dataset generation and training, plus automatic clearing of stale error banners when starting new jobs or adding files.
- Replaced personal-name placeholder and reading-example strings in `src/app.rs`, `src/i18n/ui.rs`, `src/train.rs`, `md/USAGE.md`, and `md/USAGE.ja.md` with generic labels (`61430ac`, `790cdd6`).

### 4. CUDA `GGML_OP_MAMBA1` & Accelerated FP32 `CONV_2D` in `runtime/speech-cuda/`

- **`GGML_OP_MAMBA1` CUDA kernel (`215a943`)**: implemented `mamba1.cuh` / `mamba1.cu` (`D_INNER=128/256/512`, `D_STATE=16`, `D_CONV=4`, `dt_rank <= 8`, `n_dbc <= 64`) in `ggml-cuda.dll` so `NVIDIA-NemotronLabs-RE-USE` runs natively on `CUDA0` instead of failing with `CUDA0 does not compute MAMBA1` and falling back to CPU.
- **Chunked FP32 `im2col` + cuBLAS TF32 `CONV_2D` (`bcfc623`)**: replaced the scalar triple-loop fallback for `GGML_TYPE_F32` Conv2D layers in `conv2d.cu` with zero-copy pointwise `cublasGemmEx` and chunked `conv2d_im2col_f32` + `cublasGemmEx` (`CUBLAS_COMPUTE_32F_FAST_TF32`), keeping activations in full FP32 range (required for `RE-USE` activations reaching `7.07e4`).
- **FlashAttention preserved**: rebuilt with `-DGGML_CUDA_FA=ON` (`1,016` FlashAttention kernel symbols verified in `ggml-cuda.dll`) alongside the `bc595a7` CUDA FlashAttention patch in `runtime/speech-cuda/speech.dll`.
- **Measured `RE-USE` & `ASR` performance (RTX 5060 Ti, `5.68 s @ 48000 Hz`, `--chunk-size-in-seconds 30`)**:
  - `RE-USE` `CUDA0` (old scalar Conv2D): `4.080 s` (`RTFx 1.39`)
  - `RE-USE` `Vulkan1` (non-contended batch item): `2.031 s` (`RTFx 2.80`)
  - `RE-USE` `CUDA0` (chunked `im2col` + cuBLAS TF32, non-contended batch item): **`1.497 s` (`RTFx 3.79`)** — **2.7× faster** than old `CUDA0` and **1.35× faster** than `Vulkan1`
  - Waveform correlation (`CUDA0` vs `Vulkan1`): `corr = 0.99999975`, `rel_rms_diff = 7.11e-04`, `finite = True`
  - `ReazonSpeech v2` ASR on `CUDA0`: `exit = 0` (`RTFx 30.8` idle)
- **Fallback safety (`src/train.rs`)**: `run_speech_cmd_with_progress` routes `enhance` to `models::speech_exe(root)` (`CUDA0` when available) and falls back to `runtime/speech/speech.exe` (Vulkan GPU) before CPU if an older runtime reports an unsupported op.

---

## Verification

- `cargo test --quiet`: `74 passed; 0 failed`
- `cargo build --release`: succeeded, bundled `irodori-rust.exe` updated (`1.0.5`)
- `runtime/speech-cuda/speech.exe`: verified `RE-USE` (`CUDA0`), `Irodori-TTS-v5-Small` (`CUDA0` + FlashAttention), and `ReazonSpeech v2` (`CUDA0`)

---

## Links

- Changelog: [md/changelog.md](https://github.com/ussoewwin/Irodori-Rust-GUI/blob/main/md/changelog.md)
- Usage Guide: [md/USAGE.md](https://github.com/ussoewwin/Irodori-Rust-GUI/blob/main/md/USAGE.md) / [md/USAGE.ja.md](https://github.com/ussoewwin/Irodori-Rust-GUI/blob/main/md/USAGE.ja.md)
- Vulkan vs CUDA Report: [md/vulkan-vs-cuda.md](https://github.com/ussoewwin/Irodori-Rust-GUI/blob/main/md/vulkan-vs-cuda.md) / [md/vulkan-vs-cuda.ja.md](https://github.com/ussoewwin/Irodori-Rust-GUI/blob/main/md/vulkan-vs-cuda.ja.md)
