# Irodori-Rust-GUI

<p align="center">
  <img src="logo.png" alt="Irodori-Rust-GUI logo" width="320">
</p>


<table align="center">
  <tr>
    <td align="center" bgcolor="#3478ca" width="88" height="36"><font color="#ffffff"><b>EN</b></font></td>
    <td align="center" bgcolor="#e5e7eb" width="88" height="36"><a href="ja/README.md"><font color="#4b5563"><b>日本語</b></font></a></td>
  </tr>
</table>

A native **Rust** Windows desktop app for **Irodori-TTS v5**. The inference engine is **speech.cpp v0.19.0** (GGML / Vulkan / CUDA / CPU, MIT License), called through the C ABI of `speech.dll`. On NVIDIA GPUs the app automatically uses the bundled CUDA runtime in `runtime/speech-cuda/` (`CUDA0`, `GGML_CUDA_CUBLAS_COMPUTE_TYPE=bf16`); otherwise it keeps the Vulkan/CPU runtime in `runtime/speech/`.

**Documentation:** [User Guide (English)](md/USAGE.md) ｜ [使用解説書（日本語）](md/USAGE.ja.md) ｜ [Changelog](md/changelog.md)

- Supported models (9 curated MIT GGUF models — every family offers full-size non-quantized F16 alongside Q8_0, plus Q5_K for standard v5)
  - Standard v5 (40 steps, F16 / Q8_0 / Q5_K) — voice design from captions, CFG; **F16** is the maximum-quality non-quantized full-size model (~2.75 GB)
  - Official fast v5-MF (4 steps, F16 / Q8_0) — reference audio only (F16 ~2.73 GB)
  - DeNA PDD-4 (4 steps, F16 / Q8_0) — voice design, fast decoder (F16 ~2.85 GB)
  - DeNA PDD-2 (2 steps, F16 / Q8_0) — same as PDD-4, fastest (F16 ~2.85 GB)
- Features
  - **UI**: 6 languages (Japanese / English / Simplified Chinese / Traditional Chinese / French / Spanish) switchable in Settings with immediate effect and saved to `config/settings.json`; UI scale 100 / 110 / 125 / 150% (applied immediately); bundled Zen Maru Gothic font plus Windows CJK fonts for Chinese
  - **Audio creation**: three-pane studio editor (left navigation, center script cards with inline text editing, right tools panel for the selected line), per-card **Speaker source** (`Registered voice` / `None (auto)` / `Voice caption`, with a `Model:` selector and `Voice caption:` field with the 20 official examples for the non-voice sources), style captions with official examples (Style Caption dropdown: all 24 official examples; Voice design dropdown: all 20 official examples — labels are translated into the current UI language, and the applied caption text is Japanese), the official tag helper in the right panel (7 scoped tag buttons in official order + `[...]`; with the cursor inside a scoped tag, pressing the same tag removes it and another tag replaces it, plus a **Remove tag** button for the tag at the cursor or all tags in the selection; autocomplete from the official `docs/tags.csv` with frequency tiers, tag checks and an untagged hint, the official tagged text examples dropdown with 137 examples, plus an official tag/caption guide), continuation from the previous line, speed (FFmpeg atempo), trailing silence, shared generation settings (35 fields: CFG, steps, seed, `num_candidates` 1–32, seconds, `duration_scale` 0.5–2.0, `t_schedule_mode` (`linear` default / `sway`), `max_seconds`, `max_ref_seconds`, `max_text_len` / `max_voice_len` / `max_style_len`, `trim_tail` and `tail_*` thresholds, `speaker_uncond_mode`, `speaker_kv_scale` / `speaker_kv_min_t` / `speaker_kv_max_layers`, `split_long_text` default `true`) in the right panel shared by all cards, automatic long-text splitting on model limits only with a **Split, generate & join** toggle next to **Generate all** (`long_split_enabled`, default `true`) and a per-line split button (text exceeding the model's token limit or 60 s one-pass duration is split minimally with official quote/decimal/scope-aware boundaries and `normalize_text`, synthesized chunk by chunk in order with `seed + chunk_index` and a quality-first speaker anchor on chunk 1 when no reference is given, and joined into one audio file with optional `chunk_pause_seconds`; text within limits is never split unless split is requested), per-stage timings on completed cards (hover for the breakdown), auto-save, auto-export
  - **Voice registration & management**: clone from one or more local audio **or video** files **or `.gguf` voices** (**no upper duration limit**; 0.2 s minimum per clip, 0.5 s minimum total; 15–60 s recommended) — `+ Add files…` appends across folders, drag-and-drop audio/video/`.gguf`, manual path `Add` and `Clear all`, and an ordered queue with per-file/total WAV duration and `↑` / `↓` / `×` controls; CPU compilation with `speech.exe voice` (multi-WAV references, Speaker Inversion `.speaker.safetensors` embeddings via **Register from Speaker Inversion embedding**, `Reference loudness` — standard −16 LUFS, custom LUFS, or **Keep original loudness**), a 15 s `preview.wav` kept for the Voices-tab **Preview** button, replace a voice's reference audio with one or multiple files, voice design from captions (generate candidates → pick one to register), edit name/model/style/**avatar image**, delete, with an optional (default-on in GUI) **dedicated vocal-extraction circuit** (**Mel-Band-RoFormer** vocals model on ONNX Runtime, CUDA Execution Provider with automatic CPU fallback) that removes music/BGM in a separate process before handing clean vocals to the TTS engine; references longer than the codec limit are fitted automatically to speech.cpp's 3000-frame / 120 s reference ceiling (app ceiling 119 s / 2975 frames via dead-gap compaction and speech-segment selection)
  - **Speaker Inversion training (`Train` tab)**: builds an utterance dataset from local audio/video in one pass (optional Mel-Band-RoFormer vocal extraction → Silero VAD splitting into `1–25 s` clips → optional post-VAD RE-USE noise/reverb removal in 32-clip batches on `CUDA0` → ReazonSpeech v2 Japanese transcription in 16-clip batches), edits clips and transcripts in a full-height right panel (enable, preview, delete, `Save dataset` / `Select all` / `Clear selection`), then trains a `.speaker.safetensors` speaker embedding (tokens, steps, learning rate, batch size, seed, optional initial checkpoint, graceful stop-and-save) with the standalone native Rust `irodori-trainer.exe` (built from the `trainer/` crate — candle 0.11, safetensors, CUDA or CPU, no Python) and optionally auto-registers the result as a `.gguf` voice; GUI only (no CLI, HTTP API or MCP training command)
  - **LoRA fine-tuning (`LoRA training` tab)**: trains a LoRA adapter on the frozen v5 model (target presets match the official `lora_target_modules` table: `diffusion_attn` = 12 blocks × 15 attention tensors = 180 targets, `diffusion_attn_mlp` = 216, `diffusion_full` = 365 (AdaLN + timestep MLP + in/out projections), `all_attn` = 360 modules = DiT attention 180 + both latent encoders' attention 2 × 8 × 5 = 80 + the pretrained text/caption backbone attention `attn.Wqkv`/`attn.Wo` 2 × 25 × 2 = 100, and the remaining official presets `speaker_attn_mlp`, `adaln`, `conditioning`, `all_attn_mlp`, `all_linear`, `pretrained_backbone_attn`, `pretrained_backbone_attn_mlp`; any regex or comma-separated suffix list over the official module names is also accepted; PEFT `lora_dropout` and `lora_bias` `none`/`all`) and optionally the full 36-tensor Duration Predictor on the same single-speaker dataset with per-clip `voice_captions` / `style_captions` candidate lists (`voice_probability_with_reference` 0.25 identity selection, `Voice: ` / `Style: ` caption prefixes, caption backbone shared by voice and style), dynamic same-speaker reference sampling (25–3000-frame multi-clip concatenation → speaker encoder + masked-mean summary token), official condition dropout (text/tag/speaker/voice/style 0.1, style 0.3 on tag-tagged lines, tag stripping 0.1), official window sampling (full 0.9 / start 0.1, 1500-frame clips, `length_repeat` for clips > 750 frames), stratified logit-normal timesteps per micro-batch, `LengthGroupedSampler` batches (64-batch windows), `(loss / accumulation).backward()`, official `optim.py` optimizers (`adamw`, or `muon` on 2-D matrices with AdamW for the rest; parameter groups with the official weight-decay rule and `pretrained_text_encoder_learning_rate` 1e-5 for the backbone adapters), WSD learning-rate schedule (warmup/stable/min-LR-scale), official-style validation (stochastic windows/timesteps/noise, train=False dataset semantics, validation dropout profile; every `valid_every` steps and at the end) and checkpoints in the official layout (`checkpoint_NNNNNNN` latest periodic, `checkpoint_best_val_loss_*` best `checkpoint_best_n`, `checkpoint_final`) with PEFT adapter files, `config.json`, `irodori_lora_metadata.json` and a resumable `trainer_state.json` (official `save_checkpoint` dict schema, tensor payload in `trainer_state.bin`); the final-step weights are exported, like the official final checkpoint; on finish it writes a **merged GGUF** (`models/lora/<name>_lora.gguf` — the base file with the LoRA deltas `W + (α/r)·B·A` merged in FP32 back to the original dtype, the trained `duration.*` tensors and any trained biases swapped in, metadata/tokenizer/codec untouched) plus a **PEFT-format adapter** (`adapter_model.safetensors` + `adapter_config.json`) next to the dataset; the merged model appears in every model picker (as `LoRA: <name>`) immediately; GUI only (no CLI, HTTP API or MCP LoRA command)
  - **Long text & text normalization**: official `normalize_text` (tag-preserving symbol/dash/bracket/NFKC/ellipsis rules) and official boundary-priority splitting (outer sentence > inner-quote sentence > clause > space; decimal points, delivery tags, scoped tags and outer scopes respected); quality-first speaker anchoring (chunk 1 only, 2–12 s clean active-speech excerpt, 10 ms fades, peak ≤ 0.95, compiled once on CPU with `--keep-loudness`; later chunks reuse it with `cfg_scale_speaker ≤ 3.0` and `speaker_kv_scale = None`); `chunk_pause_seconds` (0.0 s direct join default; `0.30 s (official)` preset adds 300 ms with 3 ms cosine boundary fades); `max_ref_seconds`, `max_seconds` (10 ms fade-out clamp) and per-request token limits (`max_text_len`, `max_voice_len`, `max_style_len`)
  - **Custom local `.gguf` checkpoints**: `Local .gguf…` picker beside model selectors (Audio, Voice registration, Voice edit) and `--checkpoint` / `checkpoint` across CLI, HTTP API, MCP, voice registration and voice design; pre-built `.gguf` voice files pass straight to `speech.dll`
  - **Per-stage timings**: `StageTiming` (`model_load`, `reference_prepare`, `synthesize`, `chunk_XX`, `anchor_voice`, `join_chunks`, `post_process`, `total`) in CLI `[timings]`, HTTP `X-Irodori-Timings`, MCP `timings_ms`, and a GUI card duration label with hover breakdown
  - **Models**: list/status/download/delete for the 9 models (including full-size F16; Range resume, progress, SHA-256 verification); the bottom of the left menu shows `Models: X / 9` (downloaded count / 9; `モデル: X / 9 種` in Japanese UI) and updates in real time with local file checks
  - **Reading dictionary**: keyboard-driven entry — Enter in Word moves to Reading (or registers when both are filled), Enter in Reading registers and returns to Word, Enter during IME conversion is ignored, clicking an entry loads it for editing; add/update/delete entries in `config/reading_dictionary.json` (tag markup `[...]` / `<soft>` is preserved; spoken text inside a scoped tag `<soft>…</soft>` is still replaced)
  - **Undo / Redo**: up to 100 input snapshots (cards, generation settings, dictionary ON/OFF); each card's rendered result/status is restored by card ID. Toolbar buttons and `Ctrl+Z` / `Ctrl+Y` (`Ctrl+Shift+Z`)
  - **Input data save / load**: portable `irodori-input` v1 JSON containing only inputs (never generated results or audio paths). Unknown voices are kept as missing voices so you can pick a new speaker. Both Save/Load input-data dialogs open in `outputs/text` (created if missing). The script toolbar **Save** also writes a named copy `outputs/text/<script name>.json` alongside `projects/<id>.json`
  - **Bundles**: concatenated WAV or MP3 of rendered lines, or a ZIP with one WAV per line (plus sidecar TXT when enabled). Saving is refused when any line is ungenerated or its inputs changed since generation. Settings **Gap between lines in bundle WAV** (`bundle_gap_seconds`, 0–5 s, default 0.0) inserts silence between lines in bundle WAV and MP3 exports (not ZIP). Individual auto-export and bundles also support **MP3** (see [MP3 output & quality settings](#mp3-output--quality-settings))
  - **Audio preview playback**: play/stop rendered results, voice reference audio and design candidates via Windows WASAPI (16-bit stereo, MCI fallback)
  - **Local HTTP API / streaming**: start/stop from the GUI (Settings) or run `irodori-rust serve` (`wav`, `pcm`, and non-streaming `mp3` output); every request requires the per-start authentication token (`Authorization: Bearer` or `X-Irodori-Token`) and loopback `Host` / local `Origin` checks (see below)
  - **MCP server (agent control)**: built-in stdio Model Context Protocol server (`irodori-rust.exe --mcp`) exposing 25 tools for models, voices (clone/design/update/delete), scripts, synthesis, bundles, dictionary and settings

## Screenshots

All screenshots on this page are from the **English UI** (switch in **Settings → Language: English**). Japanese UI screenshots are on the [Japanese README](ja/README.md).

| Main screen — **Audio** tab (editor & voice effects) | Card text, voice & generation controls |
|---|---|
| <a href="md/images/en/01-editor-effects.png"><img src="md/images/en/01-editor-effects.png" alt="Audio editor and voice effects (English UI)" width="500"></a> | <a href="md/images/en/02-editor-text.png"><img src="md/images/en/02-editor-text.png" alt="Text, voice, speed and generation buttons (English UI)" width="500"></a> |
| Top bar (`Irodori-Rust v1.0.5`), left navigation with rabbit logo (7 tab buttons including `Train`), center script toolbar (incl. **Save combined WAV…**, **Save combined MP3…**, **Save combined ZIP…**) with the checked **Split, generate & join** toggle next to **Generate all**, script cards with inline text editing, and the right tools panel (`Selected: line 1`) with **Speaker source** (`Registered voice`), **Voice** (`Bright assistant (v5 Q5_K)`), **Speed**, **Trailing silence**, **Style Caption** and official examples, **Continue from previous line** and the **Voice effects** vertical sliders (volume, pitch, intonation, short pause). | The center script list scrolled to **Line 2** and **Line 3** with their inline text boxes, estimated length, and **Generate this line** / **Split, generate & join** buttons; the right tools panel keeps the selected line's settings and voice effects visible. |

| **Voices** tab | **Models** tab |
|---|---|
| <a href="md/images/en/03-voices.png"><img src="md/images/en/03-voices.png" alt="Voices tab (English UI)" width="500"></a> | <a href="md/images/en/04-models.png"><img src="md/images/en/04-models.png" alt="Models tab (English UI)" width="500"></a> |
| Registered voices (3 in the figure) with **Preview** / **Delete** and **Register a new voice** (Name, Models with **Local .gguf…**, Style Caption) with **Clone from local audio/video (multiple allowed)** expanded: **+ Add files…**, **Clear all**, the path field with **Add**, the ordered queue (`Selected: 2 file(s) (WAV total 56.2 s)` with `↑` / `↓` / `×`), **Reference loudness** (`Standard (-16 LUFS)`), **Max reference seconds (<= 0 unlimited)**, the checked **Extract vocals only (remove music/BGM)** box and **Register with this audio**, plus **Register from Speaker Inversion embedding (.speaker.safetensors)** and the voice-design collapsible below. Clicking a voice opens **Edit selected voice**. | The 9 MIT models (full-size F16 included) with `Downloaded` / `Not downloaded` status, size, **Download** / **Delete** buttons and relative storage paths. |

| **Dictionary** tab | **Settings** tab |
|---|---|
| <a href="md/images/en/05-dictionary.png"><img src="md/images/en/05-dictionary.png" alt="Reading dictionary tab (English UI)" width="500"></a> | <a href="md/images/en/06-settings.png"><img src="md/images/en/06-settings.png" alt="Settings tab (English UI)" width="500"></a> |
| Tag-preserving word → reading replacement with the keyboard hint (`Enter in Word → move to Reading ...`), **Word:** / **Reading:** inputs with **Add / Update**, and three registered entries (each with **Delete**). Clicking an entry loads it into the inputs for editing. | Shown with **Output format** set to `MP3`, scrolled to the lower part: `Save text` (unchecked), `Gap between lines in bundle WAV` (`0.00 s`), `Pause between long-text chunks` (`0.00 s` and the **`0.30 s (official)`** button), **`Output format`** (`MP3`), the expanded **`MP3 audio quality settings`** panel (`Bitrate mode: VBR (variable bitrate, recommended)`, **`VBR quality: 0`**, `Sample rate: Keep source sample rate`, `Channels: Mono (1 ch)`, `Use bit reservoir` checked, `Joint stereo` grayed out for mono, and the MP3 explanation), the **Local HTTP API** box (`Start the API server automatically when the GUI starts (127.0.0.1 only)` unchecked, `Port: 9880`, **Start API server**, **Stop API server**, `API server stopped`, the authentication-token note and endpoint line) and **Save settings** / **Unload model from memory**. Upper settings (`Language`, `Device`, `Lightweight decoder (for PDD)`, `Color theme`, `UI scale`, `Auto export`, `Save location`, `File name pattern`) are above the scroll position. |

| **Train** tab (Speaker Inversion training) |
|---|
| <a href="md/images/en/07-train.png"><img src="md/images/en/07-train.png" alt="Train tab (English UI)" width="500"></a> |
| Left menu with `Train` selected. Center pane: **1. Source audio/video → Auto-build dataset** (`Name` `Speaker A`, `+ Add files…`, `Clear all`, `Open existing dataset…`, `Extract vocals only (remove music/BGM)` checked, `Remove residual noise/reverb (RE-USE)`, `VAD slicing options`) and **3. Speaker Inversion training (export .speaker.safetensors)** (`Models` `Standard v5 (full-size, F16)` with `Local .gguf…`, `Style Caption (optional)` `Bright and friendly`, `Tokens` `16`, `Training steps` `600`, `Learning rate (lr)` `0.010`, `Batch size` `4`, `Seed` `0`, `Initial .speaker.safetensors to resume from (optional)`, `Auto-register as a voice when finished`, `Start training`). Right panel: **2. Review & edit clips and transcripts** with `Clips: 6 (6 enabled / 125.7 s total)` (green), `Save dataset` / `Select all` / `Clear selection`, and six clip cards (`#1`–`#6`, enable checkbox, preview, duration, `×`, 2-row transcript box each). |

Step-by-step GUI instructions with matching-language screenshots are in the **[User Guide (English)](md/USAGE.md)**.

## Build

```powershell
git clone https://github.com/ussoewwin/Irodori-Rust-GUI.git
cd Irodori-Rust-GUI
cargo build --release
copy target\release\irodori-rust.exe .\irodori-rust.exe
```

A prebuilt `irodori-rust.exe` is included at the repository root. Requirements to build: Rust 1.99+ (`x86_64-pc-windows-msvc`). `runtime/speech` and `runtime/speech-cuda` (speech.cpp v0.19.0, Vulkan/CPU and CUDA builds) and `assets/fonts` (Zen Maru Gothic) are included in the repository. On an NVIDIA GPU with the CUDA 13 runtime DLLs present (`cudart64_13.dll`, `cublas64_13.dll`, `cublasLt64_13.dll`, found via `CUDA_PATH` or `%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v*\bin\x64`), the app automatically selects `runtime/speech-cuda/` (`CUDA0`, with `GGML_CUDA_CUBLAS_COMPUTE_TYPE=bf16` set unless already set). This bundled CUDA runtime enables CUDA FlashAttention (`ggml_flash_attn_ext`): measured **6–29% faster** end to end and **~698 MiB (~17%) less peak VRAM** on a 60 s input than the two-matrix-product CUDA path (and ~1.38 GiB less than Vulkan on 60 s; see [Vulkan vs CUDA report](md/vulkan-vs-cuda.md) §11 for speed and VRAM figures and VRAM-saving notes). The v1.0.5 CUDA runtime additionally implements a native CUDA `GGML_OP_MAMBA1` kernel and chunked FP32 `im2col` + cuBLAS TF32 `CONV_2D`, so RE-USE runs directly on `CUDA0` (see [v1.0.5 Release Notes](md/release-notes-v1.0.5.md): RE-USE on a 5.68 s / 48 kHz input 4.080 s / RTFx 1.39 before → 1.497 s / RTFx 3.79 with the new kernel, Vulkan1 2.031 s / RTFx 2.80, waveform correlation 0.99999975). AMD/Intel GPUs and machines without those CUDA DLLs keep using the existing Vulkan/CPU runtime in `runtime/speech/`. FFmpeg is required for speed changes, pitch shifting (`rubberband`), non-WAV audio/video input (video audio-track extraction) and vocal-extraction preprocessing, and MP3 export (`libmp3lame`); the app looks for `ffmpeg.exe` on `PATH` or at `runtime/ffmpeg/bin/ffmpeg.exe`. For Chinese UI text the app loads Windows system fonts (Microsoft YaHei / Microsoft JhengHei) and Segoe UI Symbol for icons at runtime; they are not bundled.

Speaker Inversion and LoRA training (`Train` / `LoRA training` tabs) additionally require `irodori-trainer.exe`, built from the `trainer/` crate (`cd trainer && cargo build --release --features cuda`; drop `--features cuda` for a CPU-only trainer) and placed next to `irodori-rust.exe` (the app also searches the exe's folder and `trainer/target/release/`). It is not included in the repository. Dataset preparation uses the Silero VAD, ReazonSpeech v2 and (when RE-USE is enabled) RE-USE GGUFs under `models/` (same folder as the TTS models).

## Usage

```powershell
# GUI (no arguments)
.\irodori-rust.exe

# CLI
.\irodori-rust.exe devices
.\irodori-rust.exe models
.\irodori-rust.exe pull irodori-tts-v5:q5_k
# Full-size non-quantized F16 model (standard v5, ~2.75 GB)
.\irodori-rust.exe pull irodori-tts-v5:f16
.\irodori-rust.exe synth --model irodori-tts-v5:q5_k `
  --text "[calm, measured narration]こんにちは。今日はいい天気ですね。" `
  --seed 42 --out outputs/hello.wav

# Reference audio (voice clone)
.\irodori-rust.exe synth --model irodori-tts-v5:q5_k --text "おはようございます。" `
  --ref-wav outputs/hello.wav --out outputs/clone.wav

# Clone from a video file (extract audio track; vocal separation is on by default for video files)
.\irodori-rust.exe synth --model irodori-tts-v5:q5_k --text "おはようございます。" `
  --ref-wav sample.mp4 --extract-voice --out outputs/clone_video.wav

# Continuation
.\irodori-rust.exe synth --model irodori-tts-v5:q5_k --text "明日も晴れるといいですね。" `
  --continuation-wav outputs/hello.wav --original-text "こんにちは。今日はいい天気ですね。" `
  --out outputs/continuation.wav

# PDD-4 (4 steps, voice design from a caption)
.\irodori-rust.exe synth --model irodori-tts-v5-pdd4:q8_0 `
  --text "[cheerful, animated]おはようございます！" `
  --voice-caption "明るい声の若い女性" --style-caption "元気よく話す" --out outputs/pdd4.wav

# Custom local .gguf checkpoint with 4 candidates (seed + 100000 * i)
.\irodori-rust.exe synth --model irodori-tts-v5:q5_k --checkpoint models\my\custom.gguf `
  --text "おはようございます。" --num-candidates 4 --out outputs\candidate.wav

# Multiple reference files compiled on CPU (speech.exe voice), keeping the original loudness
.\irodori-rust.exe synth --model irodori-tts-v5:q5_k --ref-wavs ref_a.wav ref_b.wav `
  --ref-normalize-db none --text "おはようございます。" --out outputs\multi_ref.wav

# Preview playback (WASAPI / MCI fallback)
.\irodori-rust.exe play outputs\hello.wav

# Local HTTP API (127.0.0.1 only)
.\irodori-rust.exe serve --port 9880

# Built-in MCP server (stdio JSON-RPC for AI agents)
.\irodori-rust.exe --mcp
```

Models are stored under `models/`. If a model is missing, generation attempts to download it automatically with progress; downloading explicitly from the **Models** tab of the GUI is recommended.

### MP3 output & quality settings

- **Where MP3 can be selected**:
  - GUI **Settings → Output format** (`output_format` in `config/settings.json`: `wav` default or `mp3`) sets the default format for **auto-export** and the default for MCP `synthesize`.
  - GUI Editor toolbar has a dedicated **Save combined MP3…** (`まとめMP3保存…`) button alongside **Save combined WAV…** (always WAV) and **Save combined ZIP…** (always a ZIP of WAVs).
  - CLI `synth`: pass `--format mp3` or an `.mp3` `--out` path (`--out out.mp3` alone selects MP3 when `--format` is omitted).
  - HTTP API: `"response_format": "mp3"` (`stream: false` only).
  - MCP: `synthesize` (`format: "mp3"`), `synthesize_script` (`output_format: "mp3"` for one run), `export_bundle` (`format: "mp3"`), or set `output_format: "mp3"` via `update_settings`.
- **Encoder**: FFmpeg **`libmp3lame`** is required for every MP3 output (searched via `IRODORI_FFMPEG`, `runtime/ffmpeg/bin/ffmpeg.exe`, `PATH` or `C:\Program Files\ffmpeg\bin\ffmpeg.exe`). If FFmpeg or `libmp3lame` is missing, MP3 export fails with an explicit error and never falls back to WAV silently.

MP3 quality settings (stored in `config/settings.json`; GUI Settings shows the MP3 panel when Output format is `MP3`; MCP `synthesize` / `export_bundle` and HTTP requests accept per-call `mp3_*` overrides; CLI `synth` accepts `--mp3-*` flags without changing `settings.json`):

| Setting (`settings.json` / MCP / HTTP) | GUI label (Japanese UI) | Default | Range / allowed values | Effect |
|---|---|---|---|---|
| `output_format` | 出力形式 (`Output format`) | `wav` | `wav` / `mp3` | Default output format for auto-export and `synthesize` |
| `mp3_mode` | ビットレート方式 | `vbr` | `vbr` / `cbr` / `abr` | VBR (`-qscale:a`), CBR (`-b:a`), or ABR (`-b:a` with `-abr 1`) |
| `mp3_bitrate_kbps` | ビットレート | `192` | integer `8`–`320` (kbps) | CBR fixed bitrate or ABR target average bitrate (unused in `vbr`) |
| `mp3_vbr_quality` | VBR 品質 | `0` | integer `0`–`9` | libmp3lame VBR level `-qscale:a`: `0` = highest quality, `9` = smallest file |
| `mp3_sample_rate` | サンプリングレート | `0` | `0` or `48000` `44100` `32000` `24000` `22050` `16000` `12000` `11025` `8000` | `0` keeps source sample rate; non-zero resamples (`-ar`) |
| `mp3_channels` | チャンネル数 | `1` | `1` / `2` | `1` mono (`-ac 1`), `2` stereo (`-ac 2`) |
| `mp3_bit_reservoir` | ビットリザーバを使う | `true` | boolean | Bit reservoir (`-reservoir 1` / `0`) |
| `mp3_joint_stereo` | ジョイントステレオ | `true` | boolean | Joint stereo (`-joint_stereo`), passed **only when `mp3_channels` is `2`** |

CBR bitrate steps and ABR bounds depend on the effective sample rate (an explicit error lists allowed values instead of silently rounding):

| Effective sample rate | Allowed CBR bitrates (kbps) | Allowed ABR target range (kbps) |
|---|---|---|
| `48000`, `44100`, `32000` (also source ≥ 32 kHz when `mp3_sample_rate = 0`) | `32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320` | `32`–`320` |
| `24000`, `22050`, `16000` | `8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160` | `16`–`160` |
| `12000`, `11025`, `8000` | `8, 16, 24, 32, 40, 48, 56, 64` | `8`–`64` |

- MP3 files are written with the Xing/LAME header (FFmpeg default `write_xing=true`), so decoded MP3 length matches the source audio duration (encoder delay and padding are trimmed on decode).
- GUI **Save combined MP3…** and MCP `export_bundle` `format: "mp3"` concatenate cards first (inserting `bundle_gap_seconds` / `gap_seconds` silence between lines) and encode with these MP3 settings.

CLI examples:

```powershell
# MP3 with VBR quality 2 (keep 48 kHz, mono)
.\irodori-rust.exe synth --model irodori-tts-v5-pdd4:q8_0 --text "MP3で保存します。" `
  --format mp3 --mp3-mode vbr --mp3-vbr-quality 2 --out outputs/hello.mp3

# MP3 with CBR 192 kbps, 44.1 kHz, stereo (--out ending in .mp3 also selects MP3)
.\irodori-rust.exe synth --model irodori-tts-v5-pdd4:q8_0 --text "CBRテストです。" `
  --out outputs/cbr192.mp3 --mp3-mode cbr --mp3-bitrate 192 --mp3-sample-rate 44100 --mp3-channels 2
```

## Local HTTP API

Start/stop from **Settings → Local HTTP API** in the GUI (optional auto-start when the GUI launches), or with `irodori-rust serve [--host 127.0.0.1] [--port 9880]`. Binding is restricted to loopback (`127.0.0.1` / `localhost` / `::1`).

Every request requires an authentication token generated at each server start: send `Authorization: Bearer <token>` or `X-Irodori-Token: <token>`. While the server is running, the token is shown in **Settings → Local HTTP API** (with a Copy button); `irodori-rust serve` prints it on startup. Missing or invalid tokens get HTTP 401. The `Host` header must be loopback (`127.0.0.1`, `localhost`, or `[::1]`, optional port) and any `Origin` header must be a local `http://` origin; otherwise the server returns HTTP 403. The token changes on every server start and is not stored in settings.

Non-streaming responses include `X-Sample-Rate`, `X-TTS-Seed` and `X-Irodori-Timings` (`stage=ms,...` for `model_load`, `reference_prepare`, `synthesize`, `chunk_XX`, `anchor_voice`, `join_chunks`, `post_process`, `total`).

| Method | Path | Description |
|---|---|---|
| GET | `/healthz`, `/health` | Health JSON |
| GET | `/devices` | Available devices |
| GET | `/v1/models` | Model list (9 models, including F16) and download status |
| GET | `/v1/voices` | Registered voices |
| GET | `/` | Plain-text endpoint summary |
| POST | `/v1/irodori/synthesize` | Native JSON request |
| POST | `/v1/audio/speech` | OpenAI-compatible JSON (`input`, `instructions`, `speed`, ...) |

### Request (JSON)

`/v1/audio/speech` accepts `input` as an alias of `text` and `instructions` as an alias of `style_caption`. Fields inside an `irodori` object are also read as fallbacks for top-level fields.

| Field | Default | Description |
|---|---|---|
| `text` / `input` | required | Text to speak (1–200,000 characters) |
| `model` | `irodori-tts-v5:q5_k` | One of the 9 model IDs including F16 such as `irodori-tts-v5:f16`, or a local `.gguf` path (case-insensitive; aliases: `f16` / `fp16` → standard F16, `pdd-4`, `pdd_4`, `v5-mf`, `Q5_K`, `q8`, ...) |
| `checkpoint` | none | Local `.gguf` checkpoint path (overrides `model`) |
| `voice` / `voice_id` | none | Registered voice name or ID (uses its reference audio and style) |
| `reference_audio` / `ref_wav` | none | Path to a reference audio or video file (video audio track is extracted; relative to project root or absolute). An array with more than one path is accepted and compiled together (as `ref_wavs`) |
| `ref_wavs` | none | JSON array of multiple reference audio/video/`.gguf` paths, concatenated in order via `speech.exe voice` on CPU |
| `ref_embed` | none | Speaker Inversion embedding (`.speaker.safetensors`) path |
| `ref_normalize_db` | none | Target loudness in LUFS when compiling a reference, or `"none"` to keep the original loudness |
| `extract_voice` | none (auto by file type) | When cloning directly with `reference_audio` (without a registered `voice`/`voice_id` override), runs vocal separation to remove music/BGM before cloning; default when omitted is `true` for video files and `false` for audio files |
| `voice_caption` | none | Voice design from a caption (cannot be combined with reference audio; not supported by v5-MF) |
| `style_caption` / `instructions` | none | Style caption |
| `continuation_wav` + `original_text` | none | Continuation synthesis |
| `seed` | none | Seed (0–2^53-1) |
| `steps` / `num_steps` | model default | Sampling steps |
| `seconds` | none | Fixed duration in seconds |
| `duration_scale`, `cfg_scale_*`, `cfg_guidance_mode`, `cfg_min_t*`, `cfg_max_t`, `sway_coeff`, `t_schedule_mode`, `speaker_uncond_mode`, `speaker_kv_scale`, `speaker_kv_min_t`, `speaker_kv_max_layers`, `truncation_factor`, `rescale_k`, `rescale_sigma`, `trim_tail` (or `keep_tail`), `tail_window_size`, `tail_std_threshold`, `tail_mean_threshold`, `max_seconds`, `split_long_text`, `max_ref_seconds`, `max_text_len`, `max_voice_len`, `max_style_len` | defaults | Generation settings (`duration_scale` 0.5–2.0; `t_schedule_mode` `linear` default / `sway`; `split_long_text` default `true`; `trim_tail` default `true` = `keep_tail: false`; `max_seconds` 0.5–60; token limits 1–4096). Condition-specific CFG options are omitted from the speech.dll request when their condition is empty |
| `chunk_pause_seconds` | `settings.chunk_pause_seconds` | 0.0–2.0; silence inserted between long-text chunks (0.0 direct join, 0.3 official) |
| `codec_decoder` | settings value | `original` / `w768-48k` / `w384-48k` |
| `device` | settings value | `auto` / `gpu` / `cpu` / device name |
| `speed` | 1.0 | 0.75–1.5 (FFmpeg atempo; **not supported with `stream=true`**) |
| `response_format` | `wav` | `wav` (48 kHz / 24-bit mono), `pcm` (24-bit little-endian mono, headerless) or `mp3` (FFmpeg `libmp3lame`, `Content-Type: audio/mpeg`, non-streaming only) |
| `stream` | false | Phrase-level streaming |
| `stream_format` | - | `framed`: prefix every chunk with a 4-byte big-endian length |
| `mp3_mode` / `mp3_bitrate_kbps` / `mp3_vbr_quality` / `mp3_sample_rate` / `mp3_channels` / `mp3_bit_reservoir` / `mp3_joint_stereo` | `settings.json` `mp3_*` | Per-request MP3 quality overrides used when `response_format` is `"mp3"` (top level or inside `irodori`). Ranges: [MP3 output & quality settings](#mp3-output--quality-settings) |

### Examples

```powershell
curl.exe -sS -X POST http://127.0.0.1:9880/v1/irodori/synthesize `
  -H "Authorization: Bearer <token>" `
  -H "Content-Type: application/json" `
  -d '{"text":"こんにちは。","model":"irodori-tts-v5-pdd4:q8_0","seed":42}' `
  -o out.wav

curl.exe -sS -X POST http://127.0.0.1:9880/v1/audio/speech `
  -H "Authorization: Bearer <token>" `
  -H "Content-Type: application/json" `
  -d '{"model":"irodori-tts-v5:q5_k","input":"おはようございます。","voice":"<registered voice name>","instructions":"明るく","response_format":"wav"}' `
  -o speech.wav

# MP3 output (CBR 192 kbps, resampled to 44.1 kHz)
curl.exe -sS -X POST http://127.0.0.1:9880/v1/irodori/synthesize `
  -H "Authorization: Bearer <token>" `
  -H "Content-Type: application/json" `
  -d '{"text":"こんにちは。","response_format":"mp3","mp3_mode":"cbr","mp3_bitrate_kbps":192,"mp3_sample_rate":44100}' `
  -o out.mp3
```

### Streaming

With `"stream": true`, the text is split into phrases (`。！？!?；;`, newlines, commas, ...) and synthesized/sent phrase by phrase.

- `response_format: "wav"` (default): `Transfer-Encoding: chunked`. The first chunk carries a 44-byte RIFF header (for multiple phrases the RIFF/data size fields are `0xFFFFFFFF`); subsequent chunks are raw PCM24 frames.
- `response_format: "pcm"`: every chunk is raw PCM24.
- `X-TTS-Segments` reports the number of phrases; `X-Sample-Rate` reports the output sample rate (48,000 Hz by default).
- At most 128 phrases. Combining `seconds` or `continuation_wav` with multiple phrases requires non-streaming (returns an error).
- `"response_format": "mp3"` is **not supported with `"stream": true`** (returns HTTP 400 `response_format 'mp3' is not supported with stream=true.`). Invalid `response_format` values return HTTP 400 `response_format must be 'wav', 'pcm' or 'mp3'.`
- If synthesis of a later phrase fails, the stream ends early (first-phrase failures are returned as JSON errors).

## MCP Server (Agent Control)

`irodori-rust.exe` includes a built-in **Model Context Protocol (MCP)** server so AI agents can inspect and operate the app programmatically (implementation: `src/mcp.rs`). It exposes **25 tools** covering model management, voice registration/editing/deletion, voice design, speech synthesis (single lines and whole scripts), bundle export (WAV / ZIP), the reading dictionary, and application settings.

### 1. Architecture and basic behavior

- **Transport**: standard input/output (stdio) only, using **newline-delimited JSON-RPC 2.0 (one JSON object per line)**. It does **not** use the `Content-Length`-header framing used by some MCP stdio implementations. `stdout` carries only JSON-RPC response messages; log/diagnostic lines are never mixed into stdout (startup failures go to stderr).
- **Standalone process**: `--mcp` starts a dedicated server process without opening the GUI window (`speech.dll` itself is loaded lazily when `list_devices`, `get_status` or synthesis tools run). It can coexist with a running GUI as a separate process.
- **Shared workspace files**: settings (`config/settings.json`, `config/reading_dictionary.json`), voices (`voices/index.json` and `voices/<id>/`), scripts (`projects/<id>.json`), models (`models/`) and exports (`outputs/`) are the **same files used by the GUI and the local HTTP API**.
- **Lazy engine loading**: `speech.dll` and models are loaded when tools that need them are called. After a synthesis, the loaded model stays in memory, so subsequent syntheses with the same model skip reloading; switching to another model unloads the previous one first.
- **Sequential execution**: a single MCP process handles incoming lines one at a time. While a long tool call (model download, multi-card synthesis) is running, later requests are not answered until it finishes. Calls are **not** processed concurrently.
- **Language**: in MCP mode, message strings that go through the app's string table `t()` (argument/schema errors, engine errors, audio-processing and storage errors, default new-script names) are **fixed to English**, independent of `config/settings.json`'s `language`, and they do not change the GUI's language. Exceptions (values that intentionally stay Japanese) are listed precisely in **5.7**.

### 2. Startup, shutdown and environment variables

**How to start it**

Any of these puts the executable into MCP mode (normally the client config passes `args: ["--mcp"]`):

- `--mcp` appears **anywhere** in the command-line arguments (`args.iter().any(|a| a == "--mcp")`), e.g. `irodori-rust.exe devices --mcp` still starts MCP mode rather than `devices`.
- The **first** argument is `mcp` (`irodori-rust.exe mcp`).

**Environment variables**

| Variable | Effect | Default when unset |
|---|---|---|
| `IRODORI_ROOT` | Workspace root folder (parent of `config/`, `voices/`, `projects/`, `models/`, `outputs/`). | Searches upward up to 5 parent folders of the executable's location and the current working directory for `runtime/speech/speech.dll`; falls back to the executable's folder. |
| `IRODORI_SPEECH_DIR` | Folder containing `speech.dll` / `speech.exe`. | `<root>/runtime/speech-cuda` when an NVIDIA CUDA device is available, otherwise `<root>/runtime/speech` |

- Model files are stored under **`<root>/models/`** (the server passes `<root>/models` to `speech.exe` through the `SPEECH_MODEL_DIR` environment variable when querying the model catalog). Downloads use `curl.exe` (searched in order: `C:\Windows\System32\curl.exe` → `C:\Program Files\Git\mingw64\bin\curl.exe` → `curl.exe` on `PATH`).
- Before entering the MCP loop, `main()` calls `store::ensure_workspace()` to create the required folders (`config`, `voices`, `projects`, `models`, `temp`, `outputs`, `cache`, ...). If that fails, the program prints an error to stderr (prefixed `エラー: `) and exits with code `1` **before** starting the MCP server.

**How to stop it**

- When the client **closes stdin (sends EOF)**, the line-reading loop ends and the process exits cleanly with **exit code `0`**.
- Blank lines are skipped. A line that is not valid JSON returns a `-32700` parse error and the server keeps running for subsequent lines.

### 3. Registering with an MCP client

Use the `mcpServers` JSON format common to MCP clients, with the **absolute path** to `irodori-rust.exe` in a folder that contains `runtime/speech/` alongside it.

```json
{
  "mcpServers": {
    "irodori-rust": {
      "command": "<path-to-Irodori-Rust-GUI>\\irodori-rust.exe",
      "args": ["--mcp"]
    }
  }
}
```

To use a specific workspace folder, pass `IRODORI_ROOT` through `env`:

```json
{
  "mcpServers": {
    "irodori-rust": {
      "command": "<path-to-Irodori-Rust-GUI>\\irodori-rust.exe",
      "args": ["--mcp"],
      "env": {
        "IRODORI_ROOT": "<absolute path to workspace>"
      }
    }
  }
}
```

- Escape backslashes in JSON Windows paths as `\\`, or use forward slashes `/`.
- **Protocol framing check**: because this server speaks **newline-delimited JSON** rather than `Content-Length`-header framing, verify that your client/MCP bridge uses newline-delimited JSON on stdio. If your client expects header framing, connect through a newline-delimited bridge or talk to it directly (see the Python example in 7.2). To verify connectivity, call `get_status` and check for `ok: true` and `server.name: "irodori-rust"`.

### 4. Protocol specification

#### 4.1 Message format and request IDs

- One JSON value per line. **Batch requests** (JSON arrays) are accepted: the server returns an array of responses for the elements that produce responses, or **no response at all** if the batch contains only notifications. An **empty batch `[]`** returns a single JSON-RPC error object with code `-32600` (`Invalid Request: empty batch`).
- `"jsonrpc": "2.0"` is required. Non-object values or a `jsonrpc` value other than `"2.0"` get an `-32600` (`Invalid Request`) response with `id: null`.
- Messages **with an `id`** are treated as requests: they are processed and answered with the same `id` (string or number).
- **Messages without an `id` are treated as notifications: they are neither executed nor answered.** In particular, `{"jsonrpc":"2.0","method":"tools/call","params":{...}}` **without `id` never runs the tool and never returns anything** — always include an `id`.
- Any method starting with `notifications/` (including `notifications/initialized` and `notifications/cancelled`) is ignored regardless of whether `id` is present.

#### 4.2 Supported methods

| Method | `result` in the response / behavior |
|---|---|
| `initialize` | See **4.3** |
| `notifications/*` | Notification; no response |
| `ping` | `{}` |
| `tools/list` | `{"tools": [...25 tool definitions...]}`; each definition has `name`, `description`, `inputSchema`, and `annotations` |
| `tools/call` | Calls `params.name` with `params.arguments` (must be an object when provided; omitted or `null` becomes `{}`). Result/error rules in **4.4** |
| `resources/list` | `{"resources": []}` (resources are not exposed) |
| `resources/templates/list` | `{"resourceTemplates": []}` |
| `prompts/list` | `{"prompts": []}` (prompts are not exposed) |
| `logging/setLevel` | `{}` (no logging behavior change) |
| Anything else | JSON-RPC error `-32601` (`Method not found: <method>`) |

Example request lines to write to stdin:

```json
{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"my-agent","version":"1.0"}}}
{"jsonrpc":"2.0","method":"notifications/initialized"}
{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"get_status","arguments":{}}}
```

#### 4.3 `initialize` response and protocol versions

Supported protocol versions: **`2024-11-05`**, **`2025-03-26`**, **`2025-06-18`**. If `params.protocolVersion` is one of those three strings, the server returns that exact version; if it is missing or any other value, it returns **`2025-06-18`**.

Actual response shape when requesting `"2025-06-18"` (the long `instructions` string abbreviated):

```json
{
  "id": 1,
  "jsonrpc": "2.0",
  "result": {
    "capabilities": { "tools": { "listChanged": false } },
    "protocolVersion": "2025-06-18",
    "serverInfo": {
      "name": "irodori-rust",
      "title": "Irodori-Rust-GUI",
      "version": "1.0.5"
    },
    "instructions": "Irodori-Rust-GUI MCP server for local Irodori-TTS v5 speech synthesis. ..."
  }
}
```

- `capabilities.tools.listChanged` is `false` (tool list never changes at runtime). `resources` and `prompts` capabilities are not advertised.

#### 4.4 Tool results vs. errors — the two distinct failure shapes

Failures arrive in **two different shapes**. Clients must check both.

**(a) JSON-RPC protocol errors (`error` field present, no `result`)**

| Code | When it happens | Example `message` |
|---:|---|---|
| `-32700` | Line failed to parse as JSON (`id` is `null`) | `Parse error: ...` |
| `-32600` | Not an object, `jsonrpc` is not `"2.0"`, or an empty batch `[]` was sent | `Invalid Request` / `Invalid Request: empty batch` |
| `-32601` | Method is not supported | `Method not found: foo/bar` |
| `-32602` | `tools/call` `params.name` is **not one of the 25 tool names** | `Unknown tool: not_a_tool` |

**(b) Tool result (`result` present)**

Success shape (`result.content[0].text` is a pretty-printed JSON string that you parse again to get the tool's return object):

```json
{
  "jsonrpc": "2.0",
  "id": 3,
  "result": {
    "content": [
      { "type": "text", "text": "{\n  \"ok\": true,\n  ...\n}" }
    ],
    "isError": false
  }
}
```

Failure shape when the tool name **is** one of the 25 tools but argument validation or execution fails: `isError` is `true`, and `content[0].text` is a **plain-text English error message (not JSON)**. Always check `isError` before JSON-parsing `text`.

```json
{
  "jsonrpc": "2.0",
  "id": 3,
  "result": {
    "content": [
      { "type": "text", "text": "Missing required argument: text" }
    ],
    "isError": true
  }
}
```

- **Important exception (`isError: false` on partial failure)**: `synthesize_script` finishes all remaining cards even if some fail during generation, and returns **`isError: false`**. In that result object, `ok` equals `(failed_count == 0)`. Callers **must check `ok` (or `failed_count`) inside the returned JSON** for `synthesize_script`, not only `isError`.

**Strict schema validation and exact error message templates**

Before running a tool, `arguments` are checked against the `inputSchema` published in `tools/list` (see `validate_value` in `src/mcp.rs`). **Every object — the top-level arguments and nested `generation`, `effects` and `cards[]` objects alike — has `additionalProperties: false`**, so any unknown key anywhere fails with `isError: true` and no tool code runs.

| Violation | Exact `content[0].text` message format |
|---|---|
| `arguments` is not a JSON object (array, string, number...) | `Tool arguments must be a JSON object` |
| Missing required key | ``Missing required argument: <path>`` (nested keys joined by `.`, array indices as `cards[0].text`) |
| Unknown top-level argument | ``Unknown argument: <name>`` |
| Unknown nested property | ``Unknown property: <path>`` (e.g. ``Unknown property: generation.bogus``) |
| Wrong type | ``Argument `<path>` must be of type <string\|boolean\|integer\|number\|object\|array>`` (for `integer`, numbers with zero fractional part also pass) |
| Numeric / string-length / array-length limits | ``Argument `<path>` must be >= <min>`` / ``must be <= <max>`` / ``must be at least <n> characters`` / ``must be at most <n> characters`` / ``must have at least <n> items`` / ``must have at most <n> items`` |
| Value not in `enum` | ``Argument `<path>` is not an allowed value`` |

- **Schema checks run before trimming.** For example, `text` has `minLength: 1` on the raw string, so `"   "` passes schema validation, then fails at execution time with `text must not be empty.` (`isError: true`).
- Validation errors are returned as **`isError: true` tool results** (not JSON-RPC `-32602`). Only an unknown tool **name** returns JSON-RPC `-32602`.

**Tool annotations (`annotations` in `tools/list`)**

| Category | `readOnlyHint` | `destructiveHint` | `idempotentHint` | `openWorldHint` |
|---|---|---|---|---|
| Read-only tools (8): `get_status`, `list_devices`, `list_models`, `list_voices`, `list_scripts`, `get_script`, `list_dictionary`, `get_settings` | `true` | `false` | `true` | `true` |
| Destructive-hint tools (5): `delete_model`, `delete_voice`, `delete_script`, `delete_dictionary_entry`, `unload_model` | `false` | `true` | `false` | `true` |
| All other tools (12): create/update/download/synthesize/export tools | `false` | `false` | `false` | `true` |

- Annotations are hints only; there is **no confirmation prompt** in MCP tools. Destructive-hint tools run immediately.

### 5. Common data types and conventions

#### 5.1 Paths and `relative_path`

- Path arguments (`audio_path`, `out`, `reference_audio`, `continuation_wav`, ...) accept either an **absolute path** or a **path relative to the workspace root** (the `IRODORI_ROOT`/`root` folder, e.g. `outputs/hello.wav`). Both `\` and `/` separators work on Windows.
- Returned `path` fields are **absolute path strings** (separator style can mix `\` and `/` depending on how the path was joined).
- `relative_path` (forward-slash relative path from the workspace root) is added **only when the returned file path lies inside the workspace root**. If `out` points outside the workspace root, there is **no `relative_path` key** in the result. It is likewise omitted when `path` is `""` (unresolved model path in `list_models`).

#### 5.2 Specifying a model (`model` argument)

All `model` arguments accept canonical IDs or the aliases below, **case-insensitively**, through the same resolver used by the HTTP API (`models::map_model_alias`).

In addition, every `model` argument accepts a **local `.gguf` file path** (absolute or relative to the workspace root); a path is used as-is (not lowercased or alias-mapped). Where a tool has a `checkpoint` argument, `checkpoint` overrides `model`.

| Canonical model ID (returned in `model` fields) | Accepted aliases (case-insensitive) |
|---|---|
| `irodori-tts-v5:f16` (**full-size, max precision**) | **`f16` · `fp16` · `full` · `fullsize`** (canonical ID also works, e.g. `IRODORI-TTS-V5:F16`) |
| `irodori-tts-v5:q8_0` | `q8` · `q8_0` (canonical ID works too) |
| `irodori-tts-v5:q5_k` (default) | `q5_k` · `q5` · `v5` · `default` · `irodori` · `irodori-tts-v5` · `irodori-tts-v5-small` |
| `irodori-tts-v5-mf:f16` | canonical ID only (`irodori-tts-v5-mf:f16`, case-insensitive) |
| `irodori-tts-v5-mf:q8_0` | `mf` · `v5-mf` · `irodori-tts-v5-small-mf` (legacy `irodori-tts-v5-mf:q4_k` / `:q5_k` normalize to `:q8_0`) |
| `irodori-tts-v5-pdd4:f16` | canonical ID only (`irodori-tts-v5-pdd4:f16`, case-insensitive) |
| `irodori-tts-v5-pdd4:q8_0` | `pdd-4` · `pdd4` · `pdd_4` · `pdd-4step` · `pdd-4-step` · `irodori-tts-v5-small-pdd-4step` |
| `irodori-tts-v5-pdd2:f16` | canonical ID only (`irodori-tts-v5-pdd2:f16`, case-insensitive) |
| `irodori-tts-v5-pdd2:q8_0` | `pdd-2` · `pdd2` · `pdd_2` · `pdd-2step` · `pdd-2-step` · `irodori-tts-v5-small-pdd-2step` |

- **F16 (`:f16`) is a real selectable model and is never remapped to `q8_0`.** Legacy `irodori-tts-v5:q4_k` still normalizes to `q5_k`, and legacy `v5-mf:q4_k` / `v5-mf:q5_k` to `v5-mf:q8_0`. Model IDs are matched case-insensitively across CLI (`pull` / `synth --model`), HTTP API and MCP (the shared `normalize_model_id` lowercases them).
- Any string that does not resolve to one of the 9 canonical IDs fails with:
  ``Unknown model '<input>'. Available models: irodori-tts-v5:f16, irodori-tts-v5:q8_0, irodori-tts-v5:q5_k, irodori-tts-v5-mf:f16, irodori-tts-v5-mf:q8_0, irodori-tts-v5-pdd4:f16, irodori-tts-v5-pdd4:q8_0, irodori-tts-v5-pdd2:f16, irodori-tts-v5-pdd2:q8_0`` (`isError: true`).

#### 5.3 `generation` object

The `generation` argument is a JSON object in which you pass **only the fields you want to set**. Every `generation` schema rejects keys not listed below.

| Field | Type | Allowed range | Default when omitted (`Generation::default()`) |
|---|---|---|---|
| `steps` | integer | 1–120 | omitted (`null` internally) → model default: 40 for standard v5 (F16 / Q8_0 / Q5_K), 4 for v5-MF / PDD-4 (F16 / Q8_0), 2 for PDD-2 (F16 / Q8_0) |
| `duration_scale` | number | 0.5–2.0 | `1.0` |
| `seed` | integer | 0–9007199254740991 (2^53−1) | omitted (`null` internally) → random seed (the actual seed used is returned in `seed`) |
| `num_candidates` | integer | 1–32 | `1` (candidate `i` uses `seed + 100000 * i`; see `synthesize`) |
| `cfg_scale_text` | number | 0–10 | `3.0` (standard v5 only) |
| `cfg_scale_speaker` | number | 0–10 | `5.0` (standard v5 only; omitted from the speech.dll request when no speaker condition is present) |
| `cfg_scale_voice` | number | 0–10 | `3.0` (passed to speech.cpp as `cfg_scale_voice_caption`; standard v5 only; omitted when `voice_caption` is empty) |
| `cfg_scale_style` | number | 0–10 | `5.0` (passed to speech.cpp as `cfg_scale_instructions`; standard v5 only; omitted when Style Caption is empty) |
| `cfg_scale_tag` | number | 0–10 | `5.0` (standard v5 only) |
| `cfg_guidance_mode` | string | `"independent"` / `"alternating"` | `"independent"` |
| `cfg_min_t` | number | 0–1 | `0.5` |
| `cfg_max_t` | number | 0–1 | `1.0` |
| `cfg_min_t_voice` | number | 0–1 | `0.7` (omitted when `voice_caption` is empty) |
| `cfg_min_t_style` | number | 0–1 | `0.7` (omitted when Style Caption is empty) |
| `cfg_min_t_tag` | number | 0–1 | `0.7` |
| `t_schedule_mode` | string | `"linear"` / `"sway"` | `"linear"` (sends `sway_coeff = 0.0`, a uniform time grid) |
| `sway_coeff` | number | -1 to 1.5 | `-1.0` (sent only when `t_schedule_mode` is `"sway"`) |
| `seconds` | number | 0.5–60 | omitted (`null` internally) → automatic length |
| `max_seconds` | number | 0.5–60 | omitted → model one-pass limit (60 s); setting it disables auto-splitting and clamps output (10 ms cosine fade-out at the cut) |
| `split_long_text` | boolean | — | `true` (auto-split text that exceeds the model limits) |
| `max_ref_seconds` | number | finite; `<= 0` disables the cap | omitted → no cap on reference audio length |
| `max_text_len` | integer | 1–4096 | omitted → the model's `max_text_tokens` limit (a given value is clamped to the model limit) |
| `max_voice_len` | integer | 1–4096 | omitted → `256` |
| `max_style_len` | integer | 1–4096 | omitted → `256` |
| `speaker_uncond_mode` | string | `"mask"` / `"noise"` | `"mask"` |
| `speaker_kv_scale` | number | 0.01–10 | omitted → model default (sent only when a speaker condition is present) |
| `speaker_kv_min_t` | number | 0–1 | omitted → speech.cpp default (`0.9`; sent only when `speaker_kv_scale` is set) |
| `speaker_kv_max_layers` | integer | 1–12 | omitted → speech.cpp default (`12`; sent only when `speaker_kv_scale` is set) |
| `truncation_factor` | number | 0.01–10 | omitted → model default |
| `rescale_k` | number | 0.01–100 | omitted → disabled |
| `rescale_sigma` | number | 0.01–100 | omitted → disabled |
| `trim_tail` | boolean | — | `true` (mapped to speech.dll `keep_tail = !trim_tail`) |
| `tail_window_size` | integer | 1–1500 | `20` |
| `tail_std_threshold` | number | 1e-6–10 | `0.05` |
| `tail_mean_threshold` | number | 1e-6–10 | `0.1` |

**Conditional CFG emission**: `engine::build_options` sends condition-specific options only when the matching condition exists — `cfg_scale_speaker`, `speaker_uncond_mode`, `speaker_kv_scale`, `speaker_kv_min_t`, `speaker_kv_max_layers` only when a speaker reference is present; `cfg_scale_voice_caption` / `cfg_min_t_voice_caption` only when `voice_caption` is non-empty; `cfg_scale_instructions` / `cfg_min_t_instructions` only when Style Caption is non-empty. Options with an absent condition are omitted from the request instead of causing a speech.cpp error.

Additional validation rules (`Generation::validate()` after schema checks):

- `duration_scale` must be 0.5–2.0 and finite; `num_candidates` must be 1–32.
- `t_schedule_mode` must be `linear` or `sway`; `speaker_uncond_mode` must be `mask` or `noise`.
- `cfg_min_t` must not exceed `cfg_max_t` (else `Condition start must not exceed the end.`).
- `rescale_k` and `rescale_sigma` must be **specified together** (setting only one fails with `"Specify both rescale fields."`).
- `max_seconds` 0.5–60; `tail_window_size` 1–1500; `tail_std_threshold` / `tail_mean_threshold` 1e-6–10; token limits 1–4096; `speaker_kv_min_t` 0–1; `speaker_kv_max_layers` 1–12.
- CFG fields are forwarded **only to standard v5 (`irodori-tts-v5:*`)**; v5-MF and PDD models ignore them without error.
- **`null` values are rejected by the schema.** Sending `null` for `steps`, `seed`, `seconds`, `rescale_k`, etc. fails schema validation with e.g. ``Argument `generation.steps` must be of type integer``. To leave a field at its default in a fresh `generation` object, **omit that key** rather than passing `null`.
- Consequently, with `update_script`'s partial `generation` merge, you **cannot reset a previously set `steps` or `seed` back to "unset (`null`)"** through the tool (you can change it to another integer, or create a new script).

#### 5.4 `effects` object (voice effects)

Per-card / per-call voice effects. All 8 fields are optional (omitted fields use defaults via serde defaults), and unknown keys are rejected.

| Field | Type | Range | Default | What it does |
|---|---|---|---|---|
| `volume` | number | 0.0–2.0 | `1.0` | Waveform gain multiplier (clamped to `[-1, 1]`). |
| `pitch` | number | 0.5–2.0 | `1.0` | Pitch shift via FFmpeg `rubberband=pitch=<value>:formant=preserved` (duration preserved). **Any value other than 1.0 requires FFmpeg (rubberband)**. |
| `intonation` | number | 0.0–2.0 | `1.0` | Deviations beyond ±0.05 (code checks `abs(intonation - 1.0) > 0.05` for the Style Caption hint and `abs(intonation - 1.0) > 0.02` for loudness-envelope processing; see exact thresholds below) add an intonation Style Caption instruction and expand/flatten the short-time loudness envelope. |
| `short_pause_ms` | number | 0.0–500.0 | `150.0` | Target length (ms) for short interior silence gaps (< 280 ms). |
| `long_pause_ms` | number | 80.0–2000.0 | `370.0` | Target length (ms) for long interior silence gaps (≥ 280 ms). |
| `joy` | number | 0.0–1.0 | `0.0` | Values > 0.02 append a joy-intensity instruction to Style Caption. |
| `anger` | number | 0.0–1.0 | `0.0` | Values > 0.02 append an anger-intensity instruction. |
| `sadness` | number | 0.0–1.0 | `0.0` | Values > 0.02 append a sadness-intensity instruction. |

Exact thresholds and processing order:

- **Style Caption additions**: `joy` / `anger` / `sadness` above `0.02`, and `intonation` differing from `1.0` by more than `0.05` (`abs(intonation - 1.0) > 0.05`), generate Japanese style instructions appended to `style_caption` separated by `。` (no separator if `style_caption` is empty). Note that these appended instructions are Japanese text strings in `store.rs` even in MCP mode (they are model prompts, not UI text). The stored card `style_caption` is not modified.
- **Audio DSP order** (identical to the GUI and CLI `synth`): **`pauses → intonation envelope → volume → pitch (rubberband) → speed (FFmpeg atempo) → trailing silence`**. Skipped when unchanged (intonation envelope runs when `abs(intonation - 1.0) > 0.02`).
- **Pause adjustment** is skipped entirely when **both** `short_pause_ms` and `long_pause_ms` are within `0.5` ms of their defaults (`150` / `370`), preserving the model's natural pauses. When active, interior silence runs (≥ 40 ms, threshold = max(1% of peak, 0.0005)) are classified as short (< 280 ms) or long (≥ 280 ms) and replaced with the target lengths. Leading and trailing silence are not modified.

#### 5.5 Card input object (`cards` elements in `create_script` / `update_script`)

`cards` must be an array of **1–1000** objects (empty arrays and >1000 items fail schema validation).

| Field | Required | Type / constraint | Default when omitted |
|---|---|---|---|
| `text` | **yes** | string (max 100,000 chars). Inline tags are written in English, lower case, and are not read aloud: free-form `[...]` are delivery tags (how the following words are spoken; two or three comma-separated descriptors, e.g. `[calm, measured narration]`, `[shy, breathy]`) or event tags (a sound at that point, e.g. `[soft inhalation]`, `[pause]`, `[sharp gasp]`, `[soft breathy giggle]`); scoped tags are exactly the official seven `<whisper>` `<emphasis>` `<soft>` `<fast>` `<slow>` `<stress>` `<forceful>` (enclose the text they affect; nest; free-form tags may be inside; an open tag without its closing tag applies to the rest of the text). Scoped-tag problems are reported in `tag_issues` (warnings only). `""` is allowed at creation, but empty cards are skipped by bundle checks and rejected when explicitly selected by `ordinals`. | — |
| `id` | no | string of **exactly 32 alphanumeric characters** | auto-generated 32-hex-character UID |
| `voice_id` | no | string: a registered voice's **`id` or exact `name`**. If given non-empty, it is resolved and stored as the canonical voice `id`. Duplicate names fail — use the `id`. | `""` (unassigned) |
| `speaker_mode` | no | `"voice"` (registered voice, default) / `"none"` (unconstrained auto) / `"voice_caption"` (voice design from `voice_caption`) | `"voice"` |
| `model_id` | no | string: model id, alias, or local `.gguf` path used when `speaker_mode` is `"none"` or `"voice_caption"` (ignored for `"voice"`) | `""` (empty → default model) |
| `voice_caption` | no | string (max 2,000 chars): Voice Caption used when `speaker_mode` is `"voice_caption"` (voice-design-capable models only; rejected for v5-MF) | `""` |
| `style_caption` | no | string (max 2,000 chars; stored untrimmed as passed). Style layer (how the text is spoken: emotion, attitude, pace, volume, intonation, articulation; works with any voice source). Official examples (Japanese): `落ち着いた、淡々としたナレーション。中程度の速度と音量を保ち、明瞭に、一定のリズムで語る。` / `明るく親しみやすい、快活な話し方。弾むようなリズムで抑揚を豊かに使い、最後は丁寧に結ぶ。` (24 official examples in all — 14 Japanese, 10 English, from Irodori-TTS `docs/inference.md`, `skills/irodori-tts/` and other official docs; the GUI dropdown shows all 24 translated into the selected UI language and applies the Japanese caption text) | `""` (falls back to the voice's `style` at synthesis time) |
| `continuation` | no | boolean; **`cards[0]` is always forced to `false`** even if you pass `true` | `false` |
| `speed` | no | number (0.75–1.5) | `1.0` |
| `silence` | no | number (0.0–10.0), trailing silence seconds appended to this card's rendered audio | `0.0` |
| `effects` | no | `effects` object (5.4) | default `effects` |
| `filename` | no | string (card filename field, kept compatible with GUI cards) | `""` |

- Duplicate `id` values within `cards` fail with ``cards[i]: duplicate card id ...`` (`isError: true`). Passing a `voice_id` that matches **no registered voice** fails with ``cards[i]: Voice not found: ...`` (`cards` never leaves an arbitrary unknown `voice_id` string — only `""` or an existing registered voice's `id`).

#### 5.6 `Settings` return shape (differs from other tools)

`get_settings` and `update_settings` return the **`Settings` object directly** in `content[0].text`. They do **not** wrap it in `{ "ok": true, ... }` and there is **no `ok` key** — parse `text` and read the fields directly.

The exact 30 fields:

| Field | Type | Meaning |
|---|---|---|
| `schema` | integer | Schema version (normalized to `2`) |
| `device` | string | `auto` / `gpu` / `cpu` / device name |
| `codec_decoder` | string | `original` / `w768-48k` / `w384-48k` |
| `theme` | string | `light` / `dark` / `system` |
| `language` | string | Internal name (`Japanese`, `English`, `ChineseSimp`, `ChineseTrad`, `French`, `Spanish`) |
| `ui_scale` | number | UI zoom factor (0.8–1.6; GUI combo offers 1.0 / 1.1 / 1.25 / 1.5) |
| `auto_export` | boolean | Auto-copy rendered WAVs on completion (also the default `auto_export` for `synthesize_script`) |
| `custom_output` | boolean | Use custom export folder |
| `output_dir` | string | Custom export folder path (must be absolute when `custom_output` is `true`) |
| `custom_pattern` | boolean | Use custom filename pattern |
| `pattern` | string | Filename pattern (default `$連番$_$話者名$_$日付$`; tokens `$連番$` · `$話者名$` · `$テキスト$` · `$日付$`) |
| `txt` | boolean | Write sidecar `.txt` on export (also used in bundle ZIPs) |
| `bundle_gap_seconds` | number | Default gap (seconds) between lines in bundle WAVs (0.0–5.0, default `0.0`) |
| `chunk_pause_seconds` | number | Default silence inserted between chunks when long text is split (0.0–2.0, default `0.0`; 0.3 = official timing; editable via `update_settings`) |
| `long_split_enabled` | boolean | Per-line long-text split/generate/join toggle (default `true`; set to `true` and saved automatically when any generated line is long; read via `get_settings` / `get_status`, **not** editable via `update_settings`) |
| `last_project` | string | Script ID the GUI restores at startup |
| `http_api_enabled` | boolean | Whether the **GUI** auto-starts its local HTTP API on launch (does **not** start an HTTP server in MCP) |
| `http_api_port` | integer | HTTP API port (1024–65535, default `9880`) |
| `output_format` | string | Default output format for auto-export and `synthesize` (`wav` / `mp3`, default `"wav"`) |
| `mp3_mode` | string | MP3 bitrate mode: `vbr` / `cbr` / `abr` (default `"vbr"`) |
| `mp3_bitrate_kbps` | integer | CBR fixed bitrate or ABR target bitrate in kbps, 8–320 (default `192`; CBR steps depend on sample rate) |
| `mp3_vbr_quality` | integer | VBR quality 0 (highest) to 9 (smallest) passed to libmp3lame `-qscale:a` (default `0`) |
| `mp3_sample_rate` | integer | MP3 sample rate in Hz: `0` (keep source rate, default) or one of `48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000` |
| `mp3_channels` | integer | MP3 channels: `1` (mono, default) or `2` (stereo) |
| `mp3_bit_reservoir` | boolean | Enable MP3 bit reservoir (`-reservoir`, default `true`) |
| `mp3_joint_stereo` | boolean | Enable joint stereo for MP3 stereo output (`-joint_stereo`, default `true`) |
| `show_startup_guide` / `auto_browser` / `restore_input` / `inherit` | boolean | Legacy compatibility fields (read in `get_settings`, not editable via `update_settings`) |

#### 5.7 Exact language breakdown (what is English vs. Japanese)

| Field / message | Language returned in MCP mode |
|---|---|
| Schema validation errors and runtime error strings (`isError: true` `content[0].text`) | **English** — including engine, audio, and storage errors that go through `t()`. |
| Default script `name` when omitted in `create_script` | `"Untitled script"` (English). |
| `get_status` `engine.loaded_model` when no model is loaded | `"No model loaded"` (English). When a model is loaded: `"<model_id> @ <device>"` (e.g. `"irodori-tts-v5-pdd4:q8_0 @ Vulkan1"`). |
| Card `status` stored in scripts (and in `synthesize_script` `generated[].status`) | **Fixed Japanese strings** (shared data format with the GUI; not translated): `未生成` (not generated), `待機中` (queued), `完了` (done), `生成完了・書き出し失敗` (generated; export failed), `失敗` (failed), `停止` (stopped), and `中断（再生成できます）` (interrupted — produced when loading a script saved mid-run). MCP calls themselves normally produce `未生成`, `完了`, `生成完了・書き出し失敗`, or `失敗`. |
| `list_models` `name`, `group_label`, `size_label`, `description` | **Japanese** catalog literals returned verbatim (e.g. `"標準 v5（標準・Q5_K・おすすめ）"`, `"約 1.25 GB"`). `id`, `quant`, `steps`, etc. are unchanged. |
| Style Caption instructions auto-added by `effects` (joy/anger/sadness/intonation) | **Japanese** prompt text hard-coded in `store.rs` (`instruction_suffix`), sent to the model only; not shown as UI text. |
| Voice names, `style_caption`, script `name`, card `text` | Returned verbatim as stored/registered. |

### 6. Complete reference for all 25 tools

Every tool validates `arguments` strictly against `inputSchema` from `tools/list` (`additionalProperties: false` on all objects). Missing required arguments, wrong types, out-of-range values, or unknown keys return **`isError: true`** with an English message in `content[0].text` and **run nothing**. Only an unknown tool **name** returns JSON-RPC error `-32602`.

- Descriptions below describe the **object obtained by parsing `result.content[0].text` as JSON** (for `get_settings` and `update_settings`, that JSON is the `Settings` object itself, without `ok`).
- Common **`voice` object** (returned by `list_voices` and inside `register_voice` / `update_voice` / `replace_voice_audio` results):
  `id` (string, 32 chars) · `name` (string) · `model` (string, canonical ID or `.gguf` path) · `revision` (int) · `sound_revision` (int) · `style_caption` (string) · `caption` (string, kept equal to `style_caption`) · `style` (string, effective Style Caption: `style_caption` if non-empty else `caption`) · `audio` (string, relative path such as `voices/<id>/<file>.wav` or a `.gguf` file) · `preview_audio` (string, relative path `voices/<id>/preview.wav` when a preview exists, else `""`) · `preview_audio_exists` (boolean, present when `preview_audio` is non-empty) · `avatar` (string, relative path or `""`) · `audio_exists` (boolean, whether the reference file exists on disk). If a voice record contains a `creation` field, it is included too.

#### 6.1 Status and devices (3 tools)

- **`get_status`** (read-only)
  - **Arguments**: none (`{}`).
  - **Returns**: `ok` (`true`), `server` (`{name: "irodori-rust", version: "1.0.5"}`), `workspace_root` (string), `speech_cpp_version` (string, or `null` if engine init failed), `engine` (see below), `settings` (full 30-field `Settings` object), `counts` (`{voices, models_total, models_fetched, scripts, dictionary_entries}` — `models_total` is `9` (`models::MODELS.len()`); `scripts` counts valid script JSON files readable in `projects/`), `catalog_error` (string or `null`).
    - `engine` is `{speech_cpp_version, loaded_model, devices: [{name, kind, description, total_bytes, free_bytes}]}` on success, or **`{error: "<message>"}`** if engine initialization (`speech.dll` load) fails. Even in that failure case `get_status` returns `isError: false` with `ok: true`.
  - **Notes**: First call loads `speech.dll` (does not load a model yet, so no model VRAM is allocated). Model status queries spawn `speech.exe models --json` briefly.

- **`list_devices`** (read-only)
  - **Arguments**: none.
  - **Returns**: `devices` (array of `{name, kind, description, total_bytes, free_bytes}`; `kind` is e.g. `"gpu"`, `"igpu"`, `"cpu"`), `auto_device` (device chosen for `auto` — discrete GPU first, then integrated GPU, else `"cpu"`), `auto_label` (display label string).
  - **Notes**: Returns `isError: true` if `speech.dll` cannot be loaded.

- **`unload_model`** (`destructiveHint: true`)
  - **Arguments**: none.
  - **Returns**: `{ok: true, unloaded: true}` if a model was loaded in the MCP process; `{ok: true, unloaded: false, note: "The MCP server has not loaded the engine yet."}` if the engine has not been initialized yet.
  - **Notes**: Unloads **only the model inside this MCP process** (frees its VRAM). Never affects a running GUI's model. Reloaded automatically on the next synthesis.

#### 6.2 Models (3 tools)

- **`list_models`** (read-only)
  - **Arguments**: none.
  - **Returns**: `models` (9 items in fixed order: `irodori-tts-v5:f16` → `:q8_0` → `:q5_k` → `irodori-tts-v5-mf:f16` → `:q8_0` → `irodori-tts-v5-pdd4:f16` → `:q8_0` → `irodori-tts-v5-pdd2:f16` → `:q8_0`; short suffix written after the first full ID for readability), `catalog_error` (string or `null`).
    - Each item: `id`, `name` (Japanese), `group_label` (Japanese), `quant`, `size_label` (Japanese), `description` (Japanese), `steps` (int), `max_seconds` (float, `60.0`), `supports_voice_design` (bool), `supports_cfg` (bool), `supports_fast_decoder` (bool), `is_external_distill` (bool), `fetched` (bool), `partial_bytes` (int, size of `.partial` when downloading; `0` otherwise), `size_bytes` (int, actual file size when fetched else catalog expected size or `0`), `path` (absolute path, or `""` if unresolved), `relative_path` (only when `path` is non-empty and inside workspace root), `error` (only if this item failed to resolve).
  - **Notes**: `fetched` checks **file existence and size match** only (SHA-256 is not recomputed). When `catalog_error` is non-null, `isError` is still `false` and items report `fetched: false`.

- **`download_model`**
  - **Arguments**: `model` (**required**, string — model ID or alias).
  - **Returns**: `ok` (`true`), `model` (canonical ID), `downloaded` (bool, `!already_present`), `already_present` (bool, whether `fetched` was already true before the call), `path`, `relative_path` (when inside root), `size_bytes` (int, completed file size), `elapsed_ms` (int, wall-clock ms).
  - **Notes and constraints**:
    - Downloads **1.2–2.9 GB** synchronously (Q5_K/Q8_0 are ~1.25–1.76 GB, F16 full-size models are ~2.73–2.85 GB); **no response is sent until it completes**. Use a generous client timeout.
    - Resumes partial downloads from a `.partial` file via HTTP Range, and verifies **file size and SHA-256** (when `sha256` is present in the catalog) after download; on mismatch the `.partial` is deleted and `isError: true` is returned.
    - If a file of the expected size already exists, it is returned without downloading again (`already_present: true`, tiny `elapsed_ms`).

- **`delete_model`** (`destructiveHint: true`)
  - **Arguments**: `model` (**required**, string).
  - **Returns**: `ok` (`true`), `model` (canonical ID), `removed` (bool — `true` if the GGUF or `.partial` was deleted, `false` if nothing existed; `false` still returns `ok: true`, `isError: false`).
  - **Notes**: Resolves source path via the model catalog; catalog resolution failure returns `isError: true`. If the model is currently loaded in the MCP process (or in the GUI), Windows file locking can make deletion fail with an error; calling `unload_model` first (and closing the GUI) avoids lock failures.

#### 6.3 Voices (6 tools)

The `voice` argument (used to address an existing voice) accepts a voice **`id`** or **exact `name`**. If multiple voices share that `name`, the call fails with `Voice name '<name>' is ambiguous (<n> voices share it). Use the voice id instead.` — pass the `id` instead.

- **`list_voices`** (read-only)
  - **Arguments**: none.
  - **Returns**: `voices` (array of common `voice` objects), `count` (int).

- **`register_voice`**
  - **Arguments**:
    - `name` (**required**, string, 1–80 chars after trimming)
    - `audio_path` (optional unless `audio_paths` / `ref_embed` is given; string — path to a source audio **or video** file)
    - `audio_paths` (optional, array of strings, minItems 1 — multiple reference audio/video/`.gguf` paths concatenated in order via `speech.exe voice` on CPU)
    - `ref_embed` (optional, string — Speaker Inversion embedding `.speaker.safetensors` path converted to a reusable `.gguf` voice file on CPU)
    - `ref_normalize_db` (optional, number or `"none"` — target loudness in LUFS when compiling a `.gguf` voice file (default: model −16 LUFS); `"none"` keeps the original loudness)
    - `ref_keep_loudness` (optional, boolean — keep original reference loudness instead of normalizing to −16 LUFS)
    - `max_ref_seconds` (optional, number — optional maximum reference audio duration in seconds; `<= 0` disables the cap)
    - `model` (optional, string — model ID, alias, or local `.gguf` path; default `irodori-tts-v5:q5_k`)
    - `checkpoint` (optional, string — local `.gguf` checkpoint path, overrides `model`)
    - `style_caption` (optional, string, up to 2,000 chars; default `""`)
    - `extract_voice` (optional, boolean — run the dedicated vocal-separation circuit to remove music/BGM before saving the reference WAV. Default when omitted: `true` for video files, `false` for audio files)
  - **Returns**: `ok` (`true`), `voice` (the newly registered `voice` object; `audio` is `voices/<new-id>/<uid>.wav`, or a `.gguf` file when compiled).
  - **Notes and constraints**:
    - Nonexistent source path → `isError: true` (`Audio file not found: ...`). Provide at least one of `audio_path`, `audio_paths` or `ref_embed`.
    - Input is normalized to **mono 48 kHz 24-bit WAV** and stored under `voices/<id>/`. **There is no upper duration limit**; each clip must be at least **0.2 s** and multiple clips must total at least **0.5 s** (15–60 s is recommended for cloning quality). **Audio formats** include WAV / MP3 / FLAC / OGG / M4A / AAC / Opus / WMA and **video formats** include MP4 / MKV / MOV / AVI / WebM / M4V / WMV / FLV / TS / MPG / MPEG (any FFmpeg-readable container): non-WAV input, including video audio tracks, is decoded with FFmpeg (`-map 0:a:0 -vn -sn -dn`). **FFmpeg is required** for non-WAV inputs (resolved via `IRODORI_FFMPEG`, `runtime/ffmpeg/bin`, or system `PATH`). If FFmpeg is missing, registration fails; if the video has **no audio track**, registration fails with an explicit `No audio track found in ...` error — either way no voice entry, partial file, or empty voice folder is left.
    - Multiple files, `ref_embed`, `.gguf` sources, or loudness options compile a `.gguf` voice file on CPU with `speech.exe voice`; when compiled from audio/video sources, up to **15 s** of mono audio is also saved as `voices/<id>/preview.wav` (`preview_audio`) for GUI Preview playback (synthesis uses the `.gguf` directly).
    - Updates `voices/index.json`. No model download or synthesis is performed by this tool.

- **`update_voice`**
  - **Arguments**:
    - `voice` (**required**, string, target ID or exact name)
    - `name` (optional, string, 1–80 chars)
    - `model` (optional, string — model ID or alias)
    - `style_caption` (optional, string, max 2,000 chars; `""` clears it)
  - **Returns**: `ok` (`true`), `voice` (updated `voice` object).
  - **Notes and constraints**:
    - At least **one** of `name`, `model`, `style_caption` must be supplied (else `isError: true`).
    - Increments `revision` by 1. Updates `sound_revision` to the new `revision` **only if `model` or effective `style` actually changed** (same logic as the GUI's save button).

- **`replace_voice_audio`**
  - **Arguments**: `voice` (**required**, string), `audio_path` (**required**, string — new audio or video file).
  - **Optional**: `extract_voice` (boolean — extract vocals only via vocal separation, removing BGM/music. Default when omitted: `true` for video files, `false` for audio files).
  - **Returns**: `ok` (`true`), `voice` (updated `voice` object), `duration_seconds` (float — normalized clip length in seconds).
  - **Notes and constraints**: Same normalization rules as `register_voice` (minimum 0.2 s, **no upper duration limit**). Writes to a **new** filename (`voices/<id>/<different-uid>.wav`), so **the previous reference audio file remains in `voices/<id>/`**. Increments `revision` by 1 and sets `sound_revision` equal to the new `revision`.

- **`delete_voice`** (`destructiveHint: true`)
  - **Arguments**: `voice` (**required**, string — ID or exact name).
  - **Returns**: `ok` (`true`), `deleted` (`{id, name, model}`), `note` (the string `"Reference audio and avatar files remain under voices/<id>/."`).
  - **Important notes**:
    - Removes the entry from **`voices/index.json` only**. Reference WAVs and avatar images under `voices/<id>/` are **left on disk** (same as the GUI).
    - **Script cards referencing that voice are not rewritten**: their `voice_id` keeps the deleted ID, so a later `synthesize_script` on those scripts fails at pre-check with `voice is not registered`. Clear `voice_id` to `""` or assign another voice with `update_script` first if needed.
    - No confirmation prompt.

#### 6.4 Voice design (1 tool)

- **`design_voice`**
  - **Arguments**:
    - `voice_caption` (**required**, string — description of the voice; whitespace-only fails at runtime with `isError`)
    - `model` (optional, string — model ID, alias, or local `.gguf` path; default **`irodori-tts-v5:q5_k`**. `v5-mf` is rejected because it has `supports_voice_design: false`)
    - `checkpoint` (optional, string — local `.gguf` checkpoint path, overrides `model`)
    - `style_caption` (optional, string — Style Caption for sample generation; default `""`)
    - `candidates` (optional, integer — **1–8**, default `1`)
    - `generation` (optional, `generation` object from 5.3. **There are no top-level `steps` or `seed` arguments on this tool** — pass them inside `generation`, e.g. `{"steps": 4, "seed": 42}`)
  - **Returns**: `ok` (`true`), `model` (canonical ID), `voice_caption`, `style_caption`, `candidates` (array of `{index: 1-based, path, relative_path, seed, sample_rate, duration_seconds, device}`), `hint` (English hint string).
  - **Notes and constraints**:
    - Reads a **fixed built-in Japanese sample sentence** (`REGISTRATION_SAMPLE_TEXT`, 74 Japanese characters); the sample text cannot be customized via an argument. WAVs are saved under `outputs/internal/<run_id>/voice_XX.wav`.
    - Seeds: when `generation.seed` is set, candidate `i` (0-based) uses `generation.seed + i * 100000`; otherwise random seeds are used (returned in each candidate's `seed`).
    - **Returned WAVs are not voices yet.** To keep a candidate, pass its `relative_path` (or `path`) as `audio_path` to `register_voice`.
    - Automatically downloads the model first if not yet downloaded.

#### 6.5 Single-line synthesis (1 tool)

- **`synthesize`**
  - **Arguments**:
    - `text` (**required**, string — schema 1–100,000 chars; trimmed at runtime, empty after trim → `text must not be empty.`)
    - `model` (optional, string — model id, alias, or a local `.gguf` path; priority: ① this `model` → ② the `model` of `voice` if `voice` is given → ③ default `irodori-tts-v5:q5_k`)
    - `checkpoint` (optional, string — local `.gguf` checkpoint path; overrides `model`)
    - `voice` (optional, string — registered voice ID or exact name)
    - `reference_audio` (optional, string — reference audio or video file path; non-WAV inputs and video audio tracks are converted to WAV automatically at synthesis time)
    - `reference_audios` (optional, array of strings, minItems 1 — multiple reference audio/video/`.gguf` paths concatenated in order via `speech.exe voice` on CPU)
    - `ref_embed` (optional, string — Speaker Inversion embedding `.speaker.safetensors` path)
    - `ref_normalize_db` (optional, number or `"none"` — target loudness in LUFS for reference voice compilation, or `"none"` to keep the original loudness)
    - `ref_keep_loudness` (optional, boolean — keep original reference loudness instead of normalizing to −16 LUFS)
    - `max_ref_seconds` (optional, number — maximum reference audio duration in seconds; `<= 0` disables the cap)
    - `extract_voice` (optional, boolean — applies when `reference_audio` is given directly (and `voice` is not): run vocal separation to remove music/BGM before cloning. Default when omitted: `true` if `reference_audio` is a video file, otherwise `false`)
    - `voice_caption` (optional, string — voice design from text; default `""`)
    - `style_caption` (optional, string — Style Caption; priority: ① non-empty `style_caption` argument → ② `voice`'s `style` when `voice` is given → ③ `""`)
    - `continuation_wav` (optional, string — preceding audio file for continuation)
    - `original_text` (optional, string — text spoken in `continuation_wav`)
    - `device` (optional, string — `auto` / `gpu` / `cpu` / device name; default `settings.json`'s `device`)
    - `codec_decoder` (optional, string — enum `"original"` / `"w768-48k"` / `"w384-48k"`; default `settings.json`'s `codec_decoder`)
    - `generation` (optional, `generation` object from 5.3)
    - `steps` (optional, integer 1–120), `seed` (optional, integer 0–9007199254740991), `num_candidates` (optional, integer 1–32), `seconds` (optional, number 0.5–60), `max_seconds` (optional, number 0.5–60), `split_long_text` (optional, boolean), `max_ref_seconds` (optional, number), `max_text_len` / `max_voice_len` / `max_style_len` (optional, integer 1–4096), `duration_scale` (optional, number 0.5–2.0), `chunk_pause_seconds` (optional, number 0.0–2.0)
      - These top-level overrides are applied **after** `generation`, so they **win over** the same keys inside `generation` when both are provided. `chunk_pause_seconds` (0.0 direct join, 0.3 official) defaults to `settings.chunk_pause_seconds` when omitted.
    - `speed` (optional, number 0.75–1.5, default `1.0`)
    - `silence` (optional, number 0.0–10.0, default `0.0`, trailing silence seconds)
    - `effects` (optional, `effects` object from 5.4)
    - `apply_dictionary` (optional, boolean, default `false`)
    - `out` (optional, string — output path; extension for the effective format (`.wav` or `.mp3`) is appended when omitted from the filename; default is `outputs/exports/mcp_<YYYYMMDD>_<8hex>.wav` or `.mp3`)
    - `format` (optional, string — enum `"wav"` / `"mp3"`; default priority: ① this `format` → ② `out` extension (`.mp3` → `mp3`, `.wav` → `wav`) when present → ③ `settings.output_format` (`wav` by default). If `out` has `.wav` or `.mp3` that contradicts the resolved format, the call fails with `Output extension '...' does not match format '...'.`)
    - MP3 quality overrides (all optional; default to `settings.json` `mp3_*` values and never modify `settings.json`):
      - `mp3_mode` (string, enum `"vbr"` / `"cbr"` / `"abr"`, default `settings.mp3_mode` = `"vbr"`)
      - `mp3_bitrate_kbps` (integer 8–320, default `192` — CBR fixed bitrate or ABR target bitrate in kbps; CBR values must match a standard step for the effective sample rate)
      - `mp3_vbr_quality` (integer 0–9, default `0` — LAME VBR quality `-qscale:a`, 0 = highest quality, 9 = smallest size)
      - `mp3_sample_rate` (integer enum `0` / `48000` / `44100` / `32000` / `24000` / `22050` / `16000` / `12000` / `11025` / `8000`, default `0` = keep source sample rate)
      - `mp3_channels` (integer enum `1` / `2`, default `1` — 1 mono, 2 stereo)
      - `mp3_bit_reservoir` (boolean, default `true` — libmp3lame `-reservoir`)
      - `mp3_joint_stereo` (boolean, default `true` — libmp3lame `-joint_stereo`, passed only when `mp3_channels` is `2`)
  - **Returns**: `ok` (`true`), `path` (final output file absolute path), `relative_path` (when inside root), `raw_path` (raw pre-effects WAV path `outputs/internal/<run_id>/01.wav`), `format` (`"wav"` or `"mp3"`), `size_bytes` (int), `duration_seconds` (float — length of the final audio in seconds; for MP3 this is the source length before encoding and matches decoded length), `sample_rate` (int — output sample rate after any MP3 resampling), `seed` (int, actual seed used), `device` (string, actual execution device), `model` (string, canonical ID), `chunks_synthesized` (int — number of chunks synthesized in order and joined; `1` when not split), `timings_ms` (object of per-stage milliseconds: `model_load`, `reference_prepare`, `synthesize`, `chunk_XX`, `anchor_voice`, `join_chunks`, `post_process`, `total`), `text` (string, text actually spoken after dictionary replacement), `dictionary_applied` (bool), `effects` (object, effective 8 effect values), `speed` (float), `silence` (float), `tag_issues` (array of English warning strings for malformed scoped tags in the spoken text — `Unsupported tag`, `not closed`, `no matching opening tag`, `contains a closing`; empty when clean; warnings only), `candidates` (array of `{index, path, raw_path, seed, duration_seconds, size_bytes, relative_path?}` — **only when `num_candidates > 1`**; the top-level `path`/`seed`/`duration_seconds` are candidate 1), plus `mp3` (object with the effective `mp3_mode`/`bitrate_kbps`/`vbr_quality`/`sample_rate`/`channels`/`bit_reservoir`/`joint_stereo` values) **only when `format` is `"mp3"`**.
  - **Exact behavior and constraints**:
    - **When both `voice` and `reference_audio` are given, `voice` wins and overwrites `reference_audio` with that voice's reference audio.**
    - Reference audio (via `voice` or `reference_audio`) **cannot be combined with `voice_caption`** (`Cannot combine reference audio/voice with voice_caption.`). `voice_caption` also requires a voice-design-capable model (v5-MF fails).
    - `continuation_wav` **requires a non-empty `original_text`**. Nonexistent file paths return `isError: true`.
    - `apply_dictionary: true` applies `config/reading_dictionary.json` to both `text` and `original_text` (returned `text` is the post-dictionary text). Default `false` never applies the dictionary (independent of any script's `dictionary_enabled`).
    - Inline tags are written in English, lower case, and are not read aloud: free-form `[...]` tags are delivery tags (how the following words are spoken; two or three comma-separated descriptors at the start or where the delivery changes, e.g. `[calm, measured narration]`, `[shy, breathy]`, `[cheerful and animated]`) or event tags (a sound at that point, e.g. `[soft inhalation]`, `[pause]`, `[sharp gasp]`, `[soft breathy giggle]`); scoped tags are exactly seven: `<whisper>` whispered, `<emphasis>` emphasized word or phrase, `<soft>` soft gentle quiet voice (not a whisper), `<fast>` spoken quickly, `<slow>` spoken slowly drawn out (fast and slow also change the predicted length), `<stress>` strong stress on a word (rarest), `<forceful>` forceful loud projected. Scoped tags nest, free-form tags may be written inside them, and an open tag without its closing tag applies to the rest of the text. `tag_issues` lists malformed scoped tags as English warnings (unsupported tag, unclosed tag, unexpected closing tag, mismatched nesting) — **warnings only, synthesis still runs**. Untagged text tends to come out flat even with an emotional Style caption; for expressive speech place a delivery tag at the start (neutral narration may be plain or `[calm, measured narration]`).
    - Omitting `generation` uses `Generation` defaults (`duration_scale: 1.0`, `steps`/`seed`/`seconds` unset, default CFG values, `num_candidates: 1`, `t_schedule_mode: "linear"`, `split_long_text: true`, `trim_tail: true`) — **not** any script's settings. Only `device`, `codec_decoder` and `chunk_pause_seconds` fall back to `settings.json`.
    - **Multi-candidate generation**: with `num_candidates > 1`, candidates are written as `<stem>_001.<ext>`, `<stem>_002.<ext>`, … (the `out` stem + `_0NN`), candidate `i` uses seed `base_seed + i * 100000` (base seed = `seed` if given, otherwise the first candidate's random seed), and the response lists them in `candidates` (top-level fields describe candidate 1).
    - **Automatically downloads missing models** before synthesis (unlike the GUI's generate button, which refuses an undownloaded model). Call `list_models` first if you want to avoid surprise multi-GB downloads.
    - FFmpeg is required when `pitch != 1.0`, `speed != 1.0`, reference audio is non-WAV, or MP3 output is selected (`pitch` requires rubberband; MP3 uses `libmp3lame`). Without FFmpeg (or without `libmp3lame` for MP3), returns `isError: true` without producing a partial MP3 file (internal WAVs under `outputs/internal/` remain).
    - **Existing `out` files are overwritten without confirmation.** Omit `out` to get an auto-generated non-colliding filename.

#### 6.6 Script (project) management (5 tools)

- **`list_scripts`** (read-only)
  - **Arguments**: none.
  - **Returns**: `scripts` (array), `count` (int). Each item: `id`, `name`, `revision`, `card_count`, `non_empty_cards`, `dictionary_enabled`, `selected` (selected card ID), `modified_unix` (file mtime in UNIX seconds), `path`, `relative_path`. Sorted by `modified_unix` descending (ties fall back to directory enumeration order). Invalid/unreadable JSON files in `projects/` are skipped.

- **`get_script`** (read-only)
  - **Arguments**: `script_id` (**required**, string — **32 alphanumeric characters**; anything else fails at runtime with `Invalid script_id '...'` because schema only checks `type: string`).
  - **Returns**: `script` (script object), `script_id` (string). `script` keys: `schema`, `id`, `revision`, `name`, `selected`, `dictionary_enabled`, `generation` (all 35 fields), `cards`. Each card contains all `Card` fields (`id`, `text`, `voice_id`, `speaker_mode`, `model_id`, `voice_caption`, `style_caption`, `continuation`, `speed`, `silence`, `effects`, `filename`, `result`, `status`, `error`, `missing_voice_name`); a `result` includes `candidates` (array of candidate paths) and `timings` (array of `{stage, ms}`). Also `tag_issues`: array of `{ordinal, card_id, issues}` entries for cards whose `text` has malformed scoped tags (empty array when clean; warnings only).
  - **Notes**: Missing or corrupt files return `Script not found: <id>` (`isError: true`). `Project::normalize()` runs on load, so a card saved with `status` `"待機中"` or `"生成中"` is returned as `"中断（再生成できます）"`.

- **`create_script`**
  - **Arguments**: **all optional** (`{}` is valid).
    - `name` (string, 1–200 chars after trim; default `"Untitled script"`)
    - `cards` (array of 5.5 card inputs, 1–1,000 items; default one empty card)
    - `generation` (5.3 object merged onto `Generation` defaults)
    - `dictionary_enabled` (boolean, default `true`)
  - **Returns**: `ok` (`true`), `script` (saved script object), `script_id`, `path`, `relative_path`, `tag_issues` (warnings for malformed scoped tags; empty when clean).
  - **Notes**: Writes a **new** `projects/<script_id>.json` (never overwrites an existing script). Right after creation `revision` is **`0`** and `selected` is the first card's `id`.

- **`update_script`**
  - **Arguments**:
    - `script_id` (**required**, string, 32 alphanumeric characters)
    - `name` (optional, string, 1–200 chars after trim)
    - `cards` (optional, 5.5 array — **replaces the entire card list**)
    - `generation` (optional, merged **field-by-field** into the script's existing `generation`)
    - `dictionary_enabled` (optional, boolean)
    - `selected` (optional, string — card `id` to select)
  - **Returns**: `ok` (`true`), `script` (updated script object), `script_id`, `tag_issues` (warnings for malformed scoped tags; empty when clean).
  - **Notes and constraints**:
    - At least **one** field besides `script_id` is required.
    - **Passing `cards` discards all previous cards and their `result`s** and builds fresh cards from your array. To edit one card without losing others, first `get_script`, edit the array, and pass the full array. When passing both `cards` and `selected`, `selected` must match an `id` in the **new** `cards`.
    - Increments `revision` by 1 and saves. `steps` / `seed` cannot be reset to `null` via `generation` (see 5.3).

- **`delete_script`** (`destructiveHint: true`)
  - **Arguments**: `script_id` (**required**, string, 32 alphanumeric characters).
  - **Returns**: `ok` (`true`), `deleted_script_id` (string), `name` (name of deleted script).
  - **Notes**: Deletes `projects/<script_id>.json` (32-alphanumeric restriction prevents path traversal). Missing/unreadable script files return `isError: true`. No confirmation, cannot be undone. Previously rendered WAV files under `outputs/` are **not** deleted.

#### 6.7 Batch synthesis and bundle export (2 tools)

- **`synthesize_script`**
  - **Arguments**:
    - `script_id` (**required**, string, 32 alphanumeric characters)
    - `ordinals` (optional, array of integers ≥ 1, each within `1..number of cards` — **1-based card numbers** to render. Duplicates are removed and numbers are sorted ascending. Default: all cards with non-empty trimmed `text`)
    - `generation` (optional, 5.3 object — **one-off override for this run only**; never changes the script's saved `generation`)
    - `save_results` (optional, boolean — default `true`)
    - `auto_export` (optional, boolean — default `settings.json`'s `auto_export`)
    - `device` (optional, string — default `settings.json`'s `device`)
    - `codec_decoder` (optional, string, enum `original` / `w768-48k` / `w384-48k` — default `settings.json`'s `codec_decoder`)
    - `output_format` (optional, string, enum `"wav"` / `"mp3"` — **one-off override of the auto-export output format for this run only**; `config/settings.json` `output_format` is not modified. MP3 encoding uses `settings.json`'s `mp3_*` quality settings)
  - **Execution pipeline (exact behavior)**:
    1. **Up-front validation (if anything here fails, nothing is rendered and `isError: true` is returned)**:
       - Every target card has non-empty `text` (empty cards are filtered out only when `ordinals` is omitted; explicitly selecting an empty card via `ordinals` errors with `Card N has empty text.`).
       - Every target card's speaker source is valid: for `speaker_mode: "voice"` (default) the `voice_id` must match a **registered voice's `id`** in `voices/index.json` (unassigned or deleted voice IDs fail with `Card N: voice is not registered (voice_id=...). Assign a registered voice with update_script.`); for `speaker_mode: "none"` or `"voice_caption"` the card's `model_id` (or the default model when empty) must be a supported model, and `"voice_caption"` additionally needs a non-empty `voice_caption` on a voice-design-capable model (v5-MF is rejected). **A single failing card blocks the entire run before rendering starts.**
       - For `speaker_mode: "voice"`, the voice `model` is a valid model and the voice's reference audio file exists on disk.
       - `effects` values, `speed` (0.75–1.5), and `silence` (0–10) are within range.
       - `continuation: true` is not on card 1, and the previous card (`idx - 1`) either **already has a rendered audio file on disk** or **is itself in this run's target set** (`ordinals`).
    2. **Sequential rendering**: target cards render in ascending card-number order. Each card uses **its voice's `model`** (`voice.model`) — `generation` overrides apply to sampling settings, not the model.
       - Dictionary: `config/reading_dictionary.json` is applied to the card text when the script's `dictionary_enabled` is `true`.
       - Style: card `style_caption` (falling back to the voice's `style` when empty), plus any `effects` instruction suffix.
       - DSP: same order as 5.4. Raw WAVs go to `outputs/internal/<run_id>/<2-digit ordinal>.wav` (e.g. `01.wav`); processed WAVs are written alongside (or to the same path when no post-processing was needed).
       - **Failures mid-run do not abort remaining cards**: a card that fails during synthesis, DSP, or file writing is added to `failed` as `{ordinal, error}` and the run continues with the next target card.
    3. **Auto-export**: when `auto_export` is `true` (default from `settings.auto_export`), each successfully rendered card is written to `settings`'s export folder using the configured filename `pattern` (`$連番$` is the card's 3-digit zero-padded ordinal; name collisions get `_001`, etc.) in the effective format: `output_format` argument when given, otherwise `settings.output_format` (`wav` copies the processed WAV as-is; `mp3` encodes it to MP3 via FFmpeg `libmp3lame` using the `settings.json` `mp3_*` quality settings). If export (or sidecar TXT writing) fails, the card still appears in `generated` with `status: "生成完了・書き出し失敗"` and `export_error` set.
    4. **Saving back to the script (only when `save_results: true`)**:
       - Writes updated `result` (`path`, `raw_path`, `seed`, `record` = `run_id`, `exported`, `export_error`, `signature`), `status` and `error` for rendered/failed cards into `projects/<id>.json` (`revision` +1). **The script's saved `generation` is not modified** by a one-off `generation` override.
       - Failed cards get `status: "失敗"` (`"停止"` for cancel-type messages) and their `error` text. (Any previous `result` field on a failed card is left on the object, but `status` being `失敗` excludes it from `ready_bundle_items` bundles.)
       - **Downstream continuation invalidation on partial runs**: when only a subset of cards is re-rendered, any **unrendered `continuation: true` card after a re-rendered card** that still has a `result` has its **`result` cleared (`null`) and `status` reset to `未生成`** — so stale continuation audio is never bundled or reused. (Happens only when `save_results` is `true`.)
  - **Returns**: `ok` (bool — `true` iff `failed_count == 0`), `script_id`, `script_name`, `run_id`, `generated` (array of `{ordinal, card_id, status, path, raw_path, seed, device, exported, relative_path (optional), export_error (optional), tag_issues (array of English warnings for malformed scoped tags in that card's text)}`), `failed` (array of `{ordinal, error}`), `generated_count` (int), `failed_count` (int), `results_saved` (bool, equals `save_results`), `generation_overridden` (bool — `true` if a `generation` argument was supplied).
  - **Important caller notes**: partial failure still returns **`isError: false`** — always check `ok` or `failed_count`. Also, because a `result`'s `signature` is computed using the effective `generation` of the run, results produced with a one-off overridden `generation` (different from the script's saved `generation`) **will not match the script's default signature** in `export_bundle` or GUI bundles until re-rendered with matching settings (intentional protection against mixing inconsistent settings).

- **`export_bundle`**
  - **Arguments**:
    - `script_id` (**required**, string, 32 alphanumeric characters)
    - `format` (optional, string — enum `"wav"` / `"mp3"` / `"zip"`, default `"wav"`)
    - `gap_seconds` (optional, number — **0.0–10.0** silence inserted between lines. Default when omitted: **`settings.bundle_gap_seconds`** (initial `0.0`, same setting as the GUI's Settings field). Supported for `wav` and `mp3`; not supported for `zip`)
    - `out` (optional, string — destination path; `.wav`, `.mp3` or `.zip` appended if it has no extension. Default: `settings`'s export folder (default `outputs/exports`) with a unique name `bundle_<id8>_<YYYYMMDD>_<8hex>.wav`, `.mp3` or `.zip`)
    - MP3 quality overrides (all optional, used when `format` is `"mp3"`; defaults come from `settings.json` and are not modified): `mp3_mode` (`"vbr"`/`"cbr"`/`"abr"`), `mp3_bitrate_kbps` (integer 8–320), `mp3_vbr_quality` (integer 0–9), `mp3_sample_rate` (integer, `0` or one of the supported MP3 rates), `mp3_channels` (integer `1` or `2`), `mp3_bit_reservoir` (boolean), `mp3_joint_stereo` (boolean)
  - **Returns**: `ok` (`true`), `script_id`, `format` (`"wav"` / `"mp3"` / `"zip"`), `gap_seconds` (float — effective seconds), `duration_seconds` (float — **combined audio seconds for WAV and MP3; `0.0` for ZIP**), `path`, `relative_path` (when inside root), `size_bytes` (int), `item_count` (int — number of cards included), plus `mp3` (effective MP3 quality options object) **only when `format` is `"mp3"`**.
  - **Eligibility (`ready_bundle_items`)**: **every card with non-empty `text` in the script** must satisfy **all** of the following (there is no subset-selection argument on `export_bundle`):
    1. Its `voice_id` is still registered.
    2. `result` is present and the WAV file at `result.path` exists.
    3. `status` is not `失敗`, `待機中`, or `生成中`.
    4. **`signature` computed from the card's current inputs matches `result.signature`** (changing text, voice, Style Caption, speed, silence, `effects`, script `generation`, dictionary-applied text, etc., after rendering invalidates it).
    - If any non-empty card fails these checks, the call fails with `isError: true` and an English message such as `Line 1, 2 has no audio matching the current input. ...` (line numbers of the offending cards are listed in the message; exact English wording comes from the shared i18n entry). If the script has **no non-empty cards**, it also fails with `isError: true`.
  - **Formats**:
    - **`"wav"`**: One mono 24-bit WAV. Cards with different sample rates are linearly resampled to the first card's sample rate. Each card's own `silence` is already baked into its WAV; `gap_seconds` seconds of zeros are **additionally inserted between cards** (so the pause between line N and N+1 is `card N silence + gap_seconds`). Existing `out` files are overwritten.
    - **`"mp3"`**: Encodes the concatenated cards (with `gap_seconds` silence inserted between them, exactly like the WAV path) into **one MP3 file** via FFmpeg `libmp3lame`. Bitrate mode (`vbr` / `cbr` / `abr`), VBR quality (0–9), bitrate (kbps), sample rate (resampled when `mp3_sample_rate != 0`), channels (mono or stereo), bit reservoir and joint stereo follow `mp3_*` arguments / `settings.json` `mp3_*` values. `duration_seconds` is the exact concatenated source duration (matches decoded MP3 length). No `.txt` sidecar is written. `FFmpeg` with `libmp3lame` is required.
    - **`"zip"`**: Uncompressed (Stored) ZIP containing one WAV per card named with the filename `pattern` (duplicates get `_001`, `_002`, ... suffixes). When `settings.txt` is `true`, a matching UTF-8-with-BOM `.txt` containing the original card `text` is also included. Passing `gap_seconds > 0` with `"zip"` returns `isError: true` (`gap_seconds is only supported for WAV and MP3 bundles, not ZIP.` — individual files inside a ZIP are not altered).

#### 6.8 Reading dictionary (3 tools)

Stored in `config/reading_dictionary.json` (`{"word": "reading", ...}`), shared with the GUI's Dictionary tab.

- **`list_dictionary`** (read-only)
  - **Arguments**: none.
  - **Returns**: `entries` (object mapping word → reading; keys in sorted BTreeMap order), `count` (int).

- **`set_dictionary_entry`**
  - **Arguments**: `word` (**required**, string, schema 1–100 chars), `reading` (**required**, string, schema 1–200 chars).
  - **Returns**: `ok` (`true`), `word` (trimmed), `reading` (trimmed), `updated` (bool — `true` if an existing entry was overwritten, `false` if newly added), `count` (int — total entries after write).
  - **Notes**: Trims leading/trailing whitespace at execution time (schema `maxLength` is checked on the raw string first, so leading/trailing spaces count toward 100/200 during schema validation). Fails with `isError: true` if the trimmed value is empty, contains a newline, or exceeds the length limits.

- **`delete_dictionary_entry`** (`destructiveHint: true`)
  - **Arguments**: `word` (**required**, string, schema minLength 1).
  - **Returns**: `ok` (`true`), `word` (deleted key), `count` (int — entries remaining).
  - **Notes**: `word` is trimmed at runtime. **Deleting a key that is not registered fails with `Dictionary entry not found: <word>` (`isError: true`)** — missing keys are not treated as success.

#### 6.9 Settings (2 tools)

Stored in `config/settings.json`. Return values are the **`Settings` object itself** (30 fields, no `ok` wrapper — see 5.6).

- **`get_settings`** (read-only)
  - **Arguments**: none.
  - **Returns**: `Settings` object (30 fields) loaded from `config/settings.json` after validation/normalization.

- **`update_settings`**
  - **Arguments**: **at least one** of the following 23 fields (none → `Provide at least one setting to update.` with `isError: true`).

| Argument | Type | Schema / runtime constraint | Initial default |
|---|---|---|---|
| `device` | string | `auto` / `gpu` / `cpu` or device name (1–64 chars, ASCII alphanumeric plus `_ . : -`) | `auto` |
| `codec_decoder` | string | enum `"original"` / `"w768-48k"` / `"w384-48k"` | `original` |
| `theme` | string | enum `"light"` / `"dark"` / `"system"` | `light` |
| `language` | string | enum `"Japanese"` / `"English"` / `"ChineseSimp"` / `"ChineseTrad"` / `"French"` / `"Spanish"` | `Japanese` |
| `ui_scale` | number | 0.8–1.6 | `1.25` (existing file value is kept if present) |
| `bundle_gap_seconds` | number | 0.0–5.0 | `0.0` |
| `chunk_pause_seconds` | number | 0.0–2.0 (silence between long-text chunks; 0.0 direct join, 0.3 official) | `0.0` |
| `auto_export` | boolean | — | `true` |
| `custom_output` | boolean | — | `false` |
| `output_dir` | string | when `custom_output` is `true` (after this update), must be empty or an **absolute path** | `""` |
| `custom_pattern` | boolean | — | `false` |
| `pattern` | string | 1–300 chars after trimming | `$連番$_$話者名$_$日付$` |
| `txt` | boolean | — | `false` |
| `http_api_enabled` | boolean | whether GUI auto-starts HTTP API at launch | `false` |
| `http_api_port` | integer | 1024–65535 | `9880` |
| `output_format` | string | enum `"wav"` / `"mp3"` | `wav` |
| `mp3_mode` | string | enum `"vbr"` / `"cbr"` / `"abr"` | `vbr` |
| `mp3_bitrate_kbps` | integer | 8–320 (kbps; validated again against sample rate when encoding CBR/ABR) | `192` |
| `mp3_vbr_quality` | integer | 0–9 | `0` |
| `mp3_sample_rate` | integer | enum `0` / `48000` / `44100` / `32000` / `24000` / `22050` / `16000` / `12000` / `11025` / `8000` | `0` |
| `mp3_channels` | integer | enum `1` (mono) / `2` (stereo) | `1` |
| `mp3_bit_reservoir` | boolean | — | `true` |
| `mp3_joint_stereo` | boolean | — | `true` |

  - **Returns**: updated `Settings` object (30 fields).
  - **Notes and warnings**:
    - Unspecified fields keep their current values in `config/settings.json`.
    - Changing `language` does **not** change the running MCP process (it stays English) or an already-running GUI (the GUI picks it up on next launch — and may overwrite it earlier; see **7.3**).
    - Setting `http_api_enabled: true` does **not** start an HTTP server inside the MCP process (it only affects GUI launch. Use GUI's start button or `irodori-rust.exe serve` to run the HTTP API now).

### 7. How to use it (workflows, examples, coexistence with the GUI)

#### 7.1 Workflow A: prepare a voice and synthesize one line (quickstart)

1. **Check status and models**:
   - Call `get_status` (`{}`): check `ok: true`, `workspace_root` is the intended folder, and `engine` does not contain an `error` key.
   - Call `list_models`: check `fetched` for the model you want. If `false`, pre-download with `download_model` (e.g. `{"model": "pdd-4"}`) — synthesis also auto-downloads, but pre-downloading separates download errors from synthesis errors.
2. **Prepare a voice (three ways)**:
   - **Clone from a local audio or video file**: call `register_voice` with `{"name": "Speaker A", "audio_path": "<audio or video file>", "model": "pdd-4", "style_caption": "calm delivery"}` (no upper duration limit, minimum 0.2 s; MP4/MKV/MOV/WebM etc. extract the first audio track). Note `voice.id`.
   - **Design a voice from words**: call `design_voice` with `{"voice_caption": "bright energetic female voice", "model": "pdd-4", "candidates": 1, "generation": {"steps": 4}}`, then pass `candidates[0].relative_path` as `audio_path` to `register_voice`.
   - **Use an already registered voice**: pick its `name` or `id` from `list_voices`.
3. **Synthesize**:

```json
{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"synthesize","arguments":{"text":"おはようございます。今日はいい天気ですね。","model":"pdd-4","voice":"<voice id>","seed":42,"effects":{"volume":1.0},"out":"outputs/greeting.wav"}}}
```

Parse `result.content[0].text` to get `path` of the finished WAV. (When `model` is omitted here, the voice's own `model` is used.)

#### 7.2 Workflow B: multi-speaker dialogue into one WAV

1. **Register the speakers' voices** and note their `id`s. Each voice can have a different `model`, and `synthesize_script` synthesizes each card with its voice's model (mixing Q5_K and PDD-4 voices in one script is supported).
2. **Create the script** with `create_script`:

```json
{"jsonrpc":"2.0","id":20,"method":"tools/call","params":{"name":"create_script","arguments":{"name":"3-speaker dialogue test","dictionary_enabled":false,"cards":[{"text":"おはようございます！今朝は気持ちのいい朝ですね。","voice_id":"<voice A id>","silence":0.3,"effects":{"joy":0.3}},{"text":"おはよう。今日も穏やかに過ごせそうだね。","voice_id":"<voice B id>","silence":0.3}]}}}
```

Setting per-card `silence` (trailing silence) avoids lines running together.
3. **Render all cards** with `synthesize_script`:

```json
{"jsonrpc":"2.0","id":21,"method":"tools/call","params":{"name":"synthesize_script","arguments":{"script_id":"<script_id from step 2>","auto_export":false}}}
```

`auto_export: false` keeps individual WAVs in `outputs/internal/` without copying each line into `outputs/exports/` (omit it to follow `settings.auto_export`). Confirm `ok: true` and `failed_count: 0`; on partial failure, inspect `failed[].error` and re-run just failed numbers with `ordinals`.
4. **Combine into one WAV** with `export_bundle`:

```json
{"jsonrpc":"2.0","id":22,"method":"tools/call","params":{"name":"export_bundle","arguments":{"script_id":"<script_id>","format":"wav","gap_seconds":0.2,"out":"outputs/conversation.wav"}}}
```

Result `path` is the dialogue WAV. `gap_seconds` is **added on top of** each card's own `silence` (in the example above, pauses between lines are about `0.3 + 0.2 = 0.5` s).

**Minimal direct stdio client in Python (standard library only)**

```python
import json, subprocess

exe = r"<path-to-Irodori-Rust-GUI>\irodori-rust.exe"
p = subprocess.Popen([exe, "--mcp"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                     text=True, encoding="utf-8")

def rpc(req_id, method, params=None):
    msg = {"jsonrpc": "2.0", "id": req_id, "method": method}
    if params is not None:
        msg["params"] = params
    p.stdin.write(json.dumps(msg, ensure_ascii=False) + "\n")
    p.stdin.flush()
    while True:
        line = p.stdout.readline()
        if not line:
            raise RuntimeError("MCP server closed stdout")
        obj = json.loads(line)
        if obj.get("id") == req_id:
            return obj

rpc(1, "initialize", {"protocolVersion": "2025-06-18"})
p.stdin.write('{"jsonrpc":"2.0","method":"notifications/initialized"}\n')
p.stdin.flush()
tools = rpc(2, "tools/list")["result"]["tools"]
print("tools:", len(tools))

resp = rpc(3, "tools/call", {"name": "synthesize", "arguments": {
    "text": "これはテストです。", "model": "pdd-4", "out": "outputs/mcp_test.wav"
}})
res = resp["result"]
if res["isError"]:
    print("ERROR:", res["content"][0]["text"])
else:
    print("WAV:", json.loads(res["content"][0]["text"])["path"])

p.stdin.close()   # send EOF to stop the MCP server cleanly
p.wait(timeout=10)
```

Always call **`flush()`** after writing to `stdin` — otherwise Python buffers the pipe, the server never receives the line, and both sides block forever on `readline()`.

#### 7.3 File conflicts when running alongside the GUI (important)

The MCP server is a **separate process** that reads and writes workspace files directly on disk — it does **not** go through the running GUI's memory. Because of the GUI's autosave, the following happen (exact behavior from the GUI code):

| File touched | What happens if the GUI is open | Safe usage |
|---|---|---|
| `config/settings.json` (`update_settings`) | **Changes can be silently overwritten by the GUI.** The GUI holds `self.settings` in memory and writes the whole struct to `settings.json` when you change device, press Save settings, **or when script autosave runs** (`autosave_project` updates `last_project` and calls `persist_settings()`). The GUI never re-reads `settings.json` from disk while running. | **Close the GUI before calling `update_settings`**, then start the GUI to pick up the saved settings. |
| `projects/<id>.json` (`create_script`, `update_script`, `delete_script`, `synthesize_script`) | ① If you update/delete **the same script ID currently open in the GUI**, the GUI keeps its in-memory copy (screen does not refresh), and the next GUI edit triggers **`autosave_project` which overwrites the entire file on disk**, erasing MCP's text/result changes. ② **The GUI has no UI to browse/open saved scripts** (it only restores `last_project` from `settings.json` at startup), and **no MCP tool can change `last_project`** (`create_script` does not touch it). So a newly created script cannot be opened in the GUI through standard UI alone. | **Prefer doing MCP work with the GUI closed.** To open a newly created script in the GUI: close the GUI, write its `script_id` into `last_project` in `config/settings.json`, then launch the GUI. To update a script already referenced by `last_project`, restart the GUI after MCP finishes. |
| `voices/index.json` (and `voices/<id>/`) (`register_voice`, `update_voice`, `replace_voice_audio`, `delete_voice`) | The GUI loads the voice list into memory at startup. Voice changes made by MCP **do not appear in an already-running GUI**. Worse, if you then register/edit/delete any voice **in the GUI**, the GUI saves its stale in-memory list over `voices/index.json`, **erasing MCP's changes**. | Make voice changes with the GUI closed, or **restart the GUI** after MCP finishes and before doing voice operations in the GUI. |
| `config/reading_dictionary.json` (`set_dictionary_entry`, `delete_dictionary_entry`) | Same pattern: GUI loads the dictionary at startup. MCP changes won't appear in an open GUI, and editing entries in the GUI overwrites `reading_dictionary.json` with the GUI's in-memory map. | Apply dictionary changes with the GUI closed (or restart the GUI afterwards and avoid editing entries in the stale GUI before that). |
| `models/` (`download_model`, `delete_model`) | Model download/delete touches model files. Windows file locks can block deleting a model currently loaded by the GUI (or MCP). Two processes downloading the same model simultaneously would write to the same `.partial` file and corrupt it. | Run model downloads/deletes when the GUI is not loading/downloading the same model (especially close the GUI before `delete_model`). |

**Recommended rule of thumb**: use **either** the GUI **or** an MCP agent on the workspace at a time (close the GUI for unattended agent workflows — reading WAVs and synthesizing via MCP needs no GUI open). If you keep the GUI open, never edit the open script ID or change settings/voices via MCP without restarting the GUI before touching those items in the GUI.

#### 7.4 Other limits and operational notes

- **VRAM is not shared between GUI and MCP**: an MCP server loads its own `speech.dll` instance and keeps its own model in memory. Running synthesis in MCP while the GUI has a model loaded **loads a second model on the GPU and doubles model VRAM usage** (can cause OOM or load failures). Call `unload_model` or close the MCP client when idle.
- **Automatic model downloads**: `synthesize`, `synthesize_script` and `design_voice` download missing models automatically. Downloads have **no MCP progress notifications** — the response simply arrives after download + synthesis completes. Avoid blind retry loops that re-trigger multi-GB downloads on network or disk failures.
- **Difference from the HTTP API**: the local HTTP API (`serve` or GUI) does not apply card `effects` or the reading dictionary; **MCP `synthesize` supports `effects` and optional `apply_dictionary`**.
- **Disk usage / leftover files**: `synthesize` and `synthesize_script` leave intermediate files in `outputs/internal/<run_id>/` (raw WAVs, `_fx.wav` files, pitch/speed intermediates; `mcp.rs` does not clean them up — same as GUI). Old reference files replaced by `replace_voice_audio` and folders under `voices/<id>/` left by `delete_voice` also remain. Clean them manually if desired.
- **Path scope and security**: `script_id` (in `get_script`, `update_script`, `delete_script`, etc.) is restricted to **32 alphanumeric characters**, preventing directory traversal on script files. By contrast, **`audio_path`, `reference_audio`, `continuation_wav`, `out` accept any absolute or relative path** — an agent can read any local audio file readable by its Windows user and **overwrite any writable file path passed as `out`** (especially when specifying `out` for `synthesize` or `export_bundle`, which overwrite existing files). Configure `IRODORI_ROOT` and client permissions accordingly.
- **Process lifetime**: MCP handles requests on a single thread (`speech.dll` uses its own internal GPU/backend threads). If you leave the MCP process running with a model loaded, it keeps holding VRAM until `unload_model` is called or stdin closes.

- **Training is GUI-only**: dataset building and Speaker Inversion training (`Train` tab) have no MCP tool and no CLI/HTTP command.

#### 7.5 MCP troubleshooting

| Symptom | Likely cause (from implementation) | Fix |
|---|---|---|
| Request sent, nothing ever comes back | ① **Missing `id`** (treated as a notification; `tools/call` is not executed and returns nothing). ② No trailing `\n` or JSON split across lines. ③ Client did not `flush()` its pipe. ④ Previous long request (model download / batch synthesis) is still running (serial processing). | Always include `id`, send one JSON per line with `\n` and `flush()`, use long timeouts for downloads/synthesis. |
| `Parse error` with `id: null` on startup, or client cannot connect | Client sent `Content-Length:` headers (header framing) while server expects newline-delimited JSON — header lines are invalid JSON and get `-32700` errors. | Use a newline-delimited JSON client/bridge (or the Python example in 7.2). |
| `Unknown tool: ...` (JSON-RPC `-32602`) | Typo in tool name | Fetch `tools/list` and use one of the 25 exact names. |
| `isError: true` with `Missing required argument:` / `Unknown argument:` / `Unknown property:` | Missing required field or extra key (nested `generation` / `effects` / `cards[]` also reject unknown keys) | Fix keys as indicated in the message path; check `inputSchema` from `tools/list`. |
| `Argument \`generation.steps\` must be of type integer` when sending `null` | `null` passed to `generation` field | Omit that key instead of passing `null`. |
| `Voice not found` / `is ambiguous` / `Card N: voice is not registered` | Wrong voice name, duplicate voice names, stale `voice_id` in a card after `delete_voice`, or no voice assigned | Run `list_voices` and pass the 32-character voice `id` into `voice` / card `voice_id` (and update cards via `update_script`). |
| `synthesize_script` returns `isError: true` and renders nothing | **Pre-check failed** (one target card has unregistered voice ID, missing reference audio, explicit `ordinals` pointing to an empty card, card 1 `continuation`, or `continuation` whose previous card is neither rendered nor included in this run) | Fix `voice_id` with `update_script`, adjust `ordinals`, or render the previous card first; read the card number in the error message. |
| `synthesize_script` returns `isError: false` but `ok: false` / `failed_count > 0` | Run started, but some cards failed during synthesis, DSP (FFmpeg/rubberband) or file write | Inspect `failed[].error`. Check FFmpeg availability, token limit (split text), or `duration_scale` too small (predicted length < 0.5 s). Re-run failed cards with `ordinals`. |
| `export_bundle` fails with `Line ... has no audio matching the current input` | Card edited after rendering, rendered with a one-off `generation` override that differs from the script's saved `generation`, missing/failed card, or old unsigned result | Re-render all cards with the script's current default `generation` (call `synthesize_script` without `generation` and `ordinals`). |
| Synthesis is slow, or an unexpected model starts downloading | Default model is Q5_K (40 steps); `design_voice` `model` omitted; voice's `model` is an undownloaded model | Specify `pdd-4` (4 steps) or `pdd-2` (2 steps) where appropriate; check each voice's `model` in `list_voices`; pre-download with `download_model`. |
| `speech.dll` load failure (`get_status.engine.error` or `list_devices` `isError`) | Wrong workspace root, `runtime/speech/` not alongside layout, or exe copied alone without `runtime` | Point client `command` to the real `irodori-rust.exe` that has `runtime/speech` in its folder, or set `IRODORI_ROOT` and `IRODORI_SPEECH_DIR` in `env`. |
| `update_settings` changes revert | GUI was open and autosaved its in-memory settings over `settings.json` | Close GUI before `update_settings` (see 7.3). |

## Project layout

```text
Irodori-Rust-GUI/
├── Cargo.toml
├── src/
│   ├── main.rs      # Entry point (GUI / CLI / serve / play)
│   ├── app.rs       # egui UI (script, voices, train, models, dictionary, settings, history, bundles)
│   ├── i18n.rs      # Six-language UI strings, language state and helpers
│   ├── i18n/        # Translation tables (ui.rs, models.rs, backend.rs)
│   ├── mcp.rs       # Built-in stdio MCP server for agent control (25 tools)
│   ├── features.rs  # Undo/Redo state, input documents, signatures, bundle WAV/ZIP
│   ├── server.rs    # Local HTTP API and phrase-level streaming
│   ├── engine.rs    # speech.cpp engine, voice compilation (speech.exe voice) and background jobs
│   ├── speech.rs    # speech.dll C ABI bindings
│   ├── models.rs    # Model catalog (9 models incl. F16), download, SHA-256
│   ├── store.rs     # Settings, voices, projects, reading dictionary, normalize_text, splitting, export
│   ├── longtext.rs  # Model-limit check + quality-first chunk synthesis, anchor voice & join
│   ├── train.rs     # Speaker Inversion dataset pipeline and training orchestrator
│   └── audio.rs     # WAV I/O, FFmpeg, WASAPI playback
├── trainer/         # Standalone trainer crate (irodori-trainer.exe source; candle 0.11 + safetensors)
├── md/              # Usage guides (USAGE.md / USAGE.ja.md), images, changelog, release notes
├── runtime/speech/  # speech.cpp v0.19.0 binaries (MIT, Vulkan/CPU)
├── runtime/speech-cuda/  # speech.cpp v0.19.0 binaries (MIT, CUDA; needs CUDA 13 runtime DLLs)
├── assets/fonts/    # Zen Maru Gothic (SIL OFL 1.1)
├── licenses/        # License notices
├── models/          # GGUF models (created at runtime, gitignored)
├── training/        # Training datasets (dataset.json, clips/, latents/) and .speaker.safetensors (gitignored)
├── voices/          # Registered voices (index.json, reference audio, avatars)
├── projects/        # Script JSON
├── config/          # settings.json / reading_dictionary.json
└── outputs/         # internal/ (raw audio), exports/ (exported files)
```

Data is stored in `voices/index.json`, `projects/*.json`, `config/reading_dictionary.json`, and `config/settings.json`.

## Verified (Windows 11 / RTX 5060 Ti 16GB / driver 621.47)

- `cargo test` / `cargo test --release`: **74 passed / 0 failed** on current `main` (61 passed at the `v1.0.4` tag) — v1.0.5 adds 4 tests (`slugify_handles_japanese_and_symbols`, `parse_asr_json_line_extracts_file_and_text`, `dataset_save_and_load_roundtrip`, `find_enhance_speech_exe_uses_active_runtime`); v1.0.4 adds tests for `build_options` linear-schedule/conditional-CFG emission, official `normalize_text` rules, quote/decimal/delivery-tag/scope-aware `split_for_model_limits`, `Generation` legacy deserialization and validation, `should_auto_split`, chunk seed progression, clean anchor extraction, chunk waveform join/pause, custom `.gguf` `ResolvedModel`, `trim_wav_to_seconds` / 10 ms fade trim / preview WAV building, multi-file path dedup, and 6-language i18n checks; plus the earlier coverage of model-limit-only long-text splitting (no split within limits, minimal token/duration splits) and sequential join waveform gap checks, official caption/tag example completeness and per-language non-mixing checks, vocal-extraction plan/window/pinned asset hash tests, model status local polling refresh (fetched/partial updates), reference clone extension coverage (audio + video formats), MP3 options validation and CBR/ABR bitrate rules, MP3 FFmpeg argument construction by mode/channels, MP3 tool-schema and settings validation, HTTP `parse_request` MP3 accept/reject rules, plus dictionary tag protection, lossless long-text splitting, filename sanitization, input document roundtrip/unknown voices, undo snapshot/outcome restore, bundle WAV concat values and ZIP entries (WAV + TXT), generation signature mismatch rejection, phrase segmentation, API request validation, voice effects DSP (volume, intonation envelope, pause adjustment), six-language tables (placeholder parity) and language switching, MCP protocol/tool-schema validation, workspace tools and voice lifecycle, model alias case handling, `.wav` extension auto-append and `gap_seconds` silence insertion in bundles, shared model alias mapping, `bundle_gap_seconds` settings validation, and F16 full-size model availability / non-remapping to Q8_0 (incl. HTTP API `parse_request` F16 aliases), scoped-tag validation and tag wrapping/official-style-example helpers, MCP `tag_issues` warnings in the script tools, official scoped-tag/tag-dictionary/autocomplete helper tests, and checks that MCP style/tag guidance uses the official examples and tag list; subsequent commits on `main` add tests for the 3000-frame reference fitting (`fit_reference_wavs_for_codec`, speech-segment selection, silence compaction, `parse_speech_ref_max_seconds`) and the Mel-Band-RoFormer vocal-extraction DSP (Hann window, reflect padding, stereo-to-mono, BGM bleed suppression, 55 Hz high-pass)
- Real synthesis (Vulkan1 / RTX 5060 Ti): standard v5 Q5_K (40 steps), reference-audio clone, continuation, PDD-4 Q8_0 (4 steps, Voice caption + Style caption)
- **F16 full-size models verified (all 4 families, Vulkan1 / RTX 5060 Ti)**:
  - All 4 F16 GGUFs downloaded via the app's `pull` with SHA-256 verification and stored under `models/` (`irodori-tts-v5:f16` 2,747,820,800 B, `v5-mf:f16` 2,727,357,792 B, `pdd4:f16` 2,849,323,584 B, `pdd2:f16` 2,849,159,488 B).
  - Actual CLI `synth` with each F16 model succeeded (48 kHz / 24-bit mono WAV; measured durations / peaks: v5 F16 4.96 s / peak 0.983, v5-MF F16 3.76 s / 0.628, PDD-4 F16 3.96 s / 0.691, PDD-2 F16 3.24 s / 0.809).
  - MCP `list_models` returns all 9 models (`models_total: 9`, 4 F16 `fetched: true`); MCP `synthesize` succeeded with alias `"f16"` (→ `irodori-tts-v5:f16`) and mixed-case ID `"IRODORI-TTS-V5-PDD2:F16"` (→ `irodori-tts-v5-pdd2:f16`).
  - HTTP API: `GET /v1/models` returns 9 models (4 F16 `fetched: true`); `POST /v1/irodori/synthesize` with `"model": "f16"` returned HTTP 200 `audio/wav` (599,084 bytes).
- Voice effects verification (PDD-4 Q8_0): processed output measured 5.68 s → 4.60 s, peak 0.999 → 0.701
- HTTP API (`serve --port 9898`): all GET endpoints and validation errors; `/v1/irodori/synthesize` with reference audio (WAV 200); `/v1/audio/speech` (PDD-4, `voice_caption`, PCM 224,640 bytes = 1.56 s @ 48 kHz 24-bit); streaming WAV with 3 phrases (`X-TTS-Segments: 3`, chunked, RIFF/WAVE, `0xFFFFFFFF` sizes, 789,120 bytes PCM = 5.48 s, non-zero samples confirmed)
- Preview playback: `play outputs\test_hello.wav` through WASAPI (16-bit stereo) confirmed
- GUI (automated mouse navigation): Editor checked in all 6 languages; French tabs (Editor, Voices, Models, Dictionary, Credits, Settings) checked; live switch from Japanese to Simplified Chinese persisted to `config/settings.json`; not every control or synthesis path was exercised through the GUI
- MCP server (`irodori-rust.exe --mcp`, stdio JSON-RPC): initialize/tools/list (25 tools); get_status/list_devices/list_models/list_voices; synthesize (PDD-4, 4.28 s WAV, 616,364 bytes); design_voice (one 7.04 s candidate); register_voice; create_script → synthesize_script (2 cards including continuation, 0 failed) → export_bundle (WAV, 685,484 bytes) → delete_script/delete_voice; test artifacts cleaned up
- MP3 output & quality verification (PDD-4 Q8_0, Vulkan1 / RTX 5060 Ti, FFmpeg 7.1-full `libmp3lame`):
  - CLI `synth`: VBR (`--mp3-mode vbr --mp3-vbr-quality 2`) gave `codec=mp3`, 48000 Hz, mono, decoded 3.88 s, peak 0.999; CBR (`--mp3-mode cbr --mp3-bitrate 192 --mp3-sample-rate 44100 --mp3-channels 2 --format mp3`) gave `codec=mp3`, **44100 Hz, 2 ch, exact 192,000 bps**, decoded 3.08 s, peak 0.905; ABR (`--mp3-mode abr --mp3-bitrate 160`) gave `codec=mp3` (ABR), decoded 2.40 s, peak 0.897. Invalid CBR (`--mp3-bitrate 150`) exited with code `1` (`CBR bitrate 150 kbps is not valid at 48000 Hz. Allowed kbps values: ...`) with no MP3 file created. WAV `--out` remained 24-bit PCM `RIFF/WAVE`.
  - HTTP API: `POST /v1/irodori/synthesize` with `response_format: "mp3"`, `mp3_mode: "cbr"`, `mp3_bitrate_kbps: 128`, `mp3_sample_rate: 44100`, `mp3_channels: 2` returned HTTP 200, `Content-Type: audio/mpeg`, `X-Sample-Rate: 44100`, MP3 stream 44100 Hz / 2 ch / exact 128,000 bps / peak 0.881. Default WAV remained `audio/wav` RIFF. `mp3` + `stream=true` and `mp3_vbr_quality: 10` returned HTTP 400.
  - MCP: `get_settings` returned 28 keys; `update_settings` saved MP3 fields and rejected invalid `mp3_bitrate_kbps` / `mp3_sample_rate`; `synthesize` with `format: "mp3"` and extensionless `out` appended `.mp3` and returned `format: "mp3"` (`duration_seconds` 3.08 = decoded 3.08 s); `.mp3` `out` without `format` produced exact CBR 160,000 bps; `synthesize_script` with `output_format: "mp3"` auto-exported both cards as `.mp3` without changing saved `settings.json`; `export_bundle` with `format: "mp3"` and `gap_seconds: 0.3` produced an 11.54 s MP3 (`duration_seconds` 11.54 = decoded 11.54 s). GUI Settings capture showed `Output format: MP3` and the MP3 quality panel (top bar `v1.0.0`). Test files removed and settings byte-identically restored.
- MCP follow-up verification: engine/storage errors return English (`Reference audio must be 1–120 seconds.`); case-insensitive model ids (`IRODORI-TTS-V5:Q5_K`, `PDD_4`) resolve; `.wav` appended to extensionless `out`; `synthesize_script` one-off `generation` override runs without altering saved script defaults; `export_bundle` with `gap_seconds: 0.4` on the 9-line / 3-speaker conversation produced a 56.28 s WAV (8,104,364 bytes, 53.08 s + 8 × 0.4 s)
- **v1.0.4 verification (real CUDA0 smoke tests, RTX 5060 Ti, `Irodori-TTS-1.3B-v5-F16.gguf`)** — the full table is in [v1.0.4 Release Notes](md/release-notes-v1.0.4.md):
  - `--checkpoint` + CFG + `--max-seconds 15` + `--no-split-long-text`: 4.68 s, RMS 0.15634, peak 0.94831, clip 0, `[timings] model_load=982.9ms, synthesize=8706.4ms, total=9700.8ms, post_process=1.9ms`.
  - `--max-ref-seconds 5` + `--ref-normalize-db none`: 4.48 s, RMS 0.16810, peak 0.91202, clip 0, `model_load=994.0ms, reference_prepare=3377.1ms, synthesize=4020.5ms, total=8410.2ms, post_process=2.1ms`.
  - Long text with quotes + `--voice-caption` + `--chunk-pause 0.3` (joined): 54.86 s, RMS 0.12901, peak 0.83257, clip 0; `chunk_01=12873.8ms, anchor_voice=6983.7ms, chunk_02=4278.0ms, join_chunks=1.1ms, total=24151.0ms, post_process=11.3ms` (`anchor_clean.wav` 12.00 s, `chunk_001.wav` 47.52 s, `chunk_002.wav` 7.04 s).
  - Official executable at repository root: `irodori-rust 1.0.4`; the 20,846,080-byte build measured at `0308e36` had SHA-256 `a8a4cdd21075aedd76499d8040441111f6ecedcb9489fde82349c4553d44e628`. The current `main` (after commits `fb85ae9`, "Remove 120-second upper limit on reference audio…", and `1c4d9e2`, "Fix speech.cpp 3000-frame reference overflow and upgrade vocal extraction to Mel-Band-RoFormer CUDA") ships a 20,914,688-byte executable with SHA-256 `722df54c604fd81d7a2c08b8fb47ba02a859c4b383f827bcd8d06089196072c3`.
- Video-to-clone verification (MP4 / MKV / silent MP4 generated with FFmpeg; source audio is real TTS speech; PDD-4 Q8_0, Vulkan1 / RTX 5060 Ti, FFmpeg 7.1-full):
  - MCP `register_voice` with `sample.mp4` (H.264 + AAC): stored `voices/<id>/*.wav` as **48 kHz mono 24-bit PCM**, 6.123 s, peak 0.78 (881,708 B). `synthesize` using that registered voice succeeded (`voice` cloned from MP4; output WAV 2.92 s, peak 0.986). `sample.mkv` registration also succeeded (6.144 s, peak 0.78), and `sample.mp3` audio clone kept working unchanged (6.12 s).
  - Audio-less `silent.mp4` registration failed with `isError: true` (`No audio track found in ... Choose an audio file or a video with an audio track.`), leaving `voices/index.json` unchanged and no partial or empty leftover folder.
  - `replace_voice_audio` with `sample.mkv` succeeded (6.144 s WAV). Direct clone synthesis with `reference_audio` = `sample.mp4` on MCP succeeded (3.12 s, peak 0.922), CLI `--ref-wav sample.mp4` exited `0` (WAV 3.28 s, peak 0.87), and HTTP `POST /v1/irodori/synthesize` with `reference_audio` = `sample.mkv` returned HTTP 200 `audio/wav` (4.04 s, peak 0.816).
  - Real GUI test (isolated temporary `IRODORI_ROOT` so user data is untouched): pasting an `.mp4` path and name into **Clone from local audio or video** and clicking **Register with this audio** added `GUI動画クローン` to `voices/index.json` (3 → 4 voices) with a 48 kHz mono 24-bit 6.123 s reference WAV. All test processes, junctions and temporary files were cleaned up and original `settings.json` / `voices/index.json` byte-identically restored.

- Vocal-only extraction circuit (dedicated subprocess, removes music/BGM before cloning) — measured with a 64.0 s video with loud background music (AAC 44.1 kHz stereo), model `irodori-tts-v5:q5_k`, seed 12345, `reazonspeech-v2` for ASR check:
  - Background noise during non-speech gaps in the synthesized line (measured with `silero-vad` non-speech regions): without vocal extraction the gaps measured **-22.4 dBFS RMS** (music/noise playing through the pauses), while with the vocal-extraction circuit they dropped to **-53.8 dBFS RMS** (**-31.4 dB** reduction; a clean BGM-free reference gave -62.6 dBFS). ASR of the synthesized lines matched the target sentences (`t1` and `t2` both recognized cleanly).
  - Output vocal reference WAV format: **48,000 Hz, mono, 24-bit PCM (`pcm_s24le`), 63.994 s** (9,215,268 B); its ASR transcription retained the full spoken self-introduction content. No gate/expander was applied.
  - Timing and paths: vocal-extraction subprocess alone took **31.55 s** for the 64 s clip (assets already downloaded); an uncached 10 s video MP4 through `CLI synth --ref-wav` (vocal extraction + TTS synthesis) finished in **18.2 s** (exit 0). The first-ever `CLI synth --ref-wav <video>` (including automatic NuGet runtime + ~316 MB model download with SHA-256 verification) succeeded in **76.8 s**, and subsequent cached-reference synthesis took **11.1 s**.
  - MCP verification (`tools/list` still **25 tools**, `extract_voice` added as optional property on `register_voice`, `replace_voice_audio`, `synthesize`): `register_voice` with the video and `extract_voice` omitted defaulted to vocal separation (`isError: false`, **26.8 s**, stored WAV 48 kHz / mono / 24-bit / 63.994 s; synthesis with that voice succeeded, non-speech RMS -46.0 dBFS). `replace_voice_audio` with the video and `extract_voice` omitted also succeeded (**26.7 s**, `duration_seconds` 63.994). Direct `synthesize` with `reference_audio` = video on `pdd-4` and `extract_voice` omitted succeeded (cached path, **2.7 s**, non-speech RMS -49.9 dBFS). Passing a WAV without `extract_voice` kept the simple non-separation path (0.06 s, non-regression confirmed). All temporary test voices, folders and junctions were removed and original `voices/index.json` / `settings.json` / `projects` restored byte-identically.

- **Reference fitting and Mel-Band-RoFormer CUDA vocal extraction verification (after `fb85ae9` / `1c4d9e2`)**:
  - Phase 1 (`speech.exe voice` + 3 WAVs totaling **118.5 s**): **exit 0**, output `voice_test.gguf` **379,936 bytes** (no `out_of_range`).
  - Phase 2 (RTX 5060 Ti, CUDA GPU; real voice 8 s with 3 s stereo BGM before/after = 14.00 s total; 75% overlap, 8 chunks): **5.23 s** wall time (`vocal-device:CUDA GPU`, `chunk0: 916 ms`); intro BGM suppression **117.5 dB** (0.1084 → 0.000000), outro **60.7 dB** (0.000099); correlation with the clean original **0.9949**, SDR **19.9 dB**, RMS 0.0249 → 0.0247, peak **0.1902**, clip **0**, `finite: True`.

- **v1.0.5 verification** — the full table is in [v1.0.5 Release Notes](md/release-notes-v1.0.5.md) (RTX 5060 Ti):
  - `cargo test --quiet`: **74 passed / 0 failed**; `cargo build --release` succeeded; the repository-root `irodori-rust.exe` reports `irodori-rust 1.0.5` (21361664 bytes, SHA-256 `07a645eaf97962245d53f1eba09c543dc0480f79c24fbabe1b8c09c7b7763ab4`).
  - `RE-USE` (5.68 s @ 48 kHz, `--chunk-size-in-seconds 30`): scalar Conv2D `CUDA0` 4.080 s (RTFx 1.39) → chunked FP32 `im2col` + cuBLAS TF32 `CONV_2D` `CUDA0` **1.497 s (RTFx 3.79)**; `Vulkan1` 2.031 s (RTFx 2.80); `CUDA0` vs `Vulkan1` waveform `corr = 0.99999975`, `rel_rms_diff = 7.11e-04`.
  - `ReazonSpeech v2` ASR on `CUDA0`: `exit = 0` (RTFx 30.8 idle); `runtime/speech-cuda/` rebuilt with `GGML_OP_MAMBA1` and `GGML_CUDA_FA=ON` (1,016 FlashAttention kernel symbols).
  - `irodori-trainer.exe` (local build at the repository root, not tracked by git): 66,545,152 bytes, SHA-256 `a725f2ad6f6f1767028d09404385fd33ecacf3b19aeae455fec64a6b4a57ad6b`.

## Limitations

- HTTP `response_format` supports `wav`, `pcm` and non-streaming `mp3` (no flac/ogg output; `mp3` cannot be combined with `stream: true`). All MP3 output (GUI auto-export, Save combined MP3, CLI, HTTP, MCP) requires FFmpeg with `libmp3lame`
- No WebSocket streaming (HTTP chunked only)
- Continuous playlist playback and a "Save As" audio dialog are not implemented (auto-export and bundles are available)
- Results generated by older builds (no signature) are excluded from bundles; regenerate them
- CLI help and CLI-only messages are Japanese only (the GUI supports 6 UI languages)
- Chinese UI depends on Windows CJK fonts (Microsoft YaHei / Microsoft JhengHei); if they are unavailable, the app falls back to Zen Maru Gothic and some Chinese glyphs may not render
- The built-in MCP server uses stdio transport only (newline-delimited JSON-RPC) and handles tool calls sequentially
- Vocal separation (removing music/BGM from clone references) requires FFmpeg and, on first use, downloads the Mel-Band-RoFormer vocals model (`melband_roformer_vocals_fp16_fused.onnx`, 494,813,618 bytes ≈ 472 MB, MIT) and ONNX Runtime GPU 1.32.0 (CUDA provider + CPU fallback) into `models/vocal-extract/` (SHA-256 verified); separation runs automatically on the CUDA Execution Provider when available and on CPU otherwise (no input duration cap since v1.0.4; the subprocess timeout is 30 minutes)
- Remaining engine-side differences require `speech.cpp` v0.19.0 extensions or the official PyTorch runtime (all Rust-side gaps are closed; see [v1.0.4 Release Notes](md/release-notes-v1.0.4.md) §10): dynamic PEFT LoRA adapter loading (`--lora-adapter`), the official 24 kHz LFM Fast Decoder swap for standard v5 / v5-MF, a 24-step piecewise `t_schedule_mode = "nonuniform"` grid, standalone Duration Predictor query, zero-roundtrip raw latent tensor I/O, Unigram rare-token splitting, GPU batched inference, and SilentCipher audio watermarking. Static merged LoRA models converted to `.gguf` can be loaded via `--checkpoint` / `Local .gguf…`
- Speaker Inversion training and dataset building are available only in the GUI `Train` tab; there is no CLI, HTTP API or MCP tool for them. Training requires `irodori-trainer.exe` built from `trainer/` (not included in the repository) and the Silero VAD / ReazonSpeech v2 / (when RE-USE is enabled) RE-USE GGUFs under `models/`
- The trainer optimizes only the speaker embedding (`speaker_embedding`, shape `[tokens, speaker_dim]`); the base model weights are not modified. Resuming from an initial `.speaker.safetensors` requires the same `tokens` value
- Starting training unloads the loaded TTS model from memory to free GPU VRAM

## Credits & License

- **This project: MIT License** ([LICENSE](LICENSE))
- Inference engine: **nyosegawa / speech.cpp v0.19.0** (MIT, GGML / Vulkan / CUDA / CPU)
- Models: **Aratako / Irodori-TTS-v5-Small, v5-Small-MF** (MIT), **DeNA / Irodori-TTS-v5-Small-PDD-4step, PDD-2step** (MIT), GGUF conversion by **sakasegawa** (MIT)
- Font: **Zen Maru Gothic** (SIL Open Font License 1.1); Chinese UI and icons use Windows system fonts (Microsoft YaHei / Microsoft JhengHei / Segoe UI Symbol) loaded at runtime (not bundled)
- Audio processing: **FFmpeg** (LGPL build used from the system)
- Tag suggestions: **Aratako / Irodori-TTS** `docs/tags.csv` (MIT)
- Vocal separation: **Mel-Band-RoFormer vocals ONNX model** (Kim Vocal 2, `nyatori/mel-band-roformer-vocals-onnx`, FP16 fused-Attention conversion of `smank/mel-band-roformer-vocals-onnx` / `KimberleyJSN/melbandroformer`, MIT) running on **ONNX Runtime GPU 1.32.0** (`Microsoft.ML.OnnxRuntime.Gpu.Windows`, MIT; CUDA Execution Provider with automatic CPU fallback), downloaded separately at first use
- Speaker Inversion trainer (`trainer/` → `irodori-trainer.exe`): **candle-core / candle-nn 0.11** (MIT OR Apache-2.0) and **safetensors 0.5** (Apache-2.0, Hugging Face); optional dataset-prep models via `speech.exe`: **Silero VAD** (MIT), **ReazonSpeech NeMo v2** (Apache-2.0), **NVIDIA NemotronLabs RE-USE** (CC-BY-4.0 / NVIDIA Open Model License)

See `licenses/THIRD-PARTY-NOTICES.md` for details.

## Notes

- Do not clone or impersonate any person's voice without their explicit consent; do not generate deceptive speech or misinformation.
- Use of generated audio is the user's responsibility and must comply with applicable terms and laws.
