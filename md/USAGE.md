# Irodori-Rust-GUI User Guide (English)

[日本語版](USAGE.ja.md) ｜ [README (English)](../README.md) ｜ [README (日本語)](../ja/README.md)

This manual covers every feature, setting, data format, HTTP API endpoint, CLI command, and troubleshooting step of Irodori-Rust-GUI v1.0.5.

---

## 1. Overview

Irodori-Rust-GUI is a native Windows desktop app for running **Irodori-TTS v5** speech synthesis models locally.

- **UI**: Rust + egui (6 UI languages: Japanese / English / Simplified Chinese / Traditional Chinese / French / Spanish; Zen Maru Gothic font bundled, Windows CJK fonts used for Chinese)
- **Inference engine**: speech.cpp v0.19.0 (GGML / Vulkan / CUDA / CPU, MIT License). On NVIDIA GPUs with the CUDA 13 runtime DLLs, `runtime/speech-cuda/` (`CUDA0`, `GGML_CUDA_CUBLAS_COMPUTE_TYPE=bf16`, FlashAttention enabled on CUDA) is selected automatically; otherwise `runtime/speech/` (Vulkan/CPU) is used.
- **Bundled**: `runtime/speech/` (Vulkan/CPU) and `runtime/speech-cuda/` (CUDA) — each with `speech.dll`, `speech.exe`, `ggml*.dll` — fonts, `assets/tags.csv` (official tag list for autocomplete), license notices. On an NVIDIA GPU the app selects `runtime/speech-cuda/` (`CUDA0`, `GGML_CUDA_CUBLAS_COMPUTE_TYPE=bf16`, CUDA FlashAttention enabled) when CUDA 13 runtime DLLs are found via `CUDA_PATH` or `%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v*\bin\x64` (measured 6–29% faster and ~698 MiB (~17%) less peak VRAM on a 60 s input than the previous matrix-product CUDA path — see [vulkan-vs-cuda.md](vulkan-vs-cuda.md) §11); AMD/Intel and machines without those DLLs keep using `runtime/speech/` (Vulkan/CPU). The v1.0.5 CUDA runtime additionally adds a native CUDA `GGML_OP_MAMBA1` kernel and chunked FP32 `im2col` + cuBLAS TF32 `CONV_2D`, so RE-USE runs on `CUDA0` (see [v1.0.5 Release Notes](release-notes-v1.0.5.md)).
- **Models**: standard v5 (**F16** / Q8_0 / Q5_K, 40 steps), official fast v5-MF (F16 / Q8_0, 4 steps), DeNA distilled PDD-4 / PDD-2 (F16 / Q8_0, 4 / 2 steps) — every family offers full-size non-quantized **F16** as its maximum-quality selection (not capped at Q8_0)
- **Requirements**: Windows 10 / 11 (64-bit x64), Vulkan-capable GPU (NVIDIA / AMD / Intel) or CPU. Discrete GPUs are preferred automatically
- **Network**: needed for the initial TTS model download, and on first use of vocal extraction to fetch the vocal-separation model and ONNX Runtime; otherwise works offline
- **FFmpeg**: used for speed changes (`atempo`), pitch shifting (`rubberband`), non-WAV audio and video audio-track input, vocal-extraction preprocessing and **MP3 export (`libmp3lame`)**. Searched on `PATH`, at `runtime/ffmpeg/bin/ffmpeg.exe`, or via `IRODORI_FFMPEG` (not needed for WAV output when speed is 1.0 and pitch is 1.0; MP3 output always requires FFmpeg with libmp3lame)
- **MCP server**: built-in stdio MCP server (`--mcp`) with 25 tools for AI-agent control (see 14.3)
- **v1.0.4 additions**: per-card **Speaker source** (`Registered voice` / `None (auto)` / `Voice caption`) with a per-card model selector and Voice Caption; `num_candidates` (1–32); `t_schedule_mode` (`linear` default / `sway`) and `duration_scale` 0.5–2.0; 7 more `speech.dll` options (`speaker_uncond_mode`, `speaker_kv_min_t`, `speaker_kv_max_layers`, `trim_tail`, `tail_window_size`, `tail_std_threshold`, `tail_mean_threshold`); official `normalize_text` and quote/scope-aware long-text splitting with quality-first speaker anchoring and `chunk_pause_seconds`; multi-file voice cloning (no upper duration limit; `.gguf`, `.speaker.safetensors`, loudness options, 15 s `preview.wav`); arbitrary local `.gguf` checkpoints (`Local .gguf…` / `--checkpoint`); `max_ref_seconds`, `max_seconds` and token limits (`max_text_len` / `max_voice_len` / `max_style_len`); per-stage timings (`[timings]`, `X-Irodori-Timings`, `timings_ms`, GUI hover)
- **v1.0.5 additions**: `Train` tab (`学習`) for native Rust Speaker Inversion training (`trainer/` → `irodori-trainer.exe`, candle 0.11, CUDA/CPU) with a local dataset pipeline (optional Mel-Band-RoFormer vocal extraction → Silero VAD slicing to 1–25 s clips → optional post-VAD RE-USE enhancement → ReazonSpeech v2 Japanese transcription), a right-panel clip & transcript editor, `.speaker.safetensors` output with optional auto-registration as a `.gguf` voice, and CUDA `GGML_OP_MAMBA1` + chunked FP32 `CONV_2D` acceleration in `runtime/speech-cuda/` (see 7)

### 1.1 Quick start

1. Double-click `irodori-rust.exe`.
2. Open **Models** in the left menu and press **Download** on the model you want (the default `Standard v5 (Q5_K, recommended)` is a good start).
3. Open **Voices** and register a voice (clone from a local audio file, or design one from a caption).
4. Go back to **Editor**, type a line, choose a voice, and press **Generate this line** or **Generate all**.
5. Use **▶ Play** on a result to preview it, and **Open output folder** to inspect the exported files (default `outputs/exports/`).

---

## 2. Installation and Launch

### 2.1 Using the bundled executable

Run `irodori-rust.exe` at the repository root. Keep `runtime/speech/` and `assets/fonts/` in the same layout (the app searches up to five parent folders of the executable for `runtime/speech/speech.dll`).

```powershell
.\irodori-rust.exe          # launch the GUI
.\irodori-rust.exe devices  # list usable devices
```

### 2.2 Building from source

```powershell
git clone https://github.com/ussoewwin/Irodori-Rust-GUI.git
cd Irodori-Rust-GUI
cargo build --release
copy target\release\irodori-rust.exe .\irodori-rust.exe
```

- Requirements: Rust 1.99+ (`x86_64-pc-windows-msvc`)
- Dependencies are fetched from crates.io only on the first build
- `runtime/speech` (Vulkan/CPU), `runtime/speech-cuda` (CUDA), `assets/fonts` and `assets/tags.csv` are already in the repository
- `models/` is created when you download the first model

### 2.3 First launch state

Models are not downloaded initially. On first launch the app creates default settings/script/dictionary files and restores the last script recorded in `config/settings.json` (`last_project`) if present.

---

## 3. Screen Layout

Below is the main window in the **English UI** (`Settings` → `Language` → `English`).

<img src="images/en/01-editor-effects.png" alt="Main window in English UI" width="500">

*(Note: the screenshots in this guide were taken on a workspace with registered sample voices and a 3-line demo script. Fresh installs start with 0 voices and 1 empty line.)*

The window uses a **three-pane studio layout** under the top bar: left navigation, center script cards (with the script toolbar above them), and the right tools panel for the selected line.

| # | Region | What is shown in the screenshot above | Role |
|---|---|---|---|
| 1 | **Top bar** | Rabbit icon, `Irodori-Rust v1.0.5`, `Device: [Auto (GPU first) ▼]`, `Idle` | Always visible on every tab. While a job (generation, download, voice design) is running it shows a spinner, the task label, a **Stop** button and a progress bar with %. Errors and completion messages appear directly under this bar (red for errors, gray otherwise). |
| 2 | **Left navigation menu** | Seven tab buttons (`Audio`, `Voices`, `Train`, `Models`, `Dictionary`, `Settings`, `Credits`), `Open output folder`, `Voices: 3`, `Models: 1 / 9`, and the rabbit logo at the bottom | Switches the main panel. Shows the registered voice count and `Models: X / 9` (`X` = currently downloaded models, `9` = total supported models). `X` updates in real time (checked every 0.5 s without launching external tools) when models are added or removed via the GUI, MCP, CLI, or file explorer. Opens the export folder (`outputs/exports` by default) in Windows Explorer. The rabbit logo appears when enough vertical space remains. |
| 3 | **Center pane — script toolbar** | `Script name: [ 3-speaker demo ]`, `New script`, `Save`, `↶ Undo`, `↷ Redo` / `Save input data…`, `Load input data…`, `Save combined WAV…`, `Save combined MP3…`, `Save combined ZIP…`, `■ Stop playback` / `+ Add`, `↑ Up`, `↓ Down`, `Duplicate`, `Delete`, `Generate all`, and the checked `Split, generate & join` checkbox (default ON) | Script and card operations for the Audio tab. Below it, the scroll area starts with the collapsed `Generation settings (all lines)` header and then all script cards. |
| 4 | **Center pane — script cards** | `Line 1  Voice: Bright assistant (v5 Q5_K)  Status: Not generated`, its inline text box, `Est. length: 4.5 s / chars excl. tags: 40 (model limit 60 s)`, and `Generate this line` / `Split, generate & join`; `Line 2` follows below | Every card is listed and edited inline. Click a card to select it (blue outline and blue `Line N` badge); the right tools panel and the card-operation buttons target the selected card. Detailed in 6.1–6.3. |
| 5 | **Right tools panel** | `Selected: line 1` with `Speaker source:` (`Registered voice`), `Voice:`, `Speed:`, `Trailing silence:`, `Style Caption (empty = voice style):`, `Official Style Caption examples:`, `Continue from previous line`, and the open `Voice effects (volume, pitch, intonation, pauses, emotion)` sliders | Resizable panel (default 400 px, 320–560 px) for the selected line. Scrolling down reveals the rest of Voice effects, the `Performance tags` section (scoped tag buttons, official tagged examples, tag checks, official guide) and the shared `Generation settings (all lines)`. Detailed in 6.2–6.7. |

**Left menu labels in each UI language**

| Feature | Japanese UI | English UI |
|---|---|---|
| Editor (Audio creation) | `音声作成` | `Audio` |
| Voices | `声の登録・管理` | `Voices` |
| Train (Speaker Inversion training) | `学習` | `Train` |
| Models | `モデル` | `Models` |
| Reading dictionary | `読み辞書` | `Dictionary` |
| Settings | `オプション設定` | `Settings` |
| Credits | `クレジット` | `Credits` |
| Open export folder | `出力フォルダを開く` | `Open output folder` |

- **Language**: the UI language selector is at the top of **Settings** (`Language`). Switching applies immediately to every label, menu and message (excluding stored voice names and script text, which stay as entered) and is saved to `config/settings.json`.
- **Device changes** in the top bar (or in Settings) are saved to `config/settings.json` and take effect the next time a model is loaded (next generation or voice design). To switch an already loaded model immediately, press **Unload model from memory** in Settings (or close and reopen the app).
- **Train tab layout**: `Train` uses a two-pane layout (center: Step 1 and Step 3; right panel `train_clips_panel`, default 480 px / 340–760 px: Step 2). See 7.

---

## 4. Models

### 4.1 Supported models

| Model ID | Display name | Steps | Size (approx.) | Voice design from caption | CFG | Fast decoder | Notes |
|---|---|---:|---:|---|---|---|---|
| `irodori-tts-v5:f16` | Standard v5 (full-size, F16) | 40 | ~2.75 GB | Yes | Yes | No | **Full-size (non-quantized FP16) max precision**; highest file size and VRAM usage |
| `irodori-tts-v5:q8_0` | Standard v5 (high quality, Q8_0) | 40 | ~1.66 GB | Yes | Yes | No | High-quality quantized standard model |
| `irodori-tts-v5:q5_k` | Standard v5 (standard, Q5_K, recommended) | 40 | ~1.25 GB | Yes | Yes | No | Default; good balance of size and accuracy |
| `irodori-tts-v5-mf:f16` | Official fast v5-MF (4 steps, F16) | 4 | ~2.73 GB | **No** | Ignored | No | Full-size F16 of the reference-audio-only official fast model |
| `irodori-tts-v5-mf:q8_0` | Official fast v5-MF (4 steps, Q8_0) | 4 | ~1.65 GB | **No** | Ignored | No | Reference audio only; official fast model |
| `irodori-tts-v5-pdd4:f16` | Fast PDD-4 (4 steps, F16, DeNA distilled) | 4 | ~2.85 GB | Yes | Ignored | Yes | Full-size F16 of PDD-4; voice design and fast decoder supported |
| `irodori-tts-v5-pdd4:q8_0` | Fast PDD-4 (4 steps, Q8_0, DeNA distilled) | 4 | ~1.76 GB | Yes | Ignored | Yes | Fast and accurate |
| `irodori-tts-v5-pdd2:f16` | Ultra-fast PDD-2 (2 steps, F16, DeNA distilled) | 2 | ~2.85 GB | Yes | Ignored | Yes | Full-size F16 of PDD-2; 2-step |
| `irodori-tts-v5-pdd2:q8_0` | Ultra-fast PDD-2 (2 steps, Q8_0, DeNA distilled) | 2 | ~1.76 GB | Yes | Ignored | Yes | Fastest; good for CPU and short lines |

- All models are MIT licensed (see `licenses/THIRD-PARTY-NOTICES.md`).
- v5-MF / PDD-4 / PDD-2 have guidance distilled into the weights; CFG settings are ignored.
- v5-MF only works from reference audio (no caption-based voice design).
- **F16 (`quant: "F16"`) is non-quantized FP16 full-size GGUF** — the maximum-quality option in each family (taking over the top position from Q8_0, while Q8_0 and Q5_K remain selectable). F16 files are larger (2.73–2.85 GB) and use more VRAM. All 4 F16 variants were verified by actual download, SHA-256 verification and real speech synthesis.
- The `Train` tab additionally uses Silero VAD, ReazonSpeech v2 and (optionally) RE-USE GGUFs placed under `models/` (separate from the 9 TTS models); see 7.

### 4.2 Download and delete (Models tab)

<img src="images/en/04-models.png" alt="Models tab in English UI" width="500">

**What you see in the screenshot:**
- Heading `Models (9 Irodori-TTS v5 models, all MIT)` with **Refresh** on its right, and left-menu counts `Voices: N` and `Models: X / 9` (the bottom-left model count updates immediately on download, delete, or Refresh, and also within 0.5 s for external changes).
- Each family is ordered by precision (F16 → Q8_0 → Q5_K). The **top card in this screenshot is `Standard v5 (full-size, F16)`** (`[F16 / approx. 2.75 GB]` `Default 40 steps`, description `Non-quantized FP16 full-size GGUF...`), showing green **Downloaded** and **Delete** because F16 is downloaded.
- Below it are **`Standard v5 (high quality, Q8_0)`** (`Not downloaded (1581.5 MB)` with **Download**), **`Standard v5 (standard, Q5_K, recommended)`** (`Not downloaded (1192.6 MB)` with **Download** in this screenshot), **`Official fast v5-MF (4 steps, F16)`** (`Not downloaded (2601.0 MB)`), and **`Official fast v5-MF (4 steps, Q8_0)`** (`Not downloaded (1571.2 MB)`), with the top of the 6th card (PDD-4) just visible at the bottom edge. In this screenshot only F16 is downloaded so the left menu reads `Models: 1 / 9` (the count reflects your downloaded models). Scroll down to see the remaining cards (PDD-4 F16 / Q8_0, PDD-2 F16 / Q8_0).

- **Refresh** reloads the catalog and download status.
- Press **Download** on an unfetched model.
  - Downloads support Range resume using a `.partial` file. Pressing **Stop** interrupts the download; the next attempt resumes from the partial file.
  - On completion the file size and **SHA-256** are verified. On mismatch the partial file is deleted and an error is shown.
  - Downloads use Windows' bundled `curl.exe` (e.g. `C:\Windows\System32\curl.exe`).
- Press **Delete** on a fetched model to remove it (no confirmation dialog; deletes immediately).
- Models are stored under `models/`. Explicit download from the Models tab is recommended (generation also attempts an automatic download when a model is missing).
- Switching models unloads the previous model and loads the new one on the next generation. To free VRAM/RAM immediately use **Unload model from memory** in Settings (it reloads automatically on the next generation).

### 4.3 Custom local `.gguf` checkpoints

- Every model selector has a **`Local .gguf…`** button next to it (the card's `Model:` selector for speaker sources `None (auto)` / `Voice caption`, the Voice registration model selector and the Voice edit model selector). Choose a `.gguf` file to use it directly instead of a catalog model; the selector then shows the file name.
- On the CLI use `--checkpoint <path.gguf>` (overrides `--model`) or pass the path to `--model`; HTTP API JSON `"checkpoint"`; MCP `checkpoint`. Voice registration and voice design accept the same `.gguf` paths.
- `.gguf` paths are used as-is (not lowercased or alias-mapped). For a custom checkpoint, Voice Caption support is probed at runtime (`voice_caption` option); a checkpoint without it cannot be used with `voice_caption`.

---

## 5. Voices

The **Voices** tab registers, edits, and previews speakers that have reference audio. Registered voices appear in the script card voice selector (`Voice`) on the **Audio** tab.

<img src="images/en/03-voices.png" alt="Voices tab in English UI" width="500">

The tab scrolls vertically. The screenshot (`03-voices.png`) shows a workspace with **3 registered voices and no voice selected**, with the clone collapsible expanded:

1. **`Registered voices`** — one row per voice (shown: `Bright assistant [v5 Q5_K]`, `Warm storyteller [PDD-4 Q8_0]`, `Calm narrator [PDD-4 Q8_0]`). Click a voice's name row to select it (it turns blue).
2. **`Edit selected voice`** — appears below the list once you click a voice (hidden in this screenshot because no voice is selected). Lets you edit its name, model, Style Caption and icon, save changes, or replace its reference audio/video.
3. **`+ Register a new voice`** — fields for **Name**, **Models** (with a **Local .gguf…** button), **Style Caption (optional)**, followed by three collapsible sections (in the screenshot `Clone from local audio/video (multiple allowed)` is **expanded**, showing **+ Add files…** / **Clear all**, the path field with **Add**, the ordered file queue with durations and `↑` / `↓` / `×`, **Reference loudness**, **Max reference seconds (<= 0 unlimited)**, the **Extract vocals only (remove music/BGM)** checkbox and the **Register with this audio** button):
   - **`Clone from local audio/video (multiple allowed)`** (5.3)
   - **`Register from Speaker Inversion embedding (.speaker.safetensors)`** (5.3)
   - **`Design a voice from words (voice design)`** (5.4)

### 5.1 Voice list

- Each voice row shows **avatar (36×36, if set) · name [model short label] (e.g. `Calm narrator [PDD-4 Q8_0]`) · shortened Style Caption · ▶ Preview · Delete**.
- **▶ Preview** plays the reference audio through Windows WASAPI (converted to 16-bit stereo; MCI fallback; one playback at a time).
- **Delete** removes the voice from `voices/index.json`. Reference audio and avatar files remain under `voices/<id>/` (no confirmation dialog).

### 5.2 Editing the selected voice

Selecting a voice shows the edit panel:

- **Name**: 1–80 characters.
- **Models** (label shown in plural on screen): one of the **9 models** (F16 / Q8_0 / Q5_K for standard v5; F16 / Q8_0 for v5-MF, PDD-4 and PDD-2). The voice's model is used when rendering cards assigned to this voice.
- **Style Caption**: up to 2000 characters. Used when a card's own Style Caption is empty.
- **Icon**: **Choose icon…** accepts PNG / JPEG up to 2 MB, saves it as `voices/<id>/<uid>.png`, and shows it next to the voice in the list. **Remove icon** clears it.
- **Save changes**: saves name/model/Style Caption (changing model or style updates `sound_revision` so cached results are marked stale).
- **Replace audio (multiple allowed)**: replaces the reference audio using one or more new audio/video/`.gguf` files (0.2 s minimum per clip, no upper duration limit) and writes a new reference WAV or `.gguf` under `voices/<id>/` (old reference files are kept on disk). The file dialog accepts audio, video and `.gguf` files (multi-select). When the **Replace after vocal extraction** checkbox below the button is checked (default ON), the dedicated vocal-separation circuit removes BGM/music first (as an asynchronous background job with progress and Cancel support); when unchecked, it uses the simple track extraction.

### 5.3 Cloning from local audio or video

In **`+ Register a new voice`**, fill in **Name** (1–80 characters, required), **Models** (or **Local .gguf…**) and optional **Style Caption (optional)**. Expand **`Clone from local audio/video (multiple allowed)`** (the section shown expanded in `03-voices.png`):

- **`+ Add files…`** opens a multi-select file dialog; choosing files in several folders appends to the list (duplicates are skipped, case-insensitively on Windows).
- **Drag & drop** audio, video or `.gguf` files onto the Voices tab to add them to the list.
- The `Audio / video file:` field accepts a path; press **Add** to append it. **Clear all** empties the list.
- The **selected file list** shows each file's name and WAV duration (`1. clip_01.wav (21.9 s)`, …), the total (`Selected: 2 file(s) (WAV total 56.2 s)`), and **↑ / ↓ / ×** buttons to reorder or remove entries.
- **`Reference loudness:`** selects `Standard (-16 LUFS)` (default), `Keep original loudness` (passes `--keep-loudness`), or `Custom LUFS` with a numeric LUFS value (e.g. `-16.0`).
- **`Max reference seconds (<= 0 unlimited)`**: optional cap on reference duration (checkbox); leave unchecked for no cap.
- Check **`Extract vocals only (remove music/BGM)`** (on by default) to remove music/BGM first; uncheck for plain track extraction.
- Press **`Register with this audio`**.

- Formats: **audio** (WAV / MP3 / FLAC / OGG / M4A / AAC / Opus / WMA, etc.) and **video** (MP4 / MKV / MOV / AVI / WebM / M4V / WMV / FLV / TS / MPG / MPEG, etc. — any container FFmpeg can read), plus pre-built **`.gguf`** voice files (passed directly to `speech.dll` without FFmpeg or separation). Non-WAV inputs require FFmpeg with audio decoding.
- WAV inputs are averaged to mono and stored as 24-bit PCM WAV; non-WAV audio and video inputs are decoded by FFmpeg from their **first audio track** (`-map 0:a:0 -vn -sn -dn`) to 48 kHz mono 24-bit WAV.
- **Duration limits**: there is **no upper duration limit** (v1.0.4). Each clip must be at least **0.2 s** and multiple clips must total at least **0.5 s** (15–60 s total is recommended for cloning quality).
- **Automatic fitting to the codec reference limit**: `speech.cpp`'s codec accepts at most **3000 reference frames (120 s)** in total (48 kHz, hop 1920 = 25 frames/s). To stay inside it the app targets a conservative **119 s (2975 frames)** ceiling (with a per-clip frame margin) and automatically fits WAV references:
  - `compact_silence_for_reference` compacts dead silence and long silent gaps (for example after BGM removal) while keeping **120 ms** speech-onset lead-ins, **180 ms** tails and short breaths, with **15 ms raised-cosine fades**;
  - if still over budget, `select_best_speech_segments` selects high-quality **4–8 s** speech segments (scored by speech activity, a clean moderate level around −28..−8 dBFS, minus a clipping penalty) and joins them chronologically with **100 ms** pauses and **15 ms raised-cosine fades**;
  - `fit_reference_wavs_for_codec` allocates the frame budget across clips by water-filling, so no clip is discarded, and is applied at registration, `.gguf` voice compilation and synthesis (synthesis processes copies in `temp/`, leaving stored references unchanged); if speech.cpp reports a lower model-specific cap, `parse_speech_ref_max_seconds` reads it and the app re-fits once to that cap and retries.
  - Setting `max_ref_seconds` imposes a lower cap.
- **Single vs multiple files**: with one plain audio/video file and no loudness / max-reference options, the reference WAV is saved directly. With multiple files, a `.gguf` input, `Reference loudness` other than the standard option, or `Max reference seconds` set, the sources are compiled to a **`.gguf` voice file on CPU** (`speech.exe voice`), and up to **15 s** of mono preview audio is saved to `voices/<id>/preview.wav` (`preview_audio`) for the **▶ Preview** button (synthesis uses the `.gguf` directly).
- **`Register from Speaker Inversion embedding (.speaker.safetensors)`** collapsible: choose a `.speaker.safetensors` file and press **Register from embedding** to compile it to a `.gguf` voice on CPU with the selected model (the model must be downloaded).
- **Videos without an audio track** are rejected with an explicit error (`No audio track found in ...` / `音声トラックがありません`), and no voice entry, partial file, or empty voice folder is left. On direct reference synthesis (CLI `--ref-wav`, HTTP/MCP `reference_audio`) non-WAV / video files are likewise converted to WAV automatically before cloning.
- Stored at `voices/<id>/<uid>.wav` (or a `.gguf` file) and registered in `voices/index.json`.
- **Vocal-only extraction (`extract_voice` / Extract vocals only checkbox)** runs a dedicated circuit **separate from the TTS engine**: audio or video is decoded by FFmpeg to stereo 44.1 kHz PCM, separated with the **Mel-Band-RoFormer** vocals ONNX model (Kim Vocal 2, FP16 fused-Attention conversion, `nyatori/mel-band-roformer-vocals-onnx`) on **ONNX Runtime GPU 1.32.0** (CUDA Execution Provider with `DisableMemPattern`, automatic CPU fallback; `models/vocal-extract/`), and output as **48 kHz mono 24-bit WAV**. The separation runs in its own child process (`irodori-rust.exe vocal-extract`) and its memory is released on exit; there is **no input duration limit** (v1.0.4; the subprocess timeout is 30 minutes). Details of the DSP chain and runtime:
  - The stereo 44.1 kHz input is mirror-reflect padded. The model runs on **8 s chunks** with a strictly positive Hann window at **75% overlap on GPU** (4× overlap-add) or **50% on CPU**; the stride is chosen automatically. The model output is FP16 and is decoded to f32 (`GetTensorElementType` + IEEE-754 f16→f32; `FLOAT` / `FLOAT16` both supported).
  - After overlap-add: gentle residual-BGM suppression (`suppress_residual_bgm_bleed` — only deep non-speech regions with vocals < reference −32 dB and accompaniment − vocals > 10 dB are attenuated toward −24 dB, 30 ms attack and 200 ms release; active speech stays at 1.0), a phase-coherent stereo-to-mono downmix (`coherent_stereo_to_mono` — inverts right polarity on anti-phase stereo, correlation < −0.25, and preserves level on strongly panned speech), and a zero-phase 2nd-order Butterworth **55 Hz high-pass**.
  - Input/output resampling by FFmpeg uses SoX VHQ (`aresample=resampler=soxr:precision=33:cheby=1`), with automatic `swresample` fallback when SoX is unavailable.
  - No gate/expander is applied, so word endings are kept intact; the result is saved under `voices/<id>/` (or cached under `temp/ref_vocal_<hash>.wav` for direct-reference synthesis) before being handed to the engine.
  - If CUDA inference fails on the first chunk, the subprocess logs `vocal-warn: CUDA inference failed ... retrying on CPU` and restarts on CPU (`vocal-chunk0-ms:... device:CUDA|CPU overlap:75%|50%` on stderr shows the active path). DirectML 1.24.4 was measured and rejected for this model: Opset 23 `Attention` fell back to CPU and took over 180 s.
  - On first use it downloads and SHA-256-verifies `models/vocal-extract/melband_roformer_vocals_fp16_fused.onnx` (494,813,618 bytes ≈ 472 MB, MIT) and the official ONNX Runtime GPU NuGet `Microsoft.ML.OnnxRuntime.Gpu.Windows` 1.32.0 (MIT; `onnxruntime.dll`, `onnxruntime_providers_shared.dll`, `onnxruntime_providers_cuda.dll` in `models/vocal-extract/ort/`). Extraction itself requires FFmpeg. (An earlier HT-Demucs implementation measured 31.55 s for a 64 s clip.)

- **Default differs by entry point**: in the GUI both the clone checkbox and the replace checkbox are ON by default, whereas in CLI `--ref-wav`, HTTP `reference_audio` and MCP `reference_audio` (`extract_voice`) the default when omitted is `true` only for video files and `false` for audio files.

### 5.4 Voice design from a caption

Open **`Design a voice from words (voice design)`** (below Clone) and fill in:

1. Make sure the top **Name** (the speaker name to register; required) and **Models** (v5-MF not supported) are filled in.
2. **`Voice Caption:`** — describes *who speaks* (age, gender, pitch, resonance, texture), e.g. `Calm, low male voice` (hint text in the box). The **`Official Voice Caption examples:`** dropdown below (`Choose an example to replace…`) replaces the field with the chosen example. **The menu lists all 20 official Voice Caption examples (14 Japanese + 6 English) with labels translated into the current UI language** (Japanese / English / Simplified Chinese / Traditional Chinese / French / Spanish; one language only — never mixed). Selecting an item applies the Japanese caption text (official Japanese example, or the Japanese translation of an English official example) to the field whichever UI language is selected — the display label and the applied value are separate. Examples come from the official Irodori-TTS `docs/inference.md` block plus official Voice Caption examples in `README.md`, `references/voice.md`, `docs/training.md` and `references/running.md` (deduplicated). Keep the Voice Caption separate from the Style Caption (how the text is spoken).
3. **`Style Caption (optional):`** — the *how* for the sample generation (emotion, attitude, pace, volume, intonation, articulation). Do not mix it with the Voice Caption.
4. **`Candidates:`** — number of candidates to generate (1–8).
5. Press **Generate candidates**.

Each candidate reads a **fixed Japanese sample sentence** (`REGISTRATION_SAMPLE_TEXT` in `src/store.rs`, 74 Japanese characters — not customizable); candidate `i` (0-based) uses `seed + i × 100000` when a fixed seed is used internally, or varied random seeds. Candidates appear under `Generated candidates (pick one to register):` and each has **▶ Play** and **Register this candidate as a voice**.

- The registered voice's Style Caption is taken from the top **Style Caption (optional)** field (the Style Caption inside the design panel is used for generating the sample).
- v5-MF does not support voice design (shows an error).
- Download the model from the Models tab first if it is not fetched.
- Reference audio and Voice Caption cannot be combined (registered voices always hold reference audio).
- The voice model selector (here and in **Edit selected voice**) can also hold a local `.gguf` chosen with **Local .gguf…**.

### 5.5 Voice data format (`voices/index.json`)

```json
{
  "id": "32 lowercase hex characters",
  "revision": 1,
  "name": "Speaker name",
  "model": "irodori-tts-v5:q5_k",
  "style_caption": "Calm narration",
  "caption": "Calm narration",
  "sound_revision": 1,
  "audio": "voices/<id>/<uid>.wav",
  "preview_audio": "voices/<id>/preview.wav",
  "avatar": "voices/<id>/<uid>.png"
}
```

---

## 6. Editor (Audio Creation)

### 6.1 Scripts and cards

The Audio tab is a three-pane layout: the **center pane** holds the script toolbar and all script cards, and the **right tools panel** edits the selected line (shown in `01-editor-effects.png`; `02-editor-text.png` shows the center list scrolled to Line 2 and Line 3).

**Center pane toolbar (fixed above the card list):**
- **Row 1 (script toolbar)**: `Script name: [ 3-speaker demo ]`, **New script**, **Save**, separator, **↶ Undo**, **↷ Redo** (grayed out when the undo/redo stack is empty).
- **Row 2 (I/O and bundle buttons)**: **Save input data…**, **Load input data…**, separator, **Save combined WAV…**, **Save combined MP3…**, **Save combined ZIP…**, separator, **■ Stop playback** (stops preview audio playback; model cancellation during generation is done via **Stop** in the top bar). The **Load input data…** dialog opens in the workspace-relative `outputs/text` folder by default.
- **Row 3 (card operations)**: **+ Add**, **↑ Up**, **↓ Down**, **Duplicate**, **Delete**, separator, **Generate all**, and the **Split, generate & join** checkbox (`long_split_enabled`, **default `true`**: uses the model-limit split path for generation; also turned on and saved to `config/settings.json` automatically when a line has an estimated duration > 60 s or more than 360 tag-stripped characters — see 6.3). **↑ Up** is disabled on the first card and **Delete** is disabled when only one card exists.
- **Generation settings (all lines)**: collapsed header at the top of the scroll area (6.4).
- **Script cards**: every card is listed in order and edited inline. A card shows its `Line N` badge (blue when selected), `Voice: <name> (<model short label>)` (or `Voice: None (auto)` / `Voice: Voice caption (<model>)` for non-voice speaker sources), `Status: ...` (colored for Done / Failed), seed and output path when generated, **▶ Play** for the rendered result (or `▶ 1`, `▶ 2`, … candidate buttons plus the result duration label with a hover timings breakdown when generated with multiple candidates), the multi-line text box with tag editing / autocomplete / checking, the estimate line (`Est. length: X s / chars excl. tags: N (model limit 60 s)`), and the **Generate this line** / **Split, generate & join** buttons. Click anywhere on a card to select it (the outline and badge turn blue; the right panel and the card-operation buttons follow the selection).
- Each card corresponds to one synthesis (one line).

- **Script name**: name of the script (saved with it).
- **Save**: saves to `projects/<script ID>.json` (auto-save continues as before) and also writes the script to `outputs/text/<script name>.json` relative to the workspace root (forbidden characters such as `/` in the script name become `_`; a default name is used if blank). The status bar shows the workspace-relative path `outputs/text/...`.
- **New script**: saves the current script, then creates a new one with one empty card. The old script remains in `projects/`.
- **↶ Undo / ↷ Redo**: walks the input history (see 6.6).

> Scripts auto-save on every change. On launch the app restores `last_project` from `config/settings.json`. There is no UI to browse and open other saved scripts in v1.0.4 (their JSON remains under `projects/`).

### 6.2 Card fields (right tools panel)

The selected line's inputs live in the **right tools panel** (`Selected: line N`), in this order:

| Field | Description |
|---|---|
| Text to read (tags allowed) | Line to speak, edited inline in the card's text box in the center pane. Official inline tags (English, lower case): free-form `[...]` (delivery or event tags) and the 7 scoped tags `<whisper>` `<emphasis>` `<soft>` `<fast>` `<slow>` `<stress>` `<forceful>` (apply up to their closing tag; nestable). Typing `[` or `<` suggests tags from the official `docs/tags.csv`; tag mistakes show warnings and untagged text shows a hint. Tag buttons and the tag examples dropdown are in the right panel under **Performance tags** |
| Speaker source (`話者ソース`) | `Registered voice` (default) / `None (auto)` / `Voice caption`. `Registered voice` uses the selected **Voice** (next row). `None (auto)` synthesizes without a speaker condition; `Voice caption` synthesizes by voice design from the **Voice Caption** box |
| Model: | Shown for Speaker source `None (auto)` or `Voice caption`: model used for that card (default model, or a `.gguf` chosen with **Local .gguf…**) |
| Voice caption: | Shown for Speaker source `Voice caption`: the Voice Caption (who speaks) for the card, with the official Voice Caption examples dropdown (`例文を選んで置き換え…`) that replaces the field when chosen; warns when the selected model does not support voice design (v5-MF) |
| Voice | Registered speaker (shown when Speaker source is `Registered voice`). Missing/unregistered voices show a warning and block generation |
| Speed | 0.75–1.50×; pitch-preserving `atempo` via FFmpeg (no FFmpeg needed at 1.0) |
| Trailing silence | 0–10 seconds appended after the audio |
| Style Caption (empty = voice style) | Per-card style; falls back to the voice's Style Caption when empty. Can also be appended from the official Style Caption examples dropdown (24 items, labels translated into the UI language, applied caption text in Japanese) |
| Continue from previous line | Enabled on line 2 and later. Conditions on the previous card's rendered audio and text (the previous card must be generated first) |
| Voice effects | Collapsible panel, open by default: 8 vertical sliders (volume, pitch, intonation, short pause, long pause, joy, anger, sadness) — see 6.7 |
| Performance tags | Seven scoped tag buttons in official order (`<whisper>` `<emphasis>` `<soft>` `<fast>` `<slow>` `<stress>` `<forceful>`) + `[...]` free-form tag button, the official tagged text examples dropdown, validation messages and the official tag/caption guide |
| Generation settings (all lines) | Collapsed panel at the bottom of the right panel: settings shared by all cards — see 6.4 |

<img src="images/en/02-editor-text.png" alt="Script cards scrolled to lines 2 and 3 with the selected line's tools panel in English UI" width="500">

**What you see in the screenshot above** (the center list scrolled to Line 2 and Line 3; Line 1 remains the selected card in the right tools panel):
- **Line 2** and **Line 3** cards: `Voice: Warm storyteller (PDD-4 Q8_0)` / `Calm narrator (PDD-4 Q8_0)`, `Status: Not generated`, their text boxes, `Est. length` / `chars excl. tags` lines and the **Generate this line** / **Split, generate & join** buttons.
- Right panel top: **Selected: line 1**, `Speaker source:` (`Registered voice`), `Voice:` (`Bright assistant (v5 Q5_K)`), `Speed:` (`1.00 × (0.75–1.50)`), `Trailing silence:` (`0.2 s (0–10)`), `Style Caption (empty = voice style):` with the gray hint text, `Official Style Caption examples:`, `Continue from previous line` (grayed out on line 1) and **Voice effects (volume, pitch, intonation, pauses, emotion)**.
- **Text to read (tags allowed):** — the multi-line text box inside each card (line 1 in `01-editor-effects.png`).
- **Tag suggestions (autocomplete):** typing `[` (or `,` inside `[...]`) suggests descriptions from the bundled `assets/tags.csv` (a copy of `docs/tags.csv` from Irodori-TTS; 17,425 English descriptions; ordered by frequency tier 1–3, then shorter, then alphabetical; prefix matches first, then descriptions containing the query; up to 12). Typing `<` or `</` suggests the seven scoped tags. Up/Down to choose, Enter or Tab to accept, Esc to close. Each suggestion's label shows how common it was (very common / common / less common).
- **Performance tags** (right panel, scroll down): the seven scoped tag buttons and the `[...]` button insert/wrap tags in the card text. With the cursor or selection inside a scoped tag, the active tag button is highlighted; pressing the same tag removes the tag, pressing another replaces it while keeping the inner text (a partial selection inside the tag wraps that selection with the pressed tag). **Remove tag** (`タグを外す`) removes the enclosing scoped tag at the cursor, the `[...]` tag at the cursor, or all scoped and `[...]` tags inside the selection. Hover shows the official effect; a status message appears when no tag can be removed.
- **Official tagged text examples:** (`公式のタグ付き例文:`) — dropdown below the tag buttons (`Choose an example to insert…` / `例文を選んで挿入…`). Contains all 98 examples from the official Irodori-TTS `docs/tag_examples.md` plus official tagged examples from other files (`inference.md`, `SKILL.md`, `references/tags.md`, `references/adult.md`, `references/running.md`, `README.md`, `references/voice.md`), deduplicated into 137 examples; clicking inserts at the caret or replaces the selection.
- **Tag check and hint:** unsupported tags, unclosed tags (by the official specification they apply to the rest of the text), closing tags without an opener, and mismatched nesting are reported in orange (warnings only; generation is still allowed). Text with no tags shows a hint about untagged text and delivery tags.
- **How to write tags and captions (official rules)** — collapsible (closed by default): tags are English lower case and not read aloud; free-form delivery/event tags; the seven scoped tags and their effects, nesting, and that an unclosed opening tag applies to the rest of the text; Voice Caption (who) vs Style Caption (how).
- **Official Style Caption examples:** — dropdown (`Choose an example to append…`). Keeps all 24 official Style Caption examples (14 Japanese + 10 English) with labels translated into the current UI language (one language only, never mixed). Selecting applies the Japanese caption text and appends it to Style Caption (separated by `。` when needed).
- **Voice:** — dropdown showing the selected voice and its model in parentheses (`Bright assistant (v5 Q5_K)`).
- **Style Caption (empty = voice style):** — box showing placeholder hint text (`Calm narration. Steady pace, clear delivery.`) in gray when left empty.
- **Continue from previous line** — grayed out here because Line 1 is selected (continuation is only possible from line 2 onward).
- **Speed:** (`1.00 × (0.75–1.50)`) and **Trailing silence:** (`0.2 s (0–10)` in the screenshot because this card was created with 0.2 s of trailing silence).
- **Status: Not generated** — shown before any synthesis has been run on this card (internal status strings are stored in Japanese in the script file and translated on screen: `未生成` → `Not generated`, `完了` → `Done`, `失敗` → `Failed`). Once a result exists, the status area also shows **seed**, **▶ Play**, and the exported path.
- **Generation settings (all lines)** — collapsed by default (6.4).
- **Generate this line** and **Split, generate & join** — per-card buttons in the bottom generate-button row; **Generate all** is in the toolbar (6.3 and 6.5). While a job runs, generation buttons and the top-bar **Stop** button control cancellation.

- If the reading dictionary is enabled and changes the text, the card shows `Text after dictionary: …` (Japanese UI: `読み辞書適用後: …`) plus estimated duration, tag-stripped character count, and the model's duration limit (60 s). Splitting itself is decided by actual token count and duration limits, not by this display.

### 6.3 Long text split, generate & join

Long text is split **only when it exceeds the model's limits** (token count or one-pass duration):

- the per-card **Split, generate & join** button forces the split/join path for that card;
- the **Split, generate & join** checkbox next to **Generate all** (`settings.json` `long_split_enabled`, **default `true`**) enables the split path for generation. While it is ON, lines within the model limits are still synthesized in one pass (not split).
- **Auto-ON rule**: when generation starts, if any non-empty card has an estimated spoken duration above 60 s (`estimate_seconds` with `duration_scale`) **or** more than 360 tag-stripped characters (`plain_length`, via `card_text_is_long`), the app sets `long_split_enabled` to `true` and saves it to `config/settings.json`. This auto-ON check uses the 60 s estimate / 360-character threshold, not the tokenizer's token limit. Once switched on, the checkbox stays checked until you uncheck it manually.
- Auto-splitting is disabled (one pass) when `split_long_text` is false, manual `seconds` is set, `max_seconds` is set, or the card uses continuation (`should_auto_split`).

With the split path active and the text exceeding a limit, the card stays a **single card** (never replaced by multiple cards):
- **Token limit**: the model's real tokenizer counts tokens (including tags and continuation transcript) by opening the local GGUF via `speech_model_info_open` without loading weights; if the GGUF is not present locally only the duration estimate is used. A split triggers when the count exceeds `max_text_tokens` (1024 measured on Irodori-TTS-v5 F16) or the per-request token budget (`max_text_len`, clamped to the model limit; `max_voice_len` / `max_style_len` also default to 256 tokens).
- **Duration limit**: the estimated spoken duration (`estimate_seconds`, multiplied directly by `duration_scale`) exceeds the model's one-pass maximum `max_seconds` (60 s for all models). If manual `seconds` is set, auto-splitting is never applied and the text is generated in one pass.
- Text within both limits is never split.
- **Official splitting rules**: the reading text is normalized first with official `normalize_text` (tag-preserving symbol/dash/bracket/NFKC/ellipsis rules; the same normalization is applied to `original_text`). `split_for_model_limits` prefers official boundary types — outer sentence end (highest) > inner-quote sentence end > clause punctuation > whitespace > fallback; decimal points (`3.14`) are not treated as sentence ends, delivery tags (`[...]`) and following whitespace stay attached to the following text, closing quotes keep inner-quote priority, and cuts outside scoped tags are preferred (cutting inside a scoped tag only when a single scoped span exceeds the model limit). Scoped tags spanning a cut are closed and reopened in each chunk. If a single unsplittable span still exceeds a limit it is kept as-is and the model's limit error applies (safety cap 512 chunks).
- **Quality-first speaker anchoring**: when no user reference was supplied (speaker `None (auto)` or `Voice caption`), chunk 1's clean active-speech excerpt (2–12 s, leading/trailing silence trimmed, peaks above 0.98 scaled to 0.95, 10 ms cosine fades; skipped when the chunk peaks below 0.02 or has under 2 s of active speech) is compiled **once** into an anchor `.gguf` on CPU with `--keep-loudness` and reused for the remaining chunks. The anchor is only made from chunk 1 (never overwritten by later chunks) and later chunks use conservative speaker guidance (`cfg_scale_speaker <= 3.0`, `speaker_kv_scale = None`). When a reference is given (`--ref-wav` / `ref_wavs` / `.gguf` / `.speaker.safetensors`), every chunk uses that reference unchanged.
- **Chunk seeds**: chunk 0 uses the card's seed; chunk `i` uses official `used_seed + i` progression (wrapping at `MAX_SEED + 1`).
- **Sequential synthesis and join**: chunks are synthesized one after another in order, each **independently** (never chained into continuation). They are joined in order: with `Settings` → **Pause between long-text chunks** (`chunk_pause_seconds`, default `0.00 s`) chunks are concatenated directly; with `0.30 s` (the **`0.30 s (official)`** button) 300 ms of silence is inserted between chunks with 3 ms cosine fade-out/fade-in at the boundaries. The card's voice effects, speed and trailing silence are then applied once to the joined audio.
- **One output file**: the joined audio becomes the card's result (playable and usable in bundles). Whenever splitting occurred, one output file (WAV or MP3 per settings) is written to the export folder regardless of `auto_export`; non-split generation keeps the normal auto-export behavior.
- **Per-stage timings**: the card shows the total seconds and a hover tooltip with `model_load`, `reference_prepare`, `synthesize`, `chunk_XX`, `anchor_voice`, `join_chunks`, `post_process` and `total` (same values as CLI `[timings]`, HTTP `X-Irodori-Timings` and MCP `timings_ms`).
- The same model-limit split behavior applies to CLI `synth`, MCP `synthesize`, HTTP `/v1/irodori/synthesize` and `/v1/audio/speech` (`stream: false`), and each card of `synthesize_script`.
- On failure an error is shown.

### 6.4 Generation settings (shared by all cards)

Expand **`Generation settings (all lines)`** (`▸ Generation settings (all lines)`) in the Editor — it appears at the top of the center card list and as the bottom collapsible section of the right tools panel. Values are stored in the script JSON under `generation` (not in `config/settings.json`).

| Setting | Default | Range | Description |
|---|---:|---|---|
| `duration_scale` | 1.0 | 0.5–2.0 | Duration prediction scale |
| `num_candidates` | 1 | 1–32 | Number of candidates to generate (`Candidates:`). Candidate `i` uses `seed + 100000 * i` (see 6.5) |
| `steps` | unset (model default) | 1–120 | Enabled by checkbox. Model defaults: 40 (standard), 4 (MF / PDD-4), 2 (PDD-2) |
| `seed` | unset (random) | 0–9007199254740991 | Enabled by checkbox. Same inputs + seed reproduce the result |
| `seconds` | unset | 0.5–60 | Fixed duration in seconds (checkbox); disables auto-splitting |
| `max_seconds` | unset | 0.5–60 | Upper bound for one pass (checkbox); setting it disables auto-splitting; output longer than the cap is trimmed with a 10 ms fade-out |
| `split_long_text` | `true` | checkbox | Auto-split text that exceeds the model limits (see 6.3) |
| `max_ref_seconds` | unset | -1–3600 in the GUI (0 or less = unlimited) | Optional cap on reference audio length |
| `max_text_len` / `max_voice_len` / `max_style_len` | unset → model limit / 256 / 256 | 1–4096 | Token budgets (`Token limits (advanced)` collapsible); `max_text_len` is clamped to the model limit |
| `cfg_scale_text` | 3.0 | 0–10 | Text guidance scale (standard v5 only) |
| `cfg_scale_speaker` | 5.0 | 0–10 | Speaker guidance scale (standard v5 only; omitted from the request when no speaker condition is present) |
| `cfg_scale_voice` | 3.0 | 0–10 | Voice caption guidance scale (standard v5 only; omitted when Voice Caption is empty) |
| `cfg_scale_style` | 5.0 | 0–10 | Style caption guidance scale (standard v5 only; omitted when Style Caption is empty) |
| `cfg_scale_tag` | 5.0 | 0–10 | Tag guidance scale (standard v5 only) |
| `cfg_guidance_mode` | `independent` | `independent` / `alternating` | CFG evaluation mode |
| `cfg_min_t` / `cfg_max_t` | 0.5 / 1.0 | 0–1 | Text/speaker guidance interval (`min_t <= max_t`) |
| `cfg_min_t_voice` | 0.7 | 0–1 | Voice caption guidance start time (omitted when Voice Caption is empty) |
| `cfg_min_t_style` | 0.7 | 0–1 | Style caption guidance start time (omitted when Style Caption is empty) |
| `cfg_min_t_tag` | 0.7 | 0–1 | Tag guidance start time |
| `t_schedule_mode` | `linear` | combobox `linear` / `sway` | Sampling time schedule: `linear` sends `sway_coeff = 0.0` (uniform grid); `sway` forwards `sway_coeff` |
| `sway_coeff` | -1.0 | -1–1.5 | Sway coefficient (enabled only when `t_schedule_mode` is `sway`) |
| `speaker_uncond_mode` | `mask` | combobox `mask` / `noise` | Speaker unconditional branch mode |
| `speaker_kv_scale` | unset | 0.01–10 | Speaker KV scale (optional) |
| `speaker_kv_min_t` | unset | 0–1 | Disable speaker K/V scaling below this flow time (speech.cpp default 0.9; sent only with `speaker_kv_scale`) |
| `speaker_kv_max_layers` | unset | 1–12 | Apply speaker K/V scaling only to the first N layers (sent only with `speaker_kv_scale`) |
| `truncation_factor` | unset | 0.01–10 | Sampling truncation factor (optional) |
| `rescale_k` / `rescale_sigma` | unset | 0.01–100 | Temporal score rescale (specify both together) |
| `trim_tail` | `true` | checkbox in the `Tail trimming (trim_tail)` collapsible | Trims the trailing flat latent region (`keep_tail = !trim_tail`) |
| `tail_window_size` | 20 | 1–1500 | Tail-trimming detection window |
| `tail_std_threshold` | 0.05 | 1e-6–10 | Tail-trimming standard deviation threshold |
| `tail_mean_threshold` | 0.1 | 1e-6–10 | Tail-trimming mean threshold |

- CFG settings are effective **only for standard v5 (`irodori-tts-v5:*`)** and are ignored for v5-MF / PDD.
- Specifying only one of `rescale_k` / `rescale_sigma` is an error.
- Invalid values show an error when generation starts.
- When the matching condition is empty (`voice_caption` / Style Caption / no speaker reference), the related CFG options are omitted from the request sent to speech.cpp, so they no longer cause a "nothing for ... to guide by" error.
- `trim_tail` is `true` by default; when enabled, `tail_window_size` / `tail_std_threshold` / `tail_mean_threshold` are sent along.

### 6.5 Running generation

- **Generate this line**: renders the selected card only.
- **Generate all**: renders every non-empty card in order (existing results are regenerated).
- Jobs run in the background; the top bar shows progress and **Stop**. Stop requests cancellation of the current synthesis or download.
- Outputs are written to `outputs/internal/<run_id>/01.wav` (or `01_c01.wav`, `01_c02.wav`, … when `num_candidates` > 1) (24-bit PCM WAV, 48 kHz mono; actual sample rate depends on the model); after speed/silence processing the final path is stored in the card.
- **Candidates (`num_candidates`, 1–32)**: the card synthesizes the requested number of candidates in one job (candidate `i` uses `seed + 100000 * i` after the first). When more than one candidate exists, the card shows **▶ 1**, **▶ 2**, … buttons: clicking one plays it and makes it the card's result (used in bundles). The first candidate is the default result and what auto-export writes.
- In **Generate all**, a card with continuation enabled automatically uses the previous card's raw audio, including when the previous card was rendered in the same job.
- Generating a continuation card alone requires the previous card's result to exist.
- Text that exceeds the model's token or one-pass duration limit is automatically split minimally, synthesized sequentially and joined into one audio (see 6.3). An error is raised only if a single unsplittable tag/segment still exceeds the token limit or generation hits its length limit.
- Completed cards show the generation duration (e.g. `0.87s`); hover it for per-stage timings (`model_load`, `reference_prepare`, `synthesize`, `chunk_XX`, `anchor_voice`, `join_chunks`, `post_process`, `total`).

### 6.6 Undo / Redo

- Stores up to **100** input snapshots (all card inputs, generation settings, dictionary flag).
- Each card's result/status/error is restored by card ID (inputs move without losing results).
- Tracked: text, voice, Style Caption, continuation, speed, trailing silence, add/delete/move/duplicate cards, generation settings. (**Split, generate & join** keeps the card structure unchanged and only generates audio, so it does not create an undoable structural edit.)
- Consecutive edits within 700 ms are coalesced into one undo step.
- Use the **↶ Undo** / **↷ Redo** toolbar buttons, or `Ctrl+Z` / `Ctrl+Y` (`Ctrl+Shift+Z`) when a text field is not focused.
- Creating a new script clears history. Loading an input document is recorded as one undoable step.

### 6.7 Voice Effects (Volume, Pitch, Intonation, Pauses, Emotions)

A per-card voice effects panel is available in the **right tools panel** under **Selected: line N** as **Voice effects (volume, pitch, intonation, pauses, emotion)** (a collapsible section, open by default; scroll the right panel to see all controls). Controls are **vertical sliders in a row** (label above, vertical slider, value box below) for volume / pitch / intonation / short pause / long pause, then joy / anger / sadness.

| Control | Default | Range | Implementation |
|---|---:|---|---|
| Volume | 1.00× | 0.00–2.00 | Waveform gain (clipped). 1.0 is a no-op |
| Pitch | 1.00× | 0.50–2.00 | FFmpeg `rubberband=pitch=<value>:formant=preserved` (keeps duration and formants). Requires FFmpeg |
| Intonation | 1.00× | 0.00–2.00 | (1) adds an intonation instruction to the Style Caption when != 1.0; (2) expands (>1) or flattens (<1) the short-time loudness envelope. 1.0 is a no-op |
| Short pause | 150 ms | 0–500 | Interior silence gaps shorter than 280 ms are set to this length (0 removes them) |
| Long pause | 370 ms | 80–2000 | Interior silence gaps of 280 ms or longer are set to this length |
| Joy | 0.00 | 0.00–1.00 | Adds a joy-intensity instruction to the Style Caption |
| Anger | 0.00 | 0.00–1.00 | Adds an anger-intensity instruction to the Style Caption |
| Sadness | 0.00 | 0.00–1.00 | Adds a sadness-intensity instruction to the Style Caption |

- Short/long pause adjustment is skipped while both are at their defaults (150 / 370 ms), preserving the model's natural pauses. When changed, interior silence runs (40 ms or longer; threshold = 1% of peak or 0.0005) are classified as short (< 280 ms) or long (≥ 280 ms) and replaced with the requested length (silence is filled with zeros). Leading and trailing silence are untouched.
- Audio processing runs on the raw render in this order: pauses → intonation dynamics → volume → pitch (rubberband) → speed (atempo) → trailing silence. Unchanged controls are skipped.
- Joy/anger/sadness/intonation instructions are appended to that card's Style Caption (or the voice's Style Caption when empty) separated by `。` before being sent to the model; the stored Style Caption is not modified. This works on models that accept `instructions` (standard v5, PDD); unsupported models ignore it.
- These values are part of the card inputs: stored in the project JSON and input-document JSON (`effects`), tracked by undo/redo, and included in the render signature. Changing effects invalidates previous results for bundles until regenerated.

---

## 7. Train (Speaker Inversion Training)

The **`Train`** tab (`学習`) builds a dataset from local audio/video, lets you review clips and transcripts, and trains a **Speaker Inversion** `.speaker.safetensors` speaker embedding with the standalone native Rust trainer `irodori-trainer.exe` (candle 0.11, safetensors; the base-model weights are not modified; no Python). Training is available **only from the GUI** — there is no CLI, HTTP API or MCP command/tool for dataset building or training.

<img src="images/en/07-train.png" alt="Train tab in English UI" width="500">

The tab is a two-pane layout under the top bar: the center pane stacks **Step 1** (dataset creation) and **Step 3** (training), and the right panel (`train_clips_panel`, default `480 px`, resizable `340–760 px`) holds **Step 2** (clip & transcript review).

### 7.1 Step 1 — Source audio/video → Auto-build dataset

- **Name**: speaker name, required. Also used as the folder name `training/<slug>/` (characters other than letters/digits/`_`/`-` are dropped, whitespace becomes `_`, the result is trimmed to 48 characters and an empty result becomes `spk_<8 hex>`).
- **`+ Add files…`**: choose one or more audio/video files; dropping files onto the tab also adds them. Supported formats are the same as reference audio/video in 5.3 (audio: WAV/MP3/FLAC/OGG/M4A/AAC/Opus/WMA etc.; video: MP4/MKV/MOV/AVI/WebM/M4V/WMV/FLV/TS/MPG/MPEG etc.). Paths already in the list are not added again (case-insensitive on Windows). Each row has `↑` / `↓` / `×`; **`Clear all`** empties the list.
- **`Open existing dataset…`**: loads a saved `dataset.json` (initial folder `training/`) and restores the name, model, Style Caption, clips and the last output path.
- **`Extract vocals only (remove music/BGM)`** (default **ON**): runs the Mel-Band-RoFormer vocal-extraction circuit (5.3) for each source file instead of plain FFmpeg normalization.
- **`Remove residual noise/reverb (RE-USE)`** (default **OFF**): after VAD slicing, enhances the valid clips in 32-clip `-o <dir>` batches with `speech.exe enhance --device <first GPU> --chunk-size-in-seconds 30` (on the active runtime — `runtime/speech-cuda/` when CUDA is selected; falls back to `runtime/speech/speech.exe` on Vulkan and then CPU if the runtime reports an unsupported op).
- **`VAD slicing options`** (collapsible, Silero VAD via `speech.exe vad --split`):

| Option | Default | GUI range |
|---|---:|---|
| `Minimum speech (ms)` | 250 | 100–5000 |
| `Maximum speech (s)` | 15.0 | 2.0–25.0 |
| `Minimum silence (ms)` | 300 | 100–3000 |
| `Padding before/after (ms)` | 150 | 0–1000 |

- **`Auto-build dataset (isolate → slice → transcribe)`** is enabled when a name is set, at least one file is added and no job is running. The top bar shows progress and a **Stop** button. The pipeline:
  1. Creates `training/<slug>/clips/` and `work/` (existing files in `clips/` for the same folder are removed) and clears `work/`.
  2. Vocal extraction (if ON) or FFmpeg normalization (if OFF) → `work/clean_<n>.wav`.
  3. Silero VAD splits each clean file into speech clips; only clips of **1.0–25.0 s** are kept and copied to `clips/clip_0001.wav`, `clip_0002.wav`, … (duration measured from the WAV header).
  4. RE-USE enhancement (if ON) replaces those clip files with the enhanced ones.
  5. ReazonSpeech v2 transcribes the clips in batches of 16 (`speech.exe asr <model> --format json --device auto`; `runtime/speech-cuda/speech.exe` is preferred when present) and fills each clip's `text`; clips with non-empty text are enabled.
  6. Removes `work/` and writes `training/<slug>/dataset.json`.
- The pipeline looks for the Silero VAD, ReazonSpeech v2 and RE-USE GGUFs recursively under `models/` (`models/sakasegawa--silero-vad-GGUF*`, `models/sakasegawa--reazonspeech-nemo-v2-GGUF*`, `models/sakasegawa--NVIDIA-NemotronLabs-RE-USE-GGUF*`); if not found it passes the fallback names `silero-vad` / `reazonspeech-v2` / `re-use` to `speech.exe` with `SPEECH_MODEL_DIR=<root>/models`. They are not downloaded by the app.
- **Stop** terminates the running `speech.exe` immediately and removes `work/`.
- If no clip of 1.0–25.0 s is produced, the pipeline fails with `有効な発話クリップが見つかりませんでした（1～25秒）。`.

### 7.2 Step 2 — Review & edit clips and transcripts (right panel)

- Header `2. Review & edit clips and transcripts`, then `Clips: N (M enabled / S s total)` — **green** at ≥ 120 s enabled, **orange** below 60 s, normal color otherwise.
- Buttons: **`Save dataset`** (writes `training/<slug>/dataset.json` with the current Name, model, Style Caption and clips), **`Select all`** (enables every clip that has text), **`Clear selection`** (disables all), and the small `■` button (stops audio preview playback).
- Each clip card: enable checkbox, `#index`, `▶` (preview), duration in seconds, right-aligned `×` (delete), and a 2-row wrapping multiline `TextEdit` for the transcript. Fixing empty or wrong transcripts here improves training quality (1–2 minutes of enabled speech or more recommended).
- Edits in the panel apply to the in-memory dataset immediately; `dataset.json` is written by **`Save dataset`**, when training completes, and when `Auto-build dataset` completes.

### 7.3 Step 3 — Speaker Inversion training

- **Models**: base model selector (the 9 catalog models, plus **`Local .gguf…`**). Defaults to the default model (`irodori-tts-v5:q5_k`) when it is downloaded, otherwise to the first downloaded model in catalog order (F16 when only F16 is downloaded).
- **Style Caption (optional)**: free text stored in `dataset.json`.
- Hyperparameters (GUI ranges):

| Setting | Default | GUI range |
|---|---:|---|
| `Tokens` | 16 | 4–64 |
| `Training steps` | 600 | 50–10000 |
| `Learning rate (lr)` | 0.01 | 0.0001–0.1 |
| `Batch size` | 4 | 1–16 |
| `Seed` | 0 | 0–999999 |

  (`irodori-trainer.exe` also clamps tokens to 1–128 and batch size to 1–32 internally.)
- **Initial `.speaker.safetensors` to resume from (optional)**: continued-training checkpoint; its shape must match (the same `Tokens` value gives the same `[tokens, speaker_dim]` shape).
- **`Auto-register as a voice when finished`** (default **ON**): after training, compiles the `.speaker.safetensors` into a `.gguf` voice on CPU and adds it to `voices/index.json` (it then appears in the Voices tab and the Audio voice list).
- **`Start training`** is enabled when at least one clip is enabled with non-empty text and no job is running. While running, a `中止` button is shown next to it (the label is not translated and reads `中止` in every UI language); the top-bar **Stop** button also requests the same stop.
- Progress line: `Device / Step n/N / Loss / Avg / it/s` (from the trainer's stdout lines `train-device:`, `train-stage:`, `train-step:`).
- Flow: enabled clips with text → CPU `speech.exe voice` pre-encodes DACVAE latents into `training/<slug>/latents/<clip id>_<hash12>.gguf` (reused when the clip/model content hash matches) → the loaded TTS model is unloaded to free GPU VRAM → `training/<slug>/train_job.json` is written and `irodori-trainer.exe --job <train_job.json>` is started → on success `output_safetensors` is stored in `dataset.json`.
- Output: `training/<slug>/<slug>.speaker.safetensors` — safetensors, dtype `F32`, a single tensor **`speaker_embedding`** of shape `[tokens, speaker_dim]`. It is saved every 250 steps, at the end, and on a graceful stop.
- **`中止` / Stop**: the app writes `training/<slug>/train_job.stop`; the trainer saves the current embedding and exits with `train-stopped:saved` (shown as `学習を途中保存しました`). If it has not exited after 15 s, the process is killed.
- After training the result path is shown next to `学習結果:` with a `フォルダを開く` button.
- **`irodori-trainer.exe`** is not shipped in the repository: build it from `trainer/` (`cd trainer && cargo build --release --features cuda`; without `--features cuda` it is a CPU-only trainer) and place `irodori-trainer.exe` next to `irodori-rust.exe` (search order: `<root>/irodori-trainer.exe`, the folder of the running `irodori-rust.exe`, `trainer/target/release/irodori-trainer.exe`). Missing → `irodori-trainer.exe が見つかりません（アプリと同じフォルダに配置してください）。`.
- The trainer is a separate crate (`candle-core` / `candle-nn` 0.11, `safetensors` 0.5): it loads the GGUF weights frozen, reads the latent GGUF files written by `speech.exe voice`, optimizes only a `[tokens, speaker_dim]` speaker variable (`speaker_embedding`) with AdamW and a flow-matching loss, and writes the safetensors file. It does not fine-tune the base model.

### 7.4 Dataset files (`training/<slug>/`)

```text
training/<slug>/
├── dataset.json          Dataset (schema below)
├── clips/clip_0001.wav…  Sliced clips (1.0–25.0 s)
├── latents/              Cached DACVAE latent GGUFs for training
├── train_job.json        Job file written before the trainer starts
├── train_job.stop        Graceful-stop request file
└── <slug>.speaker.safetensors   Training output
```

`dataset.json`:

```json
{
  "name": "話者A",
  "dataset_dir": "training/話者A",
  "model_id": "irodori-tts-v5:f16",
  "style_caption": "",
  "clips": [
    {
      "id": "clip_0001",
      "wav_path": "training/話者A/clips/clip_0001.wav",
      "duration": 4.2,
      "text": "おはようございます。今日はいい天気ですね。",
      "enabled": true
    }
  ],
  "output_safetensors": null
}
```

- After training, `output_safetensors` holds the path of the last trained `.speaker.safetensors`.

---

### 7.5 LoRA training (`LoRA training` tab)

The **`LoRA training`** tab (`LoRA学習`) fine-tunes the frozen v5 model on the same single-speaker dataset (open the `dataset.json` built in the Train tab with **Open existing dataset…**) and writes a **merged GGUF** you can synthesize with immediately. Per-clip **Voice caption** / **Style caption** candidate fields (one candidate per line, optional) are edited in the Train tab clip panel; they feed the official `voice_captions` / `style_captions` lists.

**Fields:** dataset (`Open existing dataset…`), base model (`Models`, standard models only — selecting a LoRA output as the base is not supported), output name (empty = dataset name), **LoRA preset** — the official `lora_target_modules` presets: `diffusion_attn` = 12 blocks × 15 attention tensors = 180 targets / `diffusion_attn_mlp` = 216 / `all_attn` = 360 modules (DiT attention 180 + both latent encoders' attention 80 + pretrained text/caption backbone attention `attn.Wqkv`/`attn.Wo` 100) / `diffusion_full` = 365 (AdaLN + timestep MLP + in/out projections) / `adaln` / `conditioning` / `all_attn_mlp` / `all_linear` / `speaker_attn_mlp` / `pretrained_backbone_attn` / `pretrained_backbone_attn_mlp`, rank `r` (default 16), `alpha` (default 32), learning rate (default 0.0001), steps, batch size, gradient accumulation (effective batch = batch × accumulation), warmup/stable steps and min LR scale (WSD schedule), seed, validation ratio (hold-out clips, `max(1, int(n × ratio))`) and validation interval, and a **Duration Predictor** checkbox (default on — trains all 36 `duration.*` tensors in full). The job JSON also carries the remaining official options with their yaml defaults: `optimizer: adamw` (or `muon` + `pretrained_text_encoder_optimizer`), `lora_dropout` 0.0, `lora_bias: none|all`, `save_every` 1000, `checkpoint_best_n` 5, `length_repeat` [[750, 4]], `length_bucket_enabled` true / `length_bucket_window_batches` 64, `voice_probability_with_reference` 0.25, `pretrained_text_encoder_lr` 1e-5, and `resume` (a checkpoint directory). `gradient_checkpointing: true` is rejected (not implemented natively; the official LoRA config uses false).

**What the trainer does (official `train_v5_small_lora.yaml` mechanism for mechanism):** per-clip `voice_captions` / `style_captions` candidates chosen per read (`Voice: `/`Style: ` prefixes, 256-token strict limit, shared caption backbone with separate caption/style projectors); `tag_dropout_text` stripping the annotation markup `[...]`/`<...>` (10%); official `sample_window` (whole clip 90% / random window 10%, 1500-frame ceiling) and `length_repeat` reads; same-speaker reference concatenation (whole sibling clips until the cumulative length reaches `uniform(ref_min, ref_max)`, clamped to `ref_max`, then `prepend masked mean token`); `draw_condition_dropout` with the identity-source choice (`voice_probability_with_reference`), voice/speaker/style/text dropout (style 0.3 on tag-tagged lines) and the independent duration dropout set; stratified logit-normal timesteps per micro-batch (clamped to [0.001, 0.999]); `LengthGroupedSampler` batches (epoch permutation, 64-batch windows sorted by length, shuffled batches and rows); `(loss / accumulation).backward()` with RF loss (utterance-mean masked MSE) + Duration Huber (δ = 0.1, weight 1.0) on `log1p(frames)`; official `optim.py` partition (AdamW parameter groups with the official weight-decay rule and backbone adapters at 1e-5, or Muon on 2-D matrices with AdamW for the rest), `clip_grad_norm_` 1.0 and FP32 master weights; WSD schedule; PEFT `lora_dropout` (training only) and `lora_bias: all` (every bias trained); validation in the official style (train=False dataset semantics: no tag dropout / length_repeat, stochastic windows, timesteps and noise, validation dropout profile) every `valid_every` steps and after the last step, weighted by rows. The live view shows device, step, RF loss/avg, Duration Huber/MAE, validation value, best step and speed.

**Checkpoints and output:** the run directory (`training/<slug>/lora_run/`) receives `checkpoint_NNNNNNN` every `save_every` steps (latest one kept), `checkpoint_best_val_loss_<step>_<loss>` for the best `checkpoint_best_n` validation losses, and `checkpoint_final`. Each checkpoint directory is a PEFT adapter (`adapter_model.safetensors` with `base_model.model.<module>.lora_A/B.weight`, `duration_predictor.modules_to_save.default.*`, trained biases when `lora_bias: all`; `adapter_config.json` with `bias`/`lora_dropout`/resolved `target_modules`), plus `config.json` (model/train/sampling), `irodori_lora_metadata.json` (`base_init`), `trainer_state.json` in the official `save_checkpoint` dict schema (`step`, `optimizer` state_dict with `state`/`param_groups`, `scheduler` `base_lrs`/`last_step`, `model_config`, `train_config`, `base_init`, `dataloader_state`, `runtime_state`) with the F32 tensor payload in `trainer_state.bin` — setting the job's `resume` to a checkpoint directory continues from it. On finish:
- `models/lora/<name>_lora.gguf` — the base GGUF with every targeted tensor rewritten as `W + (α/r)·B·A` (computed in FP32, written back in the original dtype), the trained `duration.*` tensors and any trained biases swapped in; metadata, tokenizer and codec tensors are untouched, so the merged model loads like any other model and appears in every model picker as `LoRA: <name>`.
- `training/<slug>/lora_adapter/` — the final weights as a PEFT-format export (same files as the adapter part of a checkpoint).

LoRA training uses the same `irodori-trainer.exe` as the Train tab and is **GUI only** — there is no CLI, HTTP API or MCP command for it. Progress can be stopped gracefully with **中止** (stop file + kill after 15 s). A quality gate (per-clip F0 / speaker-similarity display with one-click exclusion) is not implemented.

---

## 8. Reading Dictionary

The **Dictionary** tab manages local text → reading replacements.

<img src="images/en/05-dictionary.png" alt="Reading dictionary tab in English UI" width="500">

**What you see in the screenshot:** an explanation of tag handling at the top (`Replace written words with readings. Tags such as [...] and <soft> are preserved; the body text is replaced (including inside <soft>...</soft>). The original text is not modified.`), then the keyboard guide `Enter in Word → move to Reading (or register right away if both are filled). Enter in Reading → register and continue with the next entry. Click a word in the list to load it for editing.`, then **Word:** and **Reading:** input boxes with the **Add / Update** button. Three entries are registered in the screenshot (`桜 → さくら`, `日本 → にほん`, `明日 → あした`), each with a **Delete** button. Click a word or reading in the list to load it into the input boxes.

- **Enter in Word**: if both Word and Reading are filled, the entry is saved immediately; otherwise focus moves to the Reading box.
- **Enter in Reading**: registers the entry (requires both fields; an error message is shown if either is empty), clears both boxes and returns focus to Word for the next entry.
- **IME**: Enter is ignored while Japanese IME conversion is in progress (non-empty preedit) and on the frame of an IME commit, so confirming a conversion does not submit the form.
- **Add / Update**: enter **Word** (≤100 chars) and **Reading** (≤200 chars) on one line. An existing word is overwritten; a status message reports registration or update. Validation rejects empty fields, newlines, Word over 100 characters or Reading over 200 characters.
- **Click to edit**: clicking a word or reading in the list loads that pair into the input boxes and focuses Reading.
- **Delete**: press the **Delete** button in the row.
- Stored in `config/reading_dictionary.json` as a JSON object: `{"word": "reading", ...}`.

### Application rules

- Replacements apply to the **spoken text outside tag tokens**. In other words, tag markup such as `[calm]`, `<soft>`, and `</soft>` is never broken, but text **inside** `<soft>…</soft>` is normal spoken text and **is** replaced.
- Longer entries match first (longest match).
- The card text itself is not modified; the dictionary is applied only during generation.
- Generate this line, Generate all, Split, generate & join, and signature checks all use the same applied text.
- Whether the dictionary is enabled is stored in the script JSON as `dictionary_enabled` (default `true`). The GUI has **no direct ON/OFF checkbox** for it on screen — it defaults to `true` (enabled), and loading an input document adopts that document's `dictionary_enabled` value (it can also be set via MCP `create_script` / `update_script` arguments).

---

## 9. Input Data Save / Load

You can save and load **only the script inputs** as JSON (no generated results or audio paths).

### 9.1 Save

Press **Save input data…** in the Editor toolbar and choose a file (default name `入力データ_YYYYMMDD.json`). The dialog opens in the workspace-relative `outputs/text` folder (created automatically if missing).

```json
{
  "format": "irodori-input",
  "version": 1,
  "generation": {
    "steps": null,
    "duration_scale": 1.0,
    "seed": null,
    "cfg_scale_text": 3.0,
    "cfg_scale_speaker": 5.0,
    "cfg_scale_voice": 3.0,
    "cfg_scale_style": 5.0,
    "cfg_scale_tag": 5.0,
    "cfg_guidance_mode": "independent",
    "cfg_min_t": 0.5,
    "cfg_max_t": 1.0,
    "cfg_min_t_voice": 0.7,
    "cfg_min_t_style": 0.7,
    "cfg_min_t_tag": 0.7,
    "sway_coeff": -1.0,
    "seconds": null,
    "speaker_kv_scale": null,
    "truncation_factor": null,
    "rescale_k": null,
    "rescale_sigma": null
  },
  "dictionary_enabled": true,
  "cards": [
    {
      "text": "[calm]こんにちは。",
      "voice_id": "voice id",
      "voice_name": "voice name",
      "style_caption": "",
      "continuation": false,
      "speed": 1.0,
      "silence": 0.0,
      "effects": {
        "volume": 1.0,
        "pitch": 1.0,
        "intonation": 1.0,
        "short_pause_ms": 150.0,
        "long_pause_ms": 370.0,
        "joy": 0.0,
        "anger": 0.0,
        "sadness": 0.0
      }
    }
  ]
}
```

### 9.2 Load

Press **Load input data…** and choose a JSON file (not allowed while a job is running; the dialog opens in `outputs/text` by default).

- The format/version (`irodori-input` / `1`), card count (1–1000), and all value ranges are validated strictly. Invalid files show an error and leave the current script untouched.
- If a card's `voice_id` is not among the registered voices, the card is left with no voice and shows "Unregistered voice (voice_name)" (stored in `missing_voice_name`). Choose a voice after loading.
- Loading replaces the current cards and clears results (Undo restores the pre-load state).
- File size limit: 8 MB.

---

## 10. Bundles (WAV / MP3 / ZIP)

The **Save combined WAV…** (`まとめWAV保存…`), **Save combined MP3…** (`まとめMP3保存…`) and **Save combined ZIP…** (`まとめZIP保存…`) buttons on row 2 of the Editor toolbar export all rendered lines together. WAV and MP3 produce one combined file; ZIP produces one WAV per card.

### 10.1 Requirements

Every non-empty card must satisfy all of the following:

1. A voice is selected
2. A result exists and its output WAV file is present
3. Status is not "Failed", "Queued", or "Generating"
4. The **signature** of the current inputs (text, voice, Style Caption, continuation, speed, silence, generation settings, dictionary-applied text, …) matches the signature recorded at generation time

If any card fails, the app reports "Line N has no audio for the current inputs…" and does not save (regenerate ungenerated or modified lines; results produced by older builds without a signature are also excluded).

### 10.2 Bundle WAV

- Choose the destination in the save dialog (default name `まとめ音声.wav`; `.wav` is appended when missing).
- Reads each card's WAV as mono f32 and concatenates in order. Different sample rates are linearly resampled to the first card's rate.
- Output is 24-bit PCM mono WAV. Excessively long output is rejected.
- The `.txt` sidecar setting does not apply to bundle WAV (ZIP only).
- **Gap between lines in bundle WAV** (`bundle_gap_seconds`, default 0.00 s) inserts the specified silence between lines; at 0.0 s lines are concatenated with only their own trailing silence.

### 10.3 Bundle MP3

- Choose the destination in the save dialog (default name `まとめ音声.mp3`; `.mp3` is appended when missing and normalized to `.mp3`).
- Cards are concatenated in order with the same linear resampling to the first card's sample rate as bundle WAV. `bundle_gap_seconds` (0–5 s) inserts silence between cards just like bundle WAV.
- The concatenated audio is then encoded as **one MP3 file** with FFmpeg `libmp3lame` using the MP3 quality settings below (even when `output_format` is `wav`).
- Sidecar `.txt` is not written for a combined MP3.

### 10.4 Bundle ZIP

- Choose the destination (default name `まとめ音声.zip`).
- The ZIP is uncompressed (Stored) and contains each card's WAV named by the filename pattern.
- When **Save text** is enabled in Settings, a same-named `.txt` (UTF-8 with BOM, original card text) is also stored for each WAV.
- Names use the pattern below; duplicates get `_001`, `_002`, … suffixes.

---

## 11. Export and File Names

- **Auto export**: when enabled (default), each finished line is copied to `outputs/exports/` (or the custom folder) in the format set by **Output format** (`output_format` in `config/settings.json`): `wav` (default) copies the rendered 24-bit PCM WAV as-is; `mp3` encodes it via FFmpeg `libmp3lame` using the MP3 quality settings below.
- **Filename pattern** (default `$連番$_$話者名$_$日付$`):
  - `$連番$`: line number, zero-padded to 3 digits starting at 001
  - `$話者名$`: voice name
  - `$テキスト$`: first 40 characters of the text without tags
  - `$日付$`: date as YYYYMMDD
- Invalid characters (`< > : " / \ | ? *` and control characters) are replaced with `_`; trailing dots/spaces are trimmed. Windows reserved names (CON/PRN/AUX/NUL/COM1..9/LPT1..9) get a leading `_`.
- Existing names get `_001`, `_002`, …; a base name whose `.txt` already exists is skipped.
- When **Save text** is enabled, a UTF-8 BOM `.txt` with the original card text is written beside the exported audio file (WAV or MP3). If a TXT with the same name exists with different content, the card shows "Generated, export failed".

---
### MP3 output and quality settings

- **Encoder**: every MP3 export uses FFmpeg **`libmp3lame`**. `ffmpeg.exe` is searched in the same order as other FFmpeg features (`IRODORI_FFMPEG`, `runtime/ffmpeg/bin/ffmpeg.exe`, `PATH`, `C:\Program Files\ffmpeg\bin\ffmpeg.exe`). Without FFmpeg or `libmp3lame`, MP3 export fails with an explicit error and never silently writes a WAV instead.

MP3 quality settings (`settings.json` keys shared by GUI and defaults for MCP / HTTP):

| Key (`settings.json`) | MCP / HTTP override key | Default | Allowed values | Effect |
|---|---|---|---|---|
| `mp3_mode` | `mp3_mode` | `vbr` | `vbr` / `cbr` / `abr` | VBR variable (`-qscale:a`), CBR fixed (`-b:a`), or ABR average (`-b:a` with `-abr 1`) |
| `mp3_bitrate_kbps` | `mp3_bitrate_kbps` | `192` | integer `8`–`320` (kbps) | Fixed bitrate in `cbr`, target average in `abr` (unused in `vbr`) |
| `mp3_vbr_quality` | `mp3_vbr_quality` | `0` | integer `0`–`9` | LAME VBR quality (`-qscale:a`): `0` highest quality (largest), `9` smallest file |
| `mp3_sample_rate` | `mp3_sample_rate` | `0` | `0` or `48000` `44100` `32000` `24000` `22050` `16000` `12000` `11025` `8000` | `0` = keep source sample rate; non-zero resamples (`-ar`) to that Hz |
| `mp3_channels` | `mp3_channels` | `1` | `1` / `2` | `1` mono (`-ac 1`) or `2` stereo (`-ac 2`) |
| `mp3_bit_reservoir` | `mp3_bit_reservoir` | `true` | boolean | LAME bit reservoir (`-reservoir 1` / `0`) |
| `mp3_joint_stereo` | `mp3_joint_stereo` | `true` | boolean | Joint stereo (`-joint_stereo`); passed to FFmpeg **only when channels = `2`** |

CBR bitrate steps and ABR bounds depend on the effective output sample rate (invalid combinations fail with an explicit error listing allowed values — never silently rounded):

| Effective sample rate | Allowed CBR bitrates (kbps) | Allowed ABR target range (kbps) |
|---|---|---|
| `48000`, `44100`, `32000` (also source ≥ 32 kHz when `mp3_sample_rate` = `0`) | `32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320` | `32`–`320` |
| `24000`, `22050`, `16000` | `8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160` | `16`–`160` |
| `12000`, `11025`, `8000` | `8, 16, 24, 32, 40, 48, 56, 64` | `8`–`64` |

- MP3 files are written with the Xing/LAME header (`write_xing` enabled), so decoded MP3 length equals the pre-encode audio duration (encoder delay and padding are trimmed by the decoder).
- Format-specific CLI / HTTP / MCP parameter names are listed in §14.1, §13.3 and §14.3 respectively.


## 12. Settings

Open **`Settings`** (`オプション設定`) in the left menu.

<img src="images/en/06-settings.png" alt="Settings tab in English UI" width="500">

**What you see in the screenshot**: `06-settings.png` is captured with **Output format** set to `MP3` and scrolled to the lower part of Settings (the UI scale shown is 110%; the fresh-install default is 125%). From the top edge the screenshot shows `Save text` (unchecked), `Gap between lines in bundle WAV` (`0.00 s`), `Pause between long-text chunks` (`0.00 s` and the **`0.30 s (official)`** button), **`Output format`** (`MP3`), the expanded **`MP3 audio quality settings`** panel (`Bitrate mode: VBR (variable bitrate, recommended)`, **`VBR quality: 0`**, `Sample rate: Keep source sample rate`, `Channels: Mono (1 ch)`, `Use bit reservoir` checked, `Joint stereo` checked but grayed out because Channels is mono, and the MP3 explanation), the **Local HTTP API** box (`Start the API server automatically when the GUI starts (127.0.0.1 only)` unchecked, `Port: 9880`, **Start API server** enabled, **Stop API server** grayed out, `API server stopped`, then the authentication / Host / Origin note and the endpoint list), and **Save settings** / **Unload model from memory** with the device note. Above the scroll position are `Language`, `Device`, `Lightweight decoder (for PDD)`, `Color theme`, `UI scale`, `Auto export`, `Save location` and `File name pattern`.

| Setting | Default | Description |
|---|---|---|
| Language | `Japanese` | `日本語` / `English` / `简体中文` / `繁體中文` / `Français` / `Español`. Applied immediately and saved to `config/settings.json` |
| Device | `auto` (GPU first) | `Auto (GPU first)` / `GPU` / `CPU` / detected device names. `auto` and `gpu` prefer the discrete GPU with the largest total memory, then an integrated GPU, then CPU |
| Lightweight decoder (for PDD) | Standard (original decoder) | `Standard` / `Fast (balanced)` (`w768-48k`) / `Fastest (ultra-light)` (`w384-48k`). Only effective on models that support it (PDD series) |
| Color theme | `light` (shown as `Light`) | `Light` / `Dark` / `System` (`light` / `dark` / `system`); applied immediately |
| UI scale | 125% | 100% / 110% / 125% / 150%; applied immediately. Changes text, icon and spacing size; lower it on small screens or when content overflows |
| Auto export | ON | Export rendered audio to the export folder after generation, in the Output format (`wav` copy or `mp3` encode) |
| Custom output folder | OFF | When ON, choose an absolute folder; changes the export destination |
| File name pattern | `$連番$_$話者名$_$日付$` | Editable when Custom pattern is ON |
| Save text | OFF | Write a matching `.txt` beside exported WAVs and inside ZIPs |
| Gap between lines in bundle WAV | 0.00 s | 0.00–5.00 s. Silence (in seconds) inserted between lines in bundle WAVs saved from the GUI and in GUI **Save combined MP3…**; also used as the default `gap_seconds` of MCP `export_bundle` (WAV and MP3, not ZIP) |
| Pause between long-text chunks | 0.00 s | 0.00–2.00 s. Silence inserted between chunks when long text is split (`chunk_pause_seconds`, default `0.0` = direct join; 0.3 = official preset). The **`0.30 s (official)`** button sets 0.30 s |
| Output format (`出力形式`) | `WAV (24bit PCM)` | `WAV (24bit PCM)` (`wav`) or `MP3` (`mp3`). Default format for auto-export and MCP `synthesize`; saved to `config/settings.json` `output_format` |
| Bitrate mode (`ビットレート方式`) | `vbr` | MP3 only. `VBR (variable bitrate, recommended)` / `CBR (constant bitrate)` / `ABR (average bitrate)` (`mp3_mode` = `vbr` / `cbr` / `abr`) |
| Bitrate (`ビットレート`) | `192 kbps` | MP3 `cbr` / `abr` modes. In `cbr`, combo lists only valid CBR steps for the current sample rate (auto-snaps to a valid step when sample rate changes); in `abr`, numeric input 8–320 kbps (`mp3_bitrate_kbps`) |
| VBR quality (`VBR 品質`) | `0` | MP3 `vbr` mode. Numeric input 0–9 (`mp3_vbr_quality`); `0` = highest quality, `9` = smallest size |
| Sample rate (`サンプリングレート`) | Keep source rate (`0`) | MP3. `Keep source sample rate` (`0`) or `48000` / `44100` / `32000` / `24000` / `22050` / `16000` / `12000` / `11025` / `8000` Hz (`mp3_sample_rate`) |
| Channels (`チャンネル数`) | `Mono (1 ch)` (`1`) | MP3. `Mono (1 ch)` (`1`) or `Stereo (2 ch)` (`2`) (`mp3_channels`) |
| MP3 options: Use bit reservoir / Joint stereo | ON / ON | Checkboxes `Use bit reservoir` (`mp3_bit_reservoir`) and `Joint stereo` (`mp3_joint_stereo`). **Joint stereo is enabled only when Channels = `2`** (grayed out for mono) |
| Local HTTP API auto-start (`Start the API server automatically when the GUI starts (127.0.0.1 only)`) | OFF | Start the HTTP API on `127.0.0.1` when the GUI launches |
| Port | 9880 | 1024–65535. Stop/start the server (or restart the app) after changing |

- **Save settings** writes `config/settings.json` (changes are also auto-saved).
- **Unload model from memory** frees the loaded model (not allowed while generating); it reloads on the next generation.
- **Local HTTP API** shows Start/Stop buttons and the running status.
- Device and lightweight decoder take effect on the next model load; the theme applies immediately.
- Language switches the whole UI immediately and is saved; Chinese UI uses Windows CJK fonts (Microsoft YaHei / Microsoft JhengHei) and Segoe UI Symbol for icons when available (falls back to Zen Maru Gothic otherwise).

---

## 13. Local HTTP API

Start/stop from **Settings → Local HTTP API** in the GUI, or run:

```powershell
.\irodori-rust.exe serve --host 127.0.0.1 --port 9880
```

- **Loopback only**: binding is restricted to `127.0.0.1` / `localhost` / `::1`. The GUI always binds `127.0.0.1`.
- **Authentication**: every request requires the per-start token (shown in **Settings → Local HTTP API** with a Copy button and printed by `irodori-rust serve`). Send `Authorization: Bearer <token>` (OpenAI-style) or `X-Irodori-Token: <token>`. Missing or invalid token → HTTP 401. `Host` must be a loopback host (`127.0.0.1` / `localhost` / `[::1]`, optional port), and `Origin`, when present, must be a local `http://` origin → otherwise HTTP 403. The token is regenerated on every server start and is not stored in settings.
- Stop with `Ctrl+C` or the GUI's **Stop API server** button.
- Requests share the model engine with GUI generation and are processed serially (concurrent requests wait).
- API synthesis does not use scripts, auto-export, or the reading dictionary; it returns audio bytes directly. If a model is missing, the first request attempts an automatic download.

### 13.1 Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/` | Endpoint summary (plain text) |
| GET | `/healthz` / `/health` | Health JSON |
| GET | `/devices` | Device list |
| GET | `/v1/models` | 9 models (including F16) and download status |
| GET | `/v1/voices` | Registered voices |
| POST | `/v1/irodori/synthesize` | Native JSON request |
| POST | `/v1/audio/speech` | OpenAI-style JSON (`input`, `instructions`, `speed`, …) |
| POST | `/` | Synthesis (same parser as `/v1/irodori/synthesize`) |

### 13.2 GET responses

`GET /healthz`

```json
{
  "status": "healthy",
  "version": "1.0.4",
  "speech_cpp": "0.19.0",
  "models": "standard v5 / v5-MF / PDD-4 / PDD-2"
}
```

`GET /devices` returns `{"devices":[{"name":"Vulkan1","kind":"gpu","description":"NVIDIA GeForce RTX 5060 Ti","total_bytes":...,"free_bytes":...}, ...]}`.

`GET /v1/models` returns `{"object":"list","data":[...]}` where each item has `id`, `object`, `owned_by`, `name`, `steps`, `quant`, `size_bytes`, `fetched`, `supports_voice_design`, `supports_cfg`.

`GET /v1/voices` returns `{"object":"list","data":[{"id","name","model","style_caption","audio"}, ...]}`.

### 13.3 POST request (JSON)

- Body is a JSON object up to 1 MiB; `text` / `input` is 1–200,000 characters.
- `/v1/audio/speech` accepts `input` as an alias of `text` and `instructions` as an alias of `style_caption`.
- Fields inside an `irodori` object are used as fallbacks when absent at top level (`response_format`, `stream`, and `stream_format` are top-level only).
- Unknown fields are ignored.

| Field | Default | Description |
|---|---|---|
| `text` / `input` | required | Text to speak (1–200,000 characters) |
| `model` | `irodori-tts-v5:q5_k` | Model ID or local `.gguf` path (case-insensitive; shared alias resolver with MCP). Aliases: `irodori-tts-v5-small` / `irodori-tts-v5` / `v5` / `default` / `irodori` / `q5_k` / `q5` → Q5_K; `v5-mf` / `mf` / `irodori-tts-v5-small-mf` → MF; `pdd-4` / `pdd4` / `irodori-tts-v5-small-pdd-4step` → PDD-4; `pdd-2` / `pdd2` / `irodori-tts-v5-small-pdd-2step` → PDD-2 |
| `checkpoint` | none | Local `.gguf` checkpoint path (overrides `model`) |
| `voice` / `voice_id` / `speaker` | none | Registered voice ID or name (exact match). Uses its reference audio; if `model` is omitted uses the voice's model; if Style Caption is omitted uses the voice's style. `none` / `default` and OpenAI standard names (`alloy`, etc.) mean no reference. Unknown names → 400 |
| `reference_audio` / `ref_wav` | none | Reference audio or video file path, relative to project root or absolute. An array is accepted (more than one path is compiled together as `ref_wavs`). Non-WAV audio and video tracks are converted to WAV automatically at synthesis time. Missing file → 400 |
| `ref_wavs` | none | JSON array of multiple reference audio/video/`.gguf` paths, concatenated in order via `speech.exe voice` on CPU |
| `ref_embed` | none | Speaker Inversion embedding (`.speaker.safetensors`) path |
| `ref_normalize_db` | none | Target loudness in LUFS when compiling a reference, or `"none"` to keep the original loudness |
| `extract_voice` | none (auto by file type) | When cloning directly with `reference_audio` (without `voice` / `voice_id` fields), runs vocal separation to remove music/BGM before cloning; default when omitted is `true` for video files and `false` for audio files. When `voice` or `voice_id` is sent without `extract_voice`, the registered voice's reference audio is used and no vocal separation runs |
| `voice_caption` | none | Voice design from a caption. Cannot combine with reference audio (400). Not supported by v5-MF (400) |
| `style_caption` / `instructions` | none | Style Caption |
| `continuation_wav` + `original_text` | none | Continuation. Both required; empty `original_text` → 400 |
| `seed` | none | 0–9007199254740991 |
| `steps` / `num_steps` | model default | 1–120 |
| `seconds` | none | 0.5–60 |
| `duration_scale` | 1.0 | 0.5–2.0 |
| `cfg_scale_text` / `cfg_scale_speaker` / `cfg_scale_voice` / `cfg_scale_style` / `cfg_scale_tag` | 3 / 5 / 3 / 5 / 5 | 0–10 (standard v5 only) |
| `cfg_guidance_mode` | `independent` | `independent` / `alternating` |
| `cfg_min_t` / `cfg_max_t` | 0.5 / 1.0 | 0–1 (`min_t <= max_t`) |
| `cfg_min_t_voice` / `cfg_min_t_style` / `cfg_min_t_tag` | 0.7 | 0–1 |
| `sway_coeff` | -1.0 | -1–1.5 (used only when `t_schedule_mode` is `sway`) |
| `t_schedule_mode` | `linear` | `linear` / `sway` |
| `speaker_uncond_mode` | `mask` | `mask` / `noise` |
| `speaker_kv_scale` | none | 0.01–10 |
| `speaker_kv_min_t` | none | 0–1 |
| `speaker_kv_max_layers` | none | 1–12 |
| `truncation_factor` | none | 0.01–10 |
| `rescale_k` / `rescale_sigma` | none | 0.01–100, specify both together |
| `trim_tail` (or `keep_tail`) | `true` (i.e. `keep_tail: false`) | boolean; maps to speech.dll `keep_tail = !trim_tail` |
| `tail_window_size` / `tail_std_threshold` / `tail_mean_threshold` | 20 / 0.05 / 0.1 | 1–1500 / 1e-6–10 / 1e-6–10 |
| `max_seconds` | model limit | 0.5–60; disables auto-splitting and clamps output (10 ms fade-out) |
| `split_long_text` | `true` | boolean; auto-split text over the model limits |
| `max_ref_seconds` | no cap | reference audio cap (`<= 0` disables it) |
| `max_text_len` / `max_voice_len` / `max_style_len` | model limit / 256 / 256 | 1–4096; per-request token limits |
| `chunk_pause_seconds` | `settings.chunk_pause_seconds` | 0.0–2.0; silence between long-text chunks |
| `codec_decoder` | settings value | `original` / `w768-48k` / `w384-48k` |
| `device` | settings value | `auto` / `gpu` / `cpu` / device name |
| `speed` | 1.0 | 0.75–1.5; requires FFmpeg. **Must be 1.0 when `stream=true` (else 400)** |
| `response_format` | `wav` | `wav` (48 kHz 24-bit mono WAV), `pcm` (24-bit little-endian mono, headerless) or `mp3` (libmp3lame MP3, `audio/mpeg`; non-streaming only) |
| `stream` (aliases `stream_mode` / `streaming_mode`) | false | Phrase-level streaming |
| `stream_format` | none | `framed` prefixes each chunk with a 4-byte big-endian length |
| `mp3_mode` | `mp3_mode` from `settings.json` | MP3 only: `vbr` / `cbr` / `abr`. Accepted at top level or inside `irodori` |
| `mp3_bitrate_kbps` | `mp3_bitrate_kbps` from `settings.json` | MP3 `cbr`/`abr`: integer 8–320 kbps (CBR also checked against valid sample-rate steps). Top level or `irodori` |
| `mp3_vbr_quality` | `mp3_vbr_quality` from `settings.json` | MP3 `vbr`: integer 0–9 (else 400). Top level or `irodori` |
| `mp3_sample_rate` | `mp3_sample_rate` from `settings.json` | MP3: `0` (keep source) or one of `48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000` (else rejected). Top level or `irodori` |
| `mp3_channels` | `mp3_channels` from `settings.json` | MP3: integer `1` or `2` (else rejected). Top level or `irodori` |
| `mp3_bit_reservoir` / `mp3_joint_stereo` | from `settings.json` (`true` / `true`) | MP3: booleans. Top level or `irodori` |

Condition-specific CFG options are emitted only when their condition exists: `cfg_scale_speaker` / `speaker_*` are omitted without a speaker reference, `cfg_scale_voice_caption` / `cfg_min_t_voice_caption` when `voice_caption` is empty, and `cfg_scale_instructions` / `cfg_min_t_instructions` when the Style Caption is empty (so they no longer cause a speech.cpp `nothing for ... to guide by` error).

### 13.4 Non-streaming response

- Success: HTTP 200, `Content-Type: audio/wav` (when `response_format` is `wav`), `audio/pcm` (`pcm`) or `audio/mpeg` (`mp3`), `X-Sample-Rate` (output sample rate; for MP3 with `mp3_sample_rate != 0` this is the resampled rate, otherwise the source rate), `X-TTS-Seed: <seed used>`, `X-Irodori-Timings` (`stage=ms,...` for `model_load`, `reference_prepare`, `synthesize`, `chunk_XX`, `anchor_voice`, `join_chunks`, `post_process`, `total`), `Cache-Control: no-store`.
- Error: JSON `{"error": "..."}` with status 400 (invalid input), 413 (body too large), 404 (unknown path), or 500 (synthesis failure, etc.).

### 13.5 Streaming

With `"stream": true`, the text is split into phrases and synthesized/sent one phrase at a time.

- Phrase splitting: after `。！？!?；;\n` (including consecutive stops and closing quotes `」』”"`), after `、，,` when at least 6 characters from the phrase start (except before a digit), max 40 characters per phrase (prefer cutting at a space when hitting 40). Phrases without alphanumeric characters are dropped. Up to **128** phrases.
- With multiple phrases, `seconds` and `continuation_wav` are not allowed (400).
- Response: `HTTP/1.1 200 OK`, `Content-Type` normally `audio/wav` (`application/octet-stream` when `framed`, `audio/pcm` when pcm), `X-Sample-Rate`, `X-TTS-Segments` (phrase count), `X-TTS-Seed`, `Transfer-Encoding: chunked`.
- `wav` (not framed):
  - First chunk: 44-byte RIFF header + PCM24 data. With multiple phrases the RIFF size (bytes 4..8) and data size (bytes 40..44) are `0xFFFFFFFF`.
  - Later chunks: raw PCM24 frames without the 44-byte header.
- `pcm`: every chunk is headerless PCM24 frames.
- `stream_format: "framed"`: every chunk is prefixed with its 4-byte big-endian length (for `wav`, each chunk contains a complete WAV header).
- If the first phrase fails, a JSON error is returned before headers are sent. Later phrase failures terminate the stream.
- `response_format: "mp3"` is not supported with `stream: true` (returns HTTP 400 before synthesis: `response_format 'mp3' is not supported with stream=true.`). Use non-streaming (`stream: false`) for MP3. Invalid `response_format` values return HTTP 400 `response_format must be 'wav', 'pcm' or 'mp3'.`

### 13.6 Examples

```powershell
# Native API (reference audio, WAV)
curl.exe -sS -X POST http://127.0.0.1:9880/v1/irodori/synthesize `
  -H "Authorization: Bearer <token>" `
  -H "Content-Type: application/json" `
  -d '{"text":"[calm, measured narration]こんにちは。今日はいい天気ですね。","model":"irodori-tts-v5-pdd4:q8_0","reference_audio":"outputs/test_hello.wav","seed":42}' `
  -o out.wav

# Registered voice by name (OpenAI-compatible)
curl.exe -sS -X POST http://127.0.0.1:9880/v1/audio/speech `
  -H "Authorization: Bearer <token>" `
  -H "Content-Type: application/json" `
  -d '{"model":"irodori-tts-v5:q5_k","input":"おはようございます。","voice":"落ち着いた男性","instructions":"明るく","response_format":"wav"}' `
  -o speech.wav

# MP3 output (CBR 192 kbps)
curl.exe -sS -X POST http://127.0.0.1:9880/v1/irodori/synthesize `
  -H "Authorization: Bearer <token>" `
  -H "Content-Type: application/json" `
  -d '{"text":"こんにちは。","response_format":"mp3","mp3_mode":"cbr","mp3_bitrate_kbps":192}' `
  -o out.mp3
```

---

## 14. CLI Reference

```text
irodori-rust                       Launch the GUI (no arguments)
irodori-rust help | --help | -h    Show help
irodori-rust version | --version   Show version
irodori-rust devices               List available devices
irodori-rust models                List models and download status
irodori-rust pull <model_id>       Download a model (progress + SHA-256 verification)
irodori-rust synth ...             Synthesize once and save a WAV or MP3
irodori-rust serve [--host 127.0.0.1] [--port 9880]  Start the local HTTP API
irodori-rust --mcp                  Start the built-in MCP server over stdio
irodori-rust play <wav>            Preview via WASAPI/MCI (waits up to 10 s, then stops)
```

### 14.1 `synth` options

| Option | Default | Description |
|---|---|---|
| `--text <text>` | required | Text to speak |
| `--model <id>` | `irodori-tts-v5:q5_k` | Model ID, alias, or local `.gguf` path (case-insensitive; `f16` or `irodori-tts-v5:f16` selects standard full-size F16; `irodori-tts-v5-pdd4:f16` etc. select other F16 models. The voice's model wins when `--voice-id` is used) |
| `--out <path>` | `output.wav` | Output path. If `--format` is omitted, `.mp3` selects MP3 and `.wav` selects WAV; without an extension (or with other extensions) `settings.json` `output_format` is used. MP3 output normalizes the filename to `.mp3` when it does not end in `.mp3` |
| `--format <fmt>` | from `out` extension or `settings.json` `output_format` | `wav` or `mp3` — explicit output format (overrides extension and `settings.json`; invalid values exit with error) |
| `--mp3-mode <m>` | `settings.json` `mp3_mode` (`vbr`) | MP3 only: `vbr` / `cbr` / `abr` (case-insensitive) |
| `--mp3-bitrate <kbps>` | `settings.json` `mp3_bitrate_kbps` (`192`) | MP3 `cbr`/`abr`: integer kbps (validated against sample-rate rules at encoding) |
| `--mp3-vbr-quality <n>` | `settings.json` `mp3_vbr_quality` (`0`) | MP3 `vbr`: integer 0–9 |
| `--mp3-sample-rate <hz>` | `settings.json` `mp3_sample_rate` (`0`) | MP3: `0` (keep source rate) or one of the 9 supported MP3 sample rates |
| `--mp3-channels <n>` | `settings.json` `mp3_channels` (`1`) | MP3: `1` (mono) or `2` (stereo) |
| `--mp3-bit-reservoir <val>` | `settings.json` `mp3_bit_reservoir` | `1` / `true` / `yes` enables bit reservoir; other values disable it |
| `--mp3-joint-stereo <val>` | `settings.json` `mp3_joint_stereo` | `1` / `true` / `yes` enables joint stereo (only passed to FFmpeg for stereo output); other values disable it |
| `--device <name>` | `auto` | `auto` / `gpu` / `cpu` / device name |
| `--seed <n>` | none | Seed |
| `--steps <n>` | model default | Sampling steps |
| `--seconds <f>` | none | Fixed duration (seconds) |
| `--duration-scale <f>` | 1.0 | Duration scale (0.5–2.0) |
| `--style-caption <text>` | none | Style Caption |
| `--voice-caption <text>` | none | Voice design from caption (cannot combine with reference audio; not for v5-MF) |
| `--ref-wav <path>` | none | Reference audio **or video** file (voice cloning; video audio track is extracted automatically via FFmpeg) |
| `--extract-voice` / `--no-extract-voice` | auto | Force enable / disable vocal separation (BGM/music removal) on `--ref-wav` reference cloning. Default when omitted: `true` for video files, `false` for audio files |
| `--voice-id <id>` | none | Registered voice ID; inherits model, reference audio, and style (unless `--style-caption` is given) |
| `--continuation-wav <path>` | none | Preceding audio for continuation |
| `--original-text <text>` | none | Preceding text for continuation (used with `--continuation-wav`) |
| `--volume <f>` | 1.0 | Volume (0.0–2.0) |
| `--pitch <f>` | 1.0 | Pitch (0.5–2.0, FFmpeg rubberband) |
| `--intonation <f>` | 1.0 | Intonation (0.0–2.0) |
| `--short-pause <ms>` | 150 | Short pause (0–500 ms) |
| `--long-pause <ms>` | 370 | Long pause (80–2000 ms) |
| `--joy <f>` | 0.0 | Joy (0.0–1.0) |
| `--anger <f>` | 0.0 | Anger (0.0–1.0) |
| `--sadness <f>` | 0.0 | Sadness (0.0–1.0) |
| `--checkpoint <path.gguf>` | none | Local `.gguf` checkpoint (overrides `--model`; `--model` also accepts a `.gguf` path) |
| `--num-candidates <n>` | 1 | 1–32 candidates; outputs `<stem>_001.<ext>`, … (seed `+ 100000 * i`) |
| `--max-seconds <f>` | model limit | One-pass maximum (0.5–60; disables auto-splitting and clamps output) |
| `--split-long-text` / `--no-split-long-text` | enabled (`split_long_text = true`) | Auto-split text over the model limits |
| `--max-ref-seconds <f>` | no cap | Reference audio length cap (`<= 0` disables the cap) |
| `--max-text-len <n>` / `--max-voice-len <n>` / `--max-style-len <n>` | model limit / 256 / 256 | Per-request token limits (1–4096) |
| `--chunk-pause <f>` | `settings.chunk_pause_seconds` | 0.0–2.0; silence between long-text chunks (0.0 direct join, 0.3 official) |
| `--ref-wavs <path>...` | none | Multiple reference files (audio/video/`.gguf`), compiled in order on CPU |
| `--ref-embed <path>` | none | Speaker Inversion embedding (`.speaker.safetensors`) |
| `--ref-normalize-db <F\|none>` | model −16 LUFS | Reference loudness target; `none` keeps the original loudness |
| `--t-schedule-mode linear\|sway` | `linear` | Sampling time schedule (`linear` sends `sway_coeff = 0.0`) |
| `--sway-coeff <f>` | -1.0 | Sway coefficient (used with `sway`) |
| `--speaker-uncond-mode mask\|noise` | `mask` | Speaker unconditional branch mode |
| `--speaker-kv-scale <f>` / `--speaker-kv-min-t <f>` / `--speaker-kv-max-layers <n>` | unset | Speaker K/V options |
| `--trim-tail` / `--no-trim-tail` | `--trim-tail` | Trailing flat region trimming |
| `--tail-window-size <n>` / `--tail-std-threshold <f>` / `--tail-mean-threshold <f>` | 20 / 0.05 / 0.1 | Tail-trimming thresholds |
| `--show-timings` / `--no-show-timings` | on (`--show-timings`) | Print `[timings] stage=ms,...` after synthesis |

- Default (WAV) output is 24-bit PCM mono WAV (sample rate depends on the model, normally 48000 Hz). With `--format mp3` or `.mp3` in `--out`, output is MP3 encoded via FFmpeg `libmp3lame` using the MP3 quality settings (which require FFmpeg).
- On success WAV prints `Saved: <path> (seed=..., device=..., sample_rate=... Hz)`; MP3 prints `Saved: <path> (mp3, mode=..., bitrate=... kbps, vbr_quality=..., sample_rate=... Hz, channels=..., seed=..., device=...)`. Invalid CBR/SR combinations exit non-zero with the list of allowed bitrates and write no MP3 file. Unless `--no-show-timings` is passed, a `[timings] stage=ms, ...` line follows each candidate (`model_load`, `reference_prepare`, `synthesize`, `chunk_XX`, `anchor_voice`, `join_chunks`, `post_process`, `total`).
- CLI `synth` does not apply the reading dictionary, speed, trailing silence, auto-export, or bundles (voice effects `--volume`…`--sadness` are applied).
- The lightweight decoder comes from `codec_decoder` in `config/settings.json`.
- If a model is missing, the CLI attempts an automatic download without progress output; running `pull` beforehand is recommended.

### 14.2 Examples

```powershell
.\irodori-rust.exe devices
.\irodori-rust.exe models
.\irodori-rust.exe pull irodori-tts-v5:q5_k
.\irodori-rust.exe synth --model irodori-tts-v5:q5_k `
  --text "[calm, measured narration]こんにちは。今日はいい天気ですね。" `
  --seed 42 --out outputs/hello.wav
.\irodori-rust.exe play outputs\hello.wav
```

### 14.3 MCP server

`irodori-rust.exe` includes a built-in **Model Context Protocol (MCP)** server so AI agents can inspect and operate the app programmatically (implementation: `src/mcp.rs`). It exposes **25 tools** covering model management, voice registration/editing/deletion, voice design, speech synthesis (single lines and whole scripts), bundle export (WAV / ZIP), the reading dictionary, and application settings.

#### 1. Architecture and basic behavior

- **Transport**: standard input/output (stdio) only, using **newline-delimited JSON-RPC 2.0 (one JSON object per line)**. It does **not** use the `Content-Length`-header framing used by some MCP stdio implementations. `stdout` carries only JSON-RPC response messages; log/diagnostic lines are never mixed into stdout (startup failures go to stderr).
- **Standalone process**: `--mcp` starts a dedicated server process without opening the GUI window (`speech.dll` itself is loaded lazily when `list_devices`, `get_status` or synthesis tools run). It can coexist with a running GUI as a separate process.
- **Shared workspace files**: settings (`config/settings.json`, `config/reading_dictionary.json`), voices (`voices/index.json` and `voices/<id>/`), scripts (`projects/<id>.json`), models (`models/`) and exports (`outputs/`) are the **same files used by the GUI and the local HTTP API**.
- **Lazy engine loading**: `speech.dll` and models are loaded when tools that need them are called. After a synthesis, the loaded model stays in memory, so subsequent syntheses with the same model skip reloading; switching to another model unloads the previous one first.
- **Sequential execution**: a single MCP process handles incoming lines one at a time. While a long tool call (model download, multi-card synthesis) is running, later requests are not answered until it finishes. Calls are **not** processed concurrently.
- **Language**: in MCP mode, message strings that go through the app's string table `t()` (argument/schema errors, engine errors, audio-processing and storage errors, default new-script names) are **fixed to English**, independent of `config/settings.json`'s `language`, and they do not change the GUI's language. Exceptions (values that intentionally stay Japanese) are listed precisely in **5.7**.

#### 2. Startup, shutdown and environment variables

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

#### 3. Registering with an MCP client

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

#### 4. Protocol specification

##### 4.1 Message format and request IDs

- One JSON value per line. **Batch requests** (JSON arrays) are accepted: the server returns an array of responses for the elements that produce responses, or **no response at all** if the batch contains only notifications. An **empty batch `[]`** returns a single JSON-RPC error object with code `-32600` (`Invalid Request: empty batch`).
- `"jsonrpc": "2.0"` is required. Non-object values or a `jsonrpc` value other than `"2.0"` get an `-32600` (`Invalid Request`) response with `id: null`.
- Messages **with an `id`** are treated as requests: they are processed and answered with the same `id` (string or number).
- **Messages without an `id` are treated as notifications: they are neither executed nor answered.** In particular, `{"jsonrpc":"2.0","method":"tools/call","params":{...}}` **without `id` never runs the tool and never returns anything** — always include an `id`.
- Any method starting with `notifications/` (including `notifications/initialized` and `notifications/cancelled`) is ignored regardless of whether `id` is present.

##### 4.2 Supported methods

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

##### 4.3 `initialize` response and protocol versions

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
      "version": "1.0.4"
    },
    "instructions": "Irodori-Rust-GUI MCP server for local Irodori-TTS v5 speech synthesis. ..."
  }
}
```

- `capabilities.tools.listChanged` is `false` (tool list never changes at runtime). `resources` and `prompts` capabilities are not advertised.

##### 4.4 Tool results vs. errors — the two distinct failure shapes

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

#### 5. Common data types and conventions

##### 5.1 Paths and `relative_path`

- Path arguments (`audio_path`, `out`, `reference_audio`, `continuation_wav`, ...) accept either an **absolute path** or a **path relative to the workspace root** (the `IRODORI_ROOT`/`root` folder, e.g. `outputs/hello.wav`). Both `\` and `/` separators work on Windows.
- Returned `path` fields are **absolute path strings** (separator style can mix `\` and `/` depending on how the path was joined).
- `relative_path` (forward-slash relative path from the workspace root) is added **only when the returned file path lies inside the workspace root**. If `out` points outside the workspace root, there is **no `relative_path` key** in the result. It is likewise omitted when `path` is `""` (unresolved model path in `list_models`).

##### 5.2 Specifying a model (`model` argument)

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

##### 5.3 `generation` object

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

##### 5.4 `effects` object (voice effects)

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

##### 5.5 Card input object (`cards` elements in `create_script` / `update_script`)

`cards` must be an array of **1–1000** objects (empty arrays and >1000 items fail schema validation).

| Field | Required | Type / constraint | Default when omitted |
|---|---|---|---|
| `text` | **yes** | string (max 100,000 chars). Inline tags are written in English, lower case, and are not read aloud: free-form `[...]` are delivery tags (how the following words are spoken; two or three comma-separated descriptors, e.g. `[calm, measured narration]`, `[shy, breathy]`) or event tags (a sound at that point, e.g. `[soft inhalation]`, `[pause]`, `[sharp gasp]`, `[soft breathy giggle]`); scoped tags are exactly the official seven `<whisper>` `<emphasis>` `<soft>` `<fast>` `<slow>` `<stress>` `<forceful>` (enclose the text they affect; nest; free-form tags may be inside; an open tag without its closing tag applies to the rest of the text). Scoped-tag problems are reported in `tag_issues` (warnings only). `""` is allowed at creation, but empty cards are skipped by bundle checks and rejected when explicitly selected by `ordinals`. | — |
| `id` | no | string of **exactly 32 alphanumeric characters** | auto-generated 32-hex-character UID |
| `voice_id` | no | string: a registered voice's **`id` or exact `name`**. If given non-empty, it is resolved and stored as the canonical voice `id`. Duplicate names fail — use the `id`. | `""` (unassigned) |
| `speaker_mode` | no | `"voice"` (registered voice, default) / `"none"` (unconstrained auto) / `"voice_caption"` (voice design from `voice_caption`) | `"voice"` |
| `model_id` | no | string: model id, alias, or local `.gguf` path used when `speaker_mode` is `"none"` or `"voice_caption"` (ignored for `"voice"`) | `""` (empty → default model) |
| `voice_caption` | no | string (max 2,000 chars): Voice Caption used when `speaker_mode` is `"voice_caption"` (voice-design-capable models only; rejected for v5-MF) | `""` |
| `style_caption` | no | string (max 2,000 chars; stored untrimmed as passed). Style layer (how the text is spoken: emotion, attitude, pace, volume, intonation, articulation; works with any voice source). Official examples (Japanese): `落ち着いた、淡々としたナレーション。中程度の速度と音量を保ち、明瞭に、一定のリズムで語る。` / `明るく親しみやすい、快活な話し方。弾むようなリズムで抑揚を豊かに使い、最後は丁寧に結ぶ。` (24 official examples in all — 14 Japanese, 10 English, collected from `docs/inference.md`, `skills/irodori-tts/`, `README.md`, etc.) | `""` (falls back to the voice's `style` at synthesis time) |
| `continuation` | no | boolean; **`cards[0]` is always forced to `false`** even if you pass `true` | `false` |
| `speed` | no | number (0.75–1.5) | `1.0` |
| `silence` | no | number (0.0–10.0), trailing silence seconds appended to this card's rendered audio | `0.0` |
| `effects` | no | `effects` object (5.4) | default `effects` |
| `filename` | no | string (card filename field, kept compatible with GUI cards) | `""` |

- Duplicate `id` values within `cards` fail with ``cards[i]: duplicate card id ...`` (`isError: true`). Passing a `voice_id` that matches **no registered voice** fails with ``cards[i]: Voice not found: ...`` (`cards` never leaves an arbitrary unknown `voice_id` string — only `""` or an existing registered voice's `id`).

##### 5.6 `Settings` return shape (differs from other tools)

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

##### 5.7 Exact language breakdown (what is English vs. Japanese)

| Field / message | Language returned in MCP mode |
|---|---|
| Schema validation errors and runtime error strings (`isError: true` `content[0].text`) | **English** — including engine, audio, and storage errors that go through `t()`. |
| Default script `name` when omitted in `create_script` | `"Untitled script"` (English). |
| `get_status` `engine.loaded_model` when no model is loaded | `"No model loaded"` (English). When a model is loaded: `"<model_id> @ <device>"` (e.g. `"irodori-tts-v5-pdd4:q8_0 @ Vulkan1"`). |
| Card `status` stored in scripts (and in `synthesize_script` `generated[].status`) | **Fixed Japanese strings** (shared data format with the GUI; not translated): `未生成` (not generated), `待機中` (queued), `完了` (done), `生成完了・書き出し失敗` (generated; export failed), `失敗` (failed), `停止` (stopped), and `中断（再生成できます）` (interrupted — produced when loading a script saved mid-run). MCP calls themselves normally produce `未生成`, `完了`, `生成完了・書き出し失敗`, or `失敗`. |
| `list_models` `name`, `group_label`, `size_label`, `description` | **Japanese** catalog literals returned verbatim (e.g. `"標準 v5（標準・Q5_K・おすすめ）"`, `"約 1.25 GB"`). `id`, `quant`, `steps`, etc. are unchanged. |
| Style Caption instructions auto-added by `effects` (joy/anger/sadness/intonation) | **Japanese** prompt text hard-coded in `store.rs` (`instruction_suffix`), sent to the model only; not shown as UI text. |
| Voice names, `style_caption`, script `name`, card `text` | Returned verbatim as stored/registered. |

#### 6. Complete reference for all 25 tools

Every tool validates `arguments` strictly against `inputSchema` from `tools/list` (`additionalProperties: false` on all objects). Missing required arguments, wrong types, out-of-range values, or unknown keys return **`isError: true`** with an English message in `content[0].text` and **run nothing**. Only an unknown tool **name** returns JSON-RPC error `-32602`.

- Descriptions below describe the **object obtained by parsing `result.content[0].text` as JSON** (for `get_settings` and `update_settings`, that JSON is the `Settings` object itself, without `ok`).
- Common **`voice` object** (returned by `list_voices` and inside `register_voice` / `update_voice` / `replace_voice_audio` results):
  `id` (string, 32 chars) · `name` (string) · `model` (string, canonical ID or `.gguf` path) · `revision` (int) · `sound_revision` (int) · `style_caption` (string) · `caption` (string, kept equal to `style_caption`) · `style` (string, effective Style Caption: `style_caption` if non-empty else `caption`) · `audio` (string, relative path such as `voices/<id>/<file>.wav` or a `.gguf` file) · `preview_audio` (string, relative path `voices/<id>/preview.wav` when a preview exists, else `""`) · `preview_audio_exists` (boolean, present when `preview_audio` is non-empty) · `avatar` (string, relative path or `""`) · `audio_exists` (boolean, whether the reference file exists on disk). If a voice record contains a `creation` field, it is included too.

##### 6.1 Status and devices (3 tools)

- **`get_status`** (read-only)
  - **Arguments**: none (`{}`).
  - **Returns**: `ok` (`true`), `server` (`{name: "irodori-rust", version: "1.0.4"}`), `workspace_root` (string), `speech_cpp_version` (string, or `null` if engine init failed), `engine` (see below), `settings` (full 30-field `Settings` object), `counts` (`{voices, models_total, models_fetched, scripts, dictionary_entries}` — `models_total` is `9` (`models::MODELS.len()`); `scripts` counts valid script JSON files readable in `projects/`), `catalog_error` (string or `null`).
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

##### 6.2 Models (3 tools)

- **`list_models`** (read-only)
  - **Arguments**: none.
  - **Returns**: `models` (9 items in fixed order: `irodori-tts-v5:f16` → `:q8_0` → `:q5_k` → `irodori-tts-v5-mf:f16` → `:q8_0` → `irodori-tts-v5-pdd4:f16` → `:q8_0` → `irodori-tts-v5-pdd2:f16` → `:q8_0`; short suffix written after the first full ID for readability), `catalog_error` (string or `null`).
    - Each item: `id`, `name` (Japanese), `group_label` (Japanese), `quant`, `size_label` (Japanese), `description` (Japanese), `steps` (int), `max_seconds` (float, `60.0`), `supports_voice_design` (bool), `supports_cfg` (bool), `supports_fast_decoder` (bool), `is_external_distill` (bool), `fetched` (bool), `partial_bytes` (int, size of `.partial` when downloading; `0` otherwise), `size_bytes` (int, actual file size when fetched else catalog expected size or `0`), `path` (absolute path, or `""` if unresolved), `relative_path` (only when `path` is non-empty and inside workspace root), `error` (only if this item failed to resolve).
  - **Notes**: `fetched` checks **file existence and size match** only (SHA-256 is not recomputed). When `catalog_error` is non-null, `isError` is still `false` and items report `fetched: false`.

- **`download_model`**
  - **Arguments**: `model` (**required**, string — model ID or alias).
  - **Returns**: `ok` (`true`), `model` (canonical ID), `downloaded` (bool, `!already_present`), `already_present` (bool, whether `fetched` was already true before the call), `path`, `relative_path` (when inside root), `size_bytes` (int, completed file size), `elapsed_ms` (int, wall-clock ms).
  - **Notes and constraints**:
    - Downloads **1.2–2.9 GB** synchronously (F16 full-size models are ~2.73–2.85 GB); **no response is sent until it completes**. Use a generous client timeout.
    - Resumes partial downloads from a `.partial` file via HTTP Range, and verifies **file size and SHA-256** (when `sha256` is present in the catalog) after download; on mismatch the `.partial` is deleted and `isError: true` is returned.
    - If a file of the expected size already exists, it is returned without downloading again (`already_present: true`, tiny `elapsed_ms`).

- **`delete_model`** (`destructiveHint: true`)
  - **Arguments**: `model` (**required**, string).
  - **Returns**: `ok` (`true`), `model` (canonical ID), `removed` (bool — `true` if the GGUF or `.partial` was deleted, `false` if nothing existed; `false` still returns `ok: true`, `isError: false`).
  - **Notes**: Resolves source path via the model catalog; catalog resolution failure returns `isError: true`. If the model is currently loaded in the MCP process (or in the GUI), Windows file locking can make deletion fail with an error; calling `unload_model` first (and closing the GUI) avoids lock failures.

##### 6.3 Voices (6 tools)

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

##### 6.4 Voice design (1 tool)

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
    - Reads a **fixed built-in Japanese sample sentence** (~50 chars); the sample text cannot be customized via an argument. WAVs are saved under `outputs/internal/<run_id>/voice_XX.wav`.
    - Seeds: when `generation.seed` is set, candidate `i` (0-based) uses `generation.seed + i * 100000`; otherwise random seeds are used (returned in each candidate's `seed`).
    - **Returned WAVs are not voices yet.** To keep a candidate, pass its `relative_path` (or `path`) as `audio_path` to `register_voice`.
    - Automatically downloads the model first if not yet downloaded.

##### 6.5 Single-line synthesis (1 tool)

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
    - FFmpeg is required when `pitch != 1.0`, `speed != 1.0`, reference audio is non-WAV (including video tracks), or MP3 output is selected (`pitch` requires rubberband; MP3 uses `libmp3lame`). Without FFmpeg (or without `libmp3lame` for MP3), returns `isError: true` without producing a partial MP3 file (internal WAVs under `outputs/internal/` remain).
    - **Existing `out` files are overwritten without confirmation.** Omit `out` to get an auto-generated non-colliding filename.

##### 6.6 Script (project) management (5 tools)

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

##### 6.7 Batch synthesis and bundle export (2 tools)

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

##### 6.8 Reading dictionary (3 tools)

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

##### 6.9 Settings (2 tools)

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

#### 7. How to use it (workflows, examples, coexistence with the GUI)

##### 7.1 Workflow A: prepare a voice and synthesize one line (quickstart)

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

##### 7.2 Workflow B: multi-speaker dialogue into one WAV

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

##### 7.3 File conflicts when running alongside the GUI (important)

The MCP server is a **separate process** that reads and writes workspace files directly on disk — it does **not** go through the running GUI's memory. Because of the GUI's autosave, the following happen (exact behavior from the GUI code):

| File touched | What happens if the GUI is open | Safe usage |
|---|---|---|
| `config/settings.json` (`update_settings`) | **Changes can be silently overwritten by the GUI.** The GUI holds `self.settings` in memory and writes the whole struct to `settings.json` when you change device, press Save settings, **or when script autosave runs** (`autosave_project` updates `last_project` and calls `persist_settings()`). The GUI never re-reads `settings.json` from disk while running. | **Close the GUI before calling `update_settings`**, then start the GUI to pick up the saved settings. |
| `projects/<id>.json` (`create_script`, `update_script`, `delete_script`, `synthesize_script`) | ① If you update/delete **the same script ID currently open in the GUI**, the GUI keeps its in-memory copy (screen does not refresh), and the next GUI edit triggers **`autosave_project` which overwrites the entire file on disk**, erasing MCP's text/result changes. ② **The GUI has no UI to browse/open saved scripts** (it only restores `last_project` from `settings.json` at startup), and **no MCP tool can change `last_project`** (`create_script` does not touch it). So a newly created script cannot be opened in the GUI through standard UI alone. | **Prefer doing MCP work with the GUI closed.** To open a newly created script in the GUI: close the GUI, write its `script_id` into `last_project` in `config/settings.json`, then launch the GUI. To update a script already referenced by `last_project`, restart the GUI after MCP finishes. |
| `voices/index.json` (and `voices/<id>/`) (`register_voice`, `update_voice`, `replace_voice_audio`, `delete_voice`) | The GUI loads the voice list into memory at startup. Voice changes made by MCP **do not appear in an already-running GUI**. Worse, if you then register/edit/delete any voice **in the GUI**, the GUI saves its stale in-memory list over `voices/index.json`, **erasing MCP's changes**. | Make voice changes with the GUI closed, or **restart the GUI** after MCP finishes and before doing voice operations in the GUI. |
| `config/reading_dictionary.json` (`set_dictionary_entry`, `delete_dictionary_entry`) | Same pattern: GUI loads the dictionary at startup. MCP changes won't appear in an open GUI, and editing entries in the GUI overwrites `reading_dictionary.json` with the GUI's in-memory map. | Apply dictionary changes with the GUI closed (or restart the GUI afterwards and avoid editing entries in the stale GUI before that). |
| `models/` (`download_model`, `delete_model`) | Model download/delete touches model files. Windows file locks can block deleting a model currently loaded by the GUI (or MCP). Two processes downloading the same model simultaneously would write to the same `.partial` file and corrupt it. | Run model downloads/deletes when the GUI is not loading/downloading the same model (especially close the GUI before `delete_model`). |

**Recommended rule of thumb**: use **either** the GUI **or** an MCP agent on the workspace at a time (close the GUI for unattended agent workflows — reading WAVs and synthesizing via MCP needs no GUI open). If you keep the GUI open, never edit the open script ID or change settings/voices via MCP without restarting the GUI before touching those items in the GUI.

##### 7.4 Other limits and operational notes

- **VRAM is not shared between GUI and MCP**: an MCP server loads its own `speech.dll` instance and keeps its own model in memory. Running synthesis in MCP while the GUI has a model loaded **loads a second model on the GPU and doubles model VRAM usage** (can cause OOM or load failures). Call `unload_model` or close the MCP client when idle.
- **Automatic model downloads**: `synthesize`, `synthesize_script` and `design_voice` download missing models automatically. Downloads have **no MCP progress notifications** — the response simply arrives after download + synthesis completes. Avoid blind retry loops that re-trigger multi-GB downloads on network or disk failures.
- **Difference from the HTTP API**: the local HTTP API (`serve` or GUI) does not apply card `effects` or the reading dictionary; **MCP `synthesize` supports `effects` and optional `apply_dictionary`**.
- **Disk usage / leftover files**: `synthesize` and `synthesize_script` leave intermediate files in `outputs/internal/<run_id>/` (raw WAVs, `_fx.wav` files, pitch/speed intermediates; `mcp.rs` does not clean them up — same as GUI). Old reference files replaced by `replace_voice_audio` and folders under `voices/<id>/` left by `delete_voice` also remain. Clean them manually if desired.
- **Path scope and security**: `script_id` (in `get_script`, `update_script`, `delete_script`, etc.) is restricted to **32 alphanumeric characters**, preventing directory traversal on script files. By contrast, **`audio_path`, `reference_audio`, `continuation_wav`, `out` accept any absolute or relative path** — an agent can read any local audio file readable by its Windows user and **overwrite any writable file path passed as `out`** (especially when specifying `out` for `synthesize` or `export_bundle`, which overwrite existing files). Configure `IRODORI_ROOT` and client permissions accordingly.
- **Process lifetime**: MCP handles requests on a single thread (`speech.dll` uses its own internal GPU/backend threads). If you leave the MCP process running with a model loaded, it keeps holding VRAM until `unload_model` is called or stdin closes.

##### 7.5 MCP troubleshooting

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

---

## 15. Data Locations and Environment Variables

### 15.1 Folder layout

```text
Irodori-Rust-GUI/
├── irodori-rust.exe          Executable (bundled)
├── irodori-trainer.exe       Speaker Inversion trainer (built from trainer/; not in the repository)
├── trainer/                  Standalone trainer crate (cargo build --release --features cuda)
├── md/                       Documentation (USAGE guides, images, changelog, release notes, benchmark report)
├── runtime/speech/           speech.cpp binaries (speech.exe / speech.dll / ggml*.dll; Vulkan/CPU)
├── runtime/speech-cuda/      speech.cpp binaries (CUDA; uses CUDA 13 runtime DLLs)
├── assets/
│   ├── fonts/                Zen Maru Gothic
│   └── tags.csv              Official Irodori-TTS tag list (autocomplete)
├── licenses/                 Third-party license notices
├── models/                   GGUF models (download destination)
│   └── vocal-extract/        Vocal-separation model (`melband_roformer_vocals_fp16_fused.onnx`) and ONNX Runtime (`ort/`), fetched on first vocal extraction
├── training/<slug>/          Train datasets (dataset.json, clips/, latents/) and .speaker.safetensors (gitignored)
├── voices/
│   ├── index.json            Registered voices
│   └── <voice_id>/           Reference WAVs / .gguf voices, preview.wav, avatar PNGs
├── projects/<project_id>.json  Scripts (cards, generation settings, results)
├── config/
│   ├── settings.json         Application settings
│   └── reading_dictionary.json  Reading dictionary
├── outputs/
│   ├── internal/<run_id>/    Raw generated WAVs (01.wav, 02.wav… / 01_c01.wav… / voice_XX.wav)
│   ├── exports/              Default auto-export folder
│   └── text/                 Script copies saved by **Save** (`<script name>.json`) and default folder for input-data dialogs
├── temp/                     Temporary files and reference caches (`ref_vocal_<hash>.wav`, `ref_norm_<hash>.wav`)
└── cache/                    Log folder
```

- Windows CJK fonts (Microsoft YaHei / Microsoft JhengHei) and Segoe UI Symbol are loaded from `%WINDIR%\Fonts` at runtime for Chinese text and icons; they are not bundled with the app.
- Portable use: close the app, copy the whole folder, and settings/voices/scripts/models move with it.
- Models, outputs, and scripts are excluded from Git via `.gitignore`.
- Deleting a voice removes it from `voices/index.json` but leaves `voices/<id>/` files in place; remove them manually if desired.

### 15.2 Environment variables

| Variable | Effect |
|---|---|
| `IRODORI_ROOT` | Override the workspace root (parent of `runtime/speech`, `models`, etc.) |
| `IRODORI_SPEECH_DIR` | Override the folder containing `speech.dll` / `speech.exe` (default: auto-selects `runtime/speech-cuda` or `runtime/speech`) |
| `IRODORI_FFMPEG` | Override the `ffmpeg.exe` path |

When unset, the app searches up to five parent folders of the executable for `runtime/speech/speech.dll`.

---

## 16. Troubleshooting

| Symptom | Check / action |
|---|---|
| GUI fails to start with an initialization error such as `speech.cpp を初期化できません` / `Could not initialize speech.cpp` | Ensure `runtime/speech/speech.dll` and `ggml*.dll` (and `runtime/speech-cuda/` on NVIDIA CUDA setups) exist with the expected layout. Move `runtime/speech` and `runtime/speech-cuda` with the exe |
| Model download fails | Check network, free disk space, and `curl.exe`. A leftover `.partial` resumes on retry. On SHA-256 mismatch the partial is deleted. Use Refresh in the Models tab |
| Generation says a model is not downloaded | Download it from the Models tab (check the voice's model). The CLI attempts automatic download |
| No GPU found / falls back to CPU | Pick a device explicitly in the top bar (e.g. `Vulkan1` or `CUDA0`), list devices with `irodori-rust.exe devices`, and update the Vulkan driver or the CUDA 13 runtime DLLs |
| `音声生成に失敗しました` / `Audio generation failed` | Read the error. Typical causes: model unavailable, missing reference audio, token limit, duration limit |
| "Text exceeds the model token limit (N tokens)" | Normally avoided by automatic splitting. If shown, an unsplittable long tag/segment is too large — shorten the text or tags |
| "Audio was truncated at the generation limit" | Shorten or split the text; review `seconds` if set |
| Continuation fails | Ensure the previous card is generated and its audio file still exists. Use Generate all to regenerate from the start |
| Speed change fails | FFmpeg is required. Put `ffmpeg.exe` on `PATH`, place it at `runtime/ffmpeg/bin/ffmpeg.exe`, or set `IRODORI_FFMPEG` |
| Voice design cannot generate | Check that the model is downloaded, is not v5-MF, and that Voice Caption and Name are filled in |
| Registering reference audio/video fails | Verify the clip is at least 0.2 s (there is no upper duration limit; multiple clips must total at least 0.5 s). Non-WAV (including video audio tracks) needs FFmpeg; video with no audio track is rejected (`No audio track found`). Avatars over 2 MB fail |
| Vocal extraction (removing BGM/music) is slow or fails | First use downloads the Mel-Band-RoFormer separation model (`melband_roformer_vocals_fp16_fused.onnx`, ≈ 472 MB) and ONNX Runtime GPU 1.32.0 into `models/vocal-extract/` with SHA-256 verification (CUDA Execution Provider when available, automatic CPU fallback); if CUDA inference fails on the first chunk it logs `vocal-warn: CUDA inference failed ... retrying on CPU` and retries on CPU. No input duration limit (the subprocess timeout is 30 minutes). Check your network connection and `ffmpeg.exe` (`PATH`, `runtime/ffmpeg/bin/ffmpeg.exe` or `IRODORI_FFMPEG`) |
| Avatar not shown | Use PNG or JPEG (WebP unsupported) within 2 MB |
| Bundle says "no audio for the current inputs" | Regenerate the listed lines (un-generated, edited, failed, or unsigned results) |
| Loaded input data shows "Unregistered voice" | Register the voice again or choose another voice for the card |
| No sound during preview | Check the default Windows playback device and volume (including SPDIF vs Speakers on 5.1 devices). Playback converts audio to 16-bit stereo and uses WASAPI, falling back to MCI on initialization failure. Starting another preview stops the previous one |
| Cannot connect to HTTP API | Start the server in Settings or run `serve`; check for port conflicts (default 9880). Binding is loopback only |
| HTTP API returns 400 | Read the `error` field. `response_format` must be `wav`/`pcm`/`mp3`, `speed` 0.75–1.5, `speed=1.0` with `stream=true`, `response_format` not `mp3` when `stream=true`, and `voice` must exactly match a registered name/ID |
| MP3 output fails | MP3 requires FFmpeg with `libmp3lame` (`PATH`, `runtime/ffmpeg/bin/ffmpeg.exe` or `IRODORI_FFMPEG`). Check stderr/`error` message: invalid `mp3_mode`/`mp3_channels`/`mp3_sample_rate` or CBR bitrate steps not valid for the target sample rate fail explicitly without writing an MP3. Match `--mp3-sample-rate` and `--mp3-bitrate` using the allowed values listed in the error |
| Streaming stops mid-way | A later phrase may have failed synthesis; retry non-streaming or reduce the number of phrases |
| Old results excluded from bundles / regeneration needed | Expected: the input signature no longer matches. Regenerate the lines |
| Text or UI is too large / overflows | Lower **UI scale** in Settings (100% / 110% / 125% / 150%). Model paths and export paths use ellipsis with the full text on hover |
| Chinese characters show as boxes or are missing | Chinese UI needs Windows CJK fonts: Microsoft YaHei (`msyh.ttc`) for Simplified Chinese and Microsoft JhengHei (`msjh.ttc`) for Traditional Chinese. Without them the app falls back to Zen Maru Gothic and some glyphs may not render |
| MCP client does not respond, or sends `Content-Length` headers and gets `Parse error` | MCP transport here is **newline-delimited JSON** (1 JSON per line, not `Content-Length` framing), and every request must have an `id` (missing `id` is treated as a notification and never answered). Flush stdin after each line (see **14.3 → 4 and 7.2**) |
| MCP tool returns `isError: true` or `synthesize_script` returns `ok: false` / `export_bundle` refuses lines | Schema/execution errors come back with `isError: true`; `synthesize_script` partial failures return `isError: false` with `ok: false` (`failed[]` has details); bundles refuse cards whose `signature` no longer matches. Changing settings/voices/scripts via MCP while the GUI is open can be overwritten by GUI autosave (see **14.3 → 4.4, 6.7, 7.3, 7.5**) |
| `irodori-trainer.exe が見つかりません（アプリと同じフォルダに配置してください）。` | `irodori-trainer.exe` is not included in the repository. Build it from `trainer/` (`cd trainer && cargo build --release --features cuda`) and place it next to `irodori-rust.exe` (or in `trainer/target/release/`) |
| Dataset creation stops with a VAD / ASR / enhance error | Check that the Silero VAD / ReazonSpeech v2 / RE-USE GGUFs are in `models/` and that `speech.exe` exists in `runtime/speech-cuda/` or `runtime/speech/`. RE-USE enhance falls back to `runtime/speech/speech.exe` (Vulkan) and then CPU if the runtime reports an unsupported op |
| Training stops early or shows no progress | `中止` / top-bar Stop requests a graceful stop; the run ends with `学習を途中保存しました` (partial embedding saved). Training unloads the loaded TTS model before it starts; check VRAM and free memory |

---

## 17. Limitations (v1.0.5)

- HTTP `response_format` supports `wav`, `pcm` and non-streaming `mp3` (no FLAC / OGG output; `mp3` cannot be used with `stream=true`). All MP3 export requires FFmpeg with `libmp3lame`. GUI `Save combined ZIP…` always stores WAVs (combined MP3 is saved directly as `.mp3`).
- No WebSocket streaming (HTTP chunked only).
- No continuous playlist playback and no "Save As" audio dialog.
- No UI to browse and open previously saved scripts (only automatic `last_project` restore and New script).
- Results generated by older builds (no signature) are excluded from bundles.
- No GUI checkbox to toggle `dictionary_enabled` (defaults to true; loaded input documents keep their value).
- Avatars accept PNG / JPEG only (max 2 MB).
- HTTP streaming does not support `speed` other than 1.0.
- The HTTP API does not apply per-card voice effects (volume, pitch, intonation, pauses, emotions); they apply in the GUI and CLI `synth` only.
- Deleting models or voices has no confirmation dialog (executes immediately).
- The built-in MCP server uses stdio transport only (newline-delimited JSON-RPC) and handles tool calls sequentially.
- CLI help and CLI-only messages are Japanese only (the GUI supports 6 UI languages).
- Chinese UI relies on Windows CJK fonts (Microsoft YaHei / Microsoft JhengHei); without them, some Chinese glyphs may not render (fallback to Zen Maru Gothic).
- Remaining engine-side differences require `speech.cpp` v0.19.0 extensions or the official PyTorch runtime (all Rust-side gaps are closed): dynamic PEFT LoRA adapter loading (`--lora-adapter`), the official 24 kHz LFM Fast Decoder swap for standard v5 / v5-MF, a 24-step piecewise `t_schedule_mode = "nonuniform"` grid, standalone Duration Predictor query, zero-roundtrip raw latent tensor I/O, Unigram rare-token splitting, GPU batched inference and SilentCipher audio watermarking. Static merged LoRA models converted to `.gguf` can be loaded via `--checkpoint` / `Local .gguf…`.
- Speaker Inversion training and dataset building are available only in the GUI `Train` tab (no CLI, HTTP API or MCP tool). Training requires `irodori-trainer.exe` built from `trainer/` (not included in the repository) and the Silero VAD / ReazonSpeech v2 / (when RE-USE is enabled) RE-USE GGUFs under `models/`. See 7.
- The trainer optimizes only the speaker embedding (`speaker_embedding`, shape `[tokens, speaker_dim]`); the base model weights are not modified. Resuming from an initial `.speaker.safetensors` requires the same `tokens` value.
- Starting training unloads the loaded TTS model from memory to free GPU VRAM.

---

## 18. License and Credits

- This project: **MIT License** ([LICENSE](../LICENSE))
- Inference engine: **nyosegawa / speech.cpp v0.19.0** (MIT, GGML / Vulkan / CUDA / CPU)
- Models: **Aratako / Irodori-TTS-v5-Small, v5-Small-MF** (MIT), **DeNA / Irodori-TTS-v5-Small-PDD-4step, PDD-2step** (MIT), GGUF conversion by **sakasegawa** (MIT)
- Font: **Zen Maru Gothic** (SIL OFL 1.1); Chinese UI and icons use Windows system fonts (Microsoft YaHei / Microsoft JhengHei / Segoe UI Symbol) loaded at runtime (not bundled)
- Audio processing: **FFmpeg** (LGPL build used from the system)
- Vocal separation: **Mel-Band-RoFormer vocals ONNX model** (`nyatori/mel-band-roformer-vocals-onnx`, FP16 fused-Attention conversion of `smank/mel-band-roformer-vocals-onnx` / `KimberleyJSN/melbandroformer`, MIT) on **ONNX Runtime GPU 1.32.0** (`Microsoft.ML.OnnxRuntime.Gpu.Windows`, MIT; CUDA Execution Provider with automatic CPU fallback), downloaded on first use
- Tag suggestions: **Aratako / Irodori-TTS** `docs/tags.csv` (MIT)
- Speaker Inversion trainer (`trainer/` → `irodori-trainer.exe`): **candle-core / candle-nn 0.11** (MIT OR Apache-2.0) and **safetensors 0.5** (Apache-2.0, Hugging Face); optional dataset-prep models via `speech.exe`: **Silero VAD** (MIT), **ReazonSpeech NeMo v2** (Apache-2.0), **NVIDIA NemotronLabs RE-USE** (CC-BY-4.0 / NVIDIA Open Model License)
- Rust crates: see `Cargo.lock`

See [licenses/THIRD-PARTY-NOTICES.md](../licenses/THIRD-PARTY-NOTICES.md) for details.

### Notice

- Do not clone or impersonate any person's voice without their explicit consent; do not generate deceptive speech or misinformation.
- Use of generated audio is your responsibility and must comply with applicable terms and laws.
