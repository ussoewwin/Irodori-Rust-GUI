# Irodori-Rust-GUI v1.0.4 — Official Irodori-TTS Parity, Custom Local GGUF, Multi-File Voice Cloning & Quality-First Long-Text Anchoring

## Overview

**Irodori-Rust-GUI** is a native Windows desktop voice studio for **Irodori-TTS v5**, written in **Rust** with **eframe / egui 0.38.1 (glow)**. It runs the local inference engine **speech.cpp v0.19.0** (GGML / Vulkan / CPU, plus a bundled CUDA FlashAttention build for NVIDIA GPUs, MIT License) through the C ABI of `speech.dll`, and is distributed under the **MIT License**.

- Release tag: **`v1.0.4`** (`main`, includes commits `71ad2de` through `0308e36` and release documentation)
- Previous tag: **`v1.0.3`** → commit `2f1358f2332cb75dcc1b9c0aeba91562c710a7fb` (unchanged)
- Version reported by the GUI top-bar badge, CLI `--version`, `--help`, HTTP `/healthz`, and MCP `serverInfo.version`: **`1.0.4`** (`Cargo.toml` / `Cargo.lock` package version is `1.0.4`)
- Bundled inference runtimes: `runtime/speech/` (Vulkan/CPU) and `runtime/speech-cuda/` (CUDA FlashAttention) — **unchanged from v1.0.3** (`speech.cpp` v0.19.0)
- Model weights (TTS GGUF files, vocal-separation ONNX model, ONNX Runtime) and CUDA 13 runtime DLLs are **not bundled** in the repository or source archives.

### Highlights since v1.0.3

- **Official sampling & CFG parity**: `t_schedule_mode` now defaults to `"linear"` (`sway_coeff = 0.0`) with `"sway"` opt-in; `duration_scale` accepts `0.5–2.0`; condition-specific CFG options are omitted whenever their condition is absent.
- **Full `speech.dll` option exposure**: `speaker_uncond_mode`, `speaker_kv_min_t`, `speaker_kv_max_layers`, `trim_tail` (`keep_tail = !trim_tail`), `tail_window_size`, `tail_std_threshold`, and `tail_mean_threshold` are wired across GUI, CLI, HTTP API, and MCP.
- **Speaker sources, multi-candidate generation & CPU voice compilation**: per-card `speaker_mode` (`voice` / `none` / `voice_caption`), `num_candidates` (`1–32`, `seed + 100000 * i`), CPU `speech.exe voice` compilation for multi-WAV references, `.speaker.safetensors` Speaker Inversion embeddings, and loudness control (`--ref-normalize-db` / `--keep-loudness`, including `"none"` in MCP), plus 15 s `preview.wav` retention for compiled `.gguf` voices.
- **Multi-file reference selection UI & voice replacement**: Voices tab adds `+ Add files…` appending across folders (case-insensitive dedup), drag-and-drop for audio/video/`.gguf`, manual `Add` / `Clear all`, an ordered queue showing per-file and total WAV duration (`↑` / `↓` / `×`), multi-file replacement for existing voices, relaxed multi-clip duration validation (`0.2–120 s` per clip, `1–120 s` total), and automatic selection of an already-fetched default model.
- **Quality-first long-text anchoring & official splitting**: clean 1st-generation-only chunk-1 anchoring (`2–12 s`, peak <= `0.95`, 10 ms fades, CPU `--keep-loudness`, `cfg_scale_speaker <= 3.0`, `speaker_kv_scale = None`), `seed + i` progression, configurable `chunk_pause_seconds` (`0.0 s` direct join / `0.30 s` official preset with 3 ms boundary fades), official `normalize_text` (via `unicode-normalization = "0.1"`), and quote/decimal/scope-aware `split_for_model_limits`.
- **Arbitrary local `.gguf` checkpoints**: `--checkpoint` / `checkpoint` and a GUI `"ローカル .gguf…"` picker across synthesis, voice registration, and voice design.
- **Reference/duration/token limits, timings & CLI/HTTP/MCP parity**: cumulative `max_ref_seconds` trimming (`<= 0` uncapped), `max_seconds` clamping with 10 ms fade-out, `max_text_len` / `max_voice_len` / `max_style_len` pre-checks, per-stage `StageTiming` reporting (CLI `[timings]`, HTTP `X-Irodori-Timings`, MCP `timings_ms`, GUI hover tooltip), full CLI flag parity, HTTP API text cap raised from 4,096 to 200,000 characters, and 6-language i18n coverage.

---

## Detailed Changes

### 1. Sampling Schedule (`t_schedule_mode`) & `duration_scale` Range

- Added `Generation.t_schedule_mode` defaulting to `"linear"` (`src/store.rs`, `src/engine.rs`).
- `Generation::effective_sway_coeff()` sends `sway_coeff = 0.0` (uniform grid) when `t_schedule_mode == "linear"`, and forwards `sway_coeff` only when `t_schedule_mode == "sway"`. This eliminates unintended Sway Sampling when using default settings.
- Expanded `duration_scale` validation range from `0.5–1.5` to **`0.5–2.0`** matching the official Irodori-TTS UI and CLI.
- All new `Generation` fields carry `#[serde(default)]` for backward compatibility with existing `projects/*.json`, `config/settings.json`, and portable `irodori-input` documents.

### 2. Conditional CFG Emission

- Updated `engine::build_options` (`src/engine.rs`) to emit condition-specific CFG and speaker parameters only when the corresponding condition is active:
  - `cfg_scale_speaker`, `speaker_uncond_mode`, `speaker_kv_scale`, `speaker_kv_min_t`, and `speaker_kv_max_layers` are omitted when `voice_name == "none"`.
  - `cfg_scale_voice_caption` and `cfg_min_t_voice_caption` are omitted when `voice_caption` is empty.
  - `cfg_scale_instructions` and `cfg_min_t_instructions` are omitted when `style_caption` is empty.

### 3. Full Exposure of `speech.dll` Parameters

Exposed 7 `speech.dll`-supported options across `Generation`, `engine::build_options`, GUI generation settings, CLI (`irodori-rust synth`), HTTP API (`/v1/irodori/synthesize`, `/v1/audio/speech`), and MCP (`synthesize`, `generation` schema):

- `speaker_uncond_mode` (`"mask"` default / `"noise"`)
- `speaker_kv_min_t` (optional `0.0–1.0`)
- `speaker_kv_max_layers` (optional `1–12`)
- `trim_tail` (default `true`, mapped to `speech.dll` `keep_tail = !trim_tail`)
- `tail_window_size` (default `20`, range `1–1500`)
- `tail_std_threshold` (default `0.05`, range `1e-6–10.0`)
- `tail_mean_threshold` (default `0.1`, range `1e-6–10.0`)

### 4. Per-Card Speaker Sources, Multi-Candidate Generation & CPU `speech.exe voice` Compilation

- **Per-card speaker source selection** (`src/store.rs`, `src/features.rs`, `src/app.rs`, `src/mcp.rs`):
  - Added `Card.speaker_mode` (`"voice"` / `"none"` / `"voice_caption"`), `Card.model_id`, and `Card.voice_caption`.
  - Updated undo/redo snapshots (`InputState`), render signatures (`card_signature`), and portable input documents (`InputCardDoc`) with backward-compatible defaults.
- **Multi-candidate generation**:
  - Added `Generation.num_candidates` (`1–32`, default `1`) using official `seed + 100000 * i` progression.
  - Supported in GUI (inline `▶ 1`, `▶ 2`, ... candidate playback buttons), CLI (`<stem>_001.<ext>`, ...), and MCP (`candidates` array in JSON response).
- **CPU `speech.exe voice` compilation & `.gguf` pass-through** (`src/engine.rs`):
  - Added `engine::build_voice_file` invoking `speech.exe voice --device cpu` (99 dB SNR parity with the official DACVAE encoder) for:
    - multiple reference WAV/audio/video/`.gguf` inputs (`--ref-wavs` / `ref_wavs` / `reference_audios`),
    - Speaker Inversion embeddings (`.speaker.safetensors` via `--ref-embed` / `ref_embed`),
    - custom target loudness (`--ref-normalize-db` / `--lufs`) or original loudness preservation (`--keep-loudness` / `ref_normalize_db: "none"`).
  - Pre-built `.gguf` voice files are passed directly to `speech.dll` without invoking FFmpeg or vocal separation.
  - Fixed MCP `parse_ref_normalize_db` so `ref_normalize_db` accepts either a JSON number or `"none"` / `"null"` / `"off"` / `"disable"` / `"disabled"`.
- **Voice preview WAV retention**:
  - When compiling a `.gguf` voice from audio/video sources, `audio::build_preview_wav` saves up to **15.0 s** of mono 24-bit PCM audio to `voices/<id>/preview.wav` (`Voice.preview_audio`).
  - The Voices tab `▶ 試聴` button plays `preview_audio` when present while synthesis continues to use the `.gguf` file directly. Replacing a voice's audio updates or clears `preview_audio` accordingly.

### 5. Multi-File Reference Selection, Queue UI, Drag-and-Drop & Multi-File Replacement

Added in `0308e36` (`src/app.rs`, `src/engine.rs`, `src/i18n/{ui,backend}.rs`):

- **New voice cloning panel (`＋ 新しい声を登録する`)**:
  - **`＋ ファイルを追加…`** opens a multi-select file dialog (`rfd::FileDialog::pick_files`) and **appends** files across repeated folder picks with Windows case-insensitive deduplication (`append_unique_paths`).
  - **Drag-and-drop** onto the Voices tab adds dropped audio, video, and `.gguf` files directly into the queue.
  - Manual path input now includes an **`追加`** button, plus **`すべてクリア`** to reset the list.
  - Displays an ordered **selected file list** with per-file duration, **WAV total duration (`15–60 s` guidance)**, and **`↑` / `↓` / `×`** controls to reorder or remove entries.
- **Existing voice replacement (`別の音声で置き換え（複数可）`)**:
  - Multi-select file dialog and background compilation via `engine::replace_voice_audio_from_sources` (shares `compile_audio_sources_to_gguf` with registration to build `.gguf` + `preview.wav` on CPU).
- **Multi-clip duration validation**:
  - Single-clip registration keeps `1.0–120.0 s`.
  - Multi-clip compilation accepts individual clips of **`0.2–120.0 s`** and enforces a combined WAV total of **`1.0–120.0 s`** (upper cap relaxed when `max_ref_seconds <= 0.0`).
- **Smart default model**:
  - `App::new` sets the new-voice model selector to `DEFAULT_MODEL_ID` when fetched, otherwise the first locally fetched model (e.g., `irodori-tts-v5:f16`), avoiding an unfetched default on startup.

### 6. Quality-First Long-Text Splitting & Speaker Anchoring

- `longtext::should_auto_split` (`src/longtext.rs`) disables auto-splitting when `split_long_text == false`, manual `seconds` is set, explicit `max_seconds` is set, or continuation mode is active (matching official `RequestPlan.can_split`).
- **Anti-degradation safeguards for chunk-1 speaker anchoring** (never anchors when the caller supplied any reference WAV, multi-WAV, `.gguf`, or `.speaker.safetensors`):
  1. Anchors at most once (**1st generation only**); later chunks never overwrite the anchor.
  2. `extract_clean_anchor_samples` trims silence below `(peak * 0.01).max(0.0005)`, skips chunks quieter than `0.02` peak or shorter than `2.0 s` active speech, caps the excerpt at **`12.0 s`**, softly scales down peaks above `0.98` to `0.95`, and applies **10 ms cosine fade-in/out**.
  3. Compiles the excerpt once into `anchor_voice.gguf` on CPU via `speech.exe voice --keep-loudness` (99 dB SNR, avoids boosting quiet/whisper noise floor).
  4. Caps synthetic anchor speaker guidance at `cfg_scale_speaker <= 3.0` and disables `speaker_kv_scale` (`None`).
- **Seed progression & pause joining**:
  - `chunk_seed` applies official `used_seed + chunk_index` progression (wrapping modulo `MAX_SEED + 1`).
  - `join_chunk_waveforms` supports configurable `Settings.chunk_pause_seconds` (`0.0 s` lossless direct join default; GUI **`0.30 s (公式)`** preset inserts 300 ms silence with 3 ms cosine anti-click fades at chunk boundaries).

### 7. Official Text Normalization & Quote/Scope-Aware Splitting

- **Official `normalize_text`** (`src/store.rs`):
  - Added dependency **`unicode-normalization = "0.1"`** (`Cargo.toml`, `Cargo.lock`).
  - Matches `irodori_tts/text_normalization.py` verbatim in execution order: protects complete `[...]` and `<...>` tags with unique Private-Use sentinels when `preserve_tags = true`, applies `SIMPLE_REPLACE_MAP`, strips decorative symbols/box bars, normalizes hyphens/dashes/wave dashes (`～`/`〜` → `ー`), collapses 3+ `…` into `……`, iteratively strips fully enclosing outer brackets (`「」`, `『』`, `（）`, `()`, `【】`), applies Unicode NFKC, replaces `...` and `..` with `…`, and restores protected tags.
  - Applied to both `text` and `original_text` in `engine::synthesize` and `longtext::plan_condition_chunks`.
- **Official quote/decimal/scope-aware splitting** (`src/store.rs`):
  - Upgraded `split_for_model_limits` to match official boundary preference: outer sentence end (`0`) > inner-quote sentence end (`1`) > clause punctuation (`2`) > whitespace (`3`) > fallback (`4`).
  - Decimal points (e.g., `3.14`) are not treated as sentence ends.
  - Delivery/event tags (`[...]`) and following whitespace stay attached to the subsequent spoken text.
  - Closing quotes retain inner-quote priority (`1`) rather than promoting to outer sentence end (`0`).
  - Cuts outside scoped tags (`<whisper>`, `<soft>`, etc.) are strictly preferred; cutting inside a scoped tag is used only when a single scoped span exceeds the model limit.
  - Changed defaults of `Settings.long_split_enabled` and `Generation.split_long_text` to **`true`**.

### 8. Arbitrary Local `.gguf` Checkpoint Loading

- Added `ResolvedModel`, `is_gguf_path_str`, `resolve_model`, `resolve_model_file`, and `ResolvedModel::display_name` (`src/models.rs`).
- `normalize_model_id` and `map_model_alias` leave `.gguf` paths untouched without lowercasing.
- Custom `.gguf` checkpoints work across GUI (new **`ローカル .gguf…`** file picker beside model selectors in Editor, Voice registration, and Voice edit), CLI (`--checkpoint` or `--model <path.gguf>`), HTTP API (`checkpoint` / `model`), MCP (`checkpoint` / `model`), voice registration, and voice design.
- For custom `.gguf` checkpoints, `engine::synthesize` probes `info.takes_option("voice_caption")` at runtime before allowing Voice Caption requests.

### 9. Reference/Duration/Token Limits, Per-Stage Timings & CLI/HTTP/MCP Parity

- **`max_ref_seconds`** (`src/audio.rs`, `src/engine.rs`): cumulative WAV trimming via `trim_wav_to_seconds`; `<= 0.0` removes both the FFmpeg `-t` limit and the 120 s registration upper cap.
- **`max_seconds`** (`src/engine.rs`, `src/audio.rs`, `src/longtext.rs`): disables auto-splitting, clamps effective `seconds`, and trims output PCM exceeding the cap via `trim_samples_with_fade` (10 ms cosine fade-out).
- **Per-request token limits** (`src/engine.rs`, `src/longtext.rs`): `max_text_len` (applied to both token validation and long-text chunk budget, clamped to model limit), `max_voice_len` (default 256), and `max_style_len` (default 256), verified via `FileModelInfo::text_tokens`.
- **Per-stage timing reporting** (`StageTiming` in `src/store.rs`): records `model_load`, `reference_prepare`, `synthesize`, `chunk_XX`, `anchor_voice`, `join_chunks`, `post_process`, and `total` (ms), exposed via:
  - CLI: `[timings] ...` line (`--show-timings` default ON / `--no-show-timings`),
  - HTTP API: `X-Irodori-Timings` header,
  - MCP: `timings_ms` object in `synthesize` responses,
  - GUI: compact total seconds label on completed cards with full per-stage hover tooltip.
- **CLI parity** (`src/main.rs`): added `--checkpoint`, `--cfg-guidance-mode`, `--cfg-scale-text` / `speaker` / `voice` / `style` / `tag`, `--cfg-min-t` / `max-t` / `min-t-voice` / `min-t-style` / `min-t-tag`, `--truncation-factor`, `--rescale-k`, `--rescale-sigma`, `--codec-decoder`, `--max-seconds`, `--split-long-text` / `--no-split-long-text`, `--max-ref-seconds`, `--max-text-len` / `--max-voice-len` / `--max-style-len`, and `--show-timings` / `--no-show-timings`.
- **HTTP API** (`src/server.rs`): raised `text` max length from `4,096` to **`200,000`** characters; accepts `checkpoint`, `max_seconds`, `split_long_text`, `max_ref_seconds`, `max_text_len`, `max_voice_len`, and `max_style_len`.
- **MCP** (`src/mcp.rs`): increased crate `#![recursion_limit = "256"]` for schema macros; added all new fields to schemas/handlers and `preview_audio_exists` to voice JSON output.
- **6-language i18n** (`src/i18n/ui.rs`, `src/i18n/backend.rs`): all new UI and backend messages added across Japanese, English, Simplified Chinese, Traditional Chinese, French, and Spanish.

### 10. Remaining Engine-Side Differences (`speech.cpp` v0.19.0 Boundary)

All Rust-side gaps against official Irodori-TTS v5 inference are now closed. The remaining differences reside inside `speech.cpp` v0.19.0 (`speech.dll` C ABI) and require engine-level extensions or the official PyTorch runtime:

- Dynamic PEFT LoRA adapter loading (`--lora-adapter`) — static merged LoRA models converted to `.gguf` can now be loaded directly via `--checkpoint` / `ローカル .gguf…`.
- Official 24 kHz LFM Fast Decoder swap (`Aratako/Semantic-DACVAE-Japanese-32dim-Fast-Decoder`) for standard v5 / v5-MF (bundled `codec_decoder` applies only to PDD-4/PDD-2 GGUFs).
- 24-step piecewise `t_schedule_mode = "nonuniform"` grid.
- Standalone Duration Predictor query (`--predict-seconds` and Duration-Predictor-driven long-text length checks).
- Zero-roundtrip raw latent tensor I/O (`ref_latent` / `continuation_latent` `.pt` files and direct GPU latent chunk anchoring).
- Unigram rare-token splitting (`--split-rare-tokens`).
- GPU batched inference (`synthesize_batch`, `decode_mode = "batch"`).
- SilentCipher `"IRDTS"` inaudible audio watermarking.

---

## All Commits in v1.0.4 (since `v1.0.3`)

- `71ad2de` Align sampling schedule, CFG handling, speaker sources, speech.cpp options, and long-text anchoring with Irodori-TTS
- `3406e87` Implement remaining Rust-side Irodori-TTS parity features (custom GGUF, normalize_text, quote/scope splitting, max_ref_seconds, token limits, timings, voice preview, CLI/API/MCP parity)
- `2b695ba` changelog: v1.0.4 with version bump and release notes link
- `0308e36` Improve multi-file reference selection, queue UI, drag-and-drop, and voice replacement
- `53e412c` changelog: add multi-file voice selection improvements to v1.0.4

## Verification (Measured Values)

### Unit Tests & Official Binary

- `cargo test --quiet`: **`61 passed; 0 failed`** (0 ignored), including tests for `build_options` linear/CFG handling, `normalize_text` official rules, quote/decimal/delivery-tag/scope-aware `split_for_model_limits`, `Generation` legacy deserialization & validation, `should_auto_split`, `chunk_seed`, `extract_clean_anchor_samples`, `join_chunk_waveforms`, `ResolvedModel` custom `.gguf` resolution, `trim_wav_to_seconds` / `trim_samples_with_fade` / `build_preview_wav`, `append_unique_paths`, and 6-language i18n checks.
- Official executable at repository root (**`irodori-rust.exe`**):
  - Version: **`irodori-rust 1.0.4`**
  - Size: **`20,846,080 bytes`**
  - SHA-256: **`a8a4cdd21075aedd76499d8040441111f6ecedcb9489fde82349c4553d44e628`**

### Real CUDA0 Smoke Tests (`RTX 5060 Ti`, `Irodori-TTS-1.3B-v5-F16.gguf`)

From `3406e87` verification (all temporary smoke-test files removed afterward):

| Test | Duration | RMS | Peak | Clip | Measured `[timings]` |
|---|---:|---:|---:|---:|---|
| `--checkpoint` + CFG + `--max-seconds 15` + `--no-split-long-text` | 4.68 s | 0.15634 | 0.94831 | 0 | `model_load=982.9ms, synthesize=8706.4ms, total=9700.8ms, post_process=1.9ms` |
| `--max-ref-seconds 5` + `--ref-normalize-db none` | 4.48 s | 0.16810 | 0.91202 | 0 | `model_load=994.0ms, reference_prepare=3377.1ms, synthesize=4020.5ms, total=8410.2ms, post_process=2.1ms` |
| Long-text with quotes + `--voice-caption` + `--chunk-pause 0.3` (joined) | 54.86 s | 0.12901 | 0.83257 | 0 | `chunk_01=12873.8ms, anchor_voice=6983.7ms, chunk_02=4278.0ms, join_chunks=1.1ms, total=24151.0ms, post_process=11.3ms` |
| └ `anchor_clean.wav` | 12.00 s | 0.13302 | 0.76899 | 0 | — |
| └ `chunk_001.wav` | 47.52 s | 0.12699 | 0.83257 | 0 | — |
| └ `chunk_002.wav` (RMS ratio `1.137x`) | 7.04 s | 0.14438 | 0.76907 | 0 | — |

Earlier `71ad2de` long-text anchoring checks (`--voice-caption` + `--chunk-pause 0.3` + `--seed 42`):

| Case | File | Duration | RMS | Peak | Clip |
|---|---|---:|---:|---:|---:|
| Short chunk 2 | `chunk_001.wav` | 49.64 s | 0.15172 | 0.96468 | 0 |
| Short chunk 2 | `chunk_002.wav` | 3.60 s | 0.15689 | 0.96703 | 0 |
| Short chunk 2 | joined (`0.3 s` pause) | 53.54 s | 0.15165 | 0.96703 | 0 |
| Long chunk 2 | `chunk_001.wav` | 49.64 s | 0.15172 | 0.96468 | 0 |
| Long chunk 2 | `chunk_002.wav` (RMS ratio `1.019x`) | 30.84 s | 0.15465 | 0.98208 | 0 |
| Long chunk 2 | joined (`0.3 s` pause) | 80.78 s | 0.15256 | 0.98208 | 0 |

## Building from Source

```powershell
cargo build --release
copy target\release\irodori-rust.exe .\irodori-rust.exe
.\irodori-rust.exe
```

Requirements match v1.0.3: Windows 10/11 (x64), Rust stable (`x86_64-pc-windows-msvc`), Vulkan GPU driver or NVIDIA GPU with CUDA 13 runtime DLLs (or CPU), and optional FFmpeg (`PATH`, `runtime/ffmpeg/bin`, or `IRODORI_FFMPEG`) for tempo/pitch changes, non-WAV/video input decoding, vocal extraction, and MP3 export.
