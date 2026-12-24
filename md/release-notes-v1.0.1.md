# Irodori-Rust-GUI v1.0.1 — Vocal Separation, Video Cloning & Official Tag / Caption Helper

## Overview

**Irodori-Rust-GUI** is a native Windows desktop voice studio for **Irodori-TTS v5**, written in **Rust** with **eframe / egui 0.38.1 (glow)**. It runs the local inference engine **speech.cpp v0.19.0** (GGML / Vulkan / CPU, MIT License) through the C ABI of `speech.dll`, and is distributed under the **MIT License**.

- Release tag: **`v1.0.1`** → commit **`f6376f79e1d01134ba206968b66bb1688877d52a`** (`main`)
- Previous tag: **`v1.0.0`** → commit `2fbfe6929a50396495f077a3c174cac4f7ad5c20` (left unchanged; **14 commits** were added between `v1.0.0` and `v1.0.1`)
- Version reported by the GUI title bar, CLI `--version`, `--help` and HTTP `/healthz`: **`1.0.0`** (`Cargo.toml` package version is unchanged at `1.0.0`)
- Model weights (TTS GGUF files, the vocal-separation ONNX model and ONNX Runtime) are **not bundled** in the repository or source archives. TTS models are downloaded on demand with HTTP Range resume and SHA-256 verification. The vocal-separation model and runtime are downloaded automatically on first use of vocal extraction, with SHA-256 verification.

### Highlights since v1.0.0

- **Vocal separation to remove BGM / music** from clone reference audio and videos, running in a dedicated subprocess completely separate from the TTS engine (`speech.dll`).
- **Video files accepted as voice-clone references** across the GUI, CLI, HTTP API and MCP tools.
- **OS clipboard copy / cut / paste** enabled in the GUI text fields.
- **Live downloaded-model counter** in the left menu (`モデル: X / 9 種` in Japanese UI, `Models: X / 9` in English UI).
- **Script and input-document files under `outputs/text/`** on Save, and `outputs/text/` as the default folder of the input-data dialogs.
- **Tag palette, autocomplete, tag validation and official Style / Voice Caption examples** aligned with the official **Irodori-TTS** specification.
- **Bug fix** for tag buttons losing the text selection when clicked, plus explicit documentation of `speech.cpp` CFG condition requirements in MCP schemas and the guides.

---

## Detailed Changes

### 1. Dedicated Vocal-Separation Circuit (BGM / Music Removal)

Added `src/vocal_extract.rs` as an independent circuit that strips music and background noise from a reference clip so that cloning uses clean vocals.

- **Separation pipeline**: decodes the first audio track of the input (audio or video) via FFmpeg into stereo 44.1 kHz PCM, runs the **HT-Demucs FT vocals-specialist ONNX model** on **ONNX Runtime**, mixes the vocal stem to mono and applies overlap-add windowing. No noise gate or expander is applied, so word endings are preserved.
- **Output format**: **48,000 Hz, mono, 24-bit PCM WAV (`pcm_s24le`)**.
- **Process isolation**: separation runs inside its own child process (`irodori-rust.exe vocal-extract`), keeping ONNX Runtime memory and DLLs out of the GUI process and away from the TTS engine. Timeout per separation is 300 seconds; input is processed for up to 120 seconds.
- **Auto-downloaded assets (SHA-256 verified on first use)**:
  - Model: `models/vocal-extract/htdemucs_ft_vocals.onnx` — `StemSplitio/htdemucs-ft-vocals-onnx` (MIT), **316,446,953 bytes** (~316.4 MB), SHA-256 `8c5d5e2da1f27050240bb80236673307ee3b40d4b064066d9350f4d64bfd544d`
  - Runtime: official NuGet `Microsoft.ML.OnnxRuntime` **1.23.2** (MIT) — package 123,371,574 bytes, `onnxruntime.dll` (14,186,016 bytes) and `onnxruntime_providers_shared.dll` (22,088 bytes) placed in `models/vocal-extract/ort/`
- **Where it is exposed**:

| Entry point | Control / parameter | Default |
|---|---|---|
| GUI Voice tab — Clone | `人声のみ抽出（BGM・音楽を除去）` / `Extract vocals only (remove music/BGM)` checkbox | **ON (checked)** |
| GUI Voice tab — Edit selected voice | `人声のみ抽出で置き換え` / `Replace after vocal extraction` checkbox below **Replace audio** | **ON (checked)** |
| CLI `synth` | `--extract-voice` (force on) / `--no-extract-voice` (force off) | Omitted → on for video files, off for audio files |
| HTTP `POST /v1/irodori/synthesize` (and `/v1/audio/speech`) | JSON `extract_voice` (boolean) | Omitted → on for video files, off for audio files when cloning directly with `reference_audio` |
| MCP `register_voice` / `replace_voice_audio` / `synthesize` | `extract_voice` (boolean, optional) | Omitted → on for video files, off for audio files |

- **Asynchronous GUI jobs**: GUI vocal extraction and replace-with-extraction run as background jobs with progress display and the top-bar **Stop / Cancel** button. On failure or cancellation, no partial voice is registered.
- **Caching and storage**: registered voices and replaced voices save clean reference WAVs under `voices/<id>/<uid>.wav`. Direct-reference synthesis with vocal extraction caches the cleaned reference at `temp/ref_vocal_<hash>.wav`, and non-WAV audio/video conversion caches at `temp/ref_norm_<hash>.wav`.
- **HTTP override rule**: when `voice` / `voice_id` is sent without `extract_voice`, the registered voice's reference audio is used as-is and no vocal separation runs.

### 2. Video Files as Voice-Clone References

- **Accepted containers** (`REFERENCE_VIDEO_EXTS`): `mp4`, `mkv`, `mov`, `avi`, `webm`, `m4v`, `wmv`, `flv`, `ts`, `mpg`, `mpeg` (plus the existing audio extensions; any FFmpeg-readable container is accepted in the dialogs).
- **Video decoding**: non-WAV audio and video inputs are converted by FFmpeg with `-map 0:a:0 -vn -sn -dn` (first audio track only, no video/subtitle/data streams) to **48 kHz mono 24-bit WAV**. WAV inputs are downmixed to mono and stored as 24-bit PCM.
- **Constraints**: duration must be **1–120 seconds**. Videos **without an audio track** are rejected with `No audio track found in ... Choose an audio file or a video with an audio track.` without leaving a voice entry, partial file or empty folder behind.
- **Where supported**:
  - GUI: clone file picker (`音声・動画` / `Audio / video`) and **Replace audio** dialog.
  - CLI: `synth --ref-wav <path>`.
  - HTTP: `reference_audio` / `ref_wav` in the JSON body (converted to WAV automatically before cloning).
  - MCP: `register_voice` (`audio_path`), `replace_voice_audio` (`audio_path`) and `synthesize` (`reference_audio`).

### 3. Tag Palette, Autocomplete and Official Caption Examples (Official Irodori-TTS Specification)

The editor's tag and caption helpers were first introduced in `b83fdbe` and then aligned in full with the official `Irodori-TTS` repository in `371e9af`.

#### Tag palette and wrapping
- **Official scoped tags in official order**: `<whisper>`, `<emphasis>`, `<soft>`, `<fast>`, `<slow>`, `<stress>`, `<forceful>`, followed by a `[...]` free-form tag button (8 buttons total).
- **Behavior**:
  - With text selected: wraps it as `open tag + selected text + close tag` and places the caret after the closing tag.
  - With no selection: inserts an empty pair at the caret and places the caret **inside** the pair (`<whisper>|</whisper>` or `[...]` inner position).
- **Hover hints** explain each tag's official effect in all six UI languages.

#### Autocomplete (`egui::CompletionPopup`)
- Backed by the official Irodori-TTS `docs/tags.csv` bundled as **`assets/tags.csv`** via `include_str!` (453,559 bytes, **17,425 tags**: tier 1 = 916, tier 2 = 3,249, tier 3 = 13,260), loaded once with `OnceLock`.
- **Opening**:
  - `[` or `,` inside a free-form tag: free-form tag suggestions (12 starter descriptions when the query is empty; prefix matches first, then `" query"` substring matches; unclosed `[` must be on the same line).
  - `<` or `</`: scoped-tag suggestions for the seven official tags.
  - Popup is suppressed when the only candidate is exactly what is already typed.
- **Ordering and limit**: candidates are ordered by frequency tier → character length → alphabetical order, up to **12** suggestions. Suggestion labels show how common the tag description was in training data (Japanese UI: `とてもよく使われる` / `よく使われる` / `やや少ない`; English UI: `very common` / `common` / `less common`).
- **Keys**: `Up` / `Down` to choose, `Enter` or `Tab` to accept, `Esc` to close. Accepting replaces the active word range (`CompletionPopup` word boundary characters `[ ] , < >` and line breaks); after inserting a scoped tag pair, the cursor is moved back inside the closing tag.

#### Tag checks and untagged hint
- `tag_issues()` reports four kinds of problems (`TagIssue`), shown in orange below the text box (**warnings only — generation still runs**):
  1. `UnknownScoped`: unsupported `<...>` / `</...>` tag names (only the official 7 scoped names are allowed).
  2. `Unclosed`: opening scoped tag without its closing tag — message states the official rule that an unclosed opening tag **applies to the rest of the text**.
  3. `UnexpectedClose`: closing tag with no matching opening tag.
  4. `MismatchedClose`: closing tag does not match the innermost open scoped tag.
- **Untagged hint**: text containing no tags shows a hint that untagged lines tend to sound flat even when Style Caption asks for emotion, and suggests placing a delivery tag such as `[calm, measured narration]` at the start (plain text is fine for neutral reading).

#### Official Style Caption and Voice Caption examples
- **Editor Style Caption dropdown**: `Official Style Caption examples` (`公式の Style Caption 例文`) with label `例文を選んで追記…` (`Choose an example to append…`), listing all **14 official Style Caption examples** from `docs/inference.md` (**7 Japanese, 7 English**). Selecting one **appends** it to Style Caption (inserting `。` as separator when the existing text does not end with punctuation). The earlier 6 custom style presets were removed.
- **Voice design dropdown**: `Official Voice Caption examples` (`公式の Voice Caption 例文`) with label `例文を選んで置き換え…` (`Choose an example to replace…`), listing **12 official Voice Caption examples** (**6 Japanese, 6 English**). Selecting one **replaces** the Voice Caption field. A note explains keeping Voice Caption (*who* speaks) separate from Style Caption (*how* the text is spoken).
- **In-editor guide**: a collapsible section `タグとキャプションの書き方（公式仕様）` / `How to write tags and captions (official rules)` (closed by default, 6 languages) covering tag syntax, delivery vs event tags, the 7 scoped tags, nesting and unclosed-tag behavior, and Voice vs Style Caption roles.

#### MCP specification alignment
- `initialize` `instructions` and the `synthesize` / card `style_caption` schema descriptions are generated directly from the shared `store` constants (`scoped_tag_list()`, `style_example_list()`), so they list the official 7 scoped tags and all 14 Style examples without drift. Covered by the unit test `style_and_tag_guidance_use_store_constants`.
- License attribution for `assets/tags.csv` (**Aratako / Irodori-TTS**, MIT) is recorded in `licenses/THIRD-PARTY-NOTICES.md` and the README credits.

### 4. Bug Fix: Selection Loss on Tag Button Clicks

- **Symptom**: selecting words in the text box and clicking a tag button such as `<whisper>` inserted an **empty pair** `<whisper></whisper>` instead of wrapping the selected words.
- **Cause**: moving the pointer from the text box to the button caused `TextEditState` to collapse the selection to the caret position before `clicked()` ran.
- **Fix** (`src/app.rs`): the text box's selection is remembered while it owns focus or the pointer is over it (keyed by card ID), and tag buttons apply wrapping to that remembered selection. Selection is verified by an event-injection test (see Verification below).

### 5. CFG Condition Requirements (Schema and Guide Clarification)

`speech.cpp` validates condition-specific CFG options and rejects non-default values above 0 when the matching condition is absent. This is now stated explicitly in the MCP `generation` schema descriptions (`cfg_scale_speaker`, `cfg_scale_voice`, `cfg_scale_style`, `cfg_min_t_style`) and in the generation / HTTP tables of `README.md`, `ja/README.md`, `docs/USAGE.md` and `docs/USAGE.ja.md`:

| Parameter | Required condition | Default (accepted when omitted or unchanged) |
|---|---|---|
| `cfg_scale_speaker` | Reference audio (voice or `reference_audio`) | `5.0` |
| `cfg_scale_voice` (`cfg_scale_voice_caption` internally) | Non-empty `voice_caption` | `3.0` |
| `cfg_scale_style` (`cfg_scale_instructions` internally) and `cfg_min_t_style` | Non-empty Style Caption (card `style_caption`, voice style or appended voice-effect text) | `5.0` / `0.7` |

### 6. Other GUI, Storage and CLI Improvements

- **OS clipboard support** (`b893190`): enabled the `eframe` `clipboard` feature in `Cargo.toml` so GUI text fields support OS cut, copy and paste.
- **Downloaded-model counter in left menu** (`567558a`): the left navigation now shows `モデル: X / 9 種` (`Models: X / 9` in English), where `X` is the number of fetched models. It refreshes immediately on download / delete / Refresh and updates within **0.5 s** via local file polling (`models::refresh_local_files`) for external changes — without launching external subprocesses periodically.
- **Script and input-data storage** (`862464b`, `cdfb6ad`):
  - The script **Save** button saves `projects/<project_id>.json` as before **and also writes a named copy to `outputs/text/<script name>.json`** (`save_project_to_text_folder`; unsafe filename characters become `_`, empty names fall back to the default untitled-script name). The status bar shows the workspace-relative `outputs/text/...` path.
  - Both **Save input data…** and **Load input data…** dialogs now open in `outputs/text` (`store::text_folder`, created automatically if missing); the save dialog keeps its default name `入力データ_<YYYYMMDD>.json`.
  - `.gitignore` now excludes generated audio/video/archive files, model weight files (`*.gguf`, `*.voice`, `*.safetensors`) and `/outputs/text/*.json`.

### 7. Documentation and Screenshots (`f6376f7` and preceding screenshot commits)

- **All 12 UI screenshots regenerated** (`docs/images/en/` and `docs/images/ja/`, `01`–`06`, 1600×971 PNG): rendered **offscreen without any window, cursor or screen capture** via an egui `Context::run_pass` rasterizer on an isolated `IRODORI_ROOT` (3 sample voices, 3-line demo script), captured at physical 2800×1700 (DPI 2.0 × UI scale 1.1 = 2.2 px/pt) and downscaled with Lanczos3.
  - `01` / `02` show the current editor with the tag palette, tag notes, untagged hint and official Style Caption example dropdown.
  - `03` shows the Voices tab with the clone collapsible **expanded** and `Extract vocals only` checked, plus `Models: 3 / 9` / `モデル: 3 / 9 種` in the left menu.
  - `04` shows the 9-model list with 5 cards visible (F16, Q8_0, Q5_K, v5-MF F16, v5-MF Q8_0).
  - `06` shows `Output format: MP3` with the MP3 quality panel expanded and the Local HTTP API box and Save / Unload buttons below it.
- **Guide and README alignment**:
  - Updated the feature lists, figure descriptions, CLI examples (`--extract-voice` on video), HTTP `extract_voice` semantics and folder layout (`assets/tags.csv`, `models/vocal-extract/`, `outputs/text/`).
  - Fixed table formatting (bullets merged onto the last model-table row, CFG notes interrupting tables, and a mis-wired `-o speech.wav` in the HTTP examples block).
  - Corrected the `design_voice` fixed sample description from "~50 chars" to the exact **74 characters** (`REGISTRATION_SAMPLE_TEXT`).
  - Added `v1.0.1` to `md/changelog.md` with a link to the v1.0.1 GitHub Release Notes.
  - Added vocal-separation model and ONNX Runtime notices (MIT) to `licenses/THIRD-PARTY-NOTICES.md` and updated the FFmpeg usage notice to include `rubberband`, video audio-track extraction, vocal extraction and MP3 encoding.

---

## Supported Models (9 Models — Unchanged from v1.0.0)

All 9 curated model IDs from v1.0.0 are unchanged and remain selectable via the GUI, CLI (`pull` / `synth --model`), HTTP `model` and MCP tools.

| Canonical ID | Family | Precision | Default steps | File size (approx.) | Exact size (bytes) | Voice design | CFG |
|---|---|---|---:|---|---:|---|---|
| `irodori-tts-v5:f16` | Standard v5 | F16 (non-quantized) | 40 | 2.75 GB | 2,747,820,800 | Yes | Yes |
| `irodori-tts-v5:q8_0` | Standard v5 | Q8_0 | 40 | 1.66 GB | 1,658,369,632 | Yes | Yes |
| `irodori-tts-v5:q5_k` | Standard v5 (default) | Q5_K | 40 | 1.25 GB | 1,250,495,200 | Yes | Yes |
| `irodori-tts-v5-mf:f16` | Official fast v5-MF | F16 (non-quantized) | 4 | 2.73 GB | 2,727,357,792 | No | No |
| `irodori-tts-v5-mf:q8_0` | Official fast v5-MF | Q8_0 | 4 | 1.65 GB | 1,647,491,296 | No | No |
| `irodori-tts-v5-pdd4:f16` | PDD-4 (DeNA distilled) | F16 (non-quantized) | 4 | 2.85 GB | 2,849,323,584 | Yes | No |
| `irodori-tts-v5-pdd4:q8_0` | PDD-4 (DeNA distilled) | Q8_0 | 4 | 1.76 GB | 1,759,757,216 | Yes | No |
| `irodori-tts-v5-pdd2:f16` | PDD-2 (DeNA distilled) | F16 (non-quantized) | 2 | 2.85 GB | 2,849,159,488 | Yes | No |
| `irodori-tts-v5-pdd2:q8_0` | PDD-2 (DeNA distilled) | Q8_0 | 2 | 1.76 GB | 1,759,669,920 | Yes | No |

Model alias resolution remains shared across GUI, CLI, HTTP and MCP (case-insensitive; `:f16` is never remapped to `q8_0`; aliases `f16` / `fp16` / `full` / `fullsize` → `irodori-tts-v5:f16`).

---

## All Commits in v1.0.1 (14 commits since `v1.0.0`)

| Commit | Date (JST) | Summary |
|---|---|---|
| `b893190` | 2026-12-23 16:38 | Enable eframe clipboard feature for OS copy and paste |
| `1515ba3` | 2026-12-23 17:01 | Allow video files for voice cloning and reference audio |
| `109a9f7` | 2026-12-23 18:38 | Add dedicated vocal extraction circuit to remove BGM from clone references |
| `567558a` | 2026-12-24 04:35 | Show downloaded model count in sidebar and refresh it in real time |
| `862464b` | 2026-12-24 04:55 | Save scripts to outputs/text on Save and ignore generated files |
| `cdfb6ad` | 2026-12-24 05:00 | Open input data load dialog in outputs/text by default |
| `95953b0` | 2026-12-24 05:39 | Update documentation screenshots for the current UI |
| `f01cedf` | 2026-12-24 06:04 | Regenerate documentation screenshots at 200% DPI for crisp text and icons |
| `72f150f` | 2026-12-24 06:15 | Regenerate documentation screenshots at the real capture size with logo and icons |
| `3f3519e` | 2026-12-24 06:16 | Match documentation captions to the regenerated screenshots |
| `b83fdbe` | 2026-12-24 06:50 | Add tag palette, tag checks and style presets to the editor |
| `371e9af` | 2026-12-24 07:43 | Align tag and caption features with the official Irodori-TTS specification |
| `4beef46` | 2026-12-24 08:11 | Preserve editor selection when wrapping tags and document CFG requirements |
| `f6376f7` | 2026-12-24 08:38 | Update README and guides to current features and refresh screenshots (`v1.0.1` tag target) |

---

## Documentation

- English README: [`README.md`](https://github.com/ussoewwin/Irodori-Rust-GUI/blob/main/README.md)
- Japanese README: [`ja/README.md`](https://github.com/ussoewwin/Irodori-Rust-GUI/blob/main/ja/README.md)
- Detailed user guides (with matching-language screenshots):
  - [`docs/USAGE.md`](https://github.com/ussoewwin/Irodori-Rust-GUI/blob/main/docs/USAGE.md) (English)
  - [`docs/USAGE.ja.md`](https://github.com/ussoewwin/Irodori-Rust-GUI/blob/main/docs/USAGE.ja.md) (Japanese)
- Changelog (`v1.0.1` section at the top): [`md/changelog.md`](https://github.com/ussoewwin/Irodori-Rust-GUI/blob/main/md/changelog.md)
- Licenses: [`LICENSE`](https://github.com/ussoewwin/Irodori-Rust-GUI/blob/main/LICENSE) (MIT) and [`licenses/THIRD-PARTY-NOTICES.md`](https://github.com/ussoewwin/Irodori-Rust-GUI/blob/main/licenses/THIRD-PARTY-NOTICES.md)

## Building from Source

Requirements:
- **Windows 10 / 11 (x64)**
- **Rust stable toolchain** (`cargo` / `rustc`, x86_64-pc-windows-msvc)
- **Vulkan-capable GPU driver** recommended (CPU is also available via `devices`)
- **FFmpeg** on `PATH`, in `runtime/ffmpeg/bin`, or via `IRODORI_FFMPEG` — required for `pitch != 1.0` (rubberband), `speed != 1.0` (atempo), non-WAV audio or video reference inputs (audio track extraction), **vocal extraction preprocessing**, and **MP3** export (`libmp3lame`)
- `runtime/speech/` (included in the repository) provides `speech.exe`, `speech.dll` and `ggml*.dll` (speech.cpp v0.19.0)

Build and run:

```powershell
cargo build --release
.\irodori-rust.exe
```

Download a TTS model before offline use with `.\irodori-rust.exe pull irodori-tts-v5:q5_k` or from the GUI Models tab.

## Verification (Measured Values)

### Unit Tests and Binary (`v1.0.1` commit `f6376f7`)

- `cargo test --release`: **42 passed, 0 failed**.
- Clean rebuilt executable (`irodori-rust.exe` at repository root identical to `target/release/irodori-rust.exe`):
  - Size: **19,920,896 bytes**
  - SHA-256: **`60d4abef7f181a81c7089f1baefdebadbeefe9bd4a0f11a91c0365e760705279`**

### Vocal-Separation Circuit (Measured on a 64.0 s Video with Loud Background Music)

Measured with a 64.0 s MP4 containing AAC 44.1 kHz stereo speech + loud background music, model `irodori-tts-v5:q5_k`, seed 12345, with `reazonspeech-v2` for ASR checks and `silero-vad` to locate non-speech gaps:

- **Background noise reduction in synthesized output** (non-speech regions): without vocal extraction, gaps measured **-22.4 dBFS RMS** (BGM audible through pauses); with vocal extraction they dropped to **-53.8 dBFS RMS** (**-31.4 dB reduction**). A clean BGM-free reference measured -62.6 dBFS. ASR of the synthesized lines matched the target sentences cleanly.
- **Extracted vocal WAV**: **48,000 Hz, mono, 24-bit PCM (`pcm_s24le`), 63.994 s** (9,215,268 bytes); ASR transcription retained the full self-introduction content. No gate or expander was applied.
- **Timing**:
  - Vocal-separation subprocess alone on the 64 s clip (assets already downloaded): **31.55 s**.
  - Uncached 10 s video MP4 through `CLI synth --ref-wav` (vocal extraction + TTS): **18.2 s** (exit 0).
  - First-ever `CLI synth --ref-wav <video>` including automatic NuGet runtime and ~316 MB model downloads with SHA-256 verification: **76.8 s**; subsequent cached-reference synthesis: **11.1 s**.
- **MCP verification**: `tools/list` still reports **25 tools**; `extract_voice` is present on `register_voice`, `replace_voice_audio` and `synthesize`. Calling `register_voice` with the video and `extract_voice` omitted applied vocal separation (`isError: false`, **26.8 s**, reference WAV 48 kHz mono 24-bit 63.994 s), and synthesizing with that voice gave non-speech gap RMS of **-46.0 dBFS**.

### Video-to-Clone Verification (MP4 / MKV / Silent MP4)

Tested on PDD-4 Q8_0 (Vulkan1 / RTX 5060 Ti) with FFmpeg 7.1-full and a silent MP4 without an audio track:

- MCP `register_voice` on `sample.mp4` (H.264 + AAC): stored **48 kHz mono 24-bit PCM**, 6.123 s, peak 0.78 (881,708 bytes). Synthesis using that voice succeeded (output 2.92 s, peak 0.986). `sample.mkv` also registered (6.144 s, peak 0.78).
- Audio-less `silent.mp4`: rejected with `isError: true` (`No audio track found in ...`), leaving `voices/index.json` unchanged and no partial or empty leftover folder.
- `replace_voice_audio` with `sample.mkv` succeeded (6.144 s WAV). Direct clone synthesis with `reference_audio`: MCP `sample.mp4` → 3.12 s (peak 0.922); CLI `--ref-wav sample.mp4` → exit `0` (3.28 s, peak 0.87); HTTP `POST /v1/irodori/synthesize` with `reference_audio` = `sample.mkv` → HTTP `200` `audio/wav` (4.04 s, peak 0.816).

### Tags, Style Captions and GUI Interaction Verification

- **Live MCP `synthesize` runs (15 cases, all `ok: true`, `irodori-tts-v5:f16`, 48 kHz mono 24-bit)**: delivery tags (`[calm, measured narration]`, `[soft inhalation]`, `[stern, commanding]`), all seven scoped tags (`<whisper>` … `<forceful>`), official Style Caption strings, combined tags + Style + continuation and invalid-tag inputs (`<foo>`, unclosed `<whisper>`) were synthesized end-to-end. Invalid tags returned `ok: true` with accurate `tag_issues` warnings (`Unsupported tag <foo>...` and `<whisper> is not closed (by the official specification, an opening tag without its closing tag applies to the rest of the text).`).
- **Pace and softness measurements (`<fast>` / `<slow>` on a longer Japanese sentence, seed 20261224; `<soft>` on a short sentence)**:
  - `<fast>` duration: **6.16 s → 4.96 s** (−19.5%). `<slow>` duration: **6.16 s → 9.04 s** (+46.8%).
  - `<soft>` (short line, seed 20261224): zero-crossing rate **158 → 666 Hz** (breathiness), peak **0.967 → 0.937**, RMS **0.1245 → 0.1200**; at `cfg_scale_tag: 7.0`, peak **0.883** and zero-crossing rate **698 Hz**. `<forceful>` RMS rose from **0.1245** to **0.1314** (0.1352 at `cfg_scale_tag: 7.0`).
  - Subjective perceptual assessment (listening quality of `<emphasis>` / `<stress>` emphasis and loudness nuance of `<soft>` / `<forceful>` beyond waveform metrics) was not performed as an acoustic listening test.
- **Script batch synthesis**: `create_script` (3 cards with delivery tag, `<slow>` + Style and `<whisper>` + Style + continuation) → `synthesize_script` returned `ok: true`, generated 3, failed 0, `tag_issues` empty (5.5 s run). Production `config/settings.json` and `voices/index.json` SHA-256 hashes were identical before and after the tests.
- **GUI interaction tests without a window** (egui `RawInput` pointer/key/text events injected into the real `editor_tab`, temporary patch restored byte-identically):
  - Selecting `今朝` and clicking `<whisper>` produced `おはようございます！<whisper>今朝</whisper>はいい天気ですね。` (this test reproduced the pre-fix empty-tag bug and passes after the fix).
  - Typing `[` at the end of text opened the completion popup and `Enter` inserted `[pause]`.
  - Opening the official Style Caption examples dropdown and clicking the first Japanese example set `style_caption` to `落ち着いた、淡々としたナレーション。中程度の速度と音量を保ち、明瞭に、一定のリズムで語る。`
- **CFG validation checks against `speech.cpp`** (live synthesis): `cfg_scale_speaker: 4` without reference audio failed with `a request without a reference has no speaker condition, so cfg_scale_speaker has no effect; leave it out`; `cfg_scale_voice: 4` without `voice_caption` and `cfg_scale_style: 7` / `cfg_min_t_style: 0.5` without a Style Caption failed with `has nothing for ... to guide by` messages. Default values (`5.0` / `3.0` / `5.0`) and explicit `0` values succeeded.

## Operational Notes and Limitations

- **Internet access on first downloads**: TTS GGUF models require internet on first fetch. Vocal extraction additionally requires internet on its first use to download `htdemucs_ft_vocals.onnx` (~316 MB) and ONNX Runtime (`models/vocal-extract/`).
- **Vocal separation time and defaults**: separation takes tens of seconds per clip (on top of synthesis time) and needs FFmpeg. Defaults differ by entry point: GUI checkboxes are ON by default, while CLI / HTTP / MCP default to vocal separation for **video files only** unless `extract_voice` / `--extract-voice` explicitly enables it.
- **CFG values on standard v5**: when setting CFG values away from their defaults on `irodori-tts-v5:*`, make sure the corresponding condition (reference audio, `voice_caption` or Style Caption) is present in the request, otherwise `speech.cpp` rejects the request.
- **Tag warnings in GUI vs MCP**: the GUI and MCP tools report tag problems (`tag_issues` / warnings); warnings do not block synthesis. Unclosed scoped tags apply to the rest of the text per the official specification. HTTP responses return audio bytes directly and do not include `tag_issues`.
- **Version string**: tag `v1.0.1` corresponds to `main` commit `f6376f79`, while the internal package version string remains `1.0.0` in `Cargo.toml` and `--version`.
- **GUI and MCP concurrency**: when MCP tools (or CLI / HTTP) modify shared workspace files (`config/settings.json`, `voices/index.json`, `projects/*.json`), apply or read those changes after closing the GUI to avoid the GUI overwriting them with its in-memory state.
- **MP3 requirements and limits**: all MP3 output requires FFmpeg with `libmp3lame`. MP3 over HTTP is non-streaming only. Combined ZIP always stores WAV files.
- **Existing v1.0.0 limitations unchanged**: HTTP loopback only; WebSocket streaming not implemented; HTTP does not apply per-card voice effects; model and voice deletion has no confirmation dialog; GUI script browser lists only `last_project` (scripts are saved under both `projects/` and `outputs/text/`); CLI help text is Japanese only; Chinese UI relies on Windows CJK fonts.

