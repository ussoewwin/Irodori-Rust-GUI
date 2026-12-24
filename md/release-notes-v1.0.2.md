# Irodori-Rust-GUI v1.0.2 — Model-Limit Long-Text Splitting, Sequential Synthesis & Join

## Overview

**Irodori-Rust-GUI** is a native Windows desktop voice studio for **Irodori-TTS v5**, written in **Rust** with **eframe / egui 0.38.1 (glow)**. It runs the local inference engine **speech.cpp v0.19.0** (GGML / Vulkan / CPU, MIT License) through the C ABI of `speech.dll`, and is distributed under the **MIT License**.

- Release tag: **`v1.0.2`** → commit **`bf3a465c393e7d5ee0cbaf7437c4dff1328afd6b`** (`main`)
- Previous tag: **`v1.0.1`** → commit `acf4dff1f6dc46ae9a5a1c1de70bf1902fa61552` (left unchanged)
- Version reported by the GUI top-bar badge, CLI `--version`, `--help`, HTTP `/healthz` and MCP `serverInfo.version`: **`1.0.2`** (`Cargo.toml` / `Cargo.lock` package version is `1.0.2`)
- Model weights (TTS GGUF files, the vocal-separation ONNX model and ONNX Runtime) are **not bundled** in the repository or source archives. TTS models are downloaded on demand with HTTP Range resume and SHA-256 verification. The vocal-separation model and runtime are downloaded automatically on first use of vocal extraction, with SHA-256 verification.

### Highlights since v1.0.1

- **Long text is split only when it exceeds the model's limits** (token count or one-pass 60 s duration), never by the old 50 s / 360-character guideline.
- **Split chunks are synthesized one after another in order, each independently, and joined directly into one audio file** (no fixed extra silence inserted between chunks), with the card's voice effects, speed and trailing silence applied once to the joined audio.
- **New bottom-row button**: the control moved from the edit row to the bottom generate-button row, next to "このセリフを生成" / "すべて生成", and was renamed to **"長文を分割・生成・結合"** (English UI: **Split, generate & join**).
- **Version 1.0.2** with updated README / USAGE guides (English and Japanese) and all 12 documentation screenshots (`v1.0.2` badge in the top bar).
- **Cleanup**: the 50 s guide note in the card header is replaced by the model's 60 s upper limit, 6-language UI strings updated, leftover temporary backup executables removed.

---

## Detailed Changes

### 1. Long-Text Auto-Split: Model Limits Only

Previously the "長文を自動分割" button split a card at an arbitrary 50-second / 360-character estimate. It now splits **only when the model's own limits are exceeded**:

- **Token limit**: the model's real tokenizer is used to count tokens of the text (including tags and, when present, the continuation transcript) by opening the local GGUF via `speech_model_info_open` in `speech.dll` — no model weights loaded, no GPU memory used (about 33 ms per open). A split triggers only when the count exceeds the model's `max_text_tokens` (measured 1024 on Irodori-TTS-v5 F16; the text tokenizer counts about 0.4 tokens per Japanese character, so the 60 s duration limit is usually reached first for Japanese).
- **Duration limit**: the estimated spoken duration (`estimate_seconds`, multiplied directly by `duration_scale`) exceeds the model's one-pass maximum `max_seconds` (60 s for all 9 models). **If manual `seconds` is set, auto-splitting is never applied at all** (a single pass is generated so every part is not stretched to `seconds`).
- **Text within both limits is never split** and is generated in a single pass — for example a 59.7 s estimate that the old guideline would have split is left whole.
- **Minimal splits**: cut points prefer sentence-ending punctuation (`。！？!?`) before clause punctuation (`、，,;；`) and whitespace, never inside tag syntax; a sentence end is preferred within the fitting window over a mid-sentence cut, and chunks are split to fit both limits unless a single unsplittable span itself exceeds a limit (safety cap 512 chunks). Scoped tags such as `<soft>` split across a boundary are closed and reopened in each chunk. A single chunk that still exceeds a limit (an unbreakable long tag or word) is kept as-is and the model's normal token-limit error applies.
- **Implementation**: `src/store.rs` replaces `split_text` with `fits_model_limits` / `split_for_model_limits`; `src/speech.rs` adds `SpeechLib::open_model_info` and `FileModelInfo` (`speech_model_info_open` / `speech_model_info_text_tokens`); `src/models.rs` adds `local_model_file` (local GGUF path scan without subprocess or network).

### 2. Sequential Synthesis and Joined Single-File Output

New `src/longtext.rs` (`plan_condition_chunks` / `synthesize_auto_joined`) drives the split text through one joined output:

- **In order**: when split, chunk 1, chunk 2, ... are synthesized strictly one after another (chunk 2+ continues from the preceding chunk's raw audio and text; if the combined transcript would exceed the token limit, that chunk is synthesized as an independent pass).
- **Join**: each chunk is synthesized **independently** (never using a previous chunk's generated audio as continuation) and the raw waveforms are concatenated **directly in order with no added silence**; the card's voice effects (pauses, volume, intonation, pitch), speed and trailing silence are then applied **once to the joined audio**.
- **One card, one file**: the card itself is not replaced by multiple cards. The joined result becomes the card's result (usable by **▶ Play** and bundle export). Whenever a split occurred, one output file (WAV or MP3 per settings) is written to the export folder **regardless of the auto-export setting**; non-split generation keeps the normal auto-export behavior.
- **All entry points**: GUI generation (**このセリフを生成** / **すべて生成** / the new button), CLI `synth`, MCP `synthesize` (new return key `chunks_synthesized`, `1` when not split), HTTP `/v1/irodori/synthesize` and `/v1/audio/speech` with `stream: false`, and each card of MCP `synthesize_script`.

### 3. Button Location and Name

- The **長文を分割・生成・結合** button was removed from the card-edit row (`＋ 追加` … `削除`) and added to the **bottom generate-button row** (directly below "生成設定（全カード共通）"), next to **このセリフを生成** and **すべて生成**.
- The label now describes the whole operation: **長文を分割・生成・結合** / **Split, generate & join** / 长文拆分・生成・合并 / 長文分割・生成・合併 / Découper, générer et fusionner / Dividir, generar y unir.
- Hover text (6 languages): "モデルの上限を超える場合のみ分割し、順番に生成して1つの音声に結合します。"

### 4. Version 1.0.2, Documentation and Screenshots

- `Cargo.toml` and `Cargo.lock` version **1.0.2**; the GUI badge, CLI `--version` (measured: `irodori-rust 1.0.2`), HTTP and MCP version outputs follow `CARGO_PKG_VERSION`.
- README / USAGE guides (English and Japanese) updated for the new long-text behavior, the button's new location and name, the version 1.0.2 strings, and caption wording aligned with the new screenshots (e.g. the models tab shows the actual download state of the capture workspace: F16 downloaded, `Models: 1 / 9`; the settings tab is captured with Output format MP3 and the MP3 quality panel expanded).
- **All 12 documentation screenshots regenerated** (6 Japanese + 6 English, 1600×971) with the `v1.0.2` badge in the top bar, rendered offscreen (no window shown) with the same layout and demo data.

### 5. Cleanup

- Removed leftover temporary backup executables in `temp/` (`irodori-rust.prev-1798073512.exe`, `irodori-rust.prev-1798075225.exe`) once unlocked; `temp/` is empty.
- Replaced the 50 s guideline in the card header estimate line with the model upper limit 60 s.

---

## Supported Models (9 Models — Unchanged from v1.0.0)

| Model ID | Display name | Steps | Size (approx.) | Voice design | CFG | Fast decoder |
|---|---|---:|---:|---|---|---|
| `irodori-tts-v5:f16` | 標準 v5（フルサイズ・F16） | 40 | ~2.75 GB | Yes | Yes | No |
| `irodori-tts-v5:q8_0` | 標準 v5（高音質・Q8_0） | 40 | ~1.66 GB | Yes | Yes | No |
| `irodori-tts-v5:q5_k` | 標準 v5（標準・Q5_K・おすすめ） | 40 | ~1.25 GB | Yes | Yes | No |
| `irodori-tts-v5-mf:f16` | 公式高速 v5-MF（4ステップ・F16） | 4 | ~2.73 GB | No | Ignored | No |
| `irodori-tts-v5-mf:q8_0` | 公式高速 v5-MF（4ステップ・Q8_0） | 4 | ~1.65 GB | No | Ignored | No |
| `irodori-tts-v5-pdd4:f16` | 高速 PDD-4（4ステップ・F16） | 4 | ~2.85 GB | Yes | Ignored | Yes |
| `irodori-tts-v5-pdd4:q8_0` | 高速 PDD-4（4ステップ・Q8_0） | 4 | ~1.76 GB | Yes | Ignored | Yes |
| `irodori-tts-v5-pdd2:f16` | 超高速 PDD-2（2ステップ・F16） | 2 | ~2.85 GB | Yes | Ignored | Yes |
| `irodori-tts-v5-pdd2:q8_0` | 超高速 PDD-2（2ステップ・Q8_0） | 2 | ~1.76 GB | Yes | Ignored | Yes |

---

## All Commits in v1.0.2 (since `v1.0.1`)

- `bf3a465` Update README.md
- `73c137e` Move long-text button to bottom generate row and rename to Split, generate & join
- `67c906a` Bump version to 1.0.2 and update docs and screenshots for model-limit long-text splitting
- `f9002bf` Split long text only on model limits, synthesize chunks sequentially and join into one audio file
- `45c552f` Clean up example table warnings and align card field guide tables
- `9bd66f8` Describe translated official caption examples in README feature lists
- `73d39db` Show all official caption examples translated into the UI language
- `59168e0` Sync bundled irodori-rust.exe with the language-separated examples build
- `64f262e` Include all official caption and tag examples and separate languages in dropdowns

`v1.0.1` tag (acf4dff) -> `v1.0.2` tag (bf3a465) on `main`.

## Documentation

- `README.md` / `ja/README.md` — features, quick start, MCP tool reference (including `chunks_synthesized`), build/test notes.
- `docs/USAGE.md` / `docs/USAGE.ja.md` — full guides including §6.3 long-text split/generate/join and the new button location.
- `docs/images/ja/*.png` and `docs/images/en/*.png` — all 12 screenshots regenerated for v1.0.2.
- `md/changelog.md` — v1.0.2 section added.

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

### Unit Tests and Official Binary

- `cargo test --release` run **before** building: **48 passed / 0 failed** (release build warnings: 14, unchanged existing dead-code warnings).
- Official executable at the repository root (**`irodori-rust.exe`**) — written from a clean release build after the test run, committed and pushed to `main` (commits `1960383` and later):
  - Size: **20,028,928 bytes**
  - SHA-256: **`3e207464e4b126cb957c9fb6b15ff0b72087fc53115ed160d32542546ba584f0`**
- Binary checks: `irodori-rust.exe --version` outputs `irodori-rust 1.0.2`; new button labels and the updated MCP `synthesize` description string are present in the binary; old button labels count 0; the binary blob in `HEAD` equals the official file byte-for-byte.

### Long-Text Split / Sequential Synthesis / Join (Measured on Real Model, Isolated `IRODORI_ROOT`)

Measured with `irodori-tts-v5:f16` (F16 full-size), `--steps 8`, `--seed 42`, `--device auto` (Vulkan1 / RTX 5060 Ti), 48 kHz mono 24-bit WAV, via CLI `synth`:

Measured with the **official `irodori-rust.exe`** (SHA-256 `3e207464…`) in an isolated `IRODORI_ROOT` with the same reference WAV (`--ref-wav` / `reference_audio`), `--steps 8`, `--seed 42`:

| Entry point | Input | Split | Chunks and lengths | Result |
|---|---|---|---|---|
| CLI `synth` — Case A | 59.7 s estimate (within 60 s limit) | **no split** | 1 pass | **49.72 s**, 7,159,724 B (13.6 s wall) |
| CLI `synth` — Case B | 576 chars (> 60 s limit) | yes | 3 chunks: **49.72 s**, **49.52 s**, **7.72 s** (file mtimes ascending) | **106.96 s** (= 49.72 + 49.52 + 7.72, zero added silence), **15,402,284 B** (32.6 s wall) |
| MCP `synthesize` — Case B | same text and reference | yes | `chunks_synthesized: 3` | `isError: false`, `duration_seconds: 106.96`, **15,402,284 B** (12.8 s wall) |
| HTTP `/v1/irodori/synthesize` (`stream: false`) — Case B | same text and reference | yes | independent chunks | HTTP **200** `audio/wav`, duration **106.96 s**, **15,402,284 B** |


### Screenshot Regeneration

- All 12 PNGs (1600×971) were rendered offscreen with the exact 2800×1700 @ ppp 2.2 capture geometry then Lanczos-downscaled; `app.rs` was patched temporarily and restored byte-identically (SHA-256 verified), and a clean release rebuild was run afterwards.
- Screenshot checks: the top bar shows `Irodori-Rust v1.0.2`; the button 長文を分割・生成・結合 / Split, generate & join appears in the bottom row next to このセリフを生成 / Generate this line and すべて生成 / Generate all; the previous edit row no longer contains it.

## Operational Notes and Limitations

- **Post-release fixes on `main`**: tag `v1.0.2` points to commit `bf3a465`, while `main` contains follow-up commits removing continuation chaining of synthesized audio, removing forced silence padding between chunks, disabling auto-split when manual `seconds` is set, applying `duration_scale` directly, keeping whitespace lossless across split/refine passes, and removing the arbitrary depth-10 cutoff in refinement (regression tests included in the 48 tests above).
- **Split policy**: splitting triggers only on the model's `max_text_tokens` (1024 on the measured F16 checkpoint) or `max_seconds` (60 s). The duration estimate is a heuristic (`estimate_seconds` with a speech-rate table); an actual generation may differ. The model's own token check remains the final gate.
- **`speech_model_info_open`**: uses `speech.dll` v0.19.0's lightweight metadata API; `option_range` was found to corrupt subsequent model loading in this build and is **not** called — the duration limit comes from the model spec (60 s for all models).
- **Export on split**: when a split occurs, one joined file is written to the export folder regardless of `auto_export`.
- **Version string**: tag `v1.0.2` corresponds to `main` commit `bf3a465`; `Cargo.toml` package version is `1.0.2`.
- **Existing limitations unchanged**: HTTP loopback only; WebSocket streaming not implemented; HTTP does not apply per-card voice effects; model and voice deletion has no confirmation dialog; GUI script browser lists only `last_project` (scripts are saved under both `projects/` and `outputs/text/`); CLI help text is Japanese only; Chinese UI relies on Windows CJK fonts; MP3 requires FFmpeg with `libmp3lame`.
- **Previous v1.0.1 tag**: unchanged at `acf4dff1f6dc46ae9a5a1c1de70bf1902fa61552` (short of later main commits, as before); `v1.0.0` at `2fbfe6929a50396495f077a3c174cac4f7ad5c20` unchanged.



