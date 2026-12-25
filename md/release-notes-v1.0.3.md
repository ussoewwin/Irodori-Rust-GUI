# Irodori-Rust-GUI v1.0.3 — Three-Pane Studio Editor, Dictionary & Tag Controls, Secured HTTP API & CUDA FlashAttention

## Overview

**Irodori-Rust-GUI** is a native Windows desktop voice studio for **Irodori-TTS v5**, written in **Rust** with **eframe / egui 0.38.1 (glow)**. It runs the local inference engine **speech.cpp v0.19.0** (GGML / Vulkan / CPU, plus a bundled CUDA build for NVIDIA GPUs, MIT License) through the C ABI of `speech.dll`, and is distributed under the **MIT License**.

- Release tag: **`v1.0.3`** → commit **`35b34f74826161d51b3a05d351328e0431791e12`** (`main`)
- Previous tag: **`v1.0.2`** → commit `390cd11f354b6bedc6434e79281198f037f48efa` (left unchanged)
- Version reported by the GUI top-bar badge, CLI `--version`, `--help`, HTTP `/healthz` and MCP `serverInfo.version`: **`1.0.3`** (`Cargo.toml` / `Cargo.lock` package version is `1.0.3`)
- Runtime layout: `runtime/speech/` (Vulkan/CPU, unchanged) and `runtime/speech-cuda/` (CUDA build, selected automatically on NVIDIA GPUs when the CUDA 13 runtime DLLs are present)
- Model weights (TTS GGUF files, the vocal-separation ONNX model and ONNX Runtime) and the CUDA 13 runtime DLLs (`cudart64_13.dll`, `cublas64_13.dll`, `cublasLt64_13.dll`) are **not bundled** in the repository or source archives. TTS models are downloaded on demand with HTTP Range resume and SHA-256 verification. The vocal-separation model and runtime are downloaded automatically on first use of vocal extraction, with SHA-256 verification.

### Highlights since v1.0.2

- **Three-pane studio editor**: all script cards are listed and edited inline in the center, and a resizable right-hand tools panel edits the selected line (voice, speed, trailing silence, Style Caption, continuation, performance tags, audio effects, and shared generation settings).
- **Long-text split toggle** next to "Generate all" ("Split, generate & join"); lines within the model limits are synthesized in one pass unless the split button, the toggle, or the automatic long-line rule requests splitting. Right-panel generation settings no longer overflow.
- **Keyboard-driven reading dictionary** (Enter moves Word → Reading → register, IME-safe, click an entry to load it) and **scoped-tag controls** (same tag removes, another tag replaces, "Remove tag" strips tags at the cursor or in the selection).
- **Authenticated local HTTP API**: every request needs a random 64-character hex token generated at each server start; `Host` must be loopback and `Origin`, when present, must be local.
- **Bundled CUDA speech runtime with automatic selection** on NVIDIA GPUs (`CUDA0`, `GGML_CUDA_CUBLAS_COMPUTE_TYPE=bf16`), falling back to the Vulkan/CPU runtime otherwise.
- **CUDA FlashAttention enabled** in the bundled runtime: measured 6–29% faster end to end and up to about 698 MiB lower peak VRAM on a 60 s input compared with the two-matrix-product path. Output waveforms are not bit-identical (see Verification and Operational Notes).
- **Documentation**: new English/Japanese "Vulkan vs CUDA" benchmark report with a FlashAttention addendum; README / USAGE updated for the CUDA runtime, HTTP authentication and version 1.0.3.

---

## Detailed Changes

### 1. Three-Pane Studio Editor

The Audio tab is now a three-pane studio layout (`src/app.rs`):

- **Left navigation** remains the existing tab list (Audio, Voices, Models, Dictionary, Settings, About/Credits), output-folder button, voice/model counts and the rabbit logo.
- **Center pane** lists **all script cards** in order. Each card shows its voice label, status (colored for 完了 / 失敗), the seed when generated, a **▶ Play** button, error text, the multi-line **text editor with inline tag editing** (autocomplete, tag checking, live selection tracking), the estimated spoken length and tag-excluded character count with the model's 60 s limit, the exported file path when present, and the per-card buttons **"このセリフを生成" / "Generate this line"** and **"長文を分割・生成・結合" / "Split, generate & join"**. The selected card is highlighted; clicking a card selects it.
- The toolbar rows above the cards keep script name / **新規台本** / **保存** / undo / redo, input-data save and load, combined WAV / MP3 / ZIP export, stop playback, and card add / up / down / duplicate / delete, **すべて生成 / Generate all**, and the new long-text split toggle.
- **Right tools panel** (`Panel::right("editor_tools")`, resizable, default 400 px, range 320–560 px) edits the selected line under the heading **"選択中：セリフ N" / "Selected: line N"**:
  - voice selector, speaking speed (0.75–1.50), trailing silence (0–10 s), Style Caption field with the official examples dropdown, and the continuation checkbox (disabled on the first line);
  - **performance tags**: the seven official scoped tags, the free-form `[...]` tag button, the official tagged-text examples dropdown, tag validation messages and the official tag/caption guide;
  - **audio effects** collapsible panel (volume, pitch, intonation, short/long pauses, joy/anger/sadness);
  - **generation settings shared by all cards**: `duration_scale`, steps, seed, seconds and the CFG block.
- New UI strings were added in all 6 languages (`選択中：セリフ {}`, `演出タグ`, and the long-text split toggle description).

### 2. Long-Text Split Toggle, Right-Panel Fixes and Translations

- `Settings.long_split_enabled` (default `false`, persisted in `config/settings.json`) controls long-text splitting for generation. The checkbox **"長文を分割・生成・結合" / "Split, generate & join"** sits next to **"すべて生成" / "Generate all"** with a hover explanation.
- `GenerateCardJob.split_long` selects the synthesis path:
  - **on** (toggle checked): a line uses the model-limit split path (`synthesize_card_with_auto_split`);
  - **off**: a line is synthesized in one pass, so text that fits the model limits is never split;
  - pressing the per-card **"長文を分割・生成・結合"** button forces the split path for that line;
  - when any non-empty line exceeds the model's limits (long duration/text), generation turns the toggle on automatically.
- **Right-panel generation settings overflow fixed**: long combo boxes and fields now take the full available width and stack vertically instead of sharing wrapped rows. The Style Caption and official tag-example combo boxes no longer extend past the panel, and `duration_scale`, steps, seed, seconds, `speaker_kv_scale`, `truncation_factor`, `rescale_k` and `rescale_sigma` are laid out one per row.
- **Missing translations added** in all 6 UI languages: `セリフ {}` / `Line {}`, `モデル情報を開けません ({}): {}`, `この speech.dll は軽量モデル情報 API に対応していません。`, `モデル情報ハンドルが空です。`, `キャンセルされました`, `チャンクのサンプルレートが一致しません ({} Hz vs {} Hz)。`

### 3. Reading Dictionary: Keyboard-Driven Entry

- **Enter in the Word field**: if both Word and Reading are filled, the entry is saved immediately; otherwise focus moves to the Reading field.
- **Enter in the Reading field**: saves the entry (requires both fields; an error message is shown when either is empty), clears both fields and returns focus to the Word field for the next entry.
- **IME safety**: Enter is ignored while Japanese IME conversion is in progress (non-empty `Preedit`) and on the frame that carries an IME `Commit` event, so confirming a conversion does not submit the form.
- **Click to edit**: clicking a word or reading in the dictionary list loads that pair into the input fields (focus moves to Reading).
- **Validation**: both fields must be non-empty, single-line, Word at most 100 characters and Reading at most 200 characters. Existing words are updated, new words registered, and a status message reports which happened.
- Added the `dict_enter_action` routing function and the `dictionary_enter_key_routing` unit test; the inline hint text was updated in all 6 languages.

### 4. Scoped Tag Toggle, Replace and "Remove tag"

- The seven scoped tags (`<whisper>`, `<emphasis>`, `<soft>`, `<fast>`, `<slow>`, `<stress>`, `<forceful>`) now **highlight the active tag button** when the cursor or selection is inside that scoped tag (the innermost one when nested).
- **Same tag pressed inside the tag**: removes the opening and closing tags and keeps the inner text. **Another scoped tag pressed inside the tag**: replaces the opening and closing tags with the new tag, keeping the inner text and cursor position. A partial selection inside a tag wraps the selected substring with the pressed tag instead of toggling the outer tag. Outside any scoped tag, the previous behavior (wrap the selection or insert an empty tag pair) is unchanged.
- **"タグを外す" / "Remove tag"** button:
  - cursor inside a scoped tag → removes that scoped tag pair, keeping the text;
  - cursor on a `[...]` free-form tag → removes that tag;
  - selection → removes all scoped tags and `[...]` tags inside the selection;
  - when nothing can be removed, a status message says so.
- Added `enclosing_scoped_tag`, `toggle_or_replace_scoped_tag` and `strip_tags_at` in `src/store.rs`, the `scoped_tag_toggle_replace_and_strip` unit test (cursor toggle, replace, partial wrap, nested tags, outside wrap, selection/cursor strip), hover hints and 6-language strings.

### 5. Local HTTP API: Per-Start Token and Loopback Host / Origin Checks

- **Token**: 32 random bytes from Windows `BCryptGenRandom` are encoded as **64 lowercase hex characters** (generated by `generate_token()` on every server start). The token is shown in the GUI **Settings → Local HTTP API** box in a selectable monospace field with a **Copy** button (status message on copy), and is printed by `irodori-rust serve` on startup. It is **not stored** in settings or any file and changes on every start.
- **Authentication**: every request must send the token as a `Bearer` token in the `Authorization` header or in `X-Irodori-Token`. Tokens are compared in constant time. Missing or invalid tokens return **HTTP 401** with `WWW-Authenticate: Bearer`.
- **Host check**: the `Host` header must be a loopback host (`127.0.0.1`, `localhost`, or `::1`, with an optional numeric port; bracketed IPv6 form accepted). Anything else returns **HTTP 403**.
- **Origin check**: when an `Origin` header is present it must be a local `http://` origin (same loopback host rules); cross-origin values return **HTTP 403**. A missing `Origin` is allowed.
- Responses carry `Cache-Control: no-store` and `X-Content-Type-Options: nosniff`, including 401/403 responses.
- The README / USAGE guides (English and Japanese) were updated with the token requirement, Host/Origin rules and `Authorization` headers in all curl examples.

### 6. Bundled CUDA Runtime with Automatic Selection

- Added **`runtime/speech-cuda/`** (14 files): `speech.exe`, `speech.dll`, `ggml.dll`, `ggml-base.dll`, `ggml-cuda.dll`, and 10 `ggml-cpu-*.dll` variants — a CUDA build of speech.cpp v0.19.0 (ggml `2e03212`) with `GGML_CUDA=ON`, `GGML_VULKAN=OFF`, shared libraries, backend dynamic loading, all CPU variants, static MSVC runtime and `CMAKE_CUDA_ARCHITECTURES=120a-real`. The CUDA 13 runtime DLLs are located from `CUDA_PATH` or `%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v*\bin\x64` (or `bin`) and prepended to `PATH` at runtime; they are not bundled.
- **Automatic selection** (`store::speech_dir`):
  1. `IRODORI_SPEECH_DIR`, when set and non-empty, always wins;
  2. otherwise `runtime/speech-cuda/` is chosen when the required files exist and its `speech.exe devices` output contains a CUDA device (probe cached once per process; windowless subprocess, 8 s timeout);
  3. otherwise the existing `runtime/speech/` (Vulkan/CPU) is used.
- When the CUDA runtime is selected and `GGML_CUDA_CUBLAS_COMPUTE_TYPE` is not already set, the app sets it to **`bf16`** (measured as the fastest cuBLAS compute type for this workload). A user-supplied value is respected.
- `models::speech_exe`, GUI generation, CLI, MCP and HTTP paths all resolve through `store::speech_dir`.
- README / USAGE guides (English and Japanese) document the CUDA runtime, its requirements and the automatic selection.

### 7. CUDA FlashAttention Enabled in the Bundled Runtime

- In the bundled speech.cpp v0.19.0 source, `attention_on()` in `src/families/irodori-tts/layers.cpp` selected `Attention::Flash` only for Metal (`"MTL"`); CUDA, Vulkan and CPU used `Attention::Products` (two matrix products plus softmax). The CUDA build now also selects FlashAttention (`ggml_flash_attn_ext`, the CUDA FlashAttention kernels already present in ggml-cuda) when the backend `computes_flash_attention(backend, head_dim)` reports support:

```cpp
Attention attention_on(ggml_backend_t backend, int64_t head_dim) {
    const char * backend_name = ggml_backend_reg_name(ggml_backend_dev_backend_reg(ggml_backend_get_device(backend)));
    const bool metal = std::strcmp(backend_name, "MTL") == 0;
    const bool cuda = std::strcmp(backend_name, "CUDA") == 0;
    return (metal || cuda) && computes_flash_attention(backend, head_dim) ? Attention::Flash : Attention::Products;
}
```

- All 14 files in `runtime/speech-cuda/` were rebuilt from the patched source with the same CMake configuration as the CUDA runtime above. The build contains no measurement/debug code (`IRODORI_STATS` occurrences: 0).
- Final bundled file sizes include `speech.exe` **4,804,096 bytes**, `speech.dll` **3,013,632 bytes** (SHA-256 `0fb357c5d4a0b60dda35406d72010bc2e0e4f3dcba3c1ae814e3e98265773e88`), `ggml-cuda.dll` **36,809,216 bytes**.
- `md/vulkan-vs-cuda.md` and `md/vulkan-vs-cuda.ja.md` received an addendum recording the patch, the FlashAttention benchmarks and the waveform/quality caveats. See Verification for the measured values.

### 8. Documentation, Version 1.0.3 and Build

- Added **`md/vulkan-vs-cuda.md`** and **`md/vulkan-vs-cuda.ja.md`**: test environment, runtime builds and selection/fallback measurements, per-stage timings, end-to-end speed tables, per-process peak VRAM, theory and the FlashAttention addendum.
- Updated **README.md / ja/README.md / docs/USAGE.md / docs/USAGE.ja.md**: CUDA runtime description and requirements, `IRODORI_SPEECH_DIR` default, HTTP authentication and curl examples, and all current-version references to **1.0.3** (MCP `serverInfo` / `get_status` examples, HTTP `/healthz` example, top-bar badge text, limitations heading).
- **Version bumped to 1.0.3**: `Cargo.toml` and `Cargo.lock` package version `1.0.3`; the GUI top-bar badge, About heading, CLI `--version` / `--help`, HTTP `/healthz` and MCP `serverInfo.version` all read `CARGO_PKG_VERSION` and now report `1.0.3`.
- **`irodori-rust.exe` rebuilt** from the 1.0.3 tree and synced into the repository root (see Verification).
- **`md/changelog.md`** gained the v1.0.3 section with the release-notes link.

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

## All Commits in v1.0.3 (since `v1.0.2`)

- `d0bf0c9` Rework editor into a three-pane studio layout with per-line long-text split toggle
- `ed1657c` Fix right-panel generation settings overflow and add missing translations
- `8018698` Add keyboard-driven dictionary entry and scoped tag toggle, replace and strip controls
- `8770800` Harden local HTTP API with token auth and Host/Origin checks
- `2592ed6` Use CUDA speech runtime on NVIDIA GPUs with bf16 compute type
- `5dce2a5` Document Vulkan vs CUDA benchmark results and theory in English and Japanese
- `bc595a7` Enable CUDA FlashAttention in the bundled CUDA speech runtime
- `b991d54` Bump version to 1.0.3 and sync the GUI version badge
- `35b34f7` changelog: v1.0.3 with release notes link

`v1.0.2` tag (`390cd11`) -> `v1.0.3` tag (`35b34f7`) on `main`.

## Documentation

- `README.md` / `ja/README.md` — CUDA runtime auto-selection and requirements, HTTP API authentication, version 1.0.3 examples.
- `docs/USAGE.md` / `docs/USAGE.ja.md` — CUDA runtime selection, HTTP authentication headers, version 1.0.3 examples.
- `md/vulkan-vs-cuda.md` / `md/vulkan-vs-cuda.ja.md` — new Vulkan vs CUDA benchmark report and FlashAttention addendum.
- `md/changelog.md` — v1.0.3 section added.
- Documentation screenshots (`docs/images/ja/*.png`, `docs/images/en/*.png`) were **not regenerated** for v1.0.3; see Operational Notes and Limitations.

## Building from Source

Requirements:
- **Windows 10 / 11 (x64)**
- **Rust stable toolchain** (Rust 1.99+ / `cargo` / `rustc`, x86_64-pc-windows-msvc)
- **Vulkan-capable GPU driver** or **NVIDIA GPU with CUDA 13 runtime DLLs** (`cudart64_13.dll`, `cublas64_13.dll`, `cublasLt64_13.dll`, found via `CUDA_PATH` or the standard CUDA toolkit folder) recommended; CPU is also available via `devices`
- **FFmpeg** on `PATH`, in `runtime/ffmpeg/bin`, or via `IRODORI_FFMPEG` — required for `pitch != 1.0` (rubberband), `speed != 1.0` (atempo), non-WAV audio or video reference inputs, vocal extraction preprocessing, and MP3 export (`libmp3lame`)
- `runtime/speech/` (Vulkan/CPU) and `runtime/speech-cuda/` (CUDA) are included in the repository and provide `speech.exe`, `speech.dll` and `ggml*.dll` (speech.cpp v0.19.0)

Build and run:

```powershell
cargo build --release
copy target\release\irodori-rust.exe .\irodori-rust.exe
.\irodori-rust.exe
```

Download a TTS model before offline use with `.\irodori-rust.exe pull irodori-tts-v5:q5_k` or from the GUI Models tab.

## Verification (Measured Values)

### Unit Tests and Official Binary

- `cargo test` on the 1.0.3 tree: **51 passed / 0 failed** (0 ignored). Release build (`cargo build --release`): success, 14 existing dead-code warnings.
- Official executable at the repository root (**`irodori-rust.exe`**), synced from the release build and committed in `b991d54`:
  - Size: **20,114,944 bytes**
  - SHA-256: **`8215acca9511f89927578ad22e4c87e0e9e5207f923586ee43d746736266b62d`**
- Binary checks: `irodori-rust.exe --version` outputs **`irodori-rust 1.0.3`**; the string `Irodori-Rust v1.0.3` occurs 2 times in the binary and `Irodori-Rust v1.0.2` occurs 0 times; `git show HEAD:irodori-rust.exe` is byte-identical to the file on disk (same SHA-256).
- Tag/remote checks: local `HEAD`, `origin/main` and `refs/tags/v1.0.3` all equal `35b34f74826161d51b3a05d351328e0431791e12`; working tree clean after push.

### HTTP API Security (Official `irodori-rust.exe`, Isolated Workspace)

Measured with `irodori-rust.exe serve --host 127.0.0.1 --port <ephemeral>` using the official 1.0.3 binary in a temporary `IRODORI_ROOT`:

- Startup token: **64 characters**, all lowercase hex (`[0-9a-f]`).
- All responses, including errors, carry `X-Content-Type-Options: nosniff` and `Cache-Control: no-store`.

| Request | Auth / headers | Measured result |
|---|---|---|
| `GET /healthz` | none | **401**, `WWW-Authenticate: Bearer` |
| `GET /healthz` | `Authorization: Bearer deadbeef` (wrong token) | **401**, `WWW-Authenticate: Bearer` |
| `GET /healthz` | `Authorization: Bearer <token>` | **200**, body `{"models":"standard v5 / v5-MF / PDD-4 / PDD-2","speech_cpp":"0.19.0","status":"healthy","version":"1.0.3"}` |
| `GET /healthz` | `X-Irodori-Token: <token>` | **200** |
| `GET /healthz` | valid token, `Host: evil.example` | **403** (`Host header must be loopback ...`) |
| `GET /healthz` | valid token, `Origin: http://evil.example` | **403** (`cross-origin requests are not allowed`) |
| `GET /healthz` | valid token, `Origin: http://127.0.0.1:<port>` | **200** |
| `GET /healthz` | valid token, `Host: localhost:<port>` | **200** |
| `POST /v1/irodori/synthesize` | none | **401**, `WWW-Authenticate: Bearer` |

- Unit tests also assert 64-hex token generation, that two generated tokens differ, token candidate parsing (`Bearer` accepted, `Basic` rejected), loopback host parsing (including bracketed IPv6 and ports) and constant-time comparison.

### CUDA Runtime Selection and Synthesis

- `irodori-rust.exe devices` with no overrides and all CUDA entries stripped from `PATH`/`CUDA_PATH` removed: listed **`CUDA0` (NVIDIA GeForce RTX 5060 Ti)** and `CPU`; auto selection chose `CUDA0`.
- Forced fallback `CUDA_VISIBLE_DEVICES=-1`: listed `Vulkan0`, `Vulkan1`, `CPU`; the Vulkan/CPU `runtime/speech` was selected.
- Post-integration CLI `synth` with the official 1.0.3 executable (`irodori-tts-v5:f16`, seed 42, auto device, no env override, CUDA stripped from `PATH`): `実行機器: CUDA0`, stderr empty:
  - short 17-character text: **3.10 s**, WAV **622,124 bytes**
  - 60 s fixed length (`--seconds 60`): **8.95 s**, WAV **8,640,044 bytes**

### Vulkan vs CUDA (from `md/vulkan-vs-cuda.md`, before FlashAttention)

Same RTX 5060 Ti, F16 model, seed 42, CLI wall time:

| Case | Vulkan1 | CUDA0 (BF16) | Result |
|---|---:|---:|---|
| Short text (17 chars) | 3.20 s | 3.35 s | CUDA ~5% slower |
| Medium text (105 chars) | 5.95 s | 5.92 s | ~equal |
| Long text (231 chars) | 11.31 s | 10.63 s | CUDA ~6% faster |
| 60 s fixed length | 13.45 s | 12.76 s | CUDA ~5% faster |

Per-process peak VRAM (`GPU Process Memory(*)\Dedicated Usage`):

| Case | Vulkan1 | CUDA0 | Difference |
|---|---:|---:|---:|
| Short text (17 chars) | 2,956–3,008 MiB | 3,160 MiB | CUDA ~150–200 MiB more |
| Medium text (105 chars) | 3,426–3,999 MiB | 3,280 MiB | CUDA ~150–700 MiB less |
| 60 s fixed length | 4,803 MiB | 3,842 MiB | CUDA ~960 MiB less (~20%) |

- The report also records per-stage timings (`sampling`, `codec`, `first_audio`), the BF16 compute-type comparison, selection/fallback runs and what was not measured.

### FlashAttention vs Two-Matrix-Product Attention on CUDA

Both series used the built-in CUDA runtime, `GGML_CUDA_CUBLAS_COMPUTE_TYPE=bf16`, `irodori-tts-v5:f16`, seed 42, same reference WAV, CLI wall time:

| Input | CUDA Products (before) | CUDA FlashAttention (enabled) | Reduction |
|---|---:|---:|---:|
| Short (17 chars) | 3.52 s (runs 3.50, 3.54) | 3.305 s (runs 3.29, 3.32) | ~6% faster |
| Medium (105 chars) | 6.18 s (runs 6.23, 6.13) | 5.385 s (runs 5.34, 5.43) | ~13% faster |
| Long (231 chars) | 10.545 s (runs 10.86, 10.23) | 7.535 s (runs 7.54, 7.53) | ~29% faster |
| 60 s fixed | 12.53 s | 9.19 s | ~27% faster |

Per-process peak VRAM:

| Input | CUDA Products | CUDA FlashAttention | Difference |
|---|---:|---:|---:|
| Medium (105 chars) | 3,317.5 MiB | 3,255.5–3,257.5 MiB | ~60 MiB less |
| 60 s fixed | 4,119.5 MiB | 3,421.5 MiB | ~698 MiB less (~17%) |

- Output WAV byte sizes were identical between Products and FlashAttention in this series: 622,124 B (short), 3,335,084 B (105 chars), 6,808,364 B (231 chars), 8,640,044 B (60 s).
- PCM waveforms are **not bit-identical**. Relative RMS difference versus signal RMS in this series: short **8.6%**, 105 chars **42.0%**, 231 chars **87.2%**, 60 s **11.2%**.
- A separate ASR content check (`reazonspeech-nemo-619M-v2-Q8_0`, CPU) on three additional inputs (short 32 chars / 6.56 s, medium 70 chars / 12.68 s, long 218 chars / 44.48 s) gave identical transcriptions for short and medium, and for the long input only the spelling `忙しい` vs `いそがしい` (same reading); all three `stop: complete`. Output duration (6.56 / 12.68 / 44.48 s), peak (-0.0 dBFS both), RMS difference (≤0.08 dB), clipping sample counts and byte sizes were identical; waveform correlation was 0.9991 / 0.9949 / 0.75.
- Listening quality / subjective evaluation was **not performed**. Audio quality of the FlashAttention path is therefore not established beyond these objective checks.

### Documentation and Changelog Checks

- `Cargo.toml` and `Cargo.lock` package version: `1.0.3`; no `1.0.2` version references remain in `README.md`, `ja/README.md`, `docs/USAGE.md` or `docs/USAGE.ja.md` (0 occurrences each).
- `md/changelog.md` contains `## v1.0.3` with the release-notes link `https://github.com/ussoewwin/Irodori-Rust-GUI/releases/tag/v1.0.3`.
- The new `.md` files and edited Markdown files preserve their existing line-ending conventions (LF for `md/changelog.md`, CRLF for README/USAGE/Cargo.toml).

## Operational Notes and Limitations

- **CUDA build architecture**: `runtime/speech-cuda/` was compiled with `CMAKE_CUDA_ARCHITECTURES=120a-real` and measured on an NVIDIA GeForce RTX 5060 Ti (compute capability 12.0). Other NVIDIA architectures were not tested with this bundled build. To force the previous Vulkan/CPU runtime, set `IRODORI_SPEECH_DIR=<workspace>\runtime\speech`.
- **CUDA 13 runtime DLLs** (`cudart64_13.dll`, `cublas64_13.dll`, `cublasLt64_13.dll`) are not bundled; the app searches `CUDA_PATH` and `%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v*\bin\x64` (and `bin`). If the CUDA runtime files are missing, or the `speech.exe devices` probe reports no CUDA device, the app falls back to `runtime/speech/`.
- **Automatic `bf16` compute type**: the app sets `GGML_CUDA_CUBLAS_COMPUTE_TYPE=bf16` only when the variable is unset; an explicitly set value is kept.
- **FlashAttention**: enabling it changes the numerical attention path (`Attention::Products` → `Attention::Flash` / `ggml_flash_attn_ext` on CUDA). As documented above, output waveforms differ, and listening quality was not evaluated. There is no GUI switch between Products and Flash; use `IRODORI_SPEECH_DIR=<workspace>\runtime\speech` to run the Vulkan/CPU runtime, or replace the CUDA runtime files to revert to the previous CUDA build. The upstream comment that FlashAttention on Vulkan was slower / about 4 dB worse on an RTX 2080 refers to Vulkan and does not by itself establish CUDA quality either way.
- **HTTP API authentication**: every request, including `GET /healthz`, now requires the per-start token; clients must read the token from the GUI Settings → Local HTTP API box or the `irodori-rust serve` startup output. Tokens are not persisted, so they change after every restart. Host/Origin checks reject requests whose `Host` is not loopback (for example requests rewritten by a reverse proxy) or whose `Origin` is not a local `http://` origin.
- **Long-text split toggle**: `Settings.long_split_enabled` is persisted; when any line exceeds the model limits, generation switches it on automatically. Text within both model limits is not split unless the per-card split button is pressed.
- **Documentation screenshots and UI walkthrough**: the 12 screenshots under `docs/images/` and the USAGE UI-layout walkthrough were not regenerated/rewritten for v1.0.3 and still show the v1.0.2 UI (including the `v1.0.2` top-bar badge and the pre-three-pane layout). Current-version strings and the CUDA/HTTP sections were updated; the v1.0.3 editor and control changes are described in `md/changelog.md` and this release note.
- **Existing limitations unchanged**: HTTP is loopback-only; WebSocket streaming is not implemented; HTTP synthesis does not apply per-card voice effects; GUI script browser lists only `last_project`; CLI help text is Japanese only; Chinese UI relies on Windows CJK fonts; MP3 export requires FFmpeg with `libmp3lame`; model/voice deletion has no confirmation dialog.
- **Previous tags unchanged**: `v1.0.2` at `390cd11f354b6bedc6434e79281198f037f48efa`, `v1.0.1` at `acf4dff1f6dc46ae9a5a1c1de70bf1902fa61552`, `v1.0.0` at `2fbfe6929a50396495f077a3c174cac4f7ad5c20`; `v1.0.3` at `35b34f74826161d51b3a05d351328e0431791e12`.

---

## Post-v1.0.3 Updates on main (Addendum, 2026-12-25)

The release-notes body above records tag `v1.0.3` (`35b34f74826161d51b3a05d351328e0431791e12`) exactly as measured at tag creation. The following commits landed on `main` **after** tag `v1.0.3`, so the historical figures and paths above differ from `main`:

- **`mp3_vbr_quality` default is now `0`** (`c232868`): `Settings::default()`, the out-of-range fallback (`>9` → `0`) and `Mp3Options::default()` all use `0` (previously `2`), and MCP `update_settings` / `synthesize` / `export_bundle` schema descriptions were updated to match. The root `irodori-rust.exe` synced after this change (and re-synced in the docs/push batch) has SHA-256 `d5f4f80ffad33e4e39009f2c9252684d39f50b559986637d5050eff9751ecdc6` (size **20,114,944 bytes**; `initially 0` present, `initially 2` absent). Tag `v1.0.3` itself still contains the pre-change exe (`8215acca…`, default `2`).
- **Documentation layout moved from `docs/` to `md/`** (`8f773f2`, `8227cd4`): the `docs/` directory no longer exists. Wherever this release note refers to `docs/USAGE.md`, `docs/USAGE.ja.md`, `docs/images/` or `docs/vulkan-vs-cuda*.md`, the current `main` paths are `md/USAGE.md`, `md/USAGE.ja.md`, `md/images/` and `md/vulkan-vs-cuda*.md`. Markdown links in this file that use `blob/main/md/` are up to date.
- **UI screenshots and README / USAGE regenerated** (`1de6381`): the statement above that documentation screenshots were not regenerated applied to tag `v1.0.3` only. On current `main`, all 12 screenshots under `md/images/en/` and `md/images/ja/` and the README / USAGE editor walkthroughs reflect the three-pane UI (`Irodori-Rust v1.0.3`) and `VBR quality: 0`.
- **Long-split toggle auto-ON rule (code-verified clarification)** (`card_text_is_long` in `src/app.rs`): the toggle `long_split_enabled` is set to `true` and saved to `config/settings.json` when any non-empty card has `estimate_seconds > 60` **or** tag-stripped length (`plain_length`) `> 360`. Actual text splitting inside the split path still triggers **only** on model limits (`max_text_tokens` or `max_seconds` = 60 s, disabled when manual `seconds` is set).
- **`Settings` has 29 fields**: `long_split_enabled` makes `Settings` 29 fields (the 28-field descriptions above and in the tag are from before that field was added to `main`'s docs; corrected in README / USAGE on `main`).
- **FlashAttention VRAM savings section**: §11 of `md/vulkan-vs-cuda.md` and `md/vulkan-vs-cuda.ja.md` now documents VRAM savings explicitly (same-series Products comparison: ~698 MiB / ~16.9% lower at 60 s, ~60 MiB lower at 105 chars; cross-series Vulkan reference: ~1,381.5 MiB lower at 60 s; O(N²) vs tiled-attention mechanism and practical VRAM-saving features).
