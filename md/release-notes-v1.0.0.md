# Irodori-Rust-GUI v1.0.0 — First Public Release

## Overview

**Irodori-Rust-GUI** is a native Windows desktop voice studio for **Irodori-TTS v5**, written in **Rust** with **eframe / egui 0.38.1 (glow)**. It runs the local inference engine **speech.cpp v0.19.0** (GGML / Vulkan / CPU, MIT License) through the C ABI of `speech.dll`, and is distributed under the **MIT License**.

- Release tag: `v1.0.0` → commit **`2fbfe6929a50396495f077a3c174cac4f7ad5c20`** (tag re-pointed to the latest `main`; it previously pointed to `0783303`)
- **Tag state**: the tag `v1.0.0` now points to the latest `main` (`2fbfe6929a50396495f077a3c174cac4f7ad5c20`), so GitHub's tag-based **Source code** archives include MP3 export, the detailed MP3 quality settings and the current UI screenshots (all files below are those of `main` at this commit).
- Version reported by GUI, CLI (`--version`) and MCP `serverInfo.version`: **`1.0.0`**
- Model weights (GGUF files) are **not bundled** in the repository or source archives. Models are downloaded on demand via the GUI Models tab, CLI `pull`, or automatic download on first synthesis, with **HTTP Range resume and SHA-256 verification**.

---

## Supported Models (9 Models)

All nine curated IDs can be selected in the GUI Models tab, passed to `--model` / `pull` on the CLI, sent to the HTTP API `model` field, and used with the MCP `synthesize` / `download_model` tools.

| Canonical ID | Family | Precision | Default steps | File size (approx.) | Exact size (bytes) | Voice design | CFG | Lightweight decoder (`w768-48k`) |
|---|---|---|---:|---|---:|---|---|---|
| `irodori-tts-v5:f16` | Standard v5 | F16 (non-quantized) | 40 | 2.75 GB | 2,747,820,800 | Yes | Yes | No |
| `irodori-tts-v5:q8_0` | Standard v5 | Q8_0 | 40 | 1.66 GB | 1,658,369,632 | Yes | Yes | No |
| `irodori-tts-v5:q5_k` | Standard v5 (default) | Q5_K | 40 | 1.25 GB | 1,250,495,200 | Yes | Yes | No |
| `irodori-tts-v5-mf:f16` | Official fast v5-MF | F16 (non-quantized) | 4 | 2.73 GB | 2,727,357,792 | No | No | No |
| `irodori-tts-v5-mf:q8_0` | Official fast v5-MF | Q8_0 | 4 | 1.65 GB | 1,647,491,296 | No | No | No |
| `irodori-tts-v5-pdd4:f16` | PDD-4 (DeNA distilled) | F16 (non-quantized) | 4 | 2.85 GB | 2,849,323,584 | Yes | No | Yes |
| `irodori-tts-v5-pdd4:q8_0` | PDD-4 (DeNA distilled) | Q8_0 | 4 | 1.76 GB | 1,759,757,216 | Yes | No | Yes |
| `irodori-tts-v5-pdd2:f16` | PDD-2 (DeNA distilled) | F16 (non-quantized) | 2 | 2.85 GB | 2,849,159,488 | Yes | No | Yes |
| `irodori-tts-v5-pdd2:q8_0` | PDD-2 (DeNA distilled) | Q8_0 | 2 | 1.76 GB | 1,759,669,920 | Yes | No | Yes |

Model selection and alias rules:
- Default model: `irodori-tts-v5:q5_k`.
- Full-size F16 models are FP16 GGUF files without quantization. `:f16` is never remapped to `q8_0`.
- Model IDs and aliases are case-insensitive (`trim` + ASCII lowercase normalization). Shared across GUI, CLI (`pull` / `synth --model`), HTTP API and MCP.
- Short aliases for standard v5 F16: `f16`, `fp16`, `full`, `fullsize` (all resolve to `irodori-tts-v5:f16`).
- Other examples: `q8` / `q8_0` → `irodori-tts-v5:q8_0`; `q5` / `q5_k` / `v5` / `default` → `irodori-tts-v5:q5_k`; `mf` / `v5-mf` → `irodori-tts-v5-mf:q8_0`; `pdd4` / `pdd-4` / `pdd_4` → `irodori-tts-v5-pdd4:q8_0`; `pdd2` / `pdd-2` / `pdd_2` → `irodori-tts-v5-pdd2:q8_0`. Use canonical IDs (case-insensitive) for MF / PDD F16 variants.
- Legacy ID compatibility: `irodori-tts-v5:q4_k` → `irodori-tts-v5:q5_k`; `irodori-tts-v5-mf:q4_k` and `:q5_k` → `irodori-tts-v5-mf:q8_0`.
- Unknown IDs return an error listing all 9 canonical IDs.
- Total download size for all 9 models combined is **19,249,444,928 bytes (~19.25 GB / 17.93 GiB)**; you only need to download the models you use.

---

## Features

### GUI and Languages
- **Six UI languages**: Japanese, English, Simplified Chinese, Traditional Chinese, French and Spanish. Switchable from Settings with immediate effect and persisted to `config/settings.json`.
- **UI scale**: combo options 100 / 110 / 125 / 150% (`ui_scale` field range `0.8–1.6`).
- **Fonts**: bundled Zen Maru Gothic plus Windows CJK fonts (`msyh.ttc` / `msjh.ttc` / `seguisym.ttf`) loaded at runtime for Chinese and symbol glyphs.
- **Navigation**: left menu with six tabs (Audio / Voices / Models / Dictionary / Settings / Credits), registered voice count, curated model count (`9`), output folder button, and the rabbit logo at the bottom when vertical space allows.
- **Output format setting**: **Settings → Output format** (`output_format` in `config/settings.json`, default `wav`) selects `WAV (24bit PCM)` or `MP3` for auto-export. Selecting `MP3` expands the **MP3 audio quality settings** panel directly below it.

### Script Editor and Generation
- **Script cards**: multiple lines with 18-character preview tabs, add / move up / move down / duplicate / delete, and automatic splitting of long text (target ~50 s per chunk, up to 360 non-tag characters).
- **Per-card inputs**: text (tags allowed), voice selector, Style Caption (falls back to voice style when empty), continuation from previous line (disabled on the first card), speed (`0.75–1.5`), trailing silence (`0–10` s), and per-line status (`未生成` / `完了` / `失敗` saved values, displayed translated).
- **Generation settings (all cards)**: `steps` (1–120), `duration_scale` (0.5–1.5), `seed`, `cfg_scale_text` / `speaker` / `voice` / `style` / `tag`, `cfg_guidance_mode` (`independent` / `alternating`), `cfg_min_t` / `cfg_max_t`, `cfg_min_t_voice` / `style` / `tag`, `sway_coeff`, `seconds` (0.5–60), `speaker_kv_scale`, `truncation_factor`, and `rescale_k` + `rescale_sigma` (must be set together). CFG is effective on standard `irodori-tts-v5:*` models only.
- **Undo / Redo**: up to 100 input snapshots (cards, generation settings, dictionary toggle), with card results and status restored by card ID. Toolbar buttons and `Ctrl+Z` / `Ctrl+Y` (`Ctrl+Shift+Z`) shortcuts.
- **Persistence**: project JSON is auto-saved under `projects/` on edits, settings are saved to `config/settings.json`, and the app restores `last_project` on launch.

### Voice Effects (Per-Card, 8 Vertical Sliders)
Located at the top of the Editor's scrollable area in the **Voice effects** collapsible panel (open by default; scrolls together with card inputs). Each control is laid out vertically as label above, vertical slider in the middle, and numeric input box below, with a **Reset defaults** button underneath.

| Control | Default | Range | Processing |
|---|---:|---|---|
| Volume | 1.00× | 0.00–2.00× | Waveform gain (clipped); 1.0 is a no-op |
| Pitch | 1.00× | 0.50–2.00× | FFmpeg `rubberband=pitch=<value>:formant=preserved` (formant and duration preserved; FFmpeg required when `!= 1.0`) |
| Intonation | 1.00× | 0.00–2.00× | Adds Style Caption intonation instruction when `\|intonation - 1.0\| > 0.05` plus loudness envelope expansion/flattening when `abs(intonation - 1.0) > 0.02` |
| Short pause | 150 ms | 0–500 ms | Sets interior silence gaps shorter than 280 ms to this length |
| Long pause | 370 ms | 80–2000 ms | Sets interior silence gaps of 280 ms or longer to this length |
| Joy | 0.00 | 0.00–1.00 | Joy instruction in Style Caption when `> 0.02` |
| Anger | 0.00 | 0.00–1.00 | Anger instruction in Style Caption when `> 0.02` |
| Sadness | 0.00 | 0.00–1.00 | Sadness instruction in Style Caption when `> 0.02` |

- Processing order: **pauses → intonation envelope → volume → pitch (rubberband) → speed (FFmpeg atempo) → trailing silence**; unchanged stages are skipped. Short/long pause processing is skipped when both values are within 0.5 ms of their defaults.
- Integrated with undo/redo, portable input documents, generation signatures and CLI `synth`.

### Voice Management
- **Clone registration**: register a voice from a local audio file (`1–120` seconds). Non-WAV inputs (MP3 / FLAC / OGG / M4A / AAC, etc.) are converted with FFmpeg; all stored reference files are normalized to **mono 48 kHz 24-bit WAV** in `voices/<id>/`. Out-of-range audio is rejected.
- **Voice design**: generate candidate voices from a voice caption (and optional style caption) and register a chosen candidate. Supported on models with `supports_voice_design` (standard v5 and PDD-4 / PDD-2; not v5-MF).
- **Edit and maintenance**: rename, change model or Style Caption, set an avatar icon (`png`, `jpg`, `jpeg`), replace reference audio, preview, and delete registered voices (referenced `voices/<id>/` files remain on disk after deletion).

### Reading Dictionary
- Stores surface-form → reading pairs in `config/reading_dictionary.json`.
- Tag markup such as `[...]` and `<soft>` is preserved while body text (including text inside `<soft>…</soft>`) is replaced; original text is not modified.
- Applies per card when `dictionary_enabled` is on, with an optional dictionary toggle per card project.

### Export and Input Documents
- **Auto-export**: writes each finished line to `outputs/exports` (or the custom folder) in the format set by **Output format** (`output_format`, default `wav`): `wav` copies the 24-bit PCM WAV; `mp3` encodes it to MP3 via FFmpeg `libmp3lame` using the MP3 quality settings below.
- **File name pattern**: tokens `$連番$`, `$話者名$`, `$テキスト$`, `$日付$` (used as configured in `pattern`); optional same-name `.txt` sidecar.
- **Combined WAV / MP3 / ZIP**: GUI toolbar buttons **Save combined WAV…** (always one WAV), **Save combined MP3…** (always one MP3) and **Save combined ZIP…** (a ZIP of per-line WAVs with optional sidecar TXT). Export is refused when any non-empty card is ungenerated or its generation signature differs from current inputs. `bundle_gap_seconds` (`0–5` s, default `0.0`) inserts extra silence between cards in combined WAV and combined MP3 exports (not ZIP).
- **Portable input documents**: save/load `irodori-input` v1 JSON containing inputs only (no rendered results or absolute audio paths); voices not in the target installation are kept as missing voices so they can be reassigned.

### MP3 Export and Quality Settings
- **Encoder**: all MP3 output uses FFmpeg **`libmp3lame`** (`IRODORI_FFMPEG` → `runtime/ffmpeg/bin/ffmpeg.exe` → `PATH` lookup). If FFmpeg or `libmp3lame` is missing, MP3 export fails with an explicit error and never silently writes a WAV.
- MP3 files are written with the Xing/LAME header, so the decoded MP3 length matches the pre-encode audio duration (encoder delay and padding are trimmed by the decoder).

| Setting (`settings.json` / MCP / HTTP override) | Default | Allowed values / range | Effect |
|---|---|---|---|
| `output_format` | `wav` | `wav` / `mp3` | Default format for auto-export and MCP `synthesize` |
| `mp3_mode` | `vbr` | `vbr` / `cbr` / `abr` | VBR (`-qscale:a`), CBR fixed (`-b:a`), or ABR target average (`-b:a` with `-abr 1`) |
| `mp3_bitrate_kbps` | `192` | integer `8`–`320` (kbps) | CBR bitrate or ABR target bitrate (unused in `vbr`) |
| `mp3_vbr_quality` | `2` | integer `0`–`9` | LAME VBR quality (`0` highest quality, `9` smallest size) |
| `mp3_sample_rate` | `0` | `0` or `48000` `44100` `32000` `24000` `22050` `16000` `12000` `11025` `8000` | `0` keeps source sample rate; non-zero resamples (`-ar`) |
| `mp3_channels` | `1` | `1` / `2` | `1` mono or `2` stereo (`-ac`) |
| `mp3_bit_reservoir` | `true` | boolean | Bit reservoir (`-reservoir`) |
| `mp3_joint_stereo` | `true` | boolean | Joint stereo (`-joint_stereo`), passed only when `mp3_channels` is `2` |

CBR bitrate steps and ABR bounds depend on the effective sample rate (invalid combinations fail with an explicit error listing allowed values — never silently rounded):

| Effective sample rate | Allowed CBR bitrates (kbps) | Allowed ABR target range (kbps) |
|---|---|---|
| `48000`, `44100`, `32000` (also source ≥ 32 kHz when `mp3_sample_rate` = `0`) | `32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320` | `32`–`320` |
| `24000`, `22050`, `16000` | `8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160` | `16`–`160` |
| `12000`, `11025`, `8000` | `8, 16, 24, 32, 40, 48, 56, 64` | `8`–`64` |

### CLI Subcommands
Run `irodori-rust.exe` with:
- `devices` — list compute devices (Vulkan GPU / iGPU / CPU).
- `models` — list catalog models and download status.
- `pull <model_id>` — download a model with Range resume and SHA-256 verification.
- `synth` — synthesize from the command line (`--text` required, `--out` default `output.wav`, `--model`, `--ref-wav`, `--voice-id`, `--style-caption`, `--voice-caption`, `--device`, `--steps`, `--seed`, `--seconds`, `--duration-scale`, `--continuation-wav`, `--original-text`, effect flags `--volume`, `--pitch`, `--intonation`, `--short-pause`, `--long-pause`, `--joy`, `--anger`, `--sadness`). **MP3 options**: `--format wav|mp3` (explicit format; overrides `out` extension and `settings.json`), or `--out name.mp3` when `--format` is omitted; `--mp3-mode vbr|cbr|abr`, `--mp3-bitrate <kbps>`, `--mp3-vbr-quality <0-9>`, `--mp3-sample-rate <hz>` (`0` = source), `--mp3-channels <1|2>`, `--mp3-bit-reservoir <0|1|true|false>`, `--mp3-joint-stereo <0|1|true|false>`. CLI MP3 flags apply only to that run and do not modify `settings.json`.
- `serve [--host 127.0.0.1] [--port 9880]` — start the local HTTP API server (loopback only).
- `play` — play back a WAV file.
- `--mcp` or `mcp` (first argument) — start the stdio MCP server.
- `--version` (`-V`, `version`) — print `irodori-rust 1.0.0`.

### Local HTTP API
- Bind restricted to loopback (`127.0.0.1` / `localhost` / `::1`); default port **9880**.
- Controlled from **Settings → Local HTTP API** in the GUI (start/stop buttons or auto-start on launch, `http_api_enabled`) or `irodori-rust serve`.

| Method | Path | Description |
|---|---|---|
| GET | `/healthz`, `/health` | Health JSON |
| GET | `/devices` | Available compute devices |
| GET | `/v1/models` | 9-model list with download status (`fetched`) |
| GET | `/v1/voices` | Registered voices |
| GET | `/` | Plain-text endpoint summary |
| POST | `/v1/irodori/synthesize` | Native JSON synthesis request; returns audio bytes directly |
| POST | `/v1/audio/speech` | OpenAI-compatible request (`input` alias of `text`, `instructions` alias of `style_caption`); supports phrase streaming with `stream=true` (`speed != 1.0` not supported with streaming) |

**Format & MP3 parameters**: `response_format` accepts `wav`, `pcm` or `mp3` (default `wav`). With `mp3`, the response is HTTP 200 with `Content-Type: audio/mpeg` and `X-Sample-Rate` equal to the output MP3 sample rate. MP3 is **not supported with `stream: true`** (returns HTTP 400 `response_format 'mp3' is not supported with stream=true.`). Per-request MP3 quality overrides `mp3_mode`, `mp3_bitrate_kbps`, `mp3_vbr_quality`, `mp3_sample_rate`, `mp3_channels`, `mp3_bit_reservoir` and `mp3_joint_stereo` are read from the top level or from an `irodori` object (ranges match the table above).

### Built-in MCP Server (Agent Control)
- **Launch**: `irodori-rust.exe --mcp` (or `mcp` as the first argument). Communicates over **stdio with newline-delimited JSON-RPC 2.0** (one JSON object per line, no `Content-Length` framing); exits with code `0` on stdin EOF.
- **Protocol versions**: `2024-11-05`, `2025-03-26`, `2025-06-18` are echoed when requested; other requested versions default to `2025-06-18`.
- **Validation**: JSON Schema validation with `additionalProperties: false` on nested objects; omit keys to leave fields unset (explicit `null` is rejected for typed `generation` fields). Error text from the MCP process is English.
- **Result format**: success returns `isError: false` with pretty JSON in `content[0].text`; schema/execution failures return `isError: true` with a plain-text error string. `synthesize_script` reports partial run failures as `isError: false`, `ok: false`, `failed[]`.
- **25 tools**:

| Group | Tools (count) |
|---|---|
| Status and settings | `get_status`, `list_devices`, `get_settings`, `update_settings` (4) |
| Models and memory | `list_models`, `download_model`, `delete_model`, `unload_model` (4) |
| Voices | `list_voices`, `register_voice`, `update_voice`, `replace_voice_audio`, `delete_voice`, `design_voice` (6) |
| Synthesis and bundles | `synthesize`, `synthesize_script`, `export_bundle` (3) |
| Scripts | `list_scripts`, `get_script`, `create_script`, `update_script`, `delete_script` (5) |
| Reading dictionary | `list_dictionary`, `set_dictionary_entry`, `delete_dictionary_entry` (3) |
| **Total** | **25** |

- **MP3-related tool arguments and results**:
  - `synthesize`: `format` (`"wav"` or `"mp3"`; default priority ① `format` → ② `out` extension `.mp3`/`.wav` → ③ `settings.output_format`) plus optional `mp3_*` overrides (ranges per table above). Output extension is appended when `out` has none; a conflicting `.wav`/`.mp3` extension vs the chosen format fails (`Output extension ... does not match format ...`). Returns `format` (`"wav"`/`"mp3"`) and, for MP3, an `mp3` options object and `sample_rate` equal to the output rate (`duration_seconds` matches decoded MP3 length).
  - `synthesize_script`: `output_format` (`"wav"` or `"mp3"`) overrides auto-export format for this run only without modifying `config/settings.json`; MP3 encoding uses `settings.json` `mp3_*` quality values.
  - `export_bundle`: `format` enum is now `"wav"` / `"mp3"` / `"zip"` (default `"wav"`). Accepts `mp3_*` overrides; `gap_seconds` applies to both WAV and MP3 bundles (`format: "zip"` with `gap_seconds > 0` fails with `gap_seconds is only supported for WAV and MP3 bundles, not ZIP.`). Returns `format`, `duration_seconds` (combined length for WAV and MP3, `0.0` for ZIP) and `mp3` when `format` is `"mp3"`.
  - `get_settings` returns all **28 `Settings` fields** (`output_format` and the seven `mp3_*` fields included); `update_settings` accepts **22 editable arguments** (adds `output_format`, `mp3_mode`, `mp3_bitrate_kbps` 8–320, `mp3_vbr_quality` 0–9, `mp3_sample_rate` enum, `mp3_channels` `1`/`2`, `mp3_bit_reservoir` and `mp3_joint_stereo` to the previous 14).

Client configuration example (replace `<path-to-Irodori-Rust>` with your local repository folder):

```json
{
  "mcpServers": {
    "irodori": {
      "command": "<path-to-Irodori-Rust>/irodori-rust.exe",
      "args": ["--mcp"],
      "cwd": "<path-to-Irodori-Rust>"
    }
  }
}
```

---

## Documentation

- English README: [`README.md`](https://github.com/ussoewwin/Irodori-Rust-GUI/blob/main/README.md)
- Japanese README: [`ja/README.md`](https://github.com/ussoewwin/Irodori-Rust-GUI/blob/main/ja/README.md)
- Detailed user guides (UI screenshots, all settings, HTTP / MCP / CLI / data formats, troubleshooting):
  - [`docs/USAGE.md`](https://github.com/ussoewwin/Irodori-Rust-GUI/blob/main/docs/USAGE.md) (English)
  - [`docs/USAGE.ja.md`](https://github.com/ussoewwin/Irodori-Rust-GUI/blob/main/docs/USAGE.ja.md) (Japanese)
- Changelog: [`md/changelog.md`](https://github.com/ussoewwin/Irodori-Rust-GUI/blob/main/md/changelog.md)
- UI screenshots in `docs/images/en/` and `docs/images/ja/` were retaken on the current MP3 UI (`v1.0.0` title bar, `Save combined MP3…` / `まとめMP3保存…` buttons, 9-model navigation, and `06-settings.png` showing `Output format: MP3` with the MP3 quality panel).
- Licenses: [`LICENSE`](https://github.com/ussoewwin/Irodori-Rust-GUI/blob/main/LICENSE) (MIT) and [`licenses/THIRD-PARTY-NOTICES.md`](https://github.com/ussoewwin/Irodori-Rust-GUI/blob/main/licenses/THIRD-PARTY-NOTICES.md)

## Building from Source

Requirements:
- **Windows 10 / 11 (x64)**
- **Rust stable toolchain** (`cargo` / `rustc`)
- **Vulkan-capable GPU driver** recommended (CPU devices are also listed via `devices`)
- **FFmpeg** on `PATH`, in `runtime/ffmpeg/bin`, or via the `IRODORI_FFMPEG` environment variable — required when `pitch != 1.0` (rubberband), `speed != 1.0` (atempo), converting non-WAV reference audio, or exporting **MP3** (with `libmp3lame` support)
- `runtime/speech/` (included in the repository) provides `speech.exe`, `speech.dll` and `ggml*.dll` (speech.cpp v0.19.0)

Build and run:

```powershell
cargo build --release
.\irodori-rust.exe
```

The release executable is written to `target/release/irodori-rust.exe` (the repository root `irodori-rust.exe` is the same synchronized binary). Download models before offline use with `.\irodori-rust.exe pull irodori-tts-v5:q5_k` or from the GUI Models tab.

## Verification (Measured Values)

### Earlier Verification (commit `0783303`, before MP3 was added)

- `cargo test --release`: **26 passed, 0 failed**.
- Synchronized release executable (`irodori-rust.exe` and `target/release/irodori-rust.exe` identical):
  - Size: **18,610,176 bytes**
  - SHA-256: **`e6b5b5f114d301839fb701675926317ba6a6fd68f2ae0905f67b0b41d16a15b5`**
- `irodori-rust.exe --version`: printed `irodori-rust 1.0.0`.
- Live MCP stdio session on this executable:
  - `initialize` returned `protocolVersion: "2025-06-18"` and `serverInfo: {"name":"irodori-rust","title":"Irodori-Rust-GUI","version":"1.0.0"}`.
  - `tools/list` returned **25 tools**.
  - `get_status` returned `isError: false` with `counts.models_total: 9` (plus workspace-specific counts `models_fetched: 6`, `voices: 3`, `scripts: 5`, `dictionary_entries: 0` on the build machine) and clean exit (`0`) on stdin close.

### Verified on Current Code (`main` `2fbfe69` / MP3 `ceb84d3`, includes MP3)
- `cargo test --release`: **30 passed, 0 failed**.
- Synchronized release executable (`irodori-rust.exe` and `target/release/irodori-rust.exe` identical): size **18,865,152 bytes**, SHA-256 **`e688396df043faed658da19d69f1d24e8a238342e59fdbec16a9e5b1acbe5418`**.
- Live CLI MP3 synthesis (PDD-4 Q8_0, Vulkan1 / RTX 5060 Ti, FFmpeg 7.1-full `libmp3lame`):
  - VBR (`--mp3-mode vbr --mp3-vbr-quality 2`): `codec=mp3`, 48000 Hz, mono, decoded 3.88 s, peak 0.999.
  - CBR (`--mp3-mode cbr --mp3-bitrate 192 --mp3-sample-rate 44100 --mp3-channels 2 --format mp3`, even with `.wav` in `--out`): wrote `.mp3` with `codec=mp3`, **44100 Hz, 2 channels, exact 192,000 bps**, decoded 3.08 s, peak 0.905.
  - ABR (`--mp3-mode abr --mp3-bitrate 160`): `codec=mp3`, decoded 2.40 s, peak 0.897.
  - Invalid CBR bitrate (`--mp3-bitrate 150`): exited with code `1` and `CBR bitrate 150 kbps is not valid at 48000 Hz. Allowed kbps values: ...`, creating no MP3 file. Plain `.wav` output remained 24-bit PCM `RIFF/WAVE`.
- HTTP API MP3: `POST /v1/irodori/synthesize` with `response_format: "mp3"`, `mp3_mode: "cbr"`, `mp3_bitrate_kbps: 128`, `mp3_sample_rate: 44100`, `mp3_channels: 2` returned HTTP `200`, `Content-Type: audio/mpeg`, `X-Sample-Rate: 44100` with an MP3 stream of **44100 Hz, 2 channels, exact 128,000 bps**, peak 0.881. Default WAV returned `audio/wav` RIFF. `mp3` + `stream: true` and `mp3_vbr_quality: 10` both returned HTTP `400`.
- MCP MP3 on `irodori-rust.exe --mcp`: `get_settings` returned 28 keys; `update_settings` persisted MP3 values and rejected invalid `mp3_bitrate_kbps` (999) / `mp3_sample_rate` (22051). `synthesize` with `format: "mp3"` and extensionless `out` appended `.mp3` and returned `format: "mp3"` (`duration_seconds` 3.08 matched decoded 3.08 s); `.mp3` `out` without `format` produced exact CBR 160,000 bps. `synthesize_script` with `output_format: "mp3"` exported both cards as `.mp3` (saved `settings.json` unchanged); `export_bundle` with `format: "mp3"` and `gap_seconds: 0.3` produced an **11.54 s** MP3 (`duration_seconds` 11.54 = decoded 11.54 s, peak 0.962). GUI Settings screen verified to display `Output format: MP3`, the MP3 quality panel (with `Joint stereo` grayed out in mono) and top-bar `v1.0.0`. All temporary test files and settings were removed / restored.

### Model and API Measurements (GPU: RTX 5060 Ti 16 GB via Vulkan)

Measured with the release model catalog and implementation (F16 models fetched with SHA-256 verification):
- CLI `synth` (48 kHz / 24-bit mono WAV):
  - `irodori-tts-v5:f16`: audio 4.96 s, peak 0.983, 714,284 bytes
  - `irodori-tts-v5-mf:f16` (with `--ref-wav`): audio 3.76 s, peak 0.628, 541,484 bytes
  - `irodori-tts-v5-pdd4:f16`: audio 3.96 s, peak 0.691, 570,284 bytes
  - `irodori-tts-v5-pdd2:f16`: audio 3.24 s, peak 0.809, 466,604 bytes
- MCP `synthesize`:
  - alias `"f16"` → `irodori-tts-v5:f16` (4.08 s audio, 587,564 bytes)
  - mixed-case `"IRODORI-TTS-V5-PDD2:F16"` → `irodori-tts-v5-pdd2:f16` (2.32 s audio, 334,124 bytes)
  - `irodori-tts-v5-pdd4:f16` with lightweight decoder `codec_decoder: "w768-48k"` (2.84 s audio, 409,004 bytes)
- HTTP API: `GET /v1/models` returned 9 models (4 F16 with `fetched: true`); `POST /v1/irodori/synthesize` with `"model": "f16"` returned HTTP `200`, `Content-Type: audio/wav`, 599,084 bytes (RIFF/WAVE header verified).
- Scripted multi-voice conversation export (`synthesize_script` + `export_bundle` with `gap_seconds: 0.4` on 8 inter-line gaps, 9 lines): 53.08 s → 56.28 s (8,104,364 bytes).

## Operational Notes and Limitations

- **Model downloads require internet access** on first fetch; only models you select or synthesize with are downloaded.
- **GUI and MCP concurrency**: the GUI keeps settings, voices and projects in memory and auto-saves on changes. When MCP tools (or the CLI / HTTP API) modify shared files (`config/settings.json`, `voices/index.json`, `projects/*.json`), apply or read those changes after closing the GUI to avoid the GUI overwriting them with its in-memory state.
- **Script browsing in GUI**: there is no script-list browser dialog in the GUI; on launch it opens `last_project` (you can create a new script or switch files via JSON / MCP / HTTP / file placement under `projects/`).
- **CLI help text**: CLI usage / help output is written in Japanese (GUI supports six languages).
- **Chinese glyphs**: Traditional and Simplified Chinese UI strings rely on Windows system fonts (`msyh.ttc`, `msjh.ttc`, `seguisym.ttf`) loaded at runtime.
- **MP3 requirements and limits**: every MP3 export path (GUI auto-export, Save combined MP3, CLI, HTTP, MCP) requires FFmpeg with `libmp3lame`. MP3 over HTTP is non-streaming only (`stream=true` rejected with HTTP 400). GUI `Save combined ZIP…` and MCP `export_bundle` `format: "zip"` always store WAV files (combined MP3 is saved directly as a single `.mp3`).

