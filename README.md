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

A native **Rust** Windows desktop app for **Irodori-TTS v5**. The inference engine is **speech.cpp v0.19.0** (GGML / Vulkan / CPU, MIT License), called through the C ABI of `speech.dll`.

**Documentation:** [User Guide (English)](docs/USAGE.md) ｜ [使用解説書（日本語）](docs/USAGE.ja.md)

- Supported models (5 curated MIT models)
  - Standard v5 (40 steps, Q5_K / Q8_0) — voice design from captions, CFG
  - Official fast v5-MF (4 steps, Q8_0) — reference audio only
  - DeNA PDD-4 (4 steps, Q8_0) — voice design, fast decoder
  - DeNA PDD-2 (2 steps, Q8_0) — same as PDD-4, fastest
- Features
  - **UI**: 6 languages (Japanese / English / Simplified Chinese / Traditional Chinese / French / Spanish) switchable in Settings with immediate effect and saved to `config/settings.json`; UI scale 100 / 110 / 125 / 150% (applied immediately); bundled Zen Maru Gothic font plus Windows CJK fonts for Chinese
  - **Audio creation**: multi-line script cards, speaker selection, style captions, continuation from the previous line, speed (FFmpeg atempo), trailing silence, generation settings (CFG, steps, seed, seconds, duration_scale, etc.), automatic long-text splitting, auto-save, auto-export (scrollable from the voice-effects panel downward)
  - **Voice registration & management**: clone from local audio (1–120 s), voice design from captions (generate candidates → pick one to register), edit name/model/style/**avatar image**, replace reference audio, delete
  - **Models**: list/status/download/delete for the 5 models (Range resume, progress, SHA-256 verification)
  - **Reading dictionary**: add/update/delete entries in `config/reading_dictionary.json` (tag markup `[...]` / `<soft>` is preserved; spoken text inside a scoped tag `<soft>…</soft>` is still replaced)
  - **Undo / Redo**: up to 100 input snapshots (cards, generation settings, dictionary ON/OFF); each card's rendered result/status is restored by card ID. Toolbar buttons and `Ctrl+Z` / `Ctrl+Y` (`Ctrl+Shift+Z`)
  - **Input data save / load**: portable `irodori-input` v1 JSON containing only inputs (never generated results or audio paths). Unknown voices are kept as missing voices so you can pick a new speaker
  - **Bundles**: concatenated WAV of rendered lines, or a ZIP with one WAV per line (plus sidecar TXT when enabled). Saving is refused when any line is ungenerated or its inputs changed since generation. Settings **Gap between lines in bundle WAV** (`bundle_gap_seconds`, 0–5 s, default 0.0) inserts silence between lines in bundle WAVs (GUI and MCP share this setting)
  - **A.I.VOICE-style voice effects**: per-card vertical sliders side by side (label above, slider, value box below) for volume (0–2×), pitch (0.5–2×, FFmpeg rubberband, formant preserved), intonation (0–2×), short / long pauses (0–500 / 80–2000 ms) and joy / anger / sadness (0–1). Emotions and intonation also steer Style Caption instructions; undo/redo, input documents, signatures and CLI `synth` support them. A rabbit logo sits at the bottom of the left navigation panel
  - **Audio preview playback**: play/stop rendered results, voice reference audio and design candidates via Windows WASAPI (16-bit stereo, MCI fallback)
  - **Local HTTP API / streaming**: start/stop from the GUI (Settings) or run `irodori-rust serve` (see below)
  - **MCP server (agent control)**: built-in stdio Model Context Protocol server (`irodori-rust.exe --mcp`) exposing 25 tools for models, voices (clone/design/update/delete), scripts, synthesis, bundles, dictionary and settings

## Build

```powershell
git clone https://github.com/ussoewwin/Irodori-Rust-GUI.git
cd Irodori-Rust-GUI
cargo build --release
copy target\release\irodori-rust.exe .\irodori-rust.exe
```

A prebuilt `irodori-rust.exe` is included at the repository root. Requirements to build: Rust 1.99+ (`x86_64-pc-windows-msvc`). `runtime/speech` and `assets/fonts` (Zen Maru Gothic) are included in the repository. FFmpeg is optional and used only for speed changes, pitch shifting (`rubberband`) and non-WAV input; the app looks for `ffmpeg.exe` on `PATH` or at `runtime/ffmpeg/bin/ffmpeg.exe`. For Chinese UI text the app loads Windows system fonts (Microsoft YaHei / Microsoft JhengHei) and Segoe UI Symbol for icons at runtime; they are not bundled.

## Usage

```powershell
# GUI (no arguments)
.\irodori-rust.exe

# CLI
.\irodori-rust.exe devices
.\irodori-rust.exe models
.\irodori-rust.exe pull irodori-tts-v5:q5_k
.\irodori-rust.exe synth --model irodori-tts-v5:q5_k `
  --text "[calm, measured narration]こんにちは。今日はいい天気ですね。" `
  --seed 42 --out outputs/hello.wav

# Reference audio (voice clone)
.\irodori-rust.exe synth --model irodori-tts-v5:q5_k --text "おはようございます。" `
  --ref-wav outputs/hello.wav --out outputs/clone.wav

# Continuation
.\irodori-rust.exe synth --model irodori-tts-v5:q5_k --text "明日も晴れるといいですね。" `
  --continuation-wav outputs/hello.wav --original-text "こんにちは。今日はいい天気ですね。" `
  --out outputs/continuation.wav

# PDD-4 (4 steps, voice design from a caption)
.\irodori-rust.exe synth --model irodori-tts-v5-pdd4:q8_0 `
  --text "[cheerful, animated]おはようございます！" `
  --voice-caption "明るい声の若い女性" --style-caption "元気よく話す" --out outputs/pdd4.wav

# Preview playback (WASAPI / MCI fallback)
.\irodori-rust.exe play outputs\hello.wav

# Local HTTP API (127.0.0.1 only)
.\irodori-rust.exe serve --port 9880

# Built-in MCP server (stdio JSON-RPC for AI agents)
.\irodori-rust.exe --mcp
```

Models are stored under `models/`. If a model is missing, generation attempts to download it automatically with progress; downloading explicitly from the **Models** tab of the GUI is recommended.

## Local HTTP API

Start/stop from **Settings → Local HTTP API** in the GUI (optional auto-start when the GUI launches), or with `irodori-rust serve [--host 127.0.0.1] [--port 9880]`. Binding is restricted to loopback (`127.0.0.1` / `localhost` / `::1`).

| Method | Path | Description |
|---|---|---|
| GET | `/healthz`, `/health` | Health JSON |
| GET | `/devices` | Available devices |
| GET | `/v1/models` | Model list and download status |
| GET | `/v1/voices` | Registered voices |
| GET | `/` | Plain-text endpoint summary |
| POST | `/v1/irodori/synthesize` | Native JSON request |
| POST | `/v1/audio/speech` | OpenAI-compatible JSON (`input`, `instructions`, `speed`, ...) |

### Request (JSON)

`/v1/audio/speech` accepts `input` as an alias of `text` and `instructions` as an alias of `style_caption`. Fields inside an `irodori` object are also read as fallbacks for top-level fields.

| Field | Default | Description |
|---|---|---|
| `text` / `input` | required | Text to speak (1–4096 characters) |
| `model` | `irodori-tts-v5:q5_k` | One of the 5 model IDs (case-insensitive; aliases: `pdd-4`, `pdd_4`, `v5-mf`, `Q5_K`, `q8`, ...) |
| `voice` / `voice_id` | none | Registered voice name or ID (uses its reference audio and style) |
| `reference_audio` / `ref_wav` | none | Path to a reference WAV (relative to project root or absolute, max 1) |
| `voice_caption` | none | Voice design from a caption (cannot be combined with reference audio; not supported by v5-MF) |
| `style_caption` / `instructions` | none | Style caption |
| `continuation_wav` + `original_text` | none | Continuation synthesis |
| `seed` | none | Seed (0–2^53-1) |
| `steps` / `num_steps` | model default | Sampling steps |
| `seconds` | none | Fixed duration in seconds |
| `duration_scale`, `cfg_scale_*`, `cfg_guidance_mode`, `cfg_min_t*`, `cfg_max_t`, `sway_coeff`, `speaker_kv_scale`, `truncation_factor`, `rescale_k`, `rescale_sigma` | defaults | Generation settings |
| `codec_decoder` | settings value | `original` / `w768-48k` / `w384-48k` |
| `device` | settings value | `auto` / `gpu` / `cpu` / device name |
| `speed` | 1.0 | 0.75–1.5 (FFmpeg atempo; **not supported with `stream=true`**) |
| `response_format` | `wav` | `wav` (48 kHz / 24-bit mono) or `pcm` (24-bit little-endian mono, headerless) |
| `stream` | false | Phrase-level streaming |
| `stream_format` | - | `framed`: prefix every chunk with a 4-byte big-endian length |

### Examples

```powershell
curl.exe -sS -X POST http://127.0.0.1:9880/v1/irodori/synthesize `
  -H "Content-Type: application/json" `
  -d '{"text":"こんにちは。","model":"irodori-tts-v5-pdd4:q8_0","seed":42}' `
  -o out.wav

curl.exe -sS -X POST http://127.0.0.1:9880/v1/audio/speech `
  -H "Content-Type: application/json" `
  -d '{"model":"irodori-tts-v5:q5_k","input":"おはようございます。","voice":"<registered voice name>","instructions":"明るく","response_format":"wav"}' `
  -o speech.wav
```

### Streaming

With `"stream": true`, the text is split into phrases (`。！？!?；;`, newlines, commas, ...) and synthesized/sent phrase by phrase.

- `response_format: "wav"` (default): `Transfer-Encoding: chunked`. The first chunk carries a 44-byte RIFF header (for multiple phrases the RIFF/data size fields are `0xFFFFFFFF`); subsequent chunks are raw PCM24 frames.
- `response_format: "pcm"`: every chunk is raw PCM24.
- `X-TTS-Segments` reports the number of phrases; `X-Sample-Rate: 48000`.
- At most 128 phrases. Combining `seconds` or `continuation_wav` with multiple phrases requires non-streaming (returns an error).
- If synthesis of a later phrase fails, the stream ends early (first-phrase failures are returned as JSON errors).

## MCP Server (Agent Control)

### Overview

`irodori-rust.exe` includes a built-in **Model Context Protocol (MCP)** server over stdio so AI agents can inspect and operate the app programmatically. It exposes 25 tools covering models, voices (clone, voice design, update, delete), scripts, speech synthesis (single lines and whole scripts), bundle export, the reading dictionary and settings. The server runs as a standalone process and shares the same workspace (`config/`, `voices/`, `projects/`, `models/`, `outputs/`) with the GUI.

```text
irodori-rust.exe --mcp
```

The server speaks newline-delimited JSON-RPC 2.0 (`initialize`, `tools/list`, `tools/call`, `ping`) — one JSON object per line on stdin/stdout, no `Content-Length` framing. Every tool returns its result as JSON text in `result.content[0].text`; tool-level failures return `isError: true` with a message instead of crashing the server. Tool arguments are validated against the JSON Schema returned by `tools/list`.

### Client configuration

```json
{
  "mcpServers": {
    "irodori-rust": {
      "command": "<path-to-irodori-rust.exe>",
      "args": ["--mcp"]
    }
  }
}
```

Use the absolute path to `irodori-rust.exe` (or `irodori-rust.exe` when it is on `PATH`).

### Usage

1. Add the server to an MCP client using the configuration above (or spawn `irodori-rust.exe --mcp` directly and speak newline-delimited JSON-RPC over stdin/stdout).
2. Send `initialize`, then `notifications/initialized`:

```json
{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"my-agent","version":"1.0"}}}
{"jsonrpc":"2.0","method":"notifications/initialized"}
{"jsonrpc":"2.0","id":2,"method":"tools/list"}
```

3. Call a tool with `tools/call`:

```json
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"get_status","arguments":{}}}
{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"list_voices","arguments":{}}}
{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"synthesize","arguments":{"text":"こんにちは。","model":"pdd-4","seed":42,"out":"outputs/hello.wav"}}}
```

4. Parse `result.content[0].text` as JSON. When `result.isError` is `true`, the text is an error message.

### Available tools (25)

- **Status**: `get_status`, `list_devices`, `unload_model`
- **Models**: `list_models`, `download_model`, `delete_model`
- **Voices**: `list_voices`, `register_voice`, `update_voice`, `replace_voice_audio`, `delete_voice`, `design_voice`
- **Synthesis**: `synthesize`
- **Scripts & bundles**: `list_scripts`, `get_script`, `create_script`, `update_script`, `delete_script`, `synthesize_script`, `export_bundle`
- **Reading dictionary**: `list_dictionary`, `set_dictionary_entry`, `delete_dictionary_entry`
- **Settings**: `get_settings`, `update_settings`

Notes:

- MCP error messages (including engine, audio and storage errors) and generated default script names are in English; stored card statuses stay canonical (e.g. `完了` / `失敗`) and `update_settings` `language` changes the GUI language on the next GUI launch (the running MCP process stays in English).
- Model IDs and aliases are case-insensitive (`irodori-tts-v5:q5_k`, `Q5_K`, `q5_k`, `PDD4`, `pdd_4`, `v5-mf`, `Q8`, ... all work).
- Paths may be relative to the workspace root or absolute. `synthesize` writes a 24-bit mono WAV and applies voice effects, speed (FFmpeg `atempo`), trailing silence, optional dictionary replacement and continuation in the same order as the GUI. A missing model is downloaded automatically.
- `synthesize` appends `.wav` when `out` has no extension.
- `synthesize_script` renders cards sequentially like the GUI (dictionary, per-card voice/style/effects, continuation, auto-export with the configured filename pattern) and writes results/statuses back to the script JSON unless `save_results` is `false`. Pass `generation` (partial object) for a one-off override without modifying the script's saved defaults; results rendered with a different generation than the script's defaults won't match the script's bundle signature in the GUI until rendered with matching settings. Each card uses its voice's model (use `synthesize` or `update_voice` for another model).
- `export_bundle` accepts `gap_seconds` (0–10) to insert silence between lines for WAV bundles (useful for dialogue; ZIP archives don't support it). When omitted it uses the shared `bundle_gap_seconds` setting (`settings.bundle_gap_seconds`, changeable in Settings or via `update_settings`, initial 0.0); pass `0` to override the setting with no extra gap.
- Model IDs and aliases in `map_model_alias` are shared with the HTTP API (`models::map_model_alias`): case-insensitive and the same aliases everywhere.
- The avatar picker filter offers PNG / JPEG only (WebP is not decodable by the bundled `image` crate).
- `design_voice` saves candidate WAVs under `outputs/internal/<run_id>/`; register a chosen candidate with `register_voice`.
- Destructive tools (`delete_model`, `delete_voice`, `delete_script`, `delete_dictionary_entry`, `unload_model`) carry `destructiveHint: true` in their annotations.

## Project layout

```text
Irodori-Rust-GUI/
├── Cargo.toml
├── src/
│   ├── main.rs      # Entry point (GUI / CLI / serve / play)
│   ├── app.rs       # egui UI (script, voices, models, dictionary, settings, history, bundles)
│   ├── i18n.rs      # Six-language UI strings, language state and helpers
│   ├── i18n/        # Translation tables (ui.rs, models.rs, backend.rs)
│   ├── mcp.rs       # Built-in stdio MCP server for agent control (25 tools)
│   ├── features.rs  # Undo/Redo state, input documents, signatures, bundle WAV/ZIP
│   ├── server.rs    # Local HTTP API and phrase-level streaming
│   ├── engine.rs    # speech.cpp engine and background jobs
│   ├── speech.rs    # speech.dll C ABI bindings
│   ├── models.rs    # Model catalog, download, SHA-256
│   ├── store.rs     # Settings, voices, projects, reading dictionary, splitting, export
│   └── audio.rs     # WAV I/O, FFmpeg, WASAPI playback
├── docs/            # Usage guides (English: USAGE.md / Japanese: USAGE.ja.md)
├── runtime/speech/  # speech.cpp v0.19.0 binaries (MIT)
├── assets/fonts/    # Zen Maru Gothic (SIL OFL 1.1)
├── licenses/        # License notices
├── models/          # GGUF models (created at runtime, gitignored)
├── voices/          # Registered voices (index.json, reference audio, avatars)
├── projects/        # Script JSON
├── config/          # settings.json / reading_dictionary.json
└── outputs/         # internal/ (raw audio), exports/ (exported files)
```

Data is stored in `voices/index.json`, `projects/*.json`, `config/reading_dictionary.json`, and `config/settings.json`.

## Verified (Windows 11 / RTX 5060 Ti 16GB / driver 621.47)

- `cargo test`: **25 passed / 0 failed** — dictionary tag protection, lossless long-text splitting, filename sanitization, input document roundtrip/unknown voices, undo snapshot/outcome restore, bundle WAV concat values and ZIP entries (WAV + TXT), generation signature mismatch rejection, phrase segmentation, API request validation, voice effects DSP (volume, intonation envelope, pause adjustment), six-language tables (placeholder parity) and language switching, MCP protocol/tool-schema validation, workspace tools and voice lifecycle, model alias case handling, `.wav` extension auto-append and `gap_seconds` silence insertion in bundles, shared model alias mapping and `bundle_gap_seconds` settings validation
- Real synthesis (Vulkan1 / RTX 5060 Ti): standard v5 Q5_K (40 steps), reference-audio clone, continuation, PDD-4 Q8_0 (4 steps, Voice caption + Style caption)
- Voice effects verification (PDD-4 Q8_0): processed output measured 5.68 s → 4.60 s, peak 0.999 → 0.701
- HTTP API (`serve --port 9898`): all GET endpoints and validation errors; `/v1/irodori/synthesize` with reference audio (WAV 200); `/v1/audio/speech` (PDD-4, `voice_caption`, PCM 224,640 bytes = 1.56 s @ 48 kHz 24-bit); streaming WAV with 3 phrases (`X-TTS-Segments: 3`, chunked, RIFF/WAVE, `0xFFFFFFFF` sizes, 789,120 bytes PCM = 5.48 s, non-zero samples confirmed)
- Preview playback: `play outputs\test_hello.wav` through WASAPI (16-bit stereo) confirmed
- GUI (automated mouse navigation): Editor checked in all 6 languages; French tabs (Editor, Voices, Models, Dictionary, Credits, Settings) checked; live switch from Japanese to Simplified Chinese persisted to `config/settings.json`; not every control or synthesis path was exercised through the GUI
- MCP server (`irodori-rust.exe --mcp`, stdio JSON-RPC): initialize/tools/list (25 tools); get_status/list_devices/list_models/list_voices; synthesize (PDD-4, 4.28 s WAV, 616,364 bytes); design_voice (one 7.04 s candidate); register_voice; create_script → synthesize_script (2 cards including continuation, 0 failed) → export_bundle (WAV, 685,484 bytes) → delete_script/delete_voice; test artifacts cleaned up
- MCP follow-up verification: engine/storage errors return English (`Reference audio must be 1–120 seconds.`); case-insensitive model ids (`IRODORI-TTS-V5:Q5_K`, `PDD_4`) resolve; `.wav` appended to extensionless `out`; `synthesize_script` one-off `generation` override runs without altering saved script defaults; `export_bundle` with `gap_seconds: 0.4` on the 9-line / 3-speaker conversation produced a 56.28 s WAV (8,104,364 bytes, 53.08 s + 8 × 0.4 s)

## Limitations

- HTTP `response_format` supports `wav` and `pcm` only (no flac/ogg/mp3 transcoding)
- No WebSocket streaming (HTTP chunked only)
- Continuous playlist playback and a "Save As" audio dialog are not implemented (auto-export and bundles are available)
- Results generated by older builds (no signature) are excluded from bundles; regenerate them
- CLI help and CLI-only messages are Japanese only (the GUI supports 6 UI languages)
- Chinese UI depends on Windows CJK fonts (Microsoft YaHei / Microsoft JhengHei); if they are unavailable, the app falls back to Zen Maru Gothic and some Chinese glyphs may not render
- The built-in MCP server uses stdio transport only (newline-delimited JSON-RPC) and handles tool calls sequentially

## Credits & License

- **This project: MIT License** ([LICENSE](LICENSE))
- Inference engine: **nyosegawa / speech.cpp v0.19.0** (MIT, GGML / Vulkan / CPU)
- Models: **Aratako / Irodori-TTS-v5-Small, v5-Small-MF** (MIT), **DeNA / Irodori-TTS-v5-Small-PDD-4step, PDD-2step** (MIT), GGUF conversion by **sakasegawa** (MIT)
- Font: **Zen Maru Gothic** (SIL Open Font License 1.1); Chinese UI and icons use Windows system fonts (Microsoft YaHei / Microsoft JhengHei / Segoe UI Symbol) loaded at runtime (not bundled)
- Audio processing: **FFmpeg** (LGPL build used from the system)

See `licenses/THIRD-PARTY-NOTICES.md` for details.

## Notes

- Do not clone or impersonate any person's voice without their explicit consent; do not generate deceptive speech or misinformation.
- Use of generated audio is the user's responsibility and must comply with applicable terms and laws.
