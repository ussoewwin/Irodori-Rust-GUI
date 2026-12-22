# Irodori-Rust-GUI User Guide (English)

[日本語版](USAGE.ja.md) ｜ [README (English)](../README.md) ｜ [README (日本語)](../ja/README.md)

This manual covers every feature, setting, data format, HTTP API endpoint, CLI command, and troubleshooting step of Irodori-Rust-GUI v0.1.0.

---

## 1. Overview

Irodori-Rust-GUI is a native Windows desktop app for running **Irodori-TTS v5** speech synthesis models locally.

- **UI**: Rust + egui (6 UI languages: Japanese / English / Simplified Chinese / Traditional Chinese / French / Spanish; Zen Maru Gothic font bundled, Windows CJK fonts used for Chinese)
- **Inference engine**: speech.cpp v0.19.0 (GGML / Vulkan / CPU, MIT License)
- **Bundled**: `runtime/speech/` (`speech.dll`, `speech.exe`, `ggml*.dll`), fonts, license notices
- **Models**: standard v5 (Q5_K / Q8_0, 40 steps), official fast v5-MF (Q8_0, 4 steps), DeNA distilled PDD-4 / PDD-2 (Q8_0, 4 / 2 steps)
- **Requirements**: Windows 10 / 11 (64-bit x64), Vulkan-capable GPU (NVIDIA / AMD / Intel) or CPU. Discrete GPUs are preferred automatically
- **Network**: only needed for the initial model download; works offline afterwards
- **FFmpeg**: used for speed changes (`atempo`), pitch shifting (`rubberband`) and non-WAV audio input. Searched on `PATH`, at `runtime/ffmpeg/bin/ffmpeg.exe`, or via `IRODORI_FFMPEG` (not needed when speed is 1.0, pitch is 1.0 and inputs are WAV)
- **MCP server**: built-in stdio MCP server (`--mcp`) with 25 tools for AI-agent control (see 13.3)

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
- `runtime/speech` and `assets/fonts` are already in the repository
- `models/` is created when you download the first model

### 2.3 First launch state

Models are not downloaded initially. On first launch the app creates default settings/script/dictionary files and restores the last script recorded in `config/settings.json` (`last_project`) if present.

---

## 3. Screen Layout

```text
┌──────────────────────────────────────────────────────────────────────┐
│ Top bar: Irodori-Rust v0.1.0 | Device [Auto (GPU first) ▼] | Idle/progress │
├──────────────┬───────────────────────────────────────────────────────┤
│ Left menu    │ Main panel (active tab)                               │
│  Editor      │                                                       │
│  Voices      │                                                       │
│  Models      │                                                       │
│  Dictionary  │                                                       │
│  Settings    │                                                       │
│  Credits     │                                                       │
│  Open output folder                                                  │
└──────────────┴───────────────────────────────────────────────────────┘
```

- **Top bar**: device selector (`Auto (GPU first)` / `GPU` / `CPU` / detected device names). While busy it shows a spinner, progress bar, and a **Stop** button. Errors are shown in red; completion messages in gray.
- **Left menu**: switches tabs, opens the export folder in Explorer, and shows voice/model counts. A rounded rabbit logo is shown at the bottom of the left menu when there is enough room.
- **Language**: the UI language selector is at the top of Settings (6 languages). Switching applies immediately and is saved to `config/settings.json`.
- **Device changes** are saved and take effect the next time a model is loaded (next generation or voice design). To switch immediately, press **Unload model from memory** in Settings.

---

## 4. Models

### 4.1 Supported models

| Model ID | Display name | Steps | Size (approx.) | Voice design from caption | CFG | Fast decoder | Notes |
|---|---|---:|---:|---|---|---|---|
| `irodori-tts-v5:q5_k` | Standard v5 (Q5_K, recommended) | 40 | ~1.25 GB | Yes | Yes | No | Default; good balance of size and accuracy |
| `irodori-tts-v5:q8_0` | Standard v5 (high quality, Q8_0) | 40 | ~1.66 GB | Yes | Yes | No | Higher-fidelity standard model |
| `irodori-tts-v5-mf:q8_0` | Fast v5-MF (4 steps, Q8_0) | 4 | ~1.65 GB | **No** | Ignored | No | Reference audio only; official fast model |
| `irodori-tts-v5-pdd4:q8_0` | PDD-4 (4 steps, Q8_0, DeNA distilled) | 4 | ~1.76 GB | Yes | Ignored | Yes | Fast and accurate |
| `irodori-tts-v5-pdd2:q8_0` | PDD-2 (2 steps, Q8_0, DeNA distilled) | 2 | ~1.76 GB | Yes | Ignored | Yes | Fastest; good for CPU and short lines |

- All models are MIT licensed (see `licenses/THIRD-PARTY-NOTICES.md`).
- v5-MF / PDD-4 / PDD-2 have guidance distilled into the weights; CFG settings are ignored.
- v5-MF only works from reference audio (no caption-based voice design).

### 4.2 Download and delete (Models tab)

- **Refresh** reloads the catalog and download status.
- Press **Download** on an unfetched model.
  - Downloads support Range resume using a `.partial` file. Pressing **Stop** interrupts the download; the next attempt resumes from the partial file.
  - On completion the file size and **SHA-256** are verified. On mismatch the partial file is deleted and an error is shown.
  - Downloads use Windows' bundled `curl.exe` (e.g. `C:\Windows\System32\curl.exe`).
- Press **Delete** on a fetched model to remove it (no confirmation dialog; deletes immediately).
- Models are stored under `models/`. Explicit download from the Models tab is recommended (generation also attempts an automatic download when a model is missing).
- Switching models unloads the previous model and loads the new one on the next generation. To free VRAM/RAM immediately use **Unload model from memory** in Settings (it reloads automatically on the next generation).

---

## 5. Voices

The **Voices** tab registers, edits, and previews speakers that have reference audio. Registered voices appear in the script card voice selector.

### 5.1 Voice list

- Each voice row shows **avatar (36×36) · name [model] · style · ▶ Preview · Delete**.
- **▶ Preview** plays the reference audio through Windows WASAPI (converted to 16-bit stereo; MCI fallback; one playback at a time).
- **Delete** removes the voice from `voices/index.json`. Reference audio and avatar files remain under `voices/<id>/` (no confirmation dialog).

### 5.2 Editing the selected voice

Selecting a voice shows the edit panel:

- **Name**: 1–80 characters.
- **Model**: one of the 5 models. The voice's model is used by default when generating its cards.
- **Style Caption**: up to 2000 characters. Used when a card's own Style Caption is empty.
- **Avatar image**: **Choose icon…** accepts PNG / JPEG up to 2 MB, saves it as `voices/<id>/<uid>.png`, and displays it in the list and edit panel. **Delete icon** removes it.
- **Save changes**: saves name/model/style (changing model or style bumps the voice's sample revision).
- **Replace with another audio file**: normalizes a new 1–120 s audio file and replaces the reference audio.

### 5.3 Cloning from a local audio file

Fill in **Name**, **Model**, and optional **Style Caption**, open **Clone from local audio (1–120 s)**, choose an audio file, and press **Register with this audio**.

- Formats: WAV / MP3 / FLAC / OGG / M4A / AAC (non-WAV requires FFmpeg).
- WAV files are averaged to mono and stored as 24-bit PCM WAV; non-WAV files are converted by FFmpeg to 48 kHz mono WAV.
- Duration must be **1–120 seconds** (otherwise an error).
- Stored at `voices/<id>/<uid>.wav` and registered in `voices/index.json`.

### 5.4 Voice design from a caption

Open **Design a voice from words (voice design)** and fill in:

1. **Name** (the speaker name to register; required) and **Model** (v5-MF not supported).
2. **Voice Caption**, e.g. "落ち着いた低めの声の男性" (a calm, low male voice).
3. **Style Caption** (optional) for the design sample.
4. **Candidates**: 1–8.
5. Press **Generate candidates**.

The design uses a fixed sample sentence (about 50 s or less); candidate seeds advance by `100000` each. Each candidate has **▶ Play** and **Register this candidate as a voice**.

- The registered voice's Style Caption is taken from the top **Style Caption (optional)** field (the Style Caption inside the design panel is used for generating the sample).
- v5-MF does not support voice design (shows an error).
- Download the model from the Models tab first if it is not fetched.
- Reference audio and Voice Caption cannot be combined (registered voices always hold reference audio).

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
  "avatar": "voices/<id>/<uid>.png"
}
```

---

## 6. Editor (Audio Creation)

### 6.1 Scripts and cards

- **Script name**: name of the script (saved with it).
- **Save**: writes `projects/<script ID>.json` (changes are also auto-saved).
- **New script**: saves the current script, then creates a new one with one empty card. The old script remains in `projects/`.
- **↶ Undo / ↷ Redo**: walks the input history (see 6.6).
- **Line list**: click a card to select it. **+ Add**, **↑ Up / ↓ Down**, **Duplicate**, **Delete**, and **Auto-split long text** are available.
- Each card corresponds to one synthesis (one line).

> Scripts auto-save on every change. On launch the app restores `last_project` from `config/settings.json`. There is no UI to browse and open other saved scripts in v0.1.0 (their JSON remains under `projects/`).

### 6.2 Card fields

| Field | Description |
|---|---|
| Text (tags allowed) | Line to speak. Supports tags like `[calm, measured narration]` and scoped tags like `<soft>…</soft>` |
| Voice | Registered speaker. Missing/unregistered voices show a warning and block generation |
| Style Caption | Per-card style; falls back to the voice's Style Caption when empty |
| Continue from previous line | Enabled on card 2 and later. Conditions on the previous card's rendered audio and text (the previous card must be generated first) |
| Speed | 0.75–1.50×; pitch-preserving `atempo` via FFmpeg (no FFmpeg needed at 1.0) |
| Trailing silence | 0–10 seconds appended after the audio |

- If the reading dictionary changed the text, the card shows "Text after dictionary: …", the estimated duration, and the plain character count.
- When a result exists the card shows **status**, seed, output path, **▶ Play**, and the exported path.

### 6.3 Auto-splitting long text

Pressing **Auto-split long text** splits the selected card into multiple cards based on the estimated speech duration (target 50 s, up to 360 plain characters).

- Cuts prefer punctuation (`。！？!?` → `、，,;；` → whitespace) and never cut inside tag syntax.
- If a scoped tag such as `<soft>` spans a cut, tags are closed at the end of each card and reopened at the start of the next.
- New cards inherit voice, Style Caption, speed, and trailing silence (the continuation flag is kept only on the first card).
- Text that fits in one card is not split. On failure an error is shown.

### 6.4 Generation settings (shared by all cards)

Expand **Generation settings** in the Editor. Values are stored in the script JSON under `generation` (not in `config/settings.json`).

| Setting | Default | Range | Description |
|---|---:|---|---|
| `duration_scale` | 1.0 | 0.5–1.5 | Duration prediction scale |
| `steps` | unset (model default) | 1–120 | Enabled by checkbox. Model defaults: 40 (standard), 4 (MF / PDD-4), 2 (PDD-2) |
| `seed` | unset (random) | 0–9007199254740991 | Enabled by checkbox. Same inputs + seed reproduce the result |
| `seconds` | unset | 0.5–60 | Fixed duration in seconds (checkbox) |
| `cfg_scale_text` | 3.0 | 0–10 | Text guidance scale (standard v5 only) |
| `cfg_scale_speaker` | 5.0 | 0–10 | Speaker guidance scale (standard v5 only) |
| `cfg_scale_voice` | 3.0 | 0–10 | Voice caption guidance scale (standard v5 only) |
| `cfg_scale_style` | 5.0 | 0–10 | Style caption guidance scale (standard v5 only) |
| `cfg_scale_tag` | 5.0 | 0–10 | Tag guidance scale (standard v5 only) |
| `cfg_guidance_mode` | `independent` | `independent` / `alternating` | CFG evaluation mode |
| `cfg_min_t` / `cfg_max_t` | 0.5 / 1.0 | 0–1 | Text/speaker guidance interval (`min_t <= max_t`) |
| `cfg_min_t_voice` | 0.7 | 0–1 | Voice caption guidance start time |
| `cfg_min_t_style` | 0.7 | 0–1 | Style caption guidance start time |
| `cfg_min_t_tag` | 0.7 | 0–1 | Tag guidance start time |
| `sway_coeff` | -1.0 | -1–1.5 | Euler schedule sway coefficient |
| `speaker_kv_scale` | unset | 0.01–10 | Speaker KV scale (optional) |
| `truncation_factor` | unset | 0.01–10 | Sampling truncation factor (optional) |
| `rescale_k` / `rescale_sigma` | unset | 0.01–100 | Temporal score rescale (specify both together) |

- CFG settings are effective **only for standard v5 (`irodori-tts-v5:*`)** and are ignored for v5-MF / PDD.
- Specifying only one of `rescale_k` / `rescale_sigma` is an error.
- Invalid values show an error when generation starts.

### 6.5 Running generation

- **Generate this line**: renders the selected card only.
- **Generate all**: renders every non-empty card in order (existing results are regenerated).
- Jobs run in the background; the top bar shows progress and **Stop**. Stop requests cancellation of the current synthesis or download.
- Outputs are written to `outputs/internal/<run_id>/01.wav` (24-bit PCM WAV, 48 kHz mono; actual sample rate depends on the model); after speed/silence processing the final path is stored in the card.
- In **Generate all**, a card with continuation enabled automatically uses the previous card's raw audio, including when the previous card was rendered in the same job.
- Generating a continuation card alone requires the previous card's result to exist.
- Exceeding the model's token limit or hitting the generation duration limit produces an error (split the text).

### 6.6 Undo / Redo

- Stores up to **100** input snapshots (all card inputs, generation settings, dictionary flag).
- Each card's result/status/error is restored by card ID (inputs move without losing results).
- Tracked: text, voice, Style Caption, continuation, speed, trailing silence, add/delete/move/duplicate/split cards, generation settings.
- Consecutive edits within 700 ms are coalesced into one undo step.
- Use the **↶ Undo** / **↷ Redo** toolbar buttons, or `Ctrl+Z` / `Ctrl+Y` (`Ctrl+Shift+Z`) when a text field is not focused.
- Creating a new script clears history. Loading an input document is recorded as one undoable step.

### 6.7 Voice Effects (Volume, Pitch, Intonation, Pauses, Emotions)

An A.I.VOICE Editor-style parameter panel is available per card at the top of the Editor's scrollable area as **Voice effects (volume, pitch, intonation, pauses, emotion)** (a collapsible section, open by default; scrolling moves it together with the rest of the card settings). Controls are laid out as **vertical sliders side by side** — label above, vertical slider in the middle, numeric value box below — grouped into volume/pitch/intonation, short/long pauses and joy/anger/sadness. **Reset to defaults** (button below the sliders) restores all values.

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

## 7. Reading Dictionary

The **Dictionary** tab manages local text → reading replacements.

- **Add / Update**: enter **Word** (≤100 chars) and **Reading** (≤200 chars) on one line. An existing word is overwritten.
- **Delete**: press the **Delete** button in the table.
- Stored in `config/reading_dictionary.json` as a JSON object: `{"word": "reading", ...}`.

### Application rules

- Replacements apply to the **spoken text outside tag tokens**. In other words, tag markup such as `[calm]`, `<soft>`, and `</soft>` is never broken, but text **inside** `<soft>…</soft>` is normal spoken text and **is** replaced.
- Longer entries match first (longest match).
- The card text itself is not modified; the dictionary is applied only during generation.
- Generate, Generate all, Auto-split, and signature checks all use the same applied text.
- Whether the dictionary is enabled is stored in the script JSON as `dictionary_enabled` (default `true`); loading an input document adopts its value.

---

## 8. Input Data Save / Load

You can save and load **only the script inputs** as JSON (no generated results or audio paths).

### 8.1 Save

Press **Save input data…** in the Editor toolbar and choose a file (default name `入力データ_YYYYMMDD.json`).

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

### 8.2 Load

Press **Load input data…** and choose a JSON file (not allowed while a job is running).

- The format/version (`irodori-input` / `1`), card count (1–1000), and all value ranges are validated strictly. Invalid files show an error and leave the current script untouched.
- If a card's `voice_id` is not among the registered voices, the card is left with no voice and shows "Unregistered voice (voice_name)" (stored in `missing_voice_name`). Choose a voice after loading.
- Loading replaces the current cards and clears results (Undo restores the pre-load state).
- File size limit: 8 MB.

---

## 9. Bundles (WAV / ZIP)

The **Save bundle WAV…** / **Save bundle ZIP…** buttons in the Editor export all rendered lines together.

### 9.1 Requirements

Every non-empty card must satisfy all of the following:

1. A voice is selected
2. A result exists and its output WAV file is present
3. Status is not "Failed", "Queued", or "Generating"
4. The **signature** of the current inputs (text, voice, Style Caption, continuation, speed, silence, generation settings, dictionary-applied text, …) matches the signature recorded at generation time

If any card fails, the app reports "Line N has no audio for the current inputs…" and does not save (regenerate ungenerated or modified lines; results produced by older builds without a signature are also excluded).

### 9.2 Bundle WAV

- Choose the destination in the save dialog (default name `まとめ音声.wav`; `.wav` is appended when missing).
- Reads each card's WAV as mono f32 and concatenates in order. Different sample rates are linearly resampled to the first card's rate.
- Output is 24-bit PCM mono WAV. Excessively long output is rejected.
- The `.txt` sidecar setting does not apply to bundle WAV (ZIP only).
- **Gap between lines in bundle WAV** (`bundle_gap_seconds`, default 0.00 s) inserts the specified silence between lines; at 0.0 s lines are concatenated with only their own trailing silence.

### 9.3 Bundle ZIP

- Choose the destination (default name `まとめ音声.zip`).
- The ZIP is uncompressed (Stored) and contains each card's WAV named by the filename pattern.
- When **Save text** is enabled in Settings, a same-named `.txt` (UTF-8 with BOM, original card text) is also stored for each WAV.
- Names use the pattern below; duplicates get `_001`, `_002`, … suffixes.

---

## 10. Export and File Names

- **Auto export**: when enabled (default), each finished line is copied to `outputs/exports/` (or the custom folder) as WAV.
- **Filename pattern** (default `$連番$_$話者名$_$日付$`):
  - `$連番$`: line number, zero-padded to 3 digits starting at 001
  - `$話者名$`: voice name
  - `$テキスト$`: first 40 characters of the text without tags
  - `$日付$`: date as YYYYMMDD
- Invalid characters (`< > : " / \ | ? *` and control characters) are replaced with `_`; trailing dots/spaces are trimmed. Windows reserved names (CON/PRN/AUX/NUL/COM1..9/LPT1..9) get a leading `_`.
- Existing names get `_001`, `_002`, …; a base name whose `.txt` already exists is skipped.
- When **Save text** is enabled, a UTF-8 BOM `.txt` with the original card text is written beside the WAV. If a TXT with the same name exists with different content, the card shows "Generated, export failed".

---

## 11. Settings

| Setting | Default | Description |
|---|---|---|
| Language | `Japanese` | `日本語` / `English` / `简体中文` / `繁體中文` / `Français` / `Español`. Applied immediately and saved to `config/settings.json` |
| Device | `auto` (GPU first) | `Auto (GPU first)` / `GPU` / `CPU` / detected device names. `auto` and `gpu` prefer the discrete GPU with the largest total memory, then an integrated GPU, then CPU |
| Lightweight decoder (for PDD) | Standard (original decoder) | `Standard` / `Fast (balanced)` (`w768-48k`) / `Fastest (ultra-light)` (`w384-48k`). Only effective on models that support it (PDD series) |
| Theme | `light` | `light` / `dark` / `system`; applied immediately |
| UI scale | 125% | 100% / 110% / 125% / 150%; applied immediately. Changes text, icon and spacing size; lower it on small screens or when content overflows |
| Auto export | ON | Copy rendered WAVs to the export folder after generation |
| Custom output folder | OFF | When ON, choose an absolute folder; changes the export destination |
| Filename pattern | `$連番$_$話者名$_$日付$` | Editable when Custom pattern is ON |
| Save text | OFF | Write a matching `.txt` beside exported WAVs and inside ZIPs |
| Gap between lines in bundle WAV | 0.00 s | 0.00–5.00 s. Silence (in seconds) inserted between lines in bundle WAVs saved from the GUI; also used as the default `gap_seconds` of MCP `export_bundle` (not applied to ZIPs) |
| Auto-start local HTTP API | OFF | Start the HTTP API on `127.0.0.1` when the GUI launches |
| Port | 9880 | 1024–65535. Stop/start the server (or restart the app) after changing |

- **Save settings** writes `config/settings.json` (changes are also auto-saved).
- **Unload model from memory** frees the loaded model (not allowed while generating); it reloads on the next generation.
- **Local HTTP API** shows Start/Stop buttons and the running status.
- Device and lightweight decoder take effect on the next model load; the theme applies immediately.
- Language switches the whole UI immediately and is saved; Chinese UI uses Windows CJK fonts (Microsoft YaHei / Microsoft JhengHei) and Segoe UI Symbol for icons when available (falls back to Zen Maru Gothic otherwise).

---

## 12. Local HTTP API

Start/stop from **Settings → Local HTTP API** in the GUI, or run:

```powershell
.\irodori-rust.exe serve --host 127.0.0.1 --port 9880
```

- **Loopback only**: binding is restricted to `127.0.0.1` / `localhost` / `::1`. The GUI always binds `127.0.0.1`.
- Stop with `Ctrl+C` or the GUI's **Stop API server** button.
- Requests share the model engine with GUI generation and are processed serially (concurrent requests wait).
- API synthesis does not use scripts, auto-export, or the reading dictionary; it returns audio bytes directly. If a model is missing, the first request attempts an automatic download.

### 12.1 Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/` | Endpoint summary (plain text) |
| GET | `/healthz` / `/health` | Health JSON |
| GET | `/devices` | Device list |
| GET | `/v1/models` | 5 models and download status |
| GET | `/v1/voices` | Registered voices |
| POST | `/v1/irodori/synthesize` | Native JSON request |
| POST | `/v1/audio/speech` | OpenAI-style JSON (`input`, `instructions`, `speed`, …) |
| POST | `/` | Synthesis (same parser as `/v1/irodori/synthesize`) |

### 12.2 GET responses

`GET /healthz`

```json
{
  "status": "healthy",
  "version": "0.1.0",
  "speech_cpp": "0.19.0",
  "models": "standard v5 / v5-MF / PDD-4 / PDD-2"
}
```

`GET /devices` returns `{"devices":[{"name":"Vulkan1","kind":"gpu","description":"NVIDIA GeForce RTX 5060 Ti","total_bytes":...,"free_bytes":...}, ...]}`.

`GET /v1/models` returns `{"object":"list","data":[...]}` where each item has `id`, `object`, `owned_by`, `name`, `steps`, `quant`, `size_bytes`, `fetched`, `supports_voice_design`, `supports_cfg`.

`GET /v1/voices` returns `{"object":"list","data":[{"id","name","model","style_caption","audio"}, ...]}`.

### 12.3 POST request (JSON)

- Body is a JSON object up to 1 MiB; `text` / `input` is 1–4096 characters.
- `/v1/audio/speech` accepts `input` as an alias of `text` and `instructions` as an alias of `style_caption`.
- Fields inside an `irodori` object are used as fallbacks when absent at top level (`response_format`, `stream`, and `stream_format` are top-level only).
- Unknown fields are ignored.

| Field | Default | Description |
|---|---|---|
| `text` / `input` | required | Text to speak (1–4096 characters) |
| `model` | `irodori-tts-v5:q5_k` | Model ID (case-insensitive; shared alias resolver with MCP). Aliases: `irodori-tts-v5-small` / `irodori-tts-v5` / `v5` / `default` / `irodori` / `q5_k` / `q5` → Q5_K; `v5-mf` / `mf` / `irodori-tts-v5-small-mf` → MF; `pdd-4` / `pdd4` / `irodori-tts-v5-small-pdd-4step` → PDD-4; `pdd-2` / `pdd2` / `irodori-tts-v5-small-pdd-2step` → PDD-2 |
| `voice` / `voice_id` / `speaker` | none | Registered voice ID or name (exact match). Uses its reference audio; if `model` is omitted uses the voice's model; if Style Caption is omitted uses the voice's style. `none` / `default` and OpenAI standard names (`alloy`, etc.) mean no reference. Unknown names → 400 |
| `reference_audio` / `ref_wav` | none | Reference WAV path (string or array of length 0/1), relative to project root or absolute. Missing file → 400 |
| `voice_caption` | none | Voice design from a caption. Cannot combine with reference audio (400). Not supported by v5-MF (400) |
| `style_caption` / `instructions` | none | Style Caption |
| `continuation_wav` + `original_text` | none | Continuation. Both required; empty `original_text` → 400 |
| `seed` | none | 0–9007199254740991 |
| `steps` / `num_steps` | model default | 1–120 |
| `seconds` | none | 0.5–60 |
| `duration_scale` | 1.0 | 0.5–1.5 |
| `cfg_scale_text` / `cfg_scale_speaker` / `cfg_scale_voice` / `cfg_scale_style` / `cfg_scale_tag` | 3 / 5 / 3 / 5 / 5 | 0–10 (standard v5 only) |
| `cfg_guidance_mode` | `independent` | `independent` / `alternating` |
| `cfg_min_t` / `cfg_max_t` | 0.5 / 1.0 | 0–1 (`min_t <= max_t`) |
| `cfg_min_t_voice` / `cfg_min_t_style` / `cfg_min_t_tag` | 0.7 | 0–1 |
| `sway_coeff` | -1.0 | -1–1.5 |
| `speaker_kv_scale` | none | 0.01–10 |
| `truncation_factor` | none | 0.01–10 |
| `rescale_k` / `rescale_sigma` | none | 0.01–100, specify both together |
| `codec_decoder` | settings value | `original` / `w768-48k` / `w384-48k` |
| `device` | settings value | `auto` / `gpu` / `cpu` / device name |
| `speed` | 1.0 | 0.75–1.5; requires FFmpeg. **Must be 1.0 when `stream=true` (else 400)** |
| `response_format` | `wav` | `wav` (48 kHz 24-bit mono WAV) or `pcm` (24-bit little-endian mono, headerless) |
| `stream` (aliases `stream_mode` / `streaming_mode`) | false | Phrase-level streaming |
| `stream_format` | none | `framed` prefixes each chunk with a 4-byte big-endian length |

### 12.4 Non-streaming response

- Success: HTTP 200, `Content-Type: audio/wav` or `audio/pcm`, `X-Sample-Rate: 48000` (actual sample rate), `X-TTS-Seed: <seed used>`, `Cache-Control: no-store`.
- Error: JSON `{"error": "..."}` with status 400 (invalid input), 413 (body too large), 404 (unknown path), or 500 (synthesis failure, etc.).

### 12.5 Streaming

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

### 12.6 Examples

```powershell
# Native API (reference audio, WAV)
curl.exe -sS -X POST http://127.0.0.1:9880/v1/irodori/synthesize `
  -H "Content-Type: application/json" `
  -d '{"text":"[calm, measured narration]こんにちは。今日はいい天気ですね。","model":"irodori-tts-v5-pdd4:q8_0","reference_audio":"outputs/test_hello.wav","seed":42}' `
  -o out.wav

# Registered voice by name (OpenAI-compatible)
curl.exe -sS -X POST http://127.0.0.1:9880/v1/audio/speech `
  -H "Content-Type: application/json" `
  -d '{"model":"irodori-tts-v5:q5_k","input":"おはようございます。","voice":"落ち着いた男性","instructions":"明るく","response_format":"wav"}' `
  -o speech.wav
```

---

## 13. CLI Reference

```text
irodori-rust                       Launch the GUI (no arguments)
irodori-rust help | --help | -h    Show help
irodori-rust version | --version   Show version
irodori-rust devices               List available devices
irodori-rust models                List models and download status
irodori-rust pull <model_id>       Download a model (progress + SHA-256 verification)
irodori-rust synth ...             Synthesize once and save a WAV
irodori-rust serve [--host 127.0.0.1] [--port 9880]  Start the local HTTP API
irodori-rust --mcp                  Start the built-in MCP server over stdio
irodori-rust play <wav>            Preview via WASAPI/MCI (waits up to 10 s, then stops)
```

### 13.1 `synth` options

| Option | Default | Description |
|---|---|---|
| `--text <text>` | required | Text to speak |
| `--model <id>` | `irodori-tts-v5:q5_k` | Model ID (the voice's model wins when `--voice-id` is used) |
| `--out <path>` | `output.wav` | Output WAV path |
| `--device <name>` | `auto` | `auto` / `gpu` / `cpu` / device name |
| `--seed <n>` | none | Seed |
| `--steps <n>` | model default | Sampling steps |
| `--seconds <f>` | none | Fixed duration (seconds) |
| `--duration-scale <f>` | 1.0 | Duration scale |
| `--style-caption <text>` | none | Style Caption |
| `--voice-caption <text>` | none | Voice design from caption (cannot combine with reference audio; not for v5-MF) |
| `--ref-wav <path>` | none | Reference WAV (voice cloning) |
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

- Output is 24-bit PCM mono WAV (sample rate depends on the model, normally 48000 Hz).
- On success prints `Saved: <path> (seed=..., device=..., sample_rate=... Hz)`.
- CLI `synth` does not apply the reading dictionary, speed, trailing silence, auto-export, or bundles (voice effects `--volume`…`--sadness` are applied).
- The lightweight decoder comes from `codec_decoder` in `config/settings.json`.
- If a model is missing, the CLI attempts an automatic download without progress output; running `pull` beforehand is recommended.

### 13.2 Examples

```powershell
.\irodori-rust.exe devices
.\irodori-rust.exe models
.\irodori-rust.exe pull irodori-tts-v5:q5_k
.\irodori-rust.exe synth --model irodori-tts-v5:q5_k `
  --text "[calm, measured narration]こんにちは。今日はいい天気ですね。" `
  --seed 42 --out outputs/hello.wav
.\irodori-rust.exe play outputs\hello.wav
```

### 13.3 MCP server

`irodori-rust.exe --mcp` starts the built-in Model Context Protocol server over stdio (newline-delimited JSON-RPC 2.0) for AI-agent control. It shares the workspace with the GUI and exposes 25 tools (see the README MCP section for the client configuration and full tool descriptions).

- Status: `get_status`, `list_devices`, `unload_model`
- Models: `list_models`, `download_model`, `delete_model`
- Voices: `list_voices`, `register_voice`, `update_voice`, `replace_voice_audio`, `delete_voice`, `design_voice`
- Synthesis: `synthesize`
- Scripts & bundles: `list_scripts`, `get_script`, `create_script`, `update_script`, `delete_script`, `synthesize_script`, `export_bundle`
- Dictionary: `list_dictionary`, `set_dictionary_entry`, `delete_dictionary_entry`
- Settings: `get_settings`, `update_settings`

```json
{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"my-agent","version":"1.0"}}}
{"jsonrpc":"2.0","method":"notifications/initialized"}
{"jsonrpc":"2.0","id":2,"method":"tools/list"}
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"synthesize","arguments":{"text":"こんにちは。","model":"pdd-4","out":"outputs/hello.wav"}}}
```

- Results are JSON text in `result.content[0].text`; tool errors return `isError: true` with a message.
- Arguments are validated against the JSON Schema from `tools/list` (unknown arguments, wrong types, out-of-range values and invalid enums are rejected).
- `synthesize` applies voice effects, speed, trailing silence and optional dictionary replacement in the same order as the GUI; `synthesize_script` renders a saved script and saves results/statuses back to it. Partial `generation` updates in `update_script` merge into existing settings; when only some cards are rendered, unregenerated continuation results after regenerated cards are cleared so stale audio is not bundled.
- MCP error messages (engine, audio and storage errors included) are in English. Stored card statuses keep their canonical Japanese values (e.g. `完了`, `失敗`); `update_settings` `language` updates the GUI language on the next GUI launch (the running MCP process stays in English).
- Model IDs and aliases are case-insensitive (`Q5_K`, `q5_k`, `PDD4`, `pdd_4`, `v5-mf`, etc.). `synthesize` appends `.wav` to `out` when it has no extension.
- `synthesize_script` accepts a partial `generation` object applied only to that run (the script's saved `generation` is unchanged; results rendered with an overridden `generation` won't match the script's default signature for GUI bundles until rendered with matching settings). Each card uses its voice's model.
- `export_bundle` accepts `gap_seconds` (0–10 s) to insert silence between lines for WAV bundles (not supported with `format: "zip"`). When omitted it uses `bundle_gap_seconds` from settings (initial 0.0 s); pass `0` for no inserted gap.
- Models needed by `synthesize`, `design_voice` or `synthesize_script` are downloaded automatically when missing.

---

## 14. Data Locations and Environment Variables

### 14.1 Folder layout

```text
Irodori-Rust-GUI/
├── irodori-rust.exe          Executable (bundled)
├── runtime/speech/           speech.cpp binaries (speech.exe / speech.dll / ggml*.dll)
├── assets/fonts/             Zen Maru Gothic
├── licenses/                 Third-party license notices
├── models/                   GGUF models (download destination)
├── voices/
│   ├── index.json            Registered voices
│   └── <voice_id>/           Reference WAVs and avatar PNGs
├── projects/<project_id>.json  Scripts (cards, generation settings, results)
├── config/
│   ├── settings.json         Application settings
│   └── reading_dictionary.json  Reading dictionary
├── outputs/
│   ├── internal/<run_id>/    Raw generated WAVs (01.wav, 02.wav… / voice_XX.wav)
│   └── exports/              Default auto-export folder
├── temp/                     Temporary files
└── cache/                    Log folder
```

- Windows CJK fonts (Microsoft YaHei / Microsoft JhengHei) and Segoe UI Symbol are loaded from `%WINDIR%\Fonts` at runtime for Chinese text and icons; they are not bundled with the app.
- Portable use: close the app, copy the whole folder, and settings/voices/scripts/models move with it.
- Models, outputs, and scripts are excluded from Git via `.gitignore`.
- Deleting a voice removes it from `voices/index.json` but leaves `voices/<id>/` files in place; remove them manually if desired.

### 14.2 Environment variables

| Variable | Effect |
|---|---|
| `IRODORI_ROOT` | Override the workspace root (parent of `runtime/speech`, `models`, etc.) |
| `IRODORI_SPEECH_DIR` | Override the folder containing `speech.dll` / `speech.exe` |
| `IRODORI_FFMPEG` | Override the `ffmpeg.exe` path |

When unset, the app searches up to five parent folders of the executable for `runtime/speech/speech.dll`.

---

## 15. Troubleshooting

| Symptom | Check / action |
|---|---|
| GUI fails to start with an initialization error such as `speech.cpp を初期化できません` / `Could not initialize speech.cpp` | Ensure `runtime/speech/speech.dll` and `ggml*.dll` exist with the expected layout. Move `runtime/speech` with the exe |
| Model download fails | Check network, free disk space, and `curl.exe`. A leftover `.partial` resumes on retry. On SHA-256 mismatch the partial is deleted. Use Refresh in the Models tab |
| Generation says a model is not downloaded | Download it from the Models tab (check the voice's model). The CLI attempts automatic download |
| No GPU found / falls back to CPU | Pick a device explicitly in the top bar (e.g. `Vulkan1`), list devices with `irodori-rust.exe devices`, and update the Vulkan driver |
| `音声生成に失敗しました` / `Audio generation failed` | Read the error. Typical causes: model unavailable, missing reference audio, token limit, duration limit |
| "Text exceeds the model token limit (N tokens)" | Use Auto-split long text or split the card manually |
| "Audio was truncated at the generation limit" | Shorten or split the text; review `seconds` if set |
| Continuation fails | Ensure the previous card is generated and its audio file still exists. Use Generate all to regenerate from the start |
| Speed change fails | FFmpeg is required. Put `ffmpeg.exe` on `PATH`, place it at `runtime/ffmpeg/bin/ffmpeg.exe`, or set `IRODORI_FFMPEG` |
| Voice design cannot generate | Check that the model is downloaded, is not v5-MF, and that Voice Caption and Name are filled in |
| Registering reference audio fails | Verify the clip is 1–120 s. Non-WAV needs FFmpeg. Avatars over 2 MB fail |
| Avatar not shown | Use PNG or JPEG (WebP unsupported) within 2 MB |
| Bundle says "no audio for the current inputs" | Regenerate the listed lines (un-generated, edited, failed, or unsigned results) |
| Loaded input data shows "Unregistered voice" | Register the voice again or choose another voice for the card |
| No sound during preview | Check the default Windows playback device and volume (including SPDIF vs Speakers on 5.1 devices). Playback converts audio to 16-bit stereo and uses WASAPI, falling back to MCI on initialization failure. Starting another preview stops the previous one |
| Cannot connect to HTTP API | Start the server in Settings or run `serve`; check for port conflicts (default 9880). Binding is loopback only |
| HTTP API returns 400 | Read the `error` field. `response_format` must be `wav`/`pcm`, `speed` 0.75–1.5, `speed=1.0` with `stream=true`, and `voice` must exactly match a registered name/ID |
| Streaming stops mid-way | A later phrase may have failed synthesis; retry non-streaming or reduce the number of phrases |
| Old results excluded from bundles / regeneration needed | Expected: the input signature no longer matches. Regenerate the lines |
| Text or UI is too large / overflows | Lower **UI scale** in Settings (100% / 110% / 125% / 150%). Model paths and export paths use ellipsis with the full text on hover |
| Chinese characters show as boxes or are missing | Chinese UI needs Windows CJK fonts: Microsoft YaHei (`msyh.ttc`) for Simplified Chinese and Microsoft JhengHei (`msjh.ttc`) for Traditional Chinese. Without them the app falls back to Zen Maru Gothic and some glyphs may not render |

---

## 16. Limitations (v0.1.0)

- HTTP `response_format` supports `wav` / `pcm` only (no FLAC / OGG / MP3 transcoding).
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

---

## 17. License and Credits

- This project: **MIT License** ([LICENSE](../LICENSE))
- Inference engine: **nyosegawa / speech.cpp v0.19.0** (MIT, GGML / Vulkan / CPU)
- Models: **Aratako / Irodori-TTS-v5-Small, v5-Small-MF** (MIT), **DeNA / Irodori-TTS-v5-Small-PDD-4step, PDD-2step** (MIT), GGUF conversion by **sakasegawa** (MIT)
- Font: **Zen Maru Gothic** (SIL OFL 1.1); Chinese UI and icons use Windows system fonts (Microsoft YaHei / Microsoft JhengHei / Segoe UI Symbol) loaded at runtime (not bundled)
- Audio processing: **FFmpeg** (LGPL build used from the system)
- Rust crates: see `Cargo.lock`

See [licenses/THIRD-PARTY-NOTICES.md](../licenses/THIRD-PARTY-NOTICES.md) for details.

### Notice

- Do not clone or impersonate any person's voice without their explicit consent; do not generate deceptive speech or misinformation.
- Use of generated audio is your responsibility and must comply with applicable terms and laws.
