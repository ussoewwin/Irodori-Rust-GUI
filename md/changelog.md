# Changelog

## v1.0.2

Model-limit long-text splitting with sequential synthesis and joined output, plus version bump, docs and screenshots.

- Long text is now split only when it exceeds the model's limits, not by arbitrary length: the old 50-second / 360-character guideline split was removed. A split happens only when the text's token count (measured with the model's real tokenizer from the local GGUF via `speech_model_info_open`, without loading model weights) exceeds the model's `max_text_tokens`, or when the estimated speech duration (multiplied directly by `duration_scale`; requests with manual `seconds` set are never auto-split and are generated in one pass so every part is not stretched to `seconds`) exceeds the model's one-pass maximum (`max_seconds`, 60 s). Text within both limits is never split.
- When split, the chunks are synthesized one after another in order (each chunk is synthesized independently with the card's reference voice; synthesized audio is never chained into continuation to avoid downstream quality loss), joined directly in order with no forced padding silence, and the card's voice effects, speed and trailing silence are applied once to the joined audio. The card stays a single card; the joined result is output as one audio file (WAV or MP3 per settings), saved to the export folder when splitting occurred even if auto-export is off.
- The same processing applies to GUI generation ("このセリフを生成" / "すべて生成"), CLI `synth`, MCP `synthesize` (returns `chunks_synthesized`), HTTP `/v1/irodori/synthesize` and `/v1/audio/speech` (`stream: false`), and each card of `synthesize_script`.
- The split-and-join button was moved to the bottom generate-button row (next to "このセリフを生成" / "すべて生成") and renamed to "長文を分割・生成・結合" (English UI: `Split, generate & join`), with a hover explanation, in all 6 UI languages.
- Version bumped to 1.0.2: `Cargo.toml` and `Cargo.lock` are `1.0.2`; the GUI badge, CLI `--version`, HTTP and MCP version reporting follow `CARGO_PKG_VERSION`. README / USAGE guides (English and Japanese) and all 12 documentation screenshots were updated for v1.0.2 and the new long-text button, including the model tab download states and settings tab description matching the images.
- Removed the 50 s estimate display note (now shows the model's 60 s upper limit), added the new UI strings in 6 languages, and cleaned up leftover temporary backup executables (`temp/`).
- Fixed split chunks losing whitespace at chunk boundaries: both the minimal split and the refine pass now keep every character of the input (chunks concatenate back to the exact input text, including spaces in English or mixed text); covered by whitespace-lossless tests. Manual `seconds` requests read model info in a single open without unwrapping, and `refine_parts` no longer stops at an arbitrary depth counter while pieces remain over model limits.

- **Release notes:** [v1.0.2 Release Notes (GitHub)](https://github.com/ussoewwin/Irodori-Rust-GUI/releases/tag/v1.0.2)

## v1.0.1

Bug fixes and feature updates since v1.0.0.

- OS clipboard support: enabled the `eframe` `clipboard` feature so text fields support OS-level cut, copy and paste.
- Video files as voice-clone references: cloning and reference-audio dialogs, WAV normalization and the MCP tools now accept video containers (`mp4`, `mkv`, `mov`, `avi`, `webm`, `m4v`, `wmv`, `flv`, `ts`, `mpg`, `mpeg`, or any FFmpeg-readable input) and extract the audio track.
- Dedicated vocal-separation circuit to remove BGM/music from clone references: added `src/vocal_extract.rs`, which separates the vocal track before saving or using a reference WAV. Added the GUI voice-tab options "人声のみ抽出（BGM・音楽を除去）" and "人声のみ抽出で置き換え" (downloads the ~316 MB separation model and runtime on first use), `--extract-voice` on CLI `synth`, `extract_voice` on HTTP requests and on the MCP tools `register_voice` / `replace_voice_audio` / `synthesize` (default `true` for video files, `false` for audio files), 6-language strings, and plan/window/asset-hash unit tests.
- Downloaded-model counter in the left navigation: the sidebar model entry now shows `モデル: <downloaded> / <total> 種` (`Models: <downloaded> / <total>` in English UI) instead of the static model-kind count and refreshes in real time from local model polling, in all 6 UI languages.
- Script saving and input-data dialog folders: the script "保存" button now also saves a named copy to `outputs/text/<script name>.json` alongside `projects/<id>.json` and reports the workspace-relative path; the input-data JSON save and load dialogs now start in `outputs/text` (created if missing) with the `入力データ_<date>.json` default name on save. `.gitignore` now excludes generated audio/video archives, model weights and `outputs/text/*.json` files.
- Documentation screenshots regenerated to match the current UI: all 12 Japanese and English screenshots (`01`–`06` for each language) were regenerated at the real capture size and high DPI with the logo and icons, and the README / USAGE captions were updated to match the images.
- Editor tag palette, tag checks and official caption/tag examples aligned with the official Irodori-TTS specification:
  - Tag buttons for the official 7 scoped tags (`<whisper>`, `<emphasis>`, `<soft>`, `<fast>`, `<slow>`, `<stress>`, `<forceful>`) plus `[...]` freeform tags, with hover hints in 6 languages; buttons wrap the current selection or insert an empty pair at the caret with the cursor inside the closing tag.
  - Tag autocomplete via `egui::CompletionPopup` backed by the official `tags.csv` bundled as `assets/tags.csv` (17,425 tags: tier 1 = 916, tier 2 = 3,249, tier 3 = 13,260), ordered by frequency tier, character length and alphabetically (up to 12 candidates with usage-frequency tier labels), opened from `[` in text or `<` / `</` for scoped tags, plus tag-starter suggestions when the query is empty.
  - Tag validation (`tag_issues`) flagging unsupported scoped tags, unclosed opening tags, unexpected closing tags and mismatched nesting, with a note that per the official specification an unclosed scoped tag applies to the rest of the text, and a hint shown when no tags are used.
  - Official caption examples: Style Caption dropdown with all 24 official examples (14 Japanese, 10 English) and Voice Caption dropdown for voice design with all 20 official examples (14 Japanese, 6 English). Every item is displayed translated into the current UI language (Japanese / English / Simplified Chinese / Traditional Chinese / French / Spanish; never mixing languages) while the applied caption text is Japanese (official Japanese text or Japanese translation of an official English example); selecting appends (Style) or replaces (Voice). Also includes the official tagged text examples dropdown (137 examples, all 98 from `docs/tag_examples.md`) inserted at the caret. Replaces the earlier 6 custom style presets, with a Voice (who) vs Style (how) note.
  - Added the in-editor "タグとキャプションの書き方（公式仕様）" guide (6 languages) and aligned the MCP `initialize` instructions and `synthesize` / card schema descriptions with the official spec, 7 scoped tags and 24 examples.
  - Added `assets/tags.csv` attribution (Aratako/Irodori-TTS, MIT License) to `licenses/THIRD-PARTY-NOTICES.md` and the README credits.
- Fixed selection loss when clicking tag buttons: moving the pointer from the text box to a tag button collapsed the selection so an empty tag pair was inserted. The selection made while the text box is focused is now kept and wrapped by the tag button.
- Version bumped to 1.0.1: `Cargo.toml` is now `1.0.1`, and the GUI top-bar badge, Credits heading, CLI `--version` / `--help`, HTTP `/healthz` and MCP `serverInfo.version` all report `1.0.1` via `CARGO_PKG_VERSION`.
- Documented CFG condition requirements: noted in the MCP `generation` schema descriptions and the README / USAGE guides (English and Japanese) that non-default values above 0 for `cfg_scale_speaker` (requires reference audio), `cfg_scale_voice` (requires `voice_caption`) and `cfg_scale_style` / `cfg_min_t_style` (requires a non-empty Style Caption) are rejected by speech.cpp when the corresponding condition is absent.

- **Release notes:** [v1.0.1 Release Notes (GitHub)](https://github.com/ussoewwin/Irodori-Rust-GUI/releases/tag/v1.0.1)

## v1.0.0

Irodori-Rust-GUI is a native Rust Windows desktop voice studio for Irodori-TTS v5, powered by speech.cpp v0.19.0 (GGML / Vulkan / CPU, MIT License). First public release:

- 6-language GUI (Japanese, English, Simplified Chinese, Traditional Chinese, French, Spanish) with UI scale settings, undo/redo, and per-card voice effects (volume, pitch, intonation, short / long pauses, joy / anger / sadness).
- 9 selectable models: full-size F16, Q8_0 and Q5_K across standard v5 (40 steps), official fast v5-MF (4 steps) and DeNA-distilled PDD-4 (4 steps) / PDD-2 (2 steps), downloaded with Range resume and SHA-256 verification.
- Voice cloning from local audio, caption-based voice design, voice management with avatars, multi-line script cards, portable input documents, reading dictionary, and combined WAV / ZIP export.
- Local HTTP API (`127.0.0.1`), a built-in MCP server (`--mcp`, 25 tools) for agent control, and CLI commands (`devices`, `models`, `pull`, `synth`, `serve`, `play`). MIT License.

- **Release notes:** [v1.0.0 Release Notes (GitHub)](https://github.com/ussoewwin/Irodori-Rust-GUI/releases/tag/v1.0.0)
