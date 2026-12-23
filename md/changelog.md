# Changelog

## v1.0.0

Irodori-Rust-GUI is a native Rust Windows desktop voice studio for Irodori-TTS v5, powered by speech.cpp v0.19.0 (GGML / Vulkan / CPU, MIT License). First public release:

- 6-language GUI (Japanese, English, Simplified Chinese, Traditional Chinese, French, Spanish) with UI scale settings, undo/redo, and per-card voice effects (volume, pitch, intonation, short / long pauses, joy / anger / sadness).
- 9 selectable models: full-size F16, Q8_0 and Q5_K across standard v5 (40 steps), official fast v5-MF (4 steps) and DeNA-distilled PDD-4 (4 steps) / PDD-2 (2 steps), downloaded with Range resume and SHA-256 verification.
- Voice cloning from local audio, caption-based voice design, voice management with avatars, multi-line script cards, portable input documents, reading dictionary, and combined WAV / ZIP export.
- Local HTTP API (`127.0.0.1`), a built-in MCP server (`--mcp`, 25 tools) for agent control, and CLI commands (`devices`, `models`, `pull`, `synth`, `serve`, `play`). MIT License.

- **Release notes:** [v1.0.0 Release Notes (GitHub)](https://github.com/ussoewwin/Irodori-Rust-GUI/releases/tag/v1.0.0)
