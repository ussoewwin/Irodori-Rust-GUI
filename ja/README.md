# Irodori-Rust-GUI

<p align="center">
  <img src="../logo.png" alt="Irodori-Rust-GUI ロゴ" width="320">
</p>


<table align="center">
  <tr>
    <td align="center" bgcolor="#e5e7eb" width="88" height="36"><a href="../README.md"><font color="#4b5563"><b>EN</b></font></a></td>
    <td align="center" bgcolor="#d4465e" width="88" height="36"><font color="#ffffff"><b>日本語</b></font></td>
  </tr>
</table>

**Rust** で書かれた Windows 向けネイティブデスクトップ音声スタジオです。推論エンジンは **speech.cpp v0.19.0**（GGML / Vulkan / CPU、MIT License）を `speech.dll` の C ABI 経由で呼び出します。

**ドキュメント:** [使用解説書（日本語）](../docs/USAGE.ja.md) ｜ [User Guide (English)](../docs/USAGE.md)

- 対応モデル（すべて MIT・厳選 5 種）
  - 標準 v5（40 ステップ・Q5_K / Q8_0）— 言葉からの声作成・CFG 対応
  - 公式高速 v5-MF（4 ステップ・Q8_0）— 参照音声専用
  - 高速 PDD-4（4 ステップ・Q8_0・DeNA 蒸留）— 言葉からの声作成・軽量デコーダ対応
  - 超高速 PDD-2（2 ステップ・Q8_0・DeNA 蒸留）— 同上
- 機能
  - **UI**: 6 言語（日本語 / English / 简体中文 / 繁體中文 / Français / Español）をオプション設定から即時切替・自動保存。UI の表示倍率（100 / 110 / 125 / 150%・即時反映）、Zen Maru Gothic 同梱＋中国語用に Windows の CJK フォントを利用
  - **音声作成**: 複数セリフの台本（カード）、話者選択、話し方（Style Caption）、続き生成、話速（FFmpeg atempo）、終了無音、生成設定（CFG、steps、seed、seconds、duration_scale など）、長文の自動分割、台本の自動保存、自動書き出し（音声効果から下はスクロール）
  - **声の登録・管理**: 手元の音声（1〜120 秒）からのクローン登録、言葉からのボイスデザイン（候補生成 → 選択して登録）、名前・モデル・話し方・**アバター画像**の編集、音声差し替え、削除
  - **モデル**: 5 モデルの一覧・取得状況・ダウンロード（Range 再開・進捗・SHA-256 検証）・削除
  - **読み辞書**: `config/reading_dictionary.json` の登録・更新・削除（タグ表記 `[...]` / `<soft>` は壊さず本文に適用。`<soft>…</soft>` 内の本文も置換対象）
  - **元に戻す／やり直し**: 入力スナップショット（カード・生成設定・辞書 ON/OFF）を最大 100 段。カードの生成結果・状態はカード ID ごとに復元。ツールバーのボタンと `Ctrl+Z` / `Ctrl+Y`（`Ctrl+Shift+Z`）
  - **入力済みデータの保存・呼び出し**: `irodori-input` v1 JSON（台本の入力だけを保存し、生成結果や音声パスは含めない）。未登録の話者は「未登録の話者」として保持し、話者を選び直せます
  - **まとめ音声**: 生成済みセリフを順に結合した WAV と、セリフごとの WAV（＋設定時は同名 TXT）を格納した ZIP を保存。現在の入力と一致しない（未生成・入力変更後）セリフがあれば保存を拒否。設定の「まとめWAVのセリフ間の無音」（`bundle_gap_seconds`・0〜5 秒・既定 0.0）でまとめ WAV のセリフ間に無音を挿入できます（GUI と MCP で共通）
  - **A.I.VOICE 風 音声効果**: カードごとに縦スライダーを横一列に並べたパネル（上にラベル・中央に縦スライダー・下に数値ボックス）。音量（0〜2倍）・高さ（0.5〜2倍・FFmpeg rubberband フォルマント保持）・抑揚（0〜2倍）・短/長ポーズ（0〜500 / 80〜2000 ms）・喜び/怒り/悲しみ（0〜1）を調整。感情と抑揚は Style Caption への指示にも反映。Undo/Redo・入力データ・生成シグネチャ・CLI `synth` にも対応。左ナビゲーションの下部には兎のロゴを表示
  - **音声の試聴再生**: 生成結果・登録話者の参照音声・ボイスデザイン候補を Windows WASAPI（16bit ステレオ変換・MCI フォールバック）で再生／停止
  - **ローカル HTTP API／ストリーミング**: GUI の設定画面から開始/停止、または `irodori-rust serve` で起動（下記）
  - **MCP サーバー（エージェント操作）**: 組み込みの stdio Model Context Protocol サーバー（`irodori-rust.exe --mcp`）。モデル・声（クローン/デザイン/更新/削除）・台本・合成・まとめ書き出し・辞書・設定の 25 ツールを公開

## ビルド

```powershell
git clone https://github.com/ussoewwin/Irodori-Rust-GUI.git
cd Irodori-Rust-GUI
cargo build --release
copy target\release\irodori-rust.exe .\irodori-rust.exe
```

ビルド済みの `irodori-rust.exe` をリポジトリ直下に同梱しています。ビルド要件: Rust 1.99+（`x86_64-pc-windows-msvc`）。`runtime/speech` と `assets/fonts`（Zen Maru Gothic）はリポジトリに同梱済みです。FFmpeg は話速変更・高さ変更（`rubberband`）・非 WAV 入力のときだけ使用し、`PATH` 上の `ffmpeg.exe` または `runtime/ffmpeg/bin/ffmpeg.exe` を探します。中国語表示では Windows のシステムフォント（Microsoft YaHei / Microsoft JhengHei）とアイコン用に Segoe UI Symbol を実行時に読み込みます（同梱なし）。

## 実行

```powershell
# GUI（引数なし）
.\irodori-rust.exe

# CLI
.\irodori-rust.exe devices
.\irodori-rust.exe models
.\irodori-rust.exe pull irodori-tts-v5:q5_k
.\irodori-rust.exe synth --model irodori-tts-v5:q5_k `
  --text "[calm, measured narration]こんにちは。今日はいい天気ですね。" `
  --seed 42 --out outputs/hello.wav

# 参照音声（ボイスクローン）
.\irodori-rust.exe synth --model irodori-tts-v5:q5_k --text "おはようございます。" `
  --ref-wav outputs/hello.wav --out outputs/clone.wav

# 続き生成
.\irodori-rust.exe synth --model irodori-tts-v5:q5_k --text "明日も晴れるといいですね。" `
  --continuation-wav outputs/hello.wav --original-text "こんにちは。今日はいい天気ですね。" `
  --out outputs/continuation.wav

# PDD-4（4 ステップ・言葉からの声作成）
.\irodori-rust.exe synth --model irodori-tts-v5-pdd4:q8_0 `
  --text "[cheerful, animated]おはようございます！" `
  --voice-caption "明るい声の若い女性" --style-caption "元気よく話す" --out outputs/pdd4.wav

# 試聴再生（WASAPI / MCI フォールバック）
.\irodori-rust.exe play outputs\hello.wav

# ローカル HTTP API（127.0.0.1 のみ）
.\irodori-rust.exe serve --port 9880

# 組み込み MCP サーバー（stdio JSON-RPC・AI エージェント操作）
.\irodori-rust.exe --mcp
```

モデルは `models/` に保存されます。未取得のモデルは生成時に自動ダウンロードも試みます（進捗表示あり）。GUI の「モデル」タブから明示的にダウンロードするのが確実です。

## ローカル HTTP API

GUI の「オプション設定」→「ローカル HTTP API」から開始/停止できます（GUI 起動時の自動開始も設定可能）。CLI では `irodori-rust serve [--host 127.0.0.1] [--port 9880]`。**ループバック（127.0.0.1 / localhost / ::1）のみ**バインド可能です。

| メソッド | パス | 内容 |
|---|---|---|
| GET | `/healthz` `/health` | ヘルス JSON |
| GET | `/devices` | 実行機器一覧 |
| GET | `/v1/models` | 5 モデルの一覧・取得状況 |
| GET | `/v1/voices` | 登録話者一覧 |
| GET | `/` | エンドポイント概要（テキスト） |
| POST | `/v1/irodori/synthesize` | ネイティブ JSON リクエスト |
| POST | `/v1/audio/speech` | OpenAI 互換 JSON（`input` / `instructions` / `speed` 等） |

### リクエスト（JSON）

`/v1/audio/speech` は `input` を `text` の別名、`instructions` を `style_caption` の別名として受理します。`irodori` オブジェクト内のフィールドもトップレベルのフォールバックとして読みます。

| フィールド | 既定 | 説明 |
|---|---|---|
| `text` / `input` | 必須 | 読み上げ文章（1〜4096 文字） |
| `model` | `irodori-tts-v5:q5_k` | 5 モデル ID のいずれか（大小無視・別名: `pdd-4`, `pdd_4`, `v5-mf`, `Q5_K`, `q8` など） |
| `voice` / `voice_id` | なし | 登録話者の名前または ID（参照音声と話し方を流用） |
| `reference_audio` / `ref_wav` | なし | 参照 WAV のパス（プロジェクトルート相対または絶対・最大 1 件） |
| `voice_caption` | なし | 言葉からの声作成（参照音声とは併用不可・v5-MF では不可） |
| `style_caption` / `instructions` | なし | 話し方（Style Caption） |
| `continuation_wav` + `original_text` | なし | 続き生成 |
| `seed` | なし | シード（0〜2^53-1） |
| `steps` / `num_steps` | モデル既定 | ステップ数 |
| `seconds` | なし | 固定長（秒） |
| `duration_scale`, `cfg_scale_*`, `cfg_guidance_mode`, `cfg_min_t*`, `cfg_max_t`, `sway_coeff`, `speaker_kv_scale`, `truncation_factor`, `rescale_k`, `rescale_sigma` | 既定値 | 生成設定 |
| `codec_decoder` | 設定値 | `original` / `w768-48k` / `w384-48k` |
| `device` | 設定値 | `auto` / `gpu` / `cpu` / デバイス名 |
| `speed` | 1.0 | 0.75〜1.5（FFmpeg atempo・**`stream=true` では未対応**） |
| `response_format` | `wav` | `wav`（48 kHz / 24-bit mono）または `pcm`（24-bit little-endian mono、ヘッダなし） |
| `stream` | false | 句単位ストリーミング |
| `stream_format` | - | `framed`: 各チャンク先頭に 4 バイト big-endian 長を付与 |

### 例

```powershell
curl.exe -sS -X POST http://127.0.0.1:9880/v1/irodori/synthesize `
  -H "Content-Type: application/json" `
  -d '{"text":"こんにちは。","model":"irodori-tts-v5-pdd4:q8_0","seed":42}' `
  -o out.wav

curl.exe -sS -X POST http://127.0.0.1:9880/v1/audio/speech `
  -H "Content-Type: application/json" `
  -d '{"model":"irodori-tts-v5:q5_k","input":"おはようございます。","voice":"<登録話者名>","instructions":"明るく","response_format":"wav"}' `
  -o speech.wav
```

### ストリーミング

`"stream": true` で文章を句（`。！？!?；;`・改行・読点など）に分割し、1 句ずつ合成して逐次送出します。

- `response_format: "wav"`（既定）: `Transfer-Encoding: chunked`。最初のチャンクは RIFF ヘッダ付き（複数句のとき RIFF/data サイズは `0xFFFFFFFF` の不明長）、2 チャンク目以降は PCM24 フレームのみ。
- `response_format: "pcm"`: 全チャンクが PCM24 フレームのみ。
- `X-TTS-Segments` ヘッダに句数、`X-Sample-Rate: 48000`。
- 句数は最大 128。`seconds` または `continuation_wav` と複数句の組み合わせは非ストリーミングを要求します（エラー）。
- 2 句目以降の合成に失敗した場合はストリームを終了します（初句の失敗は JSON エラーで返却）。

## MCP サーバー（エージェント操作）

### 概要

`irodori-rust.exe` には、AI エージェントがアプリをプログラムから操作・確認するための **Model Context Protocol (MCP)** サーバー（stdio）を組み込みました。モデル、声（クローン・ボイスデザイン・更新・削除）、台本、音声合成（1 行単位および台本全体）、まとめ書き出し、読み辞書、オプション設定の 25 ツールを公開します。サーバーは独立プロセスとして動作し、GUI と同じワークスペース（`config/`・`voices/`・`projects/`・`models/`・`outputs/`）を共有します。

```text
irodori-rust.exe --mcp
```

改行区切りの JSON-RPC 2.0（`initialize`・`tools/list`・`tools/call`・`ping`）を stdin/stdout で話します（`Content-Length` 形式のフレーミングなし）。各ツールの結果は `result.content[0].text` に JSON テキストで返し、ツール単位の失敗はサーバーを落とさず `isError: true` とメッセージを返します。引数は `tools/list` が返す JSON Schema で検証されます。

### クライアント設定

```json
{
  "mcpServers": {
    "irodori-rust": {
      "command": "<irodori-rust.exe のパス>",
      "args": ["--mcp"]
    }
  }
}
```

`irodori-rust.exe` の絶対パスを指定してください（`PATH` 上にある場合は `irodori-rust.exe` でも可）。

### 使い方

1. 上記設定で MCP クライアントに追加する（または `irodori-rust.exe --mcp` を直接起動する）。
2. `initialize` を送り、続けて `notifications/initialized` を送る:

```json
{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"my-agent","version":"1.0"}}}
{"jsonrpc":"2.0","method":"notifications/initialized"}
{"jsonrpc":"2.0","id":2,"method":"tools/list"}
```

3. `tools/call` でツールを呼ぶ:

```json
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"get_status","arguments":{}}}
{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"list_voices","arguments":{}}}
{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"synthesize","arguments":{"text":"こんにちは。","model":"pdd-4","seed":42,"out":"outputs/hello.wav"}}}
```

4. `result.content[0].text` を JSON として解析する。`result.isError` が `true` のときは本文がエラーメッセージです。

### 利用可能なツール（25）

- **状態**: `get_status`, `list_devices`, `unload_model`
- **モデル**: `list_models`, `download_model`, `delete_model`
- **声**: `list_voices`, `register_voice`, `update_voice`, `replace_voice_audio`, `delete_voice`, `design_voice`
- **音声合成**: `synthesize`
- **台本・まとめ**: `list_scripts`, `get_script`, `create_script`, `update_script`, `delete_script`, `synthesize_script`, `export_bundle`
- **読み辞書**: `list_dictionary`, `set_dictionary_entry`, `delete_dictionary_entry`
- **設定**: `get_settings`, `update_settings`

補足:

- MCP のエラーメッセージ（エンジン・音声処理・ストレージ層の例外を含む）と新規台本の既定名は英語で返ります（台本に保存される状態文字列は `完了`・`失敗` などの固定値。`update_settings` の `language` は次回 GUI 起動時の UI 言語を変更し、起動中の MCP プロセスの文言は英語のまま）。
- モデル ID・別名は大文字小文字を区別しません（`irodori-tts-v5:q5_k`・`Q5_K`・`q5_k`・`PDD4`・`pdd_4`・`v5-mf`・`Q8` などを受け付けます）。
- パスはワークスペースルート相対または絶対です。`synthesize` は 24bit モノラル WAV を書き出し、GUI と同じ順序で音声効果・話速（FFmpeg `atempo`）・終了無音・任意の辞書置換・続き生成を適用します。未取得のモデルは自動ダウンロードします。
- `synthesize` は `out` に拡張子がないとき `.wav` を付けます。
- `synthesize_script` は GUI と同じくカードを順に合成し（辞書・カードごとの声/話し方/音声効果・続き生成・設定済みファイル名パターンでの自動書き出し）、`save_results` が `false` でなければ結果と状態を台本 JSON に保存します。`generation`（一部項目のみのオブジェクト）を渡すとその実行にだけ適用され、台本に保存された既定 `generation` は書き換わりません。一時的に違う `generation` で生成した結果は台本既定値とのシグネチャが一致しないため、GUI のまとめ書き出しでは対象外になります（誤混入防止）。各カードは話者のモデルで合成します（別モデルを使う場合は `synthesize` または `update_voice` を使用）。
- `export_bundle` の `gap_seconds`（0〜10 秒）を指定すると WAV 結合時にセリフ間へ無音を挿入できます（会話劇向け。ZIP では使用不可）。省略時は共通設定 `bundle_gap_seconds`（設定タブの「まとめWAVのセリフ間の無音」または MCP `update_settings` で変更・初期値 0.0）を使い、`0` を明示すれば設定にかかわらず無音挿入なしで書き出します。
- モデル ID・別名の変換は HTTP API と共通（`models::map_model_alias`）で、大文字小文字を区別せず同じ別名を使えます。
- アイコン選択ダイアログのファイル種別は PNG / JPEG のみに修正しています（同梱の `image` クレートでは WebP をデコードできないため）。
- `design_voice` は候補 WAV を `outputs/internal/<run_id>/` に保存します。選んだ候補を `register_voice` の `audio_path` に渡して登録します。
- 破壊的ツール（`delete_model`, `delete_voice`, `delete_script`, `delete_dictionary_entry`, `unload_model`）は annotations に `destructiveHint: true` を持ちます。

## 構成

```text
Irodori-Rust-GUI/
├── Cargo.toml
├── src/
│   ├── main.rs      # エントリ（GUI / CLI / serve / play）
│   ├── app.rs       # egui UI（台本・声・モデル・辞書・設定・履歴・まとめ書き出し）
│   ├── i18n.rs      # 6 言語 UI 文字列・言語状態・ヘルパー
│   ├── i18n/        # 翻訳テーブル（ui.rs / models.rs / backend.rs）
│   ├── mcp.rs       # 組み込み stdio MCP サーバー（エージェント操作・25 ツール）
│   ├── features.rs  # Undo/Redo 状態、入力データ、シグネチャ、まとめ WAV/ZIP
│   ├── server.rs    # ローカル HTTP API・句単位ストリーミング
│   ├── engine.rs    # speech.cpp エンジン・バックグラウンドジョブ
│   ├── speech.rs    # speech.dll C ABI バインディング
│   ├── models.rs    # 5 モデルの定義・カタログ・ダウンロード・SHA-256
│   ├── store.rs     # 設定・話者・台本・読み辞書・分割・書き出し
│   └── audio.rs     # WAV I/O・FFmpeg・WASAPI 再生
├── docs/            # 使用解説書（日本語: USAGE.ja.md / English: USAGE.md）
├── runtime/speech/  # speech.cpp v0.19.0 バイナリ（MIT）
├── assets/fonts/    # Zen Maru Gothic（SIL OFL 1.1）
├── licenses/        # 各ライセンス・THIRD-PARTY-NOTICES
├── models/          # GGUF モデル（実行時生成・gitignore）
├── voices/          # 登録話者（index.json・参照音声・アバター）
├── projects/        # 台本 JSON
├── config/          # settings.json / reading_dictionary.json
└── outputs/         # internal/（生音声）・exports/（書き出し）
```

データは `voices/index.json`、`projects/*.json`、`config/reading_dictionary.json`、`config/settings.json` に保存します。

## 検証済み（Windows 11 / RTX 5060 Ti 16GB / driver 621.47）

- `cargo test`: **25 passed / 0 failed** — 辞書のタグ保護、長文分割の可逆性・タグ均衡、ファイル名サニタイズ、入力データの往復・未登録話者処理、Undo スナップショットの入力・アウトカム復元、まとめ WAV の結合値・ZIP エントリ名（WAV + TXT）、生成シグネチャ不一致の拒否、句分割、API リクエスト検証、音声効果 DSP（音量・抑揚エンベロープ・ポーズ調整）、6 言語テーブル検証（プレースホルダ数一致）・言語切替、MCP プロトコル/ツールスキーマ検証、ワークスペース系ツール、声のライフサイクル、モデル別名の大小無視・拡張子自動付与・`gap_seconds` によるセリフ間無音の挿入、モデル別名の共通変換・`bundle_gap_seconds` の範囲チェック
- 実生成（Vulkan1 / RTX 5060 Ti）: 標準 v5 Q5_K（40 steps）・参照音声クローン・続き生成・PDD-4 Q8_0（4 steps・Voice caption + Style caption）
- 音声効果の実測（PDD-4 Q8_0）: 処理後の音声が 5.68 秒 → 4.60 秒、ピーク 0.999 → 0.701
- HTTP API 実測（`serve --port 9898`）: GET 各エンドポイントと入力エラー、`/v1/irodori/synthesize` 参照音声付き WAV（200）、`/v1/audio/speech`（PDD-4・`voice_caption`・PCM 224,640 バイト = 1.56 秒 @48k 24bit）、ストリーミング WAV 3 句（`X-TTS-Segments: 3`・chunked・RIFF/WAVE・`0xFFFFFFFF`・PCM 789,120 バイト = 5.48 秒・非零サンプル確認）
- 試聴再生: `play outputs\test_hello.wav` で WASAPI（16bit ステレオ）再生を実測
- GUI（自動マウス操作）: Editor を 6 言語すべてで確認、French で全タブ（音声作成・声・モデル・辞書・クレジット・オプション設定）を確認、日本語 → 简体中文 の実切替と `config/settings.json` への保存を確認（全ボタン・全生成経路の GUI 操作は未実施）
- MCP サーバー（`irodori-rust.exe --mcp`・stdio JSON-RPC）: initialize/tools/list（25 ツール）、get_status/list_devices/list_models/list_voices、synthesize（PDD-4・4.28 秒 WAV 616,364 バイト）、design_voice（7.04 秒候補 1 件）、register_voice、create_script → synthesize_script（続き生成を含む 2 枚・失敗 0）→ export_bundle（WAV 685,484 バイト）→ delete_script/delete_voice、テスト生成物の後片付けまで確認
- MCP 改善後の再検証: エンジン・ストレージ層のエラーが英語（`Reference audio must be 1–120 seconds.`）で返ること、`IRODORI-TTS-V5:Q5_K`・`PDD_4` など大小混在 ID・別名の解決、拡張子なし `out` への `.wav` 自動付与、`synthesize_script` の一時 `generation` 上書き（保存台本の既定値を変更しない）を確認。`export_bundle` の `gap_seconds: 0.4` で 9 セリフ 3 話者の会話 WAV が 56.28 秒（8,104,364 バイト・53.08 秒＋8 × 0.4 秒）になることを実測

## 制限

- HTTP の `response_format` は `wav` / `pcm` のみ（flac/ogg/mp3 トランスコードなし）
- WebSocket ストリーミングなし（HTTP chunked のみ）
- 連続再生（プレイリスト自動再生）と「名前を付けて保存」ダイアログは未実装（自動書き出しとまとめ書き出しは利用可能）
- 旧ビルドで生成した結果（シグネチャなし）はまとめ音声の対象外です（再生成してください）
- CLI のヘルプ・CLI 固有メッセージは日本語のみです（GUI は 6 言語対応）
- 中国語 UI は Windows の CJK フォント（Microsoft YaHei / Microsoft JhengHei）に依存します。無い環境では Zen Maru Gothic にフォールバックし、一部の中国語文字が表示できない場合があります
- 組み込み MCP サーバーは stdio トランスポート（改行区切り JSON-RPC）のみで、ツール呼び出しは順次処理されます

## クレジット・ライセンス

- **本プロジェクト: MIT License**（[LICENSE](../LICENSE)）
- 推論エンジン: **nyosegawa / speech.cpp v0.19.0**（MIT・GGML / Vulkan / CPU）
- モデル: **Aratako / Irodori-TTS-v5-Small・v5-Small-MF**（MIT）、**DeNA / Irodori-TTS-v5-Small-PDD-4step・PDD-2step**（MIT）、GGUF 変換 **sakasegawa**（MIT）
- フォント: **Zen Maru Gothic**（SIL Open Font License 1.1）。中国語 UI とアイコンは Windows のシステムフォント（Microsoft YaHei / Microsoft JhengHei / Segoe UI Symbol）を実行時に使用（同梱なし）
- 音声変換: **FFmpeg**（LGPL ビルドをシステムから利用）

詳細は `licenses/THIRD-PARTY-NOTICES.md` を参照してください。

## 注意

- 本人の明示的な同意のない声の複製・なりすまし、人をだます音声や誤情報の拡散は禁止されています。
- 生成物の利用は適用される利用条件と法令に従い、利用者の責任で行ってください。
