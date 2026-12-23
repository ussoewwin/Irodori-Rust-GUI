# Irodori-Rust-GUI 使用解説書（日本語）

[English guide](USAGE.md) ｜ [README（日本語）](../ja/README.md) ｜ [README（English）](../README.md)

本書は Irodori-Rust-GUI v0.1.0 の全機能・設定・データ形式・HTTP API・CLI・トラブルシューティングをまとめた詳細マニュアルです。

---

## 1. はじめに

Irodori-Rust-GUI は、**Irodori-TTS v5** 系の音声合成モデルをローカルで使うための Windows 向けネイティブデスクトップアプリです。

- **UI**: Rust + egui（UI 言語 6 種: 日本語 / English / 简体中文 / 繁體中文 / Français / Español・Zen Maru Gothic 同梱）
- **推論エンジン**: speech.cpp v0.19.0（GGML / Vulkan / CPU、MIT License）
- **同梱物**: `runtime/speech/`（`speech.dll`・`speech.exe`・`ggml*.dll`）、フォント、各ライセンス
- **対応モデル**: 標準 v5（Q5_K / Q8_0・40ステップ）、公式高速 v5-MF（Q8_0・4ステップ）、DeNA 蒸留 PDD-4 / PDD-2（Q8_0・4 / 2ステップ）
- **動作環境**: Windows 10 / 11（64bit x64）、Vulkan 対応 GPU（NVIDIA / AMD / Intel）または CPU。GPU は自動選択（外付け GPU 優先）
- **ネットワーク**: モデルの初回ダウンロード時のみ必要。取得後はオフラインで動作
- **FFmpeg**: 話速変更（`atempo`）・高さ変更（`rubberband`）と WAV 以外の音声読み込みで使用。`PATH` 上の `ffmpeg.exe`、`runtime/ffmpeg/bin/ffmpeg.exe`、または環境変数 `IRODORI_FFMPEG` で指定したパスを探します（話速 1.0・高さ 1.0・WAV のみなら FFmpeg 不要）
- **MCP サーバー**: AI エージェント操作向けの組み込み stdio MCP サーバー（`--mcp`・25 ツール、13.3 参照）

### 1.1 最短の使い方

1. `irodori-rust.exe` をダブルクリックして起動します。
2. 左メニューの **モデル** を開き、使うモデルの「ダウンロード」を押します（最初は `標準 v5（標準・Q5_K・おすすめ）` が無難です）。
3. 左メニューの **声の登録・管理** で声を登録します（手元の音声からクローン、または「言葉から声を作る」でボイスデザイン）。
4. **音声作成** に戻り、セリフを入力し、話者を選び、「このセリフを生成」または「すべて生成」を押します。
5. 生成結果の「▶ 再生」で試聴し、**出力フォルダを開く** で書き出し先（既定 `outputs/exports/`）を確認します。

---

## 2. インストールと起動

### 2.1 同梱 exe を使う

リポジトリ直下の `irodori-rust.exe` をそのまま実行できます。`runtime/speech/` と `assets/fonts/` を同じフォルダ構成のまま置いてください（実行ファイルの親フォルダから最大 5 階層上の `runtime/speech/speech.dll` を探索します）。

```powershell
.\irodori-rust.exe          # GUI を起動
.\irodori-rust.exe devices  # 利用可能な実行機器を確認
```

### 2.2 ソースからビルドする

```powershell
git clone https://github.com/ussoewwin/Irodori-Rust-GUI.git
cd Irodori-Rust-GUI
cargo build --release
copy target\release\irodori-rust.exe .\irodori-rust.exe
```

- 要件: Rust 1.99 以上（`x86_64-pc-windows-msvc`）
- 初回ビルド時のみ crates.io から依存クレートを取得します
- `runtime/speech`・`assets/fonts` はリポジトリに同梱済みです
- `models/` は初回ダウンロード時に作成されます

### 2.3 起動直後の状態

初回起動時はモデルが未取得です。GUI では設定・台本・辞書の雛形が自動生成され、前回の台本（`config/settings.json` の `last_project`）があれば復元されます。

---

## 3. 画面構成

```text
┌──────────────────────────────────────────────────────────────────────┐
│ 上部バー: Irodori-Rust v0.1.0 | 実行機器 [自動（GPU優先）▼] | 待機中/進捗 │
├──────────────┬───────────────────────────────────────────────────────┤
│ 左メニュー    │ メイン画面（選択中のタブ）                              │
│  音声作成     │                                                       │
│  声の登録・管理│                                                       │
│  モデル       │                                                       │
│  読み辞書     │                                                       │
│  オプション設定│                                                       │
│  クレジット    │                                                       │
│  出力フォルダを開く│                                                   │
└──────────────┴───────────────────────────────────────────────────────┘
```

- **上部バー**: 実行機器の選択（`自動（GPU優先）` / `GPU` / `CPU` / 検出されたデバイス名）、処理中はスピナー・進捗バー・「停止」ボタンを表示。エラーは赤、完了メッセージは灰で表示されます。
- **左メニュー**: 各機能の切り替え、出力フォルダをエクスプローラーで開く、登録話者数・モデル数の表示。余白があるときは下部に角丸の兎ロゴを表示します。
- **言語**: オプション設定の先頭に UI 言語の選択欄（6 言語）。切り替えは即時反映され `config/settings.json` に保存されます。
- **実行機器の変更**は設定に保存され、次にモデルを読み込むタイミング（次回の生成やボイスデザイン）から反映されます。読み込み済みモデルを即座に切り替える場合は「オプション設定」の「モデルをメモリから解放」を使います。

---

## 4. モデル

### 4.1 対応モデル一覧

| モデル ID | 表示名 | ステップ | 容量目安 | 言葉からの声作成 | CFG | 軽量デコーダ | 用途 |
|---|---|---:|---:|---|---|---|---|
| `irodori-tts-v5:q5_k` | 標準 v5（標準・Q5_K・おすすめ） | 40 | 約 1.25 GB | 対応 | 対応 | 非対応 | 既定・軽さと精度のバランス |
| `irodori-tts-v5:q8_0` | 標準 v5（高音質・Q8_0） | 40 | 約 1.66 GB | 対応 | 対応 | 非対応 | 量子化劣化を抑えた標準版 |
| `irodori-tts-v5-mf:q8_0` | 公式高速 v5-MF（4ステップ・Q8_0） | 4 | 約 1.65 GB | **非対応** | 無効 | 非対応 | 参照音声専用・公式高速版 |
| `irodori-tts-v5-pdd4:q8_0` | 高速 PDD-4（4ステップ・Q8_0・DeNA蒸留） | 4 | 約 1.76 GB | 対応 | 無効 | 対応 | 高速・高精度 |
| `irodori-tts-v5-pdd2:q8_0` | 超高速 PDD-2（2ステップ・Q8_0・DeNA蒸留） | 2 | 約 1.76 GB | 対応 | 無効 | 対応 | CPU環境・短文量産向け |

- すべて MIT License のモデルです（詳細は `licenses/THIRD-PARTY-NOTICES.md`）。
- v5-MF / PDD-4 / PDD-2 は guidance が蒸留済みのため、CFG 関連の設定値は無視されます。
- v5-MF は参照音声からのみ声を作れます（言葉からのボイスデザイン不可）。

### 4.2 ダウンロードと削除（モデルタブ）

- 「更新」ボタンでカタログと取得状況を再取得します。
- 未取得のモデルは「ダウンロード」ボタンで取得します。
  - ダウンロードは Range 再開対応（`.partial` ファイルに保存）。途中で「停止」を押すと中断し、次回は続きから再開できます。
  - 完了時にファイルサイズと **SHA-256** を検証し、不一致ならファイルを破棄してエラーを表示します。
  - ダウンロードには Windows 標準の `curl.exe` を使用します（`C:\Windows\System32\curl.exe` 等）。
- 取得済みモデルは「削除」ボタンで削除できます（確認ダイアログなしで即削除されます）。
- モデルは `models/` 配下に保存されます。GUI から明示的にダウンロードするのが確実です（生成時に未取得の場合は自動ダウンロードも試みます）。
- モデルを切り替えると、次回の生成時に旧モデルをメモリから解放して新モデルを読み込みます。VRAM/RAM を空けたいときは「オプション設定」→「モデルをメモリから解放」を押します（次の生成時に自動で再読み込みされます）。

---

## 5. 声の登録・管理

「声の登録・管理」タブでは、参照音声（お手本）を持つ話者を登録・編集・試聴できます。登録した声は「音声作成」の話者一覧に表示されます。

### 5.1 登録済みの声の一覧

- 各話者は **アバター（36×36）・名前【モデル】・話し方・「▶ 試聴」・「削除」** で表示されます。
- 「▶ 試聴」で参照音声を再生します（Windows WASAPI・16bit ステレオ変換、失敗時は MCI フォールバック。同時に 1 音声のみ再生）。
- 「削除」で一覧（`voices/index.json`）から削除します。参照音声ファイルやアバター画像は `voices/<id>/` に残ります（確認ダイアログなし）。

### 5.2 選択中の声を編集

一覧で話者を選択すると編集欄が表示されます。

- **名前**: 1〜80 文字。
- **モデル**: 5 モデルから選択。話者のモデルが生成時の既定モデルになります。
- **話し方（Style Caption）**: 最大 2000 文字。セリフ側の Style Caption が空のときに使われます。
- **アイコン画像**: 「アイコンを選ぶ…」で PNG / JPEG（2MB 以内）を選択すると `voices/<id>/<uid>.png` として保存され、一覧と編集画面に表示されます。「アイコンを削除」で解除します。
- **変更を保存**: 名前・モデル・話し方を保存します（モデルまたは話し方が変わると参照音声のサンプル revision が更新されます）。
- **別の音声で置き換え**: 新しい音声（1〜120 秒）を正規化して参照音声を差し替えます。

### 5.3 手元の音声からクローン登録

「＋ 新しい声を登録する」の上部で **名前**・**モデル**・**話し方（任意）** を入力し、「手元の音声からクローン登録（1〜120秒）」を開いて音声ファイルを選び、「この音声で登録」を押します。

- 対応形式: WAV / MP3 / FLAC / OGG / M4A / AAC（WAV 以外は FFmpeg が必要）。
- WAV はモノラルに平均化して 24bit PCM WAV として保存、非 WAV は FFmpeg で 48kHz モノラル WAV に変換して保存します。
- 長さは **1〜120 秒** に制限されます（範囲外はエラー）。
- 保存先: `voices/<id>/<uid>.wav`（`voices/index.json` に登録）。

### 5.4 言葉から声を作る（ボイスデザイン）

「言葉から声を作る（ボイスデザイン）」を開き、以下を入力します。

1. 上部の **名前**（登録する話者名・必須）・**モデル**（v5-MF 以外）を入力。
2. **声の説明（Voice Caption）**: 例「落ち着いた低めの声の男性」。
3. **話し方（Style Caption・任意）**: 試作時の話し方。
4. **候補数**: 1〜8。
5. 「候補を生成」を押します。

生成には固定の試作文章（約 50 秒以内）が使われ、候補ごとに seed が `100000` ずつ進みます。生成された候補は「▶ 再生」で試聴でき、「この候補を声として登録」で参照音声として登録されます。

- 登録時の話し方は、上部の「話し方（Style Caption・任意）」の値が使われます（ボイスデザイン欄内の Style Caption は試作生成用です）。
- v5-MF ではボイスデザインできません（エラー表示）。
- モデルが未ダウンロードの場合は先に「モデル」タブで取得してください。
- 参照音声と Voice Caption は同時に指定できません（登録後の声は常に参照音声を持ちます）。

### 5.5 話者データの形式（`voices/index.json`）

配列で、各要素は概ね次の形です。

```json
{
  "id": "32桁の16進英数字",
  "revision": 1,
  "name": "話者名",
  "model": "irodori-tts-v5:q5_k",
  "style_caption": "落ち着いたナレーション",
  "caption": "落ち着いたナレーション",
  "sound_revision": 1,
  "audio": "voices/<id>/<uid>.wav",
  "avatar": "voices/<id>/<uid>.png"
}
```

---

## 6. 音声作成（エディタ）

### 6.1 台本とカード

- **台本名**: 台本の名前（自動保存に含まれます）。
- **保存**: 現在の内容を `projects/<台本ID>.json` に保存します（自動保存も行われます）。
- **新規台本**: 現在の台本を保存してから新しい台本（空のカード 1 枚）を作成します。元の台本は `projects/` に残ります。
- **↶ 元に戻す / ↷ やり直し**: 入力履歴（後述）を辿ります。
- **セリフ一覧**: カードをクリックすると選択。**＋ 追加**、**↑ 上へ / ↓ 下へ**、**複製**、**削除**、**長文を自動分割** が使えます。
- カードは 1 枚が 1 回の合成（1 セリフ）に対応します。

> 台本は変更のたびに自動保存され、次回起動時は `config/settings.json` の `last_project` の台本が復元されます。別の台本を開く一覧 UI は v0.1.0 にはありません（`projects/` に JSON が残ります）。

### 6.2 カードの入力項目

| 項目 | 説明 |
|---|---|
| 読み上げ文章（タグ可） | セリフ本文。`[calm, measured narration]` などのタグや `<soft>…</soft>` などの制御タグを書けます |
| 話者 | 登録済みの話者を選択。未選択・未登録の場合は警告が出て生成できません |
| 話し方（Style Caption） | カード固有の Style Caption。空なら話者の Style Caption を使用 |
| 前のセリフの続きとして生成 | 2 枚目以降で有効。前のカードの生成音声と文章を条件に、続きを生成します（前のセリフの生成が先に必要） |
| 話速 | 0.75〜1.50 倍。FFmpeg の `atempo` でピッチを保ったまま速度変更（1.0 なら不要） |
| 終了無音 | 0〜10 秒。生成音声の末尾に無音を追加 |

- 読み辞書が有効で置換が行われた場合、「読み辞書適用後: …」と推定長・タグ除外文字数を表示します。
- 生成結果がある場合は **状態**・seed・出力パス・**▶ 再生**・書き出しパスを表示します。

### 6.3 長文の自動分割

「長文を自動分割」を押すと、現在のカードの文章を読み上げ時間の推定値（目安 50 秒・タグ除外 360 文字）に基づいて複数のカードに分割します。

- 分割位置は句読点（`。！？!?` → `、，,;；` → 空白）を優先し、タグ表記の途中では分割しません。
- `<soft>` などのスコープタグが分割をまたぐ場合は、各カードの先頭・末尾でタグを開き直し・閉じ直して整合を保ちます。
- 分割後のカードは話者・Style Caption・話速・終了無音を引き継ぎます（続き生成フラグは先頭カードのみ引き継ぎ）。
- 1 枚に収まる場合は分割されません。失敗時はエラーを表示します。

### 6.4 生成設定（全カード共通）

「生成設定（全カード共通）」を展開すると設定できます。数値は `config/settings.json` ではなく台本 JSON の `generation` に保存されます。

| 設定 | 既定値 | 範囲 | 説明 |
|---|---:|---|---|
| `duration_scale` | 1.0 | 0.5〜1.5 | 長さの予測スケール |
| 計算回数 `steps` | 未指定（モデル既定） | 1〜120 | チェックで有効化。モデル既定は標準 40 / MF・PDD-4 は 4 / PDD-2 は 2 |
| シード `seed` | 未指定（ランダム） | 0〜9007199254740991 | チェックで有効化。同じ条件・seed で再現可能 |
| 長さ秒 `seconds` | 未指定 | 0.5〜60 | 固定長（秒）。チェックで有効化 |
| `cfg_scale_text` | 3.0 | 0〜10 | テキスト guidance 強度（標準 v5 のみ有効） |
| `cfg_scale_speaker` | 5.0 | 0〜10 | 話者 guidance 強度（標準 v5 のみ） |
| `cfg_scale_voice` | 3.0 | 0〜10 | Voice caption guidance 強度（標準 v5 のみ） |
| `cfg_scale_style` | 5.0 | 0〜10 | Style caption guidance 強度（標準 v5 のみ） |
| `cfg_scale_tag` | 5.0 | 0〜10 | タグ guidance 強度（標準 v5 のみ） |
| `cfg_guidance_mode` | `independent` | `independent` / `alternating` | CFG の実行方式 |
| `cfg_min_t` / `cfg_max_t` | 0.5 / 1.0 | 0〜1 | text/speaker の guidance 区間（`min_t <= max_t`） |
| `cfg_min_t_voice` | 0.7 | 0〜1 | Voice caption の guidance 開始 t |
| `cfg_min_t_style` | 0.7 | 0〜1 | Style caption の guidance 開始 t |
| `cfg_min_t_tag` | 0.7 | 0〜1 | タグの guidance 開始 t |
| `sway_coeff` | -1.0 | -1〜1.5 | Euler スケジュールの sway 係数 |
| `speaker_kv_scale` | 未指定 | 0.01〜10 | 話者 KV のスケール（任意） |
| `truncation_factor` | 未指定 | 0.01〜10 | サンプリング打ち切り係数（任意） |
| `rescale_k` / `rescale_sigma` | 未指定 | 0.01〜100 | temporal score rescale（両方同時に指定） |

- CFG 系は **標準 v5（`irodori-tts-v5:*`）でのみ有効**です。v5-MF / PDD では無視されます。
- `rescale_k` と `rescale_sigma` は片方だけ指定するとエラーになります。
- 不正な値は生成開始時にエラー表示されます。

### 6.5 生成の実行

- **このセリフを生成**: 選択中のカードだけを生成します。
- **すべて生成**: 文章が空でないカードを先頭から順に生成します（既存の結果があっても再生成します）。
- 生成はバックグラウンドで実行され、上部バーに進捗と「停止」ボタンが表示されます。「停止」は現在の合成/ダウンロードのキャンセルを要求します。
- 生成物は `outputs/internal/<run_id>/01.wav`（24bit PCM WAV・48kHz モノラル、実際のサンプルレートはモデル依存）として保存され、話速・終了無音の処理結果がカードの結果パスになります。
- 「すべて生成」で続き生成をオンにしたカードは、直前のカードの生音声を自動的に使って続きを生成します（前のカードが同一ジョブ内で生成された場合も対応）。
- 単独で続き生成カードを生成する場合は、前のカードの生成が完了している必要があります。
- 文章がモデルのトークン上限を超える場合や、生成が長さ上限で途切れた場合はエラーになります（カードを分割してください）。

### 6.6 元に戻す／やり直し

- 入力スナップショット（台本内の全カードの入力・生成設定・辞書フラグ）を最大 **100 段**保持します。
- カードの生成結果・状態・エラーはカード ID ごとに復元されます（結果を失わずに入力だけを戻せます）。
- 対象: テキスト、話者、Style Caption、続き生成、話速、終了無音、カードの追加/削除/移動/複製/分割、生成設定の変更。
- 連続した入力（700ms 以内）は 1 回の変更としてまとめられます。
- ツールバーの **↶ 元に戻す** / **↷ やり直し**、またはテキスト入力欄にフォーカスがない状態で `Ctrl+Z` / `Ctrl+Y`（`Ctrl+Shift+Z`）。
- 新しい台本を作ると履歴はクリアされます。入力済みデータの読み込みは履歴に積まれ、Undo で元に戻せます。

### 6.7 音声効果（音量・高さ・抑揚・ポーズ・感情）

A.I.VOICE Editor と同様の調整項目を、エディタのスクロール領域の先頭にある「音声効果（音量・高さ・抑揚・ポーズ・感情）」パネル（既定で開いた折りたたみ）にカード単位で実装しています。スクロールすると他のカード項目と一緒に動きます。操作部は **縦スライダーの横並び**（上にラベル・中央に縦スライダー・下に数値ボックス）で、音量／高さ／抑揚・短／長ポーズ・喜び／怒り／悲しみの 3 グループに配置されています。「初期値に戻す」（スライダー下のボタン）で全項目を既定値に戻せます。

| 項目 | 既定値 | 範囲 | 実装内容 |
|---|---:|---|---|
| 音量 | 1.00 倍 | 0.00〜2.00 | 波形ゲイン（クリップあり）。1.0 は無効 |
| 高さ | 1.00 倍 | 0.50〜2.00 | FFmpeg `rubberband=pitch=<値>:formant=preserved` によるピッチ変換（長さ・フォルマント保持）。FFmpeg 必須 |
| 抑揚 | 1.00 倍 | 0.00〜2.00 | ①Style Caption に抑揚指示文を追加（1.0 以外）②短時間音量エンベロープのダイナミクスを拡張（>1）/ 平坦化（<1）。1.0 は無効 |
| 短ポーズ | 150 ms | 0〜500 | 280ms 未満の内部無音区間の長さを指定値に変更（0 で除去） |
| 長ポーズ | 370 ms | 80〜2000 | 280ms 以上の内部無音区間の長さを指定値に変更 |
| 喜び | 0.00 | 0.00〜1.00 | Style Caption に喜びの強度指示を追加 |
| 怒り | 0.00 | 0.00〜1.00 | Style Caption に怒りの強度指示を追加 |
| 悲しみ | 0.00 | 0.00〜1.00 | Style Caption に悲しみの強度指示を追加 |

- 短ポーズ・長ポーズは、両方が初期値（150 / 370 ms）のときは音声を処理せず、モデルが生成した自然な間を維持します。変更した場合のみ、先頭・末尾以外の無音区間（閾値: ピークの 1% または 0.0005）を 40ms 以上検出し、280ms 未満を「短」、以上を「長」として区間長を置き換えます（無音は 0 で埋めます）。
- 高さ・音量・抑揚・ポーズの音声処理は、生音声に対して「ポーズ→抑揚ダイナミクス→音量→高さ（rubberband）→話速（atempo）→終了無音」の順で適用されます。未変更の項目は処理されません。
- 喜び/怒り/悲しみ/抑揚の指示文は、そのカードの Style Caption（空なら話者の Style Caption）に「。」区切りで追記してモデルへ渡します（保存される Style Caption 自体は変更しません）。`instructions` を受け付けるモデル（標準 v5・PDD など）で有効で、未対応のモデルでは無視されます。
- これらはカードの入力の一部として台本 JSON・入力データ JSON（`effects`）・Undo/Redo・生成シグネチャに含まれます。音声効果を変更すると以前の生成結果はシグネチャ不一致になるため、まとめ音声の対象外（再生成が必要）になります。

---

## 7. 読み辞書

「読み辞書」タブでは、ローカルな表記 → 読み方の置換を登録できます。

- **登録 / 更新**: 「表記」（100 文字以内）と「読み方」（200 文字以内）を入力して押します。1 行で入力してください。同じ表記は上書きされます。
- **削除**: 一覧の「削除」を押します。
- 保存先: `config/reading_dictionary.json`（JSON オブジェクト: `{"表記": "読み方", ...}`）。

### 適用ルール

- 読み辞書は **タグ表記の外側にある本文** に適用されます。言い換えると、`[calm]` や `<soft>` / `</soft>` といったタグの字句自体は壊しませんが、`<soft>…</soft>` で囲まれた **内側の読み上げ本文は置換対象** です。
- 長い表記から優先して一致します（最長一致）。
- 元のカードの文章は変更されません（生成時にのみ適用されます）。
- 生成・「すべて生成」・長文自動分割・生成シグネチャ検証のすべてで同じ適用結果が使われます。
- 辞書の有効/無効は台本 JSON の `dictionary_enabled`（既定 `true`）で保持されます。入力済みデータ読み込み時はその値が採用されます。

---

## 8. 入力データの保存・呼び出し

台本の **入力内容だけ** を JSON として保存・読み込みできます（生成結果や音声パスは含みません）。

### 8.1 保存

エディタ上部の **入力データを保存…** を押し、保存先を選びます（既定ファイル名 `入力データ_YYYYMMDD.json`）。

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
      "voice_id": "話者ID",
      "voice_name": "話者名",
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

### 8.2 読み込み

エディタ上部の **入力データを読み込む…** から JSON を選びます（生成中は実行不可）。

- 形式・バージョン（`irodori-input` / `1`）・カード数（1〜1000）・各値の範囲を厳格に検証します。不正なファイルはエラーになり、現在の台本は変更されません。
- カードの `voice_id` が現在登録されている話者に存在しない場合、そのカードは話者未選択になり、「未登録の話者『voice_name』」と表示されます（`missing_voice_name` に保持）。読み込み後に話者を選び直してください。
- 読み込みは現在のカードを置き換え、生成結果はクリアされます（Undo で読み込み前の状態に戻れます）。
- ファイルサイズ上限は 8MB です。

---

## 9. まとめ音声（WAV / ZIP）

エディタ上部の **まとめWAV保存…** / **まとめZIP保存…** は、生成済みのセリフをまとめて保存します。

### 9.1 保存できる条件

文章が空でないすべてのカードについて、以下を満たす必要があります。

1. 話者が選択されている
2. 生成結果があり、出力 WAV ファイルが存在する
3. 状態が「失敗」「待機中」「生成中」ではない
4. 現在の入力（文章・話者・Style Caption・続き生成・話速・終了無音・生成設定・辞書適用後の文章など）の **シグネチャ** が生成時のシグネチャと一致する

条件を満たさないカードがある場合は「セリフ N に、現在の入力内容に対応する音声がありません。…」とエラーになり、保存されません（未生成・入力変更後は再生成が必要です。旧バージョンで生成したシグネチャなしの結果も対象外です）。

### 9.2 WAV まとめ保存

- 保存ダイアログで保存先を指定します（既定名 `まとめ音声.wav`、拡張子省略時は `.wav` を付加）。
- 各カードの WAV をモノラル f32 として読み込み、順番に連結します。サンプルレートが異なる場合は先頭カードのレートに線形リサンプリングします。
- 出力は 24bit PCM WAV（モノラル）。非常に長い音声はエラーで拒否されます。
- `.txt` 書き出し設定は WAV まとめには適用されません（ZIP のみ）。
- オプション設定の「まとめWAVのセリフ間の無音」（`bundle_gap_seconds`・既定 0.00 秒）が 0 より大きい場合は、各セリフの間にその秒数の無音を挿入して結合します（0.0 秒のときは従来どおり各カードの終了無音のみで結合）。

### 9.3 ZIP まとめ保存

- 保存ダイアログで保存先を指定します（既定名 `まとめ音声.zip`）。
- ZIP は無圧縮（Stored）で、各カードの WAV をファイル名パターンに従って格納します。
- オプション設定の「テキスト保存」が ON の場合、各 WAV と同名の `.txt`（UTF-8 BOM 付き・カードの元文章）も格納します。
- ファイル名は後述のパターン（`$連番$` / `$話者名$` / `$テキスト$` / `$日付$`）で生成し、重複する場合は `_001`、`_002`… を付けます。

---

## 10. 書き出しとファイル名

- **自動書き出し**: オプション設定の「自動書き出し」が ON（既定）の場合、生成完了ごとに `outputs/exports/`（カスタム保存先を設定した場合はそのフォルダ）へ WAV をコピーします。
- **ファイル名パターン**（既定 `$連番$_$話者名$_$日付$`）:
  - `$連番$`: セリフ番号（3 桁ゼロ埋め、001 から）
  - `$話者名$`: 話者名
  - `$テキスト$`: タグを除いた文章の先頭 40 文字
  - `$日付$`: 日付（YYYYMMDD）
- 使用できない文字（`< > : " / \ | ? *` と制御文字）は `_` に置換され、末尾のドット・空白は除去されます。Windows 予約名（CON/PRN/AUX/NUL/COM1..9/LPT1..9）には先頭に `_` を付けます。
- 同名ファイルが存在する場合は `_001`、`_002`… と連番を付けます。同名の `.txt` が存在するベース名はスキップされます。
- 「テキスト保存」が ON の場合、WAV と同じベース名の `.txt`（UTF-8 BOM 付きで元の文章）を書き出します。TXT が同名で内容が異なる場合は「生成完了・書き出し失敗」としてエラーがカードに表示されます。

---

## 11. オプション設定

| 設定 | 既定 | 説明 |
|---|---|---|
| 言語 (Language) | 日本語 | 日本語 / English / 简体中文 / 繁體中文 / Français / Español。即時反映され `config/settings.json` に保存 |
| 実行機器 | `auto`（自動・GPU優先） | `自動（GPU優先）` / `GPU` / `CPU` / 検出されたデバイス名。`auto`・`gpu` はメモリ容量最大の外付け GPU を優先し、次に内蔵 GPU、なければ CPU |
| 軽量デコーダ（PDD向け） | 標準（原版デコーダ） | `標準（原版デコーダ）` / `高速（バランス）`（`w768-48k`） / `最速（超軽量）`（`w384-48k`）。軽量デコーダに対応するモデル（PDD 系）でのみ有効 |
| 画面の配色 | `light` | `light` / `dark` / `system`。即時反映 |
| UIの表示倍率 | 125% | 100% / 110% / 125% / 150%。即時反映。文字・アイコン・余白の大きさが変わり、小さい画面やはみ出し時は下げられます |
| 自動書き出し | ON | 生成後に出力フォルダへ自動コピー |
| カスタム保存先 | OFF | ON で「フォルダを選ぶ…」から絶対パスを設定。WAV 書き出し先を変更 |
| ファイル名パターン | `$連番$_$話者名$_$日付$` | カスタムパターンを ON にすると編集可能 |
| テキスト保存 | OFF | 書き出し・ZIP に同名 `.txt` を追加 |
| まとめWAVのセリフ間の無音 | 0.00 秒 | 0.00〜5.00 秒。GUI のまとめ WAV 保存で各セリフ間に挿入する無音の秒数。MCP `export_bundle` の `gap_seconds` 省略時の既定値にも使われます（ZIP には適用されません） |
| ローカル HTTP API 自動開始 | OFF | GUI 起動時に `127.0.0.1` で API サーバーを自動開始 |
| ポート | 9880 | 1024〜65535。変更後はサーバーを停止→開始（または再起動） |

- **設定を保存**: `config/settings.json` に保存します（変更は自動保存もされます）。
- **モデルをメモリから解放**: 読み込み済みモデルを解放します（生成中は実行不可）。次回の生成時に自動で再読み込みされます。
- **ローカル HTTP API**: 「API サーバーを開始」「API サーバーを停止」ボタンと稼働状況を表示します。
- 実行機器・軽量デコーダは次回のモデル読み込みから反映されます。画面の配色は即時反映されます。
- UI 言語は即時反映され、保存されます。中国語表示では Windows の CJK フォント（Microsoft YaHei / Microsoft JhengHei）とアイコン用に Segoe UI Symbol を利用します（環境にない場合は Zen Maru Gothic にフォールバック）。

---

## 12. ローカル HTTP API

GUI の「オプション設定」→「ローカル HTTP API」から開始/停止できます。または CLI で起動します。

```powershell
.\irodori-rust.exe serve --host 127.0.0.1 --port 9880
```

- **ローカル接続専用**: バインド先は `127.0.0.1` / `localhost` / `::1` のみ許可されます。GUI からの開始は常に `127.0.0.1` です。
- `Ctrl+C` または GUI の「API サーバーを停止」で停止します。
- リクエストは GUI の生成とエンジン（モデル）を共有し、直列に処理されます。混雑時は待機します。
- API 経由の生成は台本・自動書き出し・読み辞書適用を行わず、音声バイト列を直接返します（モデルが未取得の場合は自動ダウンロードを試みます）。

### 12.1 エンドポイント一覧

| メソッド | パス | 内容 |
|---|---|---|
| GET | `/` | エンドポイント概要（プレーンテキスト） |
| GET | `/healthz` / `/health` | ヘルス JSON |
| GET | `/devices` | 実行機器一覧 |
| GET | `/v1/models` | 5 モデルの一覧・取得状況 |
| GET | `/v1/voices` | 登録話者一覧 |
| POST | `/v1/irodori/synthesize` | ネイティブ JSON リクエスト |
| POST | `/v1/audio/speech` | OpenAI 互換 JSON（`input`・`instructions`・`speed` など） |
| POST | `/` | 合成（`/v1/irodori/synthesize` と同じパーサ） |

### 12.2 GET レスポンス例

`GET /healthz`

```json
{
  "status": "healthy",
  "version": "0.1.0",
  "speech_cpp": "0.19.0",
  "models": "standard v5 / v5-MF / PDD-4 / PDD-2"
}
```

`GET /devices` は `{"devices":[{"name":"Vulkan1","kind":"gpu","description":"NVIDIA GeForce RTX 5060 Ti","total_bytes":...,"free_bytes":...}, ...]}` を返します。

`GET /v1/models` は `{"object":"list","data":[...]}` で、各要素は `id`・`object`・`owned_by`・`name`・`steps`・`quant`・`size_bytes`・`fetched`・`supports_voice_design`・`supports_cfg` を持ちます。

`GET /v1/voices` は `{"object":"list","data":[{"id","name","model","style_caption","audio"}, ...]}` を返します。

### 12.3 POST リクエスト（JSON）

- ボディは JSON オブジェクト、最大 1 MiB。`text` / `input` は 1〜4096 文字。
- `/v1/audio/speech` では `input` を `text` の別名、`instructions` を `style_caption` の別名として受理します。
- `irodori` オブジェクト内のフィールドは、トップレベルに無い場合のフォールバックとして読まれます（`response_format`・`stream`・`stream_format` はトップレベルのみ）。
- 不明なフィールドは無視されます。

| フィールド | 既定 | 説明 |
|---|---|---|
| `text` / `input` | 必須 | 読み上げ文章（1〜4096 文字） |
| `model` | `irodori-tts-v5:q5_k` | モデル ID（大小無視・MCP と共通の別名解決）。別名: `irodori-tts-v5-small` / `irodori-tts-v5` / `v5` / `default` / `irodori` / `q5_k` / `q5` → Q5_K、`v5-mf` / `mf` / `irodori-tts-v5-small-mf` → MF、`pdd-4` / `pdd4` / `irodori-tts-v5-small-pdd-4step` → PDD-4、`pdd-2` / `pdd2` / `irodori-tts-v5-small-pdd-2step` → PDD-2 |
| `voice` / `voice_id` / `speaker` | なし | 登録話者の ID または名前（完全一致）。一致すると参照音声を使い、モデル未指定ならその話者のモデル、Style Caption 未指定ならその話者の話し方を使用。`none` / `default` と OpenAI の標準名（`alloy` 等）は参照なし扱い。未知の名前は 400 エラー |
| `reference_audio` / `ref_wav` | なし | 参照 WAV のパス（文字列、または長さ 0/1 の配列）。プロジェクトルート相対または絶対。存在しないと 400 |
| `voice_caption` | なし | 言葉からの声作成。参照音声とは併用不可（400）。v5-MF では不可（400） |
| `style_caption` / `instructions` | なし | 話し方（Style Caption） |
| `continuation_wav` + `original_text` | なし | 続き生成。両方必要で、`original_text` が空だと 400 |
| `seed` | なし | 0〜9007199254740991 |
| `steps` / `num_steps` | モデル既定 | 1〜120 |
| `seconds` | なし | 0.5〜60 |
| `duration_scale` | 1.0 | 0.5〜1.5 |
| `cfg_scale_text` / `cfg_scale_speaker` / `cfg_scale_voice` / `cfg_scale_style` / `cfg_scale_tag` | 3 / 5 / 3 / 5 / 5 | 0〜10（標準 v5 のみ有効） |
| `cfg_guidance_mode` | `independent` | `independent` / `alternating` |
| `cfg_min_t` / `cfg_max_t` | 0.5 / 1.0 | 0〜1（`min_t <= max_t`） |
| `cfg_min_t_voice` / `cfg_min_t_style` / `cfg_min_t_tag` | 0.7 | 0〜1 |
| `sway_coeff` | -1.0 | -1〜1.5 |
| `speaker_kv_scale` | なし | 0.01〜10 |
| `truncation_factor` | なし | 0.01〜10 |
| `rescale_k` / `rescale_sigma` | なし | 0.01〜100・両方同時に指定 |
| `codec_decoder` | 設定値 | `original` / `w768-48k` / `w384-48k` |
| `device` | 設定値 | `auto` / `gpu` / `cpu` / デバイス名 |
| `speed` | 1.0 | 0.75〜1.5。FFmpeg が必要。**`stream=true` では 1.0 以外不可（400）** |
| `response_format` | `wav` | `wav`（48kHz・24bit モノラル WAV）または `pcm`（24bit little-endian モノラル・ヘッダなし） |
| `stream`（別名 `stream_mode` / `streaming_mode`） | false | true で句単位ストリーミング |
| `stream_format` | なし | `framed` で各チャンク先頭に 4 バイト big-endian 長を付与 |

### 12.4 非ストリーミングレスポンス

- 成功時: HTTP 200、`Content-Type: audio/wav` または `audio/pcm`、`X-Sample-Rate: 48000`（実際のサンプルレート）、`X-TTS-Seed: <使用seed>`、`Cache-Control: no-store`。
- エラー時: JSON `{"error": "..."}`。ステータスは 400（入力エラー）・413（ボディ過大）・404（不明パス）・500（合成失敗など）。

### 12.5 ストリーミング

`"stream": true` で、文章を句に分割し、1 句ずつ合成して逐次返します。

- 句分割: `。！？!?；;\n` の直後（連続する句読点と閉じ引用符 `」』”"` を含む）、`、，,` の直後（先頭から 6 文字以上の場合。次が数字の場合は除く）、1 句最大 40 文字（40 文字で区切る場合は空白位置を優先）。英数字を含まない句は除外。最大 **128 句**。
- 複数句の場合、`seconds` または `continuation_wav` は使用できません（400）。
- レスポンス: `HTTP/1.1 200 OK`、`Content-Type` は通常 `audio/wav`（`framed` 時は `application/octet-stream`、`pcm` 時は `audio/pcm`）、`X-Sample-Rate`、`X-TTS-Segments`（句数）、`X-TTS-Seed`、`Transfer-Encoding: chunked`。
- `wav`（`framed` でない）:
  - 1 句目: 44 バイトの RIFF ヘッダ + PCM24 データ。複数句の場合は RIFF サイズ（bytes 4..8）と data サイズ（bytes 40..44）を `0xFFFFFFFF` にします。
  - 2 句目以降: 44 バイトヘッダを除いた raw PCM24 フレームのみ。
- `pcm`: 各チャンクはヘッダなしの PCM24 フレーム。
- `stream_format: "framed"`: 各チャンクの先頭に 4 バイト big-endian のチャンク長を付けます（`wav` の場合は各チャンクに完全な WAV ヘッダを含む）。
- 初句の合成に失敗した場合はヘッダ送信前に JSON エラーを返します。2 句目以降の失敗はストリームをそこで終了します。

### 12.6 使用例

```powershell
# ネイティブ API（参照音声・WAV）
curl.exe -sS -X POST http://127.0.0.1:9880/v1/irodori/synthesize `
  -H "Content-Type: application/json" `
  -d '{"text":"[calm, measured narration]こんにちは。今日はいい天気ですね。","model":"irodori-tts-v5-pdd4:q8_0","reference_audio":"outputs/test_hello.wav","seed":42}' `
  -o out.wav

# 登録話者を名前で指定（OpenAI 互換）
curl.exe -sS -X POST http://127.0.0.1:9880/v1/audio/speech `
  -H "Content-Type: application/json" `
  -d '{"model":"irodori-tts-v5:q5_k","input":"おはようございます。","voice":"落ち着いた男性","instructions":"明るく","response_format":"wav"}' `
  -o speech.wav
```

---

## 13. CLI リファレンス

```text
irodori-rust                        GUI を起動（引数なし）
irodori-rust help | --help | -h     ヘルプ
irodori-rust version | --version    バージョン表示
irodori-rust devices                利用可能な実行機器を表示
irodori-rust models                 モデル一覧と取得状況を表示
irodori-rust pull <model_id>        モデルをダウンロード（進捗・SHA-256 検証）
irodori-rust synth ...              1 回の音声合成（WAV を保存）
irodori-rust serve [--host 127.0.0.1] [--port 9880]  ローカル HTTP API を起動
irodori-rust --mcp                  組み込み MCP サーバー（stdio）を起動
irodori-rust play <wav>             WASAPI/MCI で試聴再生（最長 10 秒待って停止）
```

### 13.1 `synth` のオプション

| オプション | 既定 | 説明 |
|---|---|---|
| `--text <text>` | 必須 | 読み上げ文章 |
| `--model <id>` | `irodori-tts-v5:q5_k` | モデル ID（`--voice-id` 指定時は話者のモデルが優先） |
| `--out <path>` | `output.wav` | 出力 WAV パス |
| `--device <name>` | `auto` | `auto` / `gpu` / `cpu` / デバイス名 |
| `--seed <n>` | なし | シード |
| `--steps <n>` | モデル既定 | ステップ数 |
| `--seconds <f>` | なし | 固定長（秒） |
| `--duration-scale <f>` | 1.0 | 長さスケール |
| `--style-caption <text>` | なし | 話し方（Style Caption） |
| `--voice-caption <text>` | なし | 言葉からの声作成（参照音声とは併用不可・v5-MF 不可） |
| `--ref-wav <path>` | なし | 参照音声 WAV（ボイスクローン） |
| `--voice-id <id>` | なし | 登録話者 ID。モデル・参照音声・話し方（`--style-caption` 未指定時）を流用 |
| `--continuation-wav <path>` | なし | 続き生成の先行音声 |
| `--original-text <text>` | なし | 続き生成の先行文章（`--continuation-wav` と併用） |
| `--volume <f>` | 1.0 | 音量（0.0〜2.0） |
| `--pitch <f>` | 1.0 | 高さ（0.5〜2.0・FFmpeg rubberband） |
| `--intonation <f>` | 1.0 | 抑揚（0.0〜2.0） |
| `--short-pause <ms>` | 150 | 短ポーズ（0〜500 ms） |
| `--long-pause <ms>` | 370 | 長ポーズ（80〜2000 ms） |
| `--joy <f>` | 0.0 | 喜び（0.0〜1.0） |
| `--anger <f>` | 0.0 | 怒り（0.0〜1.0） |
| `--sadness <f>` | 0.0 | 悲しみ（0.0〜1.0） |

- 出力は 24bit PCM モノラル WAV（サンプルレートはモデル依存、通常 48000 Hz）。
- 成功時に `Saved: <path> (seed=..., device=..., sample_rate=... Hz)` を表示します。
- CLI の `synth` は読み辞書・話速・終了無音・自動書き出し・まとめ書き出しを行いません（音声効果 `--volume`〜`--sadness` は適用されます）。
- 軽量デコーダは `config/settings.json` の `codec_decoder` を読みます。
- モデル未取得の場合、自動ダウンロードを試みます（進捗は表示されません。事前に `pull` するのが確実です）。

### 13.2 使用例

```powershell
.\irodori-rust.exe devices
.\irodori-rust.exe models
.\irodori-rust.exe pull irodori-tts-v5:q5_k
.\irodori-rust.exe synth --model irodori-tts-v5:q5_k `
  --text "[calm, measured narration]こんにちは。今日はいい天気ですね。" `
  --seed 42 --out outputs/hello.wav
.\irodori-rust.exe play outputs\hello.wav
```

### 13.3 MCP サーバー

`irodori-rust.exe` には、AI エージェントがこのアプリをプログラムから操作・確認するための **Model Context Protocol (MCP)** サーバーが組み込まれています（実装: `src/mcp.rs`）。ツールを公開する **25 個のツール**を持ち、モデル管理、声の登録・編集・削除、ボイスデザイン、音声合成（1 行単位・台本全体）、まとめ音声（WAV / ZIP）書き出し、読み辞書、オプション設定をカバーします。

#### 1. アーキテクチャと基本動作

- **トランスポート**: 標準入出力（stdio）のみ。**改行区切りの JSON-RPC 2.0（1 行に 1 つの JSON）**で通信します。`Content-Length` ヘッダ付きの MCP stdio フレーミングとは異なるため、対応するクライアント設定のもとで起動して使います。stdout には JSON-RPC の応答メッセージだけが書き出され、ログ等を stdout に混入させません（起動時の異常メッセージは stderr へ出力）。
- **独立プロセス**: `--mcp` で起動すると GUI を開かず、GUI 用のウィンドウ処理を行わない専用プロセスとして動作します（`speech.dll` 自体は `list_devices`・`get_status`・合成系ツールの実行時にロードされます）。GUI と MCP を同時に起動しても別プロセスとして共存できます。
- **ワークスペースの共有**: 設定（`config/settings.json`・`config/reading_dictionary.json`）、声（`voices/index.json` と `voices/<id>/`）、台本（`projects/<id>.json`）、モデル（`models/`）、書き出し先（`outputs/`）を **GUI・HTTP API と同じファイル群で共有**します。
- **エンジンの遅延初期化**: `speech.dll` とモデルは必要になったツール（`get_status`・`list_devices`・合成系）が呼ばれた時に初めてロードします。合成後はモデルをメモリに保持し続けるので、連続する合成は 2 回目以降モデルの再読み込みなしで行われます（別モデルに切り替えると前のモデルを解放して新しいモデルを読み込みます）。
- **ツール呼び出しは直列**: 1 つの MCP プロセスは届いた行を順番に処理します。合成やモデルダウンロードのような時間のかかるツールの実行中は、次のリクエストの応答は返りません（複数のリクエストを並行処理する方式ではありません）。
- **言語**: MCP モードではエラー・メッセージ系の文言（スキーマ検証・エンジン・音声処理・ストレージ層のメッセージ・新規台本の既定名など `t()` を通る文字列）を**英語固定**にしています（`config/settings.json` の `language` には影響されず、GUI の表示言語も変更しません）。例外は「保存データ用の日本語固定リテラル」と「モデルカタログの日本語文言」で、詳しくは **5.7（言語の内訳）** に記載します。

#### 2. 起動・終了・環境変数

**起動方法**

次のいずれかで MCP モードになります（通常はクライアントの設定から `args: ["--mcp"]` を指定します）。

- 引数のどこかに `--mcp` が含まれる場合（`args.iter().any(|a| a == "--mcp")` で判定するため、`irodori-rust.exe devices --mcp` のように他の引数と一緒に置いても MCP モードになります）
- 第 1 引数が `mcp` の場合（`irodori-rust.exe mcp`）

**環境変数**

| 環境変数 | 用途 | 未設定時の既定 |
|---|---|---|
| `IRODORI_ROOT` | ワークスペースのルート（`config/`・`voices/`・`projects/`・`models/`・`outputs/` の親）を指定 | exe の場所・カレントディレクトリから上位 5 階層まで `runtime/speech/speech.dll` を探し、見つからなければ exe のあるフォルダ |
| `IRODORI_SPEECH_DIR` | `speech.dll` / `speech.exe` のあるフォルダを指定 | `<ルート>/runtime/speech` |

- モデルの保存先は `<ルート>/models/` です（`speech.exe` のカタログ取得時に環境変数 `SPEECH_MODEL_DIR` へ `<ルート>/models` を渡して解決します）。ダウンロードの実体は `curl.exe` で行います（`C:\Windows\System32\curl.exe` → `C:\Program Files\Git\mingw64\bin\curl.exe` の順に存在確認し、なければ `PATH` 上の `curl.exe` を使います）。
- 起動前に必ずワークスペースの必要フォルダ（`config`・`voices`・`projects`・`models`・`temp`・`outputs`・`cache` 等）を作成します。ここで失敗すると MCP ループに入る前にエラーを stderr（`エラー: ...`）へ出力して終了コード `1` で終了します。

**終了方法**

- クライアントが**標準入力を閉じる（EOF）**と、行の読み取りループを抜けて正常終了します（終了コード `0`）。
- 空行は読み飛ばされます。JSON として解析できない行が来てもサーバーは終了せず、次の行の処理を続けます。

#### 3. MCP クライアントへの登録

多くの MCP クライアント（Claude Desktop・Claude Code・Cursor 等）と共通の `mcpServers` 形式で登録します。`command` には**ビルドまたは clone した場所の `irodori-rust.exe` の絶対パス**を指定してください（`runtime/speech/` が一緒にあるフォルダの exe）。

```json
{
  "mcpServers": {
    "irodori-rust": {
      "command": "<Irodori-Rust-GUI フォルダのパス>\\irodori-rust.exe",
      "args": ["--mcp"]
    }
  }
}
```

別のフォルダのワークスペースで動かしたい場合は `env` で `IRODORI_ROOT` を指定します（省略すると exe から見つけたワークスペースを使います）。

```json
{
  "mcpServers": {
    "irodori-rust": {
      "command": "<Irodori-Rust-GUI フォルダのパス>\\irodori-rust.exe",
      "args": ["--mcp"],
      "env": {
        "IRODORI_ROOT": "<ワークスペースの絶対パス>"
      }
    }
  }
}
```

- Windows パスのバックスラッシュは JSON 内で `\\` にエスケープするか、フォワードスラッシュ `/` を使います。
- クライアント側の MCP stdio 実装が「`Content-Length` 付きフレーミング」ではなく「改行区切りの JSON 行」を使う設定であることを確認してください（本サーバーは 1 行 1 JSON で応答します）。**Claude Desktop や一般的な MCP SDK の stdio クライアントは改行区切りの JSON 行を扱う実装と、ヘッダ付きの実装があるため、接続できない場合はプロトコル仕様の項にある手動疎通確認でサーバー側の応答を確認してください**。
- 変更が反映されたか確認するには、クライアントで `get_status` を実行して `ok: true` と `server.name: "irodori-rust"` が返ることを確認します。

#### 4. 通信プロトコルの仕様

##### 4.1 メッセージ形式とリクエスト ID の扱い

- 1 行に 1 つの JSON 値を送ります。JSON 配列による**バッチリクエスト**も受け付けます（配列内の各要素への応答を配列で返します。応答が 1 つもないバッチ＝通知のみの配列では応答を返しません）。
- `jsonrpc` フィールドは `"2.0"` 必須です。欠けている・`"2.0"` 以外・オブジェクトでない行には `id: null` でエラー `-32600` を返します。
- `id` を持つメッセージをリクエストとして処理し、同じ `id` をそのまま返します（文字列・数値を使えます）。
- **`id` を持たないメッセージはすべて通知として扱い、メソッド実行も行わず応答も返しません**。特に `{"jsonrpc":"2.0","method":"tools/call","params":{...}}` に `id` を付け忘れると**ツールは実行されず何も返らない**ので注意してください。
- `notifications/` で始まるメソッド（`notifications/initialized` や `notifications/cancelled` 等）は `id` の有無にかかわらず常に無視します（実行も応答もありません）。

##### 4.2 対応メソッド一覧

| メソッド | 応答の `result` / 動作 |
|---|---|
| `initialize` | 下記「4.3 `initialize` の応答」参照 |
| `notifications/initialized` ほか `notifications/*` | 通知のため応答なし |
| `ping` | `{}` を返します |
| `tools/list` | `{"tools": [ ...25 個のツール定義... ]}` を返します（各要素は `name`・`description`・`inputSchema`・`annotations` を持ちます） |
| `tools/call` | `params.name` でツールを呼び、`params.arguments`（オブジェクト、省略または `null` 時は `{}`）を渡します。結果は下記「4.4 ツール結果とエラーの形式」に従います |
| `resources/list` | `{"resources": []}`（リソース機能は公開していません） |
| `resources/templates/list` | `{"resourceTemplates": []}` |
| `prompts/list` | `{"prompts": []}`（プロンプト機能は公開していません） |
| `logging/setLevel` | `{}`（ログレベル変更の動作はありません） |
| 上記以外 | JSON-RPC エラー `-32601`（`Method not found: <method>`） |

- リクエスト例（1 行ずつ stdin に書き込みます）:

```json
{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"my-agent","version":"1.0"}}}
{"jsonrpc":"2.0","method":"notifications/initialized"}
{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"get_status","arguments":{}}}
```

##### 4.3 `initialize` の応答とプロトコルバージョン

サーバーが対応するプロトコルバージョンは **`2024-11-05`・`2025-03-26`・`2025-06-18`** の 3 つです。`params.protocolVersion` にこれらのいずれかが指定されていればそのバージョンを返し、未指定・非対応の文字列の場合は **`2025-06-18`** を返します。

`"protocolVersion": "2025-06-18"` で要求した場合の実際の応答（`instructions` の文字列を除く）の形です。

```json
{
  "id": 1,
  "jsonrpc": "2.0",
  "result": {
    "capabilities": { "tools": { "listChanged": false } },
    "protocolVersion": "2025-06-18",
    "serverInfo": {
      "name": "irodori-rust",
      "title": "Irodori-Rust-GUI",
      "version": "0.1.0"
    },
    "instructions": "Irodori-Rust-GUI MCP server for local Irodori-TTS v5 speech synthesis. ..."
  }
}
```

- `capabilities.tools.listChanged` は `false` です（実行中にツール一覧は変わらないため、`notifications/tools/list_changed` は送信しません）。`resources` や `prompts` の capability は宣言していません。

##### 4.4 ツール結果とエラーの 2 種類の形式

ツール関連の失敗には **JSON-RPC プロトコルレベルの `error`** と **ツール結果内の `isError: true`** の 2 種類があります。混同しないよう必ず両方確認してください。

**(a) JSON-RPC レベルのエラー（`error` フィールドで返り、`result` は存在しない）**

| code | 発生条件 | `message` の例 |
|---:|---|---|
| `-32700` | 行の JSON 解析に失敗した（この場合 `id` は `null`） | `Parse error: ...` |
| `-32600` | `jsonrpc` が `"2.0"` 以外・値がオブジェクトでない・空の配列 `[]` をバッチとして送った | `Invalid Request` / `Invalid Request: empty batch` |
| `-32601` | 対応していないメソッドを呼んだ | `Method not found: foo/bar` |
| `-32602` | `tools/call` の `params.name` が **存在しないツール名**の場合 | `Unknown tool: not_a_tool` |

**(b) ツール実行の結果（`result` が存在する）**

成功時の形（`result.content[0].text` をさらに JSON としてパースするとツール固有の戻り値オブジェクトが得られます。`get_settings` と `update_settings` 以外は基本的にオブジェクトです）:

```json
{
  "jsonrpc": "2.0",
  "id": 3,
  "result": {
    "content": [
      { "type": "text", "text": "{\n  \"ok\": true,\n  ...\n}" }
    ],
    "isError": false
  }
}
```

失敗時（ツール名は既知だが、引数がスキーマ検証に失敗した・実行中にエラーが起きた場合）は `isError: true` で返り、`content[0].text` には**プレーンな英語エラーメッセージ文字列**（JSON ではありません）が入ります。パースの際は `isError` を先に確認してください。

```json
{
  "jsonrpc": "2.0",
  "id": 3,
  "result": {
    "content": [
      { "type": "text", "text": "Missing required argument: text" }
    ],
    "isError": true
  }
}
```

- **例外（部分的失敗でも `isError: false` になるケース）**: `synthesize_script` は実行開始後に一部のカードが失敗しても、残りを最後まで処理し、**`isError: false`** で結果オブジェクトを返します。その結果の中の `ok` が `failed_count` に応じて変わります（`ok: (failed_count == 0)`）。呼び出し側は必ず `isError` と結果内の `ok`（または `failed_count`）を確認してください。

**スキーマ検証の厳密さ（引数のエラーメッセージの正確な形式）**

`tools/call` の `arguments` は実行前に `tools/list` の `inputSchema` と照合されます（`src/mcp.rs` の `validate_value`）。このサーバーでは**すべてのオブジェクト（トップレベルだけでなく `generation`・`effects`・`cards[]` の中も）に `additionalProperties: false`** が設定されているため、未知のキーを 1 つでも入れると実行されず `isError: true` になります。

| 違反の種類 | `content[0].text` に返るメッセージの形式 |
|---|---|
| `arguments` が JSON オブジェクトではない（例: 配列・文字列） | `Tool arguments must be a JSON object` |
| 必須引数の欠落 | `Missing required argument: <名前>`（入れ子の場合は `generation.steps` のように `.` で繋ぐ。配列要素内は `cards[0].text` の形） |
| 未知のトップレベル引数 | `Unknown argument: <名前>` |
| 未知の入れ子プロパティ | `Unknown property: <パス>`（例: `Unknown property: generation.bogus`） |
| 型違い | ``Argument `<パス>` must be of type <string\|boolean\|integer\|number\|object\|array>``（`integer` は小数部 0 の数値も許可） |
| 範囲・文字数・要素数の違反 | ``Argument `<パス>` must be >= <min>`` / ``must be <= <max>`` / ``must be at least <n> characters`` / ``must be at most <n> characters`` / ``must have at least <n> items`` / ``must have at most <n> items`` |
| `enum` 外の値 | ``Argument `<パス>` is not an allowed value`` |

- **スキーマ検証は前処理（トリム）より先に行われます**。例えば `text` の `minLength: 1` はトリム前の文字列長で判定され、`"   "`（空白のみ）はスキーマを通りますが、実行時にトリムして空になるため `text must not be empty.` で `isError: true` になります。
- 検証を通った後にツール内部で行われる追加チェック（参照音声の長さ・台本や声の存在・カード入力の整合性など）で失敗しても同様に `isError: true` で英語メッセージが返ります。

**ツールのアノテーション（`tools/list` の `annotations`）**

| 条件 | `readOnlyHint` | `destructiveHint` | `idempotentHint` | `openWorldHint` |
|---|---|---|---|---|
| 読み取り専用ツール（`get_status`, `list_devices`, `list_models`, `list_voices`, `list_scripts`, `get_script`, `list_dictionary`, `get_settings` の 8 つ） | `true` | `false` | `true` | `true` |
| 破壊的操作と分類したツール（`delete_model`, `delete_voice`, `delete_script`, `delete_dictionary_entry`, `unload_model` の 5 つ） | `false` | `true` | `false` | `true` |
| 上記以外のツール（作成・更新・ダウンロード・合成・書き出しなど 12 個） | `false` | `false` | `false` | `true` |

- アノテーションはヒントであって権限制限ではありません。このサーバーに確認ダイアログはなく、破壊的ツールを呼ぶと即座に実行されます。また `idempotentHint: false` は「同じ結果が再生成される（再呼び出しに安全）かどうか」という意味で、台本更新や辞書登録自体は何度呼んでも設定内容としては上書きされます。

#### 5. 共通データ型・共通の規則

##### 5.1 パスの指定と `relative_path` の扱い

- `audio_path`・`out`・`reference_audio`・`continuation_wav` などのパス文字列は、**絶対パス**、または**ワークスペースルート（`IRODORI_ROOT` で決まる `root`）を基準とした相対パス**（例: `outputs/hello.wav`）を指定できます。相対パスには区切り文字 `\` または `/` を使えます。
- 戻り値の `path` は**絶対パス文字列**（Windows では区切りが `\` のものと、コード内で `/` を使った結合のものが混在することがあります）です。
- `relative_path`（フォワードスラッシュ `/` 区切りの相対パス）は、**出力先のパスがワークスペースルートの配下にある場合だけ**付加されます。`out` 等でルート外の絶対パスを指定した場合、`relative_path` キー自体は存在しません。`path` が空文字（未ダウンロードでカタログにパスが無いモデルの `list_models`）のときも `relative_path` は付きません。

##### 5.2 モデルの指定（`model` 引数）

`model` を受け取る引数はすべて、**大文字小文字を区別せず**、正規 ID・下記の別名のいずれかで指定できます（`models::map_model_alias` が HTTP API と共通で処理します）。

| 正規モデル ID（戻り値の `model` にはこの ID が入る） | 受け付ける別名（すべて大小無視） |
|---|---|
| `irodori-tts-v5:q5_k` | `q5_k`・`q5`・`v5`・`default`・`irodori`・`irodori-tts-v5`・`irodori-tts-v5-small`（モデル ID 本体も `IRODORI-TTS-V5:Q5_K` のように大小無視） |
| `irodori-tts-v5:q8_0` | `q8`・`q8_0`（正規 ID `irodori-tts-v5:q8_0` も可） |
| `irodori-tts-v5-mf:q8_0` | `mf`・`v5-mf`・`irodori-tts-v5-small-mf`（`irodori-tts-v5-mf:q4_k`・`:q5_k`・`:f16` は `:q8_0` に正規化） |
| `irodori-tts-v5-pdd4:q8_0` | `pdd-4`・`pdd4`・`pdd_4`・`pdd-4step`・`pdd-4-step`・`irodori-tts-v5-small-pdd-4step` |
| `irodori-tts-v5-pdd2:q8_0` | `pdd-2`・`pdd2`・`pdd_2`・`pdd-2step`・`pdd-2-step`・`irodori-tts-v5-small-pdd-2step` |

- 別名・正規 ID のいずれにも一致しない文字列はエラーになります（`Unknown model '<入力>'. Available models: irodori-tts-v5:q5_k, irodori-tts-v5:q8_0, irodori-tts-v5-mf:q8_0, irodori-tts-v5-pdd4:q8_0, irodori-tts-v5-pdd2:q8_0`）。
- `irodori-tts-v5:q4_k` や `irodori-tts-v5:f16`（小文字）は `normalize_model_id` の正規化で `irodori-tts-v5:q5_k`・`irodori-tts-v5:q8_0` に置き換えられます（古い台本や設定からの互換のための変換）。

##### 5.3 生成設定オブジェクト（`generation`）

ツールの `generation` 引数は、下記のフィールドを持つ**一部だけを指定する JSON オブジェクト**を受け付けます。全ツールの `generation` スキーマに `additionalProperties: false` が付いているため、表にないキーは拒否されます。

| フィールド | 型 | 範囲 | デフォルト（`Generation::default()`） |
|---|---|---|---|
| `steps` | integer | 1〜120 | キー省略で未指定（モデル既定：Q5_K / Q8_0 は 40、v5-MF / PDD-4 は 4、PDD-2 は 2） |
| `duration_scale` | number | 0.5〜1.5 | `1.0` |
| `seed` | integer | 0〜9007199254740991（2^53−1） | キー省略でランダム（戻り値の `seed` に実際に使われた値が入ります） |
| `cfg_scale_text` | number | 0〜10 | `3.0`（標準 v5 のみ有効） |
| `cfg_scale_speaker` | number | 0〜10 | `5.0`（標準 v5 のみ） |
| `cfg_scale_voice` | number | 0〜10 | `3.0`（標準 v5 のみ。内部では `cfg_scale_voice_caption` として渡されます） |
| `cfg_scale_style` | number | 0〜10 | `5.0`（標準 v5 のみ。内部では `cfg_scale_instructions` として渡されます） |
| `cfg_scale_tag` | number | 0〜10 | `5.0`（標準 v5 のみ） |
| `cfg_guidance_mode` | string | `"independent"` / `"alternating"` | `"independent"` |
| `cfg_min_t` | number | 0〜1 | `0.5` |
| `cfg_max_t` | number | 0〜1 | `1.0` |
| `cfg_min_t_voice` | number | 0〜1 | `0.7` |
| `cfg_min_t_style` | number | 0〜1 | `0.7` |
| `cfg_min_t_tag` | number | 0〜1 | `0.7` |
| `sway_coeff` | number | -1〜1.5 | `-1.0` |
| `seconds` | number | 0.5〜60 | キー省略で自動長さ |
| `speaker_kv_scale` | number | 0.01〜10 | キー省略で未指定（モデル既定） |
| `truncation_factor` | number | 0.01〜10 | キー省略で未指定（モデル既定） |
| `rescale_k` | number | 0.01〜100 | キー省略で未指定 |
| `rescale_sigma` | number | 0.01〜100 | キー省略で未指定 |

- 追加の条件（範囲チェックの後の `Generation::validate()` で判定）:
  - `cfg_min_t` が `cfg_max_t` を超えるとエラーです（`Condition start must not exceed the end.`）。
  - `cfg_guidance_mode` が `"independent"` でも `"alternating"` でもない場合はエラーです（スキーマの `enum` でも拒否されます）。
  - `rescale_k` と `rescale_sigma` は**両方指定**する必要があります（どちらか一方だけ指定すると `"Specify both rescale fields."` のエラーになります）。
  - CFG 系のパラメータは **標準 v5（`irodori-tts-v5:q5_k`・`q8_0`）でのみモデルに渡され**、v5-MF・PDD-4・PDD-2 では無視されます（モデル側の仕様）。エラーにはなりません。
- **`null` は受け付けられません**。`steps`・`seed`・`seconds`・`rescale_k` などに `null` を送るとスキーマ検証で拒否されます（例: ``Argument `generation.steps` must be of type integer``）。「未指定（既定）」にするには**そのキー自体を `generation` に入れない**方法のみです。
- このため `update_script` の `generation`（部分マージ）では、既に設定されている `steps` や `seed` を後から「未指定（`null`）」へ戻すことはできません（値を別の整数に変更するか、台本を作り直してください）。

##### 5.4 音声効果オブジェクト（`effects`）

カードや `synthesize` の `effects` 引数は以下の 8 フィールドを持つオブジェクトです（`additionalProperties: false`）。省略したフィールドは既定値で埋まります（`#[serde(default)]`）。

| フィールド | 型 | 範囲 | 既定値 | 処理内容 |
|---|---|---|---|---|
| `volume` | number | 0.0〜2.0 | `1.0` | 波形のゲイン倍率（1.0 未満なら小さく、2.0 まで大きく。`[-1, 1]` にクリップ） |
| `pitch` | number | 0.5〜2.0 | `1.0` | FFmpeg `rubberband=pitch=<値>:formant=preserved` でピッチ変更（長さを保ったまま変調。**1.0 以外は FFmpeg が必要**） |
| `intonation` | number | 0.0〜2.0 | `1.0` | Style Caption 指示の追加は `1.0` からの差が **0.05 超**、音量エンベロープ強調／平坦化（DSP）の適用は差が **0.02 超**のとき（閾値が異なります） |
| `short_pause_ms` | number | 0.0〜500.0 | `150.0` | 文中の短い無音（280ms 未満）の長さ（ms）。`long_pause_ms` と両方既定値のときは無音処理をスキップします |
| `long_pause_ms` | number | 80.0〜2000.0 | `370.0` | 文中の長い無音（280ms 以上）の長さ（ms） |
| `joy` | number | 0.0〜1.0 | `0.0` | 0.02 超で「喜び」の Style Caption 指示を追加 |
| `anger` | number | 0.0〜1.0 | `0.0` | 0.02 超で「怒り」の Style Caption 指示を追加 |
| `sadness` | number | 0.0〜1.0 | `0.0` | 0.02 超で「悲しみ」の Style Caption 指示を追加 |

- **適用順序（`synthesize`・`synthesize_script` とも GUI と同じ順序）**:
  1. 合成時に `effects.instruction_suffix()` から作られる感情・抑揚の指示（**モデルへ渡すプロンプトなので、`store.rs` に定義された日本語の指示文**が使われ、UI 言語や MCP の英語化の影響を受けません）を `style_caption` に `。` 区切りで連結します（`style_caption` が空のときは区切りなしで連結。`style_caption` 自体は台本に保存されず実行時だけ使われます）。
  2. モデルが音声を合成し、`outputs/internal/<run_id>/` に生 WAV を保存します。
  3. 音声処理を **`ポーズ調整 → 抑揚ダイナミクス → 音量 → 高さ（rubberband） → 話速（atempo） → 終了無音`** の順に適用します（変更のない項目はスキップ）。
- **閾値の正確な条件（コード実装）**:
  - 感情（喜び・怒り・悲しみ）の指示追加は値が `0.02` 超のとき、抑揚の Style Caption 指示追加は `|intonation - 1.0| > 0.05` のとき。
  - 音量エンベロープによる抑揚 DSP は `|intonation - 1.0| > 0.02` のときに適用されます。
  - `short_pause_ms` と `long_pause_ms` が既定値（150 / 370 ms）から両方とも 0.5 ms 以内の差しかない場合は、ポーズ調整を行いません（モデルの自然な間をそのまま残します）。ポーズ処理を行う場合、無音判定の閾値は「ピークの 1% または 0.0005 の大きい方」、対象は 40 ms 以上の無音区間です。

##### 5.5 カード入力オブジェクト（`create_script`・`update_script` の `cards` 要素）

`cards` は **1〜1000 要素の配列**です（空配列・1001 要素以上はスキーマで拒否されます）。

| フィールド | 必須 | 型・制約 | 省略時の既定 |
|---|---|---|---|
| `text` | **必須** | string（最大 100,000 文字）。空文字 `""` は作れますが、空カードは合成・まとめ書き出しの対象外（`ordinals` で明示指定するとエラー） | （なし） |
| `id` | 任意 | 32 文字の英数字（半角英数字以外・32 文字以外はエラー） | ランダムな 32 文字の 16 進 ID を自動生成 |
| `voice_id` | 任意 | string。登録済みの声の **ID（32 桁の文字列）または完全一致の名前**を指定すると、内部で正規の ID に解決して保存されます。同名の声が複数いる場合は名前指定ではエラーになります（ID を指定してください） | `""`（未割り当て） |
| `style_caption` | 任意 | string（最大 2000 文字・`trim` しません） | `""`（合成時に声の `style_caption`／`caption` を使います） |
| `continuation` | 任意 | boolean（前のカードの音声とテキストから続きを生成する）。**1 枚目の `cards[0]` に `true` を入れても自動で `false` に修正されます** | `false` |
| `speed` | 任意 | number（0.75〜1.5） | `1.0` |
| `silence` | 任意 | number（0.0〜10.0）。このカードの音声の末尾に追加する無音の秒数（カード単位の終了無音） | `0.0` |
| `effects` | 任意 | 上記 5.4 の `effects` オブジェクト | 既定の `effects` |
| `filename` | 任意 | string（書き出しファイル名の補助フィールド。GUI のカードと同じ項目ですが通常のエクスポート名は `pattern` から作られます） | `""` |

- `cards` 内で同じ `id` を 2 枚に指定すると `cards[i]: duplicate card id ...` で `isError` になります。

##### 5.6 `Settings` オブジェクトの返り値について（他ツールとの違いに注意）

`get_settings` と `update_settings` は、**他のツールの `{ "ok": true, ... }` 形式とは異なり、`Settings` のフィールドを直接トップレベルに持つ JSON オブジェクトをそのまま `content[0].text` に返します（`ok` キーや `settings` というラッパーキーはありません）**。

返るオブジェクトの全フィールド（20 項目）:

| フィールド | 型 | 内容 |
|---|---|---|
| `schema` | integer | 設定スキーマ版数（常に `2` に正規化されます） |
| `device` | string | 実行機器（`auto` / `gpu` / `cpu` / デバイス名） |
| `codec_decoder` | string | `original` / `w768-48k` / `w384-48k` |
| `theme` | string | `light` / `dark` / `system` |
| `language` | string | UI 言語の内部名（`Japanese` / `English` / `ChineseSimp` / `ChineseTrad` / `French` / `Spanish`） |
| `ui_scale` | number | UI 表示倍率（0.8〜1.6・GUI の選択肢は 1.0 / 1.1 / 1.25 / 1.5） |
| `auto_export` | boolean | 生成後に書き出しフォルダへ自動コピーするか（`synthesize_script` の既定値にも使われます） |
| `custom_output` | boolean | カスタム保存先を使うか |
| `output_dir` | string | カスタム保存先のパス（`custom_output` が true のとき絶対パス必須） |
| `custom_pattern` | boolean | カスタムのファイル名パターンを使うか |
| `pattern` | string | ファイル名パターン（既定 `$連番$_$話者名$_$日付$`。使用可能トークン: `$連番$`・`$話者名$`・`$テキスト$`・`$日付$`） |
| `txt` | boolean | 書き出し時に同名 `.txt` を保存するか（ZIP まとめにも適用） |
| `bundle_gap_seconds` | number | まとめ WAV のセリフ間の無音秒数（0.0〜5.0・既定 0.0） |
| `last_project` | string | GUI が起動時に復元する台本 ID |
| `http_api_enabled` | boolean | **GUI 起動時**にローカル HTTP API を自動開始するか（※ MCP サーバー自身を HTTP 起動する項目ではありません） |
| `http_api_port` | integer | HTTP API ポート（1024〜65535・既定 9880） |
| `show_startup_guide` / `auto_browser` / `restore_input` / `inherit` | boolean | 互換用の残存設定フィールド（現在の GUI では操作しません。`get_settings` では読め、`update_settings` では変更できません） |

##### 5.7 言語の内訳（何が英語で、何が日本語で返るか）

| 対象 | 返り値の言語・形式 |
|---|---|
| スキーマ検証エラー・実行時エラーのメッセージ（`content[0].text` の文字列・`isError: true`） | **英語**（`t()` を通るストレージ・音声・エンジンのメッセージや `Condition start must not exceed the end.` などもすべて英語になります） |
| 新規台本の既定 `name`（`create_script` で `name` 省略時） | `"Untitled script"`（英語固定） |
| `get_status` の `engine.loaded_model`（モデル未ロード時） | `"No model loaded"`（英語。ロード中は `"<モデルID> @ <実行デバイス名>"` の形式、例 `"irodori-tts-v5-pdd4:q8_0 @ Vulkan1"`） |
| カードに保存される `status`（`script` の `cards[].status` や `synthesize_script` の `generated[].status`） | **日本語の固定値**（GUI との共通データ形式のため翻訳されません）。値は `未生成`・`待機中`・`完了`・`生成完了・書き出し失敗`・`失敗`・`停止`（GUI でキャンセルされた場合）・`中断（再生成できます）`（前回 `待機中`/`生成中` のまま保存されていた台本を読み込み `normalize()` した場合）。MCP の操作だけで新たに発生するのは主に `未生成`・`完了`・`生成完了・書き出し失敗`・`失敗` です |
| `list_models` の `name`・`group_label`・`size_label`・`description` | **日本語**（カタログに定義された文字列をそのまま返します。例: `"標準 v5（標準・Q5_K・おすすめ）"`・`"約 1.25 GB"`）。`id` や `quant`・`steps` はそのままの値です |
| 声の `name`・`style_caption` 等のテキストや台本の `text`・`name` | 登録・指定した文字列がそのまま返ります |

#### 6. 全 25 ツール詳細リファレンス

以下の全ツールで、引数は **`tools/list` の `inputSchema` に存在するキーのみ**受け付けられます（`additionalProperties: false`）。必須引数が抜けた場合・型や範囲を外れた場合・未知の引数を渡した場合は、すべて **`isError: true` で `content[0].text` に英語のメッセージ**が返り、ツールの処理は行われません。ツール名自体が存在しない場合だけは JSON-RPC エラー `-32602` になります。

- 戻り値の説明は、すべて「`result.content[0].text` を JSON としてパースして得られるオブジェクトのキー」を指します（`get_settings`・`update_settings` のみトップレベルに `ok` キーがなく `Settings` のオブジェクト本体が返ります）。
- ここでの `voice` オブジェクトの形（`list_voices`・`register_voice`・`update_voice`・`replace_voice_audio` の戻り値に含まれるもの）は共通で、以下のキーを持ちます:
  `id` (string, 32 桁)・`name` (string)・`model` (string, 正規モデル ID)・`revision` (int)・`sound_revision` (int)・`style_caption` (string)・`caption` (string・`style_caption` と同じ値に保たれます)・`style` (string, 実効 Style Caption = `style_caption` が非空ならそれ、空なら `caption`)・`audio` (string, `voices/...` 形式の相対パス)・`avatar` (string, 相対パスまたは空)・`audio_exists` (boolean, 参照音声ファイルが存在するか)。※ 声データに `creation` フィールドがある場合はそれも出力されます。

##### 6.1 状態・実行機器（3 ツール）

- **`get_status`**（読み取り専用）
  - **引数**: なし（`{}` を送ります）。
  - **戻り値**: `ok` (`true`)、`server` (`{name: "irodori-rust", version: "0.1.0"}`)、`workspace_root` (string)、`speech_cpp_version` (string・エンジン初期化失敗時は `null`)、`engine`（下記）、`settings`（`Settings` 全 20 フィールドのオブジェクト）、`counts`（`{voices, models_total, models_fetched, scripts, dictionary_entries}`・`scripts` は `projects/*.json` の数）、`catalog_error` (string または `null`・`speech.exe` のカタログ取得に失敗した場合の理由)。
    - `engine` は成功時 `{speech_cpp_version, loaded_model, devices: [{name, kind, description, total_bytes, free_bytes}]}`、エンジン初期化（`speech.dll` のロード等）に失敗した場合は **`{error: "<エラーメッセージ>"}`** になります。この場合も `get_status` 自体は `isError: false` で `ok: true` を返します（初期化に失敗しても状態確認ツール自体は落とさない作りです）。
  - **補足**: 初回呼び出しで `speech.dll` をロードします（`speech.dll` が見つからない環境では `engine` が `{error: ...}` になります）。またモデルカタログの状態を調べるため `speech.exe` をサブプロセスで実行します。

- **`list_devices`**（読み取り専用）
  - **引数**: なし。
  - **戻り値**: `devices`（`{name, kind, description, total_bytes, free_bytes}` の配列。`kind` は `"gpu"`・`"igpu"`・`"cpu"` 等）、`auto_device`（`auto` モードで選択されるデバイス名・例 `"Vulkan1"`・外付け GPU がなければ内蔵 GPU・なければ `"cpu"`）、`auto_label`（表示用の説明文字列）。
  - **補足**: `speech.dll` をロードできない環境では `isError: true` でエラーを返します。

- **`unload_model`**（アノテーション `destructiveHint: true`）
  - **引数**: なし。
  - **戻り値**: MCP プロセス内にモデルがロードされていた場合 `{ok: true, unloaded: true}`、エンジン自体をまだ初期化していない場合 `{ok: true, unloaded: false, note: "The MCP server has not loaded the engine yet."}`。
  - **補足**: **この MCP プロセスのメモリ内のモデルだけを解放します**（VRAM の解放）。GUI プロセスがロードしているモデルには影響しません。次回合成を実行すると自動で再ロードされます。

##### 6.2 モデル（3 ツール）

- **`list_models`**（読み取り専用）
  - **引数**: なし。
  - **戻り値**: `models`（5 件の配列・順序は固定で `q5_k` → `q8_0` → `v5-mf:q8_0` → `pdd4` → `pdd2`）、`catalog_error`（`speech.exe` のカタログ取得に失敗した場合のエラー文字列・成功時は `null`）。
    - 各要素のキー: `id`・`name`（日本語）・`group_label`（日本語）・`quant`・`size_label`（日本語）・`description`（日本語）・`steps` (int, 既定ステップ数)・`max_seconds` (float, 60.0)・`supports_voice_design` (bool)・`supports_cfg` (bool)・`supports_fast_decoder` (bool)・`is_external_distill` (bool)・`fetched` (bool)・`partial_bytes` (int, ダウンロード途中の `.partial` のバイト数・未取得なら 0)・`size_bytes` (int, ダウンロード済みなら実ファイルサイズ・未ダウンロードならカタログの想定サイズ・不明なら 0)・`path`（ファイルの絶対パス・解決失敗時は `""`）・`relative_path`（`path` が root 配下の場合のみ）・`error`（そのモデルの解決でエラーがあった場合のみ）。
  - **補足**: `fetched` の判定は**ファイルの存在とサイズの一致**で行い、毎回 SHA-256 は計算しません。`catalog_error` が非 `null`（例: `speech.exe` が見つからない）の場合も `isError: false` で返り、各要素の `fetched` は `false` になります。

- **`download_model`**
  - **引数**: `model`（**必須**・string・モデル ID または別名）。
  - **戻り値**: `ok` (`true`)、`model`（正規モデル ID）、`downloaded` (bool, `!already_present`)、`already_present` (bool, 呼び出し前にダウンロード済みだったか)、`path`・`relative_path`（root 配下の場合）・`size_bytes`（完成ファイルのバイト数）、`elapsed_ms` (int, 所要ミリ秒)。
  - **補足・制約**:
    - **1.2〜1.8 GB のファイルをダウンロードするため、実行には時間がかかります（同期処理のため完了するまで応答は返りません）**。クライアント側のタイムアウトに注意してください。
    - `.partial` ファイルによる Range レジューム（途中再開）と、完了後の**ファイルサイズ検証と SHA-256 検証**を行います（`speech.exe` のカタログに `sha256` がある場合）。SHA-256 不一致時は `.partial` を削除してエラーになります。
    - 既にサイズの合うファイルが存在する場合は再ダウンロードせず、存在するパスを即座に返します（このときの `elapsed_ms` はごく小さな値です）。

- **`delete_model`**（`destructiveHint: true`）
  - **引数**: `model`（**必須**・string）。
  - **戻り値**: `ok` (`true`)、`model`（正規モデル ID）、`removed` (bool)。本体 GGUF または `.partial` のどちらか一方でも削除した場合に `true`、対象が存在しなかった場合は `false`（この場合も `ok: true`・`isError: false`）。
  - **補足**: カタログから保存パス・URL を解決できない場合（カタログエラー時）は `isError: true` になります。メモリにロード中のモデル（この MCP プロセス内のもの）は先に `unload_model` を呼ばなくても Windows 上でファイルロックの関係で削除に失敗することがあるため、モデルをロードした直後の削除が不安な場合は先に `unload_model` を推奨します。

##### 6.3 声の登録・管理（6 ツール）

声を指定する `voice` 引数は、すべて**声の `id`（32 文字）または完全一致の `name`** が使えます。`name` が同じ声が複数登録されている場合は 英語の `"Voice name '<名前>' is ambiguous (<n> voices share it). Use the voice id instead."` エラーになりますので `id` を指定してください。

- **`list_voices`**（読み取り専用）
  - **引数**: なし。
  - **戻り値**: `voices`（6.0 に記載の共通 `voice` オブジェクトの配列）、`count` (int)。

- **`register_voice`**
  - **引数**:
    - `name`（**必須**・string・trim 後 1〜80 文字）
    - `audio_path`（**必須**・string・参照元の音声ファイルパス）
    - `model`（任意・string・モデル ID または別名。既定 `irodori-tts-v5:q5_k`）
    - `style_caption`（任意・string・最大 2000 文字。既定 `""`）
  - **戻り値**: `ok` (`true`)、`voice`（新規登録された `voice` オブジェクト。`audio` は `voices/<新id>/<ランダム>.wav` の相対パス）。
  - **補足・制約**:
    - 音声ファイルが存在しない場合は `isError: true`（`Audio file not found: ...`）。
    - 入力音声を**モノラル 48 kHz・24bit WAV に正規化**して `voices/<id>/` にコピーします。**長さは 1〜120 秒の範囲である必要があります**（範囲外の場合はコピー先のファイルを削除してエラーを返します）。WAV 以外（MP3・FLAC・OGG・M4A・AAC 等、FFmpeg が読める形式）を読み込むには **FFmpeg が必要**です（FFmpeg がなければエラー）。
    - 登録後、`voices/index.json` に保存されます。MCP ツールの戻り値にはモデルのダウンロードや合成は含まれません（この操作は音声ファイルの加工と登録だけです）。

- **`update_voice`**
  - **引数**:
    - `voice`（**必須**・string・対象の声の ID または名前）
    - `name`（任意・string・1〜80 文字）
    - `model`（任意・string・モデル ID または別名）
    - `style_caption`（任意・string・最大 2000 文字。**空文字 `""` を渡すとクリア**されます）
  - **戻り値**: `ok` (`true`)、`voice`（更新後の `voice` オブジェクト）。
  - **補足・制約**:
    - `name`・`model`・`style_caption` の**どれか 1 つ以上の指定が必須**です（全て省略すると `isError: true`）。
    - 成功すると `revision` が +1 されます。`model` または `style`（実効 Style Caption）が実際に変わった場合は `sound_revision` も同じ新しい `revision` の値になり、変わらなければ `sound_revision` は維持されます（GUI の「変更を保存」と同じロジックです）。

- **`replace_voice_audio`**
  - **引数**: `voice`（**必須**・string）、`audio_path`（**必須**・string・差し替える音声ファイルパス）。
  - **戻り値**: `ok` (`true`)、`voice`（更新後の `voice` オブジェクト）、`duration_seconds` (float, 正規化後の音声の長さ秒数)。
  - **補足・制約**: 入力は 1〜120 秒・正規化は `register_voice` と同じです。**新しいファイル名（`voices/<id>/<別のuid>.wav`）で作成するため、元の古い参照音声ファイルは `voices/<id>/` に残ります**。`revision` と `sound_revision` が +1 されます（`sound_revision` は新しい `revision` と同じ値に更新されます）。

- **`delete_voice`**（`destructiveHint: true`）
  - **引数**: `voice`（**必須**・string・ID または名前）。
  - **戻り値**: `ok` (`true`)、`deleted`（`{id, name, model}`）、`note`（`"Reference audio and avatar files remain under voices/<id>/."` という文字列）。
  - **補足・重要な注意**:
    - 削除するのは `voices/index.json` 上の登録だけです。`voices/<id>/` フォルダ内の**参照音声ファイルとアバター画像は削除されず残ります**（GUI の削除と同じ仕様です）。
    - **既存の台本カードがその声を参照していても、カードの `voice_id` は書き換えられません**。後からその台本を `synthesize_script` で合成すると、そのカードは「声が未登録」として失敗します（`voice_id` を空文字 `""` にする `update_script` を先に行うか、別の声を割り当ててください）。
    - 確認ダイアログはありません。

##### 6.4 ボイスデザイン（1 ツール）

- **`design_voice`**
  - **引数**:
    - `voice_caption`（**必須**・string・声の説明。空文字や空白のみでは実行時に `isError`）
    - `model`（任意・string・既定 **`irodori-tts-v5:q5_k`**。`v5-mf` は `supports_voice_design: false` のため指定するとエラー）
    - `style_caption`（任意・string・サンプル生成に使う Style Caption。既定 `""`）
    - `candidates`（任意・integer・**1〜8**・既定 `1`）
    - `generation`（任意・5.3 の `generation` オブジェクト。**このツールにはトップレベルの `steps`・`seed` 引数は存在しません**。`steps` や `seed` を指定するには `generation` の中に `{"steps": 4, "seed": 42}` のように入れてください）
  - **戻り値**: `ok` (`true`)、`model`（正規モデル ID）、`voice_caption`・`style_caption`、`candidates`（候補の配列。各要素は `{index: 1始まりの番号, path, relative_path, seed, sample_rate, duration_seconds, device}`）、`hint`（`register_voice` で登録するよう案内する英語文字列）。
  - **補足・制約**:
    - 読み上げる文は**アプリ内の固定サンプル文（日本語・約 50 文字）で固定**されており、任意の文章を指定する引数はありません。生成された WAV は `outputs/internal/<run_id>/voice_01.wav` のようなパスに保存されます。
    - `generation.seed` が指定されている場合、候補 `i`（0 始まり）のシードは `generation.seed + i × 100000` です。`seed` 未指定なら候補ごとにランダムになり、実際に使われた値が `candidates[i].seed` に入ります。
    - **戻り値の WAV はまだ声として登録されていません**。気に入った候補の `relative_path`（または `path`）を `register_voice` の `audio_path` に渡して `register_voice` を呼ぶと、声として `voices/` に登録されます。
    - モデルが未取得の場合は自動ダウンロードします。

##### 6.5 音声合成（1 行）（1 ツール）

- **`synthesize`**
  - **引数**:
    - `text`（**必須**・string・スキーマ上 1〜100,000 文字。実行時に前後をトリムして空になると `text must not be empty.` で `isError`）
    - `model`（任意・string・優先順位: ①この `model` 引数 → ②`voice` 引数で指定した声の `model` → ③既定 `irodori-tts-v5:q5_k`）
    - `voice`（任意・string・登録済みの声の ID または完全一致の名前）
    - `reference_audio`（任意・string・参照音声ファイルのパス）
    - `voice_caption`（任意・string・言葉から声を作る場合の Voice Caption。既定 `""`）
    - `style_caption`（任意・string・Style Caption。優先順位: ①この引数（空でない文字列）→ ②`voice` 指定時はその声の `style` → ③`""`）
    - `continuation_wav`（任意・string・続き生成の元となる音声ファイルパス）
    - `original_text`（任意・string・`continuation_wav` に読み上げられている元のテキスト）
    - `device`（任意・string・`auto`・`gpu`・`cpu`・デバイス名。既定は `settings.json` の `device`）
    - `codec_decoder`（任意・string・enum `"original"` / `"w768-48k"` / `"w384-48k"`。既定は `settings.json` の `codec_decoder`）
    - `generation`（任意・5.3 の `generation` オブジェクト）
    - `steps`（任意・integer・1〜120）、`seed`（任意・integer・0〜9007199254740991）、`seconds`（任意・number・0.5〜60）、`duration_scale`（任意・number・0.5〜1.5）
      - ※ この 4 つは **`generation` の同じフィールドより後に適用され、優先されます**（両方書くとトップレベルの引数が勝ちます）。
    - `speed`（任意・number・0.75〜1.5・既定 `1.0`）
    - `silence`（任意・number・0.0〜10.0・既定 `0.0`・終了無音秒数）
    - `effects`（任意・5.4 の `effects` オブジェクト）
    - `apply_dictionary`（任意・boolean・既定 `false`）
    - `out`（任意・string・出力 WAV のパス。拡張子がない場合は `.wav` が付きます。既定は `outputs/exports/mcp_<YYYYMMDD>_<ランダム8桁>.wav`）
  - **戻り値**: `ok` (`true`)、`path`（最終出力 WAV の絶対パス）、`relative_path`（root 配下の場合のみ）、`raw_path`（エフェクト・話速・無音処理前の生 WAV の絶対パス・`outputs/internal/<run_id>/01.wav`）、`size_bytes` (int)、`duration_seconds` (float, 最終 WAV の秒数)、`sample_rate` (int)、`seed` (int, 実際に使われたシード)、`device` (string, 実際に使われた実行デバイス)、`model` (string, 正規モデル ID)、`text` (string, 辞書適用後など実際に読ませたテキスト)、`dictionary_applied` (bool)、`effects` (オブジェクト, 実際に適用した `effects` 全 8 値)、`speed` (float)、`silence` (float)。
  - **補足・制約・正確な動作**:
    - **`voice` と `reference_audio` を両方指定すると、`voice` の参照音声が優先されて `reference_audio` は上書きされます**（`reference_audio` の値は無視されます）。
    - `reference_audio`（または `voice` による参照音声）と `voice_caption` は**同時に指定できません**（同時指定すると `Cannot combine reference audio/voice with voice_caption.` で `isError`）。`voice_caption` を指定する場合は声のデザインに対応するモデル（標準 v5・PDD-4・PDD-2）を使ってください（v5-MF は拒否されます）。
    - `continuation_wav` を指定する場合は **`original_text`（非空の文字列）も必須**です。指定したファイルが存在しない場合も `isError` になります。
    - `apply_dictionary: true` にすると、`config/reading_dictionary.json` の置換を `text` と `original_text` の両方に適用します（`text` は置換後の文字列が戻り値の `text` と合成に使われます）。既定の `false` では台本の `dictionary_enabled` とは無関係に辞書を適用しません。
    - `generation` 引数を省略した場合の生成設定は **台本のものや GUI の現在の台本ではなく、`Generation` のデフォルト値**（`duration_scale: 1.0`・`steps`・`seed`・`seconds` 未指定・CFG 既定値）になります。生成に関係する設定（`device`・`codec_decoder`）だけ `settings.json` を参照します。
    - **モデルがまだダウンロードされていない場合、自動的にダウンロードしてから合成します**（GUI の「このセリフを生成」が未ダウンロードなら事前エラーにするのとは異なります）。不要な大容量ダウンロードを避けるには事前に `list_models` で `fetched` を確認してください。
    - `pitch` を 1.0 以外にする場合や `speed` を 1.0 以外にする場合、および参照音声が非 WAV の場合は **FFmpeg（ピッチ変更には rubberband 対応の FFmpeg）が必要**です。`FFmpeg` が見つからない環境では `isError: true` になります（生 WAV や途中の一時ファイルは残ることがあります）。
    - **`out` に既に存在するファイルを指定すると上書きされます**（確認ダイアログなし）。`out` を省略した場合は重複しないファイル名が自動生成されます。

##### 6.6 台本（スクリプト）管理（5 ツール）

- **`list_scripts`**（読み取り専用）
  - **引数**: なし。
  - **戻り値**: `scripts`（配列）、`count` (int)。各要素のキー: `id`・`name`・`revision`・`card_count`（全カード数）・`non_empty_cards`（`text` が空でないカード数）・`dictionary_enabled`・`selected`（選択中のカード ID）・`modified_unix`（ファイルの更新時刻・UNIX 秒）・`path`・`relative_path`。`modified_unix` の降順で返ります（同じ秒の台本の相対順序はファイル列挙順依存です）。

- **`get_script`**（読み取り専用）
  - **引数**: `script_id`（**必須**・string・**32 文字の半角英数字**。それ以外の形式はスキーマは通っても実行時に `Invalid script_id '...'` で `isError`）。
  - **戻り値**: `script`（台本オブジェクト）、`script_id` (string)。`script` のキーは `schema`・`id`・`revision`・`name`・`selected`・`dictionary_enabled`・`generation`（全 20 フィールド）・`cards` です。各 `card` には入力項目のほかに `result`（生成結果オブジェクトまたは `null`）・`status`（日本語の状態値）・`error`・`missing_voice_name` が含まれます。
  - **補足**: ファイルが存在しない・JSON として壊れている場合は `Script not found: <id>` で `isError` になります。読み込み時に内部の `Project::normalize()` が適用されるため、`status` が `"待機中"`／`"生成中"` で保存されていたカードは `"中断（再生成できます）"` に正規化されて返ります。

- **`create_script`**
  - **引数**: **すべて任意**（`{}` でも実行できます）。
    - `name`（string・trim 後 1〜200 文字。既定 `"Untitled script"`）
    - `cards`（5.5 のカード入力オブジェクトの配列・1〜1000 件。既定は 1 枚の空カード）
    - `generation`（5.3 の `generation` オブジェクト。既定 `Generation` の既定値）
    - `dictionary_enabled`（boolean・既定 `true`）
  - **戻り値**: `ok` (`true`)、`script`（保存後の台本オブジェクト）、`script_id`、`path`、`relative_path`。
  - **補足**: `projects/<script_id>.json` に新規保存します（既存の台本を上書きすることはありません）。`create_script` 直後の `revision` は **`0`** です。`selected` は先頭カードの `id` に設定されます。

- **`update_script`**
  - **引数**:
    - `script_id`（**必須**・string・32 文字英数字）
    - `name`（任意・string・trim 後 1〜200 文字）
    - `cards`（任意・5.5 の配列・**既存のカード一覧を完全に置き換えます**）
    - `generation`（任意・既存の `generation` に**指定フィールドだけマージ**されます）
    - `dictionary_enabled`（任意・boolean）
    - `selected`（任意・string・選択するカードの `id`）
  - **戻り値**: `ok` (`true`)、`script`（更新後の台本オブジェクト）、`script_id`。
  - **補足・制約**:
    - `script_id` 以外の任意引数を**最低 1 つは指定する必要があります**（1 つもなければ `isError: true`）。
    - `cards` を渡すと、**以前のカードとその生成結果（`result`・`status`）はすべて消え、新しく作ったカードだけになります**。変更したいカードだけ渡すと他のカードは消えるため、残したいカードも含めた全リストを渡してください（テキストだけ変えたい場合は先に `get_script` で取得して必要部分だけ編集した配列を渡すと確実です）。`cards` と `selected` を同時に指定する場合、`selected` には**置き換え後の `cards` に存在するカードの `id`** を指定してください。
    - 成功すると `revision` が +1 されて保存されます（`generation` 更新時に `steps` や `seed` を `null` に戻せない制限については 5.3 参照）。

- **`delete_script`**（`destructiveHint: true`）
  - **引数**: `script_id`（**必須**・string・32 文字英数字）。
  - **戻り値**: `ok` (`true`)、`deleted_script_id` (string)、`name`（削除された台本の名前）。
  - **補足**: `projects/<script_id>.json` ファイル自体を削除します（パスのトラバーサル防止のため 32 文字英数字以外は拒否されます）。存在しない・壊れているファイルは `isError: true` になります。確認ダイアログはなく元に戻せません。`outputs/` 内の過去に生成された音声ファイルは削除されません。

##### 6.7 台本の一括合成とまとめ書き出し（2 ツール）

- **`synthesize_script`**
  - **引数**:
    - `script_id`（**必須**・string・32 文字英数字）
    - `ordinals`（任意・integer の配列・1 以上の整数・各値は 1〜カード枚数の範囲。**1 始まりのカード番号**で合成する対象を指定します。省略時は `text` が空でない全カード。配列内の重複は排除され、昇順に並べ替えて実行されます）
    - `generation`（任意・5.3 のオブジェクト・**今回の実行にだけ適用される一時上書き**。台本に保存された `generation` は書き換えません）
    - `save_results`（任意・boolean・既定 `true`）
    - `auto_export`（任意・boolean・既定は `settings.json` の `auto_export`）
    - `device`（任意・string・既定は `settings.json` の `device`）
    - `codec_decoder`（任意・string・enum `original` / `w768-48k` / `w384-48k`・既定は `settings.json` の `codec_decoder`）
  - **実行の流れと正確な挙動**:
    1. **事前検証（この段階で失敗すると 1 枚も合成せず `isError: true` で返ります）**:
       - 対象カードの `text` が空でないこと（`ordinals` 未指定なら空カードは先に除外されるので問題なく、`ordinals` を指定して空テキストの番号を入れると `Card N has empty text.` エラー）。
       - 対象カードに**登録済みの `voice_id`（ID 完全一致）が設定されていること**。`card.voice_id` が空または削除済みの ID なら `Card N: voice is not registered` で全体が `isError` になります（カード番号 1 つでも事前条件を外れると実行全体が始まりません）。
       - 声の `model` が有効で、参照音声ファイルが存在すること。
       - `effects` の値、`speed`（0.75〜1.5）、`silence`（0〜10）が有効な範囲であること。
       - `continuation: true` のカードは 1 枚目でないこと。かつ「**前のカード（`idx-1`）の生成済み音声ファイルが既にディスクに存在する**」か「**前のカードが今回の合成対象に含まれている**」こと（同じ実行対象に含まれていれば、実行時に直前のカードから続けて生成します）。
    2. **順次合成**: 対象カードを番号順に 1 枚ずつ合成します。使用するモデルは**そのカードの声に設定された `model`**（`voice.model`）で、`generation` 引数の上書きがあればそれを使います。
       - 辞書：台本の `dictionary_enabled` が `true` なら `config/reading_dictionary.json` を各カードのテキストに適用します。
       - 話し方：カードの `style_caption` が空なら声の `style` を使い、`effects` の感情・抑揚の指示があれば末尾に連結します。
       - 音声処理：`5.4` と同じ順序で音声効果・話速・終了無音を適用し、生 WAV は `outputs/internal/<run_id>/<カード番号2桁>.wav`（例 `01.wav`）に保存します。
       - **実行中の失敗は部分失敗として継続します**: 何らかの理由でカードの合成・後処理・ファイル書き込みに失敗しても、**残りのカードの処理を続行**します（失敗したカードは `failed` 配列に `{ordinal, error}` として記録されます）。
    3. **自動書き出し**: `auto_export` が `true`（既定は `settings.auto_export`）のとき、各カードの音声ができた時点で `settings` の保存先・ファイル名パターンで WAV をコピーします（ファイル名の `$連番$` にはカード番号が 3 桁ゼロ埋めで入ります。既存ファイルと重なる場合は `_001` 等のサフィックスが付きます）。書き出しに失敗しても音声自体はできているため `generated` に入り、`status` が `"生成完了・書き出し失敗"`・`export_error` に理由が入ります。
    4. **結果の保存（`save_results: true` のときのみ）**:
       - 台本 JSON に各カードの `result`（`path`・`raw_path`・`seed`・`record`・`exported`・`export_error`・`signature`）・`status`・`error` を書き戻して `projects/<id>.json` を更新し、`revision` を +1 します。台本の `generation` は引数で一時上書きしても**元の値のまま保持されます**。
       - 失敗したカードは `status` が `"失敗"`（キャンセル系なら `"停止"`）になり、`error` に理由が入ります（以前の `result` フィールドが残っていても `status` が `失敗` のためまとめ書き出しの対象外になります）。
       - **部分実行時の連鎖クリア**: `ordinals` で一部のカードだけ再生成した場合、**再生成したカードより後ろにある「未再生成の `continuation: true` カード」は前のカードの音声を前提に作られているため、その `result` をクリアして `status` を `未生成` に戻します**（`save_results` が `true` のときのみ行われます）。
  - **戻り値**: `ok` (bool・`failed_count == 0` のときのみ `true`)、`script_id`、`script_name`、`run_id`、`generated`（生成できたカードの配列。各要素は `{ordinal, card_id, status, path, raw_path, seed, device, exported, relative_path(任意), export_error(任意)}`）、`failed`（失敗したカードの配列。各要素 `{ordinal, error}`）、`generated_count` (int)、`failed_count` (int)、`results_saved` (bool, `save_results` の値)、`generation_overridden` (bool, `generation` 引数を指定したか)。
  - **重要な注意（呼び出し側のチェック）**: 一部カードが失敗しても **`isError` は `false`** で返ります。必ず戻り値の `ok` または `failed_count` を見て成否を判定してください。また**一時上書きした `generation` で生成した結果はシグネチャも上書き後の `generation` で計算されるため、台本の既定 `generation` と異なる場合は `export_bundle` や GUI のまとめ書き出しで「入力が変更されている」と判定されて拒否されます**（意図的な安全設計です。まとめたい場合は `update_script` で台本の `generation` を合わせるか、既定 `generation` で生成し直してください）。

- **`export_bundle`**
  - **引数**:
    - `script_id`（**必須**・string・32 文字英数字）
    - `format`（任意・string・enum `"wav"` / `"zip"`・既定 `"wav"`）
    - `gap_seconds`（任意・number・**0.0〜10.0**。セリフ間に挿入する無音の秒数。省略時は共通設定の **`settings.bundle_gap_seconds`**（初期値 0.0・GUI の「まとめWAVのセリフ間の無音」）を使います）
    - `out`（任意・string・出力先パス。拡張子がなければ `format` に応じて `.wav` または `.zip` が付きます。既定は `settings` の書き出しフォルダ（既定 `outputs/exports`）内の一意な名前 `bundle_<id先頭8桁>_<YYYYMMDD>_<ランダム8桁>.wav/.zip`）
  - **戻り値**: `ok` (`true`)、`script_id`、`format`、`gap_seconds` (float, 実際に使った秒数)、`duration_seconds` (float, **WAV のときのみ結合後の音声の長さ秒数・ZIP のときは `0.0` です**)、`path`、`relative_path`（root 配下の場合のみ）、`size_bytes` (int)、`item_count` (int, まとめたカード数)。
  - **まとめられる条件（`ready_bundle_items` のチェック）**:
    台本のうち**`text` が空でないすべてのカード**について、以下を満たしている必要があります（`ordinals` のような対象絞り込み引数はありません）。
    1. カードに設定された `voice_id` が現在も登録されている。
    2. `result` が存在し、`result.path` の WAV ファイルが実在する。
    3. `status` が `失敗`・`待機中`・`生成中` のいずれでもない。
    4. **現在のカードの入力内容から計算した `signature`（シグネチャ）が `result.signature` と一致する**（生成後にテキスト・話者・Style Caption・速度・無音・`effects`・`generation`・辞書適用後テキストなどを変更すると一致しなくなります）。
    - これらを 1 つでも満たさない非空カードがあると `Line <番号…> has no audio matching the current input. ...` の英語メッセージで `isError: true` になります。非空カードが 1 枚もない場合も `isError: true` です。戻り値の `item_count` は空カードを除いたまとめたカード数です。
  - **形式ごとの内容**:
    - **`format: "wav"`**: モノラル 24bit WAV 1 本に連結します。サンプルレートが異なるカードは先頭カードのサンプルレートに線形補間でリサンプルされます。各カード自身の `silence`（終了無音）はそのカードの WAV にすでに含まれており、それに加えて隣り合うカードの間に `gap_seconds` 秒の無音が挿入されます（合計の間は「前カードの終了無音 + `gap_seconds`」になります）。`out` に既存ファイルがあれば上書きします。
    - **`format: "zip"`**: 無圧縮（Stored）の ZIP を作成し、設定のファイル名パターンで各カードの WAV を格納します（重複する名前には `_001`・`_002`… の連番が付きます）。`settings.txt` が `true` なら、各 WAV と同名の `.txt`（UTF-8 BOM 付き・カードの元の `text`）も同時に格納します。`gap_seconds` に 0 より大きい値を指定するとエラーになります（ZIP 内の個別ファイルは編集されないためです）。

##### 6.8 読み辞書（3 ツール）

保存先は `config/reading_dictionary.json`（`{"単語": "読み", ...}` の JSON オブジェクト）です。GUI の読み辞書と同じファイルを共有します。

- **`list_dictionary`**（読み取り専用）
  - **引数**: なし。
  - **戻り値**: `entries`（`{"表記": "読み方", ...}` のオブジェクト・キー順はソート済みの BTreeMap 順）、`count` (int)。

- **`set_dictionary_entry`**
  - **引数**: `word`（**必須**・string・スキーマ上 1〜100 文字）、`reading`（**必須**・string・スキーマ上 1〜200 文字）。
  - **戻り値**: `ok` (`true`)、`word`（前後の空白をトリムした文字列）、`reading`（同様にトリム後）、`updated` (bool, **既に登録済みの単語を上書き更新した場合は `true`・新規追加なら `false`**)、`count` (int, 登録後の総件数)。
  - **補足・制約**: スキーマの文字数チェックを通った後、実行時に前後の空白をトリムします（前後の空白込みで `word` が 100 文字・`reading` が 200 文字を超えるとスキーマ段階で拒否されます）。トリム後に空になる場合、または内部に改行（`\n`）を含む場合、およびトリム後に文字数上限を超える場合は `isError` になります。

- **`delete_dictionary_entry`**（`destructiveHint: true`）
  - **引数**: `word`（**必須**・string・スキーマ上最小長 1）。
  - **戻り値**: `ok` (`true`)、`word`（削除したキー）、`count` (int, 削除後の総件数)。
  - **補足**: `word` は実行時にトリムされます。**指定したキーが登録されていない場合は `Dictionary entry not found: <word>` で `isError: true`** になります（存在しないキーを削除しても成功扱いにはなりません）。

##### 6.9 オプション設定（2 ツール）

保存先は `config/settings.json` です。戻り値は 5.6 に記載のとおり **`Settings` オブジェクトそのもの**（`ok` ラッパーなし）です。

- **`get_settings`**（読み取り専用）
  - **引数**: なし。
  - **戻り値**: `Settings` の全 20 フィールドを直接持つ JSON オブジェクト（`config/settings.json` を読み、値の検証・正規化を行ったもの）。

- **`update_settings`**
  - **引数**: 以下の 14 フィールドのうち **1 つ以上を指定**します（1 つも指定しない場合は `Provide at least one setting to update.` で `isError`）。

| 引数 | 型 | スキーマ・実行時の制約 | 既定値（初期設定） |
|---|---|---|---|
| `device` | string | `auto`・`gpu`・`cpu` またはデバイス名（64 文字以内の英数字と `_ . : -`） | `auto` |
| `codec_decoder` | string | enum `"original"` / `"w768-48k"` / `"w384-48k"` | `original` |
| `theme` | string | enum `"light"` / `"dark"` / `"system"` | `light` |
| `language` | string | enum `"Japanese"` / `"English"` / `"ChineseSimp"` / `"ChineseTrad"` / `"French"` / `"Spanish"` | `Japanese` |
| `ui_scale` | number | 0.8〜1.6 | `1.25`（既存の config に値があればその値） |
| `bundle_gap_seconds` | number | 0.0〜5.0 | `0.0` |
| `auto_export` | boolean | — | `true` |
| `custom_output` | boolean | — | `false` |
| `output_dir` | string | `custom_output` が true（引数で更新後の値）のとき、空欄か**絶対パス**である必要がある | `""` |
| `custom_pattern` | boolean | — | `false` |
| `pattern` | string | trim 後 1〜300 文字 | `$連番$_$話者名$_$日付$` |
| `txt` | boolean | — | `false` |
| `http_api_enabled` | boolean | GUI 起動時に HTTP API を自動開始するか | `false` |
| `http_api_port` | integer | 1024〜65535 | `9880` |

  - **戻り値**: 更新後の `Settings` オブジェクト本体（20 フィールド）。
  - **補足・重要な注意**:
    - 指定しなかったフィールドは `config/settings.json` の現在値を保持します。
    - **`language` を更新しても、起動中の MCP サーバーや GUI の表示言語は即座には変わりません**（GUI は次回起動時に反映します。また GUI を開いたままだと GUI 側の自動保存で上書きされることがあります。後述の「7.3 GUI との競合」を必ず読んでください）。
    - **`http_api_enabled` を `true` にしても、この MCP プロセスが HTTP サーバーを起動することはありません**（HTTP API を動かすには GUI で開始するか、別途 `irodori-rust.exe serve` を実行してください）。

#### 7. 使い方（ワークフロー・実例・GUI との併用）

##### 7.1 ワークフロー A：声を用意して 1 行の音声を作る（最短）

1. **初期化とモデルの確認**:
   - `get_status`（`{}`）を呼び、サーバーが応答し、`workspace_root` が期待する場所であること・`engine` に `error` が出ていないことを確認します。
   - `list_models` を呼び、使いたいモデルの `fetched` を確認します。`false` なら `download_model` を `{"model": "pdd-4"}` などで呼んで先にダウンロードしておくのが確実です（合成時に自動ダウンロードもされますが、事前ダウンロードの方が進捗とエラーを切り分けやすくなります）。
2. **声の準備（3 通り）**:
   - **手持ちの音声で声を登録**: `register_voice` を `{"name": "話者A", "audio_path": "<音声ファイルのパス>", "model": "pdd-4", "style_caption": "落ち着いた口調"}` で呼びます（音声は 1〜120 秒）。戻り値の `voice.id`（32 文字）を控えます。
   - **言葉で声をデザイン**: `design_voice` を `{"voice_caption": "明るく元気な女性の声", "model": "pdd-4", "candidates": 1, "generation": {"steps": 4}}` で呼び、戻り値の `candidates[0].relative_path` を `audio_path` に渡して `register_voice` を呼びます。
   - **既に登録済みの声を使う**: `list_voices` から使いたい `name` または `id` を選びます。
3. **音声の合成**:
   - `synthesize` を呼びます。`model` を省略すれば `voice` に指定した声のモデルが使われます（事前 DL 済みのモデルで効率よく回したい場合は声をそのモデルで登録しておくか、`synthesize` に `model` を明示します）。
   - リクエスト例（`tools/call` の 1 行）:

```json
{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"synthesize","arguments":{"text":"おはようございます。今日はいい天気ですね。","model":"pdd-4","voice":"<登録した声のid>","seed":42,"effects":{"volume":1.0},"out":"outputs/greeting.wav"}}}
```

   - 戻り値の `result.content[0].text` をパースして `path` を取得すれば、できあがった WAV の場所が分かります。

##### 7.2 ワークフロー B：複数話者の会話を台本にして 1 つの WAV にする

1. **話者ごとの声を登録**しておきます（各声の `id` を控える）。モデルは声ごとに設定でき、`synthesize_script` はカードごとにその声の `model` で合成します（話者 A を Q5_K、話者 B を PDD-4 にするなど、声ごとに異なるモデルを混在させられます）。
2. **`create_script` で台本を作成**します。例（3 話者の一部）:

```json
{"jsonrpc":"2.0","id":20,"method":"tools/call","params":{"name":"create_script","arguments":{"name":"3話者の会話テスト","dictionary_enabled":false,"cards":[{"text":"おはようございます！今朝は気持ちのいい朝ですね。","voice_id":"<声Aのid>","silence":0.3,"effects":{"joy":0.3}},{"text":"おはよう。今日も穏やかに過ごせそうだね。","voice_id":"<声Bのid>","silence":0.3}]}}}
```

   - `silence`（カードごとの終了無音）を 0.3 秒など入れておくと、セリフ同士がくっつかず聞きやすくなります。
3. **`synthesize_script` で一括合成**します:

```json
{"jsonrpc":"2.0","id":21,"method":"tools/call","params":{"name":"synthesize_script","arguments":{"script_id":"<手順2で得たscript_id>","auto_export":false}}}
```

   - `auto_export: false` を渡すと `outputs/exports/` に個別ファイルを自動コピーせず、内部生成の WAV だけをまとめの材料にします（個別 WAV も保存したい場合は省略して `settings.auto_export` に従わせます）。
   - 戻り値の `ok` が `true`・`failed_count` が `0` であることを確認します（`false` なら `failed` 配列の `error` を確認し、原因を直して `ordinals` で失敗した番号だけ再実行できます）。
4. **`export_bundle` で結合**します:

```json
{"jsonrpc":"2.0","id":22,"method":"tools/call","params":{"name":"export_bundle","arguments":{"script_id":"<script_id>","format":"wav","gap_seconds":0.2,"out":"outputs/conversation.wav"}}}
```

   - 戻り値の `path` に会話全体の WAV が出力されます。`gap_seconds` はカードごとの `silence` に加算される点に注意してください（上記例ならセリフ間は約 `0.3 + 0.2 = 0.5` 秒の間になります）。

**プログラムから MCP を直接叩く最小例（Python）**

MCP クライアントライブラリを使わず、標準ライブラリだけで動かす疎通確認コードです（`Popen` の `stdin` に 1 行ずつ書いて必ず `flush()` します）。

```python
import json, subprocess

exe = r"<Irodori-Rust-GUI フォルダのパス>\irodori-rust.exe"
p = subprocess.Popen([exe, "--mcp"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                     text=True, encoding="utf-8")

def rpc(req_id, method, params=None):
    msg = {"jsonrpc": "2.0", "id": req_id, "method": method}
    if params is not None:
        msg["params"] = params
    p.stdin.write(json.dumps(msg, ensure_ascii=False) + "\n")
    p.stdin.flush()
    while True:
        line = p.stdout.readline()
        if not line:
            raise RuntimeError("MCP server closed stdout")
        obj = json.loads(line)
        if obj.get("id") == req_id:
            return obj

rpc(1, "initialize", {"protocolVersion": "2025-06-18"})
p.stdin.write('{"jsonrpc":"2.0","method":"notifications/initialized"}\n')
p.stdin.flush()
tools = rpc(2, "tools/list")["result"]["tools"]
print("tools:", len(tools))

resp = rpc(3, "tools/call", {"name": "synthesize", "arguments": {
    "text": "これはテストです。", "model": "pdd-4", "out": "outputs/mcp_test.wav"
}})
res = resp["result"]
if res["isError"]:
    print("ERROR:", res["content"][0]["text"])
else:
    print("WAV:", json.loads(res["content"][0]["text"])["path"])

p.stdin.close()   # EOF を送って MCP サーバーを正常終了させる
p.wait(timeout=10)
```

- 上記の Python の `subprocess.Popen` の `stdin` は**パイプに溜まらないよう、リクエストを書くたびに `flush()` してください**（クライアント側がバッファを吐き出さずに `readline()` で待つと、双方が応答を待ち続けるデッドロックになります）。

##### 7.3 GUI と同時に使うときのファイル競合・注意（重要）

MCP サーバーは GUI とは独立したプロセスで、**メモリ上の GUI 状態を経由せずに直接ディスクのファイルを読み書きします**。GUI の自動保存機構との兼ね合いで、次の現象が起こります（コードの実装に基づく正確な仕様です）。

| 対象ファイル | 起こること（原因） | 安全な使い方 |
|---|---|---|
| `config/settings.json`（`update_settings`） | **GUI が開いたままだと設定変更が消えることがあります**。GUI は設定をメモリ上の `self.settings` に持っており、GUI 上でデバイスを変更したとき・「設定を保存」を押したとき・**台本の編集で自動保存が走ったとき（`last_project` を書き換えて `settings.json` を丸ごと保存するため）**に、GUI 側の古い設定をファイルに上書きします。また GUI はディスクの `settings.json` をリアルタイムには読み直しません。 | **設定を確実に変えるには、GUI を終了してから `update_settings` を実行し、次回 GUI 起動時に反映させてください。** |
| `projects/<id>.json`（`create_script`・`update_script`・`delete_script`・`synthesize_script`） | ① **GUI で開いているのと同じ台本 ID** を MCP で更新・削除しても、GUI はメモリ上の台本を保持し続けるため画面に反映されません。さらに GUI 側で 1 文字でも編集すると **GUI の自動保存（`autosave_project`）がディスクの台本を丸ごと上書き**し、MCP が書いた変更（テキスト修正・生成結果・状態）が消えます。② **GUI には保存済みの台本を一覧から選んで開く UI がなく**（起動時に `config/settings.json` の `last_project` を復元するだけです）、また **MCP のツールに `last_project` を変更する引数・ツールも存在しません**（`create_script` は `last_project` を書き換えません）。そのため `create_script` で新しく作った台本を GUI に表示させることは標準 UI のみではできません。 | **MCP での作業は GUI を閉じて行うのが最も確実です。** MCP で作った新規台本を GUI に表示させたい場合は、GUI を終了してから `config/settings.json` の `last_project` にその台本の `script_id` を書き込んで GUI を起動してください（起動中に外部から書き換えると GUI に上書きされます）。`last_project` に既にある台本を更新・合成しただけなら、GUI を再起動すればその内容が復元されます。 |
| `voices/index.json`（`register_voice`・`update_voice`・`delete_voice` 等） | GUI は起動時に声の一覧をメモリに読み込みます。そのため **GUI 起動中に MCP で声を追加・変更・削除しても、GUI の画面上の声一覧は更新されません**。さらにその状態で GUI で別の声の登録・削除・編集を行うと、GUI がメモリ上の古い声一覧で `voices/index.json` をまるごと上書きし、**MCP 側の変更が消える**ことがあります。 | **MCP で声を追加・変更・削除する場合は、GUI を終了してから行うか、作業後に GUI を再起動してください。** |
| `models/`（`download_model`・`delete_model`） | ダウンロード・削除はファイルに対して行われます。GUI が同じモデルを読み込み中だと、Windows ではファイルがロックされて削除に失敗することがあります。また両プロセスが同時に同じモデルをダウンロードすると `.partial` ファイルを共有して壊す危険があります。 | モデルのダウンロード・削除は **GUI 側でモデルをロード・ダウンロードしていない状態で行う**のが確実です（特に `delete_model` は GUI 終了後が安全です）。 |

- **まとめ（推奨する運用）**:
  - **エージェント（MCP）だけで一連の作業を行い、完成した WAV を受け取る使い方**（GUI は閉じておく）が最も確実です。
  - GUI も開いたまま使う場合は、GUI で開いている台本と同じ ID の台本を MCP で書き換えないこと、設定（`update_settings`）を MCP から変更しないこと、声の登録・削除を MCP で行ったら GUI を再起動することを守ってください。
  - 読み辞書（`set_dictionary_entry`・`delete_dictionary_entry`）は GUI が辞書を保存するのは GUI の「登録 / 更新」「削除」ボタンを押した時だけですが、GUI は起動時に読んだ辞書をメモリに持っているため、**MCP で辞書を変えても起動中の GUI の辞書には反映されず、GUI で辞書を編集すると上書きされます**。この点も声や設定と同様です。

##### 7.4 その他の制限・動作上の注意

- **VRAM（GPU メモリ）の二重使用**: MCP は GUI とは別の `speech.dll` インスタンスをロードします。GUI でモデルを読み込んでいる状態で MCP の `synthesize` などを実行すると、**同じ GPU 上にモデルが 2 つロードされて VRAM を二重に消費します**（不足すると合成エラーやモデルロード失敗の原因になります）。同時に使わない場合は `unload_model` を呼ぶか MCP プロセスを終了させてください。
- **モデルの自動ダウンロード**: `synthesize`・`synthesize_script`・`design_voice` は対象モデルが未取得だと自動で `download_model` を開始します（ダウンロードの進捗は MCP の応答では返りません。完了まで応答がないだけです）。**エージェントの無限リトライで何度もダウンロードが走らないよう、失敗時は原因（ネットワーク・ディスク容量・カタログ取得失敗）を調べてから再試行**してください。
- **HTTP API との違い**: GUI 内の HTTP API（`serve`）は 1 つのモデルエンジンを共有してリクエストを処理しますが、MCP サーバーは別プロセスのエンジンを使います。HTTP API の合成は `effects` や読み辞書を適用しませんが、**MCP の `synthesize` は `effects` を適用でき、`apply_dictionary: true` で辞書も適用できます**。
- **ファイルの後始末**: `synthesize` を `out` 指定で何度も呼ぶと、出力 WAV のほかに `outputs/internal/<run_id>/` に各回の生 WAV（`01.wav`）やエフェクト処理中間ファイルが残ります（GUI と同じ仕様で、自動削除の掃除機能は MCP にはありません）。`register_voice`・`replace_voice_audio` で置き換えられた古い参照音声や、`delete_voice` 後の `voices/<id>/` のファイルも残ります。
- **パストラバーサル対策の範囲**: 台本の読み書き・削除（`get_script`・`update_script`・`delete_script` 等）の `script_id` は **32 文字の半角英数字のみ**許可するため、`..` などで `projects/` の外のファイルを指定することはできません。一方、`audio_path`・`reference_audio`・`out`・`continuation_wav` は**任意の絶対パス・相対パスを指定できる**ため、エージェント（MCP クライアント）の権限で書き込める任意の場所にファイルを書き出せます（`out` の既存ファイル上書きには注意してください）。
- **プロセスの終了処理**: MCP サーバーは内部でスレッドプール等を持たずシングルスレッドでリクエストを処理します（合成時の CUDA/Vulkan 処理は `speech.dll` 内で行われます）。`unload_model` やプロセス終了（stdin を閉じる）をしないまま放置すると、モデルをロードしたまま VRAM を占有し続けます。

##### 7.5 トラブルシューティング（MCP 固有）

| 症状 | 原因（実装で想定されるもの） | 対処 |
|---|---|---|
| リクエストを送ったのに何も返ってこない（無限に待つ） | ① 送信した JSON に **`id` が付いていない**（通知扱いになるため応答しない・`tools/call` も実行されない）。② 1 行の末尾に改行（`\n`）を付けていない、または行が途中で分割されている。③ クライアント側が `flush()` せずパイプにデータが残っている。④ 前のリクエスト（モデルダウンロード・長い台本の合成）がまだ終わっていない（直列処理のため）。 | JSON-RPC の `id` を必ず付ける・1 メッセージにつき 1 行＋改行で書き込み `flush()` する・タイムアウトはダウンロードや一括合成を見込んで十分長く取る |
| `Content-Length` を付けて送っても応答がない／変な応答になる | 本サーバーは `Content-Length` ヘッダではなく**改行区切り JSON（NDJSON）**を期待しているため、ヘッダ行自体が JSON として解釈され `Parse error`（`id: null`）になります。同様に標準のヘッダ付き MCP stdio クライアントと直結する場合、プロトコル方式が合わないと正常に繋がりません。 | クライアントの設定・実装が改行区切りの JSON 入出力に対応しているか確認します。自作スクリプトの場合は 7.2 の Python 例のように 1 行ずつ読み書きしてください |
| `Unknown tool: ...`（JSON-RPC error `-32602`） | ツール名の綴り間違い・存在しないツールを指定している | `tools/list` で最新の 25 ツール名を取得して指定し直す |
| `isError: true` で `Missing required argument:` / `Unknown argument:` / `Unknown property:` | 必須引数の不足・スキーマにないキーの混入（`generation` や `effects`・`cards[]` の中の余計なキーも `additionalProperties: false` で拒否されます） | エラーメッセージ内のパス名のキーを修正・削除する。`tools/list` の `inputSchema` を参照する |
| `isError: true` で `Argument ... must be of type integer`（`null` を送った場合） | `generation` の `steps` 等に `null` を入れた | 該当キーを `generation` から削除する（省略すれば既定値になります。`null` は使えません） |
| `isError: true` で `Voice not found` / `ambiguous` / `Card N: voice is not registered` | 声の名前の綴り違い・同名の声が複数ある・`cards` に古い／削除された `voice_id` が入っている・声を登録していない | `list_voices` で `id`（32 文字）を取得し、`voice` 引数・カードの `voice_id` に `id` を指定する |
| `synthesize_script` が `isError: true` で何も生成しない | **事前検証**で失敗している（対象カードに未登録の `voice_id`・参照音声ファイルが存在しない・`ordinals` に空カードが入っている・1 枚目の `continuation`・continuation の元カードが未生成で今回の対象にも入っていない） | エラー文が示すカード番号の `voice_id` 割り当て（`update_script`）や `ordinals` の指定、前カードの生成状態を修正してから再実行する |
| `synthesize_script` が `isError: false` なのに `ok: false` / `failed_count` が 1 以上 | 実行は開始されたが、一部または全部のカードで合成・音声処理（FFmpeg 等）・ファイル書き込みに失敗した | 戻り値の `failed` 配列の `error` を読む。FFmpeg 不足・トークン上限超過（テキストを短く分割）・`duration_scale` が小さすぎて音声が短すぎる等を確認し、`ordinals` で失敗番号だけ再実行する |
| `export_bundle` が `Line ... has no audio matching the current input` で失敗する | 生成後にカードのテキスト・話者・設定を変更した・**台本の既定と異なる `generation` を一時上書きして合成した**・一部カードが未生成・古い形式（署名なし）で生成された | 問題の番号のカードを台本の現在の `generation` で再生成する（`synthesize_script` で全カードを既定設定のまま合成すると確実です） |
| 生成が遅い／意図しないモデルのダウンロードが始まる | モデルの既定が標準 v5 Q5_K（40 steps・重い）になっている・`design_voice` の `model` を省略した・声の `model` が未取得のモデルだった | モデルに `pdd-4`（4 steps）や `pdd-2`（2 steps）等を指定する。声ごとのモデルは `list_voices` で確認する。事前に `download_model` を済ませておく |
| `speech.dll` ロード失敗（`get_status` の `engine.error`・`list_devices` の `isError`） | ワークスペースルートの解決ミス・`runtime/speech/` の配置場所が違う・MCP を exe とは別の場所にコピーして `runtime` を持ってこなかった | クライアント設定の `command` に `runtime/speech` と同じ階層にある正規の `irodori-rust.exe` の絶対パスを指定するか、`env` に `IRODORI_ROOT`・`IRODORI_SPEECH_DIR` を正しく設定する |
| `update_settings` の変更が後から元に戻る | GUI を開いたままで、GUI の自動保存が `settings.json` を上書きした | GUI を閉じてから `update_settings` を実行する（7.3 参照） |

---

## 14. データの保存場所と環境変数

### 14.1 フォルダ構成

```text
Irodori-Rust-GUI/
├── irodori-rust.exe          実行ファイル（同梱）
├── runtime/speech/           speech.cpp バイナリ（speech.exe / speech.dll / ggml*.dll）
├── assets/fonts/             Zen Maru Gothic
├── licenses/                 サードパーティライセンス
├── models/                   GGUF モデル（ダウンロード先）
├── voices/
│   ├── index.json            登録話者一覧
│   └── <voice_id>/           参照音声 WAV・アバター PNG
├── projects/<project_id>.json  台本（カード・生成設定・結果）
├── config/
│   ├── settings.json         オプション設定
│   └── reading_dictionary.json  読み辞書
├── outputs/
│   ├── internal/<run_id>/    生成直後の WAV（01.wav, 02.wav... / voice_XX.wav）
│   └── exports/              自動書き出し先（既定）
├── temp/                     一時ファイル
└── cache/                    ログ用フォルダ
```

- 中国語表示用の Windows CJK フォント（Microsoft YaHei / Microsoft JhengHei）とアイコン用の Segoe UI Symbol は実行時に `%WINDIR%\Fonts` から読み込みます（アプリには同梱していません）。
- ポータブル運用: アプリを終了してフォルダごとコピーすれば、設定・話者・台本・モデルを移せます。
- モデル・出力・台本は `.gitignore` で Git 管理外です。
- 話者を削除しても `voices/<id>/` の参照音声・アバターは残ります（不要なら手動で削除してください）。

### 14.2 環境変数

| 変数 | 効果 |
|---|---|
| `IRODORI_ROOT` | ワークスペースルート（`runtime/speech`・`models` などの親）を上書き |
| `IRODORI_SPEECH_DIR` | `speech.dll` / `speech.exe` のあるフォルダを上書き |
| `IRODORI_FFMPEG` | 使用する `ffmpeg.exe` のパスを上書き |

環境変数が未設定の場合、実行ファイルの親フォルダから最大 5 階層上まで `runtime/speech/speech.dll` を探索します。

---

## 15. トラブルシューティング

| 症状 | 確認・対処 |
|---|---|
| `speech.cpp を初期化できません` / `Could not initialize speech.cpp` で GUI が起動しない | `runtime/speech/speech.dll` と `ggml*.dll` が exe と同じ構成で存在するか確認。フォルダを移動した場合は `runtime/speech` も一緒に置く |
| モデルのダウンロードに失敗する | ネットワーク、ディスク空き容量、`curl.exe` の有無を確認。`.partial` が残っている場合は再実行で再開。SHA-256 不一致時は `.partial` が削除されます。GUI の「モデル」タブ→更新で状態を再取得 |
| 生成しようとすると「未ダウンロード」エラー | モデルタブで該当モデルをダウンロードする（話者のモデルを確認）。CLI は自動ダウンロードを試みます |
| 実行機器が見つからない・CPU になる | トップバーの実行機器で明示指定（例: `Vulkan1`）。`irodori-rust.exe devices` で一覧を確認。Vulkan ドライバの更新を検討 |
| `音声生成に失敗しました` / `Audio generation failed` | エラー本文を確認。モデル未取得・参照音声が見つからない・トークン上限超過・生成上限での途切れが主な原因 |
| 「文章がモデルの処理上限（Nトークン）を超えています」 | カードを「長文を自動分割」するか手動で短く分割 |
| 「音声が生成上限で途切れました」 | 文章を短くするか分割する。`seconds` を指定している場合は長さを見直す |
| 続き生成でエラー | 前のセリフが生成済みか、その音声ファイルが残っているか確認。「すべて生成」で先頭から再生成する |
| 話速を変えたいがエラー | FFmpeg が必要です。`PATH` に `ffmpeg.exe` を置くか `runtime/ffmpeg/bin/ffmpeg.exe`、または `IRODORI_FFMPEG` を設定 |
| ボイスデザインで候補生成できない | モデルがダウンロード済みか、v5-MF 以外か、Voice Caption と名前が入力されているか確認 |
| 参照音声の登録でエラー | 1〜120 秒の音声か確認。非 WAV は FFmpeg が必要。2MB を超えるアバターはエラー |
| アバターが表示されない | PNG / JPEG か確認（WebP は非対応）。2MB 以内か確認 |
| まとめ音声で「対応する音声がありません」 | 表示された番号のセリフを再生成（入力変更・未生成・失敗・シグネチャなしのため） |
| 入力データ読み込みで「未登録の話者」 | その話者を登録し直すか、話者欄で別の話者を選択 |
| 試聴再生で音が出ない | Windows の既定再生デバイスと音量を確認（5.1ch 機器では SPDIF とスピーカーの選択にも注意）。再生は 16bit ステレオに変換して WASAPI で出力し、初期化失敗時は MCI にフォールバックします。別の再生が始まると前の再生は停止します |
| HTTP API に接続できない | GUI の設定で「API サーバーを開始」したか、または `serve` を起動しているか確認。ポート重複（既定 9880）に注意。`127.0.0.1` 以外にはバインドできません |
| HTTP API が 400 を返す | レスポンスの `error` を確認。`response_format` は `wav` / `pcm` のみ、`speed` は 0.75〜1.5、`stream=true` 時は `speed=1.0` のみ、voice 名は登録済みの名前/IDと完全一致が必要 |
| ストリーミングが途中で切れる | 2 句目以降の合成失敗で終了した可能性があります。非ストリーミングで再試行するか、句数を減らす |
| 古い結果がまとめ対象外・再生成が必要 | 仕様です（生成時入力のシグネチャが一致しないため）。再生成してください |
| 文字やUIが大きすぎてはみ出す | 「オプション設定」→「UIの表示倍率」を下げてください（100% / 110% / 125% / 150%）。モデルパスや書き出しパスは省略表示（ホバーで全体）になります |
| 中国語の文字が □ になる・欠ける | 中国語 UI には Windows の CJK フォントが必要です（簡体: Microsoft YaHei `msyh.ttc`、繁体: Microsoft JhengHei `msjh.ttc`）。無い場合は Zen Maru Gothic にフォールバックし、一部の文字が表示されないことがあります |
| MCP で応答が返らない・`Content-Length` を付けて `Parse error` になる | 本サーバーは **改行区切り JSON（1 行 1 JSON）** で、`Content-Length` フレーミングではありません。`id` のないリクエストは通知扱いとなり実行・応答ともに行いません。各行の送信後に flush が必要です（**13.3 の 4 節・7.2 節（Python サンプル）** を参照） |
| MCP が `isError: true` を返す・`synthesize_script` が `ok: false`・`export_bundle` がまとめを拒否する | スキーマ・実行エラーは `isError: true`、一部カードの失敗は `isError: false` のまま `ok: false`（`failed[]` に理由）。`export_bundle` はシグネチャ不一致のカードを拒否します。また GUI 起動中の MCP 設定・声・開いている台本の変更は GUI の自動保存で上書きされることがあります（**13.3 の 4.4・6.7・7.3・7.5 節** を参照） |

---

## 16. 制限・未実装（v0.1.0）

- HTTP API の `response_format` は `wav` / `pcm` のみです（FLAC / OGG / MP3 変換なし）。
- WebSocket ストリーミングはありません（HTTP chunked のみ）。
- 連続再生（プレイリスト自動再生）と「名前を付けて保存」音声ダイアログはありません。
- 保存済み台本を一覧から開く UI はありません（`last_project` の自動復元と「新規台本」のみ）。
- 旧バージョンで生成した結果（シグネチャなし）はまとめ音声の対象外です。
- 入力データの `dictionary_enabled` を GUI で切り替えるチェックボックスはありません（既定 true／読み込みデータの値を保持）。
- アバター画像は PNG / JPEG のみ対応（2MB 以内）です。
- HTTP API のストリーミングでは `speed` 変更（1.0 以外）は利用できません。
- HTTP API はカードの音声効果（音量・高さ・抑揚・ポーズ・喜び/怒り/悲しみ）を適用しません（GUI と CLI `synth` のみ）。
- 台本・生成結果・話者を削除する操作に確認ダイアログはありません（モデル削除・話者削除は即時実行）。
- 組み込み MCP サーバーは stdio トランスポート（改行区切り JSON-RPC）のみで、ツール呼び出しは順次処理されます。
- CLI のヘルプ・CLI 固有メッセージは日本語のみです（GUI は 6 言語対応）。
- 中国語 UI は Windows の CJK フォント（Microsoft YaHei / Microsoft JhengHei）に依存します。無い環境では Zen Maru Gothic にフォールバックし、一部の中国語文字が表示されない場合があります。

---

## 17. ライセンス・クレジット

- 本プロジェクト: **MIT License**（[LICENSE](../LICENSE)）
- 推論エンジン: **nyosegawa / speech.cpp v0.19.0**（MIT・GGML / Vulkan / CPU）
- モデル: **Aratako / Irodori-TTS-v5-Small・v5-Small-MF**（MIT）、**DeNA / Irodori-TTS-v5-Small-PDD-4step・PDD-2step**（MIT）、GGUF 変換 **sakasegawa**（MIT）
- フォント: **Zen Maru Gothic**（SIL OFL 1.1）。中国語 UI とアイコンは Windows のシステムフォント（Microsoft YaHei / Microsoft JhengHei / Segoe UI Symbol）を実行時に使用（同梱なし）
- 音声処理: **FFmpeg**（LGPL ビルドをシステムから利用）
- 依存クレート: `Cargo.lock` を参照

詳細は [licenses/THIRD-PARTY-NOTICES.md](../licenses/THIRD-PARTY-NOTICES.md) を参照してください。

### 注意

- 本人の明示的な同意のない声の複製・なりすまし、人をだます音声や誤情報の拡散は禁止されています。
- 生成物の利用は適用される利用条件と法令に従い、利用者の責任で行ってください。
