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

`irodori-rust.exe --mcp` で、AI エージェント操作向けの組み込み Model Context Protocol サーバー（stdio・改行区切り JSON-RPC 2.0）が起動します。GUI と同じワークスペースを共有し、25 ツールを公開します（クライアント設定と詳細は README の MCP 節を参照）。

- 状態: `get_status`, `list_devices`, `unload_model`
- モデル: `list_models`, `download_model`, `delete_model`
- 声: `list_voices`, `register_voice`, `update_voice`, `replace_voice_audio`, `delete_voice`, `design_voice`
- 音声合成: `synthesize`
- 台本・まとめ: `list_scripts`, `get_script`, `create_script`, `update_script`, `delete_script`, `synthesize_script`, `export_bundle`
- 読み辞書: `list_dictionary`, `set_dictionary_entry`, `delete_dictionary_entry`
- 設定: `get_settings`, `update_settings`

```json
{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"my-agent","version":"1.0"}}}
{"jsonrpc":"2.0","method":"notifications/initialized"}
{"jsonrpc":"2.0","id":2,"method":"tools/list"}
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"synthesize","arguments":{"text":"こんにちは。","model":"pdd-4","out":"outputs/hello.wav"}}}
```

- 結果は `result.content[0].text` に JSON テキストで返ります。ツール単位の失敗は `isError: true` とメッセージになります。
- 引数は `tools/list` の JSON Schema で検証されます（未知の引数・型違い・範囲外・不正な enum を拒否）。
- `synthesize` は GUI と同じ順序で音声効果・話速・終了無音・任意の辞書置換を適用します。`synthesize_script` は保存済み台本を合成し、結果と状態を台本 JSON に保存します。`update_script` の部分的な `generation` 指定は既存設定にマージされます。一部カードのみ生成した場合は、再生成されたカード以降の未再生成の続き生成結果をクリアし、古い音声のまままとめ書き出しされるのを防ぎます。
- MCP のエラーメッセージ（エンジン・音声処理・ストレージ層を含む）は英語で返ります。台本に保存される状態文字列は固定値（`完了`・`失敗` など）を維持し、`update_settings` の `language` は次回 GUI 起動時の UI 言語を変更します（起動中の MCP プロセスの文言は英語のまま）。
- モデル ID・別名は大文字小文字を区別しません（`Q5_K`・`q5_k`・`PDD4`・`pdd_4`・`v5-mf` 等）。`synthesize` は `out` に拡張子がないとき `.wav` を付けます。
- `synthesize_script` は `generation`（一部項目のオブジェクト）をその実行にだけ適用できます（台本の保存済み `generation` は変わりません。上書きした `generation` で生成した結果は台本既定値のシグネチャと一致しないため、GUI のまとめ書き出しでは設定を合わせて生成し直すまで対象外です）。各カードは話者のモデルで合成します。
- `export_bundle` は `gap_seconds`（0〜10 秒）で WAV 結合時にセリフ間の無音を挿入できます（`format: "zip"` では非対応）。省略時は設定の `bundle_gap_seconds`（初期値 0.0 秒）を使い、`0` を明示すれば挿入なしになります。
- `synthesize`・`design_voice`・`synthesize_script` で必要なモデルが未取得の場合は自動ダウンロードします。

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
