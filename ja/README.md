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

**Rust** で書かれた Windows 向けネイティブデスクトップ音声スタジオです。推論エンジンは **speech.cpp v0.19.0**（GGML / Vulkan / CUDA / CPU、MIT License）を `speech.dll` の C ABI 経由で呼び出します。NVIDIA GPU では同梱の CUDA ランタイム `runtime/speech-cuda/` を自動で使い（`CUDA0`・`GGML_CUDA_CUBLAS_COMPUTE_TYPE=bf16`）、それ以外は `runtime/speech/` の Vulkan/CPU ランタイムを使います。

**ドキュメント:** [使用解説書（日本語）](../md/USAGE.ja.md) ｜ [User Guide (English)](../md/USAGE.md) ｜ [Changelog](../md/changelog.md)

- 対応モデル（すべて MIT・厳選 9 種 — 各系統とも Q8_0 ではなく最大精度の非量子化フルサイズ F16 を選択可能）
  - 標準 v5（40 ステップ・**F16** / Q8_0 / Q5_K）— 言葉からの声作成・CFG 対応（F16 は非量子化フルサイズの最高精度版・約 2.75 GB）
  - 公式高速 v5-MF（4 ステップ・F16 / Q8_0）— 参照音声専用（F16 約 2.73 GB）
  - 高速 PDD-4（4 ステップ・F16 / Q8_0・DeNA 蒸留）— 言葉からの声作成・軽量デコーダ対応（F16 約 2.85 GB）
  - 超高速 PDD-2（2 ステップ・F16 / Q8_0・DeNA 蒸留）— 同上（F16 約 2.85 GB）
- 機能
  - **UI**: 6 言語（日本語 / English / 简体中文 / 繁體中文 / Français / Español）をオプション設定から即時切替・自動保存。UI の表示倍率（100 / 110 / 125 / 150%・即時反映）、Zen Maru Gothic 同梱＋中国語用に Windows の CJK フォントを利用
  - **音声作成**: 3 ペイン構成のスタジオエディタ（左ナビ・中央のセリフカード一覧＋インライン文章編集・右の選択セリフ用ツールパネル）、セリフごとの**話者ソース**（`登録済み話者` / `話者なし（自動）` / `声の説明から作成`。非話者ソースでは `モデル:` 選択と公式例 20 件付きの `声の説明（Voice Caption）` 欄を表示）、話し方（Style Caption・公式例文 24 件を UI 言語別に翻訳表示、ボイスデザインは公式例 20 件を同様に翻訳表示、適用するキャプション文は日本語）、右パネルの公式タグヘルパー（公式順の範囲タグ 7 ボタン＋`[...]`。範囲タグ内にカーソルがある状態で同じタグを押すと解除、別の範囲タグを押すと置き換え、「タグを外す」でカーソル位置のタグまたは選択範囲内のタグをまとめて削除。公式 `docs/tags.csv` からの頻度 tier 付き補完・タグ検査とヒント・公式のタグ付き例文 137 件のドロップダウン・公式仕様のタグ/キャプション解説）、続き生成、話速（FFmpeg atempo）、終了無音、全カード共通の生成設定（35 フィールド: CFG、steps、seed、`num_candidates` 1〜32、seconds、`duration_scale` 0.5〜2.0、`t_schedule_mode`（既定 `linear`／`sway`）、`max_seconds`、`max_ref_seconds`、`max_text_len`/`max_voice_len`/`max_style_len`、`trim_tail` と `tail_*` しきい値、`speaker_uncond_mode`、`speaker_kv_scale`/`speaker_kv_min_t`/`speaker_kv_max_layers`、`split_long_text` 既定 `true`）を右パネルに配置、長文の自動分割（モデルのトークン上限・1 パス最大秒数 60 秒を超える場合のみ、公式の引用符・小数点・スコープ考慮の境界と `normalize_text` で必要最小限に分割し、`seed + chunk_index` で 1 つずつ順番に生成、参照音声なしのときは 1 チャンク目から品質優先の話者アンカーを作成し、`chunk_pause_seconds` を挟んで 1 つの音声ファイルに結合。上限内は分割しない）は「すべて生成」横の「長文を分割・生成・結合」トグル（`long_split_enabled`・既定 `true`）と各カードの同ボタンで制御、完了カードのステージ別タイミング表示（ホバーで内訳）、台本の自動保存、自動書き出し
  - **声の登録・管理**: 手元の音声・動画ファイル（複数可）または **`.gguf` 声ファイル**からのクローン登録（**時間の上限なし**。1 クリップ 0.2 秒以上・合計 0.5 秒以上、15〜60 秒推奨）— `＋ ファイルを追加…` で複数フォルダから追加（重複は大文字小文字を区別せず除外）、音声・動画・`.gguf` のドラッグ＆ドロップ、パス直接入力＋`追加` と `すべてクリア`、ファイルごとの秒数と合計を表示する順番付きキュー（`↑` / `↓` / `×`）、CPU 上の `speech.exe voice` による `.gguf` 声のコンパイル（複数 WAV 参照・Speaker Inversion の `.speaker.safetensors` 埋め込み・`参照ラウドネス` の標準 −16 LUFS／カスタム LUFS／元の音量を維持）、Voices タブの「▶ 試聴」用に最大 15 秒の `preview.wav` を保存、1 件または複数ファイルでの参照音声の差し替え、言葉からのボイスデザイン（候補生成 → 選択して登録）、名前・モデル・話し方・**アバター画像**の編集、削除、**人声のみ抽出（BGM・音楽除去）の独立回路（GUI 既定 ON）**（Mel-Band-RoFormer 声モデルを ONNX Runtime の CUDA Execution Provider／CPU 自動切替で実行）。参照音声がコーデックの上限を超える場合は speech.cpp の 3000 フレーム／120 秒の参照上限に自動で収めます（無音区間の詰め込みと発話区間の選択により、アプリの上限は 119 秒／2975 フレーム）
  - **Speaker Inversion 学習（`学習` タブ）**: 手元の音声・動画から 1 回の実行でデータセットを作成（任意の Mel-Band-RoFormer 人声抽出 → Silero VAD で `1〜25 秒` のクリップに分割 → 任意の RE-USE ノイズ・残響除去を VAD 後に 32 本バッチ・`CUDA0` で実行 → ReazonSpeech v2 日本語文字起こしを 16 本バッチ）。右パネルでクリップと文字起こしを編集（有効化・試聴・削除・`データセット保存`／`全選択`／`全解除`）し、単体のネイティブ Rust `irodori-trainer.exe`（`trainer/` クレートからビルド — candle 0.11・safetensors・CUDA または CPU・Python 不要）で `.speaker.safetensors` 話者埋め込みを学習（トークン数・ステップ数・学習率・バッチサイズ・シード・任意の初期チェックポイント・途中保存対応）、完了時に `.gguf` 声として自動登録することも可能。GUI 専用（CLI・HTTP API・MCP に学習コマンドなし）
  - **LoRA 学習（`LoRA学習` タブ）**: 同一話者のデータセットで、凍結した v5 モデルへの LoRA アダプタ（対象プリセットは公式 `lora_target_modules` 表と同一: `diffusion_attn` = 12 ブロック × 15 attention テンソル = 180 対象、`diffusion_attn_mlp` = 216、`diffusion_full` = 365（AdaLN・タイムステップ MLP・in/out 投影）、`all_attn` = 360 モジュール = DiT attention 180 + 両潜在エンコーダの attention 2 × 8 × 5 = 80 + 学習済みテキスト／キャプションバックボーンの attention `attn.Wqkv`・`attn.Wo` 2 × 25 × 2 = 100、および残りの公式プリセット `speaker_attn_mlp`・`adaln`・`conditioning`・`all_attn_mlp`・`all_linear`・`pretrained_backbone_attn`・`pretrained_backbone_attn_mlp`。公式モジュール名に対する正規表現やカンマ区切りのサフィックス一覧も指定可能。PEFT の `lora_dropout` と `lora_bias`（`none`/`all`）に対応）と、任意で 36 テンソルすべての Duration Predictor を学習します。クリップごとの `voice_captions`／`style_captions` 候補リスト（`voice_probability_with_reference` 0.25 の識別ソース選択、`Voice: `／`Style: ` 接頭辞、voice と style で共有するキャプションバックボーン）、同一話者参照の動的サンプリング（25〜3000 フレームの複数クリップ連結 → スピーカーエンコーダ + 先頭に masked-mean サマリートークン）、公式の条件ドロップアウト（text/tag/speaker/voice/style 0.1、タグ付き行の style は 0.3、タグ剥がし 0.1）、公式の窓サンプリング（full 0.9 / start 0.1・1500 フレーム・750 フレーム超クリップの `length_repeat`）、マイクロバッチごとの層化 logit-normal 時刻サンプリング、`LengthGroupedSampler` バッチ（64 バッチ窓）、`(loss / accumulation).backward()`、公式 `optim.py` の最適化器（`adamw`、または 2 次元行列は `muon` でその他は AdamW。重み減衰ルールと、バックボーンのアダプタに `pretrained_text_encoder_learning_rate` 1e-5 を適用する公式パラメータグループ）、WSD 学習率スケジュール（warmup/stable/最小 LR 倍率）、公式準拠の検証（確率的な窓・時刻・ノイズ、train=False のデータセット意味論、検証用ドロップアウト。`valid_every` ステップごとと終了時）、および公式レイアウトのチェックポイント（最新周期 `checkpoint_NNNNNNN`・最良 `checkpoint_best_n` 件の `checkpoint_best_val_loss_*`・`checkpoint_final`。PEFT アダプタ、`config.json`、`irodori_lora_metadata.json`、再開用 `trainer_state.json`（公式 `save_checkpoint` 辞書スキーマ、テンソル本体は `trainer_state.bin`）を保存）を備えます。出力は公式の final checkpoint と同様に最終ステップの重みです。完了時には**マージ済み GGUF**（`models/lora/<名前>_lora.gguf` — ベースファイルへ LoRA デルタ `W + (α/r)·B·A` を FP32 で計算して元の dtype に書き戻し、学習済み `duration.*` テンソルと学習したバイアスを差し替え。メタデータ/トークナイザ/コーデックは無変更）と **PEFT 形式アダプタ**（`adapter_model.safetensors` + `adapter_config.json`）をデータセットの隣に出力し、マージ済みモデルはすべてのモデル選択欄に（`LoRA: <名前>` として）即座に現れます。GUI 専用（CLI・HTTP API・MCP に LoRA コマンドなし）
  - **長文処理とテキスト正規化**: 公式 `normalize_text`（タグを保持した記号・ダッシュ・括弧・NFKC・省略記号の規則）と公式の境界優先分割（外側の文末 > 引用内の文末 > 句読点 > 空白。小数点・送達タグ・スコープタグ・外側スコープを考慮）。品質優先の話者アンキング（1 チャンク目のみ、2〜12 秒のきれいな発話抜粋、10 ms フェード、ピーク 0.95 以下、CPU で `--keep-loudness` により 1 回だけコンパイルし、以降のチャンクは `cfg_scale_speaker <= 3.0`・`speaker_kv_scale = None` で再利用）。`chunk_pause_seconds`（既定 0.0 秒で直結、`0.30 s (公式)` プリセットで 3 ms コサイン境界フェード付き 300 ms）、`max_ref_seconds`、`max_seconds`（10 ms フェードアウトで打ち切り）、リクエストごとのトークン上限（`max_text_len` / `max_voice_len` / `max_style_len`）
  - **ローカル `.gguf` チェックポイント**: モデル選択欄横の `ローカル .gguf…`（音声作成・声の登録・声の編集）と CLI `--checkpoint`、HTTP API／MCP の `checkpoint`。ビルド済み `.gguf` 声ファイルは `speech.dll` へ直接渡します
  - **ステージ別タイミング**: `StageTiming`（`model_load`・`reference_prepare`・`synthesize`・`chunk_XX`・`anchor_voice`・`join_chunks`・`post_process`・`total`）を CLI `[timings]`・HTTP `X-Irodori-Timings`・MCP `timings_ms`・GUI カードの所要時間（ホバーで内訳）に表示
  - **モデル**: 9 モデル（フルサイズ F16 を含む）の一覧・取得状況・ダウンロード（Range 再開・進捗・SHA-256 検証）・削除。左メニュー下部の表示は `モデル: X / 9 種`（取得済み数 / 総数）で、ローカルファイルの確認によりリアルタイムに更新されます
  - **読み辞書**: キーボード操作で登録（表記欄で Enter → 読み方欄へ移動、両方入力済みならそのまま登録。読み方欄で Enter → 登録して次の入力へ。IME 変換中の Enter は無視。一覧の語をクリックすると読み込んで編集）。`config/reading_dictionary.json` の登録・更新・削除（タグ表記 `[...]` / `<soft>` は壊さず本文に適用。`<soft>…</soft>` 内の本文も置換対象）
  - **元に戻す／やり直し**: 入力スナップショット（カード・生成設定・辞書 ON/OFF）を最大 100 段。カードの生成結果・状態はカード ID ごとに復元。ツールバーのボタンと `Ctrl+Z` / `Ctrl+Y`（`Ctrl+Shift+Z`）
  - **入力済みデータの保存・呼び出し**: `irodori-input` v1 JSON（台本の入力だけを保存し、生成結果や音声パスは含めない）。未登録の話者は「未登録の話者」として保持し、話者を選び直せます。保存・読み込みダイアログの初期フォルダは `outputs/text` です（存在しなければ作成）。台本ツールバーの「保存」も `projects/<id>.json` に加えて `outputs/text/<台本名>.json` に保存します
  - **まとめ音声**: 生成済みセリフを順に結合した WAV または MP3 と、セリフごとの WAV（＋設定時は同名 TXT）を格納した ZIP を保存。現在の入力と一致しない（未生成・入力変更後）セリフがあると保存を拒否。設定の「まとめWAVのセリフ間の無音」（`bundle_gap_seconds`・0〜5 秒・既定 0.0）はまとめ WAV とまとめ MP3 のセリフ間に無音を挿入します（ZIP には適用されず、GUI と MCP で共通）。MP3 には詳細な音質設定があります（[MP3 出力と音質設定](#mp3-出力と音質設定)）
  - **音声の試聴再生**: 生成結果・登録話者の参照音声・ボイスデザイン候補を Windows WASAPI（16bit ステレオ変換・MCI フォールバック）で再生／停止
  - **ローカル HTTP API／ストリーミング**: GUI の設定画面から開始/停止、または `irodori-rust serve` で起動（`wav`・`pcm`・非ストリーミングの `mp3` 出力に対応）。すべてのリクエストに起動ごとの認証トークン（`Authorization: Bearer` または `X-Irodori-Token`）とループバック `Host`／ローカル `Origin` の検査が必要です（下記）
  - **MCP サーバー（エージェント操作）**: 組み込みの stdio Model Context Protocol サーバー（`irodori-rust.exe --mcp`）。モデル・声（クローン/デザイン/更新/削除）・台本・合成・まとめ書き出し・辞書・設定の 25 ツールを公開

## スクリーンショット

このページのスクリーンショットはすべて**日本語 UI**の画面です（言語は「オプション設定」→「言語 (Language)」で切り替えられます）。英語 UI の画面は[英語版 README](README.md)に掲載しています。

| メイン画面：「音声作成」タブ（エディタ・音声効果） | セリフの文章・話者・生成操作 |
|---|---|
| <a href="../md/images/ja/01-editor-effects.png"><img src="../md/images/ja/01-editor-effects.png" alt="音声作成タブと音声効果（日本語 UI）" width="500"></a> | <a href="../md/images/ja/02-editor-text.png"><img src="../md/images/ja/02-editor-text.png" alt="読み上げ文章・話者・生成ボタン（日本語 UI）" width="500"></a> |
| 上部バー（`Irodori-Rust v1.0.5`）・ウサギロゴのある左メニュー（`学習` を含む 7 ボタン）・中央の台本ツールバー（**まとめWAV保存…**・**まとめMP3保存…**・**まとめZIP保存…** と、チェックが入った **すべて生成** 横の **長文を分割・生成・結合** トグルを含む）・インライン編集できるセリフカード・右のツールパネル（`選択中：セリフ 1`）に表示された **話者ソース**（`登録済み話者`）・**話者**（`かわいい女の子（v5 Q5_K）`）・**話速**・**終了無音**・**話し方（Style Caption）** と公式例文・**前のセリフの続きとして生成**・**音声効果** の縦スライダー（音量・高さ・抑揚・短ポーズ）。 | 中央のセリフ一覧を **セリフ 2**・**セリフ 3** までスクロールした位置。各カードのインライン文章欄・推定長・**このセリフを生成**／**長文を分割・生成・結合** ボタンと、右パネルの選択セリフ設定・音声効果が写っています。 |

| 「声の登録・管理」タブ | 「モデル」タブ |
|---|---|
| <a href="../md/images/ja/03-voices.png"><img src="../md/images/ja/03-voices.png" alt="声の登録・管理タブ（日本語 UI）" width="500"></a> | <a href="../md/images/ja/04-models.png"><img src="../md/images/ja/04-models.png" alt="モデルタブ（日本語 UI）" width="500"></a> |
| 登録済みの声の一覧（図では 3 件・試聴／削除）と「新しい声を登録する」（名前・**ローカル .gguf…** 付きのモデル・話し方）のうち、**手元の音声・動画からクローン登録（複数可）** が開いた状態（**＋ ファイルを追加…**・**すべてクリア**・**追加** 付きのパス欄・選択中のファイル一覧（`選択中: 2 件（WAV合計 56.2 秒）`・`↑`／`↓`／`×`）・**参照ラウドネス**（`標準 (-16 LUFS)`）・**参照上限秒数（0以下で無制限）**・チェックが入った「人声のみ抽出（BGM・音楽を除去）」・「この音声で登録」ボタンが写っています）と、その下の「Speaker Inversion 埋め込み（.speaker.safetensors）から登録」・閉じたボイスデザインの折りたたみ。一覧で声をクリックすると「選択中の声を編集」が現れます。 | 9 種の MIT モデル（フルサイズ F16 を含む）の取得状況（ダウンロード済み／未取得）、サイズ、「ダウンロード」「削除」ボタンと保存場所。 |

| 「読み辞書」タブ | 「オプション設定」タブ |
|---|---|
| <a href="../md/images/ja/05-dictionary.png"><img src="../md/images/ja/05-dictionary.png" alt="読み辞書タブ（日本語 UI）" width="500"></a> | <a href="../md/images/ja/06-settings.png"><img src="../md/images/ja/06-settings.png" alt="オプション設定タブ（日本語 UI）" width="500"></a> |
| タグを壊さない表記→読み方の置換。キーボード操作の説明（`表記欄で Enter → 読み方欄へ…`）・**表記:**／**読み方:** 入力欄と **登録 / 更新** ボタン・登録済み 3 件（各 **削除** ボタン付き）。一覧の語をクリックすると入力欄に読み込んで編集できます。 | 「出力形式」を `MP3` に設定し、下部へスクロールした状態：**テキスト保存**（未チェック）・**まとめWAVのセリフ間の無音**（`0.00 s`）・**長文分割チャンク間の無音**（`0.00 s` と **`0.30 s (公式)`** ボタン）・**出力形式**（`MP3`）・展開された **MP3 音質設定** パネル（**ビットレート方式: VBR（可変ビットレート・推奨）**・**VBR 品質: 0**・**サンプリングレート: 元のサンプリングレートのまま**・**チャンネル数: モノラル（1ch）**・**ビットリザーバを使う** ON・**ジョイントステレオ** はモノラル指定のためグレー・MP3 の説明文）・**ローカル HTTP API** 欄（**GUI 起動時に API サーバーを自動開始（127.0.0.1 のみ）** 未チェック・ポート `9880`・**API サーバーを開始**／**API サーバーを停止**・`API サーバー停止中`・認証トークンの注記・エンドポイント行）・**設定を保存**／**モデルをメモリから解放** と実行機器の注記が写っています。言語・実行機器・軽量デコーダ・画面の配色・UI の表示倍率・自動書き出し・保存先・ファイル名パターンはスクロール位置より上にあります。 |

| 「学習」タブ（Speaker Inversion 学習） |
|---|
| <a href="../md/images/ja/07-train.png"><img src="../md/images/ja/07-train.png" alt="学習タブ（日本語 UI）" width="500"></a> |
| 左メニューの `学習` が選ばれた状態。中央ペインに **1. 学習素材（音声・動画）→ データセット自動作成**（`名前` `話者A`・`＋ ファイルを追加…`・`すべてクリア`・`既存データセットを開く…`・チェックの入った `人声のみ抽出（BGM・音楽を除去）`・`残ノイズ・残響除去（RE-USE）`・`VAD（発話分割）詳細設定`）と **3. Speaker Inversion 学習（.speaker.safetensors 生成）**（`モデル` `標準 v5（フルサイズ・F16）` と `ローカル .gguf…`・`話し方（Style Caption・任意）` `明るく落ち着いた声`・`トークン数` `16`・`学習ステップ数` `600`・`学習率 (lr)` `0.010`・`バッチサイズ` `4`・`シード` `0`・`継続学習用の初期 .speaker.safetensors（任意）`・`学習完了後に自動で話者登録する`・`学習を開始する`）、右パネル **2. クリップ＆文字起こし確認・編集** に `クリップ数: 6 件（有効 6 件 / 合計 125.7 秒）`（緑）・`データセット保存`／`全選択`／`全解除` と 6 件のクリップカード（`#1`〜`#6`・有効チェック・試聴・秒数・`×`・文字起こし欄）が写っています。 |

各画面の詳しい操作手順（同じ日本語 UI の画像つき）は **[使用解説書（日本語）](../md/USAGE.ja.md)** に掲載しています。

## ビルド

```powershell
git clone https://github.com/ussoewwin/Irodori-Rust-GUI.git
cd Irodori-Rust-GUI
cargo build --release
copy target\release\irodori-rust.exe .\irodori-rust.exe
```

ビルド済みの `irodori-rust.exe` をリポジトリ直下に同梱しています。ビルド要件: Rust 1.99+（`x86_64-pc-windows-msvc`）。`runtime/speech` と `runtime/speech-cuda`（speech.cpp v0.19.0 の Vulkan/CPU 版と CUDA 版）と `assets/fonts`（Zen Maru Gothic）はリポジトリに同梱済みです。NVIDIA GPU があり CUDA 13 のランタイム DLL（`cudart64_13.dll`・`cublas64_13.dll`・`cublasLt64_13.dll`）を `CUDA_PATH` または `%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v*\bin\x64` から見つけられる場合、アプリは `runtime/speech-cuda/` を自動選択し `CUDA0` で実行します（`GGML_CUDA_CUBLAS_COMPUTE_TYPE=bf16` を未設定時のみ自動設定）。AMD/Intel GPU や CUDA DLL が無い環境は従来どおり `runtime/speech/` の Vulkan/CPU 版を使います。 この CUDA ランタイムは CUDA で FlashAttention（`ggml_flash_attn_ext`）を有効にしており、行列積経路と比べて **6〜29% 高速**・60 秒入力でピーク VRAM が **約 698 MiB（約 17%）削減**（Vulkan 比では約 1.38 GiB 削減）を実測しています（速度と VRAM の実測値・VRAM 節約の解説は [md/vulkan-vs-cuda.ja.md](../md/vulkan-vs-cuda.ja.md) §11 を参照）。 v1.0.5 の CUDA ランタイムはさらに、ネイティブ CUDA の `GGML_OP_MAMBA1` カーネルとチャンク化 FP32 `im2col` ＋ cuBLAS TF32 `CONV_2D` を実装しており、RE-USE を `CUDA0` で直接実行できます（[v1.0.5 リリースノート](../md/release-notes-v1.0.5.md) の実測値: 5.68 秒・48 kHz 入力の RE-USE が旧スカラー Conv2D の `CUDA0` 4.080 秒・RTFx 1.39 → 新カーネルの `CUDA0` 1.497 秒・RTFx 3.79、`Vulkan1` 2.031 秒・RTFx 2.80、波形相関 0.99999975）。FFmpeg は話速変更・高さ変更（`rubberband`）・非 WAV 音声・動画入力（動画の音声トラック抽出）・人声分離の前処理・MP3 出力（`libmp3lame`）のときに使用し、`PATH` 上の `ffmpeg.exe` または `runtime/ffmpeg/bin/ffmpeg.exe` を探します。中国語表示では Windows のシステムフォント（Microsoft YaHei / Microsoft JhengHei）とアイコン用に Segoe UI Symbol を実行時に読み込みます（同梱なし）。

Speaker Inversion 学習と LoRA 学習（`学習` / `LoRA学習` タブ）を使うには、`trainer/` クレートからビルドした `irodori-trainer.exe`（`cd trainer && cargo build --release --features cuda`、CPU のみなら `--features cuda` を外す）を `irodori-rust.exe` と同じフォルダに置く必要があります（exe と同じフォルダと `trainer/target/release/` も探索）。リポジトリには含まれません。データセット作成には Silero VAD・ReazonSpeech v2・（RE-USE を有効にする場合は）RE-USE の GGUF を `models/` に置いてください。

## 実行

```powershell
# GUI（引数なし）
.\irodori-rust.exe

# CLI
.\irodori-rust.exe devices
.\irodori-rust.exe models
.\irodori-rust.exe pull irodori-tts-v5:q5_k
# フルサイズ（非量子化 F16）モデルのダウンロード（標準 v5 F16・約 2.75 GB）
.\irodori-rust.exe pull irodori-tts-v5:f16
.\irodori-rust.exe synth --model irodori-tts-v5:q5_k `
  --text "[calm, measured narration]こんにちは。今日はいい天気ですね。" `
  --seed 42 --out outputs/hello.wav

# 参照音声（ボイスクローン）
.\irodori-rust.exe synth --model irodori-tts-v5:q5_k --text "おはようございます。" `
  --ref-wav outputs/hello.wav --out outputs/clone.wav

# 動画ファイルからクローン（音声トラックを抽出・動画では人声抽出が既定 ON）
.\irodori-rust.exe synth --model irodori-tts-v5:q5_k --text "おはようございます。" `
  --ref-wav sample.mp4 --extract-voice --out outputs/clone_video.wav

# 続き生成
.\irodori-rust.exe synth --model irodori-tts-v5:q5_k --text "明日も晴れるといいですね。" `
  --continuation-wav outputs/hello.wav --original-text "こんにちは。今日はいい天気ですね。" `
  --out outputs/continuation.wav

# PDD-4（4 ステップ・言葉からの声作成）
.\irodori-rust.exe synth --model irodori-tts-v5-pdd4:q8_0 `
  --text "[cheerful, animated]おはようございます！" `
  --voice-caption "明るい声の若い女性" --style-caption "元気よく話す" --out outputs/pdd4.wav

# ローカル .gguf チェックポイントで 4 候補を生成（seed + 100000 * i）
.\irodori-rust.exe synth --model irodori-tts-v5:q5_k --checkpoint models\my\custom.gguf `
  --text "おはようございます。" --num-candidates 4 --out outputs\candidate.wav

# 複数の参照ファイルを CPU 上でまとめてコンパイルし、元の音量を維持
.\irodori-rust.exe synth --model irodori-tts-v5:q5_k --ref-wavs ref_a.wav ref_b.wav `
  --ref-normalize-db none --text "おはようございます。" --out outputs\multi_ref.wav

# 試聴再生（WASAPI / MCI フォールバック）
.\irodori-rust.exe play outputs\hello.wav

# ローカル HTTP API（127.0.0.1 のみ）
.\irodori-rust.exe serve --port 9880

# 組み込み MCP サーバー（stdio JSON-RPC・AI エージェント操作）
.\irodori-rust.exe --mcp
```

モデルは `models/` に保存されます。未取得のモデルは生成時に自動ダウンロードも試みます（進捗表示あり）。GUI の「モデル」タブから明示的にダウンロードするのが確実です。

### MP3 出力と音質設定

- **MP3 を選べる場所**:
  - GUI の **オプション設定 → 出力形式**（`config/settings.json` の `output_format`・初期値 `wav`・`mp3` を選択）が **自動書き出し**（および MCP `synthesize` の既定）の形式を決めます。
  - GUI のエディタツールバーには **まとめWAV保存…**（常に WAV）・**まとめZIP保存…**（常に WAV を格納した ZIP）に並んで **まとめMP3保存…** ボタンがあり、常に MP3 で保存します。
  - CLI `synth`: `--format mp3` または `.mp3` 拡張子の `--out` を指定します（`--format` を省略した場合、`--out out.mp3` の拡張子だけでも MP3 が選ばれます）。
  - HTTP API: `"response_format": "mp3"`（`stream: false` のときのみ）。
  - MCP: `synthesize` の `format: "mp3"`、`synthesize_script` の `output_format: "mp3"`（1 回だけ上書き）、`export_bundle` の `format: "mp3"`、または `update_settings` で `output_format: "mp3"` を設定します。
- **エンコーダ**: すべての MP3 出力に **FFmpeg（`libmp3lame` 搭載）** が必要です（`IRODORI_FFMPEG`・`runtime/ffmpeg/bin/ffmpeg.exe`・`PATH`・`C:\Program Files\ffmpeg\bin\ffmpeg.exe` を探す既存の検索と同じです）。FFmpeg または `libmp3lame` が無い場合は明示エラーになり、無言で WAV に切り替わることはありません。

MP3 音質設定（`config/settings.json` に保存。GUI では「出力形式」を `MP3` にするとパネルが表示されます。MCP `synthesize`・`export_bundle` と HTTP リクエストでは `mp3_*` 引数で 1 回ごとに上書きでき、CLI `synth` も `--mp3-*` フラグで上書きできます。どれも `settings.json` を書き換えません）:

| 設定（`settings.json` / MCP / HTTP） | GUI ラベル（日本語 UI） | 既定値 | 範囲・指定可能な値 | 効果 |
|---|---|---|---|---|
| `output_format` | 出力形式 | `wav` | `wav` / `mp3` | 自動書き出し・`synthesize` の既定の出力形式 |
| `mp3_mode` | ビットレート方式 | `vbr` | `vbr` / `cbr` / `abr` | VBR 可変（`-qscale:a`）・CBR 固定（`-b:a`）・ABR 平均（`-b:a` と `-abr 1`） |
| `mp3_bitrate_kbps` | ビットレート | `192` | 整数 `8`〜`320`（kbps） | `cbr`（固定）・`abr`（目標平均）で使用（`vbr` では未使用） |
| `mp3_vbr_quality` | VBR 品質 | `0` | 整数 `0`〜`9` | libmp3lame VBR 品質 `-qscale:a`。`0` が最高音質・`9` が最小サイズ |
| `mp3_sample_rate` | サンプリングレート | `0` | `0` または `48000` `44100` `32000` `24000` `22050` `16000` `12000` `11025` `8000` | `0` で元のサンプリングレートのまま・指定値でリサンプリング（`-ar`） |
| `mp3_channels` | チャンネル数 | `1` | `1` / `2` | `1` モノラル（`-ac 1`）・`2` ステレオ（`-ac 2`） |
| `mp3_bit_reservoir` | ビットリザーバを使う | `true` | boolean | ビットリザーバの有無（`-reservoir 1` / `0`） |
| `mp3_joint_stereo` | ジョイントステレオ | `true` | boolean | ジョイントステレオ（`-joint_stereo`）。**`mp3_channels` が `2` のときだけ**引数に含まれます |

CBR のビットレート段階と ABR の範囲は実際の出力サンプリングレートに依存します（黙って丸めず、許容値を並べた明示エラーで拒否します）:

| 実効サンプリングレート | 指定可能な CBR ビットレート（kbps） | ABR 目標ビットレートの範囲（kbps） |
|---|---|---|
| `48000`, `44100`, `32000`（`mp3_sample_rate` が 0 で元のレートが 32 kHz 以上のときを含む） | `32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320` | `32`〜`320` |
| `24000`, `22050`, `16000` | `8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160` | `16`〜`160` |
| `12000`, `11025`, `8000` | `8, 16, 24, 32, 40, 48, 56, 64` | `8`〜`64` |

- MP3 は Xing / LAME ヘッダ付きで出力されるため（FFmpeg 既定 `write_xing=true`）、**デコード後の長さは元の音声の長さと一致します**（エンコーダ遅延・末尾余剰がデコード時に除去されることを実測確認）。
- GUI の **まとめMP3保存…** と MCP `export_bundle`（`format: "mp3"`）は、先にカードを連結し（セリフ間に `bundle_gap_seconds` / `gap_seconds` の無音を挿入）、その音声を MP3 設定でエンコードします。

CLI での例:

```powershell
# VBR 品質 2 で MP3 出力（48 kHz のまま・モノラル）
.\irodori-rust.exe synth --model irodori-tts-v5-pdd4:q8_0 --text "MP3で保存します。" `
  --format mp3 --mp3-mode vbr --mp3-vbr-quality 2 --out outputs/hello.mp3

# CBR 192 kbps・44.1 kHz・ステレオで MP3 出力（.mp3 の --out だけでも MP3 が選ばれます）
.\irodori-rust.exe synth --model irodori-tts-v5-pdd4:q8_0 --text "CBRテストです。" `
  --out outputs/cbr192.mp3 --mp3-mode cbr --mp3-bitrate 192 --mp3-sample-rate 44100 --mp3-channels 2
```

## ローカル HTTP API

GUI の「オプション設定」→「ローカル HTTP API」から開始/停止できます（GUI 起動時の自動開始も設定可能）。CLI では `irodori-rust serve [--host 127.0.0.1] [--port 9880]`。**ループバック（127.0.0.1 / localhost / ::1）のみ**バインド可能です。

すべてのリクエストに、サーバー起動ごとに生成される認証トークンが必要です。`Authorization: Bearer <token>` または `X-Irodori-Token: <token>` を付けて送信してください。サーバー稼働中は **オプション設定 → ローカル HTTP API** にトークンが表示され（コピーボタンあり）、`irodori-rust serve` は起動時にトークンを出力します。トークンが無い・不一致の場合は HTTP 401 を返します。`Host` ヘッダはループバック（`127.0.0.1`・`localhost`・`[::1]`、ポート任意）のみ許可し、`Origin` ヘッダがある場合はローカルの `http://` オリジンのみ許可します（それ以外は HTTP 403）。トークンは起動ごとに変わり、設定ファイルには保存しません。

非ストリーミング応答には `X-Sample-Rate`・`X-TTS-Seed`・`X-Irodori-Timings`（`stage=ms,...`。`model_load`・`reference_prepare`・`synthesize`・`chunk_XX`・`anchor_voice`・`join_chunks`・`post_process`・`total`）が含まれます。

| メソッド | パス | 内容 |
|---|---|---|
| GET | `/healthz` `/health` | ヘルス JSON |
| GET | `/devices` | 実行機器一覧 |
| GET | `/v1/models` | 9 モデル（F16 を含む）の一覧・取得状況 |
| GET | `/v1/voices` | 登録話者一覧 |
| GET | `/` | エンドポイント概要（テキスト） |
| POST | `/v1/irodori/synthesize` | ネイティブ JSON リクエスト |
| POST | `/v1/audio/speech` | OpenAI 互換 JSON（`input` / `instructions` / `speed` 等） |

### リクエスト（JSON）

`/v1/audio/speech` は `input` を `text` の別名、`instructions` を `style_caption` の別名として受理します。`irodori` オブジェクト内のフィールドもトップレベルのフォールバックとして読みます。

| フィールド | 既定 | 説明 |
|---|---|---|
| `text` / `input` | 必須 | 読み上げ文章（1〜200,000 文字） |
| `model` | `irodori-tts-v5:q5_k` | 9 モデル ID（`irodori-tts-v5:f16` など F16 を含む）のいずれか、またはローカル `.gguf` パス（大小無視・別名: `f16`/`fp16`→標準 F16、`pdd-4`, `pdd_4`, `v5-mf`, `Q5_K`, `q8` など） |
| `checkpoint` | なし | ローカル `.gguf` チェックポイントのパス（`model` より優先） |
| `voice` / `voice_id` | なし | 登録話者の名前または ID（参照音声と話し方を流用） |
| `reference_audio` / `ref_wav` | なし | 参照音声・動画ファイルのパス（動画は音声トラックを抽出・プロジェクトルート相対または絶対）。配列で複数指定すると `ref_wavs` としてまとめてコンパイルされます |
| `ref_wavs` | なし | 複数の参照音声・動画・`.gguf` パスの JSON 配列（CPU 上の `speech.exe voice` で順に連結） |
| `ref_embed` | なし | Speaker Inversion 埋め込み（`.speaker.safetensors`）のパス |
| `ref_normalize_db` | なし | 参照音声コンパイル時の目標ラウドネス（LUFS）。`"none"` で元の音量を維持 |
| `extract_voice` | なし（種類で自動） | `voice` / `voice_id` を省略して `reference_audio` で直接クローンする場合の人声抽出（BGM・音楽除去）。省略時は動画ファイルなら `true`、音声ファイルなら `false`（登録話者の参照音声を使うときは省略時に人声抽出しません） |
| `voice_caption` | なし | 言葉からの声作成（参照音声とは併用不可・v5-MF では不可） |
| `style_caption` / `instructions` | なし | 話し方（Style Caption） |
| `continuation_wav` + `original_text` | なし | 続き生成 |
| `seed` | なし | シード（0〜2^53-1） |
| `steps` / `num_steps` | モデル既定 | ステップ数 |
| `seconds` | なし | 固定長（秒） |
| `duration_scale`, `cfg_scale_*`, `cfg_guidance_mode`, `cfg_min_t*`, `cfg_max_t`, `sway_coeff`, `t_schedule_mode`, `speaker_uncond_mode`, `speaker_kv_scale`, `speaker_kv_min_t`, `speaker_kv_max_layers`, `truncation_factor`, `rescale_k`, `rescale_sigma`, `trim_tail`（または `keep_tail`）, `tail_window_size`, `tail_std_threshold`, `tail_mean_threshold`, `max_seconds`, `split_long_text`, `max_ref_seconds`, `max_text_len`, `max_voice_len`, `max_style_len` | 既定値 | 生成設定（`duration_scale` 0.5〜2.0、`t_schedule_mode` 既定 `linear`／`sway`、`split_long_text` 既定 `true`、`trim_tail` 既定 `true`＝`keep_tail: false`、`max_seconds` 0.5〜60、トークン上限 1〜4096）。対象条件が空の CFG オプションは speech.dll へのリクエストから省略されます |
| `chunk_pause_seconds` | `settings.chunk_pause_seconds` | 0.0〜2.0。長文分割チャンク間の無音秒数（0.0 で直結、0.3 で公式既定） |
| `codec_decoder` | 設定値 | `original` / `w768-48k` / `w384-48k` |
| `device` | 設定値 | `auto` / `gpu` / `cpu` / デバイス名 |
| `speed` | 1.0 | 0.75〜1.5（FFmpeg atempo・**`stream=true` では未対応**） |
| `response_format` | `wav` | `wav`（48 kHz / 24-bit mono）・`pcm`（24-bit little-endian mono・ヘッダなし）または `mp3`（FFmpeg `libmp3lame`・`Content-Type: audio/mpeg`・非ストリーミングのみ） |
| `stream` | false | 句単位ストリーミング |
| `stream_format` | - | `framed`: 各チャンク先頭に 4 バイト big-endian 長を付与 |
| `mp3_mode` / `mp3_bitrate_kbps` / `mp3_vbr_quality` / `mp3_sample_rate` / `mp3_channels` / `mp3_bit_reservoir` / `mp3_joint_stereo` | `settings.json` の `mp3_*` | MP3 出力時の音質上書き（`response_format` が `"mp3"` のとき有効。トップレベルまたは `irodori` 内に指定可能）。範囲は [MP3 出力と音質設定](#mp3-出力と音質設定) を参照 |

### 例

```powershell
curl.exe -sS -X POST http://127.0.0.1:9880/v1/irodori/synthesize `
  -H "Authorization: Bearer <token>" `
  -H "Content-Type: application/json" `
  -d '{"text":"こんにちは。","model":"irodori-tts-v5-pdd4:q8_0","seed":42}' `
  -o out.wav

curl.exe -sS -X POST http://127.0.0.1:9880/v1/audio/speech `
  -H "Authorization: Bearer <token>" `
  -H "Content-Type: application/json" `
  -d '{"model":"irodori-tts-v5:q5_k","input":"おはようございます。","voice":"<登録話者名>","instructions":"明るく","response_format":"wav"}' `
  -o speech.wav

# MP3 出力（CBR 192 kbps・44.1 kHz へ変換）
curl.exe -sS -X POST http://127.0.0.1:9880/v1/irodori/synthesize `
  -H "Authorization: Bearer <token>" `
  -H "Content-Type: application/json" `
  -d '{"text":"こんにちは。","response_format":"mp3","mp3_mode":"cbr","mp3_bitrate_kbps":192,"mp3_sample_rate":44100}' `
  -o out.mp3
```

### ストリーミング

`"stream": true` で文章を句（`。！？!?；;`・改行・読点など）に分割し、1 句ずつ合成して逐次送出します。

- `response_format: "wav"`（既定）: `Transfer-Encoding: chunked`。最初のチャンクは RIFF ヘッダ付き（複数句のとき RIFF/data サイズは `0xFFFFFFFF` の不明長）、2 チャンク目以降は PCM24 フレームのみ。
- `response_format: "pcm"`: 全チャンクが PCM24 フレームのみ。
- `X-TTS-Segments` ヘッダに句数、`X-Sample-Rate` ヘッダに出力のサンプリングレート（既定 48,000 Hz）を返します。
- 句数は最大 128。`seconds` または `continuation_wav` と複数句の組み合わせは非ストリーミングを要求します（エラー）。
- 2 句目以降の合成に失敗した場合はストリームを終了します（初句の失敗は JSON エラーで返却）。
- `"response_format": "mp3"` は **`"stream": true` と同時に指定できません**（HTTP 400 `response_format 'mp3' is not supported with stream=true.` を返します）。無効な `response_format` は HTTP 400 `response_format must be 'wav', 'pcm' or 'mp3'.` になります。

## MCP サーバー（エージェント操作）

`irodori-rust.exe` には、AI エージェントがこのアプリをプログラムから操作・確認するための **Model Context Protocol (MCP)** サーバーが組み込まれています（実装: `src/mcp.rs`）。ツールを公開する **25 個のツール**を持ち、モデル管理、声の登録・編集・削除、ボイスデザイン、音声合成（1 行単位・台本全体）、まとめ音声（WAV / ZIP）書き出し、読み辞書、オプション設定をカバーします。

### 1. アーキテクチャと基本動作

- **トランスポート**: 標準入出力（stdio）のみ。**改行区切りの JSON-RPC 2.0（1 行に 1 つの JSON）**で通信します。`Content-Length` ヘッダ付きの MCP stdio フレーミングとは異なるため、対応するクライアント設定のもとで起動して使います。stdout には JSON-RPC の応答メッセージだけが書き出され、ログ等を stdout に混入させません（起動時の異常メッセージは stderr へ出力）。
- **独立プロセス**: `--mcp` で起動すると GUI を開かず、GUI 用のウィンドウ処理を行わない専用プロセスとして動作します（`speech.dll` 自体は `list_devices`・`get_status`・合成系ツールの実行時にロードされます）。GUI と MCP を同時に起動しても別プロセスとして共存できます。
- **ワークスペースの共有**: 設定（`config/settings.json`・`config/reading_dictionary.json`）、声（`voices/index.json` と `voices/<id>/`）、台本（`projects/<id>.json`）、モデル（`models/`）、書き出し先（`outputs/`）を **GUI・HTTP API と同じファイル群で共有**します。
- **エンジンの遅延初期化**: `speech.dll` とモデルは必要になったツール（`get_status`・`list_devices`・合成系）が呼ばれた時に初めてロードします。合成後はモデルをメモリに保持し続けるので、連続する合成は 2 回目以降モデルの再読み込みなしで行われます（別モデルに切り替えると前のモデルを解放して新しいモデルを読み込みます）。
- **ツール呼び出しは直列**: 1 つの MCP プロセスは届いた行を順番に処理します。合成やモデルダウンロードのような時間のかかるツールの実行中は、次のリクエストの応答は返りません（複数のリクエストを並行処理する方式ではありません）。
- **言語**: MCP モードではエラー・メッセージ系の文言（スキーマ検証・エンジン・音声処理・ストレージ層のメッセージ・新規台本の既定名など `t()` を通る文字列）を**英語固定**にしています（`config/settings.json` の `language` には影響されず、GUI の表示言語も変更しません）。例外は「保存データ用の日本語固定リテラル」と「モデルカタログの日本語文言」で、詳しくは **5.7（言語の内訳）** に記載します。

### 2. 起動・終了・環境変数

**起動方法**

次のいずれかで MCP モードになります（通常はクライアントの設定から `args: ["--mcp"]` を指定します）。

- 引数のどこかに `--mcp` が含まれる場合（`args.iter().any(|a| a == "--mcp")` で判定するため、`irodori-rust.exe devices --mcp` のように他の引数と一緒に置いても MCP モードになります）
- 第 1 引数が `mcp` の場合（`irodori-rust.exe mcp`）

**環境変数**

| 環境変数 | 用途 | 未設定時の既定 |
|---|---|---|
| `IRODORI_ROOT` | ワークスペースのルート（`config/`・`voices/`・`projects/`・`models/`・`outputs/` の親）を指定 | exe の場所・カレントディレクトリから上位 5 階層まで `runtime/speech/speech.dll` を探し、見つからなければ exe のあるフォルダ |
| `IRODORI_SPEECH_DIR` | `speech.dll` / `speech.exe` のあるフォルダを指定 | NVIDIA の CUDA デバイスが利用可能なら `<ルート>/runtime/speech-cuda`、そうでなければ `<ルート>/runtime/speech` |

- モデルの保存先は `<ルート>/models/` です（`speech.exe` のカタログ取得時に環境変数 `SPEECH_MODEL_DIR` へ `<ルート>/models` を渡して解決します）。ダウンロードの実体は `curl.exe` で行います（`C:\Windows\System32\curl.exe` → `C:\Program Files\Git\mingw64\bin\curl.exe` の順に存在確認し、なければ `PATH` 上の `curl.exe` を使います）。
- 起動前に必ずワークスペースの必要フォルダ（`config`・`voices`・`projects`・`models`・`temp`・`outputs`・`cache` 等）を作成します。ここで失敗すると MCP ループに入る前にエラーを stderr（`エラー: ...`）へ出力して終了コード `1` で終了します。

**終了方法**

- クライアントが**標準入力を閉じる（EOF）**と、行の読み取りループを抜けて正常終了します（終了コード `0`）。
- 空行は読み飛ばされます。JSON として解析できない行が来てもサーバーは終了せず、次の行の処理を続けます。

### 3. MCP クライアントへの登録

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

### 4. 通信プロトコルの仕様

#### 4.1 メッセージ形式とリクエスト ID の扱い

- 1 行に 1 つの JSON 値を送ります。JSON 配列による**バッチリクエスト**も受け付けます（配列内の各要素への応答を配列で返します。応答が 1 つもないバッチ＝通知のみの配列では応答を返しません）。
- `jsonrpc` フィールドは `"2.0"` 必須です。欠けている・`"2.0"` 以外・オブジェクトでない行には `id: null` でエラー `-32600` を返します。
- `id` を持つメッセージをリクエストとして処理し、同じ `id` をそのまま返します（文字列・数値を使えます）。
- **`id` を持たないメッセージはすべて通知として扱い、メソッド実行も行わず応答も返しません**。特に `{"jsonrpc":"2.0","method":"tools/call","params":{...}}` に `id` を付け忘れると**ツールは実行されず何も返らない**ので注意してください。
- `notifications/` で始まるメソッド（`notifications/initialized` や `notifications/cancelled` 等）は `id` の有無にかかわらず常に無視します（実行も応答もありません）。

#### 4.2 対応メソッド一覧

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

#### 4.3 `initialize` の応答とプロトコルバージョン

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
      "version": "1.0.5"
    },
    "instructions": "Irodori-Rust-GUI MCP server for local Irodori-TTS v5 speech synthesis. ..."
  }
}
```

- `capabilities.tools.listChanged` は `false` です（実行中にツール一覧は変わらないため、`notifications/tools/list_changed` は送信しません）。`resources` や `prompts` の capability は宣言していません。

#### 4.4 ツール結果とエラーの 2 種類の形式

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

### 5. 共通データ型・共通の規則

#### 5.1 パスの指定と `relative_path` の扱い

- `audio_path`・`out`・`reference_audio`・`continuation_wav` などのパス文字列は、**絶対パス**、または**ワークスペースルート（`IRODORI_ROOT` で決まる `root`）を基準とした相対パス**（例: `outputs/hello.wav`）を指定できます。相対パスには区切り文字 `\` または `/` を使えます。
- 戻り値の `path` は**絶対パス文字列**（Windows では区切りが `\` のものと、コード内で `/` を使った結合のものが混在することがあります）です。
- `relative_path`（フォワードスラッシュ `/` 区切りの相対パス）は、**出力先のパスがワークスペースルートの配下にある場合だけ**付加されます。`out` 等でルート外の絶対パスを指定した場合、`relative_path` キー自体は存在しません。`path` が空文字（未ダウンロードでカタログにパスが無いモデルの `list_models`）のときも `relative_path` は付きません。

#### 5.2 モデルの指定（`model` 引数）

`model` を受け取る引数はすべて、**大文字小文字を区別せず**、正規 ID・下記の別名のいずれかで指定できます（`models::map_model_alias` が HTTP API と共通で処理します）。

さらに、すべての `model` 引数は**ローカル `.gguf` ファイルのパス**（絶対パス、またはワークスペースルート基準の相対パス）も受け付けます。パスは小文字化・別名変換されず、そのまま使われます。`checkpoint` 引数を持つツールでは `checkpoint` が `model` より優先されます。

| 正規モデル ID（戻り値の `model` にはこの ID が入る） | 受け付ける別名（すべて大小無視） |
|---|---|
| `irodori-tts-v5:f16`（**フルサイズ・最大精度**） | **`f16`・`fp16`・`full`・`fullsize`**（正規 ID も `IRODORI-TTS-V5:F16` など大小無視で可） |
| `irodori-tts-v5:q8_0` | `q8`・`q8_0`（正規 ID `irodori-tts-v5:q8_0` も可） |
| `irodori-tts-v5:q5_k`（既定モデル） | `q5_k`・`q5`・`v5`・`default`・`irodori`・`irodori-tts-v5`・`irodori-tts-v5-small` |
| `irodori-tts-v5-mf:f16` | 正規 ID のみ（`irodori-tts-v5-mf:f16`・大小無視） |
| `irodori-tts-v5-mf:q8_0` | `mf`・`v5-mf`・`irodori-tts-v5-small-mf`（旧 `irodori-tts-v5-mf:q4_k`・`:q5_k` は `:q8_0` に正規化） |
| `irodori-tts-v5-pdd4:f16` | 正規 ID のみ（`irodori-tts-v5-pdd4:f16`・大小無視） |
| `irodori-tts-v5-pdd4:q8_0` | `pdd-4`・`pdd4`・`pdd_4`・`pdd-4step`・`pdd-4-step`・`irodori-tts-v5-small-pdd-4step` |
| `irodori-tts-v5-pdd2:f16` | 正規 ID のみ（`irodori-tts-v5-pdd2:f16`・大小無視） |
| `irodori-tts-v5-pdd2:q8_0` | `pdd-2`・`pdd2`・`pdd_2`・`pdd-2step`・`pdd-2-step`・`irodori-tts-v5-small-pdd-2step` |

- **F16（`:f16`）は正式な選択モデルであり、`q8_0` に置き換えられません**。旧 `irodori-tts-v5:q4_k` は `q5_k` に、旧 `v5-mf:q4_k`・`v5-mf:q5_k` は `v5-mf:q8_0` に正規化されます（互換のための残存変換のみ）。モデル ID の大小無視は GUI の保存 ID・CLI（`pull`／`synth --model`）・HTTP API・MCP で共通です（`normalize_model_id` が小文字化して比較します）。
- 別名・正規 ID のいずれにも一致しない文字列はエラーになります（実際のメッセージ例: `Unknown model '<入力>'. Available models: irodori-tts-v5:f16, irodori-tts-v5:q8_0, irodori-tts-v5:q5_k, irodori-tts-v5-mf:f16, irodori-tts-v5-mf:q8_0, irodori-tts-v5-pdd4:f16, irodori-tts-v5-pdd4:q8_0, irodori-tts-v5-pdd2:f16, irodori-tts-v5-pdd2:q8_0`）。**CLI の `pull` や `synth --model`、HTTP API・MCP の `model` 引数は共通のリゾルバ（`models::map_model_alias`）を通るため、どこでも `f16` や `:f16` を指定できます**。

#### 5.3 生成設定オブジェクト（`generation`）

ツールの `generation` 引数は、下記のフィールドを持つ**一部だけを指定する JSON オブジェクト**を受け付けます。全ツールの `generation` スキーマに `additionalProperties: false` が付いているため、表にないキーは拒否されます。

| フィールド | 型 | 範囲 | デフォルト（`Generation::default()`） |
|---|---|---|---|
| `steps` | integer | 1〜120 | キー省略で未指定（モデル既定：標準 v5（F16 / Q8_0 / Q5_K）は 40、v5-MF / PDD-4（F16 / Q8_0）は 4、PDD-2（F16 / Q8_0）は 2） |
| `duration_scale` | number | 0.5〜2.0 | `1.0` |
| `seed` | integer | 0〜9007199254740991（2^53−1） | キー省略でランダム（戻り値の `seed` に実際に使われた値が入ります） |
| `num_candidates` | integer | 1〜32 | `1`（候補 `i` は `seed + 100000 * i`。`synthesize` 参照） |
| `cfg_scale_text` | number | 0〜10 | `3.0`（標準 v5 のみ有効） |
| `cfg_scale_speaker` | number | 0〜10 | `5.0`（標準 v5 のみ。話者条件が無い場合は speech.dll へのリクエストから省略） |
| `cfg_scale_voice` | number | 0〜10 | `3.0`（標準 v5 のみ。内部では `cfg_scale_voice_caption` として渡され、`voice_caption` が空なら省略） |
| `cfg_scale_style` | number | 0〜10 | `5.0`（標準 v5 のみ。内部では `cfg_scale_instructions` として渡され、Style Caption が空なら省略） |
| `cfg_scale_tag` | number | 0〜10 | `5.0`（標準 v5 のみ） |
| `cfg_guidance_mode` | string | `"independent"` / `"alternating"` | `"independent"` |
| `cfg_min_t` | number | 0〜1 | `0.5` |
| `cfg_max_t` | number | 0〜1 | `1.0` |
| `cfg_min_t_voice` | number | 0〜1 | `0.7`（`voice_caption` が空なら省略） |
| `cfg_min_t_style` | number | 0〜1 | `0.7`（Style Caption が空なら省略） |
| `cfg_min_t_tag` | number | 0〜1 | `0.7` |
| `t_schedule_mode` | string | `"linear"` / `"sway"` | `"linear"`（`sway_coeff = 0.0` の均等グリッドを送ります） |
| `sway_coeff` | number | -1〜1.5 | `-1.0`（`t_schedule_mode` が `"sway"` のときだけ送ります） |
| `seconds` | number | 0.5〜60 | キー省略で自動長さ |
| `max_seconds` | number | 0.5〜60 | キー省略でモデルの 1 パス上限（60 秒）。指定すると自動分割を無効化し、出力を 10 ms コサイン フェードアウトで打ち切ります |
| `split_long_text` | boolean | — | `true`（モデル上限を超えるテキストを自動分割） |
| `max_ref_seconds` | number | 有限値。`<= 0` で上限解除 | キー省略で参照音声の長さ上限なし |
| `max_text_len` | integer | 1〜4096 | キー省略でモデルの `max_text_tokens` 上限（指定値はモデル上限にクランプ） |
| `max_voice_len` | integer | 1〜4096 | キー省略で `256` |
| `max_style_len` | integer | 1〜4096 | キー省略で `256` |
| `speaker_uncond_mode` | string | `"mask"` / `"noise"` | `"mask"` |
| `speaker_kv_scale` | number | 0.01〜10 | キー省略でモデル既定（話者条件があるときだけ送信） |
| `speaker_kv_min_t` | number | 0〜1 | キー省略で speech.cpp 既定（`0.9`。`speaker_kv_scale` 指定時のみ送信） |
| `speaker_kv_max_layers` | integer | 1〜12 | キー省略で speech.cpp 既定（`12`。`speaker_kv_scale` 指定時のみ送信） |
| `truncation_factor` | number | 0.01〜10 | キー省略でモデル既定 |
| `rescale_k` | number | 0.01〜100 | キー省略で無効 |
| `rescale_sigma` | number | 0.01〜100 | キー省略で無効 |
| `trim_tail` | boolean | — | `true`（speech.dll の `keep_tail = !trim_tail` に対応） |
| `tail_window_size` | integer | 1〜1500 | `20` |
| `tail_std_threshold` | number | 1e-6〜10 | `0.05` |
| `tail_mean_threshold` | number | 1e-6〜10 | `0.1` |

**条件付き CFG 送信**: `engine::build_options` は条件が存在するときだけ条件固有のオプションを送ります — `cfg_scale_speaker`・`speaker_uncond_mode`・`speaker_kv_scale`・`speaker_kv_min_t`・`speaker_kv_max_layers` は話者参照があるときのみ、`cfg_scale_voice_caption` / `cfg_min_t_voice_caption` は `voice_caption` が非空のときのみ、`cfg_scale_instructions` / `cfg_min_t_instructions` は Style Caption が非空のときのみです。条件が無いオプションは speech.cpp のエラーにせずリクエストから省略されます。

- 追加の条件（範囲チェックの後の `Generation::validate()` で判定）:
  - `duration_scale` は 0.5〜2.0 の有限値、`num_candidates` は 1〜32 である必要があります。
  - `t_schedule_mode` は `linear` / `sway`、`speaker_uncond_mode` は `mask` / `noise` のみ有効です。
  - `cfg_min_t` が `cfg_max_t` を超えるとエラーです（`Condition start must not exceed the end.`）。
  - `cfg_guidance_mode` が `"independent"` でも `"alternating"` でもない場合はエラーです（スキーマの `enum` でも拒否されます）。
  - `rescale_k` と `rescale_sigma` は**両方指定**する必要があります（どちらか一方だけ指定すると `"Specify both rescale fields."` のエラーになります）。
  - `max_seconds` 0.5〜60、`tail_window_size` 1〜1500、`tail_std_threshold` / `tail_mean_threshold` 1e-6〜10、トークン上限 1〜4096、`speaker_kv_min_t` 0〜1、`speaker_kv_max_layers` 1〜12 の範囲チェックがあります。
  - CFG 系のパラメータは **標準 v5（`irodori-tts-v5:f16`・`q8_0`・`q5_k`）でのみモデルに渡され**、v5-MF・PDD-4・PDD-2 では無視されます（モデル側の仕様）。エラーにはなりません。
- **`null` は受け付けられません**。`steps`・`seed`・`seconds`・`rescale_k` などに `null` を送るとスキーマ検証で拒否されます（例: ``Argument `generation.steps` must be of type integer``）。「未指定（既定）」にするには**そのキー自体を `generation` に入れない**方法のみです。
- このため `update_script` の `generation`（部分マージ）では、既に設定されている `steps` や `seed` を後から「未指定（`null`）」へ戻すことはできません（値を別の整数に変更するか、台本を作り直してください）。

#### 5.4 音声効果オブジェクト（`effects`）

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

#### 5.5 カード入力オブジェクト（`create_script`・`update_script` の `cards` 要素）

`cards` は **1〜1000 要素の配列**です（空配列・1001 要素以上はスキーマで拒否されます）。

| フィールド | 必須 | 型・制約 | 省略時の既定 |
|---|---|---|---|
| `text` | **必須** | string（最大 100,000 文字）。インラインタグは英語の小文字で書き、読み上げられません: 自由記述 `[...]` は delivery タグ（後続の話し方。2〜3 語をカンマ区切り。例 `[calm, measured narration]`・`[shy, breathy]`）または event タグ（その位置の音。例 `[soft inhalation]`・`[pause]`・`[sharp gasp]`・`[soft breathy giggle]`）、範囲タグは公式 7 種 `<whisper>` `<emphasis>` `<soft>` `<fast>` `<slow>` `<stress>` `<forceful>`（囲んだ本文に適用・入れ子可・内側に `[...]` 可・開始タグを閉じない場合は残り全文に適用）。範囲タグの誤りは `tag_issues` で警告（警告のみで生成は可能）。空文字 `""` は作れますが、空カードは合成・まとめ書き出しの対象外（`ordinals` で明示指定するとエラー） | （なし） |
| `id` | 任意 | 32 文字の英数字（半角英数字以外・32 文字以外はエラー） | ランダムな 32 文字の 16 進 ID を自動生成 |
| `voice_id` | 任意 | string。登録済みの声の **ID（32 桁の文字列）または完全一致の名前**を指定すると、内部で正規の ID に解決して保存されます。同名の声が複数いる場合は名前指定ではエラーになります（ID を指定してください） | `""`（未割り当て） |
| `speaker_mode` | 任意 | `"voice"`（登録済み話者・既定）/ `"none"`（話者なし・自動）/ `"voice_caption"`（`voice_caption` からボイスデザイン） | `"voice"` |
| `model_id` | 任意 | string。`speaker_mode` が `"none"` または `"voice_caption"` のときに使うモデル ID・別名・ローカル `.gguf` パス（`"voice"` では無視） | `""`（空なら既定モデル） |
| `voice_caption` | 任意 | string（最大 2000 文字）。`speaker_mode` が `"voice_caption"` のときに使う Voice Caption（声デザイン対応モデルのみ。v5-MF では拒否） | `""` |
| `style_caption` | 任意 | string（最大 2000 文字・`trim` しません）。Style 層（どう話すか: 感情・態度・速さ・音量・抑揚・明瞭さ。どの話者ソースとも併用可）。公式例文（日本語）: `落ち着いた、淡々としたナレーション。中程度の速度と音量を保ち、明瞭に、一定のリズムで語る。` / `明るく親しみやすい、快活な話し方。弾むようなリズムで抑揚を豊かに使い、最後は丁寧に結ぶ。`（公式リポジトリの例文を全 24 件収録：日本語 14・英語 10。出典は `docs/inference.md`・`skills/irodori-tts/`・`README.md` 等。GUI のプルダウンは全 24 件を選択中の UI 言語に翻訳して表示し、適用するキャプションは日本語文） | `""`（合成時に声の `style_caption`／`caption` を使います） |
| `continuation` | 任意 | boolean（前のカードの音声とテキストから続きを生成する）。**1 枚目の `cards[0]` に `true` を入れても自動で `false` に修正されます** | `false` |
| `speed` | 任意 | number（0.75〜1.5） | `1.0` |
| `silence` | 任意 | number（0.0〜10.0）。このカードの音声の末尾に追加する無音の秒数（カード単位の終了無音） | `0.0` |
| `effects` | 任意 | 上記 5.4 の `effects` オブジェクト | 既定の `effects` |
| `filename` | 任意 | string（書き出しファイル名の補助フィールド。GUI のカードと同じ項目ですが通常のエクスポート名は `pattern` から作られます） | `""` |

- `cards` 内で同じ `id` を 2 枚に指定すると `cards[i]: duplicate card id ...` で `isError` になります。

#### 5.6 `Settings` オブジェクトの返り値について（他ツールとの違いに注意）

`get_settings` と `update_settings` は、**他のツールの `{ "ok": true, ... }` 形式とは異なり、`Settings` のフィールドを直接トップレベルに持つ JSON オブジェクトをそのまま `content[0].text` に返します（`ok` キーや `settings` というラッパーキーはありません）**。

返るオブジェクトの全フィールド（30 項目）:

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
| `chunk_pause_seconds` | number | 長文分割時にチャンク間へ挿入する無音秒数（0.0〜2.0・既定 0.0・0.3 で公式既定。`update_settings` で変更可能） |
| `long_split_enabled` | boolean | セリフごとの長文分割・生成・結合トグル（既定 `true`。長いセリフの生成時に自動で `true` になり設定ファイルへ保存されます。`get_settings` / `get_status` で読めますが、`update_settings` では変更できません） |
| `last_project` | string | GUI が起動時に復元する台本 ID |
| `http_api_enabled` | boolean | **GUI 起動時**にローカル HTTP API を自動開始するか（※ MCP サーバー自身を HTTP 起動する項目ではありません） |
| `http_api_port` | integer | HTTP API ポート（1024〜65535・既定 9880） |
| `output_format` | string | 自動書き出し・`synthesize` の既定の出力形式（`wav` / `mp3`・既定 `"wav"`） |
| `mp3_mode` | string | MP3 のビットレート方式：`vbr` / `cbr` / `abr`（既定 `"vbr"`） |
| `mp3_bitrate_kbps` | integer | CBR 固定ビットレート・ABR 目標ビットレート（kbps・8〜320・既定 `192`。CBR の有効段階はサンプリングレート依存） |
| `mp3_vbr_quality` | integer | VBR 品質 0（最高音質）〜9（最小サイズ）・libmp3lame `-qscale:a` に渡されます（既定 `0`） |
| `mp3_sample_rate` | integer | MP3 のサンプリングレート（Hz）。`0`（元のまま・既定）または `48000` `44100` `32000` `24000` `22050` `16000` `12000` `11025` `8000` |
| `mp3_channels` | integer | MP3 のチャンネル数：`1`（モノラル・既定）または `2`（ステレオ） |
| `mp3_bit_reservoir` | boolean | ビットリザーバを使うか（`-reservoir`・既定 `true`） |
| `mp3_joint_stereo` | boolean | ステレオ出力時にジョイントステレオを使うか（`-joint_stereo`・既定 `true`） |
| `show_startup_guide` / `auto_browser` / `restore_input` / `inherit` | boolean | 互換用の残存設定フィールド（現在の GUI では操作しません。`get_settings` では読め、`update_settings` では変更できません） |

#### 5.7 言語の内訳（何が英語で、何が日本語で返るか）

| 対象 | 返り値の言語・形式 |
|---|---|
| スキーマ検証エラー・実行時エラーのメッセージ（`content[0].text` の文字列・`isError: true`） | **英語**（`t()` を通るストレージ・音声・エンジンのメッセージや `Condition start must not exceed the end.` などもすべて英語になります） |
| 新規台本の既定 `name`（`create_script` で `name` 省略時） | `"Untitled script"`（英語固定） |
| `get_status` の `engine.loaded_model`（モデル未ロード時） | `"No model loaded"`（英語。ロード中は `"<モデルID> @ <実行デバイス名>"` の形式、例 `"irodori-tts-v5-pdd4:q8_0 @ Vulkan1"`） |
| カードに保存される `status`（`script` の `cards[].status` や `synthesize_script` の `generated[].status`） | **日本語の固定値**（GUI との共通データ形式のため翻訳されません）。値は `未生成`・`待機中`・`完了`・`生成完了・書き出し失敗`・`失敗`・`停止`（GUI でキャンセルされた場合）・`中断（再生成できます）`（前回 `待機中`/`生成中` のまま保存されていた台本を読み込み `normalize()` した場合）。MCP の操作だけで新たに発生するのは主に `未生成`・`完了`・`生成完了・書き出し失敗`・`失敗` です |
| `list_models` の `name`・`group_label`・`size_label`・`description` | **日本語**（カタログに定義された文字列をそのまま返します。例: `"標準 v5（標準・Q5_K・おすすめ）"`・`"約 1.25 GB"`）。`id` や `quant`・`steps` はそのままの値です |
| 声の `name`・`style_caption` 等のテキストや台本の `text`・`name` | 登録・指定した文字列がそのまま返ります |

### 6. 全 25 ツール詳細リファレンス

以下の全ツールで、引数は **`tools/list` の `inputSchema` に存在するキーのみ**受け付けられます（`additionalProperties: false`）。必須引数が抜けた場合・型や範囲を外れた場合・未知の引数を渡した場合は、すべて **`isError: true` で `content[0].text` に英語のメッセージ**が返り、ツールの処理は行われません。ツール名自体が存在しない場合だけは JSON-RPC エラー `-32602` になります。

- 戻り値の説明は、すべて「`result.content[0].text` を JSON としてパースして得られるオブジェクトのキー」を指します（`get_settings`・`update_settings` のみトップレベルに `ok` キーがなく `Settings` のオブジェクト本体が返ります）。
- ここでの `voice` オブジェクトの形（`list_voices`・`register_voice`・`update_voice`・`replace_voice_audio` の戻り値に含まれるもの）は共通で、以下のキーを持ちます:
  `id` (string, 32 桁)・`name` (string)・`model` (string, 正規モデル ID または `.gguf` パス)・`revision` (int)・`sound_revision` (int)・`style_caption` (string)・`caption` (string・`style_caption` と同じ値に保たれます)・`style` (string, 実効 Style Caption = `style_caption` が非空ならそれ、空なら `caption`)・`audio` (string, `voices/...` 形式の相対パスまたは `.gguf` ファイル)・`preview_audio` (string, プレビューがある場合は `voices/<id>/preview.wav`・無ければ空)・`preview_audio_exists` (boolean, `preview_audio` が非空のときのみ付きます)・`avatar` (string, 相対パスまたは空)・`audio_exists` (boolean, 参照音声ファイルが存在するか)。※ 声データに `creation` フィールドがある場合はそれも出力されます。

#### 6.1 状態・実行機器（3 ツール）

- **`get_status`**（読み取り専用）
  - **引数**: なし（`{}` を送ります）。
  - **戻り値**: `ok` (`true`)、`server` (`{name: "irodori-rust", version: "1.0.5"}`)、`workspace_root` (string)、`speech_cpp_version` (string・エンジン初期化失敗時は `null`)、`engine`（下記）、`settings`（`Settings` 全 30 フィールドのオブジェクト）、`counts`（`{voices, models_total, models_fetched, scripts, dictionary_entries}`（`models_total` は `models::MODELS.len()`＝**9**）・`scripts` は `projects/*.json` の数）、`catalog_error` (string または `null`・`speech.exe` のカタログ取得に失敗した場合の理由)。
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

#### 6.2 モデル（3 ツール）

- **`list_models`**（読み取り専用）
  - **引数**: なし。
  - **戻り値**: `models`（9 件の配列・順序は固定で `irodori-tts-v5:f16` → `:q8_0` → `:q5_k` → `irodori-tts-v5-mf:f16` → `:q8_0` → `irodori-tts-v5-pdd4:f16` → `:q8_0` → `irodori-tts-v5-pdd2:f16` → `:q8_0`）、`catalog_error`（`speech.exe` のカタログ取得に失敗した場合のエラー文字列・成功時は `null`）。
    - 各要素のキー: `id`・`name`（日本語）・`group_label`（日本語）・`quant`・`size_label`（日本語）・`description`（日本語）・`steps` (int, 既定ステップ数)・`max_seconds` (float, 60.0)・`supports_voice_design` (bool)・`supports_cfg` (bool)・`supports_fast_decoder` (bool)・`is_external_distill` (bool)・`fetched` (bool)・`partial_bytes` (int, ダウンロード途中の `.partial` のバイト数・未取得なら 0)・`size_bytes` (int, ダウンロード済みなら実ファイルサイズ・未ダウンロードならカタログの想定サイズ・不明なら 0)・`path`（ファイルの絶対パス・解決失敗時は `""`）・`relative_path`（`path` が root 配下の場合のみ）・`error`（そのモデルの解決でエラーがあった場合のみ）。
  - **補足**: `fetched` の判定は**ファイルの存在とサイズの一致**で行い、毎回 SHA-256 は計算しません。`catalog_error` が非 `null`（例: `speech.exe` が見つからない）の場合も `isError: false` で返り、各要素の `fetched` は `false` になります。

- **`download_model`**
  - **引数**: `model`（**必須**・string・モデル ID または別名）。
  - **戻り値**: `ok` (`true`)、`model`（正規モデル ID）、`downloaded` (bool, `!already_present`)、`already_present` (bool, 呼び出し前にダウンロード済みだったか)、`path`・`relative_path`（root 配下の場合）・`size_bytes`（完成ファイルのバイト数）、`elapsed_ms` (int, 所要ミリ秒)。
  - **補足・制約**:
    - **1.2〜2.9 GB のファイル（Q5_K/Q8_0 は約 1.25〜1.76 GB、フルサイズ F16 は約 2.73〜2.85 GB）をダウンロードするため、実行には時間がかかります（同期処理のため完了するまで応答は返りません）**。クライアント側のタイムアウトに注意してください。
    - `.partial` ファイルによる Range レジューム（途中再開）と、完了後の**ファイルサイズ検証と SHA-256 検証**を行います（`speech.exe` のカタログに `sha256` がある場合）。SHA-256 不一致時は `.partial` を削除してエラーになります。
    - 既にサイズの合うファイルが存在する場合は再ダウンロードせず、存在するパスを即座に返します（このときの `elapsed_ms` はごく小さな値です）。

- **`delete_model`**（`destructiveHint: true`）
  - **引数**: `model`（**必須**・string）。
  - **戻り値**: `ok` (`true`)、`model`（正規モデル ID）、`removed` (bool)。本体 GGUF または `.partial` のどちらか一方でも削除した場合に `true`、対象が存在しなかった場合は `false`（この場合も `ok: true`・`isError: false`）。
  - **補足**: カタログから保存パス・URL を解決できない場合（カタログエラー時）は `isError: true` になります。メモリにロード中のモデル（この MCP プロセス内のもの）は先に `unload_model` を呼ばなくても Windows 上でファイルロックの関係で削除に失敗することがあるため、モデルをロードした直後の削除が不安な場合は先に `unload_model` を推奨します。

#### 6.3 声の登録・管理（6 ツール）

声を指定する `voice` 引数は、すべて**声の `id`（32 文字）または完全一致の `name`** が使えます。`name` が同じ声が複数登録されている場合は 英語の `"Voice name '<名前>' is ambiguous (<n> voices share it). Use the voice id instead."` エラーになりますので `id` を指定してください。

- **`list_voices`**（読み取り専用）
  - **引数**: なし。
  - **戻り値**: `voices`（6.0 に記載の共通 `voice` オブジェクトの配列）、`count` (int)。

- **`register_voice`**
  - **引数**:
    - `name`（**必須**・string・trim 後 1〜80 文字）
    - `audio_path`（`audio_paths` / `ref_embed` のいずれも無い場合のみ必須・string・参照元の音声または動画ファイルのパス）
    - `audio_paths`（任意・string の配列・minItems 1・複数の参照音声・動画・`.gguf` パス。CPU 上の `speech.exe voice` で順に連結）
    - `ref_embed`（任意・string・Speaker Inversion 埋め込み `.speaker.safetensors` のパス。CPU 上で再利用可能な `.gguf` 声ファイルへ変換）
    - `ref_normalize_db`（任意・number または `"none"`・`.gguf` 声ファイル作成時の目標ラウドネス LUFS（既定: モデル −16 LUFS）。`"none"` は元の音量を維持）
    - `ref_keep_loudness`（任意・boolean・−16 LUFS へ正規化せず元の参照ラウドネスを維持）
    - `max_ref_seconds`（任意・number・参照音声の長さ上限秒数。`<= 0` で上限なし）
    - `model`（任意・string・モデル ID・別名・ローカル `.gguf` パス。既定 `irodori-tts-v5:q5_k`）
    - `checkpoint`（任意・string・ローカル `.gguf` チェックポイントのパス。`model` より優先）
    - `style_caption`（任意・string・最大 2000 文字。既定 `""`）
    - `extract_voice`（任意・boolean・参照音声を保存する前に独立した人声抽出回路を実行して音楽・BGM を除去するか。省略時の既定値は **動画ファイルなら `true`、音声ファイルなら `false`**）
  - **戻り値**: `ok` (`true`)、`voice`（新規登録された `voice` オブジェクト。`audio` は `voices/<新id>/<ランダム>.wav`、コンパイル時は `.gguf` の相対パス）。
  - **補足・制約**:
    - 指定した参照ファイルが存在しない場合は `isError: true`（`Audio file not found: ...`）。`audio_path`・`audio_paths`・`ref_embed` のいずれか 1 つ以上が必要です。
    - 入力を**モノラル 48 kHz・24bit WAV に正規化**して `voices/<id>/` に保存します。**長さの上限はありません**（v1.0.4 で 120 秒上限を撤去）。各クリップ **0.2 秒以上**、複数ファイルは合計 **0.5 秒以上**が必要です（クオリティの目安は合計 15〜60 秒）。**対応形式**は音声（WAV・MP3・FLAC・OGG・M4A・AAC・Opus・WMA 等）と動画（MP4・MKV・MOV・AVI・WebM・M4V・WMV・FLV・TS・MPG・MPEG 等、FFmpeg が読めるコンテナ）およびビルド済み `.gguf` 声ファイル（FFmpeg・人声抽出を通さずそのまま）で、WAV 以外（動画の音声トラックを含む）は FFmpeg の `-map 0:a:0 -vn -sn -dn` で先頭の音声トラックを抽出して変換します（**FFmpeg が必要**。FFmpeg が無い・動画に**音声トラックがない**場合は `No audio track found in ...` 等の明示エラーを返し、声の登録・中途ファイル・空フォルダを残しません）。
    - 複数ファイル、`ref_embed`、`.gguf` 入力、ラウドネス指定のいずれかを使うと、CPU 上の `speech.exe voice` で `.gguf` 声ファイルを作成します。音声・動画から作成した場合は最大 **15 秒**のモノラル音声を `voices/<id>/preview.wav`（`preview_audio`）としても保存し、GUI の「試聴」で再生できます（合成は `.gguf` を直接使います）。
    - 登録後、`voices/index.json` に保存されます。MCP ツールの戻り値にはモデルのダウンロードや合成は含まれません（この操作は音声ファイルの加工と登録だけです）。

- **`update_voice`**
  - **引数**:
    - `voice`（**必須**・string・対象の声の ID または名前）
    - `name`（任意・string・1〜80 文字）
    - `model`（任意・string・モデル ID・別名・ローカル `.gguf` パス）
    - `style_caption`（任意・string・最大 2000 文字。**空文字 `""` を渡すとクリア**されます）
  - **戻り値**: `ok` (`true`)、`voice`（更新後の `voice` オブジェクト）。
  - **補足・制約**:
    - `name`・`model`・`style_caption` の**どれか 1 つ以上の指定が必須**です（全て省略すると `isError: true`）。
    - 成功すると `revision` が +1 されます。`model` または `style`（実効 Style Caption）が実際に変わった場合は `sound_revision` も同じ新しい `revision` の値になり、変わらなければ `sound_revision` は維持されます（GUI の「変更を保存」と同じロジックです）。

- **`replace_voice_audio`**
  - **引数**: `voice`（**必須**・string）、`audio_path`（**必須**・string・差し替える音声または動画ファイルのパス）。
  - **任意引数**: `extract_voice`（boolean・人声抽出で BGM・音楽を除去してから置き換えるか。省略時の既定値は動画ファイルなら `true`、音声ファイルなら `false`）。
  - **戻り値**: `ok` (`true`)、`voice`（更新後の `voice` オブジェクト）、`duration_seconds` (float, 正規化後の音声の長さ秒数)。
  - **補足・制約**: 入力の正規化は `register_voice` と同じです（最小 0.2 秒・**長さの上限なし**）。**新しいファイル名（`voices/<id>/<別のuid>.wav`）で作成するため、元の古い参照音声ファイルは `voices/<id>/` に残ります**。`revision` と `sound_revision` が +1 されます（`sound_revision` は新しい `revision` と同じ値に更新されます）。

- **`delete_voice`**（`destructiveHint: true`）
  - **引数**: `voice`（**必須**・string・ID または名前）。
  - **戻り値**: `ok` (`true`)、`deleted`（`{id, name, model}`）、`note`（`"Reference audio and avatar files remain under voices/<id>/."` という文字列）。
  - **補足・重要な注意**:
    - 削除するのは `voices/index.json` 上の登録だけです。`voices/<id>/` フォルダ内の**参照音声ファイルとアバター画像はディスク上に残ります**（GUI と同じ挙動）。
    - **既存の台本カードがその声を参照していても、カードの `voice_id` は書き換えられません**。後からその台本を `synthesize_script` で合成すると、事前検証で `voice is not registered` エラーになります。必要なら先に `update_script` で `voice_id` を空または別の声に変更してください。
    - 確認ダイアログはありません（呼ぶと即座に実行されます）。

#### 6.4 ボイスデザイン（1 ツール）

- **`design_voice`**
  - **引数**:
    - `voice_caption`（**必須**・string・声の説明。空文字や空白のみでは実行時に `isError`）
    - `model`（任意・string・モデル ID・別名・ローカル `.gguf` パス。既定 **`irodori-tts-v5:q5_k`**。`v5-mf` は `supports_voice_design: false` のため指定するとエラー）
    - `checkpoint`（任意・string・ローカル `.gguf` チェックポイントのパス。`model` より優先）
    - `style_caption`（任意・string・サンプル生成に使う Style Caption。既定 `""`）
    - `candidates`（任意・integer・**1〜8**・既定 `1`）
    - `generation`（任意・5.3 の `generation` オブジェクト。**このツールにはトップレベルの `steps`・`seed` 引数は存在しません**。`steps` や `seed` を指定するには `generation` の中に `{"steps": 4, "seed": 42}` のように入れてください）
  - **戻り値**: `ok` (`true`)、`model`（正規モデル ID）、`voice_caption`・`style_caption`、`candidates`（候補の配列。各要素は `{index: 1始まりの番号, path, relative_path, seed, sample_rate, duration_seconds, device}`）、`hint`（`register_voice` で登録するよう案内する英語文字列）。
  - **補足・制約**:
    - 読み上げる文は**アプリ内の固定サンプル文（日本語・74 文字・`REGISTRATION_SAMPLE_TEXT`）で固定**されており、任意の文章を指定する引数はありません。生成された WAV は `outputs/internal/<run_id>/voice_01.wav` のようなパスに保存されます。
    - `generation.seed` が指定されている場合、候補 `i`（0 始まり）のシードは `generation.seed + i × 100000` です。`seed` 未指定なら候補ごとにランダムになり、実際に使われた値が `candidates[i].seed` に入ります。
    - **戻り値の WAV はまだ声として登録されていません**。気に入った候補の `relative_path`（または `path`）を `register_voice` の `audio_path` に渡して `register_voice` を呼ぶと、声として `voices/` に登録されます。
    - モデルが未取得の場合は自動ダウンロードします。

#### 6.5 音声合成（1 行）（1 ツール）

- **`synthesize`**
  - **引数**:
    - `text`（**必須**・string・スキーマ上 1〜100,000 文字。実行時に前後をトリムして空になると `text must not be empty.`）
    - `model`（任意・string・モデル ID・別名・ローカル `.gguf` パス。優先順位: ①この `model` 引数 → ②`voice` 引数で指定した声の `model` → ③既定 `irodori-tts-v5:q5_k`）
    - `checkpoint`（任意・string・ローカル `.gguf` チェックポイントのパス。`model` より優先）
    - `voice`（任意・string・登録済みの声の ID または完全一致の名前）
    - `reference_audio`（任意・string・参照用の音声または動画ファイルのパス。非 WAV や動画の音声トラックは合成時に自動で WAV に変換されます）
    - `reference_audios`（任意・string の配列・minItems 1・複数の参照音声・動画・`.gguf` パス。CPU 上の `speech.exe voice` で順に連結）
    - `ref_embed`（任意・string・Speaker Inversion 埋め込み `.speaker.safetensors` のパス）
    - `ref_normalize_db`（任意・number または `"none"`・参照声コンパイル時の目標ラウドネス LUFS。`"none"` は元の音量を維持）
    - `ref_keep_loudness`（任意・boolean・−16 LUFS へ正規化せず元の参照ラウドネスを維持）
    - `max_ref_seconds`（任意・number・参照音声の長さ上限秒数。`<= 0` で上限なし）
    - `extract_voice`（任意・boolean・`reference_audio` を直接指定（`voice` 未指定）したときに、クローン前に人声抽出で音楽・BGM を除去するか。省略時は参照ファイルが動画なら `true`、音声なら `false`）
    - `voice_caption`（任意・string・言葉から声を作る場合の Voice Caption。既定 `""`）
    - `style_caption`（任意・string・Style Caption。優先順位: ①この引数（空でない文字列）→ ②`voice` 指定時はその声の `style` → ③`""`）
    - `continuation_wav`（任意・string・続き生成の元となる音声ファイルパス）
    - `original_text`（任意・string・`continuation_wav` に読み上げられている元のテキスト）
    - `device`（任意・string・`auto`・`gpu`・`cpu`・デバイス名。既定は `settings.json` の `device`）
    - `codec_decoder`（任意・string・enum `"original"` / `"w768-48k"` / `"w384-48k"`。既定は `settings.json` の `codec_decoder`）
    - `generation`（任意・5.3 の `generation` オブジェクト）
    - `steps`（任意・integer・1〜120）、`seed`（任意・integer・0〜9007199254740991）、`num_candidates`（任意・integer・1〜32）、`seconds`（任意・number・0.5〜60）、`max_seconds`（任意・number・0.5〜60）、`split_long_text`（任意・boolean）、`max_ref_seconds`（任意・number）、`max_text_len` / `max_voice_len` / `max_style_len`（任意・integer・1〜4096）、`duration_scale`（任意・number・0.5〜2.0）、`chunk_pause_seconds`（任意・number・0.0〜2.0）
      - ※ これらは **`generation` の同じフィールドより後に適用され、優先されます**（両方書くとトップレベル引数が勝ちます）。`chunk_pause_seconds`（0.0 で直結・0.3 で公式既定）は省略時に `settings.chunk_pause_seconds` が使われます。
    - `speed`（任意・number・0.75〜1.5・既定 `1.0`）
    - `silence`（任意・number・0.0〜10.0・既定 `0.0`・終了無音秒数）
    - `effects`（任意・5.4 の `effects` オブジェクト）
    - `apply_dictionary`（任意・boolean・既定 `false`）
    - `out`（任意・string・出力ファイルのパス。拡張子がない場合は形式に応じて `.wav` または `.mp3` が付きます。省略時は `outputs/exports/mcp_<YYYYMMDD>_<8hex>.wav` または `.mp3`）
    - `format`（任意・string・enum `"wav"` / `"mp3"`・優先順位: ①この `format` 引数 → ②`out` の拡張子（`.mp3` なら `mp3`・`.wav` なら `wav`）→ ③`settings.output_format`（既定 `wav`）。`out` の拡張子が解決された形式と矛盾する場合（例: 形式は `wav` なのに `out` が `.mp3`）は `Output extension '...' does not match format '...'.` エラー）
    - MP3 音質上書き引数（すべて任意・省略時は `settings.json` の `mp3_*` の値を使用し、`settings.json` 自体は書き換えません）:
      - `mp3_mode`（string・enum `"vbr"` / `"cbr"` / `"abr"`・既定 `settings.mp3_mode`＝`"vbr"`）
      - `mp3_bitrate_kbps`（integer 8〜320・既定 `192`・CBR 固定ビットレートまたは ABR 目標ビットレート（kbps）。CBR では有効なサンプリングレートと組み合わさる標準値のみ許可されます）
      - `mp3_vbr_quality`（integer 0〜9・既定 `0`・LAME の VBR 品質 `-qscale:a`。0 が最高音質、9 が最小サイズ）
      - `mp3_sample_rate`（integer・enum `0` / `48000` / `44100` / `32000` / `24000` / `22050` / `16000` / `12000` / `11025` / `8000`・既定 `0`＝元のサンプリングレートのまま）
      - `mp3_channels`（integer・enum `1` / `2`・既定 `1`・1 はモノラル、2 はステレオ）
      - `mp3_bit_reservoir`（boolean・既定 `true`・ビットリザーバ `-reservoir` を使うか）
      - `mp3_joint_stereo`（boolean・既定 `true`・ジョイントステレオ `-joint_stereo` を使うか。`mp3_channels` が `2` のときのみ引数に含まれます）
  - **戻り値**: `ok` (`true`)、`path`（最終出力ファイルの絶対パス）、`relative_path`（root 配下の場合のみ）、`raw_path`（エフェクト・話速・無音処理前の生 WAV の絶対パス・`outputs/internal/<run_id>/01.wav`）、`format`（`"wav"` または `"mp3"`）、`size_bytes` (int)、`duration_seconds` (float・最終音声の秒数。MP3 の場合はエンコード前の音声長さで、デコード後の長さと一致します)、`sample_rate` (int・MP3 でリサンプリングした場合は変換後の出力サンプリングレート)、`seed` (int, 実際に使われたシード)、`device` (string, 実際に使われた実行デバイス)、`model` (string, 正規モデル ID)、`chunks_synthesized` (int・順番に生成して結合したチャンク数。分割なしなら `1`)、`timings_ms`（ステージ別ミリ秒のオブジェクト: `model_load`・`reference_prepare`・`synthesize`・`chunk_XX`・`anchor_voice`・`join_chunks`・`post_process`・`total`）、`text` (string, 辞書適用後など実際に読ませたテキスト)、`dictionary_applied` (bool)、`effects` (オブジェクト, 実際に適用した `effects` 全 8 値)、`speed` (float)、`silence` (float)、`tag_issues`（実際に読ませたテキスト内の範囲タグの誤りを示す英語の警告文字列の配列。未対応タグ・閉じ忘れ・対応しない終了タグ・入れ子の不一致。問題がなければ空配列。警告のみで生成は継続）、**`num_candidates` が 2 以上のときのみ** `candidates`（`{index, path, raw_path, seed, duration_seconds, size_bytes, relative_path?}` の配列。トップレベルの `path`・`seed`・`duration_seconds` は候補 1 のもの）、そして **`format` が `"mp3"` のときのみ** `mp3`（実際に使った `mode` / `bitrate_kbps` / `vbr_quality` / `sample_rate` / `channels` / `bit_reservoir` / `joint_stereo` を持つオブジェクト）。
  - **補足・制約・正確な動作**:
    - **`voice` と `reference_audio` を両方指定すると、`voice` の参照音声が優先されて `reference_audio` は上書きされます**（`reference_audio` の値は無視されます）。
    - `reference_audio`（または `voice` による参照音声）と `voice_caption` は**同時に指定できません**（同時指定すると `Cannot combine reference audio/voice with voice_caption.` で `isError`）。`voice_caption` を指定する場合は声のデザインに対応するモデル（標準 v5・PDD-4・PDD-2）を使ってください（v5-MF は拒否されます）。
    - `continuation_wav` を指定する場合は **`original_text`（非空の文字列）も必須**です。指定したファイルが存在しない場合も `isError` になります。
    - `apply_dictionary: true` にすると、`config/reading_dictionary.json` の置換を `text` と `original_text` の両方に適用します（`text` は置換後の文字列が戻り値の `text` と合成に使われます）。既定の `false` では台本の `dictionary_enabled` とは無関係に辞書を適用しません。
    - インラインタグは英語の小文字で書き、読み上げられません（音声になりません）: 自由記述 `[...]` は delivery タグ（後続の話し方。2〜3 語をカンマ区切りで、冒頭や話し方が変わる位置に置く。例 `[calm, measured narration]`・`[shy, breathy]`・`[cheerful and animated]`）または event タグ（その位置の音。例 `[soft inhalation]`・`[pause]`・`[sharp gasp]`・`[soft breathy giggle]`）、範囲タグは公式 7 種 `<whisper>` `<emphasis>` `<soft>` `<fast>` `<slow>` `<stress>` `<forceful>`（囲んだ本文に適用。入れ子可・内側に `[...]` 可。開始タグを閉じない場合は残り全文に適用）。`tag_issues` は範囲タグの誤りを英語の警告として列挙します（未対応タグ・閉じ忘れ・対応しない終了タグ・入れ子の不一致）— **警告のみで合成は続行**します。タグの無い文章は Style Caption で感情を指定しても平坦になりやすいため、表現を付けたいときは冒頭に delivery タグを置いてください（中立の朗読はタグなしでも可）。Caption: Voice Caption は「誰が話すか」（年齢・性別・声の高さ・響き・質感）、Style Caption は「どう話すか」（感情・態度・速さ・音量・抑揚・明瞭さ）で、混ぜません。英語・日本語どちらも可、1〜2 文。
    - `generation` 引数を省略した場合の生成設定は **台本のものや GUI の現在の台本ではなく、`Generation` のデフォルト値**（`duration_scale: 1.0`・`steps`・`seed`・`seconds` 未指定・CFG 既定値・`num_candidates: 1`・`t_schedule_mode: "linear"`・`split_long_text: true`・`trim_tail: true`）になります。生成に関係する設定（`device`・`codec_decoder`・`chunk_pause_seconds`）だけ `settings.json` を参照します。
    - **複数候補生成**: `num_candidates > 1` のとき、候補は `<stem>_001.<ext>`・`<stem>_002.<ext>` …（`out` の stem + `_0NN`）に書き出され、候補 `i` のシードは `base_seed + i * 100000`（`base_seed` は `seed` 指定時はその値、省略時は候補 1 で使われたシード）です。戻り値の `candidates` に一覧が入ります（トップレベルの各値は候補 1 のもの）。
    - **モデルがまだダウンロードされていない場合、自動的にダウンロードしてから合成します**（GUI の「このセリフを生成」が未ダウンロードなら事前エラーにするのとは異なります）。不要な大容量ダウンロードを避けるには事前に `list_models` で `fetched` を確認してください。
    - `pitch` を 1.0 以外にする場合や `speed` を 1.0 以外にする場合、参照音声が非 WAV の場合、または MP3 で出力する場合は **FFmpeg（ピッチ変更には rubberband、MP3 には `libmp3lame` 対応の FFmpeg）が必要**です。`FFmpeg` が見つからない・`libmp3lame` が無い環境では `isError: true` になります（途中の不完全な MP3 は残さず削除しますが、`outputs/internal/` の生 WAV は残ります）。
    - **`out` に既に存在するファイルを指定すると上書きされます**（確認ダイアログなし）。`out` を省略した場合は重複しないファイル名が自動生成されます。

#### 6.6 台本（スクリプト）管理（5 ツール）

- **`list_scripts`**（読み取り専用）
  - **引数**: なし。
  - **戻り値**: `scripts`（配列）、`count` (int)。各要素のキー: `id`・`name`・`revision`・`card_count`（全カード数）・`non_empty_cards`（`text` が空でないカード数）・`dictionary_enabled`・`selected`（選択中のカード ID）・`modified_unix`（ファイルの更新時刻・UNIX 秒）・`path`・`relative_path`。`modified_unix` の降順で返ります（同じ秒の台本の相対順序はファイル列挙順依存です）。

- **`get_script`**（読み取り専用）
  - **引数**: `script_id`（**必須**・string・**32 文字の半角英数字**。それ以外の形式はスキーマは通っても実行時に `Invalid script_id '...'` で `isError`）。
  - **戻り値**: `script`（台本オブジェクト）、`script_id` (string)。`script` のキーは `schema`・`id`・`revision`・`name`・`selected`・`dictionary_enabled`・`generation`（全 35 フィールド）・`cards` です。各 `card` には入力項目（`id`・`text`・`voice_id`・`speaker_mode`・`model_id`・`voice_caption`・`style_caption`・`continuation`・`speed`・`silence`・`effects`・`filename`）のほかに `result`（生成結果オブジェクトまたは `null`。`candidates` 配列と `timings`（`{stage, ms}` の配列）を含みます）・`status`（日本語の状態値）・`error`・`missing_voice_name` が含まれます。あわせて `tag_issues`（範囲タグに誤りがあるカードの `{ordinal, card_id, issues}` 配列。問題がなければ空配列・警告のみ）が付きます。
  - **補足**: ファイルが存在しない・JSON として壊れている場合は `Script not found: <id>` で `isError` になります。読み込み時に内部の `Project::normalize()` が適用されるため、`status` が `"待機中"`／`"生成中"` で保存されていたカードは `"中断（再生成できます）"` に正規化されて返ります。

- **`create_script`**
  - **引数**: **すべて任意**（`{}` でも実行できます）。
    - `name`（string・trim 後 1〜200 文字。既定 `"Untitled script"`）
    - `cards`（5.5 のカード入力オブジェクトの配列・1〜1000 件。既定は 1 枚の空カード）
    - `generation`（5.3 の `generation` オブジェクト。既定 `Generation` の既定値）
    - `dictionary_enabled`（boolean・既定 `true`）
  - **戻り値**: `ok` (`true`)、`script`（保存後の台本オブジェクト）、`script_id`、`path`、`relative_path`、`tag_issues`（範囲タグに誤りがあるカードの配列・警告のみ・問題がなければ空）。
  - **補足**: `projects/<script_id>.json` に新規保存します（既存の台本を上書きすることはありません）。`create_script` 直後の `revision` は **`0`** です。`selected` は先頭カードの `id` に設定されます。

- **`update_script`**
  - **引数**:
    - `script_id`（**必須**・string・32 文字英数字）
    - `name`（任意・string・trim 後 1〜200 文字）
    - `cards`（任意・5.5 の配列・**既存のカード一覧を完全に置き換えます**）
    - `generation`（任意・既存の `generation` に**指定フィールドだけマージ**されます）
    - `dictionary_enabled`（任意・boolean）
    - `selected`（任意・string・選択するカードの `id`）
  - **戻り値**: `ok` (`true`)、`script`（更新後の台本オブジェクト）、`script_id`、`tag_issues`（範囲タグに誤りがあるカードの配列・警告のみ・問題がなければ空）。
  - **補足・制約**:
    - `script_id` 以外の任意引数を**最低 1 つは指定する必要があります**（1 つもなければ `isError: true`）。
    - `cards` を渡すと、**以前のカードとその生成結果（`result`・`status`）はすべて消え、新しく作ったカードだけになります**。変更したいカードだけ渡すと他のカードは消えるため、残したいカードも含めた全リストを渡してください（テキストだけ変えたい場合は先に `get_script` で取得して必要部分だけ編集した配列を渡すと確実です）。`cards` と `selected` を同時に指定する場合、`selected` には**置き換え後の `cards` に存在するカードの `id`** を指定してください。
    - 成功すると `revision` が +1 されて保存されます（`generation` 更新時に `steps` や `seed` を `null` に戻せない制限については 5.3 参照）。

- **`delete_script`**（`destructiveHint: true`）
  - **引数**: `script_id`（**必須**・string・32 文字英数字）。
  - **戻り値**: `ok` (`true`)、`deleted_script_id` (string)、`name`（削除された台本の名前）。
  - **補足**: `projects/<script_id>.json` ファイル自体を削除します（パスのトラバーサル防止のため 32 文字英数字以外は拒否されます）。存在しない・壊れているファイルは `isError: true` になります。確認ダイアログはなく元に戻せません。`outputs/` 内の過去に生成された音声ファイルは削除されません。

#### 6.7 台本の一括合成とまとめ書き出し（2 ツール）

- **`synthesize_script`**
  - **引数**:
    - `script_id`（**必須**・string・32 文字英数字）
    - `ordinals`（任意・integer の配列・1 以上の整数・各値は 1〜カード枚数の範囲。**1 始まりのカード番号**で合成する対象を指定します。省略時は `text` が空でない全カード。配列内の重複は排除され、昇順に並べ替えて実行されます）
    - `generation`（任意・5.3 のオブジェクト・**今回の実行にだけ適用される一時上書き**。台本に保存された `generation` は書き換えません）
    - `save_results`（任意・boolean・既定 `true`）
    - `auto_export`（任意・boolean・既定は `settings.json` の `auto_export`）
    - `device`（任意・string・既定は `settings.json` の `device`）
    - `codec_decoder`（任意・string・enum `original` / `w768-48k` / `w384-48k`・既定は `settings.json` の `codec_decoder`）
    - `output_format`（任意・string・enum `"wav"` / `"mp3"`・**自動書き出しの形式を今回の実行だけ一時上書きします**。`settings.json` の `output_format` は書き換えません。MP3 エンコードの音質には `settings.json` の `mp3_*` 設定が使われます）
  - **実行の流れと正確な挙動**:
    1. **事前検証（この段階で失敗すると 1 枚も合成せず `isError: true` で返ります）**:
       - 対象カードの `text` が空でないこと（`ordinals` 未指定なら空カードは先に除外されるので問題なく、`ordinals` を指定して空テキストの番号を入れると `Card N has empty text.` エラー）。
       - 対象カードの話者ソースが有効であること: `speaker_mode: "voice"`（既定）では `voice_id` が **登録済みの声の `id`**（ID 完全一致）であること（空または削除済みの ID なら `Card N: voice is not registered` で全体が `isError` になります）。`speaker_mode: "none"` / `"voice_caption"` では `model_id`（空なら既定モデル）が有効なモデルであること、`"voice_caption"` ではさらに非空の `voice_caption` と声デザイン対応モデル（v5-MF 不可）が必要です（カード番号 1 つでも事前条件を外れると実行全体が始まりません）。
       - `speaker_mode: "voice"` では、声の `model` が有効で、参照音声ファイルが存在すること。
       - `effects` の値、`speed`（0.75〜1.5）、`silence`（0〜10）が有効な範囲であること。
       - `continuation: true` のカードは 1 枚目でないこと。かつ「**前のカード（`idx-1`）の生成済み音声ファイルが既にディスクに存在する**」か「**前のカードが今回の合成対象に含まれている**」こと（同じ実行対象に含まれていれば、実行時に直前のカードから続けて生成します）。
    2. **順次合成**: 対象カードを番号順に 1 枚ずつ合成します。使用するモデルは**そのカードの声に設定された `model`**（`voice.model`）で、`generation` 引数の上書きがあればそれを使います。
       - 辞書：台本の `dictionary_enabled` が `true` なら `config/reading_dictionary.json` を各カードのテキストに適用します。
       - 話し方：カードの `style_caption` が空なら声の `style` を使い、`effects` の感情・抑揚の指示があれば末尾に連結します。
       - 音声処理：`5.4` と同じ順序で音声効果・話速・終了無音を適用し、生 WAV は `outputs/internal/<run_id>/<カード番号2桁>.wav`（例 `01.wav`）に保存します。
       - **実行中の失敗は部分失敗として継続します**: 何らかの理由でカードの合成・後処理・ファイル書き込みに失敗しても、**残りのカードの処理を続行**します（失敗したカードは `failed` 配列に `{ordinal, error}` として記録されます）。
    3. **自動書き出し**: `auto_export` が `true`（既定は `settings.auto_export`）のとき、各カードの音声ができた時点で `settings` の保存先・ファイル名パターンで書き出します（ファイル名の `$連番$` にはカード番号が 3 桁ゼロ埋めで入ります。既存ファイルと重なる場合は `_001` 等のサフィックスが付きます）。出力形式は `output_format` 引数があればその値、なければ `settings.output_format`（`wav` なら処理後 WAV をそのままコピー、`mp3` なら FFmpeg `libmp3lame` で `settings.json` の `mp3_*` 音質設定を使って MP3 に変換して保存）。書き出しに失敗しても音声自体はできているため `generated` に入り、`status` が `"生成完了・書き出し失敗"`・`export_error` に理由が入ります。
    4. **結果の保存（`save_results: true` のときのみ）**:
       - 台本 JSON に各カードの `result`（`path`・`raw_path`・`seed`・`record`・`exported`・`export_error`・`signature`）・`status`・`error` を書き戻して `projects/<id>.json` を更新し、`revision` を +1 します。台本の `generation` は引数で一時上書きしても**元の値のまま保持されます**。
       - 失敗したカードは `status` が `"失敗"`（キャンセル系なら `"停止"`）になり、`error` に理由が入ります（以前の `result` フィールドが残っていても `status` が `失敗` のためまとめ書き出しの対象外になります）。
       - **部分実行時の連鎖クリア**: `ordinals` で一部のカードだけ再生成した場合、**再生成したカードより後ろにある「未再生成の `continuation: true` カード」は前のカードの音声を前提に作られているため、その `result` をクリアして `status` を `未生成` に戻します**（`save_results` が `true` のときのみ行われます）。
  - **戻り値**: `ok` (bool・`failed_count == 0` のときのみ `true`)、`script_id`、`script_name`、`run_id`、`generated`（生成できたカードの配列。各要素は `{ordinal, card_id, status, path, raw_path, seed, device, exported, relative_path(任意), export_error(任意), tag_issues(そのカードのテキストの範囲タグ誤りを示す英語の警告配列)}`）、`failed`（失敗したカードの配列。各要素 `{ordinal, error}`）、`generated_count` (int)、`failed_count` (int)、`results_saved` (bool, `save_results` の値)、`generation_overridden` (bool, `generation` 引数を指定したか)。
  - **重要な注意（呼び出し側のチェック）**: 一部カードが失敗しても **`isError` は `false`** で返ります。必ず戻り値の `ok` または `failed_count` を見て成否を判定してください。また**一時上書きした `generation` で生成した結果はシグネチャも上書き後の `generation` で計算されるため、台本の既定 `generation` と異なる場合は `export_bundle` や GUI のまとめ書き出しで「入力が変更されている」と判定されて拒否されます**（意図的な安全設計です。まとめたい場合は `update_script` で台本の `generation` を合わせるか、既定 `generation` で生成し直してください）。

- **`export_bundle`**
  - **引数**:
    - `script_id`（**必須**・string・32 文字英数字）
    - `format`（任意・string・enum `"wav"` / `"mp3"` / `"zip"`・既定 `"wav"`）
    - `gap_seconds`（任意・number・**0.0〜10.0**。セリフ間に挿入する無音の秒数。省略時は共通設定の **`settings.bundle_gap_seconds`**（初期値 0.0・GUI の「まとめWAVのセリフ間の無音」）を使います。`wav` と `mp3` で有効、`zip` では使えません）
    - `out`（任意・string・出力先パス。拡張子がなければ `format` に応じて `.wav`・`.mp3`・`.zip` が付きます。既定は `settings` の書き出しフォルダ（既定 `outputs/exports`）内の一意な名前 `bundle_<id先頭8桁>_<YYYYMMDD>_<ランダム8桁>.wav/.mp3/.zip`）
    - MP3 音質上書き引数（すべて任意・`format` が `"mp3"` のときに使われます。既定値は `settings.json` の `mp3_*` で設定ファイル自体は変更されません）: `mp3_mode`（`"vbr"`/`"cbr"`/`"abr"`）、`mp3_bitrate_kbps`（integer 8〜320）、`mp3_vbr_quality`（integer 0〜9）、`mp3_sample_rate`（integer・`0` または MP3 対応レート）、`mp3_channels`（integer `1` または `2`）、`mp3_bit_reservoir`（boolean）、`mp3_joint_stereo`（boolean）
  - **戻り値**: `ok` (`true`)、`script_id`、`format`（`"wav"` / `"mp3"` / `"zip"`）、`gap_seconds` (float, 実際に使った秒数)、`duration_seconds` (float, **WAV と MP3 では結合後の音声の長さ秒数・ZIP のときは `0.0`**)、`path`、`relative_path`（root 配下の場合のみ）、`size_bytes` (int)、`item_count` (int, まとめたカード数)、そして **`format` が `"mp3"` のときのみ** `mp3`（使用した音質設定のオブジェクト）。
  - **まとめられる条件（`ready_bundle_items` のチェック）**:
    台本のうち**`text` が空でないすべてのカード**について、以下を満たしている必要があります（`ordinals` のような対象絞り込み引数はありません）。
    1. カードに設定された `voice_id` が現在も登録されている。
    2. `result` が存在し、`result.path` の WAV ファイルが実在する。
    3. `status` が `失敗`・`待機中`・`生成中` のいずれでもない。
    4. **現在のカードの入力内容から計算した `signature`（シグネチャ）が `result.signature` と一致する**（生成後にテキスト・話者・Style Caption・速度・無音・`effects`・`generation`・辞書適用後テキストなどを変更すると一致しなくなります）。
    - これらを 1 つでも満たさない非空カードがあると `Line <番号…> has no audio matching the current input. ...` の英語メッセージで `isError: true` になります。非空カードが 1 枚もない場合も `isError: true` です。戻り値の `item_count` は空カードを除いたまとめたカード数です。
  - **形式ごとの内容**:
    - **`format: "wav"`**: モノラル 24bit WAV 1 本に連結します。サンプルレートが異なるカードは先頭カードのサンプルレートに線形補間でリサンプルされます。各カード自身の `silence`（終了無音）はそのカードの WAV にすでに含まれており、それに加えて隣り合うカードの間に `gap_seconds` 秒の無音が挿入されます（合計の間は「前カードの終了無音 + `gap_seconds`」になります）。`out` に既存ファイルがあれば上書きします。
    - **`format: "mp3"`**: 連結した音声（WAV のときと同様に `gap_seconds` の無音を各カード間へ挿入したもの）を FFmpeg `libmp3lame` で **1 本の MP3 ファイル**にエンコードします。ビットレート方式（`vbr`/`cbr`/`abr`）・VBR 品質（0〜9）・ビットレート（kbps）・サンプリングレート（`mp3_sample_rate` が 0 以外なら変換）・チャンネル数（モノラル／ステレオ）・ビットリザーバ・ジョイントステレオは、`mp3_*` 引数または `settings.json` の `mp3_*` に従います。`duration_seconds` は結合後の正確な音声の長さ（デコード後の MP3 の長さと一致）です。`.txt` サイドカーは出力されません。**FFmpeg（`libmp3lame` 搭載）が必要**です。
    - **`format: "zip"`**: 無圧縮（Stored）の ZIP を作成し、設定のファイル名パターンで各カードの WAV を格納します（重複する名前には `_001`・`_002`… の連番が付きます）。`settings.txt` が `true` なら、各 WAV と同名の `.txt`（UTF-8 BOM 付き・カードの元の `text`）も同時に格納します。`gap_seconds` に 0 より大きい値を指定するとエラーになります（`gap_seconds is only supported for WAV and MP3 bundles, not ZIP.`。ZIP 内の個別ファイルは編集されないためです）。

#### 6.8 読み辞書（3 ツール）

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

#### 6.9 オプション設定（2 ツール）

保存先は `config/settings.json` です。戻り値は 5.6 に記載のとおり **`Settings` オブジェクトそのもの**（`ok` ラッパーなし）です。

- **`get_settings`**（読み取り専用）
  - **引数**: なし。
  - **戻り値**: `Settings` の全 30 フィールドを直接持つ JSON オブジェクト（`config/settings.json` を読み、値の検証・正規化を行ったもの）。

- **`update_settings`**
  - **引数**: 以下の 23 フィールドのうち **1 つ以上を指定**します（1 つも指定しない場合は `Provide at least one setting to update.` で `isError`）。

| 引数 | 型 | スキーマ・実行時の制約 | 既定値（初期設定） |
|---|---|---|---|
| `device` | string | `auto`・`gpu`・`cpu` またはデバイス名（64 文字以内の英数字と `_ . : -`） | `auto` |
| `codec_decoder` | string | enum `"original"` / `"w768-48k"` / `"w384-48k"` | `original` |
| `theme` | string | enum `"light"` / `"dark"` / `"system"` | `light` |
| `language` | string | enum `"Japanese"` / `"English"` / `"ChineseSimp"` / `"ChineseTrad"` / `"French"` / `"Spanish"` | `Japanese` |
| `ui_scale` | number | 0.8〜1.6 | `1.25`（既存の config に値があればその値） |
| `bundle_gap_seconds` | number | 0.0〜5.0 | `0.0` |
| `chunk_pause_seconds` | number | 0.0〜2.0（長文分割チャンク間の無音。0.0 で直結、0.3 で公式既定） | `0.0` |
| `auto_export` | boolean | — | `true` |
| `custom_output` | boolean | — | `false` |
| `output_dir` | string | `custom_output` が true（引数で更新後の値）のとき、空欄か**絶対パス**である必要がある | `""` |
| `custom_pattern` | boolean | — | `false` |
| `pattern` | string | trim 後 1〜300 文字 | `$連番$_$話者名$_$日付$` |
| `txt` | boolean | — | `false` |
| `http_api_enabled` | boolean | GUI 起動時に HTTP API を自動開始するか | `false` |
| `http_api_port` | integer | 1024〜65535 | `9880` |
| `output_format` | string | enum `"wav"` / `"mp3"` | `wav` |
| `mp3_mode` | string | enum `"vbr"` / `"cbr"` / `"abr"` | `vbr` |
| `mp3_bitrate_kbps` | integer | 8〜320（kbps。CBR／ABR のエンコード時にサンプリングレートとの組み合わせでも検証されます） | `192` |
| `mp3_vbr_quality` | integer | 0〜9 | `0` |
| `mp3_sample_rate` | integer | enum `0` / `48000` / `44100` / `32000` / `24000` / `22050` / `16000` / `12000` / `11025` / `8000` | `0` |
| `mp3_channels` | integer | enum `1`（モノラル）/ `2`（ステレオ） | `1` |
| `mp3_bit_reservoir` | boolean | — | `true` |
| `mp3_joint_stereo` | boolean | — | `true` |

  - **戻り値**: 更新後の `Settings` オブジェクト本体（30 フィールド）。
  - **補足・重要な注意**:
    - 指定しなかったフィールドは `config/settings.json` の現在値を保持します。
    - **`language` を更新しても、起動中の MCP サーバーや GUI の表示言語は即座には変わりません**（GUI は次回起動時に反映します。また GUI を開いたままだと GUI 側の自動保存で上書きされることがあります。後述の「7.3 GUI との競合」を必ず読んでください）。
    - **`http_api_enabled` を `true` にしても、この MCP プロセスが HTTP サーバーを起動することはありません**（HTTP API を動かすには GUI で開始するか、別途 `irodori-rust.exe serve` を実行してください）。

### 7. 使い方（ワークフロー・実例・GUI との併用）

#### 7.1 ワークフロー A：声を用意して 1 行の音声を作る（最短）

1. **初期化とモデルの確認**:
   - `get_status`（`{}`）を呼び、サーバーが応答し、`workspace_root` が期待する場所であること・`engine` に `error` が出ていないことを確認します。
   - `list_models` を呼び、使いたいモデルの `fetched` を確認します。`false` なら `download_model` を `{"model": "pdd-4"}` などで呼んで先にダウンロードしておくのが確実です（合成時に自動ダウンロードもされますが、事前ダウンロードの方が進捗とエラーを切り分けやすくなります）。
2. **声の準備（3 通り）**:
   - **手持ちの音声・動画で声を登録**: `register_voice` を `{"name": "話者A", "audio_path": "<音声または動画ファイルのパス>", "model": "pdd-4", "style_caption": "落ち着いた口調"}` で呼びます（長さの上限なし・最小 0.2 秒。MP4・MKV・MOV・WebM 等は先頭の音声トラックを抽出します）。戻り値の `voice.id`（32 文字）を控えます。
   - **言葉で声をデザイン**: `design_voice` を `{"voice_caption": "明るく元気な女性の声", "model": "pdd-4", "candidates": 1, "generation": {"steps": 4}}` で呼び、戻り値の `candidates[0].relative_path` を `audio_path` に渡して `register_voice` を呼びます。
   - **既に登録済みの声を使う**: `list_voices` から使いたい `name` または `id` を選びます。
3. **音声の合成**:
   - `synthesize` を呼びます。`model` を省略すれば `voice` に指定した声のモデルが使われます（事前 DL 済みのモデルで効率よく回したい場合は声をそのモデルで登録しておくか、`synthesize` に `model` を明示します）。
   - リクエスト例（`tools/call` の 1 行）:

```json
{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"synthesize","arguments":{"text":"おはようございます。今日はいい天気ですね。","model":"pdd-4","voice":"<登録した声のid>","seed":42,"effects":{"volume":1.0},"out":"outputs/greeting.wav"}}}
```

   - 戻り値の `result.content[0].text` をパースして `path` を取得すれば、できあがった WAV の場所が分かります。

#### 7.2 ワークフロー B：複数話者の会話を台本にして 1 つの WAV にする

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

#### 7.3 GUI と同時に使うときのファイル競合・注意（重要）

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

#### 7.4 その他の制限・動作上の注意

- **VRAM（GPU メモリ）の二重使用**: MCP は GUI とは別の `speech.dll` インスタンスをロードします。GUI でモデルを読み込んでいる状態で MCP の `synthesize` などを実行すると、**同じ GPU 上にモデルが 2 つロードされて VRAM を二重に消費します**（不足すると合成エラーやモデルロード失敗の原因になります）。同時に使わない場合は `unload_model` を呼ぶか MCP プロセスを終了させてください。
- **モデルの自動ダウンロード**: `synthesize`・`synthesize_script`・`design_voice` は対象モデルが未取得だと自動で `download_model` を開始します（ダウンロードの進捗は MCP の応答では返りません。完了まで応答がないだけです）。**エージェントの無限リトライで何度もダウンロードが走らないよう、失敗時は原因（ネットワーク・ディスク容量・カタログ取得失敗）を調べてから再試行**してください。
- **HTTP API との違い**: GUI 内の HTTP API（`serve`）は 1 つのモデルエンジンを共有してリクエストを処理しますが、MCP サーバーは別プロセスのエンジンを使います。HTTP API の合成は `effects` や読み辞書を適用しませんが、**MCP の `synthesize` は `effects` を適用でき、`apply_dictionary: true` で辞書も適用できます**。
- **ファイルの後始末**: `synthesize` を `out` 指定で何度も呼ぶと、出力 WAV のほかに `outputs/internal/<run_id>/` に各回の生 WAV（`01.wav`）やエフェクト処理中間ファイルが残ります（GUI と同じ仕様で、自動削除の掃除機能は MCP にはありません）。`register_voice`・`replace_voice_audio` で置き換えられた古い参照音声や、`delete_voice` 後の `voices/<id>/` のファイルも残ります。
- **パストラバーサル対策の範囲**: 台本の読み書き・削除（`get_script`・`update_script`・`delete_script` 等）の `script_id` は **32 文字の半角英数字のみ**許可するため、`..` などで `projects/` の外のファイルを指定することはできません。一方、`audio_path`・`reference_audio`・`out`・`continuation_wav` は**任意の絶対パス・相対パスを指定できる**ため、エージェント（MCP クライアント）の権限で書き込める任意の場所にファイルを書き出せます（`out` の既存ファイル上書きには注意してください）。
- **プロセスの終了処理**: MCP サーバーは内部でスレッドプール等を持たずシングルスレッドでリクエストを処理します（合成時の CUDA/Vulkan 処理は `speech.dll` 内で行われます）。`unload_model` やプロセス終了（stdin を閉じる）をしないまま放置すると、モデルをロードしたまま VRAM を占有し続けます。

- **学習は GUI 専用**: データセット作成と Speaker Inversion 学習（`学習` タブ）に MCP ツール・CLI・HTTP コマンドはありません。

#### 7.5 トラブルシューティング（MCP 固有）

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

## 構成

```text
Irodori-Rust-GUI/
├── Cargo.toml
├── src/
│   ├── main.rs      # エントリ（GUI / CLI / serve / play）
│   ├── app.rs       # egui UI（台本・声・学習・モデル・辞書・設定・履歴・まとめ書き出し）
│   ├── i18n.rs      # 6 言語 UI 文字列・言語状態・ヘルパー
│   ├── i18n/        # 翻訳テーブル（ui.rs / models.rs / backend.rs）
│   ├── mcp.rs       # 組み込み stdio MCP サーバー（エージェント操作・25 ツール）
│   ├── features.rs  # Undo/Redo 状態、入力データ、シグネチャ、まとめ WAV/ZIP
│   ├── server.rs    # ローカル HTTP API・句単位ストリーミング
│   ├── engine.rs    # speech.cpp エンジン・声ファイルのコンパイル（speech.exe voice）・バックグラウンドジョブ
│   ├── speech.rs    # speech.dll C ABI バインディング
│   ├── models.rs    # 9 モデル（F16 含む）の定義・カタログ・ダウンロード・SHA-256
│   ├── store.rs     # 設定・話者・台本・読み辞書・normalize_text・分割・書き出し
│   ├── longtext.rs  # モデル上限判定・品質優先チャンク生成・アンカー声・結合
│   ├── train.rs     # Speaker Inversion のデータセット作成パイプラインと学習オーケストレータ
│   └── audio.rs     # WAV I/O・FFmpeg・WASAPI 再生
├── trainer/         # 単体の学習クレート（irodori-trainer.exe のソース・candle 0.11＋safetensors）
├── md/              # 使用解説書（USAGE.md / USAGE.ja.md）・画像・changelog・リリースノート
├── runtime/speech/  # speech.cpp v0.19.0 バイナリ（MIT・Vulkan/CPU）
├── runtime/speech-cuda/  # speech.cpp v0.19.0 バイナリ（MIT・CUDA・CUDA 13 ランタイム DLL が必要）
├── assets/fonts/    # Zen Maru Gothic（SIL OFL 1.1）
├── licenses/        # 各ライセンス・THIRD-PARTY-NOTICES
├── models/          # GGUF モデル（実行時生成・gitignore）
├── training/        # 学習データセット（dataset.json・clips/・latents/）と .speaker.safetensors（gitignore）
├── voices/          # 登録話者（index.json・参照音声・アバター）
├── projects/        # 台本 JSON
├── config/          # settings.json / reading_dictionary.json
└── outputs/         # internal/（生音声）・exports/（書き出し）
```

データは `voices/index.json`、`projects/*.json`、`config/reading_dictionary.json`、`config/settings.json` に保存します。

## 検証済み（Windows 11 / RTX 5060 Ti 16GB / driver 621.47）

- `cargo test` / `cargo test --release`: **74 passed / 0 failed**（現在の `main`。`v1.0.4` タグ時点は 61 passed）— v1.0.5 で学習基盤のテスト 4 件（`slugify_handles_japanese_and_symbols`・`parse_asr_json_line_extracts_file_and_text`・`dataset_save_and_load_roundtrip`・`find_enhance_speech_exe_uses_active_runtime`）を追加; v1.0.4 で `build_options` の線形スケジュール／条件付き CFG 送信、公式 `normalize_text` の規則、引用符・小数点・送達タグ・スコープを考慮した `split_for_model_limits`、`Generation` の旧 JSON 互換デシリアライズと検証、`should_auto_split`、チャンクシード進行、クリーンなアンカー抜き出し、チャンク波形の結合・ポーズ、カスタム `.gguf` の `ResolvedModel`、`trim_wav_to_seconds`／10 ms フェード打ち切り／プレビュー WAV 生成、複数ファイルパスの重複除去、6 言語の i18n チェックのテストを追加; 加えて従来のモデル上限のみの長文分割（上限内は無分割・最小限のトークン／時間分割）・順次結合の無音検査・公式キャプション／タグ例の完全性と言語別非混在・人声抽出の計画・窓関数・固定アセットハッシュ・モデル状態のローカル自動更新・クローン対応拡張子（音声＋動画）・MP3 設定検証と CBR/ABR ビットレート制約・モード別 FFmpeg 引数生成・MP3 スキーマ／設定検証・HTTP `parse_request` の MP3 受理／拒否、辞書のタグ保護、長文分割の可逆性・タグ均衡、ファイル名サニタイズ、入力データの往復・未登録話者処理、Undo スナップショットの入力・アウトカム復元、まとめ WAV の結合値・ZIP エントリ名（WAV + TXT）、生成シグネチャ不一致の拒否、句分割、API リクエスト検証、音声効果 DSP（音量・抑揚エンベロープ・ポーズ調整）、6 言語テーブル検証（プレースホルダ数一致）・言語切替、MCP プロトコル/ツールスキーマ検証、ワークスペース系ツール、声のライフサイクル、モデル別名の大小無視・拡張子自動付与・`gap_seconds` によるセリフ間無音の挿入、モデル別名の共通変換・`bundle_gap_seconds` の範囲チェック・F16 フルサイズモデルの選択と非 Q8 化検証（HTTP API の F16 別名含む）、範囲タグ検査・タグ包囲／公式 Style Caption 例文ヘルパー、MCP スクリプト系ツールの `tag_issues` 警告、公式 7 範囲タグ・公式 tags.csv（17,425 件）・公式補完ロジック、MCP の Style/タグ案内と公式例文・タグ一覧の一致テスト。さらに後続コミットで、3000 フレーム参照上限へのフィット（`fit_reference_wavs_for_codec`・発話区間選択・無音圧縮・`parse_speech_ref_max_seconds`）と Mel-Band-RoFormer 人声抽出 DSP（Hann 窓・反射パディング・ステレオ→モノラル・BGM 漏れ抑制・55 Hz ハイパス）のテストを追加
- 実生成（Vulkan1 / RTX 5060 Ti）: 標準 v5 Q5_K（40 steps）・参照音声クローン・続き生成・PDD-4 Q8_0（4 steps・Voice caption + Style caption）
- **F16 フルサイズモデルの実測（4 系統すべて・Vulkan1 / RTX 5060 Ti）**:
  - 4 つの F16 GGUF すべてをアプリの `pull`（SHA-256 検証つき）でダウンロードし `models/` 配下に保存済み（`irodori-tts-v5:f16` 2,747,820,800 B・`v5-mf:f16` 2,727,357,792 B・`pdd4:f16` 2,849,323,584 B・`pdd2:f16` 2,849,159,488 B）。
  - CLI `synth` で 4 モデルとも実合成に成功（48 kHz / 24bit モノラル WAV・実測の長さ／ピーク: 標準 v5 F16 4.96 秒・0.983、v5-MF F16 3.76 秒・0.628、PDD-4 F16 3.96 秒・0.691、PDD-2 F16 3.24 秒・0.809）。
  - MCP `list_models` は 9 件を返し（`models_total: 9`・F16 4 件とも `fetched: true`）、MCP `synthesize` で別名 `"f16"`（→ `irodori-tts-v5:f16`）・大小混在 ID `"IRODORI-TTS-V5-PDD2:F16"`（→ `irodori-tts-v5-pdd2:f16`）の両方で合成に成功。
  - HTTP API でも `GET /v1/models` が 9 件（F16 4 件とも `fetched: true`）を返し、`POST /v1/irodori/synthesize` に `"model": "f16"` を送って HTTP 200・`audio/wav`（599,084 バイト）を取得。
- 音声効果の実測（PDD-4 Q8_0）: 処理後の音声が 5.68 秒 → 4.60 秒、ピーク 0.999 → 0.701
- HTTP API 実測（`serve --port 9898`）: GET 各エンドポイントと入力エラー、`/v1/irodori/synthesize` 参照音声付き WAV（200）、`/v1/audio/speech`（PDD-4・`voice_caption`・PCM 224,640 バイト = 1.56 秒 @48k 24bit）、ストリーミング WAV 3 句（`X-TTS-Segments: 3`・chunked・RIFF/WAVE・`0xFFFFFFFF`・PCM 789,120 バイト = 5.48 秒・非零サンプル確認）
- 試聴再生: `play outputs\test_hello.wav` で WASAPI（16bit ステレオ）再生を実測
- GUI（自動マウス操作）: Editor を 6 言語すべてで確認、French で全タブ（音声作成・声・モデル・辞書・クレジット・オプション設定）を確認、日本語 → 简体中文 の実切替と `config/settings.json` への保存を確認（全ボタン・全生成経路の GUI 操作は未実施）
- MCP サーバー（`irodori-rust.exe --mcp`・stdio JSON-RPC）: initialize/tools/list（25 ツール）、get_status/list_devices/list_models/list_voices、synthesize（PDD-4・4.28 秒 WAV 616,364 バイト）、design_voice（7.04 秒候補 1 件）、register_voice、create_script → synthesize_script（続き生成を含む 2 枚・失敗 0）→ export_bundle（WAV 685,484 バイト）→ delete_script/delete_voice、テスト生成物の後片付けまで確認
- MCP 改善後の再検証: エンジン・ストレージ層のエラーが英語（`Reference audio must be 1–120 seconds.`）で返ること、`IRODORI-TTS-V5:Q5_K`・`PDD_4` など大小混在 ID・別名の解決、拡張子なし `out` への `.wav` 自動付与、`synthesize_script` の一時 `generation` 上書き（保存台本の既定値を変更しない）を確認。`export_bundle` の `gap_seconds: 0.4` で 9 セリフ 3 話者の会話 WAV が 56.28 秒（8,104,364 バイト・53.08 秒＋8 × 0.4 秒）になることを実測
- MP3 出力・音質設定の実機検証（PDD-4 Q8_0・Vulkan1 / RTX 5060 Ti・FFmpeg 7.1-full `libmp3lame`）:
  - CLI `synth`: VBR（`--mp3-mode vbr --mp3-vbr-quality 2`）で `codec=mp3`・48,000 Hz・モノラル・デコード後 3.88 秒・peak 0.999。CBR（`--mp3-mode cbr --mp3-bitrate 192 --mp3-sample-rate 44100 --mp3-channels 2 --format mp3`）で `codec=mp3`・**44,100 Hz・2ch・ビットレート 192,000 bps ぴったり**・デコード後 3.08 秒・peak 0.905。ABR（`--mp3-mode abr --mp3-bitrate 160`）で `codec=mp3`（ABR 制御）・デコード後 2.40 秒・peak 0.897。不正な CBR（`--mp3-bitrate 150`）は終了コード `1`・`CBR bitrate 150 kbps is not valid at 48000 Hz. Allowed kbps values: ...` のエラーを出して MP3 ファイルを残さないことを確認。通常の `--out`（`.wav`）は従来どおり 24bit PCM の `RIFF/WAVE` を出力。
  - HTTP API: `POST /v1/irodori/synthesize` に `response_format: "mp3"`・`mp3_mode: "cbr"`・`mp3_bitrate_kbps: 128`・`mp3_sample_rate: 44100`・`mp3_channels: 2` を送信 → HTTP 200・`Content-Type: audio/mpeg`・`X-Sample-Rate: 44100`・MP3 が 44,100 Hz・2ch・**128,000 bps ぴったり**・peak 0.881 で返ることを確認。既定の WAV は `audio/wav`（RIFF/WAVE）のまま。`mp3` と `stream=true` の併用・`mp3_vbr_quality: 10` はどちらも HTTP 400 を確認。
  - MCP: `get_settings` が 28 キーを返すこと、`update_settings` が MP3 項目を保存し不正値（`mp3_bitrate_kbps: 999`・`mp3_sample_rate: 22051`）を拒否することを確認。`synthesize` に `format: "mp3"` と拡張子なしの `out` を渡すと `.mp3` が自動付与され `format: "mp3"` が返り、`duration_seconds` 3.08 秒が実デコード長 3.08 秒と一致。`out` の `.mp3` 拡張子だけでも MP3 と判定され CBR 160,000 bps ぴったりの出力を確認。`synthesize_script` に `output_format: "mp3"` を渡すと 2 枚とも `.mp3` で自動書き出され（`settings.json` は不変）、`export_bundle`（`format: "mp3"`・`gap_seconds: 0.3`）で 11.54 秒の MP3（戻り値 `duration_seconds` 11.54・実デコード 11.54 秒・peak 0.962）が作られることを確認。実 GUI のオプション設定画面で「出力形式: MP3」と MP3 音質設定パネル（および上部バー `v1.0.0`）が正しく表示されることも確認。検証で作った一時ファイル・一時設定はすべて削除・バイト一致復元済み。
- **v1.0.4 検証（実 CUDA0 スモークテスト・RTX 5060 Ti・`Irodori-TTS-1.3B-v5-F16.gguf`）** — 詳細な表は [v1.0.4 リリースノート](../md/release-notes-v1.0.4.md) を参照:
  - `--checkpoint` + CFG + `--max-seconds 15` + `--no-split-long-text`: 4.68 秒・RMS 0.15634・ピーク 0.94831・クリップ 0、`[timings] model_load=982.9ms, synthesize=8706.4ms, total=9700.8ms, post_process=1.9ms`。
  - `--max-ref-seconds 5` + `--ref-normalize-db none`: 4.48 秒・RMS 0.16810・ピーク 0.91202・クリップ 0、`model_load=994.0ms, reference_prepare=3377.1ms, synthesize=4020.5ms, total=8410.2ms, post_process=2.1ms`。
  - 引用符付き長文 + `--voice-caption` + `--chunk-pause 0.3`（結合）: 54.86 秒・RMS 0.12901・ピーク 0.83257・クリップ 0、`chunk_01=12873.8ms, anchor_voice=6983.7ms, chunk_02=4278.0ms, join_chunks=1.1ms, total=24151.0ms, post_process=11.3ms`（`anchor_clean.wav` 12.00 秒・`chunk_001.wav` 47.52 秒・`chunk_002.wav` 7.04 秒）。
  - リポジトリ直下の正式実行ファイル: `irodori-rust 1.0.4`。`0308e36` で計測した 20,846,080 バイトのビルドの SHA-256 は `a8a4cdd21075aedd76499d8040441111f6ecedcb9489fde82349c4553d44e628`。現在の `main`（コミット `fb85ae9`「Remove 120-second upper limit on reference audio…」および `1c4d9e2`「Fix speech.cpp 3000-frame reference overflow and upgrade vocal extraction to Mel-Band-RoFormer CUDA」後）は 20,914,688 バイトの実行ファイルで SHA-256 は `722df54c604fd81d7a2c08b8fb47ba02a859c4b383f827bcd8d06089196072c3`。
- 動画からのクローン実機検証（FFmpeg で音声つき MP4・MKV と無音 MP4 を作成・元の音声は本物の TTS 音声・PDD-4 Q8_0・Vulkan1 / RTX 5060 Ti・FFmpeg 7.1-full）:
  - MCP `register_voice` に `sample.mp4`（H.264 + AAC）を指定 → `voices/<id>/*.wav` が **48 kHz・モノラル・24-bit PCM**・長さ 6.123 秒・peak 0.78（881,708 B）で保存。登録したその声（`voice`）で `synthesize` を実行してクローン合成が成功し、別の文章の WAV（2.92 秒・peak 0.986）が生成されました。`sample.mkv` の登録も成功（6.144 秒・peak 0.78）、`sample.mp3` の音声クローンも従来どおり成功（6.12 秒）しています。
  - 音声トラックなしの `silent.mp4` の登録は `isError: true`（`No audio track found in ... Choose an audio file or a video with an audio track.`）で拒否され、`voices/index.json` の件数は不変・中途ファイルや空フォルダも残りません。
  - `replace_voice_audio` に `sample.mkv` を指定した差し替えも成功（6.144 秒の WAV）。MCP `synthesize` で `reference_audio` に直接 `sample.mp4` を渡すクローン合成も成功（3.12 秒・peak 0.922）、CLI `--ref-wav sample.mp4` も終了コード `0`（WAV 3.28 秒・peak 0.87）、HTTP `POST /v1/irodori/synthesize` に `reference_audio` = `sample.mkv` を渡すと HTTP 200・`audio/wav`（4.04 秒・peak 0.816）を返しました。
  - 実 GUI 検証（ユーザー設定を共有しない一時 `IRODORI_ROOT` で実行）：**手元の音声・動画からクローン登録** の欄に `.mp4` パスと名前を貼り付けて「この音声で登録」を押すと、`voices/index.json` に `GUI動画クローン` が追加され（3 → 4 件）、48 kHz・モノラル・24-bit・6.123 秒の参照音声 WAV が保存されました。検証プロセス・ジャンクション・一時ファイルはすべて削除し、元の `settings.json`・`voices/index.json` はバイト一致で復元済みです。

- 人声のみ抽出回路（BGM・音楽除去・エンジンとは別プロセスで実行）の実機検証 — BGM が大きい 64.0 秒の動画（AAC 44.1 kHz ステレオ）を素材に、モデル `irodori-tts-v5:q5_k`・seed 12345・ASR は `reazonspeech-v2` で測定:
  - クローン生成音声の「話していない合間」の音量（`silero-vad` の非発話区間 RMS）: 人声抽出なしの従来クローンでは **-22.4 dBFS**（合間にも音が鳴り続ける状態）だったものが、人声抽出回路を通したクローンでは **-53.8 dBFS（約 31.4 dB 低減）** まで低下しました（参考: BGM なしのクリーンな参照音声では -62.6 dBFS）。生成音声の ASR 文字起こしも指定した文章どおり（t1・t2 ともに）に聞き取れています。
  - 保存される人声のみの参照 WAV は **48,000 Hz・モノラル・24-bit PCM（`pcm_s24le`）・長さ 63.994 秒**（9,215,268 B）で、ASR でも元の自己紹介の本文が保たれていることを確認（語尾を傷めないようゲート／エキスパンダーは掛けていません）。
  - 時間の実測: 人声抽出の子プロセス単体（モデル・ランタイム取得済み・64 秒動画）は **31.55 秒**。キャッシュのない 10 秒 MP4 を `CLI synth --ref-wav` に渡した場合（人声抽出＋クローン合成の合計）は **18.2 秒**（終了コード 0）。最初の 1 回（ランタイムと約 316 MB のモデルを自動 DL・SHA-256 検証込み）は **76.8 秒**で完了し、2 回目以降のキャッシュ再利用時の合成は **11.1 秒**でした。
  - MCP 実測（`tools/list` は **25 ツール**のまま・`register_voice`／`replace_voice_audio`／`synthesize` に任意引数 `extract_voice` が追加されていることを確認）: `register_voice` に動画を渡して `extract_voice` を省略すると既定で人声抽出が走り（`isError: false`・**26.8 秒**・保存 WAV は 48 kHz・モノラル・24-bit・63.994 秒）、その声での `synthesize` も成功（非発話部 RMS -46.0 dBFS）。`replace_voice_audio` に動画を渡した場合も省略時に人声抽出が走り成功（**26.7 秒**・`duration_seconds` 63.994）。`synthesize` に `reference_audio` で動画を直接渡す場合（`pdd-4`・`extract_voice` 省略）も成功（キャッシュ使用で **2.7 秒**・非発話部 RMS -49.9 dBFS）。WAV を `extract_voice` 省略で登録した場合は従来の簡易変換経路（0.06 秒）のままであること（非回帰）も確認済みです。検証で作った一時の声・フォルダ・ジャンクションはすべて削除し、元の `voices/index.json`・`settings.json`・`projects` はバイト一致で復元済みです。

- **参照フィットと Mel-Band-RoFormer CUDA 人声抽出の検証（`fb85ae9` / `1c4d9e2` 後）**:
  - Phase 1（`speech.exe voice` + 3 WAV 合計 **118.5 秒**）: **exit 0**、出力 `voice_test.gguf` **379,936 バイト**（`out_of_range` なし）。
  - Phase 2（RTX 5060 Ti・CUDA GPU、実声 8 秒＋前後 3 秒ステレオ BGM 計 14.00 秒、75% オーバーラップ 8 チャンク）: 実行時間 **5.23 秒**（`vocal-device:CUDA GPU`、`chunk0: 916 ms`）、イントロ BGM 抑圧 **117.5 dB**（0.1084 → 0.000000）、アウトロ **60.7 dB**（0.000099）、クリーン原音声との相関 **0.9949**、SDR **19.9 dB**、RMS 0.0249 → 0.0247、peak **0.1902**、clip **0**、`finite: True`。

- **v1.0.5 の検証** — 詳細な表は [v1.0.5 リリースノート](../md/release-notes-v1.0.5.md) を参照（RTX 5060 Ti）:
  - `cargo test --quiet`: **74 passed / 0 failed**、`cargo build --release` 成功。リポジトリ直下の `irodori-rust.exe` は `irodori-rust 1.0.5`（21361664 バイト・SHA-256 `07a645eaf97962245d53f1eba09c543dc0480f79c24fbabe1b8c09c7b7763ab4`）。
  - `RE-USE`（5.68 秒 @ 48 kHz・`--chunk-size-in-seconds 30`）: スカラー Conv2D の `CUDA0` 4.080 秒（RTFx 1.39）→ チャンク化 FP32 `im2col` ＋ cuBLAS TF32 `CONV_2D` の `CUDA0` **1.497 秒（RTFx 3.79）**、`Vulkan1` 2.031 秒（RTFx 2.80）、`CUDA0` と `Vulkan1` の波形 `corr = 0.99999975`・`rel_rms_diff = 7.11e-04`。
  - `ReazonSpeech v2` ASR（`CUDA0`）: `exit = 0`（アイドル時 RTFx 30.8）。`runtime/speech-cuda/` は `GGML_OP_MAMBA1` と `GGML_CUDA_FA=ON`（FlashAttention カーネルシンボル 1,016 個）で再ビルド済み。
  - `irodori-trainer.exe`（リポジトリ直下のローカルビルド・git 管理外）: 66,545,152 バイト・SHA-256 `a725f2ad6f6f1767028d09404385fd33ecacf3b19aeae455fec64a6b4a57ad6b`。

## 制限

- HTTP の `response_format` は `wav`・`pcm`・非ストリーミングの `mp3` のみ対応（FLAC / OGG 出力は非対応。`mp3` は `stream: true` と併用不可）。すべての MP3 出力（GUI 自動書き出し・まとめMP3保存・CLI・HTTP・MCP）には `libmp3lame` 搭載の FFmpeg が必要です
- WebSocket ストリーミングなし（HTTP chunked のみ）
- 連続再生（プレイリスト自動再生）と「名前を付けて保存」ダイアログは未実装（自動書き出しとまとめ書き出しは利用可能）
- 旧ビルドで生成した結果（シグネチャなし）はまとめ音声の対象外です（再生成してください）
- CLI のヘルプ・CLI 固有メッセージは日本語のみです（GUI は 6 言語対応）
- 中国語 UI は Windows の CJK フォント（Microsoft YaHei / Microsoft JhengHei）に依存します。無い環境では Zen Maru Gothic にフォールバックし、一部の中国語文字が表示できない場合があります
- 組み込み MCP サーバーは stdio トランスポート（改行区切り JSON-RPC）のみで、ツール呼び出しは順次処理されます
- 人声抽出（BGM・音楽除去）には FFmpeg が必要で、初回実行時は Mel-Band-RoFormer 声モデル（`melband_roformer_vocals_fp16_fused.onnx`・494,813,618 バイト≒約 472 MB・MIT）と ONNX Runtime GPU 1.32.0（CUDA プロバイダ＋CPU フォールバック）を `models/vocal-extract/` にダウンロードします（SHA-256 検証つき）。分離は CUDA Execution Provider が使える環境では自動で CUDA、それ以外は CPU で実行されます（v1.0.4 で入力長の上限を撤去。サブプロセスのタイムアウトは 30 分）。
- エンジン側（`speech.cpp` v0.19.0）に残る差異は `speech.cpp` の拡張または公式 PyTorch ランタイムが必要です（Rust 側の差異はすべて解消済み。詳細は [v1.0.4 リリースノート](../md/release-notes-v1.0.4.md) §10）: 動的 PEFT LoRA アダプタ読み込み（`--lora-adapter`）、標準 v5 / v5-MF 向け公式 24 kHz LFM Fast Decoder への差し替え、24 ステップの区分 `t_schedule_mode = "nonuniform"` グリッド、単体の Duration Predictor 問い合わせ、ゼロラウンドトリップの生 latent テンソル入出力、Unigram の稀トークン分割、GPU バッチ推論、SilentCipher 音声ウォーターマーク。静的にマージした LoRA モデルを `.gguf` に変換したものは `--checkpoint`／`Local .gguf…` で読み込めます
- Speaker Inversion 学習とデータセット作成は GUI の `学習` タブからのみ利用できます（CLI・HTTP API・MCP のツールやコマンドはありません）。学習には `trainer/` からビルドした `irodori-trainer.exe`（リポジトリには同梱せず）と、`models/` 配下の Silero VAD・ReazonSpeech v2・（RE-USE を有効にする場合は）RE-USE の GGUF が必要です
- 学習が最適化するのは話者埋め込み（`speaker_embedding`・形状 `[tokens, speaker_dim]`）のみで、ベースモデルの重みは変更しません。継続学習（初期 `.speaker.safetensors`）では同じ `tokens` 値を指定する必要があります
- 学習を開始すると、GPU VRAM を空けるために読み込み済みの TTS モデルをメモリから解放します

## クレジット・ライセンス

- **本プロジェクト: MIT License**（[LICENSE](../LICENSE)）
- 推論エンジン: **nyosegawa / speech.cpp v0.19.0**（MIT・GGML / Vulkan / CUDA / CPU）
- モデル: **Aratako / Irodori-TTS-v5-Small・v5-Small-MF**（MIT）、**DeNA / Irodori-TTS-v5-Small-PDD-4step・PDD-2step**（MIT）、GGUF 変換 **sakasegawa**（MIT）
- フォント: **Zen Maru Gothic**（SIL Open Font License 1.1）。中国語 UI とアイコンは Windows のシステムフォント（Microsoft YaHei / Microsoft JhengHei / Segoe UI Symbol）を実行時に使用（同梱なし）
- 音声変換: **FFmpeg**（LGPL ビルドをシステムから利用）
- タグ候補: **Aratako / Irodori-TTS** の `docs/tags.csv`（MIT）
- 人声分離: **Mel-Band-RoFormer vocals ONNX モデル**（Kim Vocal 2・`nyatori/mel-band-roformer-vocals-onnx`・`smank/mel-band-roformer-vocals-onnx`／`KimberleyJSN/melbandroformer` の FP16 fused-Attention 変換・MIT）と **ONNX Runtime GPU 1.32.0**（`Microsoft.ML.OnnxRuntime.Gpu.Windows`・MIT・CUDA Execution Provider と自動 CPU フォールバック。初回の人声抽出時に別途自動取得）
- Speaker Inversion 学習（`trainer/` → `irodori-trainer.exe`）: **candle-core / candle-nn 0.11**（MIT OR Apache-2.0）・**safetensors 0.5**（Apache-2.0・Hugging Face）。データセット作成で `speech.exe` 経由で使うモデル: **Silero VAD**（MIT）・**ReazonSpeech NeMo v2**（Apache-2.0）・**NVIDIA NemotronLabs RE-USE**（CC-BY-4.0 / NVIDIA Open Model License）

詳細は `licenses/THIRD-PARTY-NOTICES.md` を参照してください。

## 注意

- 本人の明示的な同意のない声の複製・なりすまし、人をだます音声や誤情報の拡散は禁止されています。
- 生成物の利用は適用される利用条件と法令に従い、利用者の責任で行ってください。
