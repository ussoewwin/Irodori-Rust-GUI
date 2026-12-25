# Vulkan と CUDA の比較レポート — Irodori-Rust / speech.cpp v0.19.0

測定日: 2026-12-25 (JST)  
対象アプリ: Irodori-Rust-GUI v1.0.2（speech.cpp v0.19.0、C API 4.7、ggml コミット `2e03212`）  
実行環境: Windows 11 Pro x64（ビルド 10.0.26300）

本書は、この機械で実施した Vulkan 対 CUDA の全テスト結果（最終構成・探索的計測・ステージ別時間・プロセス単位の VRAM・理論的解説・未測定項目）を記録したものです。

---

## 1. 結論（要約）

- 両バックエンドは**同じ物理 GPU**（NVIDIA GeForce RTX 5060 Ti、16 GB、計算能力 12.0）上で動作し、同じ SM / Tensor Core へ別のソフトウェア経路で到達しています。
- **エンドツーエンドの合成時間（プロセス起動・モデル読み込み・合成・WAV 保存を含む）:**

| 条件 | Vulkan1 | CUDA0（BF16 自動設定） | 結果 |
|---|---:|---:|---|
| 短い文（17 文字）— 3 回の中央値 | 3.20 秒 | 3.35 秒 | CUDA が約 5% 遅い |
| 中程度（105 文字）— 3 回の中央値 | 5.95 秒 | 5.92 秒 | 実質同等 |
| 長文（231 文字）— 2 回の中央値 | 11.31 秒 | 10.63 秒 | CUDA が約 6% 速い |
| 60 秒固定長 — 各 1 回 | 13.45 秒 | 12.76 秒 | CUDA が約 5% 速い |

- **ステージ別（シンセサイザー内部の計測）:** 長文（231 文字）では `sampling` は CUDA が速く（6.869 秒 vs Vulkan 7.194 秒）、`codec` は CUDA が遅い（1.810 秒 vs Vulkan 1.527 秒）。短文・中文では CUDA の固定オーバーヘッドとわずかに遅い `sampling` が利得を打ち消します。
- **プロセス単位の VRAM ピーク（`GPU Process Memory\Dedicated Usage`、F16 モデル、重みのみ約 2,620 MiB）:**

| 条件 | Vulkan1 | CUDA0 | 結果 |
|---|---:|---:|---|
| 短い文（17 文字） | 2,956〜3,008 MiB | 3,160 MiB | CUDA が約 150〜200 MiB 多い（固定オーバーヘッド） |
| 中程度（105 文字） | 3,426〜3,999 MiB | 3,280 MiB | CUDA が約 150〜700 MiB 少ない |
| 60 秒固定長 | 4,803 MiB | 3,842 MiB | CUDA が約 960 MiB 少ない（約 20% 減） |

- **結論:** この TTS ワークロードでは両バックエンドは同じ性能クラスです。CUDA が劇的に速いわけではなく、中程度ではほぼ同等、長文・60 秒ではわずかに速く、非常に短い入力ではわずかに遅いという結果でした。VRAM は、短文では CUDA の方が多く使いますが、長文ではこの GPU 上で明確に少なくなります。

---

## 2. テスト環境

| 項目 | 値 |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Ti、16,311 MiB（GPU 報告合計: CUDA 17.1 GB / Vulkan 16.8 GB） |
| 計算能力 | 12.0（Blackwell） |
| NVIDIA ドライバー | NVIDIA-SMI 621.47、CUDA UMD 13.5 |
| CUDA ビルドに使用した CUDA Toolkit | 13.4（nvcc 13.4.92） |
| ホストコンパイラ | MSVC 19.52.37032.0（Visual Studio 18 Community） |
| CPU | AMD Ryzen 9 7900 12-Core（24 論理プロセッサ） |
| システム RAM | 61.6 GB |
| 使用モデル | Irodori-TTS-1.3B-v5-F16.gguf（`irodori-tts-v5:f16`）、2,747,820,800 バイト（重み 2,620.3 MiB）、既定 40 ステップ |
| その他モデル | Q5_K / Q8_0 / v5-MF / PDD-4 / PDD-2 は未取得のため**未測定** |
| 入力音声 | 登録話者の参照 WAV 1 本（1〜120 秒クラス）、`--seed 42`、Style Caption / Voice Caption なし |
| GPU の他プロセス | デスクトップの他アプリ（ブラウザ・画像ツール・Python 等）が常在し、セッション中に GPU 全体の使用量が 2.7〜7.8 GB の間で変動。速度計測は GPU 使用率が低い時間帯（おおむね 0〜22%）に実施。VRAM はプロセス単位で計測（§6） |
| 使用バイナリ | `target/release/irodori-rust.exe`（リポジトリ直下の `irodori-rust.exe` と同一ソース）。`devices` の出力は `speech.cpp 0.19.0` |

---

## 3. 比較したランタイム

### 3.1 Vulkan ランタイム（既存・無変更）

- ディレクトリ: `runtime/speech/`
- speech.cpp v0.19.0 公式の Vulkan/CPU ビルド（`speech.exe`、`speech.dll`、`ggml.dll`、`ggml-base.dll`、`ggml-vulkan.dll`、`ggml-cpu-*.dll`）。
- `speech.exe devices` の出力:

```
Vulkan0    igpu  AMD Radeon(TM) Graphics, 51.1 GB, 48.6 GB free
Vulkan1    gpu   NVIDIA GeForce RTX 5060 Ti, 16.8 GB, 16.0 GB free
CPU        cpu   AMD Ryzen 9 7900 12-Core Processor, 66.2 GB, ...
```

- Irodori-Rust の `devices`（自動選択）は `Vulkan1`（ディスクリート GPU）を選択します（iGPU は別エントリとして列挙）。

### 3.2 CUDA ランタイム（新規）

- ディレクトリ: `runtime/speech-cuda/`（14 ファイル）: `speech.exe`、`speech.dll`、`ggml.dll`、`ggml-base.dll`、`ggml-cuda.dll`（36,808,704 バイト）、および 10 個の `ggml-cpu-*.dll`。
- speech.cpp **v0.19.0** を、既存ランタイムと同一の ggml サブモジュールコミット `2e03212` でビルド:
  - `GGML_CUDA=ON`、`GGML_VULKAN=OFF`、`BUILD_SHARED_LIBS=ON`、`GGML_BACKEND_DL=ON`、`GGML_CPU_ALL_VARIANTS=ON`、`GGML_NATIVE=OFF`、`GGML_OPENMP=OFF`、`CMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded`、`CMAKE_CUDA_ARCHITECTURES=120a-real`。
  - `GGML_CUDA_FA`（FlashAttention CUDA カーネル）は既定 ON のまま有効。
  - ggml / speech.cpp の数学実装は無変更。CUDA 13.4 ツールキットと MSVC 19.52 を CMake + Ninja で使用。
- CUDA ランタイムの `cudart64_13.dll`、`cublas64_13.dll`、`cublasLt64_13.dll` は**リポジトリに同梱していません**。実行時に `CUDA_PATH` または標準の `%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v*\bin\x64` から探索し、DLL 検索パスへ追加します。
- `speech.exe devices`（CUDA ビルド、CUDA ツールキット DLL を検索パスに追加した状態）:

```
CUDA0      gpu   NVIDIA GeForce RTX 5060 Ti, 17.1 GB, 15.9 GB free
CPU        cpu   AMD Ryzen 9 7900 12-Core Processor, 66.2 GB, ...
```

- Irodori-Rust の `devices`（自動選択）は `CUDA0` を選択します。

### 3.3 選択・フォールバック動作（実測）

| 条件 | 結果 |
|---|---|
| 上書きなし、PATH に CUDA エントリあり | `CUDA0`、`CPU` を列挙し、自動選択は CUDA0 |
| 上書きなし、PATH から CUDA エントリをすべて除去し `CUDA_PATH` も未設定 | それでも `CUDA0`、`CPU`（`ProgramFiles` 配下の標準 CUDA ツールキットフォルダを探索） |
| `CUDA_VISIBLE_DEVICES=-1`（CUDA デバイスなし / AMD・Intel 経路の模擬）、PATH 除去 | `Vulkan0`（iGPU）、`Vulkan1`（RTX 5060 Ti）、`CPU` — `runtime/speech` へフォールバック |
| `IRODORI_SPEECH_DIR` 上書き | 常に優先（一部の強制 A/B テストで使用） |

CUDA ランタイム選択時、`GGML_CUDA_CUBLAS_COMPUTE_TYPE` が未設定ならアプリが自動的に `bf16` を設定します。

### 3.4 CUDA の基準値メモ（既定計算型 vs BF16）

自動 BF16 設定を入れる前、CUDA は既定の cuBLAS 計算型で動作していました。同じワークロード（105 文字、モデル読み込み後の HTTP 定常リクエスト）では次の結果でした:

| CUDA cuBLAS 計算型 | 初回リクエスト（読み込み含む） | 定常リクエスト（中央値） |
|---|---:|---:|
| 既定 | 6.64 秒 | 4.95 秒 |
| `f32` | 6.34 秒 | 4.62 秒 |
| `f16` | 5.59 秒 | 4.21 秒 |
| `bf16` | 5.37 秒 | 4.07 秒 |
| Vulkan（同じテスト系列） | 6.20 秒 | 4.08 秒 |

この系列では `bf16` が最速の CUDA 設定だったため、環境変数が未設定のときの CUDA ランタイムの自動既定値にしました。

---

## 4. テスト入力とコマンド

テキスト入力（すべて日本語。標準 v5 F16 モデル・既定 40 ステップ・同じ参照 WAV・seed 42）:

| 名前 | テキスト | 文字数 | 生成された音声長（概算） |
|---|---|---:|---:|
| Short | `こんにちは。今日はいい天気ですね。` | 17 | 約 3.7 秒 |
| Medium | `おはようございます。今日はいい天気ですね。` × 5 | 105 | 約 23.1 秒 |
| Long | `おはようございます。今日はいい天気ですね。` × 11 | 231 | 約 47.2〜47.3 秒 |
| 60 秒固定 | Short のテキストに `--seconds 60` | 17 | 60 秒 |

CLI コマンドのひな形（計測値はこのプロセス全体の実時間）:

```
irodori-rust.exe synth --model irodori-tts-v5:f16 ^
  --text "<テキスト>" --ref-wav "<参照音声 WAV>" ^
  --seed 42 --out out.wav [--seconds 60]
```

- Vulkan 実行: `IRODORI_SPEECH_DIR=<repo>\runtime\speech`（CUDA が使えない既定状態でも同じ）。
- CUDA 実行: PATH から CUDA エントリを除いた状態での自動選択（最終計測）、または明示的に `IRODORI_SPEECH_DIR=<repo>\runtime\speech-cuda` と PATH の CUDA `bin\x64` を併用（探索的計測）。CLI 出力の `実行機器: CUDA0` / `Vulkan1` で確認。
- HTTP 定常テストは `irodori-rust.exe serve --host 127.0.0.1 --port 9899` を使用。初回リクエストでモデルを読み込み、以降のリクエストで再利用しました。HTTP API では起動ごとの認証トークンが必要です。
- 参照 WAV のパスはローカルなユーザーデータのため本書には記載しません。

---

## 5. 速度の計測結果

### 5.1 最終構成 — CLI エンドツーエンド実時間

各計測は 1 回のプロセス実行です（プロセス起動 + モデル読み込み + トークン化 + sampling + codec + WAV 書き出し）。GPU はほぼアイドル状態（実行前後に使用率 0〜22% を確認）でした。

| 条件 | ランタイム | 各回の実測（秒） | 中央値（秒） |
|---|---|---:|---:|
| 短い文（17 文字） | Vulkan1 | 3.20, 3.14, 3.23 | **3.20** |
| 短い文（17 文字） | CUDA0（BF16） | 3.25, 3.69, 3.35 | **3.35** |
| 中程度（105 文字） | Vulkan1 | 5.95, 5.85, 5.97 | **5.95** |
| 中程度（105 文字） | CUDA0（BF16） | 5.90, 5.92, 6.00 | **5.92** |
| 長文（231 文字） | Vulkan1 | 11.09, 11.53 | **11.31** |
| 長文（231 文字） | CUDA0（BF16） | 10.69, 10.57 | **10.63** |
| 60 秒固定 | Vulkan1 | 13.45 | 13.45 |
| 60 秒固定 | CUDA0（BF16） | 12.76 | 12.76 |

比（CUDA / Vulkan）: 短文 **1.05 倍**（CUDA が約 5% 遅い）、中文 **1.00 倍**、長文 **0.94 倍**（CUDA が約 6% 速い）、60 秒固定 **0.95 倍**（CUDA が約 5% 速い）。

### 5.2 探索的 CLI 計測 — CUDA 既定計算型

自動 BF16 設定を入れる前に計測したものです（CUDA は既定の cuBLAS 計算型）。同じコマンド・同じモデルでの記録として併記します。

| 条件 | ランタイム | 各回の実測（秒） | 中央値（秒） |
|---|---|---:|---:|
| 短い文（17 文字） | Vulkan1 | 3.77, 3.49 | 3.63 |
| 短い文（17 文字） | CUDA0（既定） | 4.35, 3.62 | 3.99 |
| 42 文字テキスト | Vulkan1 | 3.89, 3.96 | 3.92 |
| 42 文字テキスト | CUDA0（既定） | 4.21, 4.16 | 4.18 |
| 中程度（105 文字） | Vulkan1 | 6.23, 6.22 | 6.23 |
| 中程度（105 文字） | CUDA0（既定） | 6.47, 6.39 | 6.43 |

### 5.3 HTTP 定常合成（モデル読み込み済み）

105 文字のテキストを、初回リクエストでモデルを読み込んだ後に各ランタイム 1 サーバープロセスで 3 リクエストずつ計測しました（ループバック上の生 HTTP で計測）。この計測は CUDA 既定計算型（BF16 自動設定前）です。

| ランタイム | リクエスト 1（モデル読み込み含む） | リクエスト 2 | リクエスト 3 |
|---|---:|---:|---:|
| Vulkan1 | 5.40 秒 | 4.05 秒 | 4.10 秒 |
| CUDA0（既定） | 5.77 秒 | 4.58 秒 | 4.63 秒 |

この系列では BF16 設定なしの CUDA 定常は Vulkan より約 12% 遅かったですが、§3.4 の BF16 系列では CUDA 定常は約 4.07 秒となり、Vulkan の約 4.08 秒と同等になりました。

### 5.4 ステージ別時間（一時的な計測入り speech.cpp）

同じ speech.cpp v0.19.0 に一時的な計測出力を入れて、シンセサイザー内部のタイマーを記録しました（計測コードは後に除去済み。出荷する `runtime/speech-cuda/speech.dll` にデバッグ文字列はありません）。値はプロセス起動とモデル読み込みを除いたシンセサイザー計算時間です。

| 入力 | ランタイム | text（秒） | sampling（秒） | codec（秒） | first_audio（秒） | total（秒） | frames | tokens | samples |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 105 文字 | Vulkan1 | 0.030 | 3.043 | 0.766 | 0.440 | 3.839 | 578 | 36 | 1,109,760 |
| 105 文字 | CUDA0（既定） | 0.055 | 3.648 | 0.833 | 0.654 | 4.538 | 577 | 36 | 1,107,840 |
| 105 文字 | CUDA0（BF16） | 0.087 | 3.126 | 0.899 | 0.624 | 4.111 | 579 | 36 | 1,111,680 |
| 231 文字 | Vulkan1 | 0.047 | 7.194 | 1.527 | 0.463 | 8.769 | 1180 | 78 | 2,265,600 |
| 231 文字 | CUDA0（BF16） | 0.088 | 6.869 | 1.810 | 0.695 | 8.768 | 1182 | 78 | 2,269,440 |

同じ計測実行のプロセス全体の実時間: 105 文字 — Vulkan 5.73 秒、CUDA 既定 6.00 秒、CUDA BF16 5.62 秒。231 文字 — Vulkan 11.23 秒、CUDA BF16 10.53 秒（モデル読み込みを含む）。

ステージの解釈:

- `text`（テキストエンコーダ / 条件準備）は無視できるほど小さい（0.03〜0.09 秒）。
- `sampling`（DiT の flow matching ステップ）が両バックエンドで支配的（3.0〜7.2 秒）。231 文字では CUDA BF16 の sampling が Vulkan より **4.5% 速い**。105 文字では Vulkan より約 2.7% 遅い。
- `codec`（波形デコード）は 105 文字で 0.77〜0.90 秒、231 文字で 1.53〜1.81 秒。今回の計測では Vulkan の codec が速い。
- `first_audio`（最初の音声が出るまで）は CUDA が遅い（0.62〜0.70 秒 vs Vulkan 0.44〜0.46 秒）。最初の sampling ブロックと codec ウィンドウの後に最初の音声が出ます。

### 5.5 出力サイズ・決定性について

| 条件 | Vulkan1 の出力 | CUDA0 の出力 |
|---|---|---|
| Short（17 文字） | 610,604 バイト | 610,604 バイト |
| Medium（105 文字・探索的計測） | 3,329,324 バイト（約 23.1 秒） | 3,323,564 バイト（約 23.1 秒） |
| 60 秒固定 | 8,640,044 バイト | 8,640,044 バイト |

- 同じ seed 42 を使用しましたが、両バックエンドでは frame 数・sample 数がわずかに異なります（例: 105 文字で 578 vs 577/579 frames、231 文字で 1180 vs 1182 frames）。そのため同じ入力でもバイトサイズが少し異なることがあります。バックエンド間の出力は**ビット一致を前提としていません**。
- 音声品質・明瞭度・試聴テストは実施していません。本書は速度・VRAM・デバイス選択のみの計測です。バックエンド間の品質同等性は**未測定**です。

### 5.6 追加のデバイステスト

- 環境変数上書きなし・PATH の CUDA ディレクトリ除去で `irodori-rust.exe devices`: `CUDA0`、`CPU` を列挙し、CUDA0 を自動選択。
- CUDA ランタイム選択で `irodori-rust.exe models`: 正常動作。F16 モデルを取得済みとして表示し、CUDA ディレクトリの `speech.exe` を使用。
- 最終自動合成（上書きなし、PATH 除去、BF16 自動）: exit 0、`device=CUDA0`、3.17 秒、WAV 610,604 バイト、stderr は空（デバッグ出力なし）。
- フォールバックテスト（`CUDA_VISIBLE_DEVICES=-1`）: `Vulkan0`、`Vulkan1`、`CPU` を列挙し、Vulkan ランタイムを選択。

---

## 6. VRAM 計測

### 6.1 方法

- 計器: Windows パフォーマンスカウンタ `\GPU Process Memory(*)\Dedicated Usage` を、インスタンス名が `pid_<子プロセス PID>_` で始まる全インスタンスについて合計（`irodori-rust.exe` プロセス単体の専用 VRAM。他プロセスの GPU メモリは除外）。
- サンプリング: CLI プロセスと並行して PowerShell の `Get-Counter` ループを約 50ms 間隔で実行（カウンタ 1 回の取得自体に数百 ms かかる場合あり）。実行中の最大値をピークとして記録。
- 各 CLI 実行はモデル読み込み → 合成 → WAV 書き出し → 終了。報告するピークには F16 モデルの重み（約 2,620.3 MiB）、ランタイム割り当て、計算用バッファ、出力音声バッファを含みます。GPU には他デスクトップアプリが常在していますが、プロセス単位カウンタのため対象プロセス分だけを分離しています。
- 回数: 各条件 2 回（一部の初期確認は 1 回）。以下の値は各回のピーク MiB。

### 6.2 プロセス単位のピーク VRAM（MiB）

| 条件 | ランタイム | 1 回目 | 2 回目 |
|---|---|---:|---:|
| 短い文（17 文字） | Vulkan1 | 3,008 | 2,956 |
| 短い文（17 文字） | CUDA0 | 3,160 | 3,160 |
| 中程度（105 文字） | Vulkan1 | 3,999 | 3,426 |
| 中程度（105 文字） | CUDA0 | 3,280 | 3,280 |
| 60 秒固定 | Vulkan1 | 4,803 | 4,803 |
| 60 秒固定 | CUDA0 | 3,842 | 3,842 |

補足:

- モデルの重みのみ: 2,747,820,800 バイト ≈ 2,620.3 MiB。
- 短文: CUDA のピークは Vulkan より約 **150〜200 MiB 多い**（CUDA コンテキスト / ランタイムの固定オーバーヘッド）。
- 中文: 2 回では CUDA が Vulkan より 150〜700 MiB 少ない。Vulkan の計測は 3,426〜3,999 MiB の幅がありました。
- 60 秒固定: CUDA のピークは Vulkan より一貫して **961 MiB 少ない**（3,842 vs 4,803 MiB、プロセス VRAM 全体で約 20% 減）。
- 計測は専用 GPU メモリのみ（共有システムメモリは含まず）。差の内部的なアロケータ原因はプロファイルしていません。表は直接の実測値です。

---

## 7. 理論的な解説

### 7.1 Vulkan とは何か

- Vulkan は Khronos Group が管理する**低レベルでクロスベンダーなグラフィックス・コンピュート API** です。アプリケーションにコマンドバッファ、パイプライン、シェーダー（GLSL/SPIR-V）、明示的なメモリ管理と同期を提供します。
- **Vulkan コンピュートシェーダー**はウィンドウや描画なしで汎用 GPU 計算を実行できます。`ggml-vulkan.dll` は行列積、FlashAttention、畳み込み、正規化などにコンピュートシェーダーを使っています。
- Vulkan の `VK_KHR_cooperative_matrix` 拡張（ggml が対応 GPU で使用）は、NVIDIA・AMD・Intel の GPU で Tensor Core に相当する積和演算ハードウェアを利用できるようにします。グラフィックス専用の遅い互換経路ではありません。
- このアプリで「Vulkan」は **Vulkan1（RTX 5060 Ti）上の GPU 実行**を意味します。ランタイムディレクトリには CPU フォールバック DLL も含まれますが、Vulkan GPU が使えるときは使われません。

### 7.2 CUDA とは何か

- CUDA は **NVIDIA 独自の GPU 計算プラットフォーム**です。nvcc コンパイラ（CUDA C++/PTX）、ランタイム/ドライバー API、および cuBLAS/cuBLASLt（密行列演算）、cuDNN（ディープラーニング基本演算）などの最適化ライブラリを提供します。
- `ggml-cuda.dll` は大きな GEMM に cuBLAS/cuBLASLt を、量子化行列積（MMQ/MMF/MMVF）に独自 CUDA カーネルを、FlashAttention に CUDA カーネル（`GGML_CUDA_FA`）を使います。
- その強みは NVIDIA 特有のカーネルとツールの幅・成熟度であり、「ハードウェアに到達できる唯一の方法」というわけではありません。

### 7.3 なぜ速度が互角になるのか

1. **到達するハードウェアが同じ。** 両バックエンドは最終的に同じ RTX 5060 Ti の SM・Tensor Core・VRAM を駆動します。CUDA 経由だから GPU が速く動くわけではなく、違いはソフトウェアスタック・カーネル選択・起動オーバーヘッド・メモリ管理です。
2. **両方とも Tensor Core 系の行列経路を使う。** Vulkan の cooperative-matrix シェーダーと、CUDA の cuBLAS/MMQ カーネルは、どちらも同じ行列積向けに最適化されています。`ggml-vulkan` は素朴な参照実装ではなく、FlashAttention と cooperative-matrix GEMM を備えたチューニング済みバックエンドです。
3. **このワークロードは FLOP 律速よりメモリ帯域律速。** Irodori-TTS v5 は 1.3B パラメータのモデルで、F16 の重みが約 2.75 GB あります。既定 40 ステップの各ステップで大きな重み行列を読み出す必要があり、DiT の計算もメモリトラフィックと比較的小さなバッチの GEMM に支配されます。このような低い演算密度では、両バックエンドが同じ GPU メモリバスのほぼ同じ帯域上限に達します。カーネル API を変えてもバス帯域が上がるわけではありません。
4. **attention は計算の一部にすぎない。** 理論的な FLOPs 見積り（系列長 n 対モデル次元 d の n/(6d)）では、attention は約 3 秒の発話で約 1%、60 秒で最大約 20% 程度です。残りは線形層・行列層や畳み込み/codec 処理です。（この比率は既存解析による理論見積りで、本レポートで新規に実測したものではありません。§5.4 のステージ計測では sampling が支配的で text は無視できることを示しています。）
5. **短い入力ではカーネル起動オーバーヘッドが効く。** 短い発話では GPU の仕事が数秒しかなく、CUDA コンテキスト初期化・cuBLAS ハンドル/ワークスペース設定・モジュール読み込みの固定コストが加わり、105 文字では CUDA の sampling が Vulkan よりわずかに遅い結果でした。231 文字や 60 秒では sampling の時間が長くなり CUDA のカーネル経路が速くなりますが、codec ステージは CUDA の方が遅いままです。
6. **BF16 cuBLAS 計算型。** この Blackwell GPU では `GGML_CUDA_CUBLAS_COMPUTE_TYPE=bf16` の cuBLAS が、試した計算型（既定/f32/f16/bf16）の中で最速でした。F16 重みの GEMM に Tensor Core 向きの BF16 演算を使っている可能性があります（内部理由までは未検証）。この設定で CUDA 定常は 105 文字で約 4.95 秒 → 約 4.07 秒に改善し、同じ系列の Vulkan 約 4.08 秒と同等になりました。

### 7.4 なぜ VRAM が違うのか

- F16 の重み（約 2.62 GiB）は両バックエンドで同じなので、差はランタイムと計算用ワークスペースにあります。
- 実測: CUDA は短文で約 +0.2 GiB の固定オーバーヘッド（CUDA コンテキストとワークスペース）があり、Vulkan は系列長の増加に対して割り当てがより大きく増えるようで、60 秒では CUDA の方が約 0.96 GiB 少なくなりました。Vulkan の計算バッファ/ワークスペースが大きなグラフと codec 向けに多めに確保され（あるいはアロケータが保持し）、CUDA のアロケータ（VMM プールを含む）がこのグラフでは少なく済んでいる、という説明が考えられますが、割り当ての内訳まではプロファイルしていないため、これは仮説であり実測事実ではありません。
- すべてのテスト条件で 16 GB の GPU に余裕で収まりました（60 秒で CUDA ≤ 3.84 GiB、Vulkan ≤ 4.80 GiB）。VRAM 使用量は音声長とともに増えます。量子化モデル（未測定）では重みのフットプリントはより小さくなります。

### 7.5 理論的適用範囲

- この結論は**このモデルファミリとこの ggml ベースのランタイム、この GPU、このテストセット**に適用されるものです。「あらゆる AI ワークロードで Vulkan と CUDA は同等」という一般命題ではありません。cuDNN に強く依存する処理、FP8/FP4 命令、カスタム CUDA カーネル、複数 GPU の NCCL 通信、CUDA 固有のグラフ機能などを多用するワークロードでは CUDA が大きく優位になり得ます。逆に、CUDA が使えない AMD/Intel GPU では Vulkan のクロスベンダー対応が主な強みです。

---

## 8. 制限と未測定項目

- **1 台・1 GPU。** すべての数値は上記の RTX 5060 Ti 16 GB / Ryzen 9 7900 / Windows 11 環境で取得したものです。他の GPU、ドライバー、CPU/RAM 構成、Windows バージョンでは結果が変わり得ます。
- **1 モデル。** 取得済みで計測できたのは `irodori-tts-v5:f16`（2.75 GB・40 ステップ）のみです。Q5_K、Q8_0、v5-MF、PDD-4、PDD-2 は**未測定**です。
- **少ない試行回数。** 速度の中央値は 2〜3 回の実行から算出。60 秒固定テストは各ランタイム 1 回のみ。統計的有意差や信頼区間は計算していません。他 GPU アプリの影響で実行ごとのばらつきがありました（例: 短文 CUDA 3.25〜3.69 秒）。
- **エンドツーエンド時間はモデル読み込みを含む。** CLI 計測はプロセス起動とモデル読み込み（約 2.4〜2.7 秒）を含みます。モデル読み込み済みの定常状態は HTTP 系列で別途計測しました。両方を上記に記載しています。実行時の他アプリによる GPU 使用率はおおむね低い状態（0〜22%）でしたが、厳密にゼロではありませんでした。
- **VRAM カウンタの分解能。** `Get-Counter` のサンプリングは高頻度プロファイラではなく、ごく短いピークを捉え逃す可能性があります。60 秒では CUDA は平坦な値、Vulkan は複数回同じピークに到達しました。共有 GPU メモリは含みません。
- **音声品質は未測定。** 両バックエンドは同じ seed・同じ入力でも数値的に異なる結果を出します（frame/sample 数がわずかに異なる）。試聴テスト、MOS/明瞭度評価、ビット一致比較は行っていません。速度が同等でも出力が同一とは限りません。
- **AMD/Intel の実機テストなし。** フォールバック経路（`runtime/speech`）は NVIDIA 機で `CUDA_VISIBLE_DEVICES=-1` を使って CUDA を隠す形で検証し、Vulkan デバイスが列挙されることを確認しました。実際の AMD/Intel GPU ハードウェアはテストしていません。
- **一時的な計測コード。** ステージ別タイマーは一時的な speech.cpp ビルドに組み込んで計測後に除去しました。コミットした `runtime/speech-cuda/speech.dll` に計測用文字列（`IRODORI_STATS`）が 0 件であることを確認済みです。ステージ別数値は各構成 1 回の実行値です。
- **CUDA ランタイムの依存関係。** CUDA ランタイムには CUDA 13 のランタイム DLL（`cudart64_13.dll`、`cublas64_13.dll`、`cublasLt64_13.dll`）が必要で、CUDA Toolkit のインストール版または DLL 検索パス上の配置から供給されます。無い場合はアプリが Vulkan/CPU ランタイムへフォールバックします。同梱の `ggml-cuda.dll` がインポートする DLL 名の関係で、対応する CUDA Toolkit は CUDA 13 系に制約されます。
- **測定日:** 2026-12-25。すべての値はそのセッションでの直接の観測値です。欠測値に理論値を代入した箇所はありません（理論値と明記した箇所を除く）。

---

## 9. 再現手順のメモ

### 9.1 CUDA ランタイムのビルド（要約）

```
git clone --recurse-submodules https://github.com/nyosegawa/speech.cpp.git
cd speech.cpp
git checkout v0.19.0

# ggml（サブモジュール）を CUDA・動的バックエンド DLL でビルド:
cmake -S ggml -B ggml-build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded ^
  -DGGML_CUDA=ON -DGGML_VULKAN=OFF -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF ^
  -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON ^
  -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF ^
  -DCMAKE_CUDA_ARCHITECTURES=120a-real ^
  -DCMAKE_INSTALL_PREFIX=<ggml-install-cuda>
cmake --build ggml-build-cuda --config Release -j 12
cmake --install ggml-build-cuda --config Release

# speech.cpp v0.19.0 をインストール済み ggml にリンクしてビルド:
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded ^
  -DSPEECH_INSTALLED_GGML=ON -DCMAKE_PREFIX_PATH=<ggml-install-cuda>
cmake --build build-cuda -j 12
```

この環境での注意: CUDA 13.4 の Visual Studio 統合は VS 18 に対応していなかったため、`vcvars64.bat` + Ninja を使い、`CUDACXX` に CUDA 13.4 の `nvcc.exe` を指定しました。一時的なビルドツリーで Ninja 向けの x64 判定フォールバックを入れましたが、数学実装のソースは変更していません。生成した `runtime/speech-cuda/` には `speech.exe`、`speech.dll`、`ggml.dll`、`ggml-base.dll`、`ggml-cuda.dll`、10 個の `ggml-cpu-*.dll` が入ります。

### 9.2 計測手順

```
# Vulkan を強制:
set IRODORI_SPEECH_DIR=<repo>\runtime\speech
irodori-rust.exe synth --model irodori-tts-v5:f16 --text "<テキスト>" --ref-wav "<参照WAV>" --seed 42 --out out_vk.wav

# CUDA を強制（または IRODORI_SPEECH_DIR を省略して自動選択）:
set IRODORI_SPEECH_DIR=<repo>\runtime\speech-cuda
set PATH=<CUDA 13 bin\x64>;%PATH%
irodori-rust.exe synth --model irodori-tts-v5:f16 --text "<テキスト>" --ref-wav "<参照WAV>" --seed 42 --out out_cu.wav
```

- 実時間: プロセス実行全体を計測（例: Python の `time.perf_counter()` で `subprocess.run` を囲む）。
- HTTP 定常: `irodori-rust.exe serve --host 127.0.0.1 --port 9899` を起動し、出力される認証トークンを読み取り、`POST /v1/irodori/synthesize` に `Authorization: Bearer <token>` と JSON `{"text": "...", "model": "irodori-tts-v5:f16", "reference_audio": "<参照WAV>", "seed": 42, "response_format": "wav"}` を送信。初回リクエスト（モデル読み込み）を捨て、次のリクエストを計測。
- VRAM: 実行中に子プロセス PID について `\GPU Process Memory(*)\Dedicated Usage` を PowerShell の `Get-Counter` でサンプリングし、インスタンス合計を 1 MiB 単位に換算した最大値を記録。
- ステージ別タイマー: 一時的に `Synthesizer::plan`/`pass`/`synthesize` の内部へ `std::chrono` 計測を追加して `text`・`sampling`・`codec`・`first_audio`・`total` を出力し、計測後に計測コードを除去してからバイナリをコミット。

---

## 10. まとめ

- **速度:** Vulkan と CUDA はほぼ互角。今回の計測では、CUDA が長文（231 文字）と 60 秒入力で約 5〜6% 速く、105 文字で同等、非常に短い入力では約 5% 遅い。CUDA ランタイムは `GGML_CUDA_CUBLAS_COMPUTE_TYPE=bf16` を自動設定します（既定の計算型では CUDA はすべての長さで Vulkan より遅く、短文では ~4.95 秒 vs Vulkan ~4.08 秒の差がありました）。
- **VRAM:** CUDA は短文で約 150〜200 MiB 多く使いますが、60 秒入力では約 0.96 GiB（約 20%）少なくなります（プロセス単位ピークの実測）。
- **理由:** 両バックエンドとも同じ GPU の Tensor Core とメモリ系統を使い、モデルはメモリ帯域律速です。Vulkan の cooperative-matrix 経路と CUDA の cuBLAS/MMQ/FA カーネルはどちらも十分に最適化されています。残る差はステージ固有のもの（長文で CUDA の sampling が速い、Vulkan の codec が速い）と、CUDA の固定オーバーヘッドによるものです。

---

## 11. 追記（2026-12-25）— 同梱 CUDA ランタイムで FlashAttention を有効化

§5〜§7 の計測は、Irodori-TTS の DiT が CUDA でも `Attention::Products`（2 回の行列積＋softmax）を使っていた構成での値です。本レポート作成後、`speech.cpp` v0.19.0 の `attention_on()`（`src/families/irodori-tts/layers.cpp`）に CUDA 条件を追加し、CUDA でも `ggml_flash_attn_ext`（ggml-cuda 内蔵の FlashAttention。Python FA2 ではありません）を使うビルドを `runtime/speech-cuda/` に組み込みました。`GGML_CUDA_CUBLAS_COMPUTE_TYPE=bf16` は従来どおりです。

一時的な speech.cpp v0.19.0 ソースへ適用したパッチ（上流のソース自体は本リポジトリに含まれていません）:

```cpp
Attention attention_on(ggml_backend_t backend, int64_t head_dim) {
    const char * backend_name = ggml_backend_reg_name(ggml_backend_dev_backend_reg(ggml_backend_get_device(backend)));
    const bool metal = std::strcmp(backend_name, "MTL") == 0;
    const bool cuda = std::strcmp(backend_name, "CUDA") == 0;
    return (metal || cuda) && computes_flash_attention(backend, head_dim) ? Attention::Flash : Attention::Products;
}
```

### 追加計測 — 速度（同一 GPU・F16 モデル・bf16 計算型・同じ参照 WAV / seed 42、CLI 実時間）

| 入力 | CUDA Products（変更前） | CUDA FlashAttention（変更後） | 短縮 |
|---|---:|---:|---:|
| 短い文（17 文字） | 3.52 秒（3.50, 3.54） | 3.305 秒（3.29, 3.32） | 約 6% 高速 |
| 中程度（105 文字） | 6.18 秒（6.23, 6.13） | 5.385 秒（5.34, 5.43） | 約 13% 高速 |
| 長文（231 文字） | 10.545 秒（10.86, 10.23） | 7.535 秒（7.54, 7.53） | 約 29% 高速 |
| 60 秒固定長 | 12.53 秒 | 9.19 秒 | 約 27% 高速 |

### VRAM 節約について

プロセス単位ピーク VRAM（`GPU Process Memory(*)\Dedicated Usage` を 50 ms 間隔でサンプリングし、そのプロセスの最大値を集計）:

**同じ系列で測定した Products と FlashAttention の比較**

| 入力 | CUDA Products（変更前） | CUDA FlashAttention（変更後） | VRAM 削減量 | 削減率 |
|---|---:|---:|---:|---:|
| 中程度（105 文字） | 3,317.5 MiB | 3,255.5〜3,257.5 MiB | 約 60〜62 MiB | 約 1.8% 減 |
| 60 秒固定長 | 4,119.5 MiB | 3,421.5 MiB | 約 698 MiB | 約 16.9% 減 |

**Vulkan と比較した場合（参考値）**

| 入力 | Vulkan1（F16・§6.2） | CUDA FlashAttention（現行） | 差（参考） |
|---|---:|---:|---:|
| 中程度（105 文字） | 3,426〜3,999 MiB | 3,255.5〜3,257.5 MiB | 約 169〜744 MiB 少ない（系列が異なる参考比較） |
| 60 秒固定長 | 4,803 MiB | 3,421.5 MiB | 約 1,381.5 MiB（約 1.35 GiB・28.8%）少ない（系列が異なる参考比較） |

※ プロセス単位ピーク VRAM には CUDA ランタイムのコンテキスト・ワークスペース確保の揺れが含まれます。実際に FlashAttention で減った量として厳密に言えるのは**同一系列で比較した Products との差**（60 秒で約 698 MiB、105 文字で約 60 MiB）です。§6.2 の Products 60 秒計測は 3,842 MiB で、この FlashAttention 比較系列の Products（4,119.5 MiB）とも約 277 MiB 違いがあるため、系列をまたぐ比較は参考値として扱ってください。

**なぜ VRAM が減るのか（仕組み）**

- 変更前の `Attention::Products` は、self-attention の各行列積と `soft_max_ext` の中間テンソルとして、注意スコア／確率行列（`[n_kv, n_q]`・全ヘッド分）を GPU メモリ上に一度展開します。この行列の要素数は系列長の**二乗（O(N²)）**に比例するため、文が長いほど大きくなります。
- FlashAttention（`ggml_flash_attn_ext`）は注意をタイル単位に分割し、softmax をオンラインで更新しながら出力を直接計算するため、**全体の注意スコア行列を GPU メモリ上に確保しません**。これにより系列長が伸びたときの中間バッファ・スクラッチ領域が減り、メモリ帯域の読み書きも減ります（今回の短縮率が 60 秒で 17%・105 文字で 1.8% と大きいのは、この系列長依存の差によるものです）。
- F16 モデルの重み本体（約 2,620.3 MiB）は FlashAttention では変わりません。また、短文（17 文字）の VRAM はこの比較では個別に計測していません（短文は CUDA ランタイムの固定オーバーヘッドが支配するため、削減幅は中〜長文で顕著になります）。

**VRAM を節約するための実務上のポイント（アプリ側の機能・設定）**

- **何も設定しなくても有効**: NVIDIA GPU で `runtime/speech-cuda/` が自動選択されれば、FlashAttention が有効な構成で動きます（`GGML_CUDA_CUBLAS_COMPUTE_TYPE` は未設定なら自動で `bf16` に設定）。明示的に設定したい場合は環境変数 `GGML_CUDA_CUBLAS_COMPUTE_TYPE=bf16` を指定します（環境変数を設定済みの場合はアプリが上書きしません）。
- **より小さい量子化モデルを使う**: モデル重み自体の消費 VRAM は量子化モデルの方が小さくなります。カタログ上のファイルサイズは F16 が約 2.75 GB、Q8_0 が約 1.66 GB、Q5_K が約 1.25 GB です（Q5_K・Q8_0 の実際のピーク VRAM は本レポートでは未測定です。現状この PC では F16 のみ取得済みのため）。音声品質と VRAM・ファイルサイズを天秤にかけて選んでください。
- **使わないときにモデルをメモリから解放する**: オプション設定の **「モデルをメモリから解放」** ボタン（MCP では `unload_model` ツール）で、読み込み済みのモデルを解放して VRAM をすぐに空けられます（次回生成時に再ロード）。解放されるのはその操作を行ったプロセス（GUI または MCP）のモデルのみです。
- **GUI と MCP で同じ GPU にモデルを同時に載せない**: MCP は GUI とは別のプロセス・別の `speech.dll` を持つため、同じ GPU で両方にモデルを載せると重みが二重に積まれます。VRAM が厳しいときは、GUI 側でモデルを解放してから MCP を使う、または `device` 設定で別のデバイス／CPU を指定してください。

注意:

- 両系列とも `GGML_CUDA_CUBLAS_COMPUTE_TYPE=bf16` で計測しました。出力 WAV のバイトサイズは Products と FlashAttention で同一でした（短文 622,124 バイト、105 文字 3,335,084 バイト、231 文字 6,808,364 バイト、60 秒 8,640,044 バイト）。短文の値が §5.5（610,604 バイト）と異なるのは、§5.5 が別の計算型・実行系列の値だからです。数値は同じ系列内でのみ比較してください。
- PCM 波形は**ビット一致ではありません**。信号 RMS に対する差分 RMS は、短文 約 8.6%、105 文字 約 42%、60 秒 約 11%、231 文字 約 87% でした。音声品質・聴感評価は未実施です。
- 追記の結論: CUDA で FlashAttention を有効化すると、6〜29% の速度改善と長文での VRAM 削減（Products との同一系列比較で 60 秒固定長で約 698 MiB＝約 16.9% 減。Vulkan 4,803 MiB との参考比較では約 1.38 GiB 減）が得られます。一方で生成波形は数値的に変化するため、この構成を前提にするには試聴・品質確認が必要です。
