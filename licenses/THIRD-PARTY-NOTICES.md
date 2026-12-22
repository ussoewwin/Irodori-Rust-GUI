# サードパーティライセンス一覧（Third-Party Notices）

Easy-Irodori-TTS v3.1.1 は、以下のオープンソースソフトウェア・モデル・フォントを利用しています。各制作者・コミュニティの皆様に深く感謝いたします。

## 1. speech.cpp（推論エンジン v0.19.0）
- リポジトリ: https://github.com/nyosegawa/speech.cpp
- ライセンス: MIT License（全文は `licenses/LICENSE-speech.cpp-MIT.txt` に収録）

## 2. Irodori-TTS-v5-Small / Irodori-TTS-v5-Small-MF（公式音声合成モデル・GGUF版）
- モデル本体: https://huggingface.co/Aratako/Irodori-TTS-v5-Small / https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF
- GGUF 変換版: https://huggingface.co/sakasegawa/Irodori-TTS-v5-Small-GGUF / https://huggingface.co/sakasegawa/Irodori-TTS-v5-Small-MF-GGUF
- ライセンス: MIT License

## 3. DeNA PDD 蒸留版 Irodori-TTS v5 / 蒸留デコーダ（外部蒸留モデル・GGUF版）
- モデル本体: https://huggingface.co/dena-ai/Irodori-TTS-v5-Small-PDD-4step / https://huggingface.co/dena-ai/Irodori-TTS-v5-Small-PDD-2step
- 蒸留デコーダ: https://huggingface.co/dena-ai/Semantic-DACVAE-Japanese-32dim-Distilled-Decoder
- GGUF 変換版: https://huggingface.co/sakasegawa/Irodori-TTS-v5-Small-PDD-4step-GGUF / https://huggingface.co/sakasegawa/Irodori-TTS-v5-Small-PDD-2step-GGUF
- ライセンス: MIT License（コーデック由来の一部コンポーネントは Apache License 2.0）

## 3. Electron（デスクトップアプリ実行環境）
- 公式サイト: https://www.electronjs.org/
- ライセンス: MIT License（全文は `licenses/LICENSE-Electron-MIT.txt`、同梱の Chromium / Node.js コンポーネントのライセンスは `runtime/electron/LICENSES.chromium.html` を参照）

## 4. Zen Maru Gothic（見出し用丸ゴシックフォント）
- ライセンス: SIL Open Font License 1.1（全文は `licenses/ZenMaruGothic-OFL.txt` に収録）

## 5. FFmpeg（音声変換・速度調整）
- 配布元: https://github.com/BtbN/FFmpeg-Builds
- ライセンス: GNU Lesser General Public License (LGPL) ビルドを使用（全文は `licenses/LICENSE-FFmpeg-LGPL.txt` に収録）

## 6. Python ランタイム・パッケージ管理
- Python (PSF License), uv (MIT / Apache-2.0), FastAPI (MIT), Uvicorn (BSD-3-Clause), NumPy (BSD-3-Clause), SciPy (BSD-3-Clause), soundfile (BSD-3-Clause)
