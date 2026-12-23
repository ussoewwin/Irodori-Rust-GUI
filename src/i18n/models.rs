//! Catalog text and model-management error messages.

macro_rules! e {
    ($k:expr, $en:expr, $zh:expr, $tw:expr, $fr:expr, $es:expr) => {
        ($k, [$en, $zh, $tw, $fr, $es])
    };
}

pub static TABLE: &[(&str, [&str; 5])] = &[
    e!(
        "標準 v5（40ステップ・公式・言葉からの声作成に対応）",
        "Standard v5 (40 steps, official, voice design supported)",
        "标准 v5（40 步・官方・支持文字生成声音）",
        "標準 v5（40 步・官方・支援文字生成聲音）",
        "v5 standard (40 étapes, officiel, voice design pris en charge)",
        "v5 estándar (40 pasos, oficial, diseño de voz compatible)"
    ),
    e!(
        "公式高速版 v5-MF（4ステップ・作者公式・参照音声専用）",
        "Official fast v5-MF (4 steps, official, reference audio only)",
        "官方高速版 v5-MF（4 步・作者官方・仅参考音频）",
        "官方高速版 v5-MF（4 步・作者官方・僅參考音訊）",
        "v5-MF rapide officiel (4 étapes, officiel, audio de référence uniquement)",
        "v5-MF rápida oficial (4 pasos, oficial, solo audio de referencia)"
    ),
    e!(
        "高速蒸留版 PDD（DeNA蒸留・外部モデル・言葉からの声作成に対応）",
        "Fast distilled PDD (DeNA distilled, external model, voice design supported)",
        "高速蒸馏版 PDD（DeNA 蒸馏・外部模型・支持文字生成声音）",
        "高速蒸餾版 PDD（DeNA 蒸餾・外部模型・支援文字生成聲音）",
        "PDD distillé rapide (DeNA, modèle externe, voice design pris en charge)",
        "PDD destilado rápido (DeNA, modelo externo, diseño de voz compatible)"
    ),
    e!(
        "標準 v5（標準・Q5_K・おすすめ）",
        "Standard v5 (standard, Q5_K, recommended)",
        "标准 v5（标准・Q5_K・推荐）",
        "標準 v5（標準・Q5_K・推薦）",
        "v5 standard (standard, Q5_K, recommandé)",
        "v5 estándar (estándar, Q5_K, recomendado)"
    ),
    e!(
        "標準 v5（高音質・Q8_0）",
        "Standard v5 (high quality, Q8_0)",
        "标准 v5（高音质・Q8_0）",
        "標準 v5（高音質・Q8_0）",
        "v5 standard (haute qualité, Q8_0)",
        "v5 estándar (alta calidad, Q8_0)"
    ),
    e!(
        "公式高速 v5-MF（4ステップ・Q8_0）",
        "Official fast v5-MF (4 steps, Q8_0)",
        "官方高速 v5-MF（4 步・Q8_0）",
        "官方高速 v5-MF（4 步・Q8_0）",
        "v5-MF rapide officiel (4 étapes, Q8_0)",
        "v5-MF rápida oficial (4 pasos, Q8_0)"
    ),
    e!(
        "高速 PDD-4（4ステップ・Q8_0・DeNA蒸留）",
        "Fast PDD-4 (4 steps, Q8_0, DeNA distilled)",
        "高速 PDD-4（4 步・Q8_0・DeNA 蒸馏）",
        "高速 PDD-4（4 步・Q8_0・DeNA 蒸餾）",
        "PDD-4 rapide (4 étapes, Q8_0, distillé DeNA)",
        "PDD-4 rápido (4 pasos, Q8_0, destilado DeNA)"
    ),
    e!(
        "超高速 PDD-2（2ステップ・Q8_0・DeNA蒸留）",
        "Ultra-fast PDD-2 (2 steps, Q8_0, DeNA distilled)",
        "超高速 PDD-2（2 步・Q8_0・DeNA 蒸馏）",
        "超高速 PDD-2（2 步・Q8_0・DeNA 蒸餾）",
        "PDD-2 ultra-rapide (2 étapes, Q8_0, distillé DeNA)",
        "PDD-2 ultrarrápido (2 pasos, Q8_0, destilado DeNA)"
    ),
    e!(
        "約 1.25 GB",
        "approx. 1.25 GB",
        "约 1.25 GB",
        "約 1.25 GB",
        "env. 1,25 Go",
        "aprox. 1,25 GB"
    ),
    e!(
        "約 1.66 GB",
        "approx. 1.66 GB",
        "约 1.66 GB",
        "約 1.66 GB",
        "env. 1,66 Go",
        "aprox. 1,66 GB"
    ),
    e!(
        "約 1.65 GB",
        "approx. 1.65 GB",
        "约 1.65 GB",
        "約 1.65 GB",
        "env. 1,65 Go",
        "aprox. 1,65 GB"
    ),
    e!(
        "約 1.76 GB",
        "approx. 1.76 GB",
        "约 1.76 GB",
        "約 1.76 GB",
        "env. 1,76 Go",
        "aprox. 1,76 GB"
    ),
    e!(
        "軽さと読み上げ精度のバランスが最も良い公式標準版です（言葉からの声作成に対応）。",
        "Official standard model with the best balance of lightness and reading accuracy (supports voice design).",
        "兼顾轻量与朗读精度的最佳官方标准版（支持文字生成声音）。",
        "兼顧輕量與朗讀精度的最佳官方標準版（支援文字生成聲音）。",
        "Modèle standard officiel offrant le meilleur équilibre entre légèreté et précision de lecture (voice design pris en charge).",
        "Modelo estándar oficial con el mejor equilibrio entre ligereza y precisión de lectura (admite diseño de voz)."
    ),
    e!(
        "量子化による劣化を極力抑えた公式の高音質版です（言葉からの声作成に対応）。",
        "Official high-quality version that minimizes quantization loss (supports voice design).",
        "尽量抑制量化劣化的官方高音质版（支持文字生成声音）。",
        "盡量抑制量化劣化的官方高音質版（支援文字生成聲音）。",
        "Version officielle haute qualité limitant la perte de quantification (voice design pris en charge).",
        "Versión oficial de alta calidad que minimiza la pérdida por cuantización (admite diseño de voz)."
    ),
    e!(
        "作者公式の4ステップ高速版（MeanFlow）です（お手本音声専用・言葉からの声作成は非対応）。",
        "The author's official 4-step fast version (MeanFlow); reference audio only, no voice design.",
        "作者官方的 4 步高速版（MeanFlow）（仅限参考音频・不支持文字生成声音）。",
        "作者官方的 4 步高速版（MeanFlow）（僅限參考音訊・不支援文字生成聲音）。",
        "Version rapide 4 étapes officielle de l'auteur (MeanFlow) ; audio de référence uniquement, sans voice design.",
        "Versión rápida oficial de 4 pasos del autor (MeanFlow); solo audio de referencia, sin diseño de voz."
    ),
    e!(
        "DeNA蒸留による4ステップ高速・高精度モデルです（高速ながら言葉からの声作成・軽量デコーダにも対応）。",
        "Fast, high-accuracy 4-step model distilled by DeNA (supports voice design and the lightweight decoder).",
        "DeNA 蒸馏的 4 步高速高精度模型（高速且支持文字生成声音与轻量解码器）。",
        "DeNA 蒸餾的 4 步高速高精度模型（高速且支援文字生成聲音與輕量解碼器）。",
        "Modèle rapide et précis en 4 étapes distillé par DeNA (voice design et décodeur léger pris en charge).",
        "Modelo rápido y preciso de 4 pasos destilado por DeNA (admite diseño de voz y decodificador ligero)."
    ),
    e!(
        "DeNA蒸留による2ステップ最速モデルです（CPU環境や短文の量産向け・長文はPDD-4や標準v5推奨）。",
        "Fastest 2-step model distilled by DeNA (for CPU and short lines; PDD-4 or standard v5 recommended for long text).",
        "DeNA 蒸馏的 2 步最速模型（适合 CPU 环境与短文批量生成・长文推荐 PDD-4 或标准 v5）。",
        "DeNA 蒸餾的 2 步最速模型（適合 CPU 環境與短文批量生成・長文推薦 PDD-4 或標準 v5）。",
        "Modèle le plus rapide en 2 étapes distillé par DeNA (pour CPU et lignes courtes ; PDD-4 ou v5 standard conseillé pour les textes longs).",
        "Modelo más rápido de 2 pasos destilado por DeNA (para CPU y textos cortos; se recomienda PDD-4 o v5 estándar para textos largos)."
    ),
    e!(
        "speech.exe が見つかりません: {}",
        "speech.exe not found: {}",
        "找不到 speech.exe：{}",
        "找不到 speech.exe：{}",
        "speech.exe introuvable : {}",
        "No se encontró speech.exe: {}"
    ),
    e!(
        "models フォルダを作成できません: {}",
        "Cannot create the models folder: {}",
        "无法创建 models 文件夹：{}",
        "無法建立 models 資料夾：{}",
        "Impossible de créer le dossier models : {}",
        "No se puede crear la carpeta models: {}"
    ),
    e!(
        "speech.exe を起動できません: {}",
        "Cannot start speech.exe: {}",
        "无法启动 speech.exe：{}",
        "無法啟動 speech.exe：{}",
        "Impossible de lancer speech.exe : {}",
        "No se puede iniciar speech.exe: {}"
    ),
    e!(
        "speech.exe models が失敗しました: {}",
        "speech.exe models failed: {}",
        "speech.exe models 失败：{}",
        "speech.exe models 失敗：{}",
        "Échec de speech.exe models : {}",
        "Falló speech.exe models: {}"
    ),
    e!(
        "モデルカタログ JSON を解析できません: {}",
        "Cannot parse the model catalog JSON: {}",
        "无法解析模型目录 JSON：{}",
        "無法解析模型目錄 JSON：{}",
        "Impossible d'analyser le JSON du catalogue : {}",
        "No se puede analizar el JSON del catálogo: {}"
    ),
    e!(
        "モデルカタログから取得情報が見つかりません: {}",
        "Catalog entry not found: {}",
        "模型目录中找不到信息：{}",
        "模型目錄中找不到資訊：{}",
        "Entrée introuvable dans le catalogue : {}",
        "No se encontró la entrada en el catálogo: {}"
    ),
    e!(
        "モデルの保存先がカタログにありません: {}",
        "Model destination missing from catalog: {}",
        "模型目录中没有保存位置：{}",
        "模型目錄中沒有儲存位置：{}",
        "Destination du modèle absente du catalogue : {}",
        "Falta la ubicación del modelo en el catálogo: {}"
    ),
    e!(
        "モデルの URL がカタログにありません: {}",
        "Model URL missing from catalog: {}",
        "模型目录中没有 URL：{}",
        "模型目錄中沒有 URL：{}",
        "URL du modèle absente du catalogue : {}",
        "Falta la URL del modelo en el catálogo: {}"
    ),
    e!(
        "ファイルを開けません: {}",
        "Cannot open file: {}",
        "无法打开文件：{}",
        "無法開啟檔案：{}",
        "Impossible d'ouvrir le fichier : {}",
        "No se puede abrir el archivo: {}"
    ),
    e!(
        "ダウンロードを中止しました。",
        "Download cancelled.",
        "已中止下载。",
        "已中止下載。",
        "Téléchargement annulé.",
        "Descarga cancelada."
    ),
    e!(
        "読み込みエラー: {}",
        "Read error: {}",
        "读取错误：{}",
        "讀取錯誤：{}",
        "Erreur de lecture : {}",
        "Error de lectura: {}"
    ),
    e!(
        "curl を起動できません: {}",
        "Cannot start curl: {}",
        "无法启动 curl：{}",
        "無法啟動 curl：{}",
        "Impossible de lancer curl : {}",
        "No se puede iniciar curl: {}"
    ),
    e!(
        "curl が失敗しました ({}): {}",
        "curl failed ({}): {}",
        "curl 失败（{}）：{}",
        "curl 失敗（{}）：{}",
        "Échec de curl ({}) : {}",
        "Falló curl ({}): {}"
    ),
    e!(
        "ダウンロードサイズが一致しません（期待 {} / 実際 {}）。もう一度お試しください。",
        "Download size mismatch (expected {} / actual {}). Please try again.",
        "下载大小不一致（期望 {} / 实际 {}）。请重试。",
        "下載大小不一致（預期 {} / 實際 {}）。請重試。",
        "Taille de téléchargement différente (attendu {} / réel {}). Réessayez.",
        "El tamaño de la descarga no coincide (esperado {} / real {}). Inténtalo de nuevo."
    ),
    e!(
        "ダウンロードしたモデルファイルの整合性確認に失敗しました。もう一度お試しください。",
        "Failed to verify the downloaded model file. Please try again.",
        "下载的模型文件完整性校验失败。请重试。",
        "下載的模型檔案完整性校驗失敗。請重試。",
        "Échec de la vérification du fichier modèle téléchargé. Réessayez.",
        "Falló la verificación del archivo de modelo descargado. Inténtalo de nuevo."
    ),
    e!(
        "モデルを保存できません: {}",
        "Cannot save the model: {}",
        "无法保存模型：{}",
        "無法儲存模型：{}",
        "Impossible d'enregistrer le modèle : {}",
        "No se puede guardar el modelo: {}"
    ),
    e!(
        "削除できません: {}",
        "Cannot delete: {}",
        "无法删除：{}",
        "無法刪除：{}",
        "Suppression impossible : {}",
        "No se puede eliminar: {}"
    ),
    e!(
        "標準 v5（フルサイズ・F16）",
        "Standard v5 (full-size, F16)",
        "标准 v5（全尺寸・F16）",
        "標準 v5（全尺寸・F16）",
        "v5 standard (pleine taille, F16)",
        "v5 estándar (tamaño completo, F16)"
    ),
    e!(
        "公式高速 v5-MF（4ステップ・F16）",
        "Official fast v5-MF (4 steps, F16)",
        "官方高速 v5-MF（4 步・F16）",
        "官方高速 v5-MF（4 步・F16）",
        "v5-MF rapide officiel (4 étapes, F16)",
        "v5-MF rápida oficial (4 pasos, F16)"
    ),
    e!(
        "高速 PDD-4（4ステップ・F16・DeNA蒸留）",
        "Fast PDD-4 (4 steps, F16, DeNA distilled)",
        "高速 PDD-4（4 步・F16・DeNA 蒸馏）",
        "高速 PDD-4（4 步・F16・DeNA 蒸餾）",
        "PDD-4 rapide (4 étapes, F16, distillé DeNA)",
        "PDD-4 rápido (4 pasos, F16, destilado DeNA)"
    ),
    e!(
        "超高速 PDD-2（2ステップ・F16・DeNA蒸留）",
        "Ultra-fast PDD-2 (2 steps, F16, DeNA distilled)",
        "超高速 PDD-2（2 步・F16・DeNA 蒸馏）",
        "超高速 PDD-2（2 步・F16・DeNA 蒸餾）",
        "PDD-2 ultra-rapide (2 étapes, F16, distillé DeNA)",
        "PDD-2 ultrarrápido (2 pasos, F16, destilado DeNA)"
    ),
    e!(
        "約 2.75 GB",
        "approx. 2.75 GB",
        "约 2.75 GB",
        "約 2.75 GB",
        "env. 2,75 Go",
        "aprox. 2,75 GB"
    ),
    e!(
        "約 2.73 GB",
        "approx. 2.73 GB",
        "约 2.73 GB",
        "約 2.73 GB",
        "env. 2,73 Go",
        "aprox. 2,73 GB"
    ),
    e!(
        "約 2.85 GB",
        "approx. 2.85 GB",
        "约 2.85 GB",
        "約 2.85 GB",
        "env. 2,85 Go",
        "aprox. 2,85 GB"
    ),
    e!(
        "非量子化 FP16 のフルサイズ GGUF です（量子化による劣化がない最高精度版ですが、モデルサイズとVRAM使用が大きくなります）。",
        "Non-quantized FP16 full-size GGUF: highest precision without quantization loss, but larger file size and higher VRAM usage.",
        "非量化 FP16 全尺寸 GGUF（无精度损失的量化级最高精度版本，但模型体积和显存占用更大）。",
        "非量化 FP16 全尺寸 GGUF（無精度損失的最高精度版本，但模型體積和顯存佔用更大）。",
        "GGUF pleine taille non quantifié en FP16 : précision maximale sans perte de quantification, mais taille de fichier et utilisation VRAM plus élevées.",
        "GGUF de tamaño completo sin cuantizar en FP16: máxima precisión sin pérdida por cuantización, pero mayor tamaño de archivo y uso de VRAM."
    ),
    e!(
        "非量子化 FP16 のフルサイズ版です（お手本音声専用・言葉からの声作成は非対応。モデルサイズとVRAM使用が大きくなります）。",
        "Non-quantized FP16 full-size edition (reference audio only, no voice design from captions; larger file size and higher VRAM usage).",
        "非量化 FP16 全尺寸版（仅限参考音频・不支持文字生成声音；模型体积和显存占用更大）。",
        "非量化 FP16 全尺寸版（僅限參考音頻・不支援文字生成聲音；模型體積和顯存佔用更大）。",
        "Édition pleine taille non quantifiée FP16 (audio de référence uniquement, pas de voice design à partir d'une description ; taille et VRAM plus élevées).",
        "Edición de tamaño completo sin cuantizar en FP16 (solo audio de referencia, sin diseño de voz por descripción; mayor tamaño y uso de VRAM)."
    ),
    e!(
        "DeNA蒸留PDD-4の非量子化 FP16 フルサイズ版です（言葉からの声作成・軽量デコーダ対応。モデルサイズとVRAM使用が大きくなります）。",
        "DeNA-distilled PDD-4 non-quantized FP16 full-size edition (supports voice design from captions and lightweight decoder; larger size and higher VRAM usage).",
        "DeNA 蒸馏 PDD-4 的非量化 FP16 全尺寸版（支持文字生成声音和轻量解码器；模型体积和显存占用更大）。",
        "DeNA 蒸餾 PDD-4 的非量化 FP16 全尺寸版（支援文字生成聲音和輕量解碼器；模型體積和顯存佔用更大）。",
        "Édition pleine taille non quantifiée FP16 du PDD-4 distillé par DeNA (voice design par description et décodeur léger pris en charge ; taille et VRAM plus élevées).",
        "Edición de tamaño completo sin cuantizar en FP16 del PDD-4 destilado por DeNA (admite diseño de voz por descripción y decodificador ligero; mayor tamaño y uso de VRAM)."
    ),
    e!(
        "DeNA蒸留PDD-2の非量子化 FP16 フルサイズ版です（2ステップ最速・言葉からの声作成対応。モデルサイズとVRAM使用が大きくなります）。",
        "DeNA-distilled PDD-2 non-quantized FP16 full-size edition (fastest 2-step synthesis, supports voice design from captions; larger size and higher VRAM usage).",
        "DeNA 蒸馏 PDD-2 的非量化 FP16 全尺寸版（最快 2 步生成・支持文字生成声音；模型体积和显存占用更大）。",
        "DeNA 蒸餾 PDD-2 的非量化 FP16 全尺寸版（最快 2 步生成・支援文字生成聲音；模型體積和顯存佔用更大）。",
        "Édition pleine taille non quantifiée FP16 du PDD-2 distillé par DeNA (2 étapes le plus rapide, voice design par description ; taille et VRAM plus élevées).",
        "Edición de tamaño completo sin cuantizar en FP16 del PDD-2 destilado por DeNA (el más rápido en 2 pasos, admite diseño de voz por descripción; mayor tamaño y uso de VRAM)."
    ),
];
