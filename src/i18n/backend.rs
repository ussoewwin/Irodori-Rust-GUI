//! Error and status messages from the engine, audio helpers, storage,
//! features, speech loader and server (part 1: engine and audio).

macro_rules! e {
    ($k:expr, $en:expr, $zh:expr, $tw:expr, $fr:expr, $es:expr) => {
        ($k, [$en, $zh, $tw, $fr, $es])
    };
}

pub static TABLE: &[(&str, [&str; 5])] = &[
    e!(
        "・外付けGPU",
        " · Discrete GPU",
        "・独立显卡",
        "・獨立顯示卡",
        " · GPU dédié",
        " · GPU dedicada"
    ),
    e!(
        "・内蔵GPU",
        " · Integrated GPU",
        "・集成显卡",
        "・內建顯示卡",
        " · GPU intégré",
        " · GPU integrada"
    ),
    e!(
        "CPU（{}）",
        "CPU ({})",
        "CPU（{}）",
        "CPU（{}）",
        "CPU ({})",
        "CPU ({})"
    ),
    e!(
        "{}（{}{}）",
        "{} ({}{})",
        "{}（{}{}）",
        "{}（{}{}）",
        "{} ({}{})",
        "{} ({}{})"
    ),
    e!(
        "モデル未読み込み",
        "No model loaded",
        "未加载模型",
        "未載入模型",
        "Aucun modèle chargé",
        "Ningún modelo cargado"
    ),
    e!(
        "モデルをダウンロード中：{}",
        "Downloading model: {}",
        "正在下载模型：{}",
        "正在下載模型：{}",
        "Téléchargement du modèle : {}",
        "Descargando modelo: {}"
    ),
    e!(
        "{}モデルをメモリに読み込み中：{}",
        "{}Loading model into memory: {}",
        "{}正在将模型加载到内存：{}",
        "{}正在將模型載入記憶體：{}",
        "{}Chargement du modèle en mémoire : {}",
        "{}Cargando modelo en memoria: {}"
    ),
    e!(
        "モデルを読み込めません: {}",
        "Cannot load model: {}",
        "无法加载模型：{}",
        "無法載入模型：{}",
        "Impossible de charger le modèle : {}",
        "No se puede cargar el modelo: {}"
    ),
    e!(
        "対応していないモデルです。Irodori v5 のモデルを選んでください。",
        "Unsupported model. Select an Irodori v5 model.",
        "不支持的模型。请选择 Irodori v5 模型。",
        "不支援的模型。請選擇 Irodori v5 模型。",
        "Modèle non pris en charge. Sélectionnez un modèle Irodori v5.",
        "Modelo no compatible. Selecciona un modelo Irodori v5."
    ),
    e!(
        "モデルが読み込まれていません。",
        "No model is loaded.",
        "未加载模型。",
        "未載入模型。",
        "Aucun modèle n'est chargé.",
        "No hay ningún modelo cargado."
    ),
    e!(
        "お手本音声ファイルが見つかりません。話者を登録し直してください。",
        "Reference audio file not found. Register the voice again.",
        "找不到参考音频文件。请重新注册声音。",
        "找不到參考音訊檔案。請重新註冊聲音。",
        "Audio de référence introuvable. Enregistrez à nouveau la voix.",
        "No se encontró el audio de referencia. Vuelve a registrar la voz."
    ),
    e!(
        "お手本音声を読めません: {}",
        "Cannot read reference audio: {}",
        "无法读取参考音频：{}",
        "無法讀取參考音訊：{}",
        "Impossible de lire l'audio de référence : {}",
        "No se puede leer el audio de referencia: {}"
    ),
    e!(
        "お手本音声を登録できません: {}",
        "Cannot register reference audio: {}",
        "无法注册参考音频：{}",
        "無法註冊參考音訊：{}",
        "Impossible d'enregistrer l'audio de référence : {}",
        "No se puede registrar el audio de referencia: {}"
    ),
    e!(
        "トークン数を数えられません: {}",
        "Cannot count tokens: {}",
        "无法统计 token 数：{}",
        "無法統計 token 數：{}",
        "Impossible de compter les tokens : {}",
        "No se pueden contar los tokens: {}"
    ),
    e!(
        "文章がモデルの処理上限（{}トークン）を超えています。カードを短く分割してください。",
        "Text exceeds the model limit ({} tokens). Shorten or split the line.",
        "文本超出模型处理上限（{} 个 token）。请拆分台词。",
        "文字超出模型處理上限（{} 個 token）。請拆分臺詞。",
        "Le texte dépasse la limite du modèle ({} tokens). Découpez la réplique.",
        "El texto supera el límite del modelo ({} tokens). Divide la línea."
    ),
    e!(
        "前のセリフの音声ファイルが見つかりません。前のセリフを再生成してください。",
        "Previous line audio not found. Regenerate the previous line.",
        "找不到上一句的音频文件。请重新生成上一句。",
        "找不到上一句的音訊檔案。請重新生成上一句。",
        "Audio de la réplique précédente introuvable. Régénérez-la.",
        "No se encontró el audio de la línea anterior. Vuelve a generarla."
    ),
    e!(
        "{}音声を作成中…",
        "{}Generating audio…",
        "{}正在生成音频…",
        "{}正在生成音訊…",
        "{}Génération audio…",
        "{}Generando audio…"
    ),
    e!(
        "音声生成に失敗しました: {}",
        "Audio generation failed: {}",
        "音频生成失败：{}",
        "音訊生成失敗：{}",
        "Échec de la génération audio : {}",
        "Falló la generación de audio: {}"
    ),
    e!(
        "生成された音声が空でした。文章や設定を見直してください。",
        "Generated audio was empty. Check the text and settings.",
        "生成的音频为空。请检查文本和设置。",
        "生成的音訊為空。請檢查文字與設定。",
        "L'audio généré est vide. Vérifiez le texte et les réglages.",
        "El audio generado está vacío. Revisa el texto y los ajustes."
    ),
    e!(
        "前のセリフの音声が空です。",
        "Previous line audio is empty.",
        "上一句的音频为空。",
        "上一句的音訊為空。",
        "L'audio de la réplique précédente est vide.",
        "El audio de la línea anterior está vacío."
    ),
    e!(
        "セリフ {}（{}/{}）：",
        "Line {} ({}/{}): ",
        "第 {} 句（{}/{}）：",
        "第 {} 句（{}/{}）：",
        "Réplique {} ({}/{}) : ",
        "Línea {} ({}/{}): "
    ),
    e!(
        "セリフ {}：",
        "Line {}: ",
        "第 {} 句：",
        "第 {} 句：",
        "Réplique {} : ",
        "Línea {}: "
    ),
    e!(
        "続き生成には、先に前のセリフを生成してください。",
        "To continue, generate the previous line first.",
        "要继续生成，请先生成上一句。",
        "要繼續生成，請先生成上一句。",
        "Pour continuer, générez d'abord la réplique précédente.",
        "Para continuar, genera primero la línea anterior."
    ),
    e!(
        "{}完了",
        "{}Done",
        "{}完成",
        "{}完成",
        "{}Terminé",
        "{}Listo"
    ),
    e!(
        "生成が完了しました。",
        "Generation completed.",
        "生成完成。",
        "生成完成。",
        "Génération terminée.",
        "Generación completada."
    ),
    e!(
        "生成に失敗しました。",
        "Generation failed.",
        "生成失败。",
        "生成失敗。",
        "Échec de la génération.",
        "Falló la generación."
    ),
    e!(
        "生成が完了しました（{} 件失敗）。",
        "Generation completed ({} failed).",
        "生成完成（{} 件失败）。",
        "生成完成（{} 件失敗）。",
        "Génération terminée ({} échecs).",
        "Generación completada ({} errores)."
    ),
    e!(
        "公式高速版（v5-MF）は「言葉から声を作る」に対応していません。標準 v5 または高速 PDD モデルを選んでください。",
        "The official fast v5-MF does not support voice design. Select standard v5 or a fast PDD model.",
        "官方高速版（v5-MF）不支持根据文字生成声音。请选择标准 v5 或高速 PDD 模型。",
        "官方高速版（v5-MF）不支援依文字生成聲音。請選擇標準 v5 或高速 PDD 模型。",
        "Le v5-MF rapide officiel ne prend pas en charge le voice design. Choisissez v5 standard ou un modèle PDD rapide.",
        "La v5-MF rápida oficial no admite diseño de voz. Selecciona v5 estándar o un modelo PDD rápido."
    ),
    e!(
        "声の候補（{}/{}）：",
        "Voice candidates ({}/{}): ",
        "声音候选（{}/{}）：",
        "聲音候選（{}/{}）：",
        "Candidats de voix ({}/{}) : ",
        "Candidatos de voz ({}/{}): "
    ),
    e!(
        "声の候補：",
        "Voice candidates: ",
        "声音候选：",
        "聲音候選：",
        "Candidats de voix : ",
        "Candidatos de voz: "
    ),
    e!(
        "声の候補を生成しました。",
        "Voice candidates generated.",
        "已生成声音候选。",
        "已生成聲音候選。",
        "Candidats de voix générés.",
        "Candidatos de voz generados."
    ),
    e!(
        "対象のモデルが見つかりません。",
        "Target model not found.",
        "找不到目标模型。",
        "找不到目標模型。",
        "Modèle cible introuvable.",
        "No se encontró el modelo de destino."
    ),
    e!(
        "「{}」をダウンロードしました。",
        "Downloaded {}.",
        "已下载「{}」。",
        "已下載「{}」。",
        "{} téléchargé.",
        "Se descargó {}."
    ),
    e!(
        "参照音声ファイルが見つかりません。",
        "Reference audio file not found.",
        "找不到参考音频文件。",
        "找不到參考音訊檔案。",
        "Fichier audio de référence introuvable.",
        "No se encontró el archivo de audio de referencia."
    ),
    e!(
        "フォルダを作成できません {}: {}",
        "Cannot create folder {}: {}",
        "无法创建文件夹 {}：{}",
        "無法建立資料夾 {}：{}",
        "Impossible de créer le dossier {} : {}",
        "No se puede crear la carpeta {}: {}"
    ),
    e!(
        "WAV を書き込めません {}: {}",
        "Cannot write WAV {}: {}",
        "无法写入 WAV {}：{}",
        "無法寫入 WAV {}：{}",
        "Impossible d'écrire le WAV {} : {}",
        "No se puede escribir el WAV {}: {}"
    ),
    e!(
        "WAV を読み込めません {}: {}",
        "Cannot read WAV {}: {}",
        "无法读取 WAV {}：{}",
        "無法讀取 WAV {}：{}",
        "Impossible de lire le WAV {} : {}",
        "No se puede leer el WAV {}: {}"
    ),
    e!(
        "WAV 読み込みエラー: {}",
        "WAV read error: {}",
        "WAV 读取错误：{}",
        "WAV 讀取錯誤：{}",
        "Erreur de lecture WAV : {}",
        "Error de lectura WAV: {}"
    ),
    e!(
        "WAV を開けません {}: {}",
        "Cannot open WAV {}: {}",
        "无法打开 WAV {}：{}",
        "無法開啟 WAV {}：{}",
        "Impossible d'ouvrir le WAV {} : {}",
        "No se puede abrir el WAV {}: {}"
    ),
    e!(
        "音声ファイルが見つかりません: {}",
        "Audio file not found: {}",
        "找不到音频文件：{}",
        "找不到音訊檔案：{}",
        "Fichier audio introuvable : {}",
        "No se encontró el archivo de audio: {}"
    ),
    e!(
        "ffmpeg が見つかりません。WAV 以外の音声を読み込むには ffmpeg が必要です。",
        "ffmpeg not found. ffmpeg is required to load non-WAV audio.",
        "找不到 ffmpeg。读取非 WAV 音频需要 ffmpeg。",
        "找不到 ffmpeg。讀取非 WAV 音訊需要 ffmpeg。",
        "ffmpeg introuvable. ffmpeg est requis pour charger un audio non WAV.",
        "No se encontró ffmpeg. Se necesita ffmpeg para cargar audio que no sea WAV."
    ),
    e!(
        "ffmpeg を起動できません: {}",
        "Cannot start ffmpeg: {}",
        "无法启动 ffmpeg：{}",
        "無法啟動 ffmpeg：{}",
        "Impossible de lancer ffmpeg : {}",
        "No se puede iniciar ffmpeg: {}"
    ),
    e!(
        "音声を変換できません: {}",
        "Cannot convert audio: {}",
        "无法转换音频：{}",
        "無法轉換音訊：{}",
        "Impossible de convertir l'audio : {}",
        "No se puede convertir el audio: {}"
    ),
    e!(
        "話速は 0.75～1.50 倍で指定してください。",
        "Speed must be between 0.75 and 1.50×.",
        "语速须在 0.75～1.50 倍之间。",
        "語速須在 0.75～1.50 倍之間。",
        "La vitesse doit être comprise entre 0,75 et 1,50×.",
        "La velocidad debe estar entre 0,75 y 1,50×."
    ),
    e!(
        "話速変更には ffmpeg が必要です（PATH または runtime/ffmpeg/bin）。",
        "ffmpeg is required to change speed (PATH or runtime/ffmpeg/bin).",
        "更改语速需要 ffmpeg（PATH 或 runtime/ffmpeg/bin）。",
        "變更語速需要 ffmpeg（PATH 或 runtime/ffmpeg/bin）。",
        "ffmpeg est requis pour modifier la vitesse (PATH ou runtime/ffmpeg/bin).",
        "Se necesita ffmpeg para cambiar la velocidad (PATH o runtime/ffmpeg/bin)."
    ),
    e!(
        "話速の変更に失敗しました: {}",
        "Failed to change speed: {}",
        "更改语速失败：{}",
        "變更語速失敗：{}",
        "Échec de la modification de vitesse : {}",
        "Error al cambiar la velocidad: {}"
    ),
    e!(
        "話速変更後のファイルを保存できません: {}",
        "Cannot save the speed-changed file: {}",
        "无法保存变速后的文件：{}",
        "無法儲存變速後的檔案：{}",
        "Impossible d'enregistrer le fichier après changement de vitesse : {}",
        "No se puede guardar el archivo tras cambiar la velocidad: {}"
    ),
    e!(
        "終了無音は 0～10 秒で指定してください。",
        "Trailing silence must be 0–10 seconds.",
        "尾部静音须为 0〜10 秒。",
        "尾部靜音須為 0〜10 秒。",
        "Le silence final doit être compris entre 0 et 10 secondes.",
        "El silencio final debe estar entre 0 y 10 segundos."
    ),
    e!(
        "高さは 0.50～2.00 倍で指定してください。",
        "Pitch must be between 0.50 and 2.00×.",
        "音高须在 0.50～2.00 倍之间。",
        "音高須在 0.50～2.00 倍之間。",
        "La hauteur doit être comprise entre 0,50 et 2,00×.",
        "El tono debe estar entre 0,50 y 2,00×."
    ),
    e!(
        "高さ変更には ffmpeg（rubberband 対応）が必要です。",
        "ffmpeg with rubberband is required to change pitch.",
        "更改音高需要支持 rubberband 的 ffmpeg。",
        "變更音高需要支援 rubberband 的 ffmpeg。",
        "ffmpeg avec rubberband est requis pour modifier la hauteur.",
        "Se necesita ffmpeg con rubberband para cambiar el tono."
    ),
    e!(
        "高さの変更に失敗しました: {}",
        "Failed to change pitch: {}",
        "更改音高失败：{}",
        "變更音高失敗：{}",
        "Échec de la modification de hauteur : {}",
        "Error al cambiar el tono: {}"
    ),
    e!(
        "高さ変更後のファイルを保存できません: {}",
        "Cannot save the pitch-changed file: {}",
        "无法保存变调后的文件：{}",
        "無法儲存變調後的檔案：{}",
        "Impossible d'enregistrer le fichier après changement de hauteur : {}",
        "No se puede guardar el archivo tras cambiar el tono: {}"
    ),
    e!(
        "一時 WAV を作成できません: {}",
        "Cannot create temporary WAV: {}",
        "无法创建临时 WAV：{}",
        "無法建立暫存 WAV：{}",
        "Impossible de créer le WAV temporaire : {}",
        "No se puede crear el WAV temporal: {}"
    ),
    e!(
        "音声を開けません: {}",
        "Cannot open audio: {}",
        "无法打开音频：{}",
        "無法開啟音訊：{}",
        "Impossible d'ouvrir l'audio : {}",
        "No se puede abrir el audio: {}"
    ),
    e!(
        "再生を開始できません: {}",
        "Cannot start playback: {}",
        "无法开始播放：{}",
        "無法開始播放：{}",
        "Impossible de démarrer la lecture : {}",
        "No se puede iniciar la reproducción: {}"
    ),
    e!(
        "音声が空です。",
        "Audio is empty.",
        "音频为空。",
        "音訊為空。",
        "L'audio est vide.",
        "El audio está vacío."
    ),
    e!(
        "音声デバイスを開けません: {}",
        "Cannot open audio device: {}",
        "无法打开音频设备：{}",
        "無法開啟音訊裝置：{}",
        "Impossible d'ouvrir le périphérique audio : {}",
        "No se puede abrir el dispositivo de audio: {}"
    ),
    e!(
        "チャンネル数が不正です。",
        "Invalid channel count.",
        "声道数无效。",
        "聲道數無效。",
        "Nombre de canaux invalide.",
        "Número de canales no válido."
    ),
    e!(
        "サンプルレートが不正です。",
        "Invalid sample rate.",
        "采样率无效。",
        "取樣率無效。",
        "Fréquence d'échantillonnage invalide.",
        "Frecuencia de muestreo no válida."
    ),
    e!(
        "音声デバイスの初期化がタイムアウトしました / {}",
        "Audio device initialization timed out / {}",
        "音频设备初始化超时 / {}",
        "音訊裝置初始化逾時 / {}",
        "Délai dépassé pour l'initialisation du périphérique audio / {}",
        "Se agotó el tiempo de inicialización del dispositivo de audio / {}"
    ),
    e!(
        "音声再生は Windows のみ対応しています。",
        "Audio playback is supported on Windows only.",
        "音频播放仅支持 Windows。",
        "音訊播放僅支援 Windows。",
        "La lecture audio n'est prise en charge que sous Windows.",
        "La reproducción de audio solo es compatible con Windows."
    ),
    e!(
        "フォルダを作成できません ({}): {}",
        "Cannot create folder ({}): {}",
        "无法创建文件夹（{}）：{}",
        "無法建立資料夾（{}）：{}",
        "Impossible de créer le dossier ({}) : {}",
        "No se puede crear la carpeta ({}): {}"
    ),
    e!(
        "フォルダを作成できません: {}",
        "Cannot create folder: {}",
        "无法创建文件夹：{}",
        "無法建立資料夾：{}",
        "Impossible de créer le dossier : {}",
        "No se puede crear la carpeta: {}"
    ),
    e!(
        "JSON 変換エラー: {}",
        "JSON conversion error: {}",
        "JSON 转换错误：{}",
        "JSON 轉換錯誤：{}",
        "Erreur de conversion JSON : {}",
        "Error de conversión JSON: {}"
    ),
    e!(
        "保存できません {}: {}",
        "Cannot save {}: {}",
        "无法保存 {}：{}",
        "無法儲存 {}：{}",
        "Impossible d'enregistrer {} : {}",
        "No se puede guardar {}: {}"
    ),
    e!(
        "duration_scale は 0.5～1.5 で指定してください。",
        "duration_scale must be between 0.5 and 1.5.",
        "duration_scale 须在 0.5～1.5 之间。",
        "duration_scale 須在 0.5～1.5 之間。",
        "duration_scale doit être compris entre 0,5 et 1,5.",
        "duration_scale debe estar entre 0,5 y 1,5."
    ),
    e!(
        "{} は 0～10 で指定してください。",
        "{} must be between 0 and 10.",
        "{} 须在 0～10 之间。",
        "{} 須在 0～10 之間。",
        "{} doit être compris entre 0 et 10.",
        "{} debe estar entre 0 y 10."
    ),
    e!(
        "{} は 0～1 で指定してください。",
        "{} must be between 0 and 1.",
        "{} 须在 0～1 之间。",
        "{} 須在 0～1 之間。",
        "{} doit être compris entre 0 et 1.",
        "{} debe estar entre 0 y 1."
    ),
    e!(
        "条件反映の開始位置は終了位置以下にしてください。",
        "Condition start must not exceed the end.",
        "条件生效的起始位置须不大于结束位置。",
        "條件生效的起始位置須不大於結束位置。",
        "Le début de la condition doit être inférieur ou égal à la fin.",
        "El inicio de la condición debe ser menor o igual que el final."
    ),
    e!(
        "sway_coeff は -1～1.5 で指定してください。",
        "sway_coeff must be between -1 and 1.5.",
        "sway_coeff 须在 -1～1.5 之间。",
        "sway_coeff 須在 -1～1.5 之間。",
        "sway_coeff doit être compris entre -1 et 1,5.",
        "sway_coeff debe estar entre -1 y 1,5."
    ),
    e!(
        "条件反映方式が不正です。",
        "Invalid condition application mode.",
        "条件生效方式无效。",
        "條件生效方式無效。",
        "Mode d'application de condition invalide.",
        "Modo de aplicación de condiciones no válido."
    ),
    e!(
        "計算回数は 1～120 で指定してください。",
        "Steps must be between 1 and 120.",
        "计算次数须在 1～120 之间。",
        "計算次數須在 1～120 之間。",
        "Le nombre d'étapes doit être compris entre 1 et 120.",
        "El número de pasos debe estar entre 1 y 120."
    ),
    e!(
        "シードは 0～{} で指定してください。",
        "Seed must be between 0 and {}.",
        "种子须在 0～{} 之间。",
        "種子須在 0～{} 之間。",
        "La graine doit être comprise entre 0 et {}.",
        "La semilla debe estar entre 0 y {}."
    ),
    e!(
        "長さ（秒）は 0.5～60 で指定してください。",
        "Length (seconds) must be between 0.5 and 60.",
        "时长（秒）须在 0.5～60 之间。",
        "時長（秒）須在 0.5～60 之間。",
        "La durée (secondes) doit être comprise entre 0,5 et 60.",
        "La duración (segundos) debe estar entre 0,5 y 60."
    ),
    e!(
        "{} は {}～{} で指定してください。",
        "{} must be between {} and {}.",
        "{} 须在 {}～{} 之间。",
        "{} 須在 {}～{} 之間。",
        "{} doit être compris entre {} et {}.",
        "{} debe estar entre {} y {}."
    ),
    e!(
        "{}は {}～{} で指定してください。",
        "{} must be between {} and {}.",
        "{}须在 {}～{} 之间。",
        "{}須在 {}～{} 之間。",
        "{} doit être compris entre {} et {}.",
        "{} debe estar entre {} y {}."
    ),
    e!(
        "再スケーリングの2項目は両方指定してください。",
        "Specify both rescale fields.",
        "请同时指定重新缩放的两个项目。",
        "請同時指定重新縮放的兩個項目。",
        "Indiquez les deux champs de remise à l'échelle.",
        "Especifica los dos campos de reescalado."
    ),
    e!(
        "読み辞書の1語が長すぎます。登録した読み方を短くしてください。",
        "A dictionary entry is too long. Shorten its reading.",
        "读音词典中的某个词条过长。请缩短已注册的读音。",
        "讀音辭典中的某個詞條過長。請縮短已註冊的讀音。",
        "Une entrée du dictionnaire est trop longue. Raccourcissez sa lecture.",
        "Una entrada del diccionario es demasiado larga. Acorta su lectura."
    ),
    e!(
        "保存先は絶対パスで指定してください。",
        "Specify an absolute path for the save location.",
        "请以绝对路径指定保存位置。",
        "請以絕對路徑指定儲存位置。",
        "Indiquez un chemin absolu pour la destination.",
        "Especifica una ruta absoluta para la ubicación de guardado."
    ),
    e!(
        "書き出す音声ファイルが見つかりません。",
        "Audio file to export was not found.",
        "找不到要导出的音频文件。",
        "找不到要匯出的音訊檔案。",
        "Fichier audio à exporter introuvable.",
        "No se encontró el archivo de audio que se va a exportar."
    ),
    e!(
        "音声を読み込めません: {}",
        "Cannot read audio: {}",
        "无法读取音频：{}",
        "無法讀取音訊：{}",
        "Impossible de lire l'audio : {}",
        "No se puede leer el audio: {}"
    ),
    e!(
        "書き出しに失敗しました: {}",
        "Export failed: {}",
        "导出失败：{}",
        "匯出失敗：{}",
        "Échec de l'export : {}",
        "Falló la exportación: {}"
    ),
    e!(
        "WAVは保存済みですがTXT保存に失敗しました。",
        "WAV was saved, but saving the TXT failed.",
        "WAV 已保存，但保存 TXT 失败。",
        "WAV 已儲存，但儲存 TXT 失敗。",
        "Le WAV est enregistré, mais l'enregistrement du TXT a échoué.",
        "El WAV se guardó, pero falló el guardado del TXT."
    ),
    e!(
        "WAVは保存済みですがTXT保存に失敗しました: {}",
        "WAV was saved, but saving the TXT failed: {}",
        "WAV 已保存，但保存 TXT 失败：{}",
        "WAV 已儲存，但儲存 TXT 失敗：{}",
        "Le WAV est enregistré, mais l'enregistrement du TXT a échoué : {}",
        "El WAV se guardó, pero falló el guardado del TXT: {}"
    ),
    e!(
        "TXTが同名で存在します。保存先を確認してください。",
        "A TXT with the same name exists. Check the save location.",
        "存在同名 TXT。请检查保存位置。",
        "存在同名 TXT。請確認儲存位置。",
        "Un TXT du même nom existe. Vérifiez la destination.",
        "Ya existe un TXT con el mismo nombre. Revisa la ubicación de guardado."
    ),
    e!(
        " ほか",
        " and more",
        " 等",
        " 等",
        " et plus",
        " y más"
    ),
    e!(
        "・",
        ", ",
        "、",
        "、",
        ", ",
        ", "
    ),
    e!(
        "このアプリで保存した入力済データを選んでください。",
        "Select input data saved by this app.",
        "请选择本应用保存的输入数据。",
        "請選擇本應用程式儲存的輸入資料。",
        "Choisissez des données d'entrée enregistrées par cette application.",
        "Selecciona datos de entrada guardados por esta app."
    ),
    e!(
        "入力済データは1～1000枚のセリフにしてください。",
        "Input data must contain 1–1000 lines.",
        "输入数据须包含 1～1000 句台词。",
        "輸入資料須包含 1～1000 句臺詞。",
        "Les données d'entrée doivent contenir 1 à 1000 répliques.",
        "Los datos de entrada deben contener entre 1 y 1000 líneas."
    ),
    e!(
        "保存された生成設定を読み込めません。",
        "Cannot load the saved generation settings.",
        "无法读取已保存的生成设置。",
        "無法讀取已儲存的生成設定。",
        "Impossible de charger les paramètres de génération enregistrés.",
        "No se pueden cargar los ajustes de generación guardados."
    ),
    e!(
        "保存された設定の形式が不正です。",
        "The saved settings format is invalid.",
        "已保存的设置格式无效。",
        "已儲存的設定格式無效。",
        "Le format des paramètres enregistrés est invalide.",
        "El formato de los ajustes guardados no es válido."
    ),
    e!(
        "セリフの形式または文章の長さが不正です。",
        "The line format or text length is invalid.",
        "台词格式或文本长度无效。",
        "臺詞格式或文字長度無效。",
        "Le format de la réplique ou la longueur du texte est invalide.",
        "El formato de la línea o la longitud del texto no es válido."
    ),
    e!(
        "話者の指定が不正です。",
        "Invalid voice selection.",
        "声音指定无效。",
        "聲音指定無效。",
        "Sélection de voix invalide.",
        "Selección de voz no válida."
    ),
    e!(
        "話し方（Style Caption）の形式が不正です。",
        "The Style Caption format is invalid.",
        "语气说明（Style Caption）格式无效。",
        "語氣說明（Style Caption）格式無效。",
        "Le format du Style Caption est invalide.",
        "El formato de Style Caption no es válido."
    ),
    e!(
        "話速または無音時間が不正です。",
        "Invalid speed or silence duration.",
        "语速或静音时间无效。",
        "語速或靜音時間無效。",
        "Vitesse ou durée de silence invalide.",
        "Velocidad o tiempo de silencio no válido."
    ),
    e!(
        "音声効果の形式が不正です。",
        "The voice effects format is invalid.",
        "语音效果格式无效。",
        "語音效果格式無效。",
        "Le format des effets vocaux est invalide.",
        "El formato de los efectos de voz no es válido."
    ),
    e!(
        "音声効果の設定が不正です: {}",
        "Invalid voice effect settings: {}",
        "语音效果设置无效：{}",
        "語音效果設定無效：{}",
        "Paramètres d'effets vocaux invalides : {}",
        "Ajustes de efectos de voz no válidos: {}"
    ),
    e!(
        "未登録の声",
        "Unregistered voice",
        "未注册的声音",
        "未註冊的聲音",
        "Voix non enregistrée",
        "Voz no registrada"
    ),
    e!(
        "セリフ {} に、現在の入力内容に対応する音声がありません。未生成・失敗・変更分を生成してから操作してください。",
        "Line {} has no audio matching the current input. Generate missing, failed or changed lines first.",
        "第 {} 句没有与当前输入对应的音频。请先生成未生成・失败・已变更的部分。",
        "第 {} 句沒有與目前輸入對應的音訊。請先生成未生成・失敗・已變更的部分。",
        "La réplique {} n'a pas d'audio correspondant à la saisie actuelle. Générez les répliques manquantes, en échec ou modifiées.",
        "La línea {} no tiene audio que corresponda a la entrada actual. Genera las líneas faltantes, fallidas o modificadas."
    ),
    e!(
        "再生・保存するセリフがありません。文章を入力して音声を作成してください。",
        "No lines to play or save. Enter text and generate audio first.",
        "没有可播放或保存的台词。请输入文本并生成音频。",
        "沒有可播放或儲存的臺詞。請輸入文字並生成音訊。",
        "Aucune réplique à lire ou enregistrer. Saisissez du texte et générez l'audio.",
        "No hay líneas para reproducir o guardar. Introduce texto y genera audio."
    ),
    e!(
        "まとめる音声がありません。",
        "No audio to combine.",
        "没有可合并的音频。",
        "沒有可合併的音訊。",
        "Aucun audio à combiner.",
        "No hay audio para combinar."
    ),
    e!(
        "結合音声が大きすぎます。セリフを分けて保存してください。",
        "Combined audio is too large. Save lines separately.",
        "合并音频过大。请分开保存台词。",
        "合併音訊過大。請分開儲存臺詞。",
        "L'audio combiné est trop long. Enregistrez les répliques séparément.",
        "El audio combinado es demasiado grande. Guarda las líneas por separado."
    ),
    e!(
        "まとめ音声を保存できません: {}",
        "Cannot save combined audio: {}",
        "无法保存合并音频：{}",
        "無法儲存合併音訊：{}",
        "Impossible d'enregistrer l'audio combiné : {}",
        "No se puede guardar el audio combinado: {}"
    ),
    e!(
        "ZIP を作成できません: {}",
        "Cannot create ZIP: {}",
        "无法创建 ZIP：{}",
        "無法建立 ZIP：{}",
        "Impossible de créer le ZIP : {}",
        "No se puede crear el ZIP: {}"
    ),
    e!(
        "ZIP に追加できません: {}",
        "Cannot add to ZIP: {}",
        "无法添加到 ZIP：{}",
        "無法加入 ZIP：{}",
        "Impossible d'ajouter au ZIP : {}",
        "No se puede añadir al ZIP: {}"
    ),
    e!(
        "ZIP に書き込めません: {}",
        "Cannot write to ZIP: {}",
        "无法写入 ZIP：{}",
        "無法寫入 ZIP：{}",
        "Impossible d'écrire dans le ZIP : {}",
        "No se puede escribir en el ZIP: {}"
    ),
    e!(
        "ZIP を保存できません: {}",
        "Cannot save ZIP: {}",
        "无法保存 ZIP：{}",
        "無法儲存 ZIP：{}",
        "Impossible d'enregistrer le ZIP : {}",
        "No se puede guardar el ZIP: {}"
    ),
    e!(
        "speech ディレクトリが見つかりません: {} ({})",
        "Speech directory not found: {} ({})",
        "找不到 speech 目录：{}（{}）",
        "找不到 speech 目錄：{}（{}）",
        "Dossier speech introuvable : {} ({})",
        "No se encontró el directorio speech: {} ({})"
    ),
    e!(
        "speech.dll が見つかりません: {}",
        "speech.dll not found: {}",
        "找不到 speech.dll：{}",
        "找不到 speech.dll：{}",
        "speech.dll introuvable : {}",
        "No se encontró speech.dll: {}"
    ),
    e!(
        "speech.dll を読み込めません: {}",
        "Cannot load speech.dll: {}",
        "无法加载 speech.dll：{}",
        "無法載入 speech.dll：{}",
        "Impossible de charger speech.dll : {}",
        "No se puede cargar speech.dll: {}"
    ),
    e!(
        "speech.dll のシンボル {} が見つかりません: {}",
        "Symbol {} not found in speech.dll: {}",
        "speech.dll 中找不到符号 {}：{}",
        "speech.dll 中找不到符號 {}：{}",
        "Symbole {} introuvable dans speech.dll : {}",
        "No se encontró el símbolo {} en speech.dll: {}"
    ),
    e!(
        "音声生成を中止しました。",
        "Audio generation cancelled.",
        "已中止音频生成。",
        "已中止音訊生成。",
        "Génération audio annulée.",
        "Generación de audio cancelada."
    ),
    e!(
        "speech.cpp エラー (code={})",
        "speech.cpp error (code={})",
        "speech.cpp 错误（code={}）",
        "speech.cpp 錯誤（code={}）",
        "Erreur speech.cpp (code={})",
        "Error de speech.cpp (code={})"
    ),
    e!(
        "model_load が空のハンドルを返しました",
        "model_load returned a null handle",
        "model_load 返回了空句柄",
        "model_load 回傳了空控制代碼",
        "model_load a renvoyé un handle nul",
        "model_load devolvió un identificador nulo"
    ),
    e!(
        "音声が生成上限で途切れました。文章を分割してください。",
        "Audio was cut off at the generation limit. Split the text.",
        "音频因达到生成长度上限而被截断。请分割文本。",
        "音訊因達到生成長度上限而被截斷。請分割文字。",
        "L'audio a été coupé à la limite de génération. Divisez le texte.",
        "El audio se cortó al alcanzar el límite de generación. Divide el texto."
    ),
    e!(
        "HTTP API はローカル接続専用です（host は 127.0.0.1 / localhost / ::1 のみ）。",
        "The HTTP API is for local connections only (host must be 127.0.0.1 / localhost / ::1).",
        "HTTP API 仅限本地连接（host 仅限 127.0.0.1 / localhost / ::1）。",
        "HTTP API 僅限本機連線（host 僅限 127.0.0.1 / localhost / ::1）。",
        "L'API HTTP est réservée aux connexions locales (hôte : 127.0.0.1 / localhost / ::1 uniquement).",
        "La API HTTP es solo para conexiones locales (host: solo 127.0.0.1 / localhost / ::1)."
    ),
    e!(
        "ポート番号を 1～65535 で指定してください。",
        "Specify a port number from 1 to 65535.",
        "请指定 1～65535 的端口号。",
        "請指定 1～65535 的連接埠號。",
        "Indiquez un numéro de port entre 1 et 65535.",
        "Especifica un número de puerto entre 1 y 65535."
    ),
    e!(
        "HTTP サーバーを開始できません ({}): {}",
        "Cannot start HTTP server ({}): {}",
        "无法启动 HTTP 服务器（{}）：{}",
        "無法啟動 HTTP 伺服器（{}）：{}",
        "Impossible de démarrer le serveur HTTP ({}) : {}",
        "No se puede iniciar el servidor HTTP ({}): {}"
    ),
    e!(
        "{}に音声トラックがありません（動画の場合は音声が含まれるものを選んでください）。 {}",
        "No audio track found in {}. Choose an audio file or a video with an audio track. Details: {}",
        "{} 中没有音轨（如果是视频，请选择包含音轨的文件）。详情：{}",
        "{} 中沒有音軌（如果是影片，請選擇包含音軌的檔案）。詳情：{}",
        "Aucune piste audio dans {}. Choisissez un fichier audio ou une vidéo avec piste audio. Détails : {}",
        "No se encontró pista de audio en {}. Elija un archivo de audio o un vídeo con pista de audio. Detalles: {}"
    ),
    e!(
        "{}から音声を抽出できませんでした（音声データが空です）。",
        "Could not extract audio from {} (extracted audio data is empty).",
        "无法从 {} 提取音频（提取的数据为空）。",
        "無法從 {} 擷取音訊（擷取的資料為空）。",
        "Impossible d'extraire l'audio de {} (données audio vides).",
        "No se pudo extraer audio de {} (datos de audio vacíos)."
    ),
    e!(
        "お手本音声の読み込みに失敗しました ({}): {}",
        "Failed to load reference audio ({}): {}",
        "读取参考音频失败 ({})：{}",
        "讀取參考音訊失敗 ({})：{}",
        "Échec du chargement de l'audio de référence ({}) : {}",
        "Error al cargar el audio de referencia ({}) : {}"
    ),
    e!(
        "人声分離ランタイムをダウンロード中…",
        "Downloading vocal-separation runtime…",
        "正在下载人声分离运行时…",
        "正在下載人聲分離執行環境…",
        "Téléchargement du moteur de séparation vocale…",
        "Descargando el entorno de separación vocal…"
    ),
    e!(
        "人声分離モデルをダウンロード中…",
        "Downloading vocal-separation model…",
        "正在下载人声分离模型…",
        "正在下載人聲分離模型…",
        "Téléchargement du modèle de séparation vocale…",
        "Descargando el modelo de separación vocal…"
    ),
    e!(
        "人声分離の準備中…",
        "Preparing vocal separation…",
        "正在准备人声分离…",
        "正在準備人聲分離…",
        "Préparation de la séparation vocale…",
        "Preparando la separación vocal…"
    ),
    e!(
        "人声のみ抽出中（BGM・音楽を除去）…",
        "Extracting vocals only (removing music/BGM)…",
        "正在仅提取人声（去除 BGM·音乐）…",
        "正在僅擷取人聲（去除 BGM·音樂）…",
        "Extraction de la voix uniquement (suppression musique/BGM)…",
        "Extrayendo solo la voz (eliminando música/BGM)…"
    ),
    e!(
        "人声のみの音声を検証中…",
        "Verifying extracted vocal audio…",
        "正在验证人声文件…",
        "正在驗證人聲檔案…",
        "Vérification de l'audio vocal extrait…",
        "Verificando el audio vocal extraído…"
    ),
    e!(
        "人声のみ抽出が完了しました",
        "Vocal-only extraction complete",
        "人声提取完成",
        "人聲提取完成",
        "Extraction de la voix terminée",
        "Extracción de voz completada"
    ),
    e!(
        "人声分離がタイムアウトしました（{}秒）。",
        "Vocal separation timed out ({} s).",
        "人声分离超时（{} 秒）。",
        "人聲分離逾時（{} 秒）。",
        "La séparation vocale a expiré ({} s).",
        "Tiempo de espera de separación vocal agotado ({} s)."
    ),
    e!(
        "人声分離プロセスを起動できません: {}",
        "Could not start vocal separation process: {}",
        "无法启动人声分离进程：{}",
        "無法啟動人聲分離程序：{}",
        "Impossible de lancer le processus de séparation vocale : {}",
        "No se puede iniciar el proceso de separación vocal: {}"
    ),
    e!(
        "人声分離プロセスの監視に失敗しました: {}",
        "Failed to monitor vocal separation process: {}",
        "人声分离进程监控失败：{}",
        "人聲分離程序監控失敗：{}",
        "Échec de la surveillance du processus de séparation vocale : {}",
        "Error al supervisar el proceso de separación vocal: {}"
    ),
    e!(
        "人声分離の推論に失敗しました: {}",
        "Vocal separation inference failed: {}",
        "人声分离推理失败：{}",
        "人聲分離推理失敗：{}",
        "Échec de l'inférence de séparation vocale : {}",
        "Falló la inferencia de separación vocal: {}"
    ),
    e!(
        "抽出された人声音声ファイルを確認できません: {}",
        "Could not verify the extracted vocal WAV file: {}",
        "无法验证提取的人声音频文件：{}",
        "無法驗證擷取的人聲音訊檔案：{}",
        "Impossible de vérifier le fichier WAV vocal extrait : {}",
        "No se puede verificar el archivo WAV vocal extraído: {}"
    ),
    e!(
        "onnxruntime.dll を読み込めません ({}): {}",
        "Could not load onnxruntime.dll ({}): {}",
        "无法加载 onnxruntime.dll（{}）：{}",
        "無法載入 onnxruntime.dll（{}）：{}",
        "Impossible de charger onnxruntime.dll ({}) : {}",
        "No se puede cargar onnxruntime.dll ({}): {}"
    ),
    e!(
        "ダウンロードしたファイルの検証（サイズ・SHA-256）に失敗しました: {}",
        "Downloaded file verification (size / SHA-256) failed: {}",
        "下载文件校验（大小 / SHA-256）失败：{}",
        "下載檔案校驗（大小 / SHA-256）失敗：{}",
        "La vérification du fichier téléchargé (taille / SHA-256) a échoué : {}",
        "La verificación del archivo descargado (tamaño / SHA-256) falló: {}"
    ),
    e!(
        "ランタイムの展開に失敗しました: {}",
        "Failed to extract the runtime: {}",
        "运行时解压失败：{}",
        "執行環境解壓失敗：{}",
        "Échec de l'extraction du moteur : {}",
        "Error al extraer el entorno: {}"
    ),
    e!(
        "展開した {} の整合性（SHA-256）検証に失敗しました。",
        "Integrity check (SHA-256) failed for extracted {}.",
        "解压出的 {} 完整性（SHA-256）校验失败。",
        "解壓出的 {} 完整性（SHA-256）校驗失敗。",
        "Échec de la vérification d'intégrité (SHA-256) de {} extrait.",
        "La verificación de integridad (SHA-256) falló para {} extraído."
    ),
    e!(
        "ランタイム内に {} が見つかりません: {}",
        "{} not found in the runtime package: {}",
        "运行时包中找不到 {}：{}",
        "執行環境套件中找不到 {}：{}",
        "{} introuvable dans le paquet du moteur : {}",
        "{} no se encontró en el paquete del entorno: {}"
    ),
    e!(
        "実行ファイルパスを取得できません: {}",
        "Could not get the executable path: {}",
        "无法获取可执行文件路径：{}",
        "無法取得執行檔路徑：{}",
        "Impossible d'obtenir le chemin de l'exécutable : {}",
        "No se puede obtener la ruta del ejecutable: {}"
    ),
    e!(
        "ファイルを置き換えできません: {}",
        "Could not replace file: {}",
        "无法替换文件：{}",
        "無法取代檔案：{}",
        "Impossible de remplacer le fichier : {}",
        "No se puede reemplazar el archivo: {}"
    ),
    e!(
        "ffmpeg の完了待機に失敗しました: {}",
        "Failed while waiting for ffmpeg to finish: {}",
        "等待 ffmpeg 完成失败：{}",
        "等待 ffmpeg 完成失敗：{}",
        "Échec de l'attente de la fin de ffmpeg : {}",
        "Error al esperar la finalización de ffmpeg: {}"
    ),
    e!(
        "中止しました。",
        "Cancelled.",
        "已取消。",
        "已取消。",
        "Annulé.",
        "Cancelado."
    ),
    e!(
        "ファイルを保存できません: {}",
        "Could not save file: {}",
        "无法保存文件：{}",
        "無法儲存檔案：{}",
        "Impossible d'enregistrer le fichier : {}",
        "No se puede guardar el archivo: {}"
    ),
    e!(
        "OrtGetApiBase が見つかりません: {}",
        "OrtGetApiBase not found: {}",
        "找不到 OrtGetApiBase：{}",
        "找不到 OrtGetApiBase：{}",
        "OrtGetApiBase introuvable : {}",
        "OrtGetApiBase no encontrado: {}"
    ),
    e!(
        "duration_scale は 0.5～2.0 で指定してください。",
        "duration_scale must be between 0.5 and 2.0.",
        "duration_scale 必须在 0.5 到 2.0 之间。",
        "duration_scale 必須在 0.5 到 2.0 之間。",
        "duration_scale doit être compris entre 0,5 et 2,0.",
        "duration_scale debe estar entre 0,5 y 2,0."
    ),
    e!(
        "候補数（num_candidates）は 1～32 で指定してください。",
        "num_candidates must be between 1 and 32.",
        "候选数（num_candidates）必须在 1 到 32 之间。",
        "候選數（num_candidates）必須在 1 到 32 之間。",
        "num_candidates doit être compris entre 1 et 32.",
        "num_candidates debe estar entre 1 y 32."
    ),
    e!(
        "時間スケジュール（t_schedule_mode）は linear または sway を指定してください。",
        "t_schedule_mode must be 'linear' or 'sway'.",
        "时间调度（t_schedule_mode）必须为 linear 或 sway。",
        "時間排程（t_schedule_mode）必須為 linear 或 sway。",
        "t_schedule_mode doit être 'linear' ou 'sway'.",
        "t_schedule_mode debe ser 'linear' o 'sway'."
    ),
    e!(
        "speaker_uncond_mode は mask または noise を指定してください。",
        "speaker_uncond_mode must be 'mask' or 'noise'.",
        "speaker_uncond_mode 必须为 mask 或 noise。",
        "speaker_uncond_mode 必須為 mask 或 noise。",
        "speaker_uncond_mode doit être 'mask' ou 'noise'.",
        "speaker_uncond_mode debe ser 'mask' o 'noise'."
    ),
    e!(
        "話者モードの指定が不正です。",
        "Invalid speaker mode.",
        "说话人模式无效。",
        "說話者模式無效。",
        "Mode de voix invalide.",
        "Modo de voz no válido."
    ),
    e!(
        "モデルの指定が不正です。",
        "Invalid model specification.",
        "模型指定无效。",
        "模型指定無效。",
        "Spécification de modèle invalide.",
        "Especificación de modelo no válida."
    ),
    e!(
        "声の説明（Voice Caption）の形式が不正です。",
        "Invalid Voice Caption format.",
        "声音描述（Voice Caption）格式无效。",
        "聲音描述（Voice Caption）格式無效。",
        "Format de Voice Caption invalide.",
        "Formato de Voice Caption no válido."
    ),
    e!(
        "Speaker Inversion 埋め込みファイルが見つかりません。",
        "Speaker Inversion embedding file not found.",
        "找不到 Speaker Inversion 嵌入文件。",
        "找不到 Speaker Inversion 嵌入檔案。",
        "Fichier d'embedding Speaker Inversion introuvable.",
        "No se encontró el archivo de embedding Speaker Inversion."
    ),
    e!(
        "音声ファイル（.gguf）の生成に失敗しました: {}",
        "Failed to build voice file (.gguf): {}",
        "生成语音文件（.gguf）失败：{}",
        "產生語音檔案（.gguf）失敗：{}",
        "Échec de la création du fichier de voix (.gguf) : {}",
        "Error al generar el archivo de voz (.gguf): {}"
    ),
    e!(
        "生成された音声ファイル（.gguf）が空でした。",
        "Generated voice file (.gguf) was empty.",
        "生成的语音文件（.gguf）为空。",
        "產生的語音檔案（.gguf）為空。",
        "Le fichier de voix (.gguf) généré est vide.",
        "El archivo de voz (.gguf) generado está vacío."
    ),
    e!(
        "音声ファイル（.gguf）を生成中…",
        "Building voice file (.gguf)…",
        "正在生成语音文件（.gguf）…",
        "正在產生語音檔案（.gguf）…",
        "Génération du fichier de voix (.gguf)…",
        "Generando archivo de voz (.gguf)…"
    ),
    e!(
        "モデルファイルが見つかりません: {}",
        "Model file not found: {}",
        "找不到模型文件：{}",
        "找不到模型檔案：{}",
        "Fichier modèle introuvable : {}",
        "No se encontró el archivo del modelo: {}"
    ),
    e!(
        "このモデルは Voice Caption（言葉からの声作成）に対応していません。",
        "This model does not support Voice Caption (voice design).",
        "此模型不支持 Voice Caption（根据文字创建声音）。",
        "此模型不支援 Voice Caption（依文字建立聲音）。",
        "Ce modèle ne prend pas en charge Voice Caption (création vocale).",
        "Este modelo no admite Voice Caption (diseño de voz)."
    ),
    e!(
        "Voice Caption がトークン上限（{}トークン）を超えています（現在 {}トークン）。",
        "Voice Caption exceeds the token limit ({} tokens; got {}).",
        "Voice Caption 超出 token 上限（{} tokens；当前 {}）。",
        "Voice Caption 超出 token 上限（{} tokens；目前 {}）。",
        "Voice Caption dépasse la limite de tokens ({} tokens ; obtenu {}).",
        "Voice Caption supera el límite de tokens ({} tokens; actual {})."
    ),
    e!(
        "Style Caption がトークン上限（{}トークン）を超えています（現在 {}トークン）。",
        "Style Caption exceeds the token limit ({} tokens; got {}).",
        "Style Caption 超出 token 上限（{} tokens；当前 {}）。",
        "Style Caption 超出 token 上限（{} tokens；目前 {}）。",
        "Style Caption dépasse la limite de tokens ({} tokens ; obtenu {}).",
        "Style Caption supera el límite de tokens ({} tokens; actual {})."
    ),
    e!(
        "max_ref_seconds は有限の数値を指定してください。",
        "max_ref_seconds must be a finite number.",
        "max_ref_seconds 必须是有限数值。",
        "max_ref_seconds 必須是有限數值。",
        "max_ref_seconds doit être un nombre fini.",
        "max_ref_seconds debe ser un número finito."
    ),
    e!(
        "試聴用音声を作成できませんでした。",
        "Failed to create preview audio.",
        "无法创建试听音频。",
        "無法建立試聽音訊。",
        "Impossible de créer l'audio d'aperçu.",
        "No se pudo crear el audio de vista previa."
    ),
    e!(
        "音声が空です: {}",
        "Audio is empty: {}",
        "音频为空：{}",
        "音訊為空：{}",
        "L'audio est vide : {}",
        "El audio está vacío: {}"
    ),
    e!(
        "各参照音声は 0.2～120 秒にしてください。",
        "Each reference audio clip must be between 0.2 and 120 seconds.",
        "每段参考音频须在 0.2～120 秒之间。",
        "每段參考音訊須在 0.2～120 秒之間。",
        "Chaque audio de référence doit durer entre 0,2 et 120 secondes.",
        "Cada audio de referencia debe durar entre 0,2 y 120 segundos."
    ),
    e!(
        "参照音声の合計長は 1～120 秒にしてください。",
        "Total reference audio length must be between 1 and 120 seconds.",
        "参考音频总时长须在 1～120 秒之间。",
        "參考音訊總時長須在 1～120 秒之間。",
        "La durée totale de l'audio de référence doit être comprise entre 1 et 120 secondes.",
        "La duración total del audio de referencia debe estar entre 1 y 120 segundos."
    ),
    e!(
        "参照音声が短すぎます（0.2 秒以上にしてください）。",
        "Reference audio is too short (minimum 0.2 seconds).",
        "参考音频过短（请至少 0.2 秒）。",
        "參考音訊過短（請至少 0.2 秒）。",
        "L'audio de référence est trop court (minimum 0,2 seconde).",
        "El audio de referencia es demasiado corto (mínimo 0,2 segundos)."
    ),
    e!(
        "参照音声の合計長が短すぎます（0.5 秒以上にしてください）。",
        "Total reference audio length is too short (minimum 0.5 seconds).",
        "参考音频总时长过短（请至少 0.5 秒）。",
        "參考音訊總時長過短（請至少 0.5 秒）。",
        "La durée totale de l'audio de référence est trop courte (minimum 0,5 seconde).",
        "La duración total del audio de referencia es demasiado corta (mínimo 0,5 segundos)."
    ),
    e!(
        "抽出された音声が空です。",
        "Extracted audio is empty.",
        "提取的音频为空。",
        "擷取的音訊為空。",
        "L'audio extrait est vide.",
        "El audio extraído está vacío."
    ),
    e!(
        "学習データセットを作成しました（{} 件 / 合計 {} 秒）。文字起こしを確認してください。",
        "Dataset created ({} clips / {} s total). Please review the transcripts.",
        "已创建训练数据集（{} 个片段 / 共 {} 秒）。请核对转写文本。",
        "已建立訓練資料集（{} 個片段 / 共 {} 秒）。請核對轉寫文字。",
        "Jeu de données créé ({} clips / {} s). Veuillez vérifier les transcriptions.",
        "Dataset creado ({} clips / {} s total). Revisa las transcripciones."
    ),
    e!(
        "学習素材の音声・動画ファイルを追加してください。",
        "Please add at least one source audio or video file.",
        "请添加训练素材的音频或视频文件。",
        "請新增訓練素材的音訊或影片檔案。",
        "Veuillez ajouter au moins un fichier audio ou vidéo source.",
        "Añade al menos un archivo de audio o vídeo de origen."
    ),
    e!(
        "データセットを保存できません: {}",
        "Could not save dataset: {}",
        "无法保存数据集：{}",
        "無法儲存資料集：{}",
        "Impossible d'enregistrer le jeu de données : {}",
        "No se puede guardar el dataset: {}"
    ),
    e!(
        "データセットを読み込めません: {}",
        "Could not read dataset: {}",
        "无法读取数据集：{}",
        "無法讀取資料集：{}",
        "Impossible de lire le jeu de données : {}",
        "No se puede leer el dataset: {}"
    ),
    e!(
        "データセット形式が不正です: {}",
        "Invalid dataset format: {}",
        "数据集格式无效：{}",
        "資料集格式無效：{}",
        "Format de jeu de données invalide : {}",
        "Formato de dataset no válido: {}"
    ),
    e!(
        "音声を正規化中… ({}/{})",
        "Normalizing audio… ({}/{})",
        "正在归一化音频…（{}/{}）",
        "正在正規化音訊…（{}/{}）",
        "Normalisation audio… ({}/{})",
        "Normalizando audio… ({}/{})"
    ),
    e!(
        "ノイズ・残響を除去中… ({}/{})",
        "Removing noise/reverb… ({}/{})",
        "正在降噪去混响…（{}/{}）",
        "正在降噪去殘響…（{}/{}）",
        "Réduction bruit/réverbération… ({}/{})",
        "Eliminando ruido/reverberación… ({}/{})"
    ),
    e!(
        "ノイズ除去に失敗しました",
        "Noise reduction failed",
        "降噪失败",
        "降噪失敗",
        "Échec de la réduction de bruit",
        "Error en la reducción de ruido"
    ),
    e!(
        "発話区間を分割中（VAD）… ({}/{})",
        "Slicing speech segments (VAD)… ({}/{})",
        "正在切分语音片段（VAD）…（{}/{}）",
        "正在切分語音片段（VAD）…（{}/{}）",
        "Découpage vocal (VAD)… ({}/{})",
        "Recortando segmentos de voz (VAD)… ({}/{})"
    ),
    e!(
        "発話区間の分割（VAD）に失敗しました",
        "VAD slicing failed",
        "语音切分（VAD）失败",
        "語音切分（VAD）失敗",
        "Échec du découpage VAD",
        "Error en el recorte VAD"
    ),
    e!(
        "有効な発話クリップが見つかりませんでした（1～25秒）。",
        "No valid speech clips (1–25 s) were found.",
        "未找到有效的语音片段（1～25 秒）。",
        "未找到有效的語音片段（1～25 秒）。",
        "Aucun clip vocal valide (1–25 s) trouvé.",
        "No se encontraron clips de voz válidos (1–25 s)."
    ),
    e!(
        "文字起こし中（ReazonSpeech v2）… ({}/{})",
        "Transcribing (ReazonSpeech v2)… ({}/{})",
        "正在转写（ReazonSpeech v2）…（{}/{}）",
        "正在轉寫（ReazonSpeech v2）…（{}/{}）",
        "Transcription (ReazonSpeech v2)… ({}/{})",
        "Transcribiendo (ReazonSpeech v2)… ({}/{})"
    ),
    e!(
        "文字起こし（ASR）に失敗しました",
        "ASR transcription failed",
        "语音转写（ASR）失败",
        "語音轉寫（ASR）失敗",
        "Échec de la transcription ASR",
        "Error en la transcripción ASR"
    ),
    e!(
        "irodori-trainer.exe が見つかりません（アプリと同じフォルダに配置してください）。",
        "irodori-trainer.exe not found (place it next to the app executable).",
        "未找到 irodori-trainer.exe（请将其与主程序放在同一目录）。",
        "未找到 irodori-trainer.exe（請將其與主程式放在同一資料夾）。",
        "irodori-trainer.exe introuvable (placez-le à côté de l'application).",
        "No se encuentra irodori-trainer.exe (colócalo junto a la aplicación)."
    ),
    e!(
        "有効かつ文字起こし済みのクリップがありません。",
        "No enabled clips with transcripts are available.",
        "没有已启用且已完成转写的片段。",
        "沒有已啟用且已完成轉寫的片段。",
        "Aucun clip activé avec transcription n'est disponible.",
        "No hay clips activados con transcripción."
    ),
    e!(
        "モデルが見つかりません。",
        "Model not found.",
        "未找到模型。",
        "找不到模型。",
        "Modèle introuvable.",
        "Modelo no encontrado."
    ),
    e!(
        "音声潜在ベクトルを事前変換中… ({}/{})",
        "Pre-encoding audio latents… ({}/{})",
        "正在预编码音频潜向量…（{}/{}）",
        "正在預編碼音訊潛向量…（{}/{}）",
        "Pré-encodage des latents audio… ({}/{})",
        "Precodificando latentes de audio… ({}/{})"
    ),
    e!(
        "学習プロセスを起動できません: {}",
        "Could not start trainer process: {}",
        "无法启动训练进程：{}",
        "無法啟動訓練程序：{}",
        "Impossible de lancer le processus d'entraînement : {}",
        "No se puede iniciar el proceso de entrenamiento: {}"
    ),
    e!(
        "学習プロセスの監視に失敗しました: {}",
        "Failed to monitor trainer process: {}",
        "监控训练进程失败：{}",
        "監控訓練程序失敗：{}",
        "Échec de la surveillance de l'entraînement : {}",
        "Error al supervisar el entrenamiento: {}"
    ),
    e!(
        "Speaker Inversion 学習に失敗しました: {}",
        "Speaker Inversion training failed: {}",
        "Speaker Inversion 训练失败：{}",
        "Speaker Inversion 訓練失敗：{}",
        "Échec de l'entraînement Speaker Inversion : {}",
        "Error en el entrenamiento Speaker Inversion: {}"
    ),
    e!(
        "学習結果ファイル（.speaker.safetensors）が見つかりません。",
        "Output embedding file (.speaker.safetensors) was not found.",
        "未找到训练输出文件（.speaker.safetensors）。",
        "未找到訓練輸出檔案（.speaker.safetensors）。",
        "Fichier de sortie (.speaker.safetensors) introuvable.",
        "No se encontró el archivo de salida (.speaker.safetensors)."
    ),
    e!(
        "学習した埋め込みを話者として登録中…",
        "Registering learned embedding as a voice…",
        "正在将训练好的嵌入注册为说话人…",
        "正在將訓練好的嵌入註冊為說話者…",
        "Enregistrement de l'embedding comme voix…",
        "Registrando el embedding como voz…"
    ),
    e!(
        "学習を途中保存しました: {}",
        "Training stopped and saved checkpoint: {}",
        "训练已中途保存：{}",
        "訓練已中途儲存：{}",
        "Entraînement arrêté et sauvegardé : {}",
        "Entrenamiento detenido y guardado: {}"
    ),
    e!(
        "Speaker Inversion 学習と自動話者登録が完了しました: {}",
        "Speaker Inversion training and voice registration complete: {}",
        "Speaker Inversion 训练及自动注册已完成：{}",
        "Speaker Inversion 訓練與自動註冊已完成：{}",
        "Entraînement Speaker Inversion et enregistrement terminés : {}",
        "Entrenamiento Speaker Inversion y registro completados: {}"
    ),
    e!(
        "Speaker Inversion 学習が完了しました: {}",
        "Speaker Inversion training complete: {}",
        "Speaker Inversion 训练已完成：{}",
        "Speaker Inversion 訓練已完成：{}",
        "Entraînement Speaker Inversion terminé : {}",
        "Entrenamiento Speaker Inversion completado: {}"
    )
];
