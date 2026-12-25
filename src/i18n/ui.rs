//! UI strings used by the desktop app and shared messages (part 1).

macro_rules! e {
    ($k:expr, $en:expr, $zh:expr, $tw:expr, $fr:expr, $es:expr) => {
        ($k, [$en, $zh, $tw, $fr, $es])
    };
}

pub static TABLE: &[(&str, [&str; 5])] = &[
    e!(
        "speech.cpp を初期化できません: {}",
        "Could not initialize speech.cpp: {}",
        "无法初始化 speech.cpp：{}",
        "無法初始化 speech.cpp：{}",
        "Impossible d'initialiser speech.cpp : {}",
        "No se pudo inicializar speech.cpp: {}"
    ),
    e!(
        "API サーバー停止中",
        "API server stopped",
        "API 服务器已停止",
        "API 伺服器已停止",
        "Serveur API arrêté",
        "Servidor API detenido"
    ),
    e!(
        "API サーバー起動失敗: {}",
        "Failed to start API server: {}",
        "API 服务器启动失败：{}",
        "API 伺服器啟動失敗：{}",
        "Échec du démarrage du serveur API : {}",
        "Error al iniciar el servidor API: {}"
    ),
    e!(
        "API サーバー稼働中: http://{}",
        "API server running: http://{}",
        "API 服务器运行中：http://{}",
        "API 伺服器運作中：http://{}",
        "Serveur API actif : http://{}",
        "Servidor API activo: http://{}"
    ),
    e!(
        "ローカル HTTP API を開始しました: http://{}",
        "Local HTTP API started: http://{}",
        "已启动本地 HTTP API：http://{}",
        "已啟動本機 HTTP API：http://{}",
        "API HTTP locale démarrée : http://{}",
        "API HTTP local iniciada: http://{}"
    ),
    e!(
        "停止",
        "Stop",
        "停止",
        "停止",
        "Arrêter",
        "Detener"
    ),
    e!(
        "待機中",
        "Idle",
        "待机中",
        "待機中",
        "Prêt",
        "En espera"
    ),
    e!(
        "未生成",
        "Not generated",
        "未生成",
        "未生成",
        "Non généré",
        "Sin generar"
    ),
    e!(
        "生成中",
        "Generating",
        "生成中",
        "生成中",
        "Génération",
        "Generando"
    ),
    e!(
        "失敗",
        "Failed",
        "失败",
        "失敗",
        "Échec",
        "Error"
    ),
    e!(
        "完了",
        "Done",
        "完成",
        "完成",
        "Terminé",
        "Completado"
    ),
    e!(
        "生成完了・書き出し失敗",
        "Generated; export failed",
        "生成完成・导出失败",
        "生成完成・匯出失敗",
        "Généré ; échec de l'export",
        "Generado; fallo al exportar"
    ),
    e!(
        "中断（再生成できます）",
        "Interrupted (can regenerate)",
        "中断（可重新生成）",
        "中斷（可重新生成）",
        "Interrompu (régénération possible)",
        "Interrumpido (se puede regenerar)"
    ),
    e!(
        "モデルをダウンロード中… {} / {} MB",
        "Downloading model… {} / {} MB",
        "正在下载模型… {} / {} MB",
        "正在下載模型… {} / {} MB",
        "Téléchargement du modèle… {} / {} Mo",
        "Descargando modelo… {} / {} MB"
    ),
    e!(
        "実行機器:",
        "Device:",
        "设备：",
        "裝置：",
        "Périphérique :",
        "Dispositivo:"
    ),
    e!(
        "実行機器",
        "Device",
        "设备",
        "裝置",
        "Périphérique",
        "Dispositivo"
    ),
    e!(
        "実行機器: {}",
        "Device: {}",
        "设备：{}",
        "裝置：{}",
        "Périphérique : {}",
        "Dispositivo: {}"
    ),
    e!(
        "自動（GPU優先）",
        "Auto (GPU first)",
        "自动（GPU 优先）",
        "自動（GPU 優先）",
        "Auto (GPU prioritaire)",
        "Automático (GPU primero)"
    ),
    e!(
        "{}（{}）",
        "{} ({})",
        "{}（{}）",
        "{}（{}）",
        "{} ({})",
        "{} ({})"
    ),
    e!(
        "{} 【{}】",
        "{} [{}]",
        "{}【{}】",
        "{}【{}】",
        "{} [{}]",
        "{} [{}]"
    ),
    e!(
        "音声作成",
        "Audio",
        "音频",
        "音訊",
        "Audio",
        "Audio"
    ),
    e!(
        "声の登録・管理",
        "Voices",
        "声音管理",
        "聲音管理",
        "Voix",
        "Voces"
    ),
    e!(
        "モデル",
        "Models",
        "模型",
        "模型",
        "Modèles",
        "Modelos"
    ),
    e!(
        "読み辞書",
        "Dictionary",
        "读音词典",
        "讀音辭典",
        "Dictionnaire",
        "Diccionario"
    ),
    e!(
        "オプション設定",
        "Settings",
        "选项设置",
        "選項設定",
        "Paramètres",
        "Ajustes"
    ),
    e!(
        "クレジット",
        "Credits",
        "鸣谢",
        "鳴謝",
        "Crédits",
        "Créditos"
    ),
    e!(
        "出力フォルダを開く",
        "Open output folder",
        "打开输出文件夹",
        "開啟輸出資料夾",
        "Ouvrir le dossier de sortie",
        "Abrir carpeta de salida"
    ),
    e!(
        "話者: {} 件",
        "Voices: {}",
        "声音：{} 个",
        "聲音：{} 個",
        "Voix : {}",
        "Voces: {}"
    ),
    e!(
        "モデル: {} / {} 種",
        "Models: {} / {}",
        "模型：{} / {} 种",
        "模型：{} / {} 種",
        "Modèles : {} / {}",
        "Modelos: {} / {}"
    ),
    e!(
        "台本名:",
        "Script name:",
        "台本名称：",
        "腳本名稱：",
        "Nom du script :",
        "Nombre del guion:"
    ),
    e!(
        "無題の台本",
        "Untitled script",
        "未命名台本",
        "未命名腳本",
        "Script sans titre",
        "Guion sin título"
    ),
    e!(
        "新規台本",
        "New script",
        "新建台本",
        "新增腳本",
        "Nouveau script",
        "Nuevo guion"
    ),
    e!(
        "新しい台本を作成しました。",
        "Created a new script.",
        "已创建新台本。",
        "已建立新腳本。",
        "Nouveau script créé.",
        "Se creó un nuevo guion."
    ),
    e!(
        "保存",
        "Save",
        "保存",
        "儲存",
        "Enregistrer",
        "Guardar"
    ),
    e!(
        "台本を保存しました。",
        "Script saved.",
        "台本已保存。",
        "腳本已儲存。",
        "Script enregistré.",
        "Guion guardado."
    ),
    e!(
        "↶ 元に戻す",
        "↶ Undo",
        "↶ 撤销",
        "↶ 復原",
        "↶ Annuler",
        "↶ Deshacer"
    ),
    e!(
        "↷ やり直し",
        "↷ Redo",
        "↷ 重做",
        "↷ 重做",
        "↷ Rétablir",
        "↷ Rehacer"
    ),
    e!(
        "入力データを保存…",
        "Save input data…",
        "保存输入数据…",
        "儲存輸入資料…",
        "Enregistrer les entrées…",
        "Guardar datos de entrada…"
    ),
    e!(
        "入力データを読み込む…",
        "Load input data…",
        "读取输入数据…",
        "讀取輸入資料…",
        "Charger les entrées…",
        "Cargar datos de entrada…"
    ),
    e!(
        "まとめWAV保存…",
        "Save combined WAV…",
        "保存合并 WAV…",
        "儲存合併 WAV…",
        "Enregistrer le WAV combiné…",
        "Guardar WAV combinado…"
    ),
    e!(
        "まとめZIP保存…",
        "Save combined ZIP…",
        "保存合并 ZIP…",
        "儲存合併 ZIP…",
        "Enregistrer le ZIP combiné…",
        "Guardar ZIP combinado…"
    ),
    e!(
        "■ 再生停止",
        "■ Stop playback",
        "■ 停止播放",
        "■ 停止播放",
        "■ Arrêter la lecture",
        "■ Detener reproducción"
    ),
    e!(
        "再生を停止しました。",
        "Playback stopped.",
        "已停止播放。",
        "已停止播放。",
        "Lecture arrêtée.",
        "Reproducción detenida."
    ),
    e!(
        "セリフ:",
        "Lines:",
        "台词：",
        "臺詞：",
        "Répliques :",
        "Líneas:"
    ),
    e!(
        "(空欄)",
        "(empty)",
        "（空）",
        "（空白）",
        "(vide)",
        "(vacío)"
    ),
    e!(
        "＋ 追加",
        "+ Add",
        "＋ 添加",
        "＋ 新增",
        "＋ Ajouter",
        "＋ Añadir"
    ),
    e!(
        "↑ 上へ",
        "↑ Up",
        "↑ 上移",
        "↑ 上移",
        "↑ Monter",
        "↑ Subir"
    ),
    e!(
        "↓ 下へ",
        "↓ Down",
        "↓ 下移",
        "↓ 下移",
        "↓ Descendre",
        "↓ Bajar"
    ),
    e!(
        "複製",
        "Duplicate",
        "复制",
        "複製",
        "Dupliquer",
        "Duplicar"
    ),
    e!(
        "削除",
        "Delete",
        "删除",
        "刪除",
        "Supprimer",
        "Eliminar"
    ),
    e!(
        "長文を分割・生成・結合",
        "Split, generate & join",
        "长文拆分・生成・合并",
        "長文分割・生成・合併",
        "Découper, générer et fusionner",
        "Dividir, generar y unir"
    ),
    e!(
        "モデルの上限を超える場合のみ分割し、順番に生成して1つの音声に結合します。",
        "Splits only when model limits are exceeded, synthesizes in order and joins into one audio.",
        "仅在超过模型上限时拆分，按顺序生成并合成为一个音频。",
        "僅在超過模型上限時分割，依序生成並合併為一個音訊。",
        "Découpe uniquement si les limites du modèle sont dépassées, génère dans l'ordre et fusionne en un seul audio.",
        "Divide solo cuando se superan los límites del modelo, sintetiza en orden y une en un solo audio."
    ),
    e!(
        "モデルのトークン上限を計測できませんでした: {}",
        "Could not measure model token limit: {}",
        "无法测量模型的令牌上限：{}",
        "無法測量模型的 Token 上限：{}",
        "Impossible de mesurer la limite de jetons du modèle : {}",
        "No se pudo medir el límite de tokens del modelo: {}"
    ),
    e!(
        "{}分割チャンク {}/{} を順番に生成…",
        "{}Generating split chunk {}/{} in order...",
        "{}正在按顺序生成分块 {}/{}…",
        "{}正在依序產生分割區塊 {}/{}…",
        "{}Génération séquentielle du segment {}/{}…",
        "{}Generando segmento {}/{} en orden..."
    ),
    e!(
        "{}チャンク {}/{}",
        "{}Chunk {}/{}",
        "{}分块 {}/{}",
        "{}區塊 {}/{}",
        "{}Segment {}/{}",
        "{}Segmento {}/{}"
    ),
    e!(
        "分割チャンク {} の生成結果が空でした。",
        "Generated audio for split chunk {} was empty.",
        "分块 {} 的生成结果为空。",
        "分割區塊 {} 的產生結果為空。",
        "L'audio généré pour le segment {} est vide.",
        "El audio generado para el segmento {} está vacío."
    ),
    e!(
        "長文の分割数が上限（{} チャンク）を超えました。文章を短くしてください。",
        "Text requires more than the maximum {} chunks. Shorten the text.",
        "文本需要的分块数超过上限（{} 个分块）。请缩短文本。",
        "文本所需的分割數超過上限（{} 個區塊）。請縮短文字。",
        "Le texte nécessite plus que le maximum de {} segments. Raccourcissez le texte.",
        "El texto requiere más del máximo de {} segmentos. Acorte el texto."
    ),
    e!(
        "音声効果（音量・高さ・抑揚・ポーズ・感情）",
        "Voice effects (volume, pitch, intonation, pauses, emotion)",
        "语音效果（音量・音高・语调・停顿・情感）",
        "語音效果（音量・音高・語調・停頓・情感）",
        "Effets vocaux (volume, hauteur, intonation, pauses, émotion)",
        "Efectos de voz (volumen, tono, entonación, pausas, emoción)"
    ),
    e!(
        "音量",
        "Volume",
        "音量",
        "音量",
        "Volume",
        "Volumen"
    ),
    e!(
        " 倍",
        "×",
        " 倍",
        " 倍",
        "×",
        "×"
    ),
    e!(
        "高さ",
        "Pitch",
        "音高",
        "音高",
        "Hauteur",
        "Tono"
    ),
    e!(
        "抑揚",
        "Intonation",
        "语调",
        "語調",
        "Intonation",
        "Entonación"
    ),
    e!(
        "初期値に戻す",
        "Reset defaults",
        "恢复默认",
        "還原預設",
        "Réinitialiser",
        "Restablecer"
    ),
    e!(
        "短ポーズ",
        "Short pause",
        "短停顿",
        "短停頓",
        "Pause courte",
        "Pausa corta"
    ),
    e!(
        "長ポーズ",
        "Long pause",
        "长停顿",
        "長停頓",
        "Pause longue",
        "Pausa larga"
    ),
    e!(
        "喜び",
        "Joy",
        "喜悦",
        "喜悅",
        "Joie",
        "Alegría"
    ),
    e!(
        "怒り",
        "Anger",
        "愤怒",
        "憤怒",
        "Colère",
        "Ira"
    ),
    e!(
        "悲しみ",
        "Sadness",
        "悲伤",
        "悲傷",
        "Tristesse",
        "Tristeza"
    ),
    e!(
        "※ 喜び/怒り/悲しみ/抑揚は Style Caption 指示＋音声処理、高さはピッチ変換（rubberband）、音量・ポーズは波形処理。ポーズ初期値(150/370ms)では自然な間を維持。",
        "Joy/anger/sadness/intonation use Style Caption hints plus audio processing; pitch uses rubberband; volume and pauses are waveform processing. Default pauses (150/370 ms) keep natural timing.",
        "※ 喜悦/愤怒/悲伤/语调通过 Style Caption 提示＋音频处理，音高使用变调（rubberband），音量与停顿为波形处理。默认停顿（150/370ms）保持自然间隔。",
        "※ 喜悅/憤怒/悲傷/語調透過 Style Caption 提示＋音訊處理，音高使用變調（rubberband），音量與停頓為波形處理。預設停頓（150/370ms）保持自然間隔。",
        "Joie/colère/tristesse/intonation : indications Style Caption et traitement audio ; la hauteur utilise rubberband ; volume et pauses sont traités sur la forme d'onde. Les pauses par défaut (150/370 ms) gardent un rythme naturel.",
        "Alegría/ira/tristeza/entonación usan indicaciones Style Caption y procesado de audio; el tono usa rubberband; volumen y pausas se procesan en la onda. Las pausas por defecto (150/370 ms) mantienen un ritmo natural."
    ),
    e!(
        "読み上げ文章（タグ可）:",
        "Text to read (tags allowed):",
        "朗读文本（可用标签）：",
        "朗讀文字（可用標籤）：",
        "Texte à lire (balises autorisées) :",
        "Texto a leer (etiquetas permitidas):"
    ),
    e!(
        "[calm, measured narration]こんにちは。",
        "[calm, measured narration]Hello.",
        "[calm, measured narration]你好。",
        "[calm, measured narration]你好。",
        "[calm, measured narration]Bonjour.",
        "[calm, measured narration]Hola."
    ),
    e!(
        "読み辞書適用後: {}",
        "After dictionary: {}",
        "应用词典后：{}",
        "套用辭典後：{}",
        "Après dictionnaire : {}",
        "Tras diccionario: {}"
    ),
    e!(
        "推定長: {} 秒 ／ タグ除外文字数: {} （モデル上限 {} 秒）",
        "Est. length: {} s / chars excl. tags: {} (model limit {} s)",
        "预计时长：{} 秒 ／ 去标签字数：{} （模型上限 {} 秒）",
        "預估時長：{} 秒 ／ 去標籤字數：{} （模型上限 {} 秒）",
        "Durée est. : {} s / car. hors balises : {} (limite modèle {} s)",
        "Duración est.: {} s / car. sin etiquetas: {} (límite modelo {} s)"
    ),
    e!(
        "話者:",
        "Voice:",
        "声音：",
        "聲音：",
        "Voix :",
        "Voz:"
    ),
    e!(
        "（未選択）",
        "(none)",
        "（未选择）",
        "（未選擇）",
        "(aucune)",
        "(ninguna)"
    ),
    e!(
        "先に「声の登録・管理」で声を登録してください。",
        "Register a voice in Voices first.",
        "请先在“声音管理”中注册声音。",
        "請先在「聲音管理」中註冊聲音。",
        "Enregistrez d'abord une voix dans Voix.",
        "Registra primero una voz en Voces."
    ),
    e!(
        "※ 未登録の話者「{}」です。話者を選び直してください。",
        "Unregistered voice: {}. Select a voice.",
        "未注册的声音「{}」。请重新选择声音。",
        "未註冊的聲音「{}」。請重新選擇聲音。",
        "Voix non enregistrée : {}. Sélectionnez une voix.",
        "Voz no registrada: {}. Selecciona una voz."
    ),
    e!(
        "話し方（Style Caption・空なら話者の設定を使用）:",
        "Style Caption (empty = voice style):",
        "语气说明（Style Caption・留空使用声音设定）：",
        "語氣說明（Style Caption・留空使用聲音設定）：",
        "Style Caption (vide = style de la voix) :",
        "Style Caption (vacío = estilo de la voz):"
    ),
    e!(
        "落ち着いたナレーション。一定のペースで、明瞭に語る。",
        "Calm narration. Steady pace, clear delivery.",
        "沉稳的旁白。语速平稳，吐字清晰。",
        "沉穩的旁白。語速平穩，吐字清晰。",
        "Narration posée. Rythme régulier, articulation claire.",
        "Narración serena. Ritmo constante y dicción clara."
    ),
    e!(
        "前のセリフの続きとして生成",
        "Continue from previous line",
        "作为上一句的延续生成",
        "作為上一句的延續生成",
        "Continuer la réplique précédente",
        "Continuar desde la línea anterior"
    ),
    e!(
        "（前のセリフを先に生成してください）",
        "(generate the previous line first)",
        "（请先生成上一句）",
        "（請先生成上一句）",
        "(générez d'abord la réplique précédente)",
        "(genera primero la línea anterior)"
    ),
    e!(
        "話速:",
        "Speed:",
        "语速：",
        "語速：",
        "Vitesse :",
        "Velocidad:"
    ),
    e!(
        "倍（0.75〜1.50）",
        "× (0.75–1.50)",
        " 倍（0.75〜1.50）",
        " 倍（0.75〜1.50）",
        "× (0,75–1,50)",
        "× (0,75–1,50)"
    ),
    e!(
        "終了無音:",
        "Trailing silence:",
        "尾部静音：",
        "尾部靜音：",
        "Silence final :",
        "Silencio final:"
    ),
    e!(
        "秒（0〜10）",
        "s (0–10)",
        " 秒（0〜10）",
        " 秒（0〜10）",
        "s (0–10)",
        "s (0–10)"
    ),
    e!(
        "状態: {}",
        "Status: {}",
        "状态：{}",
        "狀態：{}",
        "État : {}",
        "Estado: {}"
    ),
    e!(
        "▶ 再生",
        "▶ Play",
        "▶ 播放",
        "▶ 播放",
        "▶ Lire",
        "▶ Reproducir"
    ),
    e!(
        "音声を再生中…（■ 再生停止で停止）",
        "Playing audio… (press ■ Stop playback to stop)",
        "正在播放…（按 ■ 停止播放可停止）",
        "正在播放…（按 ■ 停止播放可停止）",
        "Lecture en cours… (■ Arrêter la lecture pour stopper)",
        "Reproduciendo… (pulsa ■ Detener reproducción)"
    ),
    e!(
        "書き出し: {}",
        "Exported: {}",
        "导出：{}",
        "匯出：{}",
        "Exporté : {}",
        "Exportado: {}"
    ),
    e!(
        "生成設定（全カード共通）",
        "Generation settings (all lines)",
        "生成设置（所有台词共用）",
        "生成設定（所有臺詞共用）",
        "Paramètres de génération (toutes les lignes)",
        "Ajustes de generación (todas las líneas)"
    ),
    e!(
        "計算回数 steps",
        "Steps",
        "步数 steps",
        "步數 steps",
        "Étapes steps",
        "Pasos steps"
    ),
    e!(
        "シード seed",
        "Seed",
        "种子 seed",
        "種子 seed",
        "Graine seed",
        "Semilla seed"
    ),
    e!(
        "長さ秒 seconds",
        "Length (s)",
        "时长秒 seconds",
        "時長秒 seconds",
        "Durée (s) seconds",
        "Duración (s) seconds"
    ),
    e!(
        "CFG（標準 v5 のみ有効・MF/PDD では無視）",
        "CFG (standard v5 only; ignored for MF/PDD)",
        "CFG（仅标准 v5 有效，MF/PDD 忽略）",
        "CFG（僅標準 v5 有效，MF/PDD 忽略）",
        "CFG (v5 standard uniquement ; ignoré pour MF/PDD)",
        "CFG (solo v5 estándar; ignorado en MF/PDD)"
    ),
    e!(
        "このセリフを生成",
        "Generate this line",
        "生成这句台词",
        "生成這句臺詞",
        "Générer cette réplique",
        "Generar esta línea"
    ),
    e!(
        "すべて生成",
        "Generate all",
        "全部生成",
        "全部生成",
        "Tout générer",
        "Generar todo"
    ),
    e!(
        "生成中です。完了するか「停止」を押してください。",
        "Generating. Wait for completion or press Stop.",
        "生成中。请等待完成或点击“停止”。",
        "生成中。請等待完成或按「停止」。",
        "Génération en cours. Attendez la fin ou cliquez sur Arrêter.",
        "Generando. Espera a que termine o pulsa Detener."
    ),
    e!(
        "{} 枚のセリフに分割しました。",
        "Split into {} lines.",
        "已拆分为 {} 句台词。",
        "已拆分為 {} 句臺詞。",
        "Découpé en {} répliques.",
        "Dividido en {} líneas."
    ),
    e!(
        "分割は不要です（1枚に収まっています）。",
        "No split needed (fits in one line).",
        "无需拆分（已在一句内）。",
        "無需拆分（已在一句內）。",
        "Aucun découpage nécessaire.",
        "No hace falta dividir."
    ),
    e!(
        "生成対象の文章がありません。",
        "No text to generate.",
        "没有可生成的文本。",
        "沒有可生成的文字。",
        "Aucun texte à générer.",
        "No hay texto para generar."
    ),
    e!(
        "{}番のカードの話者を選んでください。",
        "Select a voice for line {}.",
        "请为第 {} 句选择声音。",
        "請為第 {} 句選擇聲音。",
        "Sélectionnez une voix pour la réplique {}.",
        "Selecciona una voz para la línea {}."
    ),
    e!(
        "{}番のカードの話者モデルが未対応です。話者を選び直してください。",
        "The voice model for line {} is unsupported. Select another voice.",
        "第 {} 句的声音模型不受支持。请重新选择声音。",
        "第 {} 句的聲音模型不受支援。請重新選擇聲音。",
        "Le modèle de voix de la réplique {} n'est pas pris en charge. Choisissez une autre voix.",
        "El modelo de voz de la línea {} no es compatible. Selecciona otra voz."
    ),
    e!(
        "モデル「{}」が未ダウンロードです。モデルタブからダウンロードしてください。",
        "Model {} is not downloaded. Download it from Models.",
        "模型「{}」尚未下载。请从模型标签页下载。",
        "模型「{}」尚未下載。請從模型分頁下載。",
        "Le modèle {} n'est pas téléchargé. Téléchargez-le dans Modèles.",
        "El modelo {} no está descargado. Descárgalo en Modelos."
    ),
    e!(
        "{}番の話者「{}」のお手本音声が見つかりません。",
        "Reference audio not found for line {} voice {}.",
        "第 {} 句的声音「{}」的参考音频未找到。",
        "第 {} 句的聲音「{}」的參考音訊未找到。",
        "Audio de référence introuvable pour la réplique {}, voix {}.",
        "No se encontró el audio de referencia de la línea {}, voz {}."
    ),
    e!(
        "1番のカードでは続き生成をオンにできません。",
        "Continuation cannot be enabled on line 1.",
        "第一句不能开启延续生成。",
        "第一句不能開啟延續生成。",
        "La continuation est impossible sur la réplique 1.",
        "No se puede activar la continuación en la línea 1."
    ),
    e!(
        "{}番のカードを続き生成するには、先に前のセリフ（{}番）の音声を生成してください。",
        "To continue line {}, generate the previous line ({}) first.",
        "要继续生成第 {} 句，请先生成上一句（第 {} 句）的音频。",
        "要繼續生成第 {} 句，請先生成上一句（第 {} 句）的音訊。",
        "Pour continuer la réplique {}, générez d'abord la précédente ({}).",
        "Para continuar la línea {}, genera primero la anterior ({})."
    ),
    e!(
        "{}番の音声効果: {}",
        "Voice effects on line {}: {}",
        "第 {} 句的语音效果：{}",
        "第 {} 句的語音效果：{}",
        "Effets vocaux de la réplique {} : {}",
        "Efectos de voz de la línea {}: {}"
    ),
    e!(
        "音声生成中…",
        "Generating audio…",
        "正在生成音频…",
        "正在生成音訊…",
        "Génération audio…",
        "Generando audio…"
    ),
    e!(
        "準備中…",
        "Preparing…",
        "准备中…",
        "準備中…",
        "Préparation…",
        "Preparando…"
    ),
    e!(
        "登録済みの声",
        "Registered voices",
        "已注册的声音",
        "已註冊的聲音",
        "Voix enregistrées",
        "Voces registradas"
    ),
    e!(
        "まだ声が登録されていません。下の「新しい声を登録する」から追加してください。",
        "No voices yet. Add one under Register a new voice below.",
        "尚未注册声音。请在下方“注册新声音”中添加。",
        "尚未註冊聲音。請在下方「註冊新聲音」中新增。",
        "Aucune voix. Ajoutez-en une sous Enregistrer une nouvelle voix.",
        "Aún no hay voces. Añade una en Registrar una nueva voz."
    ),
    e!(
        "▶ 試聴",
        "▶ Preview",
        "▶ 试听",
        "▶ 試聽",
        "▶ Écouter",
        "▶ Escuchar"
    ),
    e!(
        "試聴再生中: {}",
        "Previewing: {}",
        "正在试听：{}",
        "正在試聽：{}",
        "Écoute : {}",
        "Reproduciendo: {}"
    ),
    e!(
        "登録を削除しました。",
        "Registration deleted.",
        "已删除注册。",
        "已刪除註冊。",
        "Enregistrement supprimé.",
        "Registro eliminado."
    ),
    e!(
        "選択中の声を編集",
        "Edit selected voice",
        "编辑所选声音",
        "編輯所選聲音",
        "Modifier la voix sélectionnée",
        "Editar voz seleccionada"
    ),
    e!(
        "名前",
        "Name",
        "名称",
        "名稱",
        "Nom",
        "Nombre"
    ),
    e!(
        "話し方（Style Caption）",
        "Style Caption",
        "语气说明（Style Caption）",
        "語氣說明（Style Caption）",
        "Style Caption",
        "Style Caption"
    ),
    e!(
        "アイコンを選ぶ…",
        "Choose icon…",
        "选择图标…",
        "選擇圖示…",
        "Choisir une icône…",
        "Elegir icono…"
    ),
    e!(
        "画像",
        "Image",
        "图片",
        "圖片",
        "Image",
        "Imagen"
    ),
    e!(
        "アイコン画像を設定しました。",
        "Icon image set.",
        "已设置图标图片。",
        "已設定圖示圖片。",
        "Icône définie.",
        "Icono establecido."
    ),
    e!(
        "アイコンを削除",
        "Remove icon",
        "删除图标",
        "刪除圖示",
        "Supprimer l'icône",
        "Eliminar icono"
    ),
    e!(
        "アイコン画像を削除しました。",
        "Icon image removed.",
        "已删除图标图片。",
        "已刪除圖示圖片。",
        "Icône supprimée.",
        "Icono eliminado."
    ),
    e!(
        "変更を保存",
        "Save changes",
        "保存更改",
        "儲存變更",
        "Enregistrer",
        "Guardar cambios"
    ),
    e!(
        "話者の設定を更新しました。",
        "Voice settings updated.",
        "已更新声音设置。",
        "已更新聲音設定。",
        "Paramètres de la voix mis à jour.",
        "Ajustes de voz actualizados."
    ),
    e!(
        "別の音声で置き換え",
        "Replace audio",
        "替换音频",
        "替換音訊",
        "Remplacer l'audio",
        "Sustituir audio"
    ),
    e!(
        "音声",
        "Audio",
        "音频",
        "音訊",
        "Audio",
        "Audio"
    ),
    e!(
        "参照音声を置き換えました。",
        "Reference audio replaced.",
        "已替换参考音频。",
        "已替換參考音訊。",
        "Audio de référence remplacé.",
        "Audio de referencia sustituido."
    ),
    e!(
        "＋ 新しい声を登録する",
        "+ Register a new voice",
        "＋ 注册新声音",
        "＋ 註冊新聲音",
        "＋ Enregistrer une nouvelle voix",
        "＋ Registrar una nueva voz"
    ),
    e!(
        "例: 落ち着いた男性",
        "e.g. Calm male",
        "例：沉稳的男性",
        "例：沉穩的男性",
        "ex. Voix masculine posée",
        "ej. Voz masculina serena"
    ),
    e!(
        "話し方（Style Caption・任意）",
        "Style Caption (optional)",
        "语气说明（Style Caption・可选）",
        "語氣說明（Style Caption・選填）",
        "Style Caption (facultatif)",
        "Style Caption (opcional)"
    ),
    e!(
        "手元の音声からクローン登録（1〜120秒）",
        "Clone from local audio (1–120 s)",
        "从本地音频克隆注册（1〜120 秒）",
        "從本機音訊複製註冊（1〜120 秒）",
        "Cloner depuis un audio local (1–120 s)",
        "Clonar desde audio local (1–120 s)"
    ),
    e!(
        "音声ファイル:",
        "Audio file:",
        "音频文件：",
        "音訊檔案：",
        "Fichier audio :",
        "Archivo de audio:"
    ),
    e!(
        "選ぶ…",
        "Choose…",
        "选择…",
        "選擇…",
        "Choisir…",
        "Elegir…"
    ),
    e!(
        "この音声で登録",
        "Register with this audio",
        "用此音频注册",
        "用此音訊註冊",
        "Enregistrer avec cet audio",
        "Registrar con este audio"
    ),
    e!(
        "話者を登録しました。",
        "Voice registered.",
        "已注册声音。",
        "已註冊聲音。",
        "Voix enregistrée.",
        "Voz registrada."
    ),
    e!(
        "言葉から声を作る（ボイスデザイン）",
        "Design a voice from words (voice design)",
        "根据文字设计声音（语音设计）",
        "依文字設計聲音（語音設計）",
        "Créer une voix à partir de mots (voice design)",
        "Diseñar una voz con palabras (voice design)"
    ),
    e!(
        "声の説明（Voice Caption）:",
        "Voice Caption:",
        "声音说明（Voice Caption）：",
        "聲音說明（Voice Caption）：",
        "Voice Caption :",
        "Voice Caption:"
    ),
    e!(
        "落ち着いた低めの声の男性",
        "Calm, low male voice",
        "沉稳低沉的男声",
        "沉穩低沉的男聲",
        "Voix masculine calme et grave",
        "Voz masculina serena y grave"
    ),
    e!(
        "話し方（Style Caption・任意）:",
        "Style Caption (optional):",
        "语气说明（Style Caption・可选）：",
        "語氣說明（Style Caption・選填）：",
        "Style Caption (facultatif) :",
        "Style Caption (opcional):"
    ),
    e!(
        "候補数:",
        "Candidates:",
        "候选数：",
        "候選數：",
        "Candidats :",
        "Candidatos:"
    ),
    e!(
        "候補を生成",
        "Generate candidates",
        "生成候选",
        "生成候選",
        "Générer des candidats",
        "Generar candidatos"
    ),
    e!(
        "このモデルは言葉からの声作成に非対応です（v5-MF）",
        "This model does not support voice design (v5-MF)",
        "此模型不支持根据文字生成声音（v5-MF）",
        "此模型不支援依文字生成聲音（v5-MF）",
        "Ce modèle ne prend pas en charge le voice design (v5-MF)",
        "Este modelo no admite diseño de voz (v5-MF)"
    ),
    e!(
        "生成された候補（気に入ったものを選んで登録）:",
        "Generated candidates (pick one to register):",
        "已生成的候选（选择喜欢的进行注册）：",
        "已生成的候選（選擇喜歡的進行註冊）：",
        "Candidats générés (choisissez-en un) :",
        "Candidatos generados (elige uno):"
    ),
    e!(
        "候補 {}: {}",
        "Candidate {}: {}",
        "候选 {}：{}",
        "候選 {}：{}",
        "Candidat {} : {}",
        "Candidato {}: {}"
    ),
    e!(
        "候補 {} を再生中…",
        "Playing candidate {}…",
        "正在播放候选 {}…",
        "正在播放候選 {}…",
        "Lecture du candidat {}…",
        "Reproduciendo candidato {}…"
    ),
    e!(
        "この候補を声として登録",
        "Register this candidate as a voice",
        "将此候选用作声音注册",
        "將此候選用作聲音註冊",
        "Enregistrer ce candidat comme voix",
        "Registrar este candidato como voz"
    ),
    e!(
        "候補を話者として登録しました。",
        "Candidate registered as a voice.",
        "已将该候选注册为声音。",
        "已將該候選註冊為聲音。",
        "Candidat enregistré comme voix.",
        "Candidato registrado como voz."
    ),
    e!(
        "※ お手本音声と「声の説明（Voice Caption）」は同時に指定できません。登録した声は「音声作成」の話者一覧に表示されます。",
        "Reference audio and Voice Caption cannot be combined. Registered voices appear in the Audio voice list.",
        "参考音频与“声音说明（Voice Caption）”不能同时指定。注册的声音会显示在“音频”的声音列表中。",
        "參考音訊與「聲音說明（Voice Caption）」不能同時指定。註冊的聲音會顯示在「音訊」的聲音列表中。",
        "L'audio de référence et le Voice Caption ne peuvent pas être combinés. Les voix enregistrées apparaissent dans Audio.",
        "El audio de referencia y Voice Caption no pueden combinarse. Las voces registradas aparecen en Audio."
    ),
    e!(
        "話者名を1～80文字で入力してください。",
        "Enter a voice name of 1–80 characters.",
        "请输入 1～80 个字符的声音名称。",
        "請輸入 1～80 個字元的聲音名稱。",
        "Saisissez un nom de voix de 1 à 80 caractères.",
        "Introduce un nombre de voz de 1 a 80 caracteres."
    ),
    e!(
        "モデルを選んでください。",
        "Select a model.",
        "请选择模型。",
        "請選擇模型。",
        "Sélectionnez un modèle.",
        "Selecciona un modelo."
    ),
    e!(
        "編集対象の話者が見つかりません。",
        "The voice to edit was not found.",
        "找不到要编辑的声音。",
        "找不到要編輯的聲音。",
        "Voix à modifier introuvable.",
        "No se encontró la voz que se va a editar."
    ),
    e!(
        "参照音声は 1～120 秒にしてください。",
        "Reference audio must be 1–120 seconds.",
        "参考音频须为 1～120 秒。",
        "參考音訊須為 1～120 秒。",
        "L'audio de référence doit durer 1 à 120 secondes.",
        "El audio de referencia debe durar entre 1 y 120 segundos."
    ),
    e!(
        "音声ファイルを選んでください。",
        "Select an audio file.",
        "请选择音频文件。",
        "請選擇音訊檔案。",
        "Sélectionnez un fichier audio.",
        "Selecciona un archivo de audio."
    ),
    e!(
        "使用するモデルを選んでください。",
        "Select a model to use.",
        "请选择要使用的模型。",
        "請選擇要使用的模型。",
        "Sélectionnez le modèle à utiliser.",
        "Selecciona el modelo que se va a usar."
    ),
    e!(
        "声の説明（Voice Caption）を入力してください。",
        "Enter a Voice Caption.",
        "请输入声音说明（Voice Caption）。",
        "請輸入聲音說明（Voice Caption）。",
        "Saisissez un Voice Caption.",
        "Introduce un Voice Caption."
    ),
    e!(
        "先に登録する話者名を入力してください。",
        "Enter the voice name to register first.",
        "请先输入要注册的声音名称。",
        "請先輸入要註冊的聲音名稱。",
        "Saisissez d'abord le nom de la voix à enregistrer.",
        "Introduce primero el nombre de la voz a registrar."
    ),
    e!(
        "声の候補を生成中…",
        "Generating voice candidates…",
        "正在生成声音候选…",
        "正在生成聲音候選…",
        "Génération des candidats de voix…",
        "Generando candidatos de voz…"
    ),
    e!(
        "モデル（Irodori-TTS v5 系 9種・すべて MIT）",
        "Models (9 Irodori-TTS v5 models, all MIT)",
        "模型（Irodori-TTS v5 系列 9 种・全部 MIT）",
        "模型（Irodori-TTS v5 系列 9 種・全部 MIT）",
        "Modèles (9 modèles Irodori-TTS v5, tous MIT)",
        "Modelos (9 modelos Irodori-TTS v5, todos MIT)"
    ),
    e!(
        "更新",
        "Refresh",
        "刷新",
        "重新整理",
        "Actualiser",
        "Actualizar"
    ),
    e!(
        "モデルカタログの取得に失敗しました: {}",
        "Failed to load the model catalog: {}",
        "获取模型目录失败：{}",
        "取得模型目錄失敗：{}",
        "Échec du chargement du catalogue de modèles : {}",
        "Error al obtener el catálogo de modelos: {}"
    ),
    e!(
        "[{} / {}]",
        "[{} / {}]",
        "[{} / {}]",
        "[{} / {}]",
        "[{} / {}]",
        "[{} / {}]"
    ),
    e!(
        "既定 {} steps",
        "Default {} steps",
        "默认 {} 步",
        "預設 {} 步",
        "{} étapes par défaut",
        "{} pasos por defecto"
    ),
    e!(
        "CFG 対応",
        "CFG supported",
        "支持 CFG",
        "支援 CFG",
        "CFG pris en charge",
        "CFG compatible"
    ),
    e!(
        "guidance 蒸留済み（CFG 設定は無視されます）",
        "Guidance-distilled (CFG settings ignored)",
        "已蒸馏 guidance（CFG 设置将被忽略）",
        "已蒸餾 guidance（CFG 設定將被忽略）",
        "Distillé par guidance (paramètres CFG ignorés)",
        "Destilado con guidance (ajustes CFG ignorados)"
    ),
    e!(
        "ダウンロード済み",
        "Downloaded",
        "已下载",
        "已下載",
        "Téléchargé",
        "Descargado"
    ),
    e!(
        "「{}」を削除しました。",
        "Deleted {}.",
        "已删除「{}」。",
        "已刪除「{}」。",
        "{} supprimé.",
        "Se eliminó {}."
    ),
    e!(
        "途中: {} MB / {} MB",
        "Partial: {} MB / {} MB",
        "已下载部分：{} MB / {} MB",
        "已下載部分：{} MB / {} MB",
        "Partiel : {} Mo / {} Mo",
        "Parcial: {} MB / {} MB"
    ),
    e!(
        "未取得（{} MB）",
        "Not downloaded ({} MB)",
        "未获取（{} MB）",
        "未取得（{} MB）",
        "Non téléchargé ({} Mo)",
        "No descargado ({} MB)"
    ),
    e!(
        "未取得",
        "Not downloaded",
        "未获取",
        "未取得",
        "Non téléchargé",
        "No descargado"
    ),
    e!(
        "ダウンロード",
        "Download",
        "下载",
        "下載",
        "Télécharger",
        "Descargar"
    ),
    e!(
        "現在の処理が終わるか中止してから実行してください。",
        "Wait for the current task to finish or cancel it first.",
        "请等待当前处理结束或中止后再执行。",
        "請等待目前處理結束或中止後再執行。",
        "Attendez la fin de la tâche en cours ou annulez-la.",
        "Espera a que termine la tarea actual o cancélala."
    ),
    e!(
        "「{}」をダウンロード中…",
        "Downloading {}…",
        "正在下载「{}」…",
        "正在下載「{}」…",
        "Téléchargement de {}…",
        "Descargando {}…"
    ),
    e!(
        "ダウンロードを準備中…",
        "Preparing download…",
        "正在准备下载…",
        "正在準備下載…",
        "Préparation du téléchargement…",
        "Preparando descarga…"
    ),
    e!(
        "表記:",
        "Word:",
        "表记：",
        "表記：",
        "Mot :",
        "Término:"
    ),
    e!(
        "読み方:",
        "Reading:",
        "读音：",
        "讀音：",
        "Lecture :",
        "Lectura:"
    ),
    e!(
        "登録 / 更新",
        "Add / Update",
        "注册 / 更新",
        "註冊 / 更新",
        "Ajouter / Mettre à jour",
        "Añadir / Actualizar"
    ),
    e!(
        "「表記」と「読み方」の両方を入力してください。",
        "Enter both a word and its reading.",
        "请同时输入“表记”和“读音”。",
        "請同時輸入「表記」和「讀音」。",
        "Saisissez le mot et sa lecture.",
        "Introduce el término y su lectura."
    ),
    e!(
        "1行で入力してください。表記は100文字、読み方は200文字までです。",
        "Enter on one line. Word up to 100 chars, reading up to 200 chars.",
        "请单行输入。表记最多 100 字，读音最多 200 字。",
        "請單行輸入。表記最多 100 字，讀音最多 200 字。",
        "Saisissez sur une ligne. Mot : 100 caractères max, lecture : 200 max.",
        "Introduce en una línea. Término: hasta 100 caracteres; lectura: hasta 200."
    ),
    e!(
        "読み方を更新しました。",
        "Reading updated.",
        "已更新读音。",
        "已更新讀音。",
        "Lecture mise à jour.",
        "Lectura actualizada."
    ),
    e!(
        "読み方を登録しました。",
        "Reading added.",
        "已注册读音。",
        "已註冊讀音。",
        "Lecture enregistrée.",
        "Lectura registrada."
    ),
    e!(
        "登録はありません。",
        "No entries.",
        "暂无注册。",
        "暫無註冊。",
        "Aucune entrée.",
        "No hay entradas."
    ),
    e!(
        "選んだ登録を削除しました。",
        "Selected entry deleted.",
        "已删除所选注册。",
        "已刪除所選註冊。",
        "Entrée supprimée.",
        "Entrada eliminada."
    ),
    e!(
        "表記 → 読み方の置換。タグ表記（[...] や <soft> など）は壊さず、本文に適用されます（<soft>…</soft> 内の本文も置換対象）。元の文章は変更しません。",
        "Replace written words with readings. Tags such as [...] and <soft> are preserved; the body text is replaced (including inside <soft>…</soft>). The original text is not modified.",
        "将表记替换为读音。不会破坏标签（[...] 或 <soft> 等），仅应用于正文（<soft>…</soft> 内的正文也会替换）。不会修改原文章。",
        "將表記替換為讀音。不會破壞標籤（[...] 或 <soft> 等），僅套用於正文（<soft>…</soft> 內正文也會替換）。不會修改原文章。",
        "Remplace les mots par leur lecture. Les balises ([...], <soft>) sont préservées ; le texte est remplacé (y compris dans <soft>…</soft>). Le texte d'origine n'est pas modifié.",
        "Sustituye palabras por su lectura. Las etiquetas ([...] y <soft>) se conservan; se aplica al texto (también dentro de <soft>…</soft>). El texto original no se modifica."
    ),
    e!(
        "軽量デコーダ（PDD向け）",
        "Lightweight decoder (for PDD)",
        "轻量解码器（适用于 PDD）",
        "輕量解碼器（適用於 PDD）",
        "Décodeur léger (pour PDD)",
        "Decodificador ligero (para PDD)"
    ),
    e!(
        "高速（バランス）",
        "Fast (balanced)",
        "高速（均衡）",
        "高速（均衡）",
        "Rapide (équilibré)",
        "Rápido (equilibrado)"
    ),
    e!(
        "最速（超軽量）",
        "Fastest (ultra-light)",
        "最快（超轻量）",
        "最快（超輕量）",
        "Le plus rapide (ultra-léger)",
        "El más rápido (ultraligero)"
    ),
    e!(
        "標準（原版デコーダ）",
        "Standard (original decoder)",
        "标准（原版解码器）",
        "標準（原版解碼器）",
        "Standard (décodeur d'origine)",
        "Estándar (decodificador original)"
    ),
    e!(
        "画面の配色",
        "Color theme",
        "界面配色",
        "介面配色",
        "Thème de couleurs",
        "Tema de color"
    ),
    e!(
        "ライト",
        "Light",
        "浅色",
        "淺色",
        "Clair",
        "Claro"
    ),
    e!(
        "ダーク",
        "Dark",
        "深色",
        "深色",
        "Sombre",
        "Oscuro"
    ),
    e!(
        "システム",
        "System",
        "跟随系统",
        "跟隨系統",
        "Système",
        "Sistema"
    ),
    e!(
        "UIの表示倍率",
        "UI scale",
        "UI 显示倍率",
        "UI 顯示倍率",
        "Échelle de l'interface",
        "Escala de la interfaz"
    ),
    e!(
        "自動書き出し",
        "Auto export",
        "自动导出",
        "自動匯出",
        "Export automatique",
        "Exportación automática"
    ),
    e!(
        "生成後に outputs/exports へ自動保存する",
        "Save automatically to outputs/exports after generation",
        "生成后自动保存到 outputs/exports",
        "生成後自動儲存到 outputs/exports",
        "Enregistrer automatiquement dans outputs/exports après la génération",
        "Guardar automáticamente en outputs/exports tras generar"
    ),
    e!(
        "保存先",
        "Save location",
        "保存位置",
        "儲存位置",
        "Destination",
        "Ubicación de guardado"
    ),
    e!(
        "カスタム保存先",
        "Custom save location",
        "自定义保存位置",
        "自訂儲存位置",
        "Destination personnalisée",
        "Ubicación personalizada"
    ),
    e!(
        "フォルダを選ぶ…",
        "Choose folder…",
        "选择文件夹…",
        "選擇資料夾…",
        "Choisir un dossier…",
        "Elegir carpeta…"
    ),
    e!(
        "絶対パス",
        "Absolute path",
        "绝对路径",
        "絕對路徑",
        "Chemin absolu",
        "Ruta absoluta"
    ),
    e!(
        "ファイル名パターン",
        "File name pattern",
        "文件名模式",
        "檔名模式",
        "Modèle de nom de fichier",
        "Patrón de nombre de archivo"
    ),
    e!(
        "カスタムパターン",
        "Custom pattern",
        "自定义模式",
        "自訂模式",
        "Modèle personnalisé",
        "Patrón personalizado"
    ),
    e!(
        "使えるトークン: $連番$ / $話者名$ / $テキスト$ / $日付$",
        "Available tokens: $連番$ / $話者名$ / $テキスト$ / $日付$",
        "可用标记：$連番$ / $話者名$ / $テキスト$ / $日付$",
        "可用標記：$連番$ / $話者名$ / $テキスト$ / $日付$",
        "Jetons disponibles : $連番$ / $話者名$ / $テキスト$ / $日付$",
        "Tokens disponibles: $連番$ / $話者名$ / $テキスト$ / $日付$"
    ),
    e!(
        "テキスト保存",
        "Save text",
        "保存文本",
        "儲存文字",
        "Enregistrer le texte",
        "Guardar texto"
    ),
    e!(
        "書き出し時に同名の .txt（読み上げ文章）も保存する",
        "Also save a .txt with the same name (text to read) on export",
        "导出时同时保存同名 .txt（朗读文本）",
        "匯出時同時儲存同名 .txt（朗讀文字）",
        "Enregistrer aussi un .txt du même nom (texte à lire) lors de l'export",
        "Guardar también un .txt con el mismo nombre (texto a leer) al exportar"
    ),
    e!(
        "ローカル HTTP API",
        "Local HTTP API",
        "本地 HTTP API",
        "本機 HTTP API",
        "API HTTP locale",
        "API HTTP local"
    ),
    e!(
        "GUI 起動時に API サーバーを自動開始（127.0.0.1 のみ）",
        "Start the API server automatically when the GUI starts (127.0.0.1 only)",
        "启动 GUI 时自动启动 API 服务器（仅 127.0.0.1）",
        "啟動 GUI 時自動啟動 API 伺服器（僅 127.0.0.1）",
        "Démarrer le serveur API à l'ouverture (127.0.0.1 uniquement)",
        "Iniciar el servidor API al abrir la interfaz (solo 127.0.0.1)"
    ),
    e!(
        "ポート:",
        "Port:",
        "端口：",
        "連接埠：",
        "Port :",
        "Puerto:"
    ),
    e!(
        "API サーバーを開始",
        "Start API server",
        "启动 API 服务器",
        "啟動 API 伺服器",
        "Démarrer le serveur API",
        "Iniciar servidor API"
    ),
    e!(
        "API サーバーを停止",
        "Stop API server",
        "停止 API 服务器",
        "停止 API 伺服器",
        "Arrêter le serveur API",
        "Detener servidor API"
    ),
    e!(
        "API サーバーを停止しました。",
        "API server stopped.",
        "已停止 API 服务器。",
        "已停止 API 伺服器。",
        "Serveur API arrêté.",
        "Servidor API detenido."
    ),
    e!(
        "POST /v1/irodori/synthesize ・ POST /v1/audio/speech ・ stream=true で句単位ストリーミング。詳細は GET / を参照。",
        "POST /v1/irodori/synthesize, POST /v1/audio/speech; stream=true streams per phrase. See GET / for details.",
        "POST /v1/irodori/synthesize ・ POST /v1/audio/speech ・ stream=true 按句流式输出。详情见 GET /。",
        "POST /v1/irodori/synthesize ・ POST /v1/audio/speech ・ stream=true 逐句串流輸出。詳見 GET /。",
        "POST /v1/irodori/synthesize, POST /v1/audio/speech ; stream=true diffuse phrase par phrase. Détails via GET /.",
        "POST /v1/irodori/synthesize, POST /v1/audio/speech; stream=true emite por frase. Consulta GET / para más detalles."
    ),
    e!(
        "設定を保存",
        "Save settings",
        "保存设置",
        "儲存設定",
        "Enregistrer les paramètres",
        "Guardar ajustes"
    ),
    e!(
        "設定を保存しました。",
        "Settings saved.",
        "设置已保存。",
        "設定已儲存。",
        "Paramètres enregistrés.",
        "Ajustes guardados."
    ),
    e!(
        "モデルをメモリから解放",
        "Unload model from memory",
        "从内存释放模型",
        "從記憶體釋放模型",
        "Décharger le modèle de la mémoire",
        "Liberar modelo de la memoria"
    ),
    e!(
        "生成完了後に実行してください。",
        "Run this after generation finishes.",
        "请在生成完成后执行。",
        "請在生成完成後執行。",
        "À exécuter une fois la génération terminée.",
        "Ejecútalo cuando termine la generación."
    ),
    e!(
        "エンジンのロックに失敗しました: {}",
        "Failed to lock the engine: {}",
        "引擎加锁失败：{}",
        "引擎上鎖失敗：{}",
        "Échec du verrouillage du moteur : {}",
        "Error al bloquear el motor: {}"
    ),
    e!(
        "モデルをメモリから解放しました。",
        "Model unloaded from memory.",
        "已从内存释放模型。",
        "已從記憶體釋放模型。",
        "Modèle déchargé de la mémoire.",
        "Modelo liberado de la memoria."
    ),
    e!(
        "※ 実行機器・軽量デコーダは次回の生成（モデル読み込み）から反映されます。",
        "Device and lightweight decoder take effect on the next generation (model load).",
        "※ 设备与轻量解码器将在下次生成（加载模型）时生效。",
        "※ 裝置與輕量解碼器將於下次生成（載入模型）時生效。",
        "Le périphérique et le décodeur léger s'appliquent à la génération suivante (chargement du modèle).",
        "El dispositivo y el decodificador ligero se aplican en la próxima generación (carga del modelo)."
    ),
    e!(
        "Irodori-TTS v5 をローカルで使える Windows 向けネイティブデスクトップ音声スタジオです。",
        "A native Windows desktop voice studio for using Irodori-TTS v5 locally.",
        "可在本地使用 Irodori-TTS v5 的 Windows 原生桌面语音工作室。",
        "可在本機使用 Irodori-TTS v5 的 Windows 原生桌面語音工作室。",
        "Studio vocal de bureau natif pour Windows permettant d'utiliser Irodori-TTS v5 localement.",
        "Estudio de voz de escritorio nativo para Windows que permite usar Irodori-TTS v5 localmente."
    ),
    e!(
        "{}（{} / {}）",
        "{} ({} / {})",
        "{}（{} / {}）",
        "{}（{} / {}）",
        "{} ({} / {})",
        "{} ({} / {})"
    ),
    e!(
        "、",
        ", ",
        "、",
        "、",
        ", ",
        ", "
    ),
    e!(
        "クレジット・ライセンス",
        "Credits and licenses",
        "鸣谢与许可",
        "鳴謝與授權",
        "Crédits et licences",
        "Créditos y licencias"
    ),
    e!(
        "・本プロジェクト: MIT License",
        "This project: MIT License",
        "本项目：MIT License",
        "本專案：MIT License",
        "Ce projet : MIT License",
        "Este proyecto: MIT License"
    ),
    e!(
        "・推論エンジン: nyosegawa / speech.cpp v0.19.0（MIT・GGML / Vulkan / CPU）",
        "Inference engine: nyosegawa / speech.cpp v0.19.0 (MIT; GGML / Vulkan / CPU)",
        "推理引擎：nyosegawa / speech.cpp v0.19.0（MIT・GGML / Vulkan / CPU）",
        "推理引擎：nyosegawa / speech.cpp v0.19.0（MIT・GGML / Vulkan / CPU）",
        "Moteur d'inférence : nyosegawa / speech.cpp v0.19.0 (MIT ; GGML / Vulkan / CPU)",
        "Motor de inferencia: nyosegawa / speech.cpp v0.19.0 (MIT; GGML / Vulkan / CPU)"
    ),
    e!(
        "・標準 v5 / v5-MF モデル: Aratako / Irodori-TTS-v5-Small（MIT）",
        "Standard v5 / v5-MF models: Aratako / Irodori-TTS-v5-Small (MIT)",
        "标准 v5 / v5-MF 模型：Aratako / Irodori-TTS-v5-Small（MIT）",
        "標準 v5 / v5-MF 模型：Aratako / Irodori-TTS-v5-Small（MIT）",
        "Modèles v5 / v5-MF standard : Aratako / Irodori-TTS-v5-Small (MIT)",
        "Modelos v5 / v5-MF estándar: Aratako / Irodori-TTS-v5-Small (MIT)"
    ),
    e!(
        "・PDD 蒸留モデル: DeNA / Irodori-TTS-v5-Small-PDD-4step・PDD-2step（MIT）",
        "PDD distilled models: DeNA / Irodori-TTS-v5-Small-PDD-4step, PDD-2step (MIT)",
        "PDD 蒸馏模型：DeNA / Irodori-TTS-v5-Small-PDD-4step・PDD-2step（MIT）",
        "PDD 蒸餾模型：DeNA / Irodori-TTS-v5-Small-PDD-4step・PDD-2step（MIT）",
        "Modèles distillés PDD : DeNA / Irodori-TTS-v5-Small-PDD-4step, PDD-2step (MIT)",
        "Modelos destilados PDD: DeNA / Irodori-TTS-v5-Small-PDD-4step, PDD-2step (MIT)"
    ),
    e!(
        "・GGUF 変換: sakasegawa（MIT）",
        "GGUF conversion: sakasegawa (MIT)",
        "GGUF 转换：sakasegawa（MIT）",
        "GGUF 轉換：sakasegawa（MIT）",
        "Conversion GGUF : sakasegawa (MIT)",
        "Conversión GGUF: sakasegawa (MIT)"
    ),
    e!(
        "・フォント: Zen Maru Gothic（SIL OFL 1.1）",
        "Font: Zen Maru Gothic (SIL OFL 1.1)",
        "字体：Zen Maru Gothic（SIL OFL 1.1）",
        "字型：Zen Maru Gothic（SIL OFL 1.1）",
        "Police : Zen Maru Gothic (SIL OFL 1.1)",
        "Fuente: Zen Maru Gothic (SIL OFL 1.1)"
    ),
    e!(
        "・FFmpeg（LGPL ビルド）をシステムまたは runtime/ffmpeg から使用",
        "Uses FFmpeg (LGPL build) from the system or runtime/ffmpeg",
        "使用系统或 runtime/ffmpeg 中的 FFmpeg（LGPL 构建）",
        "使用系統或 runtime/ffmpeg 中的 FFmpeg（LGPL 建置）",
        "Utilise FFmpeg (build LGPL) du système ou de runtime/ffmpeg",
        "Usa FFmpeg (compilación LGPL) del sistema o de runtime/ffmpeg"
    ),
    e!(
        "詳細は licenses/ フォルダ内の各ファイルを参照してください。",
        "See the files in the licenses/ folder for details.",
        "详情请参阅 licenses/ 文件夹中的各个文件。",
        "詳情請參閱 licenses/ 資料夾中的各檔案。",
        "Voir les fichiers du dossier licenses/ pour plus de détails.",
        "Consulta los archivos de la carpeta licenses/ para más detalles."
    ),
    e!(
        "注意: 本人の明示的な同意のない声の複製・なりすまし、人をだます音声や誤情報の拡散は禁止されています。",
        "Note: cloning or impersonating a voice without explicit consent, and deceptive audio or disinformation, are prohibited.",
        "注意：禁止未经本人明确同意复制或冒充他人声音，以及制造欺骗性音频或传播虚假信息。",
        "注意：禁止未經本人明確同意複製或冒充他人聲音，以及製造欺騙性音訊或散布虛假資訊。",
        "Remarque : interdiction de cloner ou usurper une voix sans consentement explicite, ainsi que de diffuser des audios trompeurs ou de la désinformation.",
        "Nota: se prohíbe clonar o suplantar una voz sin consentimiento explícito, así como difundir audio engañoso o desinformación."
    ),
    e!(
        "元に戻しました。",
        "Undone.",
        "已撤销。",
        "已復原。",
        "Annulé.",
        "Deshecho."
    ),
    e!(
        "やり直しました。",
        "Redone.",
        "已重做。",
        "已重做。",
        "Rétabli.",
        "Rehecho."
    ),
    e!(
        "入力データ JSON",
        "Input data JSON",
        "输入数据 JSON",
        "輸入資料 JSON",
        "Données d'entrée JSON",
        "Datos de entrada JSON"
    ),
    e!(
        "JSON に変換できません: {}",
        "Cannot convert to JSON: {}",
        "无法转换为 JSON：{}",
        "無法轉換為 JSON：{}",
        "Conversion JSON impossible : {}",
        "No se puede convertir a JSON: {}"
    ),
    e!(
        "保存できません: {}",
        "Cannot save: {}",
        "无法保存：{}",
        "無法儲存：{}",
        "Enregistrement impossible : {}",
        "No se puede guardar: {}"
    ),
    e!(
        "入力データを保存しました: {}",
        "Input data saved: {}",
        "已保存输入数据：{}",
        "已儲存輸入資料：{}",
        "Données d'entrée enregistrées : {}",
        "Datos de entrada guardados: {}"
    ),
    e!(
        "音声の作成が終わってから呼び出してください。",
        "Load this after audio generation finishes.",
        "请在音频生成完成后再读取。",
        "請在音訊生成完成後再讀取。",
        "Chargez ceci une fois la génération audio terminée.",
        "Carga esto cuando termine la generación de audio."
    ),
    e!(
        "入力済データを読み込めません: {}",
        "Cannot load input data: {}",
        "无法读取输入数据：{}",
        "無法讀取輸入資料：{}",
        "Chargement des données d'entrée impossible : {}",
        "No se pueden cargar los datos de entrada: {}"
    ),
    e!(
        "入力済データは8MB以内にしてください。",
        "Input data must be 8 MB or less.",
        "输入数据须在 8MB 以内。",
        "輸入資料須在 8MB 以內。",
        "Les données d'entrée doivent faire 8 Mo max.",
        "Los datos de entrada deben ocupar 8 MB o menos."
    ),
    e!(
        "入力済データを読み込めません。ファイルの形式を確認してください。",
        "Cannot load input data. Check the file format.",
        "无法读取输入数据。请检查文件格式。",
        "無法讀取輸入資料。請確認檔案格式。",
        "Impossible de charger les données d'entrée. Vérifiez le format du fichier.",
        "No se pueden cargar los datos de entrada. Comprueba el formato del archivo."
    ),
    e!(
        " {}枚の話者を選び直してください。",
        " Re-select voices for {} lines.",
        " 请重新选择 {} 句的声音。",
        " 請重新選擇 {} 句的聲音。",
        " Sélectionnez à nouveau les voix pour {} répliques.",
        " Vuelve a seleccionar la voz de {} líneas."
    ),
    e!(
        "入力済データを呼び出しました。{}",
        "Input data loaded.{}",
        "已读取输入数据。{}",
        "已讀取輸入資料。{}",
        "Données d'entrée chargées.{}",
        "Datos de entrada cargados.{}"
    ),
    e!(
        "音声の生成が終わってから実行してください。",
        "Run this after audio generation finishes.",
        "请在音频生成完成后再执行。",
        "請在音訊生成完成後再執行。",
        "À exécuter une fois la génération audio terminée.",
        "Ejecútalo cuando termine la generación de audio."
    ),
    e!(
        "まとめ音声を保存しました: {}",
        "Combined audio saved: {}",
        "已保存合并音频：{}",
        "已儲存合併音訊：{}",
        "Audio combiné enregistré : {}",
        "Audio combinado guardado: {}"
    ),
    e!(
        "アイコン画像を読み込めません: {}",
        "Cannot load icon image: {}",
        "无法读取图标图片：{}",
        "無法讀取圖示圖片：{}",
        "Impossible de charger l'icône : {}",
        "No se puede cargar la imagen del icono: {}"
    ),
    e!(
        "アイコン画像は2MB以内にしてください。",
        "Icon image must be 2 MB or less.",
        "图标图片须在 2MB 以内。",
        "圖示圖片須在 2MB 以內。",
        "L'icône doit faire 2 Mo max.",
        "La imagen del icono debe ocupar 2 MB o menos."
    ),
    e!(
        "保存先を作成できません: {}",
        "Cannot create the save location: {}",
        "无法创建保存位置：{}",
        "無法建立儲存位置：{}",
        "Impossible de créer la destination : {}",
        "No se puede crear la ubicación de guardado: {}"
    ),
    e!(
        "アイコン画像を保存できません: {}",
        "Cannot save icon image: {}",
        "无法保存图标图片：{}",
        "無法儲存圖示圖片：{}",
        "Impossible d'enregistrer l'icône : {}",
        "No se puede guardar la imagen del icono: {}"
    ),
    e!(
        "{}（{}・{}steps）",
        "{} ({} · {} steps)",
        "{}（{}・{}steps）",
        "{}（{}・{}steps）",
        "{} ({} · {} étapes)",
        "{} ({} · {} pasos)"
    ),
    e!(
        "GUI を起動できません: {}",
        "Cannot start the GUI: {}",
        "无法启动 GUI：{}",
        "無法啟動 GUI：{}",
        "Impossible de lancer l'interface : {}",
        "No se puede iniciar la GUI: {}"
    ),
    e!(
        "言語 (Language):",
        "Language:",
        "语言：",
        "語言：",
        "Langue :",
        "Idioma:"
    ),
    e!(
        "まとめWAVのセリフ間の無音",
        "Gap between lines in bundle WAV",
        "合并 WAV 的句间静音",
        "合併 WAV 的句間靜音",
        "Silence entre répliques (WAV groupé)",
        "Silencio entre líneas (WAV combinado)"
    ),
    e!(
        "まとめWAV保存時に各セリフの間へ挿入する無音の秒数（0.0 秒で挿入しません）。ZIP まとめ保存には適用されません。",
        "Silence (seconds) inserted between lines when saving a bundle WAV. 0.0 adds none. Not applied to bundle ZIP.",
        "保存合并 WAV 时在各句之间插入的静音秒数（0.0 秒不插入）。不适用于合并 ZIP。",
        "儲存合併 WAV 時在各句之間插入的靜音秒數（0.0 秒不插入）。不適用於合併 ZIP。",
        "Silence (secondes) inséré entre les répliques lors de l'enregistrement du WAV groupé. 0,0 = aucun. Non appliqué au ZIP.",
        "Silencio (segundos) insertado entre líneas al guardar el WAV combinado. 0,0 = ninguno. No se aplica al ZIP."
    ),
    e!(
        "出力形式",
        "Output format",
        "输出格式",
        "輸出格式",
        "Format de sortie",
        "Formato de salida"
    ),
    e!(
        "自動書き出し・CLI・MCP の既定の出力形式です。",
        "Default format for auto-export, CLI synth and MCP synthesis.",
        "自动导出、CLI synth 与 MCP 合成的默认输出格式。",
        "自動匯出、CLI synth 與 MCP 合成的預設輸出格式。",
        "Format par défaut pour l'export auto, la CLI synth et MCP.",
        "Formato predeterminado para exportación automática, CLI synth y MCP."
    ),
    e!(
        "MP3 音質設定",
        "MP3 audio quality settings",
        "MP3 音质设置",
        "MP3 音質設定",
        "Réglages de qualité MP3",
        "Ajustes de calidad MP3"
    ),
    e!(
        "ビットレート方式",
        "Bitrate mode",
        "码率模式",
        "位元率模式",
        "Mode de débit",
        "Modo de tasa de bits"
    ),
    e!(
        "VBR（可変ビットレート・推奨）",
        "VBR (variable bitrate, recommended)",
        "VBR（可变码率，推荐）",
        "VBR（可變位元率，建議）",
        "VBR (débit variable, recommandé)",
        "VBR (tasa variable, recomendado)"
    ),
    e!(
        "CBR（固定ビットレート）",
        "CBR (constant bitrate)",
        "CBR（固定码率）",
        "CBR（固定位元率）",
        "CBR (débit constant)",
        "CBR (tasa constante)"
    ),
    e!(
        "ABR（平均ビットレート）",
        "ABR (average bitrate)",
        "ABR（平均码率）",
        "ABR（平均位元率）",
        "ABR (débit moyen)",
        "ABR (tasa media)"
    ),
    e!(
        "ビットレート",
        "Bitrate",
        "码率",
        "位元率",
        "Débit binaire",
        "Tasa de bits"
    ),
    e!(
        "VBR 品質",
        "VBR quality",
        "VBR 质量",
        "VBR 品質",
        "Qualité VBR",
        "Calidad VBR"
    ),
    e!(
        "0 = 最高音質（大きめ）/ 9 = 最小サイズ。LAME の VBR 品質 (-qscale:a) です。",
        "0 = highest quality (larger files) / 9 = smallest size. LAME VBR quality (-qscale:a).",
        "0 = 最高音质（文件较大）/ 9 = 最小体积。LAME VBR 品质（-qscale:a）。",
        "0 = 最高音質（檔案較大）/ 9 = 最小體積。LAME VBR 品質（-qscale:a）。",
        "0 = qualité maximale (plus grand) / 9 = taille minimale. Qualité VBR LAME (-qscale:a).",
        "0 = máxima calidad (más grande) / 9 = tamaño mínimo. Calidad VBR de LAME (-qscale:a)."
    ),
    e!(
        "サンプリングレート",
        "Sample rate",
        "采样率",
        "取樣率",
        "Fréquence d'échantillonnage",
        "Frecuencia de muestreo"
    ),
    e!(
        "元のサンプリングレートのまま",
        "Keep source sample rate",
        "保持原始采样率",
        "保持原始取樣率",
        "Conserver la fréquence source",
        "Mantener frecuencia original"
    ),
    e!(
        "チャンネル数",
        "Channels",
        "声道数",
        "聲道數",
        "Canaux",
        "Canales"
    ),
    e!(
        "モノラル（1ch）",
        "Mono (1 ch)",
        "单声道（1ch）",
        "單聲道（1ch）",
        "Mono (1 canal)",
        "Mono (1 canal)"
    ),
    e!(
        "ステレオ（2ch）",
        "Stereo (2 ch)",
        "立体声（2ch）",
        "立體聲（2ch）",
        "Stéréo (2 canaux)",
        "Estéreo (2 canales)"
    ),
    e!(
        "ビットリザーバを使う",
        "Use bit reservoir",
        "使用比特储库",
        "使用位元儲備",
        "Utiliser le réservoir de bits",
        "Usar reserva de bits"
    ),
    e!(
        "CBR/ABR 時にビットをフレーム間で融通します（MP3 の音質に影響します）。",
        "Shares bits across frames in CBR/ABR mode (affects MP3 audio quality).",
        "在 CBR/ABR 模式下跨帧调节比特（影响 MP3 音质）。",
        "在 CBR/ABR 模式下跨幀調節位元（影響 MP3 音質）。",
        "Mutualise les bits entre trames en mode CBR/ABR (influence la qualité MP3).",
        "Comparte bits entre fotogramas en modo CBR/ABR (afecta a la calidad MP3)."
    ),
    e!(
        "ジョイントステレオ",
        "Joint stereo",
        "联合立体声",
        "聯合立體聲",
        "Stéréo jointe",
        "Estéreo conjunto"
    ),
    e!(
        "ステレオ出力時のみ有効です。",
        "Effective only when stereo output is selected.",
        "仅在输出立体声时生效。",
        "僅在輸出立體聲時生效。",
        "Actif uniquement en sortie stéréo.",
        "Efectivo solo con salida estéreo."
    ),
    e!(
        "まとめMP3保存…",
        "Save combined MP3…",
        "保存合并 MP3…",
        "儲存合併 MP3…",
        "Enregistrer MP3 groupé…",
        "Guardar MP3 combinado…"
    ),
    e!(
        "MP3 は FFmpeg (libmp3lame) でエンコードされます。出力形式で MP3 を選ぶと自動書き出し・CLI・MCP の既定出力が MP3 になります。まとめWAV保存は常に WAV、まとめMP3保存は常に MP3 で保存します。",
        "MP3 is encoded with FFmpeg (libmp3lame). Selecting MP3 as output format makes auto-export, CLI and MCP default to MP3. 'Save combined WAV' always writes WAV; 'Save combined MP3' always writes MP3.",
        "MP3 使用 FFmpeg（libmp3lame）编码。输出格式选为 MP3 时，自动导出、CLI 与 MCP 默认输出为 MP3。「保存合并 WAV」始终为 WAV，「保存合并 MP3」始终为 MP3。",
        "MP3 使用 FFmpeg（libmp3lame）編碼。輸出格式選為 MP3 時，自動匯出、CLI 與 MCP 預設輸出為 MP3。「儲存合併 WAV」始終為 WAV，「儲存合併 MP3」始終為 MP3。",
        "MP3 est encodé avec FFmpeg (libmp3lame). Choisir MP3 comme format de sortie règle l'export auto, la CLI et MCP sur MP3. « WAV groupé » reste WAV, « MP3 groupé » est toujours MP3.",
        "MP3 se codifica con FFmpeg (libmp3lame). Elegir MP3 como formato establece la exportación automática, CLI y MCP en MP3. «WAV combinado» siempre es WAV y «MP3 combinado» siempre es MP3."
    ),
    e!(
        "音声・動画",
        "Audio or video",
        "音频或视频",
        "音訊或影片",
        "Audio ou vidéo",
        "Audio o vídeo"
    ),
    e!(
        "音声・動画ファイル:",
        "Audio / video file:",
        "音频/视频文件：",
        "音訊/影片檔案：",
        "Fichier audio/vidéo :",
        "Archivo de audio/vídeo:"
    ),
    e!(
        "手元の音声・動画からクローン登録（1〜120秒）",
        "Clone from local audio or video (1–120 s)",
        "从本地音频或视频克隆注册（1〜120 秒）",
        "從本機音訊或影片複製註冊（1〜120 秒）",
        "Cloner depuis un audio ou une vidéo locaux (1–120 s)",
        "Clonar desde audio o vídeo local (1–120 s)"
    ),
    e!(
        "動画ファイルを選ぶと音声トラックを自動抽出します（WAV・MP3 等の音声ファイルもそのまま指定可）。",
        "Selecting a video file extracts its audio track automatically (audio files such as WAV or MP3 also work directly).",
        "选择视频文件时会自动提取其音轨（WAV、MP3 等音频文件也可直接指定）。",
        "選擇影片檔案時會自動擷取其音軌（WAV、MP3 等音訊檔案也可直接指定）。",
        "Choisir une vidéo en extrait automatiquement la piste audio (les fichiers audio WAV, MP3, etc. restent acceptés).",
        "Al elegir un vídeo se extrae su pista de audio automáticamente (los archivos de audio como WAV o MP3 también se aceptan)."
    ),
    e!(
        "音声または動画ファイルを選んでください。",
        "Select an audio or video file.",
        "请选择音频或视频文件。",
        "請選擇音訊或影片檔案。",
        "Sélectionnez un fichier audio ou vidéo.",
        "Selecciona un archivo de audio o vídeo."
    ),
    e!(
        "人声のみ抽出（BGM・音楽を除去）",
        "Extract vocals only (remove music/BGM)",
        "仅提取人声（去除 BGM·音乐）",
        "僅提取人聲（去除 BGM·音樂）",
        "Extraire la voix uniquement (supprimer musique/BGM)",
        "Extraer solo la voz (eliminar música/BGM)"
    ),
    e!(
        "人声のみ抽出で置き換え",
        "Replace after vocal extraction",
        "提取人声后替换",
        "提取人聲後替換",
        "Remplacer après extraction vocale",
        "Reemplazar tras extraer la voz"
    ),
    e!(
        "人声抽出中…",
        "Extracting vocals…",
        "正在提取人声…",
        "正在提取人聲…",
        "Extraction de la voix…",
        "Extrayendo la voz…"
    ),
    e!(
        "人声のみ抽出（BGM・音楽を除去）して登録します。初回は高精度 Mel-Band-RoFormer 分離モデル（約472MB）と ONNX Runtime を自動取得します（GPU/CPU 自動切替）。",
        "Registers after extracting vocals only (removing BGM/music) in a dedicated circuit. On first use, the high-accuracy Mel-Band-RoFormer model (~472 MB) and ONNX Runtime are downloaded automatically (auto GPU/CPU).",
        "将在独立回路中仅提取人声（去除 BGM·音乐）后注册。首次使用会自动下载高精度 Mel-Band-RoFormer 模型（约 472MB）与 ONNX Runtime（自动切换 GPU/CPU）。",
        "將在獨立迴路中僅提取人聲（去除 BGM·音樂）後註冊。首次使用會自動下載高精度 Mel-Band-RoFormer 模型（約 472MB）與 ONNX Runtime（自動切換 GPU/CPU）。",
        "Enregistre après extraction de la voix seule (suppression BGM/musique) dans un circuit dédié. Au premier usage, le modèle haute précision Mel-Band-RoFormer (~472 Mo) et ONNX Runtime sont téléchargés automatiquement (GPU/CPU auto).",
        "Registra tras extraer solo la voz (eliminando BGM/música) en un circuito dedicado. En el primer uso se descargan automáticamente el modelo Mel-Band-RoFormer (~472 MB) y ONNX Runtime (GPU/CPU automático)."
    ),
    e!(
        "台本を保存しました: {}",
        "Script saved: {}",
        "台本已保存：{}",
        "台本已儲存：{}",
        "Script enregistré : {}",
        "Script guardado: {}"
    ),
    e!(
        "</{}> に対応する開始タグ <{}> がありません。",
        "</{}> has no matching opening tag <{}>.",
        "</{}> 没有对应的开始标签 <{}>。",
        "</{}> 沒有對應的開始標籤 <{}>。",
        "</{}> n'a pas de balise d'ouverture correspondante <{}>.",
        "</{}> no tiene etiqueta de apertura correspondiente <{}>."
    ),
    e!(
        "<{}> の内側で </{}> が閉じられています（正しい入れ子にしてください）。",
        "<{}> contains a closing </{}> (nest tags correctly).",
        "<{}> 内部出现关闭标签 </{}>（请正确嵌套）。",
        "<{}> 內部出現關閉標籤 </{}>（請正確巢狀嵌套）。",
        "<{}> contient une fermeture </{}> (imbriquez correctement les balises).",
        "<{}> contiene un cierre </{}> (anide bien las etiquetas)."
    ),
    e!(
        "タグボタンは選択中の文字を囲みます（選択がなければカーソル位置に空の対を挿入します）。テキスト欄で [ または < を入力するとタグ候補が出ます（↑↓で選択、Enter または Tab で確定、Esc で閉じる）。候補のラベルは学習データでの使用頻度（とてもよく使われる／よく使われる／やや少ない）で、よく使われるものほど確実です。<whisper> <emphasis> <soft> <fast> <slow> <stress> <forceful> は閉じタグまで適用され、[...] には [soft breathy giggle] のような英語の自由記述を入れます。",
        "The tag buttons wrap the selected text (or insert an empty pair at the cursor). Typing [ or < in the text box suggests tags (Up/Down to choose, Enter or Tab to accept, Esc to close). A suggestion's label shows how common the description was in the training data (very common / common / less common) — common ones are the most reliable. <whisper> <emphasis> <soft> <fast> <slow> <stress> <forceful> apply up to their closing tag; [...] holds a free-form English annotation such as [soft breathy giggle].",
        "标签按钮会包裹选中的文字（未选中时在光标处插入空标签对）。在文本框中输入 [ 或 < 会显示标签候选项（用 ↑↓ 选择，Enter 或 Tab 确认，Esc 关闭）。候选项的标签表示该描述在训练数据中的使用频率（很常用／常用／较少用），越常用越可靠。<whisper> <emphasis> <soft> <fast> <slow> <stress> <forceful> 作用到其闭合标签为止；[...] 内写英文自由描述，例如 [soft breathy giggle]。",
        "標籤按鈕會包覆選取的文字（未選取時在游標處插入空標籤對）。在文字方塊中輸入 [ 或 < 會顯示標籤候選項（用 ↑↓ 選擇，Enter 或 Tab 確認，Esc 關閉）。候選項的標籤表示該描述在訓練資料中的使用頻率（很常用／常用／較少用），越常用越可靠。<whisper> <emphasis> <soft> <fast> <slow> <stress> <forceful> 作用到其閉合標籤為止；[...] 內寫英文自由描述，例如 [soft breathy giggle]。",
        "Les boutons de balises entourent le texte sélectionné (ou insèrent une paire vide au curseur). Taper [ ou < dans la zone de texte propose des balises (Haut/Bas pour choisir, Entrée ou Tab pour accepter, Échap pour fermer). L'étiquette d'une suggestion indique la fréquence de la description dans les données d'entraînement (très courante / courante / moins courante) — les plus courantes sont les plus fiables. <whisper> <emphasis> <soft> <fast> <slow> <stress> <forceful> s'appliquent jusqu'à leur balise de fermeture ; [...] contient une annotation libre en anglais comme [soft breathy giggle].",
        "Los botones de etiqueta envuelven el texto seleccionado (o insertan un par vacío en el cursor). Escribir [ o < en el cuadro de texto sugiere etiquetas (Arriba/Abajo para elegir, Intro o Tab para aceptar, Esc para cerrar). La etiqueta de una sugerencia indica la frecuencia de la descripción en los datos de entrenamiento (muy común / común / menos común); las más comunes son las más fiables. <whisper> <emphasis> <soft> <fast> <slow> <stress> <forceful> se aplican hasta su etiqueta de cierre; [...] contiene una anotación libre en inglés como [soft breathy giggle]."
    ),
    e!(
        "ささやくように（ささやき声）",
        "Whispered",
        "低语（耳语声）",
        "低語（耳語聲）",
        "Chuchoté",
        "Susurrado"
    ),
    e!(
        "単語・短い句を強調",
        "The word or phrase is emphasized",
        "强调词或短语",
        "強調詞或短語",
        "Le mot ou la phrase est mis en valeur",
        "Se enfatiza la palabra o frase"
    ),
    e!(
        "やわらかく穏やかな、静かな声（ささやきではない）",
        "Soft, gentle, quiet voice (not a whisper)",
        "柔和、温和、安静的声音（不是耳语）",
        "柔和、溫和、安靜的聲音（不是耳語）",
        "Voix douce, calme et discrète (pas un chuchotement)",
        "Voz suave, amable y callada (no un susurro)"
    ),
    e!(
        "速く話す",
        "Spoken quickly",
        "快速地说",
        "快速地說",
        "Parlé rapidement",
        "Habla rápida"
    ),
    e!(
        "ゆっくり、引き伸ばして話す",
        "Spoken slowly, drawn out",
        "缓慢地说，拉长",
        "緩慢地說，拉長",
        "Parlé lentement, en allongeant",
        "Habla lenta y alargada"
    ),
    e!(
        "単語に強い強勢を置く",
        "Strong stress on a word",
        "对单词施加强烈重音",
        "對單字施加強烈重音",
        "Forte accentuation sur un mot",
        "Fuerte acento en una palabra"
    ),
    e!(
        "力強く、大きく、響かせて",
        "Forceful, loud, projected",
        "有力、响亮、有穿透力",
        "有力、響亮、有穿透力",
        "Puissant, fort, projeté",
        "Enérgico, fuerte, proyectado"
    ),
    e!(
        "[...] 自由記述タグ（英語）: delivery タグ（後続の話し方）や event タグ（その位置の音）を書く",
        "[...] free-form tag (English): write a delivery tag (how the following words are spoken) or an event tag (a sound at that point)",
        "[...] 自由文本标签（英文）：写 delivery 标签（后续怎么读）或 event 标签（该位置的音效）",
        "[...] 自由文字標籤（英文）：寫 delivery 標籤（後續怎麼讀）或 event 標籤（該位置的聲音）",
        "[...] balise libre (en anglais) : écrivez une balise de jeu (comment la suite est dite) ou une balise d'événement (un son à cet endroit)",
        "[...] etiqueta libre (en inglés): escribe una etiqueta de interpretación (cómo se dice lo siguiente) o de evento (un sonido en ese punto)"
    ),
    e!(
        "とてもよく使われる",
        "very common",
        "很常用",
        "很常用",
        "très courante",
        "muy común"
    ),
    e!(
        "よく使われる",
        "common",
        "常用",
        "常用",
        "courante",
        "común"
    ),
    e!(
        "やや少ない",
        "less common",
        "较少用",
        "較少用",
        "moins courante",
        "menos común"
    ),
    e!(
        "公式の Style Caption 例文:",
        "Official Style Caption examples:",
        "官方 Style Caption 例句：",
        "官方 Style Caption 例句：",
        "Exemples officiels de Style Caption :",
        "Ejemplos oficiales de Style Caption:"
    ),
    e!(
        "公式のタグ付き例文:",
        "Official tagged text examples:",
        "官方标签例文：",
        "官方標籤例文：",
        "Exemples de texte à balises officiels :",
        "Ejemplos de texto con etiquetas oficiales:"
    ),
    e!(
        "例文を選んで挿入…",
        "Choose an example to insert…",
        "选择例句并插入…",
        "選擇例句並插入…",
        "Choisir un exemple à insérer…",
        "Elegir un ejemplo para insertar…"
    ),
    e!(
        "例文を選んで追記…",
        "Choose an example to append…",
        "选择例句并追加…",
        "選擇例句並追加…",
        "Choisir un exemple à ajouter…",
        "Elegir un ejemplo para añadir…"
    ),
    e!(
        "公式の Voice Caption 例文:",
        "Official Voice Caption examples:",
        "官方 Voice Caption 例句：",
        "官方 Voice Caption 例句：",
        "Exemples officiels de Voice Caption :",
        "Ejemplos oficiales de Voice Caption:"
    ),
    e!(
        "例文を選んで置き換え…",
        "Choose an example to replace…",
        "选择例句并替换…",
        "選擇例句並替換…",
        "Choisir un exemple à remplacer…",
        "Elegir un ejemplo para reemplazar…"
    ),
    e!(
        "Voice Caption は「誰が話すか」（年齢・性別・声の高さ・響き・質感）を書きます。Style Caption（どう話すか）とは分けて書いてください。",
        "Voice Caption describes who speaks (age, gender, pitch, resonance, texture). Keep it separate from the Style Caption (how the text is spoken).",
        "Voice Caption 描述“谁在说”（年龄、性别、音高、共鸣、质感）。请与 Style Caption（怎么说）分开写。",
        "Voice Caption 描述「誰在說」（年齡、性別、音高、共鳴、質感）。請與 Style Caption（怎麼說）分開寫。",
        "La Voice Caption décrit qui parle (âge, genre, hauteur, résonance, texture). À garder séparée de la Style Caption (comment le texte est dit).",
        "La Voice Caption describe quién habla (edad, género, tono, resonancia, textura). Sepárala de la Style Caption (cómo se dice el texto)."
    ),
    e!(
        "未対応のタグ {} です（範囲タグは公式の 7 種 <whisper> <emphasis> <soft> <fast> <slow> <stress> <forceful> のみ）。",
        "Unsupported tag {}. Scoped tags are exactly the official 7 kinds <whisper> <emphasis> <soft> <fast> <slow> <stress> <forceful>.",
        "不支持的标签 {}。范围标签仅限官方 7 种 <whisper> <emphasis> <soft> <fast> <slow> <stress> <forceful>。",
        "不支援的標籤 {}。範圍標籤僅限官方 7 種 <whisper> <emphasis> <soft> <fast> <slow> <stress> <forceful>。",
        "Balise non prise en charge {}. Les balises de portée sont exactement les 7 types officiels <whisper> <emphasis> <soft> <fast> <slow> <stress> <forceful>.",
        "Etiqueta no compatible {}. Las etiquetas de rango son exactamente los 7 tipos oficiales <whisper> <emphasis> <soft> <fast> <slow> <stress> <forceful>."
    ),
    e!(
        "<{}> が閉じられていません（公式仕様: 閉じタグのない範囲タグは残りの全文に適用されます）。",
        "<{}> is not closed (by the official specification, an opening tag without its closing tag applies to the rest of the text).",
        "<{}> 未闭合（按官方规格，没有闭合标签的范围标签会作用于其后的全部文字）。",
        "<{}> 未閉合（依官方規格，沒有閉合標籤的範圍標籤會套用到其後全部文字）。",
        "<{}> n'est pas fermée (selon la spécification officielle, une balise ouvrante sans fermeture s'applique au reste du texte).",
        "<{}> no está cerrada (según la especificación oficial, una etiqueta de apertura sin cierre se aplica al resto del texto)."
    ),
    e!(
        "タグがありません。タグなしの文章は、Style Caption で感情を指定しても平坦になりやすいです。表現を付けたいときは冒頭に [calm, measured narration] などの delivery タグを置いてください（中立の朗読ならタグなしでも可）。",
        "No tags. Untagged text tends to come out flat even when the Style Caption asks for emotion. For expressive speech, place a delivery tag such as [calm, measured narration] at the start (plain text is fine for neutral reading).",
        "没有标签。无标签的文字即使 Style Caption 指定了情感也容易读得平淡。想要表现力时，请在开头放一个 delivery 标签，例如 [calm, measured narration]（中立朗读可不用标签）。",
        "沒有標籤。無標籤的文字即使 Style Caption 指定了情感也容易讀得平淡。想要表現力時，請在開頭放一個 delivery 標籤，例如 [calm, measured narration]（中立朗讀可不用標籤）。",
        "Aucune balise. Un texte sans balise a tendance à être plat même si la Style Caption demande de l'émotion. Pour une lecture expressive, placez une balise de jeu comme [calm, measured narration] au début (le texte nu convient à une lecture neutre).",
        "Sin etiquetas. El texto sin etiquetas suele sonar plano aunque la Style Caption pida emoción. Para una lectura expresiva, pon una etiqueta de interpretación como [calm, measured narration] al principio (el texto sin etiquetas vale para lectura neutra)."
    ),
    e!(
        "タグとキャプションの書き方（公式仕様）",
        "How to write tags and captions (official rules)",
        "标签与说明的写法（官方规范）",
        "標籤與說明的寫法（官方規格）",
        "Écrire les balises et les captions (règles officielles)",
        "Cómo escribir etiquetas y captions (normas oficiales)"
    ),
    e!(
        "・タグは英語の小文字で書き、読み上げられません（音声になりません）。",
        "- Write tags in English, lower case; they are not read aloud.",
        "・标签用英文小写书写，不会被朗读（不会变成声音）。",
        "・標籤用英文小寫書寫，不會被朗讀（不會變成聲音）。",
        "- Écrivez les balises en anglais, en minuscules ; elles ne sont pas lues à voix haute.",
        "- Escribe las etiquetas en inglés, en minúsculas; no se leen en voz alta."
    ),
    e!(
        "・自由記述タグ [...] は2種類: delivery タグ（後続の話し方を指定。2〜3語をカンマ区切りで、冒頭や話し方が変わる位置に置く。例: [calm, measured narration] [shy, breathy] [cheerful and animated]）と event タグ（その位置で鳴る音。例: [soft inhalation] [pause] [sharp gasp] [soft breathy giggle]）。",
        "- Free-form tags [...] come in two kinds: delivery tags (how the following words are spoken; two or three comma-separated descriptors at the start or where the delivery changes; e.g. [calm, measured narration], [shy, breathy], [cheerful and animated]) and event tags (a sound at that point; e.g. [soft inhalation], [pause], [sharp gasp], [soft breathy giggle]).",
        "・自由文本标签 [...] 分两种：delivery 标签（指定后续怎么说；2～3 个词用逗号分隔，放在开头或说话方式变化处。例：[calm, measured narration]、[shy, breathy]、[cheerful and animated]）与 event 标签（该位置发出的声音。例：[soft inhalation]、[pause]、[sharp gasp]、[soft breathy giggle]）。",
        "・自由文字標籤 [...] 分兩種：delivery 標籤（指定後續怎麼說；2～3 個詞以逗號分隔，放在開頭或說話方式變化處。例：[calm, measured narration]、[shy, breathy]、[cheerful and animated]）與 event 標籤（該位置發出的聲音。例：[soft inhalation]、[pause]、[sharp gasp]、[soft breathy giggle]）。",
        "- Les balises libres [...] sont de deux sortes : balises de jeu (comment la suite est dite ; deux ou trois descripteurs séparés par des virgules, au début ou là où le jeu change ; ex. [calm, measured narration], [shy, breathy], [cheerful and animated]) et balises d'événement (un son à cet endroit ; ex. [soft inhalation], [pause], [sharp gasp], [soft breathy giggle]).",
        "- Las etiquetas libres [...] son de dos tipos: etiquetas de interpretación (cómo se dicen las palabras siguientes; dos o tres descriptores separados por comas, al principio o donde cambia la interpretación; p. ej. [calm, measured narration], [shy, breathy], [cheerful and animated]) y etiquetas de evento (un sonido en ese punto; p. ej. [soft inhalation], [pause], [sharp gasp], [soft breathy giggle])."
    ),
    e!(
        "・範囲タグ（公式の7種）: <whisper> ささやき声 / <emphasis> 単語・句の強調 / <soft> やわらかく穏やかな静かな声（ささやきではない） / <fast> 速く / <slow> ゆっくり引き伸ばして（fast と slow は予測長さも変える） / <stress> 単語への強い強勢（最も少ない） / <forceful> 力強く大きく響かせて。入れ子にでき、[...] を内側に書けます。",
        "- Scoped tags (the official 7): <whisper> whispered / <emphasis> emphasized word or phrase / <soft> soft, gentle, quiet voice (not a whisper) / <fast> spoken quickly / <slow> spoken slowly, drawn out (fast and slow also change the predicted length) / <stress> strong stress on a word (rarest) / <forceful> forceful, loud, projected. They nest, and [...] tags may be written inside them.",
        "・范围标签（官方 7 种）：<whisper> 耳语 / <emphasis> 强调词或短语 / <soft> 柔和温和安静的声音（不是耳语） / <fast> 快速 / <slow> 缓慢拉长（fast 与 slow 也会改变预测长度） / <stress> 单词的强烈重音（最少见） / <forceful> 有力、响亮、有穿透力。可嵌套，内部可写 [...]。",
        "・範圍標籤（官方 7 種）：<whisper> 耳語 / <emphasis> 強調詞或短語 / <soft> 柔和溫和安靜的聲音（不是耳語） / <fast> 快速 / <slow> 緩慢拉長（fast 與 slow 也會改變預測長度） / <stress> 單字的強烈重音（最少見） / <forceful> 有力、響亮、有穿透力。可巢狀，內部可寫 [...]。",
        "- Balises de portée (les 7 officielles) : <whisper> chuchoté / <emphasis> mot ou phrase mis en valeur / <soft> voix douce, calme et discrète (pas un chuchotement) / <fast> parlé rapidement / <slow> parlé lentement, en allongeant (fast et slow modifient aussi la durée prévue) / <stress> forte accentuation d'un mot (le plus rare) / <forceful> puissant, fort, projeté. Elles s'imbriquent et peuvent contenir des balises [...].",
        "- Etiquetas de rango (las 7 oficiales): <whisper> susurrado / <emphasis> palabra o frase enfatizada / <soft> voz suave, amable y callada (no un susurro) / <fast> habla rápida / <slow> habla lenta y alargada (fast y slow también cambian la duración prevista) / <stress> fuerte acento en una palabra (la más rara) / <forceful> enérgico, fuerte, proyectado. Se anidan y pueden contener etiquetas [...] dentro."
    ),
    e!(
        "・範囲タグは必ず閉じる。閉じタグのない開始タグは、公式仕様では残りの全文に適用されます。",
        "- Close every scoped tag you open. By the official specification, an opening tag without its closing tag applies to the rest of the text.",
        "・范围标签一定要闭合。按官方规格，没有闭合标签的开始标签会作用于其余全部文字。",
        "・範圍標籤一定要閉合。依官方規格，沒有閉合標籤的開始標籤會套用到其餘全部文字。",
        "- Fermez chaque balise de portée ouverte. Selon la spécification officielle, une balise ouvrante sans fermeture s'applique au reste du texte.",
        "- Cierra toda etiqueta de rango que abras. Según la especificación oficial, una etiqueta de apertura sin cierre se aplica al resto del texto."
    ),
    e!(
        "・タグのない文章は平坦になりやすい（Style Caption で感情を指定しても）。表現を付けたいときは冒頭に delivery タグを置く。中立の朗読ならタグなしでも可。",
        "- Text without tags tends to come out flat, even with an emotional Style Caption. For expressive speech put a delivery tag at the start; plain text is fine for neutral reading.",
        "・没有标签的文字容易读得平淡（即使 Style Caption 指定了情感）。想要表现力时在开头放 delivery 标签；中立朗读可以不加标签。",
        "・沒有標籤的文字容易讀得平淡（即使 Style Caption 指定了情感）。想要表現力時在開頭放 delivery 標籤；中立朗讀可以不加標籤。",
        "- Un texte sans balises a tendance à être plat, même avec une Style Caption émotionnelle. Pour une lecture expressive, placez une balise de jeu au début ; le texte nu convient à une lecture neutre.",
        "- El texto sin etiquetas suele sonar plano, incluso con una Style Caption emotiva. Para una lectura expresiva pon una etiqueta de interpretación al principio; el texto sin etiquetas vale para lectura neutra."
    ),
    e!(
        "・Voice Caption = 「誰が話すか」（年齢・性別・声の高さ・響き・質感）。Style Caption = 「どう話すか」（感情・態度・速さ・音量・抑揚・明瞭さ）。混ぜない。日本語・英語どちらも可、1〜2文。",
        "- Voice Caption = who speaks (age, gender, pitch, resonance, texture). Style Caption = how the text is spoken (emotion, attitude, pace, volume, intonation, articulation). Do not mix them. English or Japanese, one or two sentences.",
        "・Voice Caption = “谁在说”（年龄、性别、音高、共鸣、质感）。Style Caption = “怎么说”（情感、态度、速度、音量、语调、清晰度）。不要混写。日文或英文均可，1～2 句。",
        "・Voice Caption = 「誰在說」（年齡、性別、音高、共鳴、質感）。Style Caption = 「怎麼說」（情感、態度、速度、音量、語調、清晰度）。不要混寫。日文或英文皆可，1～2 句。",
        "- Voice Caption = qui parle (âge, genre, hauteur, résonance, texture). Style Caption = comment le texte est dit (émotion, attitude, débit, volume, intonation, articulation). Ne les mélangez pas. En anglais ou en japonais, en une ou deux phrases.",
        "- Voice Caption = quién habla (edad, género, tono, resonancia, textura). Style Caption = cómo se dice el texto (emoción, actitud, velocidad, volumen, entonación, articulación). No las mezcles. En inglés o en japonés, en una o dos frases."
    ),
    e!(
        "選択中：セリフ {}",
        "Selected: line {}",
        "已选中：第 {} 句",
        "已選取：第 {} 句",
        "Sélection : réplique {}",
        "Seleccionado: línea {}"
    ),
    e!(
        "演出タグ",
        "Performance tags",
        "演出标签",
        "演出標籤",
        "Balises de jeu",
        "Etiquetas de interpretación"
    ),
    e!(
        "台詞ごとに長文を分割・生成・結合する機能を有効にします（すべて生成にも適用・長い台詞は自動で有効）",
        "Enable per-line split, generate & join for long text (also applies to Generate all; enabled automatically for long lines).",
        "为每句台词启用“长文分割、生成并合并”功能（同样适用于全部生成；长台词会自动启用）。",
        "為每句台詞啟用「長文分割、生成並合併」功能（同樣適用於全部生成；長台詞會自動啟用）。",
        "Active la fonction « diviser, générer et assembler » pour chaque réplique longue (s'applique aussi à Tout générer ; activée automatiquement pour les répliques longues).",
        "Activa la función de dividir, generar y unir textos largos por cada línea (también se aplica a Generar todo; se activa automáticamente para líneas largas)."
    ),
    e!(
        "セリフ {}",
        "Line {}",
        "第 {} 句",
        "第 {} 句",
        "Réplique {}",
        "Línea {}"
    ),
    e!(
        "モデル情報を開けません ({}): {}",
        "Cannot open model info ({}): {}",
        "无法打开模型信息（{}）：{}",
        "無法開啟模型資訊（{}）：{}",
        "Impossible d'ouvrir les informations du modèle ({}): {}",
        "No se pudo abrir la información del modelo ({}): {}"
    ),
    e!(
        "この speech.dll は軽量モデル情報 API に対応していません。",
        "This speech.dll does not support the lightweight model info API.",
        "此 speech.dll 不支持轻量模型信息 API。",
        "此 speech.dll 不支援輕量模型資訊 API。",
        "Ce speech.dll ne prend pas en charge l'API d'information de modèle légère.",
        "Este speech.dll no admite la API ligera de información del modelo."
    ),
    e!(
        "モデル情報ハンドルが空です。",
        "Model info handle is empty.",
        "模型信息句柄为空。",
        "模型資訊控制代碼為空。",
        "Le handle d'information du modèle est vide.",
        "El identificador de información del modelo está vacío."
    ),
    e!(
        "キャンセルされました",
        "Cancelled",
        "已取消",
        "已取消",
        "Annulé",
        "Cancelado"
    ),
    e!(
        "チャンクのサンプルレートが一致しません ({} Hz vs {} Hz)。",
        "Chunk sample rates do not match ({} Hz vs {} Hz).",
        "分块采样率不一致（{} Hz 与 {} Hz）。",
        "區塊取樣率不一致（{} Hz 與 {} Hz）。",
        "Les taux d'échantillonnage des blocs ne correspondent pas ({} Hz vs {} Hz).",
        "Las tasas de muestreo de los bloques no coinciden ({} Hz vs {} Hz)."
    ),
    e!(
        "表記欄で Enter → 読み方欄へ（両方入力済みならそのまま登録）。読み方欄で Enter → 登録して次の入力へ。一覧の語をクリックすると読み込んで編集できます。",
        "Enter in Word → move to Reading (or register right away if both are filled). Enter in Reading → register and continue with the next entry. Click a word in the list to load it for editing.",
        "在“表记”栏按 Enter → 移到“读音”栏（两栏都已填写则直接注册）。在“读音”栏按 Enter → 注册并继续输入下一项。点击列表中的词可载入编辑。",
        "在「表記」欄按 Enter → 移到「讀音」欄（兩欄都已填寫則直接註冊）。在「讀音」欄按 Enter → 註冊並繼續輸入下一項。點擊清單中的詞可載入編輯。",
        "Entrée dans Mot → passe à Lecture (ou enregistre si les deux sont remplis). Entrée dans Lecture → enregistre et passe à la saisie suivante. Cliquez un mot de la liste pour le charger et le modifier.",
        "Intro en Término → pasa a Lectura (o registra si ambos están completos). Intro en Lectura → registra y continúa con la siguiente entrada. Haz clic en una palabra de la lista para cargarla y editarla."
    ),
    e!(
        "タグを外す",
        "Remove tag",
        "移除标签",
        "移除標籤",
        "Retirer la balise",
        "Quitar etiqueta"
    ),
    e!(
        "カーソル位置のタグ、または選択範囲内のタグを外します",
        "Remove the tag at the cursor or the tags in the selection.",
        "移除光标位置的标签或选中范围内的标签。",
        "移除游標位置的標籤或選取範圍內的標籤。",
        "Retire la balise au curseur ou les balises de la sélection.",
        "Quita la etiqueta del cursor o las etiquetas de la selección."
    ),
    e!(
        "カーソル位置または選択範囲に外せるタグがありません。",
        "No removable tag at the cursor or in the selection.",
        "光标位置或选中范围内没有可移除的标签。",
        "游標位置或選取範圍內沒有可移除的標籤。",
        "Aucune balise retirable au curseur ou dans la sélection.",
        "No hay ninguna etiqueta que se pueda quitar en el cursor o en la selección."
    ),
    e!(
        "区間タグは中にカーソルを置いて同じタグを押すと解除、別のタグを押すと置き換え、「タグを外す」でカーソル位置または選択範囲のタグをまとめて削除できます。",
        "With the cursor inside a scoped tag, press the same tag to remove it or another tag to replace it. \"Remove tag\" removes the tag at the cursor or all tags in the selection.",
        "将光标放在区间标签内，按相同标签可解除，按其他标签可替换；按「移除标签」可移除光标位置或选中范围内的标签。",
        "將游標放在區間標籤內，按相同標籤可解除，按其他標籤可替換；按「移除標籤」可移除游標位置或選取範圍內的標籤。",
        "Avec le curseur dans une balise de portée, appuyez sur la même balise pour la retirer ou sur une autre pour la remplacer ; « Retirer la balise » retire celle au curseur ou toutes celles de la sélection.",
        "Con el cursor dentro de una etiqueta de rango, pulsa la misma etiqueta para quitarla u otra para reemplazarla; «Quitar etiqueta» quita la del cursor o todas las de la selección."
    ),
    e!(
        "認証トークン:",
        "Auth token:",
        "认证令牌：",
        "認證權杖：",
        "Jeton d'authentification :",
        "Token de autenticación:"
    ),
    e!(
        "コピー",
        "Copy",
        "复制",
        "複製",
        "Copier",
        "Copiar"
    ),
    e!(
        "認証トークンをコピーしました。",
        "Copied the authentication token.",
        "已复制认证令牌。",
        "已複製認證權杖。",
        "Jeton d'authentification copié.",
        "Token de autenticación copiado."
    ),
    e!(
        "すべてのリクエストに認証トークン（Authorization: Bearer または X-Irodori-Token）が必要です。Host は 127.0.0.1 / localhost / ::1 のみ、Origin はローカルのみ許可されます。トークンは起動ごとに変わります。",
        "Every request requires the authentication token (Authorization: Bearer or X-Irodori-Token). Host must be 127.0.0.1, localhost, or ::1, and Origin must be local. The token changes on every server start.",
        "所有请求都需要认证令牌（Authorization: Bearer 或 X-Irodori-Token）。Host 仅允许 127.0.0.1、localhost、::1，Origin 仅允许本地来源。令牌每次启动都会变化。",
        "所有請求都需要認證權杖（Authorization: Bearer 或 X-Irodori-Token）。Host 僅允許 127.0.0.1、localhost、::1，Origin 僅允許本地來源。權杖每次啟動都會變更。",
        "Chaque requête exige le jeton d'authentification (Authorization: Bearer ou X-Irodori-Token). L'en-tête Host doit être 127.0.0.1, localhost ou ::1, et l'Origin doit être local. Le jeton change à chaque démarrage du serveur.",
        "Todas las solicitudes requieren el token de autenticación (Authorization: Bearer o X-Irodori-Token). Host debe ser 127.0.0.1, localhost o ::1, y Origin debe ser local. El token cambia en cada inicio del servidor."
    ),
    e!(
        "話者ソース:",
        "Speaker source:",
        "说话人来源：",
        "說話者來源：",
        "Source de voix :",
        "Fuente de voz:"
    ),
    e!(
        "登録済み話者",
        "Registered voice",
        "已注册说话人",
        "已註冊說話者",
        "Voix enregistrée",
        "Voz registrada"
    ),
    e!(
        "話者なし（自動）",
        "None (auto)",
        "无说话人（自动）",
        "無說話者（自動）",
        "Aucune (auto)",
        "Ninguna (auto)"
    ),
    e!(
        "声の説明から作成",
        "Voice caption",
        "从声音描述生成",
        "從聲音描述產生",
        "Description de voix",
        "Descripción de voz"
    ),
    e!(
        "モデル:",
        "Model:",
        "模型：",
        "模型：",
        "Modèle :",
        "Modelo:"
    ),
    e!(
        "候補数:",
        "Candidates:",
        "候选数：",
        "候選數：",
        "Candidats :",
        "Candidatos:"
    ),
    e!(
        "末尾無音トリム（trim_tail）",
        "Tail trimming (trim_tail)",
        "尾部静音裁剪（trim_tail）",
        "尾部靜音裁剪（trim_tail）",
        "Rognage de fin (trim_tail)",
        "Recorte final (trim_tail)"
    ),
    e!(
        "末尾のフラット区間をトリムする",
        "Trim trailing flat region",
        "裁剪末尾平坦静音区间",
        "裁剪末尾平坦靜音區間",
        "Rogner la zone plate finale",
        "Recortar la zona plana final"
    ),
    e!(
        "事前エンコード済み音声（.gguf）は試聴再生できません。",
        "Pre-encoded voice files (.gguf) cannot be previewed directly.",
        "预编码语音文件（.gguf）无法直接试听。",
        "預編碼語音檔案（.gguf）無法直接試聽。",
        "Les fichiers de voix pré-encodés (.gguf) ne peuvent pas être écoutés directement.",
        "Los archivos de voz pre-codificados (.gguf) no se pueden reproducir directamente."
    ),
    e!(
        "手元の音声・動画からクローン登録（1〜120秒・複数可）",
        "Clone from local audio/video (1–120 s, multiple allowed)",
        "从本地音频/视频克隆注册（1〜120 秒，支持多选）",
        "從本機音訊/影片克隆註冊（1〜120 秒，支援多選）",
        "Cloner depuis audio/vidéo local (1–120 s, multiple)",
        "Clonar desde audio/vídeo local (1–120 s, varios)"
    ),
    e!(
        "複数ファイル結合（{} 件）",
        "Multiple files combined ({})",
        "合并多个文件（{} 个）",
        "合併多個檔案（{} 個）",
        "Plusieurs fichiers combinés ({})",
        "Varios archivos combinados ({})"
    ),
    e!(
        "参照ラウドネス:",
        "Reference loudness:",
        "参考响度：",
        "參考響度：",
        "Sonie de référence :",
        "Sonoridad de referencia:"
    ),
    e!(
        "元の音量を維持",
        "Keep original loudness",
        "保留原始音量",
        "保留原始音量",
        "Conserver le volume d'origine",
        "Mantener volumen original"
    ),
    e!(
        "カスタム LUFS",
        "Custom LUFS",
        "自定义 LUFS",
        "自訂 LUFS",
        "LUFS personnalisé",
        "LUFS personalizado"
    ),
    e!(
        "標準 (-16 LUFS)",
        "Standard (-16 LUFS)",
        "标准 (-16 LUFS)",
        "標準 (-16 LUFS)",
        "Standard (-16 LUFS)",
        "Estándar (-16 LUFS)"
    ),
    e!(
        "Speaker Inversion 埋め込み（.speaker.safetensors）から登録",
        "Register from Speaker Inversion embedding (.speaker.safetensors)",
        "从 Speaker Inversion 嵌入（.speaker.safetensors）注册",
        "從 Speaker Inversion 嵌入（.speaker.safetensors）註冊",
        "Enregistrer depuis un embedding Speaker Inversion (.speaker.safetensors)",
        "Registrar desde un embedding Speaker Inversion (.speaker.safetensors)"
    ),
    e!(
        "埋め込みファイル:",
        "Embedding file:",
        "嵌入文件：",
        "嵌入檔案：",
        "Fichier d'embedding :",
        "Archivo de embedding:"
    ),
    e!(
        "選択中のモデルを使って CPU 上で .gguf 音声ファイルへ変換して登録します（モデル取得済みが必要）。",
        "Converts to a .gguf voice file on CPU using the selected model (model must be downloaded).",
        "使用所选模型在 CPU 上转换为 .gguf 语音文件并注册（需先下载模型）。",
        "使用所選模型在 CPU 上轉換為 .gguf 語音檔案並註冊（需先下載模型）。",
        "Convertit en fichier de voix .gguf sur CPU avec le modèle sélectionné (modèle téléchargé requis).",
        "Convierte a un archivo de voz .gguf en CPU con el modelo seleccionado (requiere modelo descargado)."
    ),
    e!(
        "埋め込みから登録",
        "Register from embedding",
        "从嵌入注册",
        "從嵌入註冊",
        "Enregistrer depuis l'embedding",
        "Registrar desde embedding"
    ),
    e!(
        "話者を登録中…",
        "Registering voice…",
        "正在注册说话人…",
        "正在註冊說話者…",
        "Enregistrement de la voix…",
        "Registrando voz…"
    ),
    e!(
        "長文分割チャンク間の無音",
        "Pause between long-text chunks",
        "长文本分段间的静音",
        "長文本分段間的靜音",
        "Pause entre segments longs",
        "Pausa entre fragmentos largos"
    ),
    e!(
        "長文分割時にチャンク間へ挿入する無音秒数（0.0 秒で直結、0.3 秒で公式既定と同じ間合い）。",
        "Silence inserted between chunks when splitting long text (0.0 s direct join, 0.3 s official default).",
        "长文本分割时在分段之间插入的静音秒数（0.0 秒直接拼接，0.3 秒与官方默认一致）。",
        "長文本分割時在分段之間插入的靜音秒數（0.0 秒直接拼接，0.3 秒與官方預設一致）。",
        "Silence inséré entre les segments lors du découpage de texte long (0,0 s jointure directe, 0,3 s officiel).",
        "Silencio insertado entre fragmentos al dividir texto largo (0,0 s unión directa, 0,3 s oficial)."
    ),
    e!(
        "0.30 s (公式)",
        "0.30 s (official)",
        "0.30 s (官方)",
        "0.30 s (官方)",
        "0,30 s (officiel)",
        "0,30 s (oficial)"
    ),
    e!(
        "ローカル .gguf…",
        "Local .gguf…",
        "本地 .gguf…",
        "本機 .gguf…",
        ".gguf local…",
        ".gguf local…"
    ),
    e!(
        "上限秒数 max_seconds",
        "Max duration max_seconds",
        "最大秒数 max_seconds",
        "最大秒數 max_seconds",
        "Durée max max_seconds",
        "Duración máx max_seconds"
    ),
    e!(
        "長文を自動分割する（split_long_text）",
        "Split long text automatically (split_long_text)",
        "自动分割长文本（split_long_text）",
        "自動分割長文本（split_long_text）",
        "Découper automatiquement les textes longs (split_long_text)",
        "Dividir texto largo automáticamente (split_long_text)"
    ),
    e!(
        "参照音声の上限秒数 max_ref_seconds（0以下で無制限）",
        "Max reference seconds max_ref_seconds (<= 0 unlimited)",
        "参考音频最大秒数 max_ref_seconds（<= 0 不限制）",
        "參考音訊最大秒數 max_ref_seconds（<= 0 不限制）",
        "Durée max de référence max_ref_seconds (<= 0 illimité)",
        "Segundos máx de referencia max_ref_seconds (<= 0 sin límite)"
    ),
    e!(
        "トークン上限（上級者向け）",
        "Token limits (advanced)",
        "Token 上限（高级）",
        "Token 上限（進階）",
        "Limites de tokens (avancé)",
        "Límites de tokens (avanzado)"
    ),
    e!(
        "参照上限秒数（0以下で無制限）",
        "Max reference seconds (<= 0 unlimited)",
        "参考上限秒数（<= 0 不限制）",
        "參考上限秒數（<= 0 不限制）",
        "Durée max de référence (<= 0 illimité)",
        "Segundos máx de referencia (<= 0 sin límite)"
    ),
    e!(
        "{} 件のファイルを追加しました。",
        "Added {} file(s).",
        "已添加 {} 个文件。",
        "已新增 {} 個檔案。",
        "{} fichier(s) ajouté(s).",
        "Se añadió/añadieron {} archivo(s)."
    ),
    e!(
        "別の音声で置き換え（複数可）",
        "Replace audio (multiple allowed)",
        "替换为其他音频（可多选）",
        "替換為其他音訊（可多選）",
        "Remplacer l'audio (multiple autorisé)",
        "Reemplazar audio (múltiple permitido)"
    ),
    e!(
        "＋ ファイルを追加…",
        "+ Add files…",
        "＋ 添加文件…",
        "＋ 新增檔案…",
        "+ Ajouter des fichiers…",
        "+ Añadir archivos…"
    ),
    e!(
        "すべてクリア",
        "Clear all",
        "全部清空",
        "全部清除",
        "Tout effacer",
        "Borrar todo"
    ),
    e!(
        "音声・動画ファイルまたは .gguf を複数選択・ドラッグ＆ドロップできます（合計 15〜60 秒推奨）。",
        "Select or drag & drop multiple audio/video or .gguf files (15–60 s total recommended).",
        "可多选或拖放多个音频/视频或 .gguf 文件（建议总计 15〜60 秒）。",
        "可多選或拖放多個音訊/影片或 .gguf 檔案（建議總計 15〜60 秒）。",
        "Sélectionnez ou glissez-déposez plusieurs fichiers audio/vidéo ou .gguf (15–60 s recommandés au total).",
        "Selecciona o arrastra y suelta varios archivos de audio/vídeo o .gguf (se recomiendan 15–60 s en total)."
    ),
    e!(
        "パスを直接入力するか、上のボタン／ドラッグ＆ドロップで複数追加",
        "Type a path directly, or add multiple files above / via drag & drop",
        "直接输入路径，或通过上方按钮/拖放添加多个文件",
        "直接輸入路徑，或透過上方按鈕/拖放新增多個檔案",
        "Saisissez un chemin ou ajoutez plusieurs fichiers ci-dessus / par glisser-déposer",
        "Escribe una ruta o añade varios archivos arriba / arrastrando y soltando"
    ),
    e!(
        "追加",
        "Add",
        "添加",
        "新增",
        "Ajouter",
        "Añadir"
    ),
    e!(
        "選択中: {} 件（WAV合計 {} 秒・推奨 15〜60 秒）",
        "Selected: {} file(s) (WAV total {} s; 15–60 s recommended)",
        "已选：{} 个（WAV 总计 {} 秒・建议 15〜60 秒）",
        "已選：{} 個（WAV 總計 {} 秒・建議 15〜60 秒）",
        "Sélectionnés : {} fichier(s) (total WAV {} s ; 15–60 s recommandés)",
        "Seleccionados: {} archivo(s) (total WAV {} s; 15–60 s recomendados)"
    ),
    e!(
        "選択中: {} 件",
        "Selected: {} file(s)",
        "已选：{} 个",
        "已選：{} 個",
        "Sélectionnés : {} fichier(s)",
        "Seleccionados: {} archivo(s)"
    ),
    e!(
        "手元の音声・動画からクローン登録（複数可）",
        "Clone from local audio/video (multiple allowed)",
        "从本地音频/视频克隆注册（可多选）",
        "從本機音訊/影片複製註冊（可多選）",
        "Cloner depuis un audio/vidéo local (multiple autorisé)",
        "Clonar desde audio/vídeo local (múltiple permitido)"
    ),
    e!(
        "音声・動画ファイルまたは .gguf を複数選択・ドラッグ＆ドロップできます（時間上限なし）。",
        "Select or drag & drop multiple audio/video or .gguf files (no duration limit).",
        "可多选或拖放多个音频/视频或 .gguf 文件（无时长上限）。",
        "可多選或拖放多個音訊/影片或 .gguf 檔案（無時長上限）。",
        "Sélectionnez ou glissez-déposez plusieurs fichiers audio/vidéo ou .gguf (sans limite de durée).",
        "Selecciona o arrastra y suelta varios archivos de audio/vídeo o .gguf (sin límite de duración)."
    ),
    e!(
        "選択中: {} 件（WAV合計 {} 秒）",
        "Selected: {} file(s) (WAV total {} s)",
        "已选：{} 个（WAV 总计 {} 秒）",
        "已選：{} 個（WAV 總計 {} 秒）",
        "Sélectionnés : {} fichier(s) (total WAV {} s)",
        "Seleccionados: {} archivo(s) (total WAV {} s)"
    ),
    e!(
        "学習",
        "Train",
        "训练",
        "訓練",
        "Entraînement",
        "Entrenar"
    ),
    e!(
        "Speaker Inversion 学習（.speaker.safetensors 生成）",
        "Speaker Inversion training (generate .speaker.safetensors)",
        "Speaker Inversion 训练（生成 .speaker.safetensors）",
        "Speaker Inversion 訓練（產生 .speaker.safetensors）",
        "Entraînement Speaker Inversion (génère .speaker.safetensors)",
        "Entrenamiento Speaker Inversion (genera .speaker.safetensors)"
    ),
    e!(
        "同一話者の音声・動画（数分〜数十分推奨）から BGM 除去 → 発話分割 → 日本語文字起こし → Speaker Inversion 学習までをローカル完結で実行します。ベースモデルの表現力を壊さず、作成したファイルはそのまま話者として使えます。",
        "Runs BGM removal → VAD slicing → Japanese transcription → Speaker Inversion training locally from several minutes of same-speaker audio/video. Preserves base-model expressiveness; the output file can be registered directly as a voice.",
        "从同一说话人的音视频（建议数分钟至数十分钟）在本地完整执行 BGM 去除 → 语音切分 → 日语转写 → Speaker Inversion 训练。不破坏底模表现力，生成的 .speaker.safetensors 可直接作为说话人使用。",
        "從同一說話者的音影片（建議數分鐘至數十分鐘）於本機完整執行 BGM 去除 → 語音切分 → 日語轉寫 → Speaker Inversion 訓練。不破壞底模表現力，產生的 .speaker.safetensors 可直接作為說話者使用。",
        "Exécute localement suppression BGM → découpage VAD → transcription japonaise → entraînement Speaker Inversion à partir de plusieurs minutes du même locuteur. Préserve l'expressivité du modèle de base.",
        "Ejecuta localmente eliminación de BGM → recorte VAD → transcripción japonesa → entrenamiento Speaker Inversion desde varios minutos del mismo locutor. Preserva la expresividad del modelo base."
    ),
    e!(
        "1. 学習素材（音声・動画）→ データセット自動作成",
        "1. Source audio/video → Auto-build dataset",
        "1. 训练素材（音频/视频）→ 自动构建数据集",
        "1. 訓練素材（音訊/影片）→ 自動建立資料集",
        "1. Sources audio/vidéo → Création auto du jeu de données",
        "1. Audio/vídeo de origen → Crear dataset automáticamente"
    ),
    e!(
        "既存データセットを開く…",
        "Open existing dataset…",
        "打开已有数据集…",
        "開啟既有資料集…",
        "Ouvrir un jeu de données…",
        "Abrir dataset existente…"
    ),
    e!(
        "残ノイズ・残響除去（RE-USE）",
        "Remove residual noise/reverb (RE-USE)",
        "去除残留噪声/混响（RE-USE）",
        "去除殘留雜訊/殘響（RE-USE）",
        "Supprimer bruit/réverbération résiduels (RE-USE)",
        "Eliminar ruido/reverberación residuales (RE-USE)"
    ),
    e!(
        "VAD（発話分割）詳細設定",
        "VAD slicing options",
        "VAD（语音切分）高级设置",
        "VAD（語音切分）進階設定",
        "Options avancées VAD",
        "Opciones avanzadas de VAD"
    ),
    e!(
        "最小発話 ms:",
        "Min speech (ms):",
        "最短语音 (ms)：",
        "最短語音 (ms)：",
        "Parole min (ms) :",
        "Voz mín (ms):"
    ),
    e!(
        "最大発話 秒:",
        "Max speech (s):",
        "最长语音 (秒)：",
        "最長語音 (秒)：",
        "Parole max (s) :",
        "Voz máx (s):"
    ),
    e!(
        "無音区切り ms:",
        "Min silence (ms):",
        "静音分隔 (ms)：",
        "靜音分隔 (ms)：",
        "Silence min (ms) :",
        "Silencio mín (ms):"
    ),
    e!(
        "前後の余白 ms:",
        "Speech padding (ms):",
        "前后留白 (ms)：",
        "前後留白 (ms)：",
        "Marge parole (ms) :",
        "Margen voz (ms):"
    ),
    e!(
        "データセットを自動作成（分離 → 分割 → 文字起こし）",
        "Auto-build dataset (isolate → slice → transcribe)",
        "自动构建数据集（分离 → 切分 → 转写）",
        "自動建立資料集（分離 → 切分 → 轉寫）",
        "Créer le jeu (isolation → découpe → transcription)",
        "Crear dataset (aislar → recortar → transcribir)"
    ),
    e!(
        "2. クリップ＆文字起こし確認・編集",
        "2. Review & edit clips and transcripts",
        "2. 检查并编辑片段与转写文本",
        "2. 檢查並編輯片段與轉寫文字",
        "2. Vérifier et éditer clips et transcriptions",
        "2. Revisar y editar clips y transcripciones"
    ),
    e!(
        "まだデータセットがありません。上の「データセットを自動作成」または「既存データセットを開く…」から読み込んでください。",
        "No dataset loaded yet. Build one above or open an existing dataset.json.",
        "尚未加载数据集。请在上方自动构建或打开已有的 dataset.json。",
        "尚未載入資料集。請在上方自動建立或開啟既有的 dataset.json。",
        "Aucun jeu chargé. Créez-en un ci-dessus ou ouvrez un dataset.json existant.",
        "Aún no hay dataset. Crea uno arriba o abre un dataset.json existente."
    ),
    e!(
        "クリップ数: {} 件（有効 {} 件 / 合計 {} 秒）",
        "Clips: {} ({} enabled / {} s total)",
        "片段数：{}（启用 {} / 共 {} 秒）",
        "片段數：{}（啟用 {} / 共 {} 秒）",
        "Clips : {} ({} actifs / {} s au total)",
        "Clips: {} ({} activos / {} s total)"
    ),
    e!(
        "データセット保存",
        "Save dataset",
        "保存数据集",
        "儲存資料集",
        "Enregistrer le jeu",
        "Guardar dataset"
    ),
    e!(
        "全選択",
        "Select all",
        "全选",
        "全選",
        "Tout sélectionner",
        "Seleccionar todo"
    ),
    e!(
        "全解除",
        "Clear selection",
        "取消全选",
        "取消全選",
        "Tout désélectionner",
        "Deseleccionar todo"
    ),
    e!(
        "文字起こしが空または誤っている箇所はここで修正すると学習精度が上がります（合計 1〜2 分以上推奨）。",
        "Fix empty or inaccurate transcripts here to improve training quality (1–2+ min total recommended).",
        "在此修正空白或有误的转写文本可提高训练精度（建议总计 1〜2 分钟以上）。",
        "在此修正空白或有誤的轉寫文字可提高訓練精度（建議總計 1〜2 分鐘以上）。",
        "Corrigez ici les transcriptions vides ou erronées pour améliorer la qualité (1 à 2+ min recommandées).",
        "Corrige aquí las transcripciones vacías o erróneas para mejorar la calidad (1–2+ min recomendados)."
    ),
    e!(
        "3. Speaker Inversion 学習（.speaker.safetensors 生成）",
        "3. Speaker Inversion training (export .speaker.safetensors)",
        "3. Speaker Inversion 训练（输出 .speaker.safetensors）",
        "3. Speaker Inversion 訓練（輸出 .speaker.safetensors）",
        "3. Entraînement Speaker Inversion (.speaker.safetensors)",
        "3. Entrenamiento Speaker Inversion (.speaker.safetensors)"
    ),
    e!(
        "トークン数:",
        "Tokens:",
        "Token 数：",
        "Token 數：",
        "Jetons :",
        "Tokens:"
    ),
    e!(
        "学習ステップ数:",
        "Training steps:",
        "训练步数：",
        "訓練步數：",
        "Étapes d'entraînement :",
        "Pasos de entrenamiento:"
    ),
    e!(
        "学習率 (lr):",
        "Learning rate (lr):",
        "学习率 (lr)：",
        "學習率 (lr)：",
        "Taux d'apprentissage (lr) :",
        "Tasa de aprendizaje (lr):"
    ),
    e!(
        "バッチサイズ:",
        "Batch size:",
        "批大小：",
        "批次大小：",
        "Taille de lot :",
        "Tamaño de lote:"
    ),
    e!(
        "シード:",
        "Seed:",
        "随机种子：",
        "隨機種子：",
        "Graine :",
        "Semilla:"
    ),
    e!(
        "継続学習用の初期 .speaker.safetensors（任意）:",
        "Initial .speaker.safetensors to resume from (optional):",
        "用于继续训练的初始 .speaker.safetensors（可选）：",
        "用於繼續訓練的初始 .speaker.safetensors（可選）：",
        ".speaker.safetensors initial pour reprendre (optionnel) :",
        ".speaker.safetensors inicial para continuar (opcional):"
    ),
    e!(
        "学習完了後に自動で話者登録する",
        "Auto-register as a voice when finished",
        "训练完成后自动注册为说话人",
        "訓練完成後自動註冊為說話者",
        "Enregistrer automatiquement comme voix à la fin",
        "Registrar automáticamente como voz al finalizar"
    ),
    e!(
        "学習を開始する",
        "Start training",
        "开始训练",
        "開始訓練",
        "Démarrer l'entraînement",
        "Iniciar entrenamiento"
    ),
    e!(
        "データセット作成中…",
        "Building dataset…",
        "正在构建数据集…",
        "正在建立資料集…",
        "Création du jeu de données…",
        "Creando dataset…"
    ),
    e!(
        "Speaker Inversion 学習中…",
        "Training Speaker Inversion…",
        "正在训练 Speaker Inversion…",
        "正在訓練 Speaker Inversion…",
        "Entraînement Speaker Inversion en cours…",
        "Entrenando Speaker Inversion…"
    ),
    e!(
        "学習結果:",
        "Output:",
        "训练结果：",
        "訓練結果：",
        "Résultat :",
        "Resultado:"
    ),
    e!(
        "実行機器: {} / Step {}/{} / Loss: {} / Avg: {} / {} it/s",
        "Device: {} / Step {}/{} / Loss: {} / Avg: {} / {} it/s",
        "设备：{} / Step {}/{} / Loss：{} / Avg：{} / {} it/s",
        "裝置：{} / Step {}/{} / Loss：{} / Avg：{} / {} it/s",
        "Appareil : {} / Étape {}/{} / Loss : {} / Moy : {} / {} it/s",
        "Dispositivo: {} / Paso {}/{} / Loss: {} / Prom: {} / {} it/s"
    ),
    e!(
        "データセットを保存しました: {}",
        "Dataset saved: {}",
        "已保存数据集：{}",
        "已儲存資料集：{}",
        "Jeu enregistré : {}",
        "Dataset guardado: {}"
    ),
    e!(
        "データセットを読み込みました: {}（{} 件）",
        "Loaded dataset: {} ({} clips)",
        "已加载数据集：{}（{} 个片段）",
        "已載入資料集：{}（{} 個片段）",
        "Jeu chargé : {} ({} clips)",
        "Dataset cargado: {} ({} clips)"
    ),
    e!(
        "フォルダを開く",
        "Open folder",
        "打开文件夹",
        "開啟資料夾",
        "Ouvrir le dossier",
        "Abrir carpeta"
    ),
    e!(
        "例: 話者A",
        "e.g. Speaker A",
        "例：说话人 A",
        "例：說話者 A",
        "ex. Voix A",
        "ej. Locutor A"
    ),
    e!(
        "audio/video ファイルを複数選択またはドラッグ＆ドロップできます。",
        "Select or drag & drop multiple audio/video files.",
        "可多选或拖放多个音频/视频文件。",
        "可多選或拖放多個音訊/影片檔案。",
        "Sélectionnez ou glissez-déposez plusieurs fichiers audio/vidéo.",
        "Selecciona o arrastra y suelta varios archivos de audio/vídeo."
    ),
    e!(
        "LoRA学習",
        "LoRA training",
        "LoRA 训练",
        "LoRA 訓練",
        "Entraînement LoRA",
        "Entrenamiento LoRA"
    ),
    e!(
        "LoRA 学習（マージ済み GGUF 出力）",
        "LoRA training (merged GGUF output)",
        "LoRA 训练（输出合并 GGUF）",
        "LoRA 訓練（輸出合併 GGUF）",
        "Entraînement LoRA (sortie GGUF fusionné)",
        "Entrenamiento LoRA (salida GGUF fusionada)"
    ),
    e!(
        "同一話者のデータセットで DiT の LoRA アダプタと Duration Predictor を学習し、ベース GGUF にマージしたモデル（models/lora/）と PEFT 形式アダプタを出力します。",
        "Trains a LoRA adapter on the DiT and the Duration Predictor on a single-speaker dataset, then exports a merged GGUF model (models/lora/) and a PEFT-format adapter.",
        "在同一说话人的数据集上训练 DiT 的 LoRA 适配器与 Duration Predictor，并输出合并到基础 GGUF 的模型（models/lora/）和 PEFT 格式适配器。",
        "在同一說話人的資料集上訓練 DiT 的 LoRA 適配器與 Duration Predictor，並輸出合併至基礎 GGUF 的模型（models/lora/）與 PEFT 格式適配器。",
        "Entraîne un adaptateur LoRA du DiT et le Duration Predictor sur un jeu de données d'un seul locuteur, puis exporte un modèle GGUF fusionné (models/lora/) et un adaptateur au format PEFT.",
        "Entrena un adaptador LoRA del DiT y el Duration Predictor con un dataset de un solo locutor y exporta un modelo GGUF fusionado (models/lora/) y un adaptador en formato PEFT."
    ),
    e!(
        "データセット:",
        "Dataset:",
        "数据集：",
        "資料集：",
        "Jeu de données :",
        "Dataset:"
    ),
    e!(
        "未選択（学習タブで作成した dataset.json を選択）",
        "Not selected (choose a dataset.json created in the Train tab)",
        "未选择（请选择在训练标签页创建的 dataset.json）",
        "未選擇（請選擇在訓練分頁建立的 dataset.json）",
        "Non sélectionné (choisissez un dataset.json créé dans l'onglet Entraînement)",
        "No seleccionado (elija un dataset.json creado en la pestaña Entrenar)"
    ),
    e!(
        "ベースモデル:",
        "Base model:",
        "基础模型：",
        "基礎模型：",
        "Modèle de base :",
        "Modelo base:"
    ),
    e!(
        "出力名:",
        "Output name:",
        "输出名称：",
        "輸出名稱：",
        "Nom de sortie :",
        "Nombre de salida:"
    ),
    e!(
        "空ならデータセット名",
        "Empty = dataset name",
        "留空则使用数据集名",
        "留空則使用資料集名稱",
        "Vide = nom du jeu de données",
        "Vacío = nombre del dataset"
    ),
    e!(
        "LoRA プリセット:",
        "LoRA preset:",
        "LoRA 预设：",
        "LoRA 預設：",
        "Préréglage LoRA :",
        "Preajuste LoRA:"
    ),
    e!(
        "学習ハイパーパラメータ",
        "Training hyperparameters",
        "训练超参数",
        "訓練超參數",
        "Hyperparamètres d'entraînement",
        "Hiperparámetros de entrenamiento"
    ),
    e!(
        "r (rank):",
        "r (rank):",
        "r (rank)：",
        "r (rank)：",
        "r (rang) :",
        "r (rango):"
    ),
    e!(
        "alpha:",
        "alpha:",
        "alpha：",
        "alpha：",
        "alpha :",
        "alpha:"
    ),
    e!(
        "勾配累積:",
        "Gradient accumulation:",
        "梯度累积：",
        "梯度累積：",
        "Accumulation de gradient :",
        "Acumulación de gradiente:"
    ),
    e!(
        "Warmup ステップ:",
        "Warmup steps:",
        "Warmup 步数：",
        "Warmup 步數：",
        "Étapes de warmup :",
        "Pasos de warmup:"
    ),
    e!(
        "Stable ステップ:",
        "Stable steps:",
        "Stable 步数：",
        "Stable 步數：",
        "Étapes stables :",
        "Pasos estables:"
    ),
    e!(
        "最小 LR 倍率:",
        "Min LR scale:",
        "最小 LR 倍率：",
        "最小 LR 倍率：",
        "Échelle LR min :",
        "Escala LR mínima:"
    ),
    e!(
        "検証比率:",
        "Validation ratio:",
        "验证比例：",
        "驗證比例：",
        "Ratio de validation :",
        "Proporción de validación:"
    ),
    e!(
        "検証間隔 (ステップ):",
        "Validation interval (steps):",
        "验证间隔（步）：",
        "驗證間隔（步）：",
        "Intervalle de validation (étapes) :",
        "Intervalo de validación (pasos):"
    ),
    e!(
        "Duration Predictor も同時に全学習する",
        "Also fully train the Duration Predictor",
        "同时全量训练 Duration Predictor",
        "同時全量訓練 Duration Predictor",
        "Entraîner aussi entièrement le Duration Predictor",
        "Entrenar también por completo el Duration Predictor"
    ),
    e!(
        "LoRA 学習を開始",
        "Start LoRA training",
        "开始 LoRA 训练",
        "開始 LoRA 訓練",
        "Démarrer l'entraînement LoRA",
        "Iniciar entrenamiento LoRA"
    ),
    e!(
        "LoRA 学習中…",
        "LoRA training…",
        "正在训练 LoRA…",
        "正在訓練 LoRA…",
        "Entraînement LoRA en cours…",
        "Entrenando LoRA…"
    ),
    e!(
        "models/lora を開く",
        "Open models/lora",
        "打开 models/lora",
        "開啟 models/lora",
        "Ouvrir models/lora",
        "Abrir models/lora"
    ),
    e!(
        "マージ済み GGUF:",
        "Merged GGUF:",
        "合并后的 GGUF：",
        "合併後的 GGUF：",
        "GGUF fusionné :",
        "GGUF fusionado:"
    ),
    e!(
        "LoRA: {}",
        "LoRA: {}",
        "LoRA：{}",
        "LoRA：{}",
        "LoRA : {}",
        "LoRA: {}"
    ),
    e!(
        "Voice caption（任意・1行1候補）",
        "Voice caption (optional, one candidate per line)",
        "语音描述（可选，每行一个候选）",
        "語音描述（選填，每行一個候選）",
        "Légende de voix (facultatif, un candidat par ligne)",
        "Leyenda de voz (opcional, un candidato por línea)"
    ),
    e!(
        "Style caption（任意・1行1候補）",
        "Style caption (optional, one candidate per line)",
        "风格描述（可选，每行一个候选）",
        "風格描述（選填，每行一個候選）",
        "Légende de style (facultatif, un candidat par ligne)",
        "Leyenda de estilo (opcional, un candidato por línea)"
    ),
];
