import { computed, ref } from 'vue'

export type Lang = 'en' | 'fr' | 'zh'
export const LANGS: { code: Lang; label: string }[] = [
  { code: 'en', label: 'English' },
  { code: 'fr', label: 'Français' },
  { code: 'zh', label: '中文' },
]

const messages = {
  en: {
    signIn: 'Sign in', register: 'Create account', email: 'Email', password: 'Password',
    noAccount: 'No account yet?', haveAccount: 'Already have an account?',
    signInTitle: 'Sign in to Atlas',
    signInLead: 'Ask questions in any language and get answers cited to the page of the source document.',
    assistant: 'Assistant', newChat: 'New chat', library: 'Documents', settings: 'Settings',
    signOut: 'Sign out', collapse: 'Collapse panel', expand: 'Expand panel',
    askPlaceholder: 'Ask about your documents…', send: 'Send', stop: 'Stop',
    attach: 'Upload a document', answerIn: 'Answer in', sameAsQuestion: 'Same language as the question',
    emptyTitle: 'What do you want to find out?',
    emptyLead: 'Atlas searches every document in this knowledge base, in English, French and Chinese, and cites the exact page.',
    showSteps: (n: number) => `Show ${n} steps`, hideSteps: 'Hide steps',
    stepLanguage: (l: string) => `Detected the question language: ${l}`,
    stepTranslate: (s: string) => `Translated the question for keyword search: ${s}`,
    stepRetrieve: (n: number, ms: number) => `Found ${n} relevant passages in ${ms} ms`,
    stepAnswer: 'Wrote the answer from the cited passages only',
    sources: 'Sources', page: 'page', refused: 'Not enough evidence',
    workspace: 'Knowledge base', newWorkspace: 'New knowledge base', workspaceName: 'Name',
    create: 'Create', cancel: 'Cancel',
    documents: 'Documents', upload: 'Upload', uploading: 'Uploading…', retry: 'Retry', delete: 'Delete',
    deleteConfirm: 'Delete this document and its index?',
    status: { pending: 'Queued', processing: 'Indexing', indexed: 'Ready', failed: 'Failed' },
    chunks: (n: number) => `${n} passages`, pages: (n: number) => `${n} pages`,
    noDocs: 'No documents yet. Upload PDF, TXT or Markdown files to start asking questions.',
    evidence: 'Source passage', original: 'Original', translation: 'Translation',
    translate: 'Translate', translating: 'Translating…', close: 'Close', copy: 'Copy', copied: 'Copied',
    pickCitation: 'Select a citation in an answer to read the source passage here.',
    errorGeneric: 'Something went wrong. Check that the API is running on port 8000 and try again.',
    interfaceLang: 'Interface language',
    workspaceEmpty: 'This knowledge base has no documents, so every question will be refused. Pick another one at the top or upload files.',
  },
  fr: {
    signIn: 'Se connecter', register: 'Créer un compte', email: 'E-mail', password: 'Mot de passe',
    noAccount: 'Pas encore de compte ?', haveAccount: 'Vous avez déjà un compte ?',
    signInTitle: 'Connexion à Atlas',
    signInLead: 'Posez vos questions dans n’importe quelle langue et obtenez des réponses citées à la page près.',
    assistant: 'Assistant', newChat: 'Nouvelle discussion', library: 'Documents', settings: 'Paramètres',
    signOut: 'Se déconnecter', collapse: 'Réduire le panneau', expand: 'Agrandir le panneau',
    askPlaceholder: 'Posez une question sur vos documents…', send: 'Envoyer', stop: 'Arrêter',
    attach: 'Importer un document', answerIn: 'Répondre en', sameAsQuestion: 'Langue de la question',
    emptyTitle: 'Que voulez-vous savoir ?',
    emptyLead: 'Atlas cherche dans tous les documents de cette base, en anglais, français et chinois, et cite la page exacte.',
    showSteps: (n: number) => `Afficher ${n} étapes`, hideSteps: 'Masquer les étapes',
    stepLanguage: (l: string) => `Langue de la question détectée : ${l}`,
    stepTranslate: (s: string) => `Question traduite pour la recherche par mots-clés : ${s}`,
    stepRetrieve: (n: number, ms: number) => `${n} passages pertinents trouvés en ${ms} ms`,
    stepAnswer: 'Réponse rédigée uniquement à partir des passages cités',
    sources: 'Sources', page: 'page', refused: 'Éléments insuffisants',
    workspace: 'Base de connaissances', newWorkspace: 'Nouvelle base', workspaceName: 'Nom',
    create: 'Créer', cancel: 'Annuler',
    documents: 'Documents', upload: 'Importer', uploading: 'Import…', retry: 'Réessayer', delete: 'Supprimer',
    deleteConfirm: 'Supprimer ce document et son index ?',
    status: { pending: 'En attente', processing: 'Indexation', indexed: 'Prêt', failed: 'Échec' },
    chunks: (n: number) => `${n} passages`, pages: (n: number) => `${n} pages`,
    noDocs: 'Aucun document. Importez des fichiers PDF, TXT ou Markdown pour poser vos questions.',
    evidence: 'Passage source', original: 'Original', translation: 'Traduction',
    translate: 'Traduire', translating: 'Traduction…', close: 'Fermer', copy: 'Copier', copied: 'Copié',
    pickCitation: 'Sélectionnez une citation dans une réponse pour lire le passage source ici.',
    errorGeneric: 'Une erreur est survenue. Vérifiez que l’API tourne sur le port 8000 puis réessayez.',
    interfaceLang: 'Langue de l’interface',
    workspaceEmpty: 'Cette base ne contient aucun document : toutes les questions seront refusées. Choisissez-en une autre en haut ou importez des fichiers.',
  },
  zh: {
    signIn: '登录', register: '注册账号', email: '邮箱', password: '密码',
    noAccount: '还没有账号？', haveAccount: '已有账号？',
    signInTitle: '登录 Atlas',
    signInLead: '用任何语言提问，答案会标出原文出处，精确到页。',
    assistant: '助手', newChat: '新对话', library: '文档', settings: '设置',
    signOut: '退出登录', collapse: '收起面板', expand: '展开面板',
    askPlaceholder: '针对你的文档提问…', send: '发送', stop: '停止',
    attach: '上传文档', answerIn: '回答语言', sameAsQuestion: '与问题相同',
    emptyTitle: '你想了解什么？',
    emptyLead: 'Atlas 会在这个知识库的全部中、英、法文档里查找答案，并标出具体页码。',
    showSteps: (n: number) => `显示 ${n} 个步骤`, hideSteps: '收起步骤',
    stepLanguage: (l: string) => `识别出问题语言：${l}`,
    stepTranslate: (s: string) => `为关键词检索翻译了问题：${s}`,
    stepRetrieve: (n: number, ms: number) => `找到 ${n} 段相关原文，用时 ${ms} 毫秒`,
    stepAnswer: '只根据引用的原文撰写回答',
    sources: '来源', page: '第', refused: '证据不足',
    workspace: '知识库', newWorkspace: '新建知识库', workspaceName: '名称',
    create: '创建', cancel: '取消',
    documents: '文档', upload: '上传', uploading: '上传中…', retry: '重试', delete: '删除',
    deleteConfirm: '删除这个文档及其索引？',
    status: { pending: '排队中', processing: '索引中', indexed: '可用', failed: '失败' },
    chunks: (n: number) => `${n} 段`, pages: (n: number) => `${n} 页`,
    noDocs: '还没有文档。上传 PDF、TXT 或 Markdown 文件后就可以提问了。',
    evidence: '原文段落', original: '原文', translation: '译文',
    translate: '翻译', translating: '翻译中…', close: '关闭', copy: '复制', copied: '已复制',
    pickCitation: '点击回答里的引用编号，在这里查看原文段落。',
    errorGeneric: '出错了。请确认 API 正在 8000 端口运行，然后重试。',
    interfaceLang: '界面语言',
    workspaceEmpty: '这个知识库里还没有文档，所以所有问题都会回答“证据不足”。在上方切换到别的知识库，或者上传文件。',
  },
}

function initialLang(): Lang {
  try {
    const saved = localStorage.getItem('atlas.lang')
    if (saved === 'en' || saved === 'fr' || saved === 'zh') return saved
  } catch { /* storage unavailable */ }
  const nav = navigator.language.slice(0, 2)
  return nav === 'fr' || nav === 'zh' ? nav : 'en'
}

export const lang = ref<Lang>(initialLang())
export const t = computed(() => messages[lang.value])

export function setLang(next: Lang) {
  lang.value = next
  document.documentElement.lang = next
  try { localStorage.setItem('atlas.lang', next) } catch { /* ignore */ }
}

/** "page 3" / "p. 3" / "第 3 页" */
export function pageLabel(n: number): string {
  if (lang.value === 'zh') return `第 ${n} 页`
  if (lang.value === 'fr') return `p. ${n}`
  return `p. ${n}`
}

export function languageName(code: string): string {
  const names: Record<Lang, Record<string, string>> = {
    en: { en: 'English', fr: 'French', zh: 'Chinese', und: 'unknown' },
    fr: { en: 'anglais', fr: 'français', zh: 'chinois', und: 'inconnue' },
    zh: { en: '英语', fr: '法语', zh: '中文', und: '未知' },
  }
  return names[lang.value][code] ?? code
}
