import { reactive } from 'vue'
import { api, getToken, setToken, setUnauthorizedHandler } from './api/client'
import type { AnswerResult, Citation, DocumentOut, SearchHit, SearchResult, UserOut, WorkspaceOut } from './api/types'

export interface ChatMessage {
  id: number
  role: 'user' | 'assistant'
  text: string
  streaming?: boolean
  search?: SearchResult
  result?: AnswerResult
  error?: string
}

export type RightPanel = 'evidence' | 'documents' | 'none'

export interface SelectedEvidence {
  citation: Citation
  hit?: SearchHit // full chunk text when the citation came from this answer's retrieval
}

let nextId = 1

export const store = reactive({
  user: null as UserOut | null,
  workspaces: [] as WorkspaceOut[],
  workspaceId: null as string | null,
  documents: [] as DocumentOut[],
  messages: [] as ChatMessage[],
  answerLanguage: null as string | null, // null = same as the question
  rightPanel: 'none' as RightPanel,
  evidence: null as SelectedEvidence | null,
  assistantCollapsed: false,
})

export function isLoggedIn() { return !!getToken() }

export function logout() {
  setToken(null)
  store.user = null
  store.workspaces = []
  store.workspaceId = null
  store.messages = []
  store.documents = []
  store.evidence = null
  store.rightPanel = 'none'
}
setUnauthorizedHandler(() => {
  if (getToken()) {
    logout()
    window.location.assign('/login')
  }
})

export async function login(email: string, password: string) {
  const token = await api.login(email, password)
  setToken(token.access_token)
  store.user = await api.me()
}

export async function loadSession() {
  store.user = await api.me()
  store.workspaces = await api.workspaces()
  const saved = (() => { try { return localStorage.getItem('atlas.workspace') } catch { return null } })()
  const pick = store.workspaces.find((w) => w.id === saved) ?? store.workspaces[0]
  if (pick) await selectWorkspace(pick.id)
}

export async function selectWorkspace(id: string) {
  store.workspaceId = id
  try { localStorage.setItem('atlas.workspace', id) } catch { /* ignore */ }
  store.messages = []
  store.evidence = null
  if (store.rightPanel === 'evidence') store.rightPanel = 'none'
  await refreshDocuments()
}

export async function createWorkspace(name: string) {
  const ws = await api.createWorkspace(name)
  store.workspaces.push(ws)
  await selectWorkspace(ws.id)
}

export async function refreshDocuments() {
  if (!store.workspaceId) return
  store.documents = await api.documents(store.workspaceId)
}

export function newChat() {
  store.messages = []
  store.evidence = null
  if (store.rightPanel === 'evidence') store.rightPanel = 'none'
}

export async function ask(question: string, signal?: AbortSignal) {
  if (!store.workspaceId) return
  store.messages.push({ id: nextId++, role: 'user', text: question })
  store.messages.push({ id: nextId++, role: 'assistant', text: '', streaming: true })
  // Work on the reactive proxy, not the raw object, so streamed tokens render.
  const msg = store.messages[store.messages.length - 1]
  try {
    await api.chatStream(store.workspaceId, question, store.answerLanguage, (e) => {
      if (e.type === 'retrieval') msg.search = e.search
      else if (e.type === 'token') msg.text += e.text
      else if (e.type === 'done') {
        msg.result = e.result
        msg.text = e.result.answer
        msg.search = e.result.search
      } else if (e.type === 'error') msg.error = e.message
    }, signal)
  } catch (err) {
    if ((err as Error).name !== 'AbortError') msg.error = (err as Error).message
  } finally {
    msg.streaming = false
  }
}

export function openCitation(msg: ChatMessage, index: number) {
  const citation = msg.result?.citations.find((c) => c.index === index)
  if (!citation) return
  const hit = msg.search?.hits.find((h) => h.chunk_id === citation.chunk_id)
  store.evidence = { citation, hit }
  store.rightPanel = 'evidence'
}
