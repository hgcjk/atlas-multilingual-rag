import type {
  AnswerResult, ChatEvent, ChunkTranslationOut, DocumentOut, TokenOut, UploadResult,
  UserOut, WorkspaceOut,
} from './types'

const TOKEN_KEY = 'atlas.token'

export class ApiError extends Error {
  constructor(public status: number, message: string) { super(message) }
}

export function getToken(): string | null {
  try { return localStorage.getItem(TOKEN_KEY) } catch { return null }
}
export function setToken(token: string | null) {
  try {
    if (token) localStorage.setItem(TOKEN_KEY, token)
    else localStorage.removeItem(TOKEN_KEY)
  } catch { /* storage unavailable: session-only login */ }
}

let onUnauthorized: () => void = () => {}
export function setUnauthorizedHandler(fn: () => void) { onUnauthorized = fn }

function headers(extra: Record<string, string> = {}): Record<string, string> {
  const token = getToken()
  return token ? { ...extra, Authorization: `Bearer ${token}` } : extra
}

async function failure(res: Response): Promise<ApiError> {
  let detail = res.statusText
  try {
    const body = await res.json()
    if (typeof body.detail === 'string') detail = body.detail
    else if (Array.isArray(body.detail)) detail = body.detail.map((d: { msg: string }) => d.msg).join('; ')
  } catch { /* not JSON */ }
  if (res.status === 401) onUnauthorized()
  return new ApiError(res.status, detail)
}

async function request<T>(method: string, path: string, body?: unknown): Promise<T> {
  const res = await fetch(`/api${path}`, {
    method,
    headers: headers(body === undefined ? {} : { 'Content-Type': 'application/json' }),
    body: body === undefined ? undefined : JSON.stringify(body),
  })
  if (!res.ok) throw await failure(res)
  return (res.status === 204 ? undefined : await res.json()) as T
}

export const api = {
  register: (email: string, password: string, preferred_language: string) =>
    request<UserOut>('POST', '/auth/register', { email, password, preferred_language }),
  login: (email: string, password: string) =>
    request<TokenOut>('POST', '/auth/login', { email, password }),
  me: () => request<UserOut>('GET', '/auth/me'),
  updateMe: (preferred_language: string) =>
    request<UserOut>('PATCH', '/auth/me', { preferred_language }),

  workspaces: () => request<WorkspaceOut[]>('GET', '/workspaces'),
  createWorkspace: (name: string) => request<WorkspaceOut>('POST', '/workspaces', { name }),

  documents: (workspaceId: string) =>
    request<DocumentOut[]>('GET', `/workspaces/${workspaceId}/documents`),
  deleteDocument: (id: string) => request<void>('DELETE', `/documents/${id}`),
  retryDocument: (id: string) => request<DocumentOut>('POST', `/documents/${id}/retry`),
  async upload(workspaceId: string, file: File): Promise<UploadResult> {
    const form = new FormData()
    form.append('file', file)
    const res = await fetch(`/api/workspaces/${workspaceId}/documents`, {
      method: 'POST', headers: headers(), body: form,
    })
    if (!res.ok) throw await failure(res)
    return res.json()
  },

  chat: (workspaceId: string, question: string, answer_language: string | null) =>
    request<AnswerResult>('POST', `/workspaces/${workspaceId}/chat`, { question, answer_language }),
  translation: (chunkId: string, lang: string) =>
    request<ChunkTranslationOut>('GET', `/chunks/${chunkId}/translation?lang=${encodeURIComponent(lang)}`),

  /** POST + read the SSE stream (EventSource cannot POST or send auth headers). */
  async chatStream(
    workspaceId: string, question: string, answer_language: string | null,
    onEvent: (e: ChatEvent) => void, signal?: AbortSignal,
  ): Promise<void> {
    const res = await fetch(`/api/workspaces/${workspaceId}/chat/stream`, {
      method: 'POST',
      headers: headers({ 'Content-Type': 'application/json', Accept: 'text/event-stream' }),
      body: JSON.stringify({ question, answer_language }),
      signal,
    })
    if (!res.ok || !res.body) throw await failure(res)
    const reader = res.body.getReader()
    const decoder = new TextDecoder()
    let buffer = ''
    for (;;) {
      const { value, done } = await reader.read()
      if (done) break
      buffer += decoder.decode(value, { stream: true })
      let sep: number
      while ((sep = buffer.indexOf('\n\n')) !== -1) {
        const block = buffer.slice(0, sep)
        buffer = buffer.slice(sep + 2)
        const data = block.split('\n').filter((l) => l.startsWith('data:')).map((l) => l.slice(5).trim()).join('\n')
        if (data) onEvent(JSON.parse(data) as ChatEvent)
      }
    }
  },
}
