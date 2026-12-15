// Mirrors the backend Pydantic models (app/schemas.py, app/retrieval/models.py,
// app/generation/models.py). Keep in sync when the API changes.

export interface UserOut { id: string; email: string; preferred_language: string; created_at: string }
export interface TokenOut { access_token: string; token_type: string; expires_in: number }

export interface WorkspaceOut { id: string; name: string; created_at: string; document_count: number }

export type DocStatus = 'pending' | 'processing' | 'indexed' | 'failed'
export interface DocumentOut {
  id: string; workspace_id: string; filename: string; status: DocStatus
  error: string | null; page_count: number | null; detected_languages: string[]
  chunk_count: number; created_at: string; updated_at: string
}
export interface UploadResult { document: DocumentOut; created: boolean }

export interface SearchHit {
  chunk_id: string; document_id: string; filename: string; page_number: number
  chunk_index: number; language: string; content: string; score: number
  rrf_score: number; rerank_score: number | null; dense_rank: number | null; lexical_rank: number | null
}
export interface SearchDebug {
  query_language: string; target_languages: string[]; translations: Record<string, string>
  timings_ms: Record<string, number>; warnings: string[]
}
export interface SearchResult { hits: SearchHit[]; debug: SearchDebug }

export interface Citation {
  index: number; chunk_id: string; document_id: string; filename: string
  page_number: number; language: string; snippet: string
}
export interface AnswerResult {
  answer: string; answered: boolean; answer_language: string; citations: Citation[]
  refusal_reason: 'no_hits' | 'low_score' | 'model_declined' | null
  search: SearchResult; timings_ms: Record<string, number>
}

export interface ChunkTranslationOut {
  chunk_id: string; target_language: string; source_language: string; content: string; cached: boolean
}

export type ChatEvent =
  | { type: 'retrieval'; search: SearchResult; answer_language: string }
  | { type: 'token'; text: string }
  | { type: 'done'; result: AnswerResult }
  | { type: 'error'; message: string }
