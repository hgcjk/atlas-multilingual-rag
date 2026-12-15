<script setup lang="ts">
import { computed, onBeforeUnmount, ref, watch } from 'vue'
import { api } from '../api/client'
import type { DocumentOut } from '../api/types'
import { t } from '../i18n'
import { refreshDocuments, store } from '../store'
import Icon from './Icon.vue'

const fileInput = ref<HTMLInputElement | null>(null)
const uploading = ref(0)
const dragOver = ref(false)
const error = ref('')
let timer: number | undefined

const busy = computed(() => store.documents.some((d) => d.status === 'pending' || d.status === 'processing'))
watch(busy, (b) => {
  window.clearInterval(timer)
  if (b) timer = window.setInterval(() => { refreshDocuments().catch(() => {}) }, 3000)
}, { immediate: true })
onBeforeUnmount(() => window.clearInterval(timer))

async function upload(files: File[]) {
  if (!store.workspaceId || !files.length) return
  error.value = ''
  for (const f of files) {
    uploading.value++
    try { await api.upload(store.workspaceId, f) }
    catch (e) { error.value = `${f.name}: ${(e as Error).message}` }
    finally { uploading.value-- }
  }
  await refreshDocuments()
}
function onPick(e: Event) {
  upload(Array.from((e.target as HTMLInputElement).files ?? []))
  if (fileInput.value) fileInput.value.value = ''
}
function onDrop(e: DragEvent) { dragOver.value = false; upload(Array.from(e.dataTransfer?.files ?? [])) }
async function remove(d: DocumentOut) {
  if (!confirm(t.value.deleteConfirm)) return
  await api.deleteDocument(d.id); await refreshDocuments()
}
async function retry(d: DocumentOut) { await api.retryDocument(d.id); await refreshDocuments() }
</script>

<template>
  <header class="bar">
    <h2>{{ t.documents }}</h2>
    <button class="btn btn-primary" :disabled="!store.workspaceId" @click="fileInput?.click()">
      <Icon name="upload" :size="18" /> {{ uploading ? t.uploading : t.upload }}
    </button>
    <input ref="fileInput" type="file" accept=".pdf,.txt,.md" multiple hidden @change="onPick" />
    <button class="icon-btn" :title="t.close" :aria-label="t.close" @click="store.rightPanel = 'none'"><Icon name="close" /></button>
  </header>

  <div
    class="body" :class="{ drag: dragOver }"
    @dragover.prevent="dragOver = true" @dragleave="dragOver = false" @drop.prevent="onDrop"
  >
    <p v-if="error" class="error-text" role="alert">{{ error }}</p>
    <p v-if="store.documents.length === 0" class="empty">{{ t.noDocs }}</p>
    <ul v-else class="list">
      <li v-for="d in store.documents" :key="d.id" class="row">
        <span class="doc-icon"><Icon name="doc" /></span>
        <div class="info">
          <span class="name">{{ d.filename.split('/').pop() }}</span>
          <span class="meta">
            <span class="status" :class="d.status">{{ t.status[d.status] }}</span>
            <template v-if="d.status === 'indexed'">
              <span v-if="d.page_count">{{ t.pages(d.page_count) }}</span>
              <span>{{ t.chunks(d.chunk_count) }}</span>
              <span v-for="l in d.detected_languages" :key="l" class="lang-badge">{{ l }}</span>
            </template>
            <span v-if="d.status === 'failed' && d.error" class="err" :title="d.error">{{ d.error }}</span>
          </span>
        </div>
        <button v-if="d.status === 'failed'" class="icon-btn" :title="t.retry" :aria-label="t.retry" @click="retry(d)"><Icon name="retry" /></button>
        <button class="icon-btn" :title="t.delete" :aria-label="t.delete" @click="remove(d)"><Icon name="trash" /></button>
      </li>
    </ul>
  </div>
</template>

<style scoped>
.bar { display: flex; align-items: center; gap: 10px; padding: 14px 16px; border-bottom: 1px solid var(--line); }
.bar h2 { margin: 0 auto 0 4px; font-size: 18px; font-weight: 650; }
.body { flex: 1; overflow-y: auto; padding: 8px 12px 24px; }
.body.drag { background: var(--brand-wash); outline: 2px dashed var(--brand); outline-offset: -10px; }
.empty { max-width: 40ch; margin: 18vh auto 0; text-align: center; color: var(--slate); }
.list { list-style: none; margin: 0; padding: 0; }
.row { display: flex; align-items: center; gap: 12px; padding: 12px 8px; border-bottom: 1px solid var(--line); }
.row:last-child { border-bottom: 0; }
.doc-icon { display: grid; place-items: center; width: 36px; height: 36px; flex: none; border-radius: var(--r-sm); background: var(--rail); color: var(--slate); }
.info { display: grid; min-width: 0; flex: 1; }
.name { font-weight: 600; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.meta { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; color: var(--slate); font-size: 13.5px; }
.status { font-weight: 600; }
.status.indexed { color: var(--ok); }
.status.failed { color: var(--danger); }
.status.pending, .status.processing { color: var(--brand); }
.err { max-width: 40ch; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: var(--danger); }
</style>
