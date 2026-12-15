<script setup lang="ts">
import { nextTick, ref } from 'vue'
import { api } from '../api/client'
import { LANGS, t } from '../i18n'
import { refreshDocuments, store } from '../store'
import Icon from './Icon.vue'

const props = defineProps<{ busy: boolean }>()
const emit = defineEmits<{ submit: [question: string]; stop: [] }>()
const text = ref('')
const box = ref<HTMLTextAreaElement | null>(null)
const fileInput = ref<HTMLInputElement | null>(null)
const uploading = ref(false)

function resize() {
  const el = box.value
  if (!el) return
  el.style.height = 'auto'
  el.style.height = `${Math.min(el.scrollHeight, 200)}px`
}
async function send() {
  const q = text.value.trim()
  if (!q || props.busy || !store.workspaceId) return
  text.value = ''
  await nextTick(); resize()
  emit('submit', q)
}
function onKey(e: KeyboardEvent) {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); send() }
}
async function onFiles(e: Event) {
  const files = Array.from((e.target as HTMLInputElement).files ?? [])
  if (!files.length || !store.workspaceId) return
  uploading.value = true
  try {
    for (const f of files) await api.upload(store.workspaceId, f)
    await refreshDocuments()
    store.rightPanel = 'documents'
  } finally {
    uploading.value = false
    if (fileInput.value) fileInput.value.value = ''
  }
}
</script>

<template>
  <div class="composer">
    <label class="sr-only" for="ask">{{ t.askPlaceholder }}</label>
    <textarea
      id="ask" ref="box" v-model="text" rows="1" :placeholder="t.askPlaceholder"
      @input="resize" @keydown="onKey"
    />
    <div class="bar">
      <button class="icon-btn" :title="t.attach" :aria-label="t.attach" :disabled="uploading" @click="fileInput?.click()">
        <Icon name="plus" />
      </button>
      <input ref="fileInput" type="file" accept=".pdf,.txt,.md" multiple hidden @change="onFiles" />
      <span v-if="uploading" class="muted small">{{ t.uploading }}</span>
      <label class="lang">
        <Icon name="globe" :size="16" />
        <span class="sr-only">{{ t.answerIn }}</span>
        <select v-model="store.answerLanguage" :title="t.answerIn">
          <option :value="null">{{ t.sameAsQuestion }}</option>
          <option v-for="l in LANGS" :key="l.code" :value="l.code">{{ l.label }}</option>
        </select>
      </label>
      <button
        v-if="!busy" class="send" :aria-label="t.send" :title="t.send"
        :disabled="!text.trim() || !store.workspaceId" @click="send"
      ><Icon name="send" /></button>
      <button v-else class="send" :aria-label="t.stop" :title="t.stop" @click="emit('stop')"><Icon name="stop" /></button>
    </div>
  </div>
</template>

<style scoped>
.composer {
  margin: 0 14px 4px; padding: 14px 14px 10px;
  background: var(--paper); border: 1px solid var(--line-strong); border-radius: var(--r-lg);
}
.composer:focus-within { border-color: var(--brand); box-shadow: var(--focus); }
textarea {
  width: 100%; min-height: 26px; max-height: 200px; resize: none; border: 0; outline: none;
  background: transparent; font-size: 16px; line-height: 1.5;
}
textarea::placeholder { color: var(--faint); }
.bar { display: flex; align-items: center; gap: 8px; margin-top: 8px; }
.small { font-size: 13px; }
.lang {
  margin-left: auto; display: flex; align-items: center; gap: 4px; height: 34px; padding: 0 4px 0 10px;
  border-radius: var(--r-pill); background: var(--rail); color: var(--slate);
}
.lang select { border: 0; background: transparent; font-size: 13px; font-weight: 600; color: var(--slate); padding: 4px; }
.send {
  width: 40px; height: 40px; border: 0; border-radius: 50%; display: grid; place-items: center;
  background: var(--ink); color: #fff;
}
.send:disabled { background: var(--line-strong); cursor: default; }
</style>
