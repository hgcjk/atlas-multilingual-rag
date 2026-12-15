<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { api } from '../api/client'
import { lang, languageName, pageLabel, t } from '../i18n'
import { store } from '../store'
import Icon from './Icon.vue'

const view = ref<'original' | 'translation'>('original')
const translated = ref<string | null>(null)
const loading = ref(false)
const error = ref('')
const copied = ref(false)

const ev = computed(() => store.evidence!)
const text = computed(() => ev.value.hit?.content ?? ev.value.citation.snippet)
const canTranslate = computed(() => ev.value.citation.language !== lang.value)
const shown = computed(() => (view.value === 'translation' && translated.value) ? translated.value : text.value)

watch(() => [ev.value.citation.chunk_id, lang.value], () => {
  view.value = 'original'; translated.value = null; error.value = ''
})

async function showTranslation() {
  view.value = 'translation'
  if (translated.value) return
  loading.value = true; error.value = ''
  try {
    translated.value = (await api.translation(ev.value.citation.chunk_id, lang.value)).content
  } catch (e) {
    error.value = (e as Error).message
    view.value = 'original'
  } finally { loading.value = false }
}
async function copy() {
  try { await navigator.clipboard.writeText(shown.value); copied.value = true; setTimeout(() => (copied.value = false), 1500) }
  catch { /* clipboard blocked */ }
}
function close() { store.rightPanel = 'none' }
</script>

<template>
  <header class="bar">
    <span class="doc-icon"><Icon name="doc" /></span>
    <div class="title">
      <h2>{{ ev.citation.filename.split('/').pop() }}</h2>
      <p>
        {{ pageLabel(ev.citation.page_number) }}
        <span class="lang-badge" :title="languageName(ev.citation.language)">{{ ev.citation.language }}</span>
      </p>
    </div>
    <div v-if="canTranslate" class="seg" role="group" :aria-label="t.translate">
      <button :aria-pressed="view === 'original'" @click="view = 'original'">{{ t.original }}</button>
      <button :aria-pressed="view === 'translation'" :disabled="loading" @click="showTranslation">
        <Icon name="translate" :size="16" /> {{ loading ? t.translating : t.translation }}
      </button>
    </div>
    <button class="icon-btn" :title="copied ? t.copied : t.copy" :aria-label="t.copy" @click="copy">
      <Icon :name="copied ? 'check' : 'copy'" />
    </button>
    <button class="icon-btn" :title="t.close" :aria-label="t.close" @click="close"><Icon name="close" /></button>
  </header>

  <div class="body">
    <p class="label">
      <span class="num">{{ ev.citation.index }}</span>
      {{ t.evidence }}
    </p>
    <blockquote :lang="view === 'translation' && translated ? lang : ev.citation.language">
      <mark>{{ shown }}</mark>
    </blockquote>
    <p v-if="error" class="error-text" role="alert">{{ error }}</p>
  </div>
</template>

<style scoped>
.bar {
  display: flex; align-items: center; gap: 10px; padding: 14px 16px;
  border-bottom: 1px solid var(--line);
}
.doc-icon { display: grid; place-items: center; width: 38px; height: 38px; border-radius: var(--r-sm); background: var(--brand-wash); color: var(--brand); }
.title { min-width: 0; margin-right: auto; }
.title h2 { margin: 0; font-size: 17px; font-weight: 650; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.title p { margin: 2px 0 0; display: flex; align-items: center; gap: 8px; color: var(--slate); font-size: 13.5px; }
.seg { display: inline-flex; padding: 3px; border-radius: var(--r-pill); background: var(--rail); }
.seg button {
  display: inline-flex; align-items: center; gap: 6px; height: 30px; padding: 0 12px;
  border: 0; border-radius: var(--r-pill); background: transparent; color: var(--slate); font-size: 13.5px; font-weight: 600;
}
.seg button[aria-pressed="true"] { background: var(--paper); color: var(--ink); box-shadow: 0 1px 2px rgba(23, 28, 40, .12); }
.body { flex: 1; overflow-y: auto; padding: 40px clamp(24px, 7%, 96px) 56px; }
.label { display: flex; align-items: center; gap: 10px; margin: 0 0 18px; color: var(--slate); font-weight: 600; }
.num {
  display: grid; place-items: center; width: 24px; height: 24px; border-radius: 7px;
  background: var(--brand); color: #fff; font-size: 13px; font-weight: 700;
}
blockquote {
  margin: 0; max-width: 68ch; font-family: var(--font-display);
  font-size: 19px; line-height: 1.75; white-space: pre-wrap; color: var(--ink);
}
/* The marker highlight: the cited passage reads like a highlighted page. */
mark {
  background: linear-gradient(to bottom, transparent 8%, var(--marker) 8%, var(--marker) 92%, transparent 92%);
  color: inherit; padding: 0 2px;
  -webkit-box-decoration-break: clone; box-decoration-break: clone;
}
</style>
