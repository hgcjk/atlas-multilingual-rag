<script setup lang="ts">
import { computed, ref } from 'vue'
import { languageName, pageLabel, t } from '../i18n'
import { renderAnswer } from '../render'
import { openCitation, store, type ChatMessage } from '../store'
import Icon from './Icon.vue'

const props = defineProps<{ message: ChatMessage }>()
const showSteps = ref(false)

const citations = computed(() => props.message.result?.citations ?? [])
const html = computed(() => renderAnswer(props.message.text, citations.value.map((c) => c.index)))
const steps = computed(() => {
  const s = props.message.search
  if (!s) return []
  const out = [t.value.stepLanguage(languageName(s.debug.query_language))]
  const tr = Object.entries(s.debug.translations)
  if (tr.length) out.push(t.value.stepTranslate(tr.map(([l, q]) => `${languageName(l)} “${q}”`).join(', ')))
  out.push(t.value.stepRetrieve(s.hits.length, Math.round(s.debug.timings_ms.total ?? 0)))
  if (props.message.result?.answered) out.push(t.value.stepAnswer)
  return out
})
const activeIndex = computed(() =>
  store.rightPanel === 'evidence' ? store.evidence?.citation : undefined,
)

function onClick(e: MouseEvent) {
  const btn = (e.target as HTMLElement).closest<HTMLElement>('[data-cite]')
  if (btn) openCitation(props.message, Number(btn.dataset.cite))
}
</script>

<template>
  <article v-if="message.role === 'user'" class="user">
    <p>{{ message.text }}</p>
  </article>

  <article v-else class="bot">
    <button v-if="steps.length" class="steps-toggle" :aria-expanded="showSteps" @click="showSteps = !showSteps">
      {{ showSteps ? t.hideSteps : t.showSteps(steps.length) }}
      <Icon :name="showSteps ? 'chevronDown' : 'chevronRight'" :size="16" />
    </button>
    <ol v-if="showSteps" class="steps">
      <li v-for="(s, i) in steps" :key="i">{{ s }}</li>
    </ol>

    <p v-if="message.result && !message.result.answered" class="refused">{{ t.refused }}</p>
    <!-- eslint-disable-next-line vue/no-v-html -- renderAnswer escapes all model output -->
    <div class="answer" :class="{ streaming: message.streaming }" @click="onClick" v-html="html" />
    <span v-if="message.streaming && !message.text" class="typing" aria-hidden="true"><i /><i /><i /></span>
    <p v-if="message.error" class="error-text" role="alert">{{ message.error }}</p>

    <div v-if="citations.length" class="sources" :aria-label="t.sources">
      <button
        v-for="c in citations" :key="c.index" class="source"
        :class="{ active: activeIndex?.chunk_id === c.chunk_id }"
        @click="openCitation(message, c.index)"
      >
        <span class="num">{{ c.index }}</span>
        <span class="doc"><Icon name="doc" :size="18" /></span>
        <span class="meta">
          <span class="file">{{ c.filename.split('/').pop() }}</span>
          <span class="where">{{ pageLabel(c.page_number) }} <span class="lang-badge">{{ c.language }}</span></span>
        </span>
      </button>
    </div>
  </article>
</template>

<style scoped>
.user { display: flex; justify-content: flex-end; margin: 18px 0 10px; }
.user p {
  margin: 0; max-width: 85%; padding: 14px 18px; white-space: pre-wrap;
  background: #eceef2; border-radius: var(--r-lg); font-size: 16px;
}
.bot { margin: 6px 0 22px; }
.steps-toggle {
  display: inline-flex; align-items: center; gap: 4px; padding: 4px 0; border: 0; background: none;
  color: var(--slate); font-weight: 600; font-size: 15px;
}
.steps-toggle:hover { color: var(--ink); }
.steps { margin: 4px 0 10px; padding-left: 20px; color: var(--slate); font-size: 14px; }
.steps li { margin: 3px 0; }
.refused {
  display: inline-block; margin: 6px 0 4px; padding: 2px 10px; border-radius: var(--r-pill);
  background: #fdf0ec; color: var(--danger); font-size: 13px; font-weight: 600;
}
.answer { font-size: 16px; line-height: 1.65; }
.answer :deep(p) { margin: 8px 0; }
.answer :deep(ul) { margin: 8px 0; padding-left: 22px; }
.answer :deep(li) { margin: 4px 0; }
.answer :deep(h3) { font-size: 17px; margin: 14px 0 6px; }
.answer :deep(.cite) {
  display: inline-grid; place-items: center; min-width: 20px; height: 20px; margin: 0 2px; padding: 0 5px;
  vertical-align: 2px; border: 0; border-radius: 6px;
  background: var(--brand-wash); color: var(--brand-ink); font-size: 12px; font-weight: 700; line-height: 1;
}
.answer :deep(.cite:hover) { background: var(--brand); color: #fff; }
.typing { display: inline-flex; gap: 4px; padding: 8px 0; }
.typing i { width: 6px; height: 6px; border-radius: 50%; background: var(--faint); animation: blink 1.2s infinite; }
.typing i:nth-child(2) { animation-delay: .2s; } .typing i:nth-child(3) { animation-delay: .4s; }
@keyframes blink { 0%, 80%, 100% { opacity: .25 } 40% { opacity: 1 } }
.sources { display: grid; gap: 8px; margin-top: 14px; }
.source {
  display: flex; align-items: center; gap: 12px; width: 100%; padding: 12px 14px;
  border: 1px solid var(--line-strong); border-radius: var(--r-md); background: var(--paper); text-align: left;
}
.source:hover { border-color: var(--slate); }
.source.active { border-color: var(--brand); box-shadow: inset 0 0 0 1px var(--brand); }
.num {
  display: grid; place-items: center; width: 22px; height: 22px; border-radius: 6px;
  background: var(--brand-wash); color: var(--brand-ink); font-size: 12px; font-weight: 700;
}
.doc { display: grid; place-items: center; width: 34px; height: 34px; border-radius: var(--r-sm); background: var(--brand-wash); color: var(--brand); }
.meta { display: grid; min-width: 0; }
.file { font-weight: 600; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.where { display: flex; align-items: center; gap: 8px; color: var(--slate); font-size: 13.5px; }
</style>
