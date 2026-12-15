<script setup lang="ts">
import { computed, nextTick, ref, watch } from 'vue'
import { t } from '../i18n'
import { ask, store } from '../store'
import Composer from './Composer.vue'
import Icon from './Icon.vue'
import MessageItem from './MessageItem.vue'
import WorkspaceSwitcher from './WorkspaceSwitcher.vue'

const noDocs = computed(() => !!store.workspaceId && store.documents.length === 0)
const scroller = ref<HTMLElement | null>(null)
const controller = ref<AbortController | null>(null)

async function onSubmit(question: string) {
  controller.value = new AbortController()
  await ask(question, controller.value.signal)
  controller.value = null
}
function onStop() { controller.value?.abort() }

// Keep the newest message in view while tokens stream in.
watch(
  () => store.messages.map((m) => m.text.length).join(','),
  async () => {
    await nextTick()
    scroller.value?.scrollTo({ top: scroller.value.scrollHeight })
  },
)
</script>

<template>
  <section class="assistant" :aria-label="t.assistant">
    <header class="head">
      <h2><Icon name="spark" :size="18" /> {{ t.assistant }}</h2>
      <WorkspaceSwitcher />
      <button class="icon-btn" :title="t.collapse" :aria-label="t.collapse" @click="store.assistantCollapsed = true">
        <Icon name="collapse" />
      </button>
    </header>

    <div ref="scroller" class="thread" aria-live="polite">
      <div v-if="noDocs" class="nodocs" role="status">
        <p>{{ t.workspaceEmpty }}</p>
        <button class="btn btn-ghost" @click="store.rightPanel = 'documents'">{{ t.documents }}</button>
      </div>
      <div v-if="store.messages.length === 0" class="empty">
        <h3>{{ t.emptyTitle }}</h3>
        <p>{{ t.emptyLead }}</p>
      </div>
      <MessageItem v-for="m in store.messages" :key="m.id" :message="m" />
    </div>

    <Composer :busy="controller !== null" @submit="onSubmit" @stop="onStop" />
  </section>

  <button
    v-if="store.assistantCollapsed" class="reopen icon-btn" :title="t.expand" :aria-label="t.expand"
    @click="store.assistantCollapsed = false"
  ><Icon name="expand" /></button>
</template>

<style scoped>
.assistant { display: flex; flex-direction: column; min-height: 0; height: 100%; padding: 10px 10px 10px 0; }
.head { display: flex; align-items: center; gap: 10px; padding: 10px 6px 14px 14px; }
.head h2 {
  display: flex; align-items: center; gap: 8px; margin: 0; margin-right: auto;
  font-size: 17px; font-weight: 600; color: var(--slate);
}
.thread { flex: 1; overflow-y: auto; padding: 4px 14px 24px; scroll-behavior: smooth; }
.empty { margin: 14vh 8px 0; max-width: 46ch; }
.empty h3 { font-family: var(--font-display); font-size: 28px; line-height: 1.2; font-weight: 650; margin: 0 0 10px; }
.empty p { margin: 0; color: var(--slate); }
.nodocs {
  display: flex; align-items: center; gap: 12px; margin: 4px 0 8px; padding: 12px 14px;
  border: 1px solid var(--marker-edge); border-radius: var(--r-md); background: var(--marker);
}
.nodocs p { margin: 0; flex: 1; font-size: 14px; }
.reopen { position: fixed; left: 72px; top: 18px; z-index: 5; background: var(--paper); border: 1px solid var(--line); }
@media (prefers-reduced-motion: reduce) { .thread { scroll-behavior: auto; } }
</style>
