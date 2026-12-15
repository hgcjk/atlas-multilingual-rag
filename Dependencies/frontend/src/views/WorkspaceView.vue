<script setup lang="ts">
import { onMounted, ref } from 'vue'
import AssistantPanel from '../components/AssistantPanel.vue'
import DocumentsPanel from '../components/DocumentsPanel.vue'
import EvidencePanel from '../components/EvidencePanel.vue'
import IconRail from '../components/IconRail.vue'
import { t } from '../i18n'
import { loadSession, store } from '../store'

const error = ref('')
onMounted(async () => {
  try { await loadSession() } catch (e) { error.value = (e as Error).message || t.value.errorGeneric }
})
</script>

<template>
  <div class="shell" :class="{ 'assistant-collapsed': store.assistantCollapsed, 'right-open': store.rightPanel !== 'none' }">
    <IconRail />
    <AssistantPanel class="assistant" />
    <section class="right" :aria-label="store.rightPanel === 'documents' ? t.documents : t.evidence">
      <DocumentsPanel v-if="store.rightPanel === 'documents'" />
      <EvidencePanel v-else-if="store.rightPanel === 'evidence' && store.evidence" />
      <div v-else class="right-empty">
        <p>{{ t.pickCitation }}</p>
      </div>
    </section>
    <p v-if="error" class="toast" role="alert">{{ error }}</p>
  </div>
</template>

<style scoped>
.shell {
  height: 100%; display: grid;
  grid-template-columns: 64px minmax(380px, 40%) minmax(0, 1fr);
  background: var(--rail);
}
.shell.assistant-collapsed { grid-template-columns: 64px 0 minmax(0, 1fr); }
.shell.assistant-collapsed .assistant { visibility: hidden; }
.assistant { min-width: 0; }
.right {
  min-width: 0; margin: 10px 10px 10px 0;
  background: var(--paper); border: 1px solid var(--line); border-radius: var(--r-lg);
  overflow: hidden; display: flex; flex-direction: column;
}
.right-empty { flex: 1; display: grid; place-items: center; padding: 40px; color: var(--faint); text-align: center; }
.right-empty p { max-width: 32ch; margin: 0; }
.toast {
  position: fixed; bottom: 20px; left: 50%; transform: translateX(-50%); margin: 0;
  padding: 10px 16px; background: var(--ink); color: #fff; border-radius: var(--r-md); box-shadow: var(--shadow-pop);
}
@media (max-width: 900px) {
  .shell { grid-template-columns: 56px minmax(0, 1fr); }
  .right { display: none; }
  .shell.right-open { grid-template-columns: 56px 0 minmax(0, 1fr); }
  .shell.right-open .assistant { visibility: hidden; }
  .shell.right-open .right { display: flex; grid-column: 3; margin-left: 10px; }
}
</style>
