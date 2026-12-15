<script setup lang="ts">
import { computed, ref } from 'vue'
import { t } from '../i18n'
import { createWorkspace, selectWorkspace, store } from '../store'
import Icon from './Icon.vue'

const open = ref(false)
const creating = ref(false)
const name = ref('')
const current = computed(() => store.workspaces.find((w) => w.id === store.workspaceId))

async function choose(id: string) { open.value = false; await selectWorkspace(id) }
async function create() {
  if (!name.value.trim()) return
  await createWorkspace(name.value.trim())
  name.value = ''; creating.value = false; open.value = false
}
</script>

<template>
  <div class="switcher">
    <button class="trigger" :aria-expanded="open" :aria-label="t.workspace" @click="open = !open">
      <span class="name">{{ current?.name ?? t.workspace }}</span>
      <Icon name="chevronDown" :size="16" />
    </button>
    <div v-if="open" class="pop" @keydown.escape="open = false">
      <button
        v-for="w in store.workspaces" :key="w.id" class="item" :aria-current="w.id === store.workspaceId"
        @click="choose(w.id)"
      >
        <span>{{ w.name }}</span><span class="count">{{ w.document_count }}</span>
      </button>
      <form v-if="creating" class="new" @submit.prevent="create">
        <input v-model="name" class="field" :placeholder="t.workspaceName" :aria-label="t.workspaceName" autofocus />
        <div class="row">
          <button type="button" class="btn btn-ghost" @click="creating = false">{{ t.cancel }}</button>
          <button class="btn btn-primary">{{ t.create }}</button>
        </div>
      </form>
      <button v-else class="item add" @click="creating = true"><Icon name="plus" :size="16" /> {{ t.newWorkspace }}</button>
    </div>
  </div>
</template>

<style scoped>
.switcher { position: relative; }
.trigger {
  display: flex; align-items: center; gap: 6px; max-width: 220px; height: 34px; padding: 0 10px 0 12px;
  border: 1px solid var(--line); border-radius: var(--r-pill); background: var(--paper); font-size: 14px; font-weight: 600;
}
.name { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.pop {
  position: absolute; right: 0; top: 40px; z-index: 30; width: 280px; padding: 6px;
  background: var(--paper); border: 1px solid var(--line); border-radius: var(--r-md); box-shadow: var(--shadow-pop);
}
.item {
  width: 100%; display: flex; align-items: center; justify-content: space-between; gap: 8px;
  padding: 9px 10px; border: 0; border-radius: var(--r-sm); background: none; text-align: left; font-size: 14px;
}
.item:hover, .item[aria-current="true"] { background: var(--rail); }
.item[aria-current="true"] { font-weight: 600; }
.count { color: var(--faint); font-size: 13px; }
.add { justify-content: flex-start; color: var(--brand); font-weight: 600; }
.new { display: grid; gap: 8px; padding: 6px; }
.row { display: flex; justify-content: flex-end; gap: 6px; }
</style>
