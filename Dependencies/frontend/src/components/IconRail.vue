<script setup lang="ts">
import { ref } from 'vue'
import { useRouter } from 'vue-router'
import { LANGS, lang, setLang, t } from '../i18n'
import { logout, newChat, store } from '../store'
import Icon from './Icon.vue'

const router = useRouter()
const menuOpen = ref(false)

function toggleDocuments() {
  store.rightPanel = store.rightPanel === 'documents' ? (store.evidence ? 'evidence' : 'none') : 'documents'
}
async function signOut() {
  logout()
  await router.replace('/login')
}
</script>

<template>
  <nav class="rail" aria-label="Atlas">
    <img class="logo" src="/atlas.svg" alt="Atlas" width="30" height="30" />
    <button class="icon-btn" :title="t.newChat" :aria-label="t.newChat" @click="newChat">
      <Icon name="compose" />
    </button>
    <button
      class="icon-btn" :title="t.library" :aria-label="t.library"
      :aria-pressed="store.rightPanel === 'documents'" @click="toggleDocuments"
    >
      <Icon name="library" />
    </button>
    <div class="spacer" />
    <div class="menu-wrap">
      <button
        class="avatar" :title="store.user?.email" :aria-label="t.settings"
        :aria-expanded="menuOpen" @click="menuOpen = !menuOpen"
      >{{ (store.user?.email ?? '?').slice(0, 1).toUpperCase() }}</button>
      <div v-if="menuOpen" class="menu" role="menu" @keydown.escape="menuOpen = false">
        <p class="menu-email">{{ store.user?.email }}</p>
        <p class="menu-label">{{ t.interfaceLang }}</p>
        <button
          v-for="l in LANGS" :key="l.code" role="menuitemradio" class="menu-item"
          :aria-checked="lang === l.code" @click="setLang(l.code)"
        >
          <span>{{ l.label }}</span>
          <Icon v-if="lang === l.code" name="check" :size="16" />
        </button>
        <hr />
        <button role="menuitem" class="menu-item" @click="signOut">
          <span>{{ t.signOut }}</span><Icon name="logout" :size="16" />
        </button>
      </div>
    </div>
  </nav>
</template>

<style scoped>
.rail {
  display: flex; flex-direction: column; align-items: center; gap: 6px;
  padding: 14px 0 16px;
}
.logo { margin-bottom: 14px; }
.spacer { flex: 1; }
.menu-wrap { position: relative; }
.avatar {
  width: 34px; height: 34px; border-radius: 50%; border: 0;
  background: var(--brand-wash); color: var(--brand-ink); font-weight: 700;
}
.menu {
  position: absolute; left: 44px; bottom: 0; z-index: 20; width: 230px; padding: 8px;
  background: var(--paper); border: 1px solid var(--line); border-radius: var(--r-md); box-shadow: var(--shadow-pop);
}
.menu-email { margin: 4px 8px 8px; font-weight: 600; font-size: 14px; overflow: hidden; text-overflow: ellipsis; }
.menu-label { margin: 8px 8px 4px; font-size: 12.5px; color: var(--faint); }
.menu-item {
  width: 100%; display: flex; justify-content: space-between; align-items: center;
  padding: 8px; border: 0; border-radius: var(--r-sm); background: none; text-align: left; font-size: 14px;
}
.menu-item:hover { background: var(--rail); }
hr { border: 0; border-top: 1px solid var(--line); margin: 6px 0; }
</style>
