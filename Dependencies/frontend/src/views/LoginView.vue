<script setup lang="ts">
import { ref } from 'vue'
import { useRouter } from 'vue-router'
import { api } from '../api/client'
import { LANGS, lang, setLang, t } from '../i18n'
import { login } from '../store'

const router = useRouter()
const mode = ref<'signin' | 'register'>('signin')
const email = ref('')
const password = ref('')
const busy = ref(false)
const error = ref('')

async function submit() {
  error.value = ''
  busy.value = true
  try {
    if (mode.value === 'register') await api.register(email.value, password.value, lang.value)
    await login(email.value, password.value)
    await router.replace('/')
  } catch (e) {
    error.value = (e as Error).message || t.value.errorGeneric
  } finally {
    busy.value = false
  }
}
</script>

<template>
  <main class="login">
    <section class="card" aria-labelledby="login-title">
      <img src="/atlas.svg" alt="" width="40" height="40" />
      <h1 id="login-title">{{ mode === 'signin' ? t.signInTitle : t.register }}</h1>
      <p class="lead">{{ t.signInLead }}</p>
      <form @submit.prevent="submit">
        <label>
          <span>{{ t.email }}</span>
          <input v-model="email" class="field" type="email" autocomplete="email" required />
        </label>
        <label>
          <span>{{ t.password }}</span>
          <input
            v-model="password" class="field" type="password" minlength="8" required
            :autocomplete="mode === 'signin' ? 'current-password' : 'new-password'"
          />
        </label>
        <p v-if="error" class="error-text" role="alert">{{ error }}</p>
        <button class="btn btn-primary submit" :disabled="busy">
          {{ mode === 'signin' ? t.signIn : t.register }}
        </button>
      </form>
      <p class="switch">
        {{ mode === 'signin' ? t.noAccount : t.haveAccount }}
        <button class="link" type="button" @click="mode = mode === 'signin' ? 'register' : 'signin'">
          {{ mode === 'signin' ? t.register : t.signIn }}
        </button>
      </p>
    </section>
    <nav class="langs" :aria-label="t.interfaceLang">
      <button
        v-for="l in LANGS" :key="l.code" class="btn btn-ghost" :aria-pressed="lang === l.code"
        @click="setLang(l.code)"
      >{{ l.label }}</button>
    </nav>
  </main>
</template>

<style scoped>
.login {
  min-height: 100%; display: grid; place-items: center; align-content: center; gap: 20px;
  padding: 24px; background: var(--rail);
}
.card {
  width: min(420px, 100%); padding: 36px 32px 28px;
  background: var(--paper); border: 1px solid var(--line); border-radius: var(--r-lg);
}
h1 { font-family: var(--font-display); font-size: 26px; line-height: 1.2; margin: 18px 0 8px; font-weight: 650; }
.lead { margin: 0 0 24px; color: var(--slate); }
form { display: grid; gap: 14px; }
label { display: grid; gap: 6px; font-size: 14px; font-weight: 600; }
.submit { justify-content: center; height: 44px; margin-top: 6px; }
.switch { margin: 18px 0 0; font-size: 14px; color: var(--slate); }
.link { border: 0; background: none; color: var(--brand); font-weight: 600; padding: 0 2px; }
.langs { display: flex; gap: 4px; }
.langs .btn[aria-pressed="true"] { background: var(--paper); border-color: var(--line); }
</style>
