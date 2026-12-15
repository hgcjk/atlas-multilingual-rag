import { existsSync, readFileSync } from 'node:fs'
import { fileURLToPath, URL } from 'node:url'
import vue from '@vitejs/plugin-vue'
import { defineConfig } from 'vite'

// run_api.bat writes the port the API actually listens on (8000 unless it was taken).
const portFile = fileURLToPath(new URL('./.api-port', import.meta.url))
const apiPort = existsSync(portFile) ? readFileSync(portFile, 'utf8').trim() || '8000' : '8000'

export default defineConfig({
  plugins: [vue()],
  server: {
    port: 5173,
    proxy: { '/api': { target: `http://127.0.0.1:${apiPort}`, changeOrigin: true } },
  },
})
