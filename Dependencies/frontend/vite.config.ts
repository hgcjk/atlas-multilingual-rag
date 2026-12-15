import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

// The API runs on :8000 (uvicorn or Docker). Proxying /api keeps the browser on one origin,
// so no CORS setup is needed in development.
export default defineConfig({
  plugins: [vue()],
  server: {
    port: 5173,
    proxy: {
      '/api': { target: 'http://127.0.0.1:8000', changeOrigin: true },
    },
  },
})
