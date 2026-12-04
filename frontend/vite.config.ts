/// <reference types="vitest" />
import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// Dev server proxies the agent API endpoints to FastAPI on :8000.
// In prod, FastAPI serves the built dist/ directly (see src/server.py),
// so the proxy is dev-only concern.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/chat': {
        target: 'http://localhost:8000',
        changeOrigin: true,
      },
      '/reset': {
        target: 'http://localhost:8000',
        changeOrigin: true,
      },
    },
  },
  build: {
    outDir: 'dist',
  },
  // Vitest runs unit tests under src/ only; Playwright specs live in tests/
  // and are executed by `npx playwright test` (their default *.spec include
  // would leak into vitest and error on test.describe outside Playwright).
  test: {
    include: ['src/**/*.test.ts'],
  },
});
