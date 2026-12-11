/// <reference types="vitest" />
import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// Dev server proxies the agent API endpoints to FastAPI. Default :8000;
// override with BACKEND_ORIGIN when the backend runs elsewhere (e.g. 8001),
// otherwise vite answers the browser with 500/ECONNREFUSED.
// In prod, FastAPI serves the built dist/ directly (see src/server.py),
// so the proxy is dev-only concern.
const BACKEND_ORIGIN = process.env.BACKEND_ORIGIN ?? 'http://localhost:8000';

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/chat': {
        target: BACKEND_ORIGIN,
        changeOrigin: true,
      },
      '/reset': {
        target: BACKEND_ORIGIN,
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
