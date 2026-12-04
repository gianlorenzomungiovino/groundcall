import { defineConfig } from '@playwright/test';

/**
 * Browser smoke harness for the Studio-grade SPA (M002-S02).
 *
 * Preconditions (see tests/smoke.spec.ts header):
 * - FastAPI agent on :8000 (`make serve-agent`) — the dev server proxies /chat
 *   and /reset there (vite.config.ts), so tests run against the dev server.
 * - Vite dev server on :5173 (`npm run dev`).
 * - Browsers installed (`npx playwright install chromium`).
 */
export default defineConfig({
  testDir: './tests',
  baseURL: 'http://localhost:5173',
  timeout: 30_000,
  expect: { timeout: 120_000 },
  fullyParallel: false, // fixed config thread: one browser session at a time
  workers: 1,
  retries: 0,
  reporter: 'list',
  use: {
    baseURL: 'http://localhost:5173',
    trace: 'retain-on-failure',
  },
  projects: [{ name: 'chromium', use: { browserName: 'chromium' } }],
});
