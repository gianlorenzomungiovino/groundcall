import { test, expect } from '@playwright/test';

/**
 * Browser smoke scaffold for M002-S02 (slice verification harness).
 *
 * Preconditions:
 * - FastAPI agent on :8000 via `make serve-agent` (Vite dev proxy forwards
 *   /chat and /reset there; see vite.config.ts).
 * - Vite dev server on :5173 via `npm run dev`.
 * - Chromium installed via `npx playwright install chromium`.
 *
 * Proves: bottom input present, human chip + styled AI message render after a
 * real query, page reload re-renders the persisted transcript (localStorage
 * keyed by thread_id), and New chat clears the UI transcript after POST /reset.
 * The empty-state placeholder is a negative case: no transcript items before
 * anything is sent.
 */

test.describe('Studio SPA smoke', () => {
  // Live agent runs 4 retrieval rounds against qdrant + the dev model, so the
  // final_answer frame can take well over the default expect timeout.
  test.setTimeout(180_000);

  test('layout renders: bottom composer + empty transcript placeholder', async ({ page }) => {
    await page.goto('/');
    await expect(page.getByTestId('composer-input')).toBeVisible();
    await expect(page.getByTestId('transcript')).toBeVisible();
    // Negative case: fresh browser context (empty localStorage) shows the
    // placeholder, not stray transcript items.
    await expect(page.getByTestId('human-chip')).toHaveCount(0);
    await expect(page.locator('.transcript .muted')).toBeVisible();
  });

  test('query → human chip + styled AI message; reload persists; New chat clears', async ({
    page,
  }) => {
    await page.goto('/');

    // Send a real query through the dev-server proxy to FastAPI :8000.
    await page.getByTestId('composer-input').fill('What does this project do?');
    await page.getByTestId('send-btn').click();

    await expect(page.getByTestId('human-chip')).toBeVisible();
    await expect(page.getByTestId('ai-message')).toBeVisible({ timeout: 120_000 });
    // Styled AI message: accent class distinguishes bot from user chip.
    await expect(page.getByTestId('ai-message')).toHaveClass(/ai-message/);
    await expect(page.getByTestId('human-chip')).toHaveClass(/human-chip/);

    // Reload: transcript must be restored from localStorage (thread persists).
    await page.reload();
    await expect(page.getByTestId('human-chip')).toBeVisible();
    await expect(page.getByTestId('ai-message')).toBeVisible();

    // New chat: destructive action arms a confirmation first, second click
    // runs POST /reset and clears the UI transcript.
    await page.getByTestId('new-chat').click();
    await expect(page.getByTestId('new-chat')).toHaveClass(/is-confirming/);
    await page.getByTestId('new-chat').click();
    await expect(page.getByTestId('reset-status')).toBeVisible();
    await expect(page.getByTestId('reset-status')).toContainText('cleared');
    await expect(page.getByTestId('human-chip')).toHaveCount(0);
    await expect(page.getByTestId('ai-message')).toHaveCount(0);
    await expect(page.locator('.transcript .muted')).toBeVisible();
  });
});
