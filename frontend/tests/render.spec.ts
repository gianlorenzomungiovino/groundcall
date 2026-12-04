import { test, expect } from '@playwright/test';

/**
 * Browser e2e for M002-S03 hybrid renderer (D014): proves terminal (ANSI) and
 * markdown modes render styled in the SPA, without a live provider.
 *
 * The POST /chat route is mocked with a deterministic `text/event-stream` SSE
 * body, so FastAPI :8000 is NOT required — only the Vite dev server (:5173) and
 * chromium (`npx playwright install chromium`).
 *
 * Fixtures are Strata-style payloads:
 *  - an `observation` frame whose output contains SGR color codes plus
 *    box-drawing glyphs (┌─┐│└┘├┼) forming a table  -> terminal mode
 *  - a `final_answer` frame whose text contains markdown (heading, bullet list,
 *    inline code, markdown table)                     -> markdown mode
 *
 * Assertions cover the positive modes plus two negative surfaces: raw ANSI
 * escape sequences must never leak into rendered text (R011/R008), and XSS
 * markup injected through markdown is sanitized (covered by render.test.ts).
 */

// ANSI payload: a colored box-drawing table. JSON.stringify escapes ESC as
// \u001b, which JSON.parse in the SSE parser restores back to a real ESC char,
// so the renderer's ANSI sniffer sees it.
const ANSI_TABLE =
  '\u001b[32m┌────────┐\u001b[0m\r\n' +
  '\u001b[33m│\u001b[0m \u001b[36mresult\u001b[0m \u001b[33m│\u001b[0m\r\n' +
  '\u001b[32m├────────┤\u001b[0m\r\n' +
  '\u001b[32m└────────┘\u001b[0m\r\n' +
  '\u001b[103mhighlighted\u001b[0m';

// Markdown payload: heading, bullet list, inline code, markdown table.
const MARKDOWN =
  '# Report\n\n' +
  '- alpha\n' +
  '- beta\n\n' +
  'Use `auto_retrieve` to look things up.\n\n' +
  '| Col A | Col B |\n' +
  '| ----- | ----- |\n' +
  '| 1     | 2     |';

// Two SSE frames separated by a blank line; the trailing frame is emitted on
// stream end via parser.flush().
const SSE_BODY = [
  'event: observation',
  `data: ${JSON.stringify({ output: ANSI_TABLE })}`,
  '',
  'event: final_answer',
  `data: ${JSON.stringify({ text: MARKDOWN })}`,
  '',
].join('\n');

test.describe('Hybrid renderer e2e (mocked SSE)', () => {
  test('ANSI payload → terminal mode in tool-body; markdown → md mode in ai-message', async ({
    page,
  }) => {
    // Mock the agent wire deterministically: no FastAPI :8000 needed.
    await page.route('**/chat', (route) =>
      route.fulfill({
        status: 200,
        headers: { 'Content-Type': 'text/event-stream' },
        body: SSE_BODY,
      }),
    );

    await page.goto('/');

    // Drive the composer. The human chip echoes verbatim (plain text, no markup).
    await page.getByTestId('composer-input').fill('render demo');
    await page.getByTestId('send-btn').click();

    await expect(page.getByTestId('human-chip')).toBeVisible();

    // Observation frame lands as a standalone tool box (no preceding tool_call);
    // its body is collapsed by default, so expand it to reveal the debug view.
    await expect(page.getByTestId('tool-call-box')).toBeVisible();
    await page.locator('[data-testid="tool-call-box"] .tool-toggle').click();

    const toolBody = page.getByTestId('tool-body');

    // Terminal mode: data-mode=ansi wrapper inside the scroll container.
    const ansi = page.locator('[data-testid="tool-body"] [data-mode="ansi"]');
    await expect(ansi).toBeVisible();
    await expect(ansi).toHaveClass(/ansi-terminal/);

    // Colored spans carry inline color/background styles from the SGR codes.
    const colored = toolBody.locator('[data-mode="ansi"] span[style*="color:"]');
    expect(await colored.count()).toBeGreaterThan(0);
    const bg = toolBody.locator('[data-mode="ansi"] span[style*="background:"]');
    expect(await bg.count()).toBeGreaterThan(0);

    // Box-drawing glyphs preserved verbatim — the table structure survives.
    await expect(ansi).toContainText('┌────────┐');
    await expect(ansi).toContainText('├────────┤');
    await expect(ansi).toContainText('└────────┘');
    await expect(ansi).toContainText('│');
    await expect(ansi).toContainText('result');

    // Negative surface: no raw ANSI escape sequence leaks into the rendered text.
    const renderedToolText = await toolBody.textContent();
    expect(renderedToolText?.includes('\u001b')).toBe(false);

    // Markdown mode: data-mode=md wrapper inside the ai-message body.
    const ai = page.getByTestId('ai-message');
    await expect(ai).toBeVisible();
    const md = page.locator('[data-testid="ai-message"] [data-mode="md"]');
    await expect(md).toBeVisible();
    await expect(md).toHaveClass(/md-body/);
    await expect(md.locator('h1')).toContainText('Report');
    await expect(md.locator('ul li')).toHaveCount(2);
    await expect(md.locator('code')).toContainText('auto_retrieve');
    await expect(md.locator('table')).toBeVisible();

    // The human chip stays plain verbatim: no markup injected from user input.
    await expect(page.locator('[data-testid="human-chip"] .chat-text')).toHaveText('render demo');
  });
});
