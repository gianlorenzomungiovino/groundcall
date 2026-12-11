/**
 * @vitest-environment jsdom
 *
 * Wiring tests for S03 (T02): the AI body and debug body route payloads
 * through renderPayload and inject the sanitized html via
 * dangerouslySetInnerHTML. These tests exercise the real component surface
 * (not just render.ts): they assert the rendered wrapper's data-mode attribute
 * lands inside the component and that the data-testid hooks survive the change.
 *
 * jsdom is required because renderPayload runs DOMPurify (markdown mode), which
 * needs a DOM; components are created with React.createElement and rendered
 * through renderToStaticMarkup as proper React components (direct function
 * invocation would bypass hook dispatch and break useState).
 */
import { renderToStaticMarkup } from 'react-dom/server';
import { createRoot } from 'react-dom/client';
import { act } from 'react-dom/test-utils';
import React from 'react';
import { describe, it, expect } from 'vitest';
import ChatMessage from './ChatMessage';
import ToolCallBox, { formatChars } from './ToolCallBox';
import { Spinner } from './Icons';

describe('ChatMessage AI body wiring (S03)', () => {
  it('routes a markdown final_answer through renderPayload into the ai-message body', () => {
    const html = renderToStaticMarkup(
      React.createElement(ChatMessage, { role: 'ai', text: '# Title\n- one\n- two\ninline `code`' }),
    );
    expect(html).toContain('data-testid="ai-message"');
    // markdown wrapper injected with data-mode=md inside chat-text.
    expect(html).toContain('data-mode="md"');
    expect(html).toContain('<h1>Title</h1>');
    expect(html).toContain('<li>one</li>');
  });

  it('routes an ANSI payload through renderPayload into the ai-message body', () => {
    const ansi = '\x1b[31m┌─┐\x1b[0m';
    const html = renderToStaticMarkup(React.createElement(ChatMessage, { role: 'ai', text: ansi }));
    expect(html).toContain('data-testid="ai-message"');
    expect(html).toContain('data-mode="ansi"');
    expect(html).toContain('┌─┐');
    expect(html).toContain('color:#cd3433');
  });

  it('human chip stays plain verbatim, never injected as markup', () => {
    const html = renderToStaticMarkup(
      React.createElement(ChatMessage, { role: 'human', text: '<script>alert(1)</script>' }),
    );
    expect(html).toContain('data-testid="human-chip"');
    // React escapes plain text children; no rendered script tag, no data-mode.
    expect(html).not.toContain('<script>alert(1)</script>');
    expect(html).not.toContain('data-mode');
  });
});

describe('ToolCallBox debug body wiring (S03)', () => {
  it('keeps tool-call-box testid on the box', () => {
    const html = renderToStaticMarkup(
      React.createElement(ToolCallBox, { title: 'tool_call · auto_retrieve', rawOutput: '{"ok":true}' }),
    );
    expect(html).toContain('data-testid="tool-call-box"');
    expect(html).toContain('aria-expanded="false"');
  });

  it('marks error frames with the tool-error red-border class', () => {
    const html = renderToStaticMarkup(
      React.createElement(ToolCallBox, { title: 'error', error: 'boom' }),
    );
    expect(html).toContain('tool-error');
  });

  it('expands error boxes by default so the failure text is never hidden', () => {
    const html = renderToStaticMarkup(
      React.createElement(ToolCallBox, { title: 'error', error: 'boom' }),
    );
    expect(html).toContain('aria-expanded="true"');
    expect(html).toContain('data-testid="tool-body"');
    expect(html).toContain('boom');
  });

  it('reveals the retrieval-size chip only while the box is expanded', async () => {
    (globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
    const div = document.createElement('div');
    document.body.appendChild(div);
    const root = createRoot(div);
    await act(async () => {
      root.render(
        React.createElement(ToolCallBox, { title: 'tool_call · auto_retrieve', rawOutput: 'x'.repeat(1000) }),
      );
    });
    // Collapsed: no char counter anywhere in the box.
    expect(div.innerHTML).not.toContain('data-testid="tool-chars"');
    await act(async () => {
      (div.querySelector('.tool-toggle') as HTMLButtonElement).click();
    });
    // Expanded: single chip in the header, thousands-separated.
    expect(div.innerHTML).toContain('data-testid="tool-chars"');
    expect(div.innerHTML).toContain('1,000 chars');
    expect(div.innerHTML).not.toContain('chars retrieved');
    root.unmount();
    div.remove();
  });

  it('hides the chip on error boxes', () => {
    const html = renderToStaticMarkup(
      React.createElement(ToolCallBox, { title: 'error', error: 'boom' }),
    );
    expect(html).not.toContain('data-testid="tool-chars"');
  });

  it('formatChars uses thousands separators', () => {
    expect(formatChars(12400)).toBe('12,400');
  });
});

describe('Spinner streaming indicator', () => {
  it('renders an accessible-hidden border-ring span', () => {
    const html = renderToStaticMarkup(React.createElement(Spinner));
    expect(html).toContain('class="spinner"');
    expect(html).toContain('aria-hidden="true"');
    expect(html).toContain('<span');
  });

  it('accepts a composed className for placement overrides', () => {
    const html = renderToStaticMarkup(
      React.createElement(Spinner, { className: 'spinner composer-spinner' }),
    );
    expect(html).toContain('class="spinner composer-spinner"');
  });
});
