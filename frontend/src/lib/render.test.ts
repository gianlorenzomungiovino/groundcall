// @vitest-environment jsdom
import { describe, expect, it } from 'vitest';
import { renderPayload } from './render';

describe('renderPayload mode sniffing', () => {
  it('ANSI payload -> terminal mode with colored spans and preserved box-drawing', () => {
    const box =
      '\x1b[32m┌─┐\x1b[0m\n' +
      '\x1b[31m│ x │\x1b[0m\n' +
      '\x1b[36m└─┘\x1b[0m';
    const result = renderPayload(box);
    expect(result.mode).toBe('ansi');
    expect(result.html).toContain('data-mode="ansi"');
    expect(result.html).toContain('class="ansi-terminal"');
    expect(result.html).toContain('color:#3e8f2f'); // green (SGR 32)
    expect(result.html).toContain('color:#cd3433'); // red (SGR 31)
    expect(result.html).toContain('color:#2f8f8f'); // cyan (SGR 36)
    // Box-drawing glyphs preserved verbatim (R008).
    expect(result.html).toContain('┌─┐');
    expect(result.html).toContain('│ x │');
    expect(result.html).toContain('└─┘');
    // No raw escape sequence leaks into the rendered output.
    expect(result.html).not.toContain('\x1b');
  });

  it('ANSI background + bold codes map to inline styles', () => {
    const result = renderPayload('\x1b[1;104malert\x1b[0m');
    expect(result.mode).toBe('ansi');
    expect(result.html).toContain('background:#64a3e8'); // SGR 104
    expect(result.html).toContain('font-weight:bold'); // SGR 1
  });

  it('markdown payload -> md mode with h1/ul/code/table', () => {
    const md = [
      '# Heading',
      '',
      '- item one',
      '- item two',
      '',
      'inline `code` here',
      '',
      '| a | b |',
      '| --- | --- |',
      '| 1 | 2 |',
    ].join('\n');
    const result = renderPayload(md);
    expect(result.mode).toBe('md');
    expect(result.html).toContain('data-mode="md"');
    expect(result.html).toContain('class="md-body"');
    expect(result.html).toContain('<h1');
    expect(result.html).toContain('<ul');
    expect(result.html).toContain('<li');
    expect(result.html).toContain('<code');
    expect(result.html).toContain('<table');
  });

  it('markdown syntax without ANSI routes to md (not plain)', () => {
    const result = renderPayload('Just a heading\n## Section\n');
    expect(result.mode).toBe('md');
    expect(result.html).toContain('<h2');
  });

  it('plain payload with no markup -> plain mode, HTML-escaped', () => {
    const result = renderPayload('a <script> b & c');
    expect(result.mode).toBe('plain');
    expect(result.html).toContain('data-mode="plain"');
    expect(result.html).toContain('&lt;script&gt;');
    expect(result.html).toContain('&amp;');
    expect(result.html).not.toContain('<script>');
  });

  it('verbatim option keeps markdown-looking raw payloads in plain mode', () => {
    // A persisted tool payload with backticks/heading syntax must never be
    // re-interpreted as prose markup in the debug view (R008 verbatim).
    const raw = '{"snippet":"# not a heading\ncode `x`"}';
    expect(renderPayload(raw).mode).toBe('md');
    const verbatim = renderPayload(raw, { verbatim: true });
    expect(verbatim.mode).toBe('plain');
    expect(verbatim.html).toContain('data-mode="plain"');
    expect(verbatim.html).toContain('# not a heading');
  });

  it('empty and undefined input never throws and return plain', () => {
    expect(() => renderPayload('')).not.toThrow();
    expect(() => renderPayload(undefined)).not.toThrow();
    expect(renderPayload('').mode).toBe('plain');
    expect(renderPayload(undefined).mode).toBe('plain');
    expect(renderPayload(undefined).html).toContain('data-mode="plain"');
  });

  it('R011 XSS: script tag and onerror attribute stripped from markdown by DOMPurify', () => {
    const evil = '# Title\n\n<script>alert(1)</script>\n\n<img src=x onerror=alert(1)>\n';
    const result = renderPayload(evil);
    expect(result.mode).toBe('md');
    expect(result.html).not.toContain('<script');
    expect(result.html).not.toContain('onerror');
    expect(result.html).toContain('<h1');
  });

  it('R011 XSS: XSS payload also stripped when ANSI absent path goes plain', () => {
    // Plain path escapes everything, so a raw script is inert.
    const result = renderPayload('<img src=x onerror=alert(1)>');
    expect(result.mode).toBe('plain');
    // Plain mode escapes the markup so no live img tag can execute (R011).
    expect(result.html).not.toContain('<img');
    expect(result.html).toContain('&lt;img');
  });
});