/**
 * Content-sniffing hybrid renderer (D014 / R008 / R011). A single entry point
 * the SPA routes AI + tool payloads through. Mode is chosen by sniffing the
 * payload, not by caller hints:
 *   - ANSI present  -> terminal mode: dependency-free SGR tokenizer that maps
 *     escape codes to inline color/background spans, preserving every
 *     non-control character verbatim (box-drawing glyphs, ASCII tables).
 *   - markdown syntax -> markdown mode: marked + marked-highlight/highlight.js,
 *     sanitized with DOMPurify (R011 XSS).
 *   - neither -> plain mode: HTML-escaped verbatim in a <pre> so the wire never
 *     drops information (R008).
 * Each result carries `data-mode` on the wrapper element for debugging and the
 * browser e2e (T03). Empty/undefined input never throws.
 */

import { marked } from 'marked';
import { markedHighlight } from 'marked-highlight';
import hljs from 'highlight.js';
import DOMPurify from 'dompurify';

export type RenderMode = 'ansi' | 'md' | 'plain';

export interface RenderedPayload {
  mode: RenderMode;
  html: string;
}

export interface RenderOptions {
  /** Skip markdown sniffing (ANSI-or-plain only). Debug/verbatim views — the
   *  raw tool payloads — must never be re-interpreted as prose markup: a
   *  backtick or '#' inside persisted JSON would otherwise mangle the trace. */
  verbatim?: boolean;
}

/** ESC + '[' + SGR parameters terminated by 'm' (global, for tokenizer). */
const ANSI_SGR_RE = /\x1b\[([0-9;]*)m/g;
/** Any SGR escape present at all triggers terminal mode. */
const ANSI_PRESENT_RE = /\x1b\[([0-9;]*)m/;

const FG: Record<number, string> = {
  30: '#000000',
  31: '#cd3433',
  32: '#3e8f2f',
  33: '#b8862b',
  34: '#3a6fb0',
  35: '#a03f7e',
  36: '#2f8f8f',
  37: '#c0c0c0',
  90: '#5f5f5f',
  91: '#f25045',
  92: '#62d14c',
  93: '#f3c34c',
  94: '#64a3e8',
  95: '#d35fb0',
  96: '#54d3d3',
  97: '#f2f2f2',
};

const BG: Record<number, string> = {
  40: '#000000',
  41: '#cd3433',
  42: '#3e8f2f',
  43: '#b8862b',
  44: '#3a6fb0',
  45: '#a03f7e',
  46: '#2f8f8f',
  47: '#c0c0c0',
  100: '#5f5f5f',
  101: '#f25045',
  102: '#62d14c',
  103: '#f3c34c',
  104: '#64a3e8',
  105: '#d35fb0',
  106: '#54d3d3',
  107: '#f2f2f2',
};

function escapeHtml(text: string): string {
  return text
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
}

interface AnsiStyle {
  color?: string;
  background?: string;
  bold?: boolean;
}

function styleToString(style: AnsiStyle): string {
  const parts: string[] = [];
  if (style.color) parts.push(`color:${style.color}`);
  if (style.background) parts.push(`background:${style.background}`);
  if (style.bold) parts.push('font-weight:bold');
  return parts.join(';');
}

/**
 * Dependency-free SGR tokenizer. Walks the text, applying SGR codes to the
 * running style and emitting escaped text wrapped in colored <span>s. Every
 * non-control character (including box-drawing glyphs ─│┌┐└├┴┼ and newlines)
 * is preserved verbatim, so ASCII/box tables stay intact (R008).
 */
function renderAnsi(text: string): string {
  const out: string[] = [];
  const style: AnsiStyle = {};
  let last = 0;

  const flushText = (segment: string): void => {
    if (segment.length === 0) return;
    const escaped = escapeHtml(segment);
    const css = styleToString(style);
    out.push(css ? `<span style="${css}">${escaped}</span>` : escaped);
  };

  ANSI_SGR_RE.lastIndex = 0;
  let match: RegExpExecArray | null;
  while ((match = ANSI_SGR_RE.exec(text)) !== null) {
    flushText(text.slice(last, match.index));
    last = ANSI_SGR_RE.lastIndex;

    const params = match[1];
    if (params.length === 0) {
      // Bare `\x1b[m` == reset (SGR 0).
      style.color = undefined;
      style.background = undefined;
      style.bold = undefined;
      continue;
    }
    for (const raw of params.split(';')) {
      const code = raw === '' ? 0 : Number.parseInt(raw, 10);
      if (code === 0) {
        style.color = undefined;
        style.background = undefined;
        style.bold = undefined;
      } else if (code === 1) {
        style.bold = true;
      } else if (FG[code]) {
        style.color = FG[code];
      } else if (BG[code]) {
        style.background = BG[code];
      }
      // Other SGR codes (2 dim, 3 italic, 4 underline, …) are intentionally
      // ignored for color fidelity but do not drop the visible characters.
    }
  }
  flushText(text.slice(last));
  return out.join('');
}

/** Heuristic: does the payload look like markdown? */
function looksLikeMarkdown(text: string): boolean {
  if (/\n?#{1,6}\s/.test(text)) return true; // heading
  if (/^\s*[-*]\s+/m.test(text)) return true; // bullet list
  if (/^\s*\d+\.\s+/m.test(text)) return true; // numbered list
  if (/```/.test(text)) return true; // fenced code
  if (/`[^`]+`/.test(text)) return true; // inline code
  if (/^\s*\|.*\|\s*$/m.test(text)) return true; // table row
  if (/\*\*[^*]+\*\*|_[^_]+_/ .test(text)) return true; // emphasis
  if (/^\s*>\s+/m.test(text)) return true; // blockquote
  return false;
}

marked.use(
  markedHighlight({
    langPrefix: 'hljs language-',
    highlight(code: string, lang: string): string {
      if (lang && hljs.getLanguage(lang)) {
        return hljs.highlight(code, { language: lang }).value;
      }
      return hljs.highlightAuto(code).value;
    },
  }),
);

function renderMarkdown(text: string): string {
  const raw = marked.parse(text) as string;
  const clean = DOMPurify.sanitize(raw);
  return `<div class="md-body" data-mode="md">${clean}</div>`;
}

function renderPlain(text: string): RenderedPayload {
  return {
    mode: 'plain',
    html: `<pre class="plain" data-mode="plain">${escapeHtml(text)}</pre>`,
  };
}

/**
 * Route a payload to terminal / markdown / plain mode by content sniffing.
 * Never throws: empty or undefined input returns plain with an escaped empty
 * string (R008).
 */
export function renderPayload(
  text: string | undefined,
  options: RenderOptions = {},
): RenderedPayload {
  if (text === undefined || text === null || text === '') {
    return renderPlain('');
  }

  if (ANSI_PRESENT_RE.test(text)) {
    return {
      mode: 'ansi',
      html: `<pre class="ansi-terminal" data-mode="ansi">${renderAnsi(text)}</pre>`,
    };
  }

  if (!options.verbatim && looksLikeMarkdown(text)) {
    try {
      return { mode: 'md', html: renderMarkdown(text) };
    } catch {
      // marked/highlight failure: degrade to plain verbatim, never drop info.
      return renderPlain(text);
    }
  }

  return renderPlain(text);
}