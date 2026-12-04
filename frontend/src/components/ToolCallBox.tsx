/**
 * Collapsible debug box adapted from Moro Design Store step-panel.tsx (button
 * header + aria-expanded toggle, body only rendered when expanded). Compact by
 * default (title line only); when expanded the body is fixed-height and
 * internally scrollable so arbitrary raw JSON never stretches the transcript.
 *
 * Debug-view rule (M002-S01 lesson): the body renders the RAW SqliteSaver
 * observation.output JSON — never the compressed model view — so the frontend
 * always shows the full persisted trace. Error frames render with a red border.
 *
 * Rendering (S03 / D014): the body is routed through renderPayload, which
 * sniffs content and picks terminal (ANSI) / markdown / plain HTML. Raw JSON
 * falls through the renderer's plain mode (HTML-escaped verbatim) so the debug
 * trace stays visible exactly as persisted. The renderer supplies its own
 * wrapper element carrying `data-mode`, nested inside the tool-body scroll
 * container (which stays fixed-height). XSS-safe: markdown is sanitized via
 * DOMPurify, plain/ANSI are HTML-escaped by the renderer.
 */

import { useState } from 'react';
import { renderPayload } from '../lib/render';

export interface ToolCallBoxProps {
  /** Header shown while collapsed, e.g. `tool_call · auto_retrieve`. */
  title: string;
  /** Raw serialized payload (observation.output debug view or tool input). */
  rawOutput?: string;
  /** Structured error text; renders instead of the output body. */
  error?: string;
}

export default function ToolCallBox({ title, rawOutput, error }: ToolCallBoxProps) {
  const [expanded, setExpanded] = useState(false);
  const body = error ?? rawOutput ?? '(no payload yet)';

  return (
    <div className={`tool-box${error ? ' tool-error' : ''}`} data-testid="tool-call-box">
      <button
        type="button"
        className="tool-toggle"
        aria-expanded={expanded}
        onClick={() => setExpanded((e) => !e)}
      >
        <span className="tool-title">{title}</span>
        <span className="tool-chevron" aria-hidden="true">
          {expanded ? '▾ collapse' : '▸ expand'}
        </span>
      </button>
      {expanded ? (
        <div
          className="tool-body"
          data-testid="tool-body"
          dangerouslySetInnerHTML={{ __html: renderPayload(body).html }}
        />
      ) : null}
    </div>
  );
}
