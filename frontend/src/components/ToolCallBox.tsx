/**
 * Collapsible debug box, Reference Desk world (redesign). Tool boxes start
 * collapsed and the click toggles expand/collapse — the transcript rule —
 * but ERROR boxes start expanded: a failed run's message is the most
 * important signal in the trace and must never hide behind a toggle.
 * Expansion reveals the grounding ramp (one dot per citation, diameter
 * proportional to relevance) plus the raw trace body.
 *
 * Debug-view rule (M002-S01 lesson): the expanded body renders the RAW
 * persisted observation.output via renderPayload in verbatim mode (never the
 * compressed model view, never re-sniffed as markdown prose), so the full
 * trace stays visible exactly as persisted (R008). Citation metadata is
 * rendered as React text (auto-escaped), never injected markup.
 *
 * Error frames (P1 legibility): the box carries a `tool-error` class and the
 * error text names the problem; state is conveyed by structure (outline + hatch
 * in CSS) and the label, not a thick colored stripe. XSS preserved: body html
 * is sanitized/escaped by renderPayload.
 */

import { useState } from 'react';
import { renderPayload } from '../lib/render';
import { parseCitations, dotDiameter, type Citation } from '../lib/citations';

/** Thousands-separated char count for the retrieval-size chip (tabular-nums in CSS). */
export function formatChars(n: number): string {
  return new Intl.NumberFormat('en-US').format(n);
}

export interface ToolCallBoxProps {
  /** Header shown while collapsed, e.g. `tool_call · auto_retrieve`. */
  title: string;
  /** Raw serialized payload (observation.output debug view or tool input). */
  rawOutput?: string;
  /** Structured error text; renders instead of the output body. */
  error?: string;
}

function CitationRow({ citation }: { citation: Citation }) {
  const diameter = dotDiameter(citation.score);
  return (
    <li className="cite-row">
      <span
        className="cite-dot"
        style={{ width: `${diameter}px`, height: `${diameter}px` }}
        aria-hidden="true"
      />
      <span className="cite-project">{citation.projectId || 'no project'}</span>
      <span className="cite-score">{citation.score.toFixed(3)}</span>
      <span className="cite-path">{citation.sourcePath}</span>
      {citation.snippet ? <span className="cite-snippet">{citation.snippet}</span> : null}
    </li>
  );
}

export default function ToolCallBox({ title, rawOutput, error }: ToolCallBoxProps) {
  const citations = error ? [] : parseCitations(rawOutput);
  const grounded = citations.length > 0;
  // Compact-by-default transcript rule: tool boxes open only on user click.
  // Auto-expanding grounded boxes produced multi-thousand pixel boxes that
  // overflowed the transcript and squashed every sibling. Error boxes are the
  // exception: they start expanded (see the component doc above).
  const [expanded, setExpanded] = useState(!!error);
  const toggle = () => setExpanded((e) => !e);
  const body = error ?? rawOutput ?? '(no payload yet)';
  // Retrieval-size chip: chars of the raw payload this box carries (0 for
  // error boxes / before any payload lands, so the chip stays hidden).
  const chars = error || !rawOutput ? 0 : rawOutput.length;

  return (
    <div className={`tool-box${error ? ' tool-error' : ''}${grounded ? ' tool-grounded' : ''}`} data-testid="tool-call-box">
      <button
        type="button"
        className="tool-toggle"
        aria-expanded={expanded}
        onClick={toggle}
      >
        <span className="tool-title">{title}</span>
        <span className="tool-toggle-right">
          {expanded && chars > 0 ? (
            <span className="tool-chars" data-testid="tool-chars">
              {formatChars(chars)} chars
            </span>
          ) : null}
          <span className="tool-state">
            {expanded ? 'raw trace' : grounded ? `${citations.length} hits` : 'collapsed'}
          </span>
          <svg
            className={`tool-caret${expanded ? ' is-open' : ''}`}
            width="12"
            height="12"
            viewBox="0 0 12 12"
            aria-hidden="true"
          >
            <path d="M2 3 L6 7 L10 3" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
          </svg>
        </span>
      </button>
      {expanded ? (
        <>
          {grounded ? (
            <div className="cite-preview" data-testid="citation-preview">
              <div className="cite-preview-label">Grounding</div>
              <ul className="cite-list">
                {citations.map((c, i) => (
                  <CitationRow key={i} citation={c} />
                ))}
              </ul>
            </div>
          ) : null}
          <div
            className="tool-body"
            data-testid="tool-body"
            tabIndex={0}
            dangerouslySetInnerHTML={{ __html: renderPayload(body, { verbatim: true }).html }}
          />
        </>
      ) : null}
    </div>
  );
}
