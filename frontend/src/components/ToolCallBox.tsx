/**
 * Collapsible debug box, Reference Desk world (redesign). Compact by default;
 * a grounded observation (citations parsed) is shown EXPANDED so grounding is
 * readable at a glance (P1 buried grounding). The signature move is the
 * magnitude ramp: one dot per citation, diameter proportional to relevance.
 *
 * Debug-view rule (M002-S01 lesson): the expanded body renders the RAW
 * persisted observation.output via renderPayload (never the compressed model
 * view), so the full trace stays visible exactly as persisted (R008). Citation
 * metadata is rendered as React text (auto-escaped), never injected markup.
 *
 * Error frames (P1 legibility): the box carries a `tool-error` class and the
 * error text names the problem; state is conveyed by structure (outline + hatch
 * in CSS) and the label, not a thick colored stripe. XSS preserved: body html
 * is sanitized/escaped by renderPayload.
 */

import { useEffect, useRef, useState } from 'react';
import { renderPayload } from '../lib/render';
import { parseCitations, dotDiameter, type Citation } from '../lib/citations';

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
  const [expanded, setExpanded] = useState(Boolean(error) || grounded);
  const touched = useRef(false);
  // Grounded observation auto-expands when grounding first becomes available
  // (patched in after mount), but a manual toggle wins forever — so boxes can
  // always be collapsed/expanded by the user after the run finishes.
  useEffect(() => {
    if (!touched.current && grounded) setExpanded(true);
  }, [grounded]);
  const toggle = () => {
    touched.current = true;
    setExpanded((e) => !e);
  };
  const body = error ?? rawOutput ?? '(no payload yet)';

  return (
    <div className={`tool-box${error ? ' tool-error' : ''}${grounded ? ' tool-grounded' : ''}`} data-testid="tool-call-box">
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
      <button
        type="button"
        className="tool-toggle"
        aria-expanded={expanded}
        onClick={toggle}
      >
        <span className="tool-title">{title}</span>
        <span className="tool-toggle-right">
          <span className="tool-state">{expanded ? 'raw trace' : 'collapsed'}</span>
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
        <div
          className="tool-body"
          data-testid="tool-body"
          tabIndex={0}
          dangerouslySetInnerHTML={{ __html: renderPayload(body).html }}
        />
      ) : null}
    </div>
  );
}
