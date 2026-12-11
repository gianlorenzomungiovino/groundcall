/**
 * Inline Lucide glyphs (lucide-static v0.525.0, ISC license) for the
 * icon-only button affordances. Inline (not <img>) so they inherit
 * currentColor and stroke consistently with the caret SVG in ToolCallBox.
 */

const strokeProps = {
  viewBox: '0 0 24 24',
  fill: 'none',
  stroke: 'currentColor',
  strokeWidth: 2,
  strokeLinecap: 'round',
  strokeLinejoin: 'round',
  'aria-hidden': true,
} as const;

/** Drawn outlined curved forward arrow (owner reference 2026-12-11,
 *  reference.png): one closed outline — rounded tail tip at the lower left,
 *  smooth outer sweep into a tall head pointing right, notched head flanks,
 *  concave inner edge back to the tip. Transparent interior; system stroke
 *  weight (2) at 16px — the same size as the header's NewChatIcon — and
 *  inherits currentColor (the composer paints it with a dark-gray tone). */
export function SendIcon({ size = 16 }: { size?: number }) {
  return (
    <svg width={size} height={size} {...strokeProps}>
      <path d="M2 22C2 11 7 7.5 14 7.5L14 2.5 22 11l-8 8.5L14 14.5C9 14.5 5 17.5 2 22Z" />
    </svg>
  );
}

/** Lucide `message-square-plus` — literal "new conversation". */
export function NewChatIcon({ size = 16 }: { size?: number }) {
  return (
    <svg width={size} height={size} {...strokeProps}>
      <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z" />
      <path d="M12 7v6" />
      <path d="M9 10h6" />
    </svg>
  );
}

/** Streaming indicator: border-ring spinner (no SVG transform quirks).
 *  Rotation lives on the span; reduced-motion falls back to the project's
 *  luminance breathe convention (see .status-streaming .status-dot). */
export function Spinner({ className = 'spinner' }: { className?: string }) {
  return <span className={className} aria-hidden="true" />;
}