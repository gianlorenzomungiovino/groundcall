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

/** Lucide `send` — paper plane, composer send affordance. */
export function SendIcon({ size = 16 }: { size?: number }) {
  return (
    <svg width={size} height={size} {...strokeProps}>
      <path d="M14.536 21.686a.5.5 0 0 0 .937-.024l6.5-19a.496.496 0 0 0-.635-.635l-19 6.5a.5.5 0 0 0-.024.937l7.93 3.18a2 2 0 0 1 1.112 1.11z" />
      <path d="m21.854 2.147-10.94 10.939" />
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