/**
 * Skeleton placeholder for the agent's pending answer — shown as the last
 * transcript message while a run streams and no final_answer has landed yet.
 * It mirrors the real Agent card (same container, role label, paper tone) so
 * the layout is held and the arrival swaps bars for text without a jump.
 *
 * Reference Desk world: flat tonal bars on the zone ramp, crossed by a
 * diagonal enamel gloss sweep (the .ch-band reflection from the Moro Design
 * Store home) so the waiting card feels alive without white glare or shadow. Screen readers get the cue
 * from the sr-only status line in the transcript, not from the bars
 * (aria-hidden), so the log announces state changes once, not per frame.
 */

export default function SkeletonAgentMessage() {
  return (
    <div
      className="chat-message ai-message agent-skeleton"
      data-testid="agent-skeleton"
      aria-hidden="true"
    >
      <div className="chat-role">Agent</div>
      <div className="skeleton-lines">
        <span className="skeleton-line" />
        <span className="skeleton-line" />
        <span className="skeleton-line" />
      </div>
    </div>
  );
}