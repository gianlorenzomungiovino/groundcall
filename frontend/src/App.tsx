import { useCallback, useEffect, useRef, useState } from 'react';
import ChatMessage from './components/ChatMessage';
import { NewChatIcon, SendIcon, Spinner } from './components/Icons';
import SkeletonAgentMessage from './components/SkeletonMessage';
import ToolCallBox from './components/ToolCallBox';
import { DEFAULT_THREAD_ID, useChat } from './hooks/useChat';
import { useStickToBottom } from './hooks/useStickToBottom';

/**
 * LangFlow Studio — Reference Desk console (redesign world). Shell first: an
 * inked header (identity + thread + reset), a run-status rail spanning the full
 * height on the left, and the transcript + anchored composer in the right work
 * column — so the composer stops before the rail instead of crossing under it.
 * The wire is unchanged: SSE frames (tool_call / observation / final_answer /
 * error) render faithfully and unknown frames still surface as boxes (R008).
 * Streaming exposes Stop; abort leaves frames already received in the transcript.
 */
export default function App() {
  const { items, input, setInput, busy, resetResult, submit, newChat, abort } = useChat();
  const transcriptRef = useRef<HTMLElement>(null);
  // Stick-to-bottom: follow the bottom on every streamed frame while pinned;
  // a manual scroll-up escapes and send/stop re-engage.
  const { onScroll, engage } = useStickToBottom(transcriptRef, items);

  // New chat wipes the server thread AND the persisted transcript: a
  // destructive action, so it arms a confirmation first (second click runs).
  // The armed state self-releases after 5s so a stray click never leaves the
  // header in a dangerous pose.
  const [confirmReset, setConfirmReset] = useState(false);
  const confirmTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const disarmReset = useCallback(() => {
    if (confirmTimerRef.current) {
      clearTimeout(confirmTimerRef.current);
      confirmTimerRef.current = null;
    }
    setConfirmReset(false);
  }, []);
  useEffect(
    () => () => {
      if (confirmTimerRef.current) clearTimeout(confirmTimerRef.current);
    },
    [],
  );
  const onNewChatClick = () => {
    if (confirmReset) {
      disarmReset();
      void newChat();
      return;
    }
    setConfirmReset(true);
    if (confirmTimerRef.current) clearTimeout(confirmTimerRef.current);
    confirmTimerRef.current = setTimeout(disarmReset, 5000);
  };

  const turns = items.filter((i) => i.kind === 'human').length;
  const events = items.filter((i) => i.kind === 'tool' || i.kind === 'error').length;
  const last = items[items.length - 1];

  // Skeleton cue: while the run streams, show a placeholder mirroring the
  // Agent card until THIS turn's final_answer lands (scan back to the last
  // human prompt; an 'ai' item before it means the turn is answered).
  let answeredThisTurn = false;
  for (let i = items.length - 1; i >= 0; i--) {
    if (items[i].kind === 'ai') {
      answeredThisTurn = true;
      break;
    }
    if (items[i].kind === 'human') break;
  }
  const awaitingAnswer = busy && !answeredThisTurn;
  const status = busy
    ? 'streaming'
    : last?.kind === 'error' && /interrupted/i.test(last.text)
      ? 'interrupted'
      : 'idle';

  // Managed screen-reader announcements: the transcript log itself stays
  // quiet (raw JSON frames must never be read out), while the states that
  // matter — composing, answer received, run error — announce once each.
  const announcement = busy
    ? 'Agent is composing the response…'
    : last?.kind === 'ai'
      ? 'Answer received.'
      : last?.kind === 'error'
        ? `Error: ${last.text}`
        : '';

  return (
    <div className="app">
      <header className="app-header">
        <div className="brand">
          <span className="brand-mark" aria-hidden="true" />
          <h1>LangFlow Studio</h1>
          <span className="brand-sub">trace console</span>
        </div>
        {resetResult ? (
          <span
            className={`reset-status ${resetResult.ok ? 'reset-ok' : 'reset-fail'}`}
            data-testid="reset-status"
            role="status"
          >
            {resetResult.message}
          </span>
        ) : null}
        <div className="header-actions">
          <button
            type="button"
            className={`new-chat-btn${confirmReset ? ' is-confirming' : ''}`}
            data-testid="new-chat"
            aria-label={
              confirmReset
                ? 'Confirm: clear the transcript and start a new chat'
                : 'New chat'
            }
            onClick={onNewChatClick}
          >
            <NewChatIcon />
            {confirmReset ? <span className="confirm-label">Confirm</span> : null}
          </button>
        </div>
      </header>

      <aside className="rail" aria-label="Run status">
        <div className="rail-block">
          <div className="rail-label">Run</div>
          <div className={`status-pill status-${status}`} data-testid="run-status" role="status">
            <span className="status-dot" aria-hidden="true" />
            {status}
          </div>
        </div>
        <div className="rail-block">
          <div className="rail-label">Thread</div>
          <div className="rail-thread">{DEFAULT_THREAD_ID}</div>
        </div>
        <div className="rail-block">
          <div className="rail-label">Ledger</div>
          <div className="rail-counts">
            <span className="rail-count">{turns}</span> turns
            <span className="rail-sep">·</span>
            <span className="rail-count">{events}</span> events
          </div>
        </div>
      </aside>

      <main
        className="transcript"
        data-testid="transcript"
        role="log"
        aria-live="off"
        ref={transcriptRef}
        onScroll={onScroll}
      >
        {items.length === 0 && !busy ? (
          <p className="muted">
            Ask the agent — the run streams <code>tool_call</code>,{' '}
            <code>observation</code>, and <code>final_answer</code> over SSE.
            Grounding shows as a magnitude ramp on each retrieval hit.
          </p>
        ) : null}
        {items.map((item, i) => {
          switch (item.kind) {
            case 'human':
              return <ChatMessage key={i} role="human" text={item.text} />;
            case 'ai':
              return <ChatMessage key={i} role="ai" text={item.text} />;
            case 'tool':
              return (
                <ToolCallBox
                  key={i}
                  title={`tool_call · ${item.toolName}`}
                  rawOutput={item.rawOutput}
                />
              );
            case 'error':
              return <ToolCallBox key={i} title="error" error={item.text} />;
          }
        })}
        {awaitingAnswer ? <SkeletonAgentMessage /> : null}
      </main>

      <footer className="composer">
        <div className="composer-row">
          <div className="composer-field">
            <input
              type="text"
              className={`composer-input${busy ? ' with-spinner' : ''}`}
              data-testid="composer-input"
              placeholder="Ask the agent…"
              value={input}
              aria-label="Message the agent"
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') {
                  void submit();
                  engage();
                }
              }}
            />
            {busy ? <Spinner className="spinner composer-spinner" /> : null}
          </div>
          {busy ? (
            <button
              type="button"
              className="stop-btn"
              data-testid="stop-btn"
              onClick={() => {
                abort();
                engage();
              }}
            >
              Stop
            </button>
          ) : (
            <button
              type="button"
              className="send-btn"
              data-testid="send-btn"
              aria-label="Send message"
              disabled={!input.trim()}
              onClick={() => {
                void submit();
                engage();
              }}
            >
              <SendIcon />
            </button>
          )}
        </div>
      </footer>

      {/* Managed live region: one line per state change, never per frame. */}
      <div className="sr-only" role="status" aria-live="polite">
        {announcement}
      </div>
    </div>
  );
}
