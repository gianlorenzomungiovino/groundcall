import { useRef } from 'react';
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
  const { items, input, setInput, busy, resetStatus, submit, newChat, abort } = useChat();
  const transcriptRef = useRef<HTMLElement>(null);
  // Stick-to-bottom: follow the bottom on every streamed frame while pinned;
  // a manual scroll-up escapes and send/stop re-engage.
  const { onScroll, engage } = useStickToBottom(transcriptRef, items);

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

  return (
    <div className="app">
      <header className="app-header">
        <div className="brand">
          <span className="brand-mark" aria-hidden="true" />
          <h1>LangFlow Studio</h1>
          <span className="brand-sub">trace console</span>
        </div>
        <div className="header-actions">
          {resetStatus ? (
            <span className="reset-status" data-testid="reset-status">
              {resetStatus}
            </span>
          ) : null}
          <button
            type="button"
            className="new-chat-btn"
            data-testid="new-chat"
            aria-label="New chat"
            onClick={() => void newChat()}
          >
            <NewChatIcon />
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
        aria-live="polite"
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
        {awaitingAnswer ? (
          <>
            <SkeletonAgentMessage />
            <span className="sr-only">Agent is composing the response…</span>
          </>
        ) : null}
      </main>

      <footer className="composer">
        <div className="composer-row">
          <div className="composer-field">
            <input
              type="text"
              className="composer-input"
              data-testid="composer-input"
              placeholder={busy ? '' : 'Ask the agent…'}
              value={input}
              disabled={busy}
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
    </div>
  );
}
