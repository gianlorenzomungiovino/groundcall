import ChatMessage from './components/ChatMessage';
import ToolCallBox from './components/ToolCallBox';
import { useChat } from './hooks/useChat';

/**
 * LangSmith Studio-grade SPA assembled by T02: transcript list, bottom input
 * (Studio layout), New chat button wired to POST /reset. Transcript state +
 * thread persistence lives in useChat; message/debug rendering in
 * ChatMessage / ToolCallBox. Unknown frames still surface as boxes — the wire
 * never drops information silently (R008).
 */
export default function App() {
  const { items, input, setInput, busy, resetStatus, submit, newChat } = useChat();

  return (
    <div className="app">
      <header className="app-header">
        <h1>LangFlow Studio</h1>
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
            onClick={() => void newChat()}
          >
            New chat
          </button>
        </div>
      </header>

      <main className="transcript" data-testid="transcript" aria-live="polite">
        {items.length === 0 ? (
          <p className="muted">
            Ask the agent; the trace streams tool_call / observation / final_answer.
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
      </main>

      <footer className="composer">
        <div className="composer-row">
          <input
            type="text"
            className="composer-input"
            data-testid="composer-input"
            placeholder="Ask the agent…"
            value={input}
            disabled={busy}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter') void submit();
            }}
          />
          <button
            type="button"
            className="send-btn"
            data-testid="send-btn"
            disabled={busy}
            onClick={() => void submit()}
          >
            {busy ? 'streaming…' : 'Send'}
          </button>
        </div>
      </footer>
    </div>
  );
}
