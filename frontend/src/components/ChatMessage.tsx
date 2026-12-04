/**
 * Transcript message adapted from the Gotcha project Chatlist.jsx item pattern
 * (chat-item-header + chat-item-last): role label above the body. Human
 * messages render as a light chip; AI responses get the accent border and body
 * font, so user vs bot is visually distinguishable by color AND font — faithful
 * to LangSmith Studio (R003/R010).
 *
 * AI body routing (S03 / D014): the agent's final_answer text is passed through
 * renderPayload, which sniffs content and emits terminal (ANSI) / markdown /
 * plain HTML. The sanitized html is injected via dangerouslySetInnerHTML inside
 * the chat-text container (the renderer already escapes ANSI/plain and runs
 * markdown through DOMPurify, so the XSS surface R011 is preserved). The human
 * chip stays plain verbatim {text} — user input is never rendered as markup.
 */

import { renderPayload } from '../lib/render';

export interface ChatMessageProps {
  role: 'human' | 'ai';
  text: string;
}

export default function ChatMessage({ role, text }: ChatMessageProps) {
  const human = role === 'human';
  return (
    <div
      className={human ? 'chat-message human-chip' : 'chat-message ai-message'}
      data-testid={human ? 'human-chip' : 'ai-message'}
    >
      <div className="chat-role">{human ? 'User' : 'Agent'}</div>
      {human ? (
        <div className="chat-text">{text}</div>
      ) : (
        <div
          className="chat-text"
          dangerouslySetInnerHTML={{ __html: renderPayload(text).html }}
        />
      )}
    </div>
  );
}
