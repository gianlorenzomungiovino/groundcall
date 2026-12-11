/**
 * SSE frame parsing for POST /chat streaming (R003). Reused verbatim in logic
 * from the Jinja UI streamChat() parser in templates/index.html: frames are
 * separated by blank lines, lines carry `event:` / `data:` prefixes, and JSON
 * parsing falls back to the raw string so malformed frames never crash the
 * stream (R008 — the UI must degrade gracefully, not throw).
 */

export interface SseFrame {
  name: string;
  data: unknown;
}

export type FrameHandler = (frame: SseFrame) => void;

export interface SseParser {
  feed(chunk: string): void;
  flush(): void;
}

/**
 * Incremental SSE parser. feed() raw chunks as they arrive; frames only emit
 * once a blank-line separator is seen. flush() emits a trailing frame at
 * stream end (some servers omit the final blank line).
 */
export function createSseParser(onFrame: FrameHandler): SseParser {
  let buffer = '';

  function emit(frameText: string): void {
    let name = 'message';
    const dataLines: string[] = [];
    for (const line of frameText.split('\n')) {
      if (line.startsWith('event:')) name = line.slice(6).trim();
      else if (line.startsWith('data:')) dataLines.push(line.slice(5).trim());
    }
    if (dataLines.length === 0) return;
    const raw = dataLines.join('\n');
    let data: unknown;
    try {
      data = JSON.parse(raw);
    } catch {
      // Non-JSON fallback: keep the raw string, never crash (R008).
      data = raw;
    }
    onFrame({ name, data });
  }

  return {
    feed(chunk: string): void {
      // SSE line terminators may be LF, CRLF, or CR; normalize so frame
      // splitting never depends on the transport's line endings.
      buffer += chunk.replace(/\r\n?/g, '\n');
      let idx: number;
      while ((idx = buffer.indexOf('\n\n')) >= 0) {
        const frame = buffer.slice(0, idx);
        buffer = buffer.slice(idx + 2);
        emit(frame);
      }
    },
    flush(): void {
      if (buffer.length > 0) {
        emit(buffer);
        buffer = '';
      }
    },
  };
}

/**
 * POST /chat and read the response body as a stream (EventSource only supports
 * GET, so the SSE wire is consumed manually — same approach as the Jinja UI).
 * Non-ok responses and transport failures surface as terminal `error` frames
 * so the caller always sees a clean end of stream.
 */
export async function streamChat(
  text: string,
  onFrame: FrameHandler,
  signal?: AbortSignal,
): Promise<void> {
  try {
    const resp = await fetch('/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text }),
      signal,
    });
    if (!resp.ok) {
      onFrame({ name: 'error', data: { status: resp.status, message: await resp.text() } });
      return;
    }
    if (!resp.body) {
      onFrame({ name: 'error', data: { message: 'empty response body' } });
      return;
    }
    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    const parser = createSseParser(onFrame);
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      parser.feed(decoder.decode(value, { stream: true }));
    }
    parser.flush();
  } catch (err) {
    // User-initiated abort (fetch or reader.read throws AbortError): surface a
    // legible interruption, not a transport failure. Frames already streamed
    // stay in the transcript (R008 never-drop).
    const aborted = signal?.aborted === true || (err as Error)?.name === 'AbortError';
    onFrame({
      name: 'error',
      data: aborted
        ? { message: 'Run interrupted — the stream was stopped by you.', interrupted: true }
        : { message: String(err) },
    });
  }
}

/**
 * POST /reset for the fixed config thread. Returns an ok/message pair; the UI
 * surfaces message on failure and clears the transcript only on success.
 */
export async function resetThread(): Promise<{ ok: boolean; message: string }> {
  try {
    const resp = await fetch('/reset', { method: 'POST' });
    if (!resp.ok) {
      return { ok: false, message: `reset failed (${resp.status})` };
    }
    const body = (await resp.json().catch(() => ({}))) as Record<string, unknown>;
    const cleared = body.cleared === true;
    const threadId = typeof body.thread_id === 'string' ? body.thread_id : '';
    return {
      ok: true,
      message: cleared
        ? `Thread ${threadId || 'current'} cleared`
        : 'reset returned without cleared flag',
    };
  } catch (err) {
    return { ok: false, message: `reset failed: ${String(err)}` };
  }
}
