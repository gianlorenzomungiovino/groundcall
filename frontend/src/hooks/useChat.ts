/**
 * Bottom-input + transcript hook, adapted from the Gotcha project's
 * useInputBox/InputBox pattern (inputValue + setInputValue + handleSubmit),
 * wired to the real POST /chat SSE stream and POST /reset.
 *
 * Transcript is persisted to localStorage keyed by the fixed config thread_id
 * (config.json thread.thread_id, default `groundcall-main`) so the thread
 * survives browser reload (R010). New chat clears UI + storage only after
 * POST /reset succeeds — a failed reset leaves the transcript intact.
 */

import { useCallback, useEffect, useRef, useState } from 'react';
import { resetThread, streamChat, type SseFrame } from '../lib/sse';

/** Mirrors config.json thread.thread_id — the fixed config thread (M002). */
export const DEFAULT_THREAD_ID = 'groundcall-main';

export type TranscriptItem =
  | { kind: 'human'; text: string }
  | { kind: 'ai'; text: string }
  | { kind: 'tool'; toolName: string; rawOutput?: string }
  | { kind: 'error'; text: string };

const storageKey = (threadId: string) => `langflow-transcript:${threadId}`;

/** Restore persisted transcript; corrupted/unavailable storage returns []. */
function loadTranscript(threadId: string): TranscriptItem[] {
  try {
    const raw = localStorage.getItem(storageKey(threadId));
    if (!raw) return [];
    const parsed: unknown = JSON.parse(raw);
    return Array.isArray(parsed) ? (parsed as TranscriptItem[]) : [];
  } catch {
    // Storage unavailable (private mode / quota) or corrupted JSON: start
    // empty in-memory, never crash the SPA (R008).
    return [];
  }
}

export interface ResetResult {
  ok: boolean;
  message: string;
}

export interface ChatState {
  items: TranscriptItem[];
  input: string;
  setInput: (value: string) => void;
  busy: boolean;
  /** Last reset outcome (success or failure); null once dismissed. */
  resetResult: ResetResult | null;
  submit: () => Promise<void>;
  newChat: () => Promise<void>;
  /** Stop the in-flight stream; frames already received stay in the transcript. */
  abort: () => void;
}

/** Reset status auto-dismiss window (ms): long enough to read, short enough
 *  to leave the header quiet between resets. */
const RESET_STATUS_TTL_MS = 4000;

export function useChat(threadId: string = DEFAULT_THREAD_ID): ChatState {
  const [items, setItems] = useState<TranscriptItem[]>(() => loadTranscript(threadId));
  const [input, setInput] = useState('');
  const [busy, setBusy] = useState(false);
  const [resetResult, setResetResult] = useState<ResetResult | null>(null);
  const resetTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const controllerRef = useRef<AbortController | null>(null);

  const dismissReset = useCallback(() => {
    if (resetTimerRef.current) {
      clearTimeout(resetTimerRef.current);
      resetTimerRef.current = null;
    }
    setResetResult(null);
  }, []);

  // Success and failure both surface, but the status auto-dismisses so the
  // header stays quiet between resets; the UI colors the two outcomes apart.
  const surfaceReset = useCallback((result: ResetResult) => {
    setResetResult(result);
    if (resetTimerRef.current) clearTimeout(resetTimerRef.current);
    resetTimerRef.current = setTimeout(() => setResetResult(null), RESET_STATUS_TTL_MS);
  }, []);

  useEffect(
    () => () => {
      if (resetTimerRef.current) clearTimeout(resetTimerRef.current);
    },
    [],
  );

  // Persist after every transcript change so reload restores the thread.
  useEffect(() => {
    try {
      localStorage.setItem(storageKey(threadId), JSON.stringify(items));
    } catch {
      // Quota / storage unavailable: transcript stays in-memory this session.
    }
  }, [items, threadId]);

  const onFrame = useCallback((frame: SseFrame) => {
    const d = frame.data;
    const obj: Record<string, unknown> =
      d && typeof d === 'object' ? (d as Record<string, unknown>) : {};

    if (frame.name === 'tool_call') {
      const toolName = typeof obj.tool_name === 'string' ? obj.tool_name : 'tool';
      const rawInput = typeof obj.input === 'object' ? JSON.stringify(obj.input, null, 2) : String(obj.input ?? '');
      setItems((prev) => [...prev, { kind: 'tool', toolName, rawOutput: rawInput }]);
      return;
    }

    if (frame.name === 'observation') {
      // Debug view = RAW persisted observation.output (SqliteSaver), serialized
      // verbatim — never the compressed model view (M002-S01 lesson).
      const out = obj.output;
      const serialized = typeof out === 'string' ? out : JSON.stringify(out ?? obj, null, 2);
      const err = typeof obj.error === 'string' ? obj.error : undefined;
      setItems((prev) => {
        const next = [...prev];
        for (let i = prev.length - 1; i >= 0; i--) {
          const item = prev[i];
          if (item.kind === 'tool') {
            next[i] = {
              ...item, // item is narrowed to the tool variant here
              rawOutput: err ? `error: ${err}\n${serialized}` : serialized || item.rawOutput,
            };
            return next;
          }
        }
        // Observation without a preceding tool_call (unexpected order): show
        // standalone so the payload is never dropped silently.
        return [...prev, { kind: 'tool', toolName: 'observation', rawOutput: serialized }];
      });
      return;
    }

    if (frame.name === 'final_answer') {
      const text = typeof obj.text === 'string' ? obj.text : typeof d === 'string' ? d : JSON.stringify(d);
      setItems((prev) => [...prev, { kind: 'ai', text }]);
      return;
    }

    if (frame.name === 'error') {
      const text = typeof obj.message === 'string' ? obj.message : typeof d === 'string' ? d : JSON.stringify(d);
      setItems((prev) => [...prev, { kind: 'error', text }]);
      return;
    }

    // Unknown frame names still render — the wire never drops information.
    setItems((prev) => [
      ...prev,
      { kind: 'tool', toolName: frame.name, rawOutput: typeof d === 'string' ? d : JSON.stringify(d, null, 2) },
    ]);
  }, []);

  const submit = useCallback(async () => {
    const text = input.trim();
    if (!text || busy) return;
    // A new run makes any previous reset status stale: drop it immediately.
    dismissReset();
    setItems((prev) => [...prev, { kind: 'human', text }]);
    setInput('');
    setBusy(true);
    const controller = new AbortController();
    controllerRef.current = controller;
    try {
      await streamChat(text, onFrame, controller.signal);
    } finally {
      // streamChat converts transport failures and user aborts to terminal
      // error frames, so this finally only re-enables the composer; the
      // interrupted/error frame stays visible (R008 never-drop).
      setBusy(false);
      controllerRef.current = null;
    }
  }, [input, busy, onFrame, dismissReset]);

  const abort = useCallback(() => {
    controllerRef.current?.abort();
  }, []);

  const newChat = useCallback(async () => {
    const result = await resetThread();
    surfaceReset(result);
    if (result.ok) {
      setItems([]);
      try {
        localStorage.removeItem(storageKey(threadId));
      } catch {
        // Storage unavailable: UI transcript already cleared in-memory.
      }
    }
  }, [threadId, surfaceReset]);

  return { items, input, setInput, busy, resetResult, submit, newChat, abort };
}
