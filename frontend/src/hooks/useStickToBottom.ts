/**
 * Stick-to-bottom scroll pin for the transcript (Slack/Discord/ChatGPT pattern).
 *
 * Semantics (mirrors use-stick-to-bottom / vue-stick-to-bottom best practices):
 * - Pinned by default: every content change follows the bottom (layout effect,
 *   before paint, so streaming frames never flash mid-scroll).
 * - User scroll-up ESCAPES the pin: the viewport stays where the user left it
 *   and is never yanked back mid-read.
 * - Returning near the bottom re-locks (NEAR_BOTTOM_PX buffer, ~70px like the
 *   reference engines).
 * - Send/stop interactions re-engage the pin explicitly.
 *
 * Programmatic vs user scrolls are told apart by scroll direction: engine
 * scrolls only ever move scrollTop toward the bottom (increase), so a decrease
 * can only be user-initiated. No animation library, no smooth scroll — instant
 * keeps streaming jitter-free and sidesteps prefers-reduced-motion entirely.
 */

import { useCallback, useLayoutEffect, useRef } from 'react';
import type { RefObject } from 'react';

/** Distance from the bottom (px) that still counts as "at the bottom". */
const NEAR_BOTTOM_PX = 70;

export interface StickToBottom {
  /** Attach to the scroll container's onScroll. */
  onScroll: () => void;
  /** Re-engage the pin and jump to the bottom (send / stop). */
  engage: () => void;
}

export function useStickToBottom(
  ref: RefObject<HTMLElement | null>,
  contentVersion: unknown,
): StickToBottom {
  const pinnedRef = useRef(true);
  const lastScrollTopRef = useRef(0);

  const scrollToBottom = useCallback(() => {
    const el = ref.current;
    if (!el) return;
    el.scrollTop = el.scrollHeight;
    lastScrollTopRef.current = el.scrollTop;
  }, [ref]);

  // Follow content growth while pinned; runs before paint on every transcript
  // change (new frames, observation updates, final answer).
  useLayoutEffect(() => {
    if (pinnedRef.current) scrollToBottom();
  }, [contentVersion, scrollToBottom]);

  const onScroll = useCallback(() => {
    const el = ref.current;
    if (!el) return;
    const { scrollTop, scrollHeight, clientHeight } = el;
    const prev = lastScrollTopRef.current;
    lastScrollTopRef.current = scrollTop;
    if (scrollTop < prev) {
      // User scrolled up: escape the pin. Engine scrolls never decrease it.
      pinnedRef.current = false;
      return;
    }
    const dist = scrollHeight - scrollTop - clientHeight;
    if (dist <= NEAR_BOTTOM_PX) pinnedRef.current = true; // near-bottom re-lock
  }, [ref]);

  const engage = useCallback(() => {
    pinnedRef.current = true;
    scrollToBottom();
  }, [scrollToBottom]);

  return { onScroll, engage };
}

export default useStickToBottom;