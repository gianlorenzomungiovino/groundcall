# Surface Brief — trace-console (Reference Desk)

## Direction contract
- **North Star:** The Reference Desk — a scholarly trace console, not a Lab Notebook.
- **World:** cool tinted zone ramp (paper #f4f6f8 / surface #eaeef2 / #dde3ea / #cbd4df / #b9c3cd); inked slate shell (--rail-bg #28313d, --rail-fg #e9eef4); one authored indigo accent (--accent #2b5b92, bright --accent-bright #7fa6d6 on shell). Flat-by-default: tonal zones + hairlines, no shadows, no colored side-stripes; failed state via outline + hatch.
- **Typography:** Sora brand/title, Literata document headings, Source Sans 3 body, JetBrains Mono data.
- **Signature move:** grounding magnitude ramp — dot diameter scales with relevance_score.
- **Layout:** CSS grid areas (header header / rail transcript / rail composer); rail spans full height, composer stops before rail. Transcript boxes uniform viewport-dynamic measure `clamp(520px,80vw,900px)`; composer full-width (intentional override).

## Wire commitments (must never change)
- SSE frames tool_call / observation / final_answer / error render faithfully, never dropped (R008).
- Expanded body renders RAW persisted observation.output via renderPayload (never compressed model view).
- XSS: renderPayload sanitizes (DOMPurify/markdown); ANSI/plain escaped; citation metadata as React text.
- Fixed config thread_id (groundcall-main); transcript persisted to localStorage; New chat clears only after /reset succeeds.
- Abort via AbortController → interrupted error frame; Stop replaces Send while busy.

## Do-not list
- No stock AI aesthetics, no glass/gradient-text/side-stripe, no fabricated testimonials/benchmarks.
- No thick colored error stripe; distinguish roles by tone+label, not color.

## Open / deferred (future polish)
- Copy/export of the trace (a feature, not polish); a fresh critique to move the 24/40 score.
- Closed in the 2026-12-11 polish pass: reset safety (two-step confirm, typed ok/fail status, auto-dismiss), error frames expanded by default, managed live-region announcements (the log stays quiet of raw JSON), prose measure cap ~68ch, SSE CRLF/CR normalization, verbatim debug bodies (no markdown re-sniff), brand-mark favicon. Scroll pinning and the 390/860/1280 compositions were verified, not re-implemented.
