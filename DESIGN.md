---
name: LangFlow Studio
description: A portfolio-grade PoC console that shows a LangGraph+MCP RAG run trace, frame by frame.
colors:
  indigo-accent: "#2b5b92"
  indigo-bright: "#7fa6d6"
  paper: "#f4f6f8"
  ink: "#1a1d22"
  ink-soft: "#46505a"
  line: "#d5dde4"
  surface-1: "#eaeef2"
  surface-2: "#dde3ea"
  rail: "#28313d"
  rail-fg: "#e9eef4"
  rail-soft: "#9fb0c2"
  danger: "#b3261e"
  live: "#2f7d4f"
  idle: "#8a8781"
typography:
  headline:
    fontFamily: "'Sora', 'Source Sans 3', system-ui, sans-serif"
    fontSize: "19px"
    fontWeight: 600
    lineHeight: 1.15
  body:
    fontFamily: "'Source Sans 3', system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif"
    fontSize: "15px"
    fontWeight: 400
    lineHeight: 1.5
  label:
    fontFamily: "'Source Sans 3', system-ui, -apple-system, sans-serif"
    fontSize: "11px"
    fontWeight: 400
    lineHeight: 1.2
    letterSpacing: "0.06em"
  mono:
    fontFamily: "'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"
    fontSize: "12px"
    fontWeight: 400
    lineHeight: 1.4
rounded:
  sm: "4px"
  md: "6px"
  lg: "8px"
  pill: "999px"
spacing:
  sm: "8px"
  md: "12px"
  lg: "16px"
  xl: "20px"
components:
  header-brand:
    backgroundColor: "{colors.rail}"
    textColor: "{colors.rail-fg}"
    rounded: "{rounded.sm}"
    padding: "14px 20px"
  button-ghost:
    backgroundColor: "{colors.rail}"
    textColor: "{colors.rail-fg}"
    rounded: "{rounded.md}"
    padding: "6px 12px"
  button-send:
    backgroundColor: "{colors.paper}"
    textColor: "{colors.ink}"
    rounded: "{rounded.lg}"
    padding: "10px 14px"
  button-stop:
    backgroundColor: "{colors.paper}"
    textColor: "{colors.danger}"
    rounded: "{rounded.lg}"
    padding: "10px 14px"
  chip-user:
    backgroundColor: "{colors.surface-2}"
    textColor: "{colors.ink}"
    rounded: "{rounded.lg}"
    padding: "10px 14px"
  field-composer:
    backgroundColor: "{colors.paper}"
    textColor: "{colors.ink}"
    rounded: "{rounded.lg}"
    padding: "10px 12px"
  tool-box:
    backgroundColor: "{colors.surface-1}"
    textColor: "{colors.ink}"
    rounded: "{rounded.lg}"
    padding: "8px 14px"
---

# Design System: LangFlow Studio

## Overview

**Creative North Star: "The Reference Desk"**

The console is a reference desk: an inked slate shell names the identity and run state, a cool paper field holds the trace as the work area, and the composer stays anchored at the bottom. The visitor's success is reading a run and judging its grounding seconds later — not admiring the chrome. The world contributes only type, palette, density, and one signature move (the grounding magnitude ramp); navigation and controls remain standard web components. Density is quiet and engineer-legible: tight groups, generous separation between events, and one indigo accent doing real work (focus, active, links, selection, the ramp). Portfolio credibility comes from precision and restraint, never decoration.

**Key Characteristics:**
- Cool, tinted neutral zones (never a cream reflex); hairline borders; no drop shadows.
- An inked slate rail/header carrying identity + run status; porcelain text on it.
- One authored indigo accent (deep on paper, bright on the rail) — its rarity is the point.
- A Sora sans display voice for the brand/title and a Literata document serif for markdown headings; sans for prose; mono strictly for data.
- The grounding magnitude ramp as the signature move: one dot per retrieval hit, diameter proportional to relevance.
- State conveyed by structure (outline + hatch for failed), not colored side-stripes.

## Colors

A cool neutral ramp tied to the slate/indigo world, one authored indigo accent, and semantic state colours used only where they carry meaning.

### Accent
- **Indigo Accent** (#2b5b92): the single voice of state on paper — focus rings, active borders, links, selection, the magnitude dot, and citation scores. Deep enough for ≥4.5:1 on paper; never a fill for headings or surfaces.
- **Indigo Bright** (#7fa6d6): the accent on the inked slate shell (rail/header focus, brand mark, reset-status), where the deep accent is low-contrast.

### Neutral (zone ramp)
- **Paper** (#f4f6f8): cool page ground.
- **Ink** (#1a1d22): primary text; ≥4.5:1 on paper.
- **Ink Soft** (#46505a): secondary text, labels, placeholders; tinted from the ramp, never flat gray.
- **Line** (#d5dde4): hairlines and dividers (1px).
- **Surface-1** (#eaeef2) / **Surface-2** (#dde3ea): tonal layers above the ground (rail background strip, chips, tool boxes).

### Shell
- **Rail** (#28313d): inked slate header/rail ground.
- **Rail FG** (#e9eef4) / **Rail Soft** (#9fb0c2): porcelain text and secondary text on the shell.

### Semantic (meaning only)
- **Danger** (#b3261e): failed/interrupted run steps. The only red; marks a break, never decoration.
- **Live** (#2f7d4f): streaming status dot.
- **Idle** (#8a8781): neutral status dot.

**Named rules.**
**The Indigo Rarity Rule.** Indigo appears on ≤10% of any screen — focus, active, links, selection, and the ramp only. A filled indigo surface or heading is never correct.
**The One Red Rule.** Danger marks a broken/interrupted step. Nothing else wears red.
**The State-by-Structure Rule.** Failed states read via outline + hatch and the label, not a colored stripe above 1px.

## Typography

**Display Font:** Sora — a modern geometric sans for the brand/title (distinctive, legible, not Times-like).
**Document Serif:** Literata — a contemporary, screen-designed serif for the rendered markdown headings; highly readable, no bookish/Tromper feel.
**Body Font:** Source Sans 3 — prose, chat, and controls.
**Label/Mono Font:** JetBrains Mono — data, code, source paths, scores, raw trace payloads.

**Character:** Sora names the instrument, Literata sets the document voice, Source Sans 3 carries the work, JetBrains Mono measures the data. Prose explains; mono measures.

### Hierarchy
- **Headline** (Sora, 600, 19px): app title. No kicker/eyebrow above it.
- **Document headings** (Literata, 600): rendered markdown headings in the agent card.
- **Body** (Sans, 400, 15px, 1.5): agent responses and markdown. Measure follows the transcript column (`clamp(520px, 80vw, 900px)`); there is no inner ch cap — a cap wrapped text early while the card still had space (owner decision 2026-12-11).
- **Label** (Sans, 11px, 0.06em, uppercase): role tags (User/Agent), rail labels, status; reads as a caption, not a heading.
- **Mono** (400, 12px): tool payloads, raw JSON, source paths, tabular scores — measurement, never a "technical" veneer.

**Named rules.**
**The Mono-For-Data Rule.** Monospace only earns real data, code, or measurement. Never a costume.

## Layout

Grid: inked header row → a 220px slate run-status rail spanning the full height beside the work column → anchored composer footer in the work column (the composer stops before the rail). Transcript boxes share a uniform reading measure that scales with the viewport (`clamp(520px, 80vw, 900px)`), centered within the work column so every event box is symmetric. Rhythm: 8px tight groups, 12px control padding/event gaps, 16–20px section padding. Responsive: below 860px the rail folds into a horizontal top strip and the column stacks; below 640px the composer stacks.

## Elevation & Depth

Flat by default. Depth is conveyed by **tonal zone layering** (paper → surface-1 → surface-2) and **hairline borders**, never shadows. Surfaces carry no box-shadow at rest; the inked slate shell is the only darker ground. State responds via border/tint shift, never a halo.

**Named rules.**
**The Flat-By-Default Rule.** Surfaces are flat at rest; depth is tone and hairlines.

## Shapes

Gently curved edges: chips/fields/send/stop/tool boxes at 8px (`lg), inline code at 4px (`sm), status pill `999px. Borders are 1px hairlines. **No colored side-stripes** — roles are distinguished by tone, label, and weight (user chip = surface-2; agent card = paper), never a left/right accent border.

## Components

Controls are refined and restrained: tonal fill, hairline border, indigo only on interaction.

### Buttons
- **Ghost (New chat)** on the inked header: transparent fill, porcelain text, hairline; hover/focus → bright indigo; real `:focus-visible`.
- **Send**: paper fill, ink text; disabled drops to ~0.55 opacity; hover tint to accent-tint.
- **Stop** (streaming): paper fill, danger outline/text; replaces Send while a run is in flight.

### Inputs
- **Composer**: paper fill, ink text, 8px radius, sans 14px; focus uses a visible ring (bright indigo on dark, deep indigo elsewhere); disabled while streaming.

### Chips / Messages
- **User chip**: surface-2 fill, ink text, 8px radius, full width (shares the transcript column with the other boxes); quiet token, not a bubble.
- **Agent card**: paper fill, ink text, hairline; body leads with rendered markdown (serif headings).

### Tool boxes (trace payload)
- **Corner:** 8px (`lg). **Fill:** surface-1. **Border:** 1px hairline. **Shadow:** none.
- **Header:** mono title + a drawn SVG caret (rotates on open) + a "raw trace / collapsed" state word; `aria-expanded`; body rendered only when expanded, fixed-height (max ~260px), internally scrollable so raw JSON never stretches the trace.
- **Error variant:** danger outline + a subtle diagonal hatch (structure, not a stripe); title in danger.
- **Grounded variant:** auto-expanded, shows the citation preview (see below).

### Signature Components
**The Magnitude Ramp (grounding).** A grounded observation renders a "Grounding" preview above the toggle: each hit as a row with a dot whose diameter scales with relevance (0.93 → largest, 0.21 → smallest), a tabular-mono score in accent, a mono source path, and a snippet. React-rendered text (auto-escaped), never injected markup. This is the reference desk's signature move.
**The Trace Ledger rail.** A slate rail names run status (idle / streaming with a live dot / interrupted), the fixed thread id, and a turn/event ledger. Hierarchy by label, tone, and weight; no card chrome, no side-stripes.

## Do's and Don'ts

### Do:
- Convey depth with cool zone layers and 1px hairlines; keep surfaces flat at rest.
- Reserve indigo for focus, active, links, selection, and the magnitude ramp.
- Use mono for data/code/raw payloads; sans for prose; serif for the title and headings.
- Keep contrast ≥4.5:1 for body and secondary text on paper and porcelain on the shell.
- Render every trace frame faithfully (tool_call / observation / final_answer / error); never drop or fabricate run data.
- Theme browser surfaces (selection, caret, focus ring, scrollbars, tabular numerals) from the palette.

### Don't:
- Don't use colored left/right borders above 1px on messages, chips, callouts, or tool boxes.
- Don't use drop shadows or colored zero-blur halos.
- Don't reach for monospace as a "technical" costume; only real data earns mono.
- Don't use emoji or unicode glyphs as icons; draw them from one consistent SVG stroke.
- Don't add a kicker/eyebrow above the headline, or gradient text.
- Don't invent testimonials, benchmarks, or deploy claims.
