/**
 * Grounding parse for the Reference Desk magnitude ramp. Mirrors the field
 * mapping in src/retrieval.py (relevance_score -> score, source -> source_path)
 * and additionally tolerates the raw MCP result shapes: a content-block array
 * (`[{type:"text",text:"<json>"}]`) and a nested `output.results`.
 *
 * Never throws — corrupted payloads yield [] so the transcript stays visible
 * (R008). Citation metadata renders as React text (auto-escaped).
 */

export interface Citation {
  projectId: string;
  sourcePath: string;
  snippet: string;
  score: number;
}

/** Diameter of a magnitude-ramp dot, proportional to relevance (0..1). */
export function dotDiameter(score: number): number {
  const s = Number.isFinite(score) ? Math.min(1, Math.max(0, score)) : 0;
  return Math.round(5 + s * 11); // 5px..16px ramp
}

function asString(v: unknown): string {
  return typeof v === 'string' ? v : "";
}

function firstString(...vals: unknown[]): string {
  for (const v of vals) if (typeof v === 'string' && v) return v;
  return "";
}

/** Unwrap MCP content-block JSON: [{type:"text",text:"<json>"}] -> parsed value. */
function unwrapContentBlocks(value: unknown): unknown {
  if (Array.isArray(value) && value.length && value.every((b) => b && typeof b === 'object' && (b as any).type === 'text')) {
    const joined = value.map((b) => asString((b as any).text)).filter(Boolean).join('\n');
    try { return JSON.parse(joined); } catch { return value; }
  }
  return value;
}

/** Locate the results array across known shapes (results, output.results, output). */
function findResults(parsed: unknown): unknown[] | null {
  if (Array.isArray(parsed)) return parsed;
  if (parsed && typeof parsed === 'object') {
    const obj = parsed as Record<string, unknown>;
    if (Array.isArray(obj.results)) return obj.results;
    if (obj.output && typeof obj.output === 'object') {
      const out = obj.output as Record<string, unknown>;
      if (Array.isArray(out.results)) return out.results;
      if (Array.isArray(out)) return out as unknown[];
    }
    if (Array.isArray(obj.documents)) return obj.documents;
  }
  return null;
}

/** Parse grounding citations from a serialized observation payload. Never throws. */
export function parseCitations(raw?: string): Citation[] {
  if (!raw) return [];
  let parsed: unknown;
  try {
    parsed = unwrapContentBlocks(JSON.parse(raw));
  } catch {
    return [];
  }
  const results = findResults(parsed);
  if (!results) return [];
  const out: Citation[] = [];
  for (const r of results) {
    if (!r || typeof r !== 'object') continue;
    const obj = r as Record<string, unknown>;
    const scoreRaw = obj.relevance_score ?? obj.relevance ?? obj.score;
    const score = typeof scoreRaw === 'number' ? scoreRaw : Number(scoreRaw);
    const sourcePath = firstString(obj.source_path, obj.source, obj.path, obj.file_path, obj.file);
    const snippet = firstString(obj.content, obj.summary, obj.snippet, obj.text);
    const projectId = firstString(obj.project_id, obj.project);
    if (!sourcePath && !snippet && !projectId) continue;
    out.push({ projectId, sourcePath, snippet, score: Number.isFinite(score) ? score : 0 });
  }
  return out;
}
