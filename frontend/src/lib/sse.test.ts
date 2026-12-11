import { describe, expect, it } from 'vitest';
import { createSseParser, type SseFrame } from './sse';

function collect(): { frames: SseFrame[]; parser: ReturnType<typeof createSseParser> } {
  const frames: SseFrame[] = [];
  const parser = createSseParser((frame) => frames.push(frame));
  return { frames, parser };
}

describe('createSseParser', () => {
  it('parses tool_call / observation / final_answer / error frames', () => {
    const { frames, parser } = collect();
    parser.feed(
      [
        'event: tool_call',
        'data: {"tool_name":"auto_retrieve","input":{"task":"sse parser"}}',
        '',
        'event: observation',
        'data: {"output":[{"source":"a.py","content":"x"}]}',
        '',
        'event: final_answer',
        'data: {"text":"done"}',
        '',
        'event: error',
        'data: {"error":"boom","message":"stream failed"}',
        '',
        '',
      ].join('\n'),
    );
    expect(frames.map((f) => f.name)).toEqual([
      'tool_call',
      'observation',
      'final_answer',
      'error',
    ]);
    expect(frames[0].data).toEqual({
      tool_name: 'auto_retrieve',
      input: { task: 'sse parser' },
    });
    expect(frames[3].data).toEqual({ error: 'boom', message: 'stream failed' });
  });

  it('emits nothing until the blank-line separator arrives (chunk split mid-frame)', () => {
    const { frames, parser } = collect();
    parser.feed('event: final_answer\ndata: {"tex');
    expect(frames).toEqual([]);
    parser.feed('t":"partial answer"}\n');
    expect(frames).toEqual([]);
    parser.feed('\n');
    expect(frames).toEqual([{ name: 'final_answer', data: { text: 'partial answer' } }]);
  });

  it('negative: non-JSON data falls back to raw string without crashing (R008)', () => {
    const { frames, parser } = collect();
    parser.feed('event: observation\ndata: not-json {\n\n');
    expect(frames).toEqual([{ name: 'observation', data: 'not-json {' }]);
  });

  it('negative: frames without data lines are skipped', () => {
    const { frames, parser } = collect();
    parser.feed('event: ping\n\n');
    expect(frames).toEqual([]);
  });

  it('joins multiple data: lines before parsing', () => {
    const { frames, parser } = collect();
    parser.feed('event: final_answer\ndata: {"text":\ndata: "multi"}\n\n');
    expect(frames[0].data).toEqual({ text: 'multi' });
  });

  it('defaults the event name to message when no event: line', () => {
    const { frames, parser } = collect();
    parser.feed('data: {"x":1}\n\n');
    expect(frames[0].name).toBe('message');
  });

  it('normalizes CRLF and CR line terminators before frame splitting', () => {
    const { frames, parser } = collect();
    parser.feed('event: final_answer\r\ndata: {"text":"crlf"}\r\n\r\n');
    expect(frames).toEqual([{ name: 'final_answer', data: { text: 'crlf' } }]);
  });

  it('flush() emits a trailing frame with no final blank line', () => {
    const { frames, parser } = collect();
    parser.feed('event: final_answer\ndata: {"text":"tail"}');
    expect(frames).toEqual([]);
    parser.flush();
    expect(frames).toEqual([{ name: 'final_answer', data: { text: 'tail' } }]);
  });
});
