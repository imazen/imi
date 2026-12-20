import {mergeAdjacent} from '../gigapixel/prefetch.js';

const MiB = 1024 * 1024;
export const ARCHIVE_CACHE_BYTES = 64 * MiB;
const MAX_STEP_BYTES = 32 * MiB;
const MAX_STEPS = 128;

const READ_AHEAD_AFTER = 16;
const READ_AHEAD_BYTES = 64 * 1024;

function spanBytes(spans) {
  return spans.reduce((sum, {start, end}) => sum + end - start, 0);
}

function readAhead(span, entry) {
  if (span.start < entry.start || span.end > entry.end || span.end - span.start >= READ_AHEAD_BYTES) {
    return span;
  }
  const start = entry.start + Math.floor((span.start - entry.start) / READ_AHEAD_BYTES) * READ_AHEAD_BYTES;
  return {start, end: Math.max(span.end, Math.min(entry.end, start + READ_AHEAD_BYTES))};
}

// The archive worker serializes operations. Each retry replays the positional
// reader against its cache and requests the ranges that were still missing.
export function rangeDemand(source, ensure) {
  let missing;
  function read(start, length) {
    const cached = source.read(start, length, false);
    if (!cached) missing.push({start, end: start + length});
    return cached;
  }
  function readMany(pairs) {
    const data = [];
    for (let i = 0; i < pairs.length; i += 2) data.push(read(pairs[i], pairs[i + 1]));
    return data;
  }
  async function demand(action, entry) {
    let remaining = ARCHIVE_CACHE_BYTES;
    for (let step = 0; step < MAX_STEPS; step++) {
      missing = [];
      try {
        return action();
      } catch (error) {
        if (missing.length === 0) throw error;
        let spans = mergeAdjacent(missing);
        // Chunk headers for trailing metadata can require many dependent reads.
        // Keep short operations sparse and bound read-ahead to the selected image entry.
        if (entry && step >= READ_AHEAD_AFTER) {
          const broader = mergeAdjacent(spans.map(span => readAhead(span, entry)));
          if (spanBytes(broader) <= Math.min(remaining, MAX_STEP_BYTES)) spans = broader;
        }
        const requested = spanBytes(spans);
        if (requested > MAX_STEP_BYTES || requested > remaining) {
          throw Error('Archive operation exceeds the browser range budget.');
        }
        remaining -= requested;
        await ensure(spans);
      }
    }
    throw Error('Archive operation exceeds the dependent-read budget.');
  }
  return {read, readMany, demand};
}
