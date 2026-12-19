import {mergeAdjacent} from '../gigapixel/prefetch.js';

const MiB = 1024 * 1024;
export const ARCHIVE_CACHE_BYTES = 64 * MiB;
const MAX_STEP_BYTES = 32 * MiB;
const MAX_STEPS = 128;

class RangeBudgetError extends Error {}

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
  async function demand(action, optional) {
    let remaining = ARCHIVE_CACHE_BYTES;
    let step = 0;
    async function run(action) {
      while (step < MAX_STEPS) {
        missing = [];
        try {
          return action();
        } catch (error) {
          if (missing.length === 0) throw error;
          const spans = mergeAdjacent(missing);
          const requested = spans.reduce((sum, {start, end}) => sum + end - start, 0);
          if (requested > MAX_STEP_BYTES || requested > remaining) {
            throw new RangeBudgetError('Archive operation exceeds the browser range budget.');
          }
          step++;
          remaining -= requested;
          await ensure(spans);
        }
      }
      throw new RangeBudgetError('Archive operation exceeds the dependent-read budget.');
    }

    const result = await run(action);
    if (!optional) return result;
    // Keep the verified result before trying optional metadata. Both passes
    // share the same byte budget and dependent range rounds.
    try {
      return await run(() => optional.action(result));
    } catch (error) {
      if (!(error instanceof RangeBudgetError)) throw error;
      return optional.unavailable(result);
    }
  }
  return {read, readMany, demand};
}
