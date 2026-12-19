import assert from 'node:assert/strict';
import test from 'node:test';
import {rangeDemand} from '../archive/range-demand.js';

const MiB = 1024 * 1024;

function cache() {
  const fetched = new Map();
  return {
    fetched,
    source: {read(start, length) {
      return [...fetched].some(([from, to]) => from <= start && to >= start + length)
        ? {start, length} : null;
    }},
    async ensure(spans) {
      for (const {start, end} of spans) fetched.set(start, end);
    },
  };
}

test('archive demand budgets successive reader misses within one operation', async () => {
  const size = 24 * MiB;
  const {fetched, source, ensure} = cache();
  const {read, demand} = rangeDemand(source, ensure);
  const item = (count) => {
    const output = [];
    for (let i = 0; i < count; i++) {
      const result = read(i * size, size);
      if (!result) throw Error('missing range');
      output.push(result);
    }
    return output;
  };
  await assert.rejects(demand(() => item(3)), /browser range budget/);
  assert.deepEqual([...fetched], [[0, size], [size, size * 2]]);
  assert.equal((await demand(() => item(3))).length, 3);
  assert.equal(fetched.get(size * 2), size * 3);
});

test('archive demand refuses a single oversized read before fetching', async () => {
  const {fetched, source, ensure} = cache();
  const {read, demand} = rangeDemand(source, ensure);
  await assert.rejects(demand(() => {
    if (!read(0, 33 * MiB)) throw Error('missing range');
  }), /browser range budget/);
  assert.equal(fetched.size, 0);
});

test('a trailing profile beyond 16 reads fits within the existing 128 rounds', async () => {
  const {fetched, source, ensure} = cache();
  const {read, demand} = rangeDemand(source, ensure);
  const icc = Uint8Array.of(4, 5, 6);
  const result = await demand(() => {
    for (let i = 0; i < 127; i++) {
      if (!read(i, 1)) throw Error('missing range');
    }
    return icc;
  });
  assert.deepEqual(result, icc);
  assert.equal(fetched.size, 127);
});

test('bounded read-ahead finishes a long header scan inside the selected entry', async () => {
  const {fetched, source, ensure} = cache();
  const {read, demand} = rangeDemand(source, ensure);
  const start = 1024;
  const end = start + 373 * 3600;
  const icc = Uint8Array.of(4, 5, 6);
  const decode = () => {
    for (let offset = start; offset < end; offset += 3600) {
      if (!read(offset, 1)) throw Error('missing header');
    }
    return icc;
  };
  assert.deepEqual(await demand(decode, {start, end}), icc);
  assert.ok(fetched.size < 40);
  assert.ok([...fetched].every(([from, to]) => from >= start && to <= end));
});

test('read-ahead retains the dependent-read cap for misses outside the selected entry', async () => {
  const {fetched, source, ensure} = cache();
  const {read, demand} = rangeDemand(source, ensure);
  await assert.rejects(demand(() => {
    for (let i = 0; i < 373; i++) {
      if (!read(i, 1)) throw Error('missing range');
    }
  }, {start: 400, end: 500}), /dependent-read budget/);
  assert.equal(fetched.size, 128);
});

test('read-ahead propagates a verification failure', async () => {
  const {source, ensure} = cache();
  const {read, demand} = rangeDemand(source, ensure);
  await assert.rejects(demand(() => {
    if (!read(0, 1)) throw Error('missing range');
    throw Error('file checksum mismatch');
  }, {start: 0, end: 100}), /file checksum mismatch/);
});
