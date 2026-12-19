import assert from 'node:assert/strict';
import test from 'node:test';
import {rangeDemand} from '../archive/range-demand.js';

const MiB = 1024 * 1024;

function cache() {
  const fetched = new Map();
  return {
    fetched,
    source: {read(start, length) {
      return fetched.get(start) === start + length ? {start, length} : null;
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

function readHeaderChain(read, count) {
  for (let i = 0; i < count; i++) {
    if (!read(i, 1)) throw Error('missing range');
  }
}

test('primary pixels remain available after an over-budget ICC search', async () => {
  const {fetched, source, ensure} = cache();
  const {read, demand} = rangeDemand(source, ensure);
  const pixels = Uint8Array.of(1, 2, 3);
  const result = await demand(() => {
    readHeaderChain(read, 4);
    return {pixels, cicp: [2, 2, 0, true]};
  }, {
    action: () => readHeaderChain(read, 373),
    unavailable: exact => ({...exact, iccStatus: 'unavailable'}),
  });
  assert.deepEqual(result, {pixels, cicp: [2, 2, 0, true], iccStatus: 'unavailable'});
  assert.equal(fetched.size, 128);
});

test('trailing ICC discovery can use more than 16 reads within the shared 128-step budget', async () => {
  const {fetched, source, ensure} = cache();
  const {read, demand} = rangeDemand(source, ensure);
  const pixels = Uint8Array.of(1, 2, 3);
  const icc = Uint8Array.of(4, 5, 6);
  const result = await demand(() => {
    readHeaderChain(read, 4);
    return {pixels};
  }, {
    action: exact => {
      readHeaderChain(read, 127);
      return {...exact, icc};
    },
    unavailable: () => assert.fail('trailing ICC fits in the shared budget'),
  });
  assert.deepEqual(result, {pixels, icc});
  assert.equal(fetched.size, 127);
});

test('optional ICC discovery shares the remaining byte budget', async () => {
  const {fetched, source, ensure} = cache();
  const {read, demand} = rangeDemand(source, ensure);
  const result = await demand(() => {
    if (!read(0, 32 * MiB) || !read(32 * MiB, 24 * MiB)) throw Error('missing range');
    return {pixels: Uint8Array.of(1)};
  }, {
    action: () => {
      if (!read(56 * MiB, 16 * MiB)) throw Error('missing range');
      assert.fail('ICC request must not consume a separate byte budget');
    },
    unavailable: exact => ({...exact, iccStatus: 'unavailable'}),
  });
  assert.deepEqual(result, {pixels: Uint8Array.of(1), iccStatus: 'unavailable'});
  assert.equal(fetched.size, 2);
});

test('optional ICC discovery propagates a verification failure', async () => {
  const {source, ensure} = cache();
  const {read, demand} = rangeDemand(source, ensure);
  await assert.rejects(demand(() => ({pixels: Uint8Array.of(1)}), {
    action: () => {
      if (!read(0, 1)) throw Error('missing range');
      throw Error('file checksum mismatch');
    },
    unavailable: () => assert.fail('checksum errors must reach the caller'),
  }), /file checksum mismatch/);
});
