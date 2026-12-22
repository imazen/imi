import test from 'node:test';
import assert from 'node:assert/strict';
import { cancelled, chartData, compare, frontier, medianTime, progressText } from '../lab/model.js';

function trial(bytes, decodeMs, ok = true) {
  return { ok, r: { bytes, decodeMs, w: 500, h: 200 } };
}

test('frontier removes misses, dominated settings and timing noise', () => {
  const small = trial(100, 10),
    fast = trial(150, 5);
  const raw = [fast, trial(50, 1, false), trial(100, 11), small, trial(103, 9.9), trial(140, 12)];
  assert.deepEqual(frontier(raw, small), [small, fast]);
  assert.equal(raw[0], fast);
  assert.deepEqual(frontier([], null), []);
  assert.deepEqual(frontier([raw[1]], null), [raw[1]]);
});

test('chart uses the same bytes for both decoders and omits missing browser measurements', () => {
  const a = trial(100, 2),
    b = trial(200, 4);
  b.r.nativeMs = 1;
  const points = chartData([a, b], true, true);
  assert.deepEqual(
    points.map((p) => [p.bytes, p.speed]),
    [
      [100, 50],
      [200, 25],
      [200, 100],
    ],
  );
  assert.deepEqual(chartData([a, b], false, true), [points[2]]);
  assert.deepEqual(chartData([a, b], true, false), points.slice(0, 2));
});

test('shared and message cancellation stop timing between runs', async () => {
  const flag = new Int32Array(new SharedArrayBuffer(4));
  assert.equal(cancelled(flag, false), false);
  let closed = 0;
  await assert.rejects(
    medianTime(
      () => ({
        close() {
          closed++;
          Atomics.store(flag, 0, 1);
        },
      }),
      5,
      () => {
        if (cancelled(flag, false)) throw Error('Cancelled');
      },
    ),
    /Cancelled/,
  );
  assert.equal(closed, 1);
  assert.equal(cancelled(null, true), true);
  assert.equal(
    progressText({ codec: 'png', phase: 'Encoding', fraction: 0.55, elapsed: 2345 }),
    'PNG · Encoding · 55% · 2.3 s',
  );
});

test('quality includes alpha in exactness and PSNR, SSIM uses luma', () => {
  const ref = new Uint8Array(256),
    dec = ref.slice();
  assert.equal(compare(ref, dec, 8, 8).exact, true);
  dec[3] = 255;
  const q = compare(ref, dec, 8, 8);
  assert.equal(q.exact, false);
  assert.equal(q.psnr, 10 * Math.log10(256));
  assert.equal(q.ssim, 1);
});
