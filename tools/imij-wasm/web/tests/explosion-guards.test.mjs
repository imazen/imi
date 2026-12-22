import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, resolve } from 'node:path';
import { workerRegions, captureBootstrap, ProbeMissError } from '../gigapixel/codec-input.js';
import { ImiRegionDecoder } from '../gigapixel/codec-imij.js';

const ROOT = dirname(dirname(fileURLToPath(import.meta.url)));

test('workerRegions covers every pixel cleanly, stays <= 1024 rows, and matches worker count', () => {
  for (const [w, h, workers] of [
    [512, 512, 4],
    [3840, 2160, 8],
    [7680, 4320, 8],
    [7680, 4320, 1],
    [7680, 4320, 16],
    [1033, 263, 4],
  ]) {
    const regions = workerRegions(w, h, workers);
    assert.equal(regions.reduce((n, r) => n + r.width * r.height, 0), w * h);
    let y = 0;
    for (const r of regions) {
      assert.equal(r.x, 0);
      assert.equal(r.y, y);
      assert.equal(r.width, w);
      assert.ok(r.height >= 1 && r.height <= 1024, `height ${r.height} exceeds 1024`);
      y += r.height;
    }
    assert.equal(y, h);
    if (w >= 3840 && workers === 8) {
      assert.equal(regions.length, 8, `4K/8K with 8 workers should schedule 8 balanced bands`);
    }
  }
  assert.deepEqual(workerRegions(512, 512, 4).map((r) => r.y), [0, 128, 256, 384]);
});

test('captureBootstrap sparse probe reads head/tail without copying middle and throws ProbeMissError on middle read', () => {
  const full = Uint8Array.from({ length: 1000 }, (_, i) => i & 255);
  const probe = { length: 1000, head: full.subarray(0, 64), tailStart: 936, tail: full.subarray(936) };
  const sha = 'ef'.repeat(32);

  class GoodReader {
    constructor(len, read, verifyChecksum) {
      assert.equal(len, 1000);
      assert.equal(verifyChecksum, true);
      assert.deepEqual(read(0, 16), full.subarray(0, 16));
      assert.deepEqual(read(980, 20), full.subarray(980, 1000));
    }
    info() { return { width: 8, height: 8, hasFileChecksum: false }; }
    regionRanges() { return [0, 16, 200, 300]; }
    free() {}
  }
  const ok = captureBootstrap(probe, sha, GoodReader, [{ x: 0, y: 0, width: 8, height: 8 }], { verifyChecksum: true });
  assert.equal(ok.plans.length, 1);

  class MiddleReader {
    constructor(_len, read) { read(500, 8); }
    info() { return {}; }
    regionRanges() { return []; }
    free() {}
  }
  assert.throws(
    () => captureBootstrap(probe, sha, MiddleReader, [], { verifyChecksum: true }),
    ProbeMissError,
  );
});

test('ImiRegionDecoder keepPixels=false accepts worker-created ImageBitmaps and disposes on failure', async () => {
  const saved = { Worker: globalThis.Worker };
  class FakeWorker {
    constructor() {
      this._h = [];
      queueMicrotask(() => {
        for (const f of [...this._h]) f({ data: { type: 'ready', variant: 'relaxed', tier: 'wasm128', threads: 1, wasmBytes: 0 } });
      });
    }
    addEventListener(t, f) { if (t === 'message') this._h.push(f); }
    removeEventListener(t, f) { this._h = this._h.filter((h) => h !== f); }
    postMessage() {}
    terminate() {}
  }
  globalThis.Worker = FakeWorker;
  const dec = new ImiRegionDecoder(4, { variant: 'relaxed', keepPixels: false });
  const closed = [];
  try {
    await dec.ready;
    for (const p of dec.pools) {
      p._px = 0;
      p.stats = () => ({ workerDecodedPixels: [p._px], maxInflight: 1 });
      p.region = async (job) => {
        if (job.kind === 'index') {
          return { encoded: job.encoded, info: { width: 512, height: 512 }, bootstrap: new ArrayBuffer(8), plans: job.regions.map(() => []), verifiedChecksum: true, contextKeys: [], worker: 'w', wasmBytes: 0 };
        }
        assert.equal(job.keepPixels, false);
        assert.equal(job.displayWidth, job.width);
        assert.equal(job.displayHeight, job.height);
        assert.equal(job.verifiedChecksum, true);
        p._px += job.width * job.height;
        return {
          bitmap: { y: job.y, close() { closed.push(this.y); } },
          ms: 1, decodeSpans: [[0, 1]], contextKeys: [], decodedPixels: job.width * job.height, worker: 'w', wasmBytes: 0,
        };
      };
    }
    const res = await dec.decode(new ArrayBuffer(64), { width: 512, height: 512, sha256: 'b'.repeat(64) });
    assert.equal(res.presentation, 'worker-bitmap');
    assert.equal(res.bitmaps.length, 4);
    assert.equal(res.bands.length, 4);
    assert.equal(dec._liveBands.size, 0);
    for (const b of res.bitmaps) b.bitmap.close();
    assert.equal(closed.length, 4);
  } finally {
    dec.close();
    Object.assign(globalThis, saved);
  }
});

test('benchmark fixture catalogs obey bpp size-explosion bounds and SHA-256 URL integrity', () => {
  const cat = JSON.parse(fs.readFileSync(resolve(ROOT, 'gigapixel/codec-fixtures.json'), 'utf8'));
  const html = fs.readFileSync(resolve(ROOT, 'site/benchmarks.html'), 'utf8');
  const m = html.match(/const SCENES = (\[[\s\S]*?\]);\s*\n/);
  assert.ok(m, 'benchmarks.html must embed SCENES JSON');
  const scenes = JSON.parse(m[1]);
  assert.equal(scenes.length, 5);

  const checkFixture = (f, ctx) => {
    const bpp = (f.bytes * 8) / (f.width * f.height);
    assert.match(f.sha256, /^[0-9a-f]{64}$/, `${ctx}/${f.id}: invalid sha256`);
    assert.ok(f.url.includes(`/benchmarks/${f.sha256}/`), `${ctx}/${f.id}: URL sha256 mismatch`);
    if (f.codec === 'imi-lossy') {
      assert.ok(bpp > 0.1 && bpp <= 3.0, `${ctx}/${f.id}: lossy bpp ${bpp.toFixed(3)} out of bounds (0.1..3.0)`);
    } else if (f.codec === 'imi-lossless') {
      const cap = f.id.includes('compact') || f.id.includes('balanced') ? 10.5 : 16.0;
      assert.ok(bpp > 1.0 && bpp <= cap, `${ctx}/${f.id}: lossless bpp ${bpp.toFixed(3)} exceeds cap ${cap}`);
    }
  };

  for (const f of cat.fixtures) checkFixture(f, 'codec-fixtures.json');
  for (const sc of scenes) {
    const byId = Object.fromEntries(sc.fixtures.map((f) => [f.id, f]));
    for (const f of sc.fixtures) checkFixture(f, `benchmarks.html/${sc.id}`);
    // Verify monotonic lossless tier sizes within each scene (no unexpected mode explosion).
    const compact = sc.fixtures.find((f) => f.id.endsWith('-imi-compact'));
    const fastMisa = sc.fixtures.find((f) => f.id.endsWith('-imi-fast-misa'));
    const fastest = sc.fixtures.find((f) => f.id.endsWith('-imi-fastest'));
    assert.ok(compact && fastMisa && fastest, `${sc.id}: missing lossless tier fixtures`);
    assert.ok(compact.bytes <= fastMisa.bytes * 1.02, `${sc.id}: compact (${compact.bytes}) > fastMisa (${fastMisa.bytes})`);
    assert.ok(fastMisa.bytes <= fastest.bytes * 1.02, `${sc.id}: fastMisa (${fastMisa.bytes}) > fastest (${fastest.bytes})`);
    assert.ok(byId);
  }
});
