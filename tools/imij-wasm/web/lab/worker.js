import { compare, cancelled, medianTime } from './model.js';

let flag,
  stopped = false;
globalThis.labCancelled = () => cancelled(flag, stopped);
function check() {
  if (labCancelled()) throw new DOMException('Cancelled', 'AbortError');
}
async function boundary() {
  if (!flag) await new Promise((resolve) => setTimeout(resolve, 0));
  check();
}

self.onmessage = async ({ data }) => {
  if (data.stop) {
    stopped = true;
    return;
  }
  flag = data.flag;
  try {
    if (data.imi) {
      const simd = await import('../dist/pkg-simd/imij.js');
      await simd.default();
      let last;
      const ms = await medianTime(
        () => {
          last = simd.decodeRgba(data.imi, 1).rgba;
        },
        data.reps,
        check,
      );
      if (last.length !== data.rgba.length || last.some((v, i) => v !== data.rgba[i])) {
        throw Error('The SIMD decoder and WASI preview disagree');
      }
      postMessage({ ms });
    } else {
      await compareCodecs(data);
      postMessage({ done: true });
    }
  } catch (e) {
    postMessage({ done: true, cancelled: labCancelled(), error: e.message });
  }
};

async function compareCodecs({ rgba, w, h, lossless, metric, target }) {
  const start = performance.now();
  const api = await import('../dist/pkg-compare/imij.js');
  await api.default();
  const codecs = lossless ? ['png', 'webp', 'jxl', 'avif'] : ['png', 'jpeg', 'webp', 'jxl', 'avif'];
  const plan = codecs.map((codec) => ({ codec, probes: lossless || codec === 'png' ? 1 : 6 }));
  const progress = new api.LabProgress(
    codecs,
    Uint32Array.from(plan, (p) => p.probes * 2 + 2),
  );
  try {
    for (const [index, { codec, probes }] of plan.entries()) {
      await boundary();
      let remaining = probes * 2 + 2;
      function report(phase, count = 1) {
        remaining -= count;
        postMessage({
          codec,
          phase,
          fraction: progress.advance(index, count),
          elapsed: performance.now() - start,
        });
      }
      try {
        report('Loading codec', 0);
        const engine = codec === 'avif' ? await import('../dist/pkg-compare-avif/imij.js') : api;
        if (engine !== api) await engine.default();
        const exact = probes === 1;
        if (codec === 'jpeg' && rgba.some((b, i) => i % 4 === 3 && b !== 255))
          throw Error('JPEG cannot preserve alpha');
        let lo = 1,
          hi = 100,
          best;
        report('Searching quality', 0);
        for (let i = 0; i < probes; i++) {
          await boundary();
          const quality = exact ? 100 : Math.round((lo + hi) / 2);
          report(exact ? 'Encoding lossless' : 'Encoding Q' + quality, 0);
          const t = performance.now();
          const bytes = engine.lab_encode(codec, rgba, w, h, quality, exact);
          const encodeMs = performance.now() - t;
          report('Checking quality');
          await boundary();
          const pixels = engine.lab_decode(codec, bytes);
          const q = compare(rgba, pixels, w, h);
          if (!q || (exact && !q.exact)) throw Error('Pixel verification failed');
          const score = q[metric];
          if (score == null) throw Error('Metric unavailable at this size');
          const distance = score === target ? 0 : target === Infinity ? 1 / score : Math.abs(score - target);
          if (!best || distance < best.distance) best = { distance, quality, bytes, encodeMs, rgba: pixels, q };
          if (score < target) lo = quality;
          else hi = quality;
          report('Searching quality');
        }
        await boundary();
        report('Timing WASM decode', 0);
        const decodeMs = await medianTime(() => engine.lab_decode(codec, best.bytes), 5, check);
        report('Timing browser decode');
        await boundary();
        let nativeMs = null;
        try {
          nativeMs = await medianTime(
            () => createImageBitmap(new Blob([best.bytes], { type: 'image/' + codec })),
            5,
            check,
          );
        } catch {
          check();
        }
        report('Measured');
        const { bytes, ...result } = best;
        postMessage(
          { point: { ...result, bytes: bytes.length, codec, exact, decodeMs, nativeMs, decodeReps: 5 } },
          [result.rgba.buffer],
        );
      } catch (e) {
        check();
        report('Unavailable', remaining);
        postMessage({ warning: codec.toUpperCase() + ' · ' + e.message });
      }
    }
  } finally {
    progress.finish(labCancelled());
    progress.free();
  }
}
