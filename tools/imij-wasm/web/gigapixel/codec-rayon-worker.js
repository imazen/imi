// Dedicated coordinator worker for multi-threaded Rayon WASM whole-image decode.
// Requires crossOriginIsolated (COOP + COEP) and SharedArrayBuffer.
import {relaxedSimdSupported} from '../src/relaxed.js';

const params = new URLSearchParams(location.search);
const threads = Math.max(1, Number(params.get('threads') || 8));
const variant = relaxedSimdSupported() ? 'relaxed-threads' : 'threads';
const BITMAP_OPTS = { colorSpaceConversion: 'none', premultiplyAlpha: 'none' };

let decodeRgba, activeThreads = 1;
const ready = (async () => {
  if (!crossOriginIsolated) throw Error('Rayon WASM requires cross-origin isolation (SharedArrayBuffer)');
  const m = await import(`../dist/pkg-${variant}/imij.js`);
  decodeRgba = m.decodeRgba;
  await m.default();
  await m.initThreadPool(threads);
  activeThreads = typeof m.rayonThreads === 'function' ? m.rayonThreads() : threads;
  const info = { tier: m.simdTier(), variant, threads: activeThreads };
  postMessage({ type: 'ready', info });
  return info;
})().catch((error) => {
  postMessage({ type: 'ready-error', error: String(error?.message || error) });
  throw error;
});

onmessage = async ({ data }) => {
  try {
    await ready;
    const result = decodeRgba(new Uint8Array(data.bytes), activeThreads);
    if (data.keepPixels === false && typeof createImageBitmap === 'function') {
      const bitmap = await createImageBitmap(
        new ImageData(result.rgba, result.width, result.height),
        BITMAP_OPTS,
      );
      postMessage(
        { id: data.id, width: result.width, height: result.height, bitmap, threads: activeThreads, ms: result.ms },
        [bitmap],
      );
      return;
    }
    postMessage(
      { id: data.id, width: result.width, height: result.height, rgba: result.rgba, threads: activeThreads, ms: result.ms },
      [result.rgba.buffer],
    );
  } catch (error) {
    postMessage({ id: data.id, error: String(error?.message || error) });
  }
};
