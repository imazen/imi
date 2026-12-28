// ---- Measurement ----
// Error is measured on the 8-bit RGBA preview both images decode to (16-bit and float
// samples are toned to 8 bits for display first). PSNR covers R, G, B and alpha;
// SSIM is the mean over non-overlapping 8x8 windows of BT.601 luma.
export function compare(ref, dec, w, h) {
  if (!ref || !dec || ref.length !== dec.length) return null;
  let sq = 0,
    maxErr = 0;
  const n = w * h,
    ry = new Float32Array(n),
    dy = new Float32Array(n);
  for (let i = 0, o = 0; i < n; i++, o += 4) {
    for (let c = 0; c < 4; c++) {
      const d = ref[o + c] - dec[o + c];
      sq += d * d;
      const a = d < 0 ? -d : d;
      if (a > maxErr) maxErr = a;
    }
    ry[i] = 0.299 * ref[o] + 0.587 * ref[o + 1] + 0.114 * ref[o + 2];
    dy[i] = 0.299 * dec[o] + 0.587 * dec[o + 1] + 0.114 * dec[o + 2];
  }
  const psnr = sq === 0 ? Infinity : 10 * Math.log10((255 * 255) / (sq / (n * 4)));
  const C1 = (0.01 * 255) ** 2,
    C2 = (0.03 * 255) ** 2;
  let ssim = 0,
    windows = 0;
  for (let by = 0; by + 8 <= h; by += 8)
    for (let bx = 0; bx + 8 <= w; bx += 8) {
      let mx = 0,
        my = 0;
      for (let y = 0; y < 8; y++)
        for (let x = 0; x < 8; x++) {
          const k = (by + y) * w + bx + x;
          mx += ry[k];
          my += dy[k];
        }
      mx /= 64;
      my /= 64;
      let vx = 0,
        vy = 0,
        vxy = 0;
      for (let y = 0; y < 8; y++)
        for (let x = 0; x < 8; x++) {
          const k = (by + y) * w + bx + x;
          const a = ry[k] - mx,
            b = dy[k] - my;
          vx += a * a;
          vy += b * b;
          vxy += a * b;
        }
      vx /= 63;
      vy /= 63;
      vxy /= 63;
      ssim += ((2 * mx * my + C1) * (2 * vxy + C2)) / ((mx * mx + my * my + C1) * (vx + vy + C2));
      windows++;
    }
  return { psnr, ssim: windows ? ssim / windows : sq === 0 ? 1 : null, maxErr, exact: sq === 0 };
}

// Keep the fastest measurement at each byte count. Require a 3% time
// improvement to distinguish another point from clock and scheduling noise.
export function frontier(trials, best) {
  const eligible = trials.filter((t) => t.ok);
  const sorted = (eligible.length ? eligible : [...trials]).sort(
    (a, b) => a.r.bytes - b.r.bytes || a.r.decodeMs - b.r.decodeMs,
  );
  const points = [];
  for (const t of sorted) {
    if (!points.length || t.r.decodeMs < points.at(-1).r.decodeMs * 0.97) points.push(t);
  }
  if (best && !points.includes(best)) {
    const i = points.findIndex((t) => t.r.bytes === best.r.bytes);
    if (i >= 0) points[i] = best;
    else points.push(best);
  }
  return points;
}

export function chartData(points, wasm, native) {
  return points.flatMap(({ r }, index) => {
    const paths = [];
    for (const [enabled, type, ms] of [
      [wasm, 'WASM', r.decodeMs],
      [native, 'Browser', r.nativeMs],
    ]) {
      if (enabled && ms > 0) paths.push({ index, type, ms, speed: (r.w * r.h) / (1000 * ms), bytes: r.bytes });
    }
    return paths;
  });
}

export function cancelled(flag, message) {
  return message || !!(flag && Atomics.load(flag, 0));
}

export function progressText({ codec, phase, fraction, elapsed }) {
  return [codec.toUpperCase(), phase, Math.round(fraction * 100) + '%', (elapsed / 1000).toFixed(1) + ' s'].join(
    ' · ',
  );
}

export async function medianTime(run, reps, check) {
  const times = [];
  for (let i = 0; i <= reps; i++) {
    check();
    const start = performance.now();
    const result = await run();
    if (i) times.push(performance.now() - start);
    result?.close?.();
  }
  return times.sort((a, b) => a - b)[reps >> 1];
}
