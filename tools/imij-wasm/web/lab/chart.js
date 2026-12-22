import { chartData, frontier } from './model.js';

export function renderPoints(trials, best, selected, peers, locked, load) {
  const byId = (id) => document.getElementById(id);
  const svg = byId('plot');
  const list = byId('points');
  const imi = frontier(trials, best);
  const extra = selected && !selected.r.codec && !imi.includes(selected) ? [selected] : [];
  const points = [...imi, ...extra, ...peers];
  const labels = points.map(({ r }, i) => {
    if (r.codec) return r.codec.toUpperCase() + (r.exact ? ' lossless' : ' Q' + r.quality);
    if (i >= imi.length || !best) return 'IMI #' + (trials.indexOf(points[i]) + 1);
    if (i === 0) return 'IMI Smallest';
    if (i === imi.length - 1) return 'IMI Fastest';
    if (i === Math.floor(imi.length / 2)) return 'IMI Balanced';
    return 'IMI #' + (trials.indexOf(imi[i]) + 1);
  });
  list.replaceChildren();
  if (!points.length) list.textContent = 'Encode once or use Auto-optimize to find operating points.';
  points.forEach((p, i) => {
    const { r } = p;
    const button = document.createElement('button');
    button.type = 'button';
    button.disabled = locked;
    button.dataset.codec = r.codec || 'imi';
    button.style.color = 'var(--codec-' + button.dataset.codec + ')';
    button.setAttribute('aria-pressed', String(selected === p));
    button.textContent =
      labels[i] +
      ' · ' +
      (r.bytes / 1000).toFixed(1) +
      ' kB · ' +
      ((r.w * r.h) / (1000 * r.decodeMs)).toFixed(1) +
      ' MP/s';
    button.title = r.codec && !r.nativeMs ? 'Browser decoder unavailable' : labels[i];
    button.onclick = () => load(p);
    list.append(button);
  });

  const data = chartData(points, byId('wasm').checked, byId('native').checked);
  const width = svg.clientWidth || 400,
    height = svg.clientHeight || 190;
  // A lossless anchor can be an order of magnitude larger than the
  // matched lossy files. Give the smaller points room for hit testing.
  const sizes = data.map((p) => p.bytes);
  const maxX = Math.max(1, ...sizes) * 1.06;
  const minX = Math.min(...sizes) * 0.95;
  const logSize = maxX / minX > 5;
  const xFraction = (b) => (logSize ? Math.log(b / minX) / Math.log(maxX / minX) : b / maxX);
  const tick = (f) => (logSize ? minX * (maxX / minX) ** f : maxX * f);
  const maxY = Math.max(1, ...data.map((p) => p.speed)) * 1.1;
  const x = (b) => 44 + xFraction(b) * (width - 66),
    y = (s) => height - 30 - (s / maxY) * (height - 50);
  svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
  let html = '<text x="6" y="13">MP/s ↑</text>';
  for (let i = 0; i <= 4; i++) {
    const s = (maxY * i) / 4,
      b = tick(i / 4);
    html += `<line x1="44" x2="${width - 14}" y1="${y(s)}" y2="${y(s)}"/>
      <text x="39" y="${y(s) + 3}" text-anchor="end">${s.toFixed(1)}</text>
      <text x="${x(b)}" y="${height - 13}" text-anchor="middle">${(b / 1000).toFixed(1)}</text>`;
  }
  html += '<text x="6" y="' + (height - 13) + '">kB</text>';
  if (logSize) html += '<text x="' + (width - 12) + '" y="13" text-anchor="end">Log size</text>';
  const marks = [];
  for (const { index, type, ms, speed, bytes } of data) {
    const r = points[index].r,
      color = 'var(--codec-' + (r.codec || 'imi') + ')';
    const cx = x(bytes),
      cy = y(speed);
    const pair = data.find((d) => d.index === index && d.type !== type);
    if (pair && type === 'WASM')
      html += `<line x1="${cx}" x2="${cx}" y1="${cy}" y2="${y(pair.speed)}" style="stroke:${color};opacity:.55"/>`;
    const title = `${labels[index]} · ${bytes} B · ${r.bpp.toFixed(2)} bpp · ${type} ${speed.toFixed(2)} MP/s · ${ms.toFixed(3)} ms`;
    if (points[index] === selected)
      html += `<circle cx="${cx}" cy="${cy}" r="11" stroke="var(--ink)" fill="none" opacity=".65" pointer-events="none"/>`;
    marks.push(
      `<circle data-index="${index}" data-path="${type}" role="button" tabindex="${locked ? -1 : 0}" aria-label="${title}" cx="${cx}" cy="${cy}" r="${type === 'WASM' ? 5 : 8}" stroke="${color}" stroke-width="2" fill="${type === 'WASM' ? color : 'transparent'}"><title>${title}</title></circle>`,
    );
  }
  svg.innerHTML = html + marks.join('');
  svg.onclick = (e) => {
    if (!locked && e.target.dataset.index != null) load(points[e.target.dataset.index]);
  };
  svg.onkeydown = (e) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      svg.onclick(e);
    }
  };
}
