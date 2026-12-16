// Interactive attention panel (the paper's appendix panel (d) with any Gaussian as the query). Data:
// data/attention/attention.{json,bin} from scripts/site/attention_export.py: final model, one test subject, all SAX
// slices given, clean Gaussians (t = 1); per layer and query the Gaussians that hold half of the attention.
// The panel's own styles travel with the script (a cached style.css can never leave it unstyled). One row of five
// layers at every width; on narrow screens the row scrolls sideways.
const STYLE = `
.attn-bar { display: flex; flex-wrap: wrap; gap: .6rem 1rem; align-items: center; justify-content: space-between; margin-bottom: .7rem; }
.attn-query { font: 600 .95rem/1.3 var(--sans, system-ui, sans-serif); color: var(--ink); }
.attn-picks { display: flex; gap: .4rem; flex-wrap: wrap; }
.attn-grid { display: grid; grid-template-columns: repeat(5, minmax(128px, 1fr)); gap: .7rem; overflow-x: auto; padding-bottom: .2rem; }
.attn-panel { margin: 0; text-align: center; min-width: 0; }
.attn-panel canvas { display: block; width: 100%; height: auto; aspect-ratio: 1; border: 1px solid var(--line); border-radius: 8px; touch-action: manipulation; }
.attn-layer { display: block; font: 600 .85rem/1.3 var(--sans, system-ui, sans-serif); color: var(--ink); margin-bottom: .3rem; }
.attn-med { display: block; margin-top: .3rem; font: .8rem/1.3 var(--sans, system-ui, sans-serif); color: var(--text); font-variant-numeric: tabular-nums; }
.attn-legend { display: flex; flex-wrap: wrap; gap: .4rem 1.1rem; justify-content: center; margin-top: .8rem; font: .8rem/1.3 var(--sans, system-ui, sans-serif); color: var(--text); }
.attn-legend i { display: inline-block; width: .7rem; height: .7rem; border-radius: 50%; margin-right: .35rem; vertical-align: -.05rem; }
.attn-legend i.ring { background: transparent; border: 1.5px solid var(--ink); }
.attn-legend .star { color: #E3141C; margin-right: .3rem; }
`;
if (!document.getElementById('attn-style')) {
  const s = document.createElement('style'); s.id = 'attn-style'; s.textContent = STYLE; document.head.appendChild(s);
}
const host = document.getElementById('attn');
if (host) init().catch((e) => { host.querySelector('.attn-grid').textContent = `Attention data unavailable (${e.message || e}).`; });

async function init() {
  const [M, buf] = await Promise.all([
    fetch('data/attention/attention.json').then((r) => r.json()),
    fetch('data/attention/attention.bin').then((r) => r.arrayBuffer()),
  ]);
  const N = M.n, E = M.entries, LAY = M.layers, COL = M.classes.colours, NAME = M.classes.names;
  const idx = new Uint16Array(buf, 0, E), wt = new Uint8Array(buf, 2 * E, E);
  const off = [];                                                       // start of (layer j, query q)
  let o = 0;
  for (let j = 0; j < LAY.length; j++) { off.push(new Int32Array(N + 1)); for (let q = 0; q < N; q++) { off[j][q] = o; o += M.counts[j][q]; } off[j][N] = o; }
  const xy = M.xy, lab = M.label;

  // the panel's view (as the paper): x-y of all centres, square around their extent
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (const [x, y] of xy) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
  const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2, half = (Math.max(x1 - x0, y1 - y0) / 2) * 1.03;

  // the three queries of the paper's figure: the Gaussian nearest to the centroid of each class
  const centroidQuery = (c) => {
    const ids = lab.map((l, i) => (l === c ? i : -1)).filter((i) => i >= 0);
    const mx = ids.reduce((s, i) => s + xy[i][0], 0) / ids.length, my = ids.reduce((s, i) => s + xy[i][1], 0) / ids.length;
    return ids.reduce((b, i) => (Math.hypot(xy[i][0] - mx, xy[i][1] - my) < Math.hypot(xy[b][0] - mx, xy[b][1] - my) ? i : b), ids[0]);
  };
  // (fallback only: the data carry the paper's three queries, nearest to the 3D centroids)
  let query = M.default_query, hover = -1;

  // the five panels
  const grid = host.querySelector('.attn-grid');
  grid.innerHTML = LAY.map((l) => `<figure class="attn-panel"><figcaption class="attn-layer">Layer ${l}</figcaption>
    <canvas width="440" height="440" role="img" aria-label="Layer ${l}: Gaussian centres, the query and the Gaussians holding half of its attention"></canvas>
    <span class="attn-med"></span></figure>`).join('');
  const canvases = [...grid.querySelectorAll('canvas')], meds = [...grid.querySelectorAll('.attn-med')];
  const legend = host.querySelector('.attn-legend');
  legend.innerHTML = [1, 2, 3, 0].map((c) => `<span><i style="background:${COL[c]}"></i>${NAME[c]}</span>`).join('') +
    '<span><b class="star">&#9733;</b>query</span><span><i class="ring"></i>half of its attention</span>';
  const qlabel = host.querySelector('.attn-query');
  const picks = host.querySelector('.attn-picks');
  picks.innerHTML = [[2, 'LV myocardium'], [1, 'LV blood pool'], [3, 'RV blood pool']].map(([c, n]) =>
    `<button type="button" class="btn small" data-c="${c}">${n}</button>`).join('');

  const css = () => { const s = getComputedStyle(document.documentElement); return { ink: s.getPropertyValue('--ink').trim() || '#222', bg: s.getPropertyValue('--bg').trim() || '#fff' }; };
  const toPx = (cv, x, y) => [((x - cx + half) / (2 * half)) * cv.width, (1 - (y - cy + half) / (2 * half)) * cv.height];

  function draw() {
    const { ink, bg } = css();
    LAY.forEach((l, j) => {
      const cv = canvases[j], g = cv.getContext('2d'), k = cv.width / 220;      // k: backing pixels per CSS-ish unit
      g.clearRect(0, 0, cv.width, cv.height);
      g.globalAlpha = 0.45;
      for (let i = 0; i < N; i++) { const [px, py] = toPx(cv, xy[i][0], xy[i][1]); g.fillStyle = COL[lab[i]]; g.beginPath(); g.arc(px, py, 1.5 * k, 0, 7); g.fill(); }
      g.globalAlpha = 1;
      const a = off[j][query], b = off[j][query + 1];
      g.lineWidth = 0.9 * k; g.strokeStyle = ink;
      for (let e = b - 1; e >= a; e--) {                                  // smallest first, largest on top
        const i = idx[e], w = wt[e] / 255, [px, py] = toPx(cv, xy[i][0], xy[i][1]);
        g.fillStyle = COL[lab[i]]; g.beginPath(); g.arc(px, py, (1.8 + 4.4 * Math.sqrt(w)) * k, 0, 7); g.fill(); g.stroke();
      }
      if (hover >= 0 && hover !== query) {                                // the Gaussian under the pointer
        const [px, py] = toPx(cv, xy[hover][0], xy[hover][1]);
        g.lineWidth = 1.6 * k; g.strokeStyle = ink; g.beginPath(); g.arc(px, py, 6 * k, 0, 7); g.stroke();
      }
      star(g, ...toPx(cv, xy[query][0], xy[query][1]), 7.5 * k, bg);
      meds[j].textContent = `median ${Math.round(M.median_mm[j][query])} mm`;
    });
    qlabel.textContent = `Query: a Gaussian in the ${NAME[lab[query]] === 'background' ? 'background' : NAME[lab[query]]}`;
  }
  function star(g, x, y, r, edge) {
    g.beginPath();
    for (let i = 0; i < 10; i++) { const a = -Math.PI / 2 + (i * Math.PI) / 5, rr = i % 2 ? r * 0.45 : r; g.lineTo(x + rr * Math.cos(a), y + rr * Math.sin(a)); }
    g.closePath(); g.fillStyle = '#E3141C'; g.fill(); g.lineWidth = r * 0.16; g.strokeStyle = edge; g.stroke();
  }
  function nearest(cv, ev) {                                              // the Gaussian under the pointer (or -1)
    const r = cv.getBoundingClientRect(), mx = ((ev.clientX - r.left) / r.width) * cv.width, my = ((ev.clientY - r.top) / r.height) * cv.height;
    let best = -1, bd = (10 * cv.width) / r.width;                        // within 10 CSS pixels
    for (let i = 0; i < N; i++) { const [px, py] = toPx(cv, xy[i][0], xy[i][1]); const d = Math.hypot(px - mx, py - my); if (d < bd) { bd = d; best = i; } }
    return best;
  }
  let raf = 0;
  const redraw = () => { if (!raf) raf = requestAnimationFrame(() => { raf = 0; draw(); }); };
  canvases.forEach((cv) => {
    cv.addEventListener('pointermove', (ev) => { const h = nearest(cv, ev); cv.style.cursor = h >= 0 ? 'pointer' : 'default'; if (h !== hover) { hover = h; redraw(); } });
    cv.addEventListener('pointerleave', () => { hover = -1; redraw(); });
    cv.addEventListener('click', (ev) => { const h = nearest(cv, ev); if (h >= 0) { query = h; draw(); } });
  });
  picks.addEventListener('click', (ev) => { const b = ev.target.closest('button'); if (!b) return;
    query = M.paper_queries ? M.paper_queries[NAME[Number(b.dataset.c)]] : centroidQuery(Number(b.dataset.c)); draw(); });
  window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', redraw);
  draw();
}
