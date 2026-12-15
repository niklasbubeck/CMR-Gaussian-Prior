// Project page: the race, the rendering-loss weight knob and the results table. All data in docs/data.

// The example exam: one UK Biobank test subject.
const D = 'data/ukbb/';
const RD = 'data/race_ukbb/';
const $ = (id) => document.getElementById(id);
const fmt = (v, d = 2) => (v == null || Number.isNaN(v) ? '–' : Number(v).toFixed(d));

const [meta, sweep, table1, sparse] = await Promise.all([
  fetch(D + 'meta.json').then((r) => r.json()),
  fetch('data/sweep.json').then((r) => r.json()),
  fetch('data/table1.json').then((r) => r.json()),
  fetch('data/sparsity.json').then((r) => r.json()),
]);


/* ------------------------------------------------------------------------------- 0. the race: fitting vs sampling */
async function race() {
  // rows: data/race_ukbb/index.json lists them (one folder per row)
  let subs;
  try { subs = (await fetch(RD + 'index.json').then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); })).subjects; }
  catch { subs = [{ key: '' }]; }
  const LAX = ['2ch', '3ch', '4ch'];
  const ALL = ['meta', 'fit', 'calid', 'ours'];                   // implicit, explicit, densification, ours
  const load = (key, src, into) => new Promise((ok) => { const im = new Image(); im.onload = ok; im.onerror = ok; im.src = src; into[key] = im; });
  const rows = await Promise.all(subs.map(async (s, k) => {
    const dir = s.key ? `${RD}${s.key}/` : RD;
    const R = await fetch(dir + 'race.json').then((r) => r.json());
    const hasGt = (v) => (R.gt || ['withheld', 'given']).includes(v);
    const sheets = {}, gts = {};
    const ms = ALL.filter((m) => R.methods[m]);
    await Promise.all([...ms.flatMap((m) => R.views.map((n) => load(`${m}_${n}`, `${dir}${R.methods[m].sheets[n].file}`, sheets))),
      ...R.views.filter(hasGt).map((n) => load(n, `${dir}gt_${n}.png`, gts))]);
    return { s, k, R, hasGt, sheets, gts, end: Object.fromEntries(ms.map((m) => [m, R.methods[m].frames.at(-1).t])) };
  }));
  const order = ALL.filter((m) => rows.every((r) => r.R.methods[m]));

  // one row per subject: the methods (family, name) and the acquired images
  const LANE = { meta: ['Implicit', 'Meta-learned SIREN'], fit: ['Explicit', 'Gaussian fitting'], calid: ['Densification', 'CaLID'],
                 ours: ['Generative', 'Ours'] };
  const host = $('race-rows');
  host.innerHTML = rows.map(({ k }) => `<div class="race-row">${subs.length > 1 ? `<h3 class="race-subject">Subject ${k + 1}</h3>` : ''}
    <div class="race-grid" style="--lanes: ${order.length + 1}">${order.map((m) => `<figure class="lane${m === 'ours' ? ' ours' : ''}" data-m="${m}">
      <figcaption class="lane-head"><small>${LANE[m][0]}</small>${LANE[m][1]}</figcaption>
      <div class="lane-img"><canvas width="840" height="720"></canvas><span class="lane-note" hidden></span></div>
      <div class="lane-stats"><span class="row"><span class="clock">0.00 s</span></span><span class="status"></span>
        <span class="bar"><i></i></span></div></figure>`).join('')}
      <figure class="lane ref"><figcaption class="lane-head"><small>Reference</small>Acquired</figcaption>
      <div class="lane-img"><canvas class="gt" width="840" height="720" role="img" aria-label="Acquired images: the seen and the withheld SAX slice and the 2CH, 3CH and 4CH long-axis views"></canvas></div></figure></div></div>`).join('');
  rows.forEach((row) => {
    row.el = host.children[row.k];
    row.lanes = Object.fromEntries(order.map((m) => [m, row.el.querySelector(`.lane[data-m="${m}"]`)]));
  });

  // panel without black space (840 x 720): left the seen and the withheld SAX slice as squares (the square inside the
  // sampling disc), right the 2CH / 3CH / 4CH views as 2:1 tiles (each band rotated level and cropped to its
  // rectangle). The crop of a view comes from its region mask (the alpha of the images), the same for every lane.
  const PW = 840, PH = 720;
  const TILES = [['given', 0, 0, 360, 360], ['withheld', 0, 360, 360, 360], ['2ch', 360, 0, 480, 240], ['3ch', 360, 240, 480, 240], ['4ch', 360, 480, 480, 240]];
  const NAMES = { withheld: 'withheld SAX', given: 'seen SAX' };
  function regionOf(img, sx, sy, sw, sh, disc) {
    const c = document.createElement('canvas'); c.width = sw; c.height = sh;
    const g = c.getContext('2d'); g.drawImage(img, sx, sy, sw, sh, 0, 0, sw, sh);
    const a = g.getImageData(0, 0, sw, sh).data, P = [];
    for (let y = 0; y < sh; y++) for (let x = 0; x < sw; x++) if (a[(y * sw + x) * 4 + 3] > 127) P.push([x + 0.5, y + 0.5]);
    if (!P.length) return null;
    const mx = P.reduce((s, p) => s + p[0], 0) / P.length, my = P.reduce((s, p) => s + p[1], 0) / P.length;
    let xx = 0, xy = 0, yy = 0;
    for (const [x, y] of P) { xx += (x - mx) ** 2; xy += (x - mx) * (y - my); yy += (y - my) ** 2; }
    let th = disc ? 0 : 0.5 * Math.atan2(2 * xy, xx - yy);                // major axis of the region
    let ux = Math.cos(th), uy = Math.sin(th);
    if (ux < 0) { ux = -ux; uy = -uy; th = Math.atan2(uy, ux); }
    let u0 = Infinity, u1 = -Infinity, v0 = Infinity, v1 = -Infinity;
    for (const [x, y] of P) { const u = (x - mx) * ux + (y - my) * uy, v = -(x - mx) * uy + (y - my) * ux;
      u0 = Math.min(u0, u); u1 = Math.max(u1, u); v0 = Math.min(v0, v); v1 = Math.max(v1, v); }
    const cu = (u0 + u1) / 2, cv = (v0 + v1) / 2;
    const cx = mx + cu * ux - cv * uy, cy = my + cu * uy + cv * ux;       // centre of the oriented box
    const k = disc ? Math.SQRT1_2 * 0.98 : 0.97;                          // the square inside the disc; a small inset
    return { cx, cy, th, lu: (u1 - u0) * k, lv: (v1 - v0) * k };
  }
  rows.forEach((row) => {
    row.geo = {};
    for (const v of row.R.views) {
      const q = row.R.methods.ours.sheets[v];
      row.geo[v] = regionOf(row.sheets[`ours_${v}`], 0, 0, q.w, q.h, v === 'given' || v === 'withheld');
    }
  });
  function drawView(g, im, sx, sy, sw, sh, geo, x, y, w, h) {
    g.save(); g.beginPath(); g.rect(x, y, w, h); g.clip();
    if (!geo) { const s = Math.min(w / sw, h / sh); g.drawImage(im, sx, sy, sw, sh, x + (w - sw * s) / 2, y + (h - sh * s) / 2, sw * s, sh * s); g.restore(); return; }
    const s = Math.max(w / geo.lu, h / geo.lv);                          // cover the tile: no black space
    g.translate(x + w / 2, y + h / 2); g.scale(s, s); g.rotate(-geo.th); g.translate(-geo.cx, -geo.cy);
    g.drawImage(im, sx, sy, sw, sh, 0, 0, sw, sh);
    g.restore();
  }
  // scores: the snapshot's PSNR per view (psnr_<view>, against the acquired image), drawn in yellow top right
  function mosaic(cv, blit, scores) {
    const g = cv.getContext('2d');
    g.fillStyle = '#000'; g.fillRect(0, 0, cv.width, cv.height);
    g.imageSmoothingEnabled = true; g.imageSmoothingQuality = 'high';
    for (const [view, x0, y0, w0, h0] of TILES) {
      const x = x0 + 1.5, y = y0 + 1.5, w = w0 - 3, h = h0 - 3;           // 3 px seams between the tiles
      blit(g, view, x, y, w, h);
      const v = scores ? scores[`psnr_${view}`] : null;
      if (v != null) {
        const txt = `${v.toFixed(1)} dB`, fp = 34;
        g.font = `700 ${fp}px "IBM Plex Sans", system-ui, sans-serif`;
        const pw = g.measureText(txt).width;
        g.fillStyle = 'rgba(0, 0, 0, 0.6)'; g.fillRect(x + w - pw - 24, y + 8, pw + 16, fp + 10);
        g.fillStyle = '#FFD400'; g.fillText(txt, x + w - pw - 16, y + fp + 9);
      }
      const label = NAMES[view] || view.toUpperCase();
      const fs = 30;
      g.font = `600 ${fs}px "IBM Plex Sans", system-ui, sans-serif`;
      const tw = g.measureText(label).width;
      g.fillStyle = 'rgba(0, 0, 0, 0.6)'; g.fillRect(x + 8, y + h - fs - 16, tw + 16, fs + 9);
      g.fillStyle = '#E6EEF6'; g.fillText(label, x + 16, y + h - 15);
    }
  }
  const blitFrame = (row, m, i) => (g, view, x, y, w, h) => {
    const q = row.R.methods[m].sheets[view];
    if (i < 0 || !q) return;
    const r = Math.floor(i / q.cols), c = i % q.cols;
    drawView(g, row.sheets[`${m}_${view}`], c * q.w, r * q.h, q.w, q.h, row.geo[view], x, y, w, h);
  };
  const blitGt = (row) => (g, view, x, y, w, h) => {
    const im = row.gts[view];
    if (im && im.naturalWidth) return drawView(g, im, 0, 0, im.naturalWidth, im.naturalHeight, row.geo[view], x, y, w, h);
    g.fillStyle = '#7d8896'; g.font = '500 34px "IBM Plex Sans", system-ui, sans-serif';
    g.textAlign = 'center'; g.fillText('not acquired', x + w / 2, y + h / 2 + 10); g.textAlign = 'start';
  };

  // one clock for all rows; marks: when each method is done (the range over the subjects)
  const T = Math.max(...rows.flatMap((r) => Object.values(r.end))) + 0.3;
  const scrub = $('race-scrub'); scrub.max = T.toFixed(2);
  const marks = $('race-marks');
  const fmtS = (v) => (v < 1 ? v.toFixed(2) : v.toFixed(1));
  let prev = -1, line = 0;
  const span = Object.fromEntries(order.map((m) => { const e = rows.map((r) => r.end[m]); return [m, [Math.min(...e), Math.max(...e)]]; }));
  [['ours', 'ours done'], ['fit', 'fitting done'], ['calid', 'CaLID done'], ['meta', 'SIREN done']].filter(([m]) => order.includes(m)).sort((a, b) => span[a[0]][1] - span[b[0]][1]).forEach(([m, l]) => {
    const [lo, hi] = span[m], x = (100 * hi) / T;
    line = prev >= 0 && x - prev < 14 ? 1 - line : 0; prev = x;                   // close marks: alternate lines
    const b = document.createElement('b'); b.style.left = `${x}%`; b.style.top = `${line * 1.05}rem`;
    b.textContent = `${l} ${fmtS(lo) === fmtS(hi) ? fmtS(hi) : `${fmtS(lo)}–${fmtS(hi)}`} s`;
    if (x > 80) b.classList.add('right'); else if (x < 10) b.classList.add('left');
    marks.appendChild(b); });
  let speed = 1, t = 0, playing = false, last = 0;
  const fmtT = (v) => (v < 10 ? v.toFixed(2) : v.toFixed(1));
  function drawRow(row) {
    const { R, end } = row;
    mosaic(row.el.querySelector('canvas.gt'), blitGt(row), null);
    for (const m of order) {
      const L = row.lanes[m], F = R.methods[m].frames;
      let i = -1; for (let k = 0; k < F.length; k++) if (F[k].t <= t) i = k;
      const note = L.querySelector('.lane-note');
      const waiting = m === 'calid' && i < 0;
      const f = i >= 0 && !waiting ? F[i] : null;
      mosaic(L.querySelector('canvas'), blitFrame(row, m, i), f);
      note.hidden = !(waiting || i < 0);
      note.textContent = waiting ? 'CaLID is generating the in-between slices…' : m === 'ours' ? 'encoding the given slices…' : m === 'meta' ? 'loading the meta-learned weights…' : 'initialising from the given slices…';
      const done = t >= end[m];
      L.classList.toggle('done', done);
      L.querySelector('.clock').textContent = `${fmtT(Math.min(t, end[m]))} s`;
      // CaLID's line: non-breaking spaces inside each part, so a narrow lane breaks after the comma and never leaves
      // one word on its own line; once done it reads like the other lanes ('done'), then the stack it reached
      const stack = m === 'calid' && f ? `${f.n_slices}\u00a0slices, ${f.spacing_mm < 1 ? f.spacing_mm.toFixed(2) : f.spacing_mm.toFixed(1)}\u00a0mm\u00a0apart` : '';
      L.querySelector('.status').textContent = m === 'calid' ? (f ? (done ? `done\u00a0·\u00a0${stack}` : `round\u00a0${f.step}\u00a0of\u00a0${R.rounds}: ${stack}`) : 'round 1 of 5: generating')
        : done ? 'done' : m === 'ours' ? (f ? (f.step ? `sampling step ${f.step} of 10` : 'noise') : 'starting')
        : (f ? (f.step ? `fitting step ${f.step.toLocaleString('en')} of 10,000` : m === 'meta' ? 'meta-learned initialisation' : 'initialised from the images') : 'initialising');
      L.querySelector('.bar i').style.width = `${Math.min(100, (100 * t) / end[m])}%`;
    }
  }
  function draw() {
    $('race-t').textContent = fmtT(t);
    rows.forEach(drawRow);
    scrub.value = t;
  }
  function tick(now) {
    if (!playing) return;
    t = Math.min(T, t + ((now - last) / 1000) * speed); last = now;
    draw();
    if (t >= T) { playing = false; $('race-play').innerHTML = '&#8635; Replay'; return; }
    requestAnimationFrame(tick);
  }
  const start = () => { if (t >= T - 0.01) t = 0; playing = true; last = performance.now(); $('race-play').innerHTML = '&#10073;&#10073; Pause'; requestAnimationFrame(tick); };
  const pause = () => { playing = false; $('race-play').innerHTML = '&#9654; Play'; };
  $('race-play').addEventListener('click', () => (playing ? pause() : start()));
  scrub.addEventListener('input', () => { pause(); t = Number(scrub.value); draw(); });
  const seg = (id, set) => $(id).addEventListener('click', (e) => { const b = e.target.closest('button'); if (!b) return;
    $(id).querySelectorAll('button').forEach((x) => x.setAttribute('aria-checked', String(x === b))); set(b.dataset.v); draw(); });
  seg('race-speed', (v) => (speed = Number(v)));
  const Q = new URLSearchParams(location.search);
  if (Q.has('rt')) t = Number(Q.get('rt'));                                     // ?rt=1.5: a fixed time
  draw();
  const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  if (reduce && !Q.has('rt')) { t = T; draw(); return; }
  if (!Q.has('still') && !Q.has('rt')) {
    const io = new IntersectionObserver(([e]) => { if (e.isIntersecting) { start(); io.disconnect(); } }, { threshold: 0.25 });
    io.observe(host);
  }
}

/* ------------------------------------------------------------------------- 2. posterior sample or mean: the knob */
function alphaKnob() {
  const W = meta.weights, alphas = sweep.sweep.map((s) => s.alpha);   // array order (object keys would sort '12.5' last)
  const ticks = $('alpha-ticks-labels');
  alphas.forEach((a) => { const b = document.createElement('b'); b.textContent = a; ticks.appendChild(b); });
  $('a-gt').src = D + 'weights/gt.png';
  let ai = alphas.indexOf('150'), si = 0;

  // the perception-distortion plane (UK Biobank, the paper's Fig. 4)
  const svg = $('pd'), NS = 'http://www.w3.org/2000/svg';
  const box = { l: 46, r: 344, t: 18, b: 252 }, X0 = 0.11, X1 = 0.27, Y0 = 0, Y1 = 30;
  const sx = (v) => box.l + ((v - X0) / (X1 - X0)) * (box.r - box.l);
  const sy = (v) => box.b - ((Math.min(v, Y1) - Y0) / (Y1 - Y0)) * (box.b - box.t);
  const el = (tag, attrs, text) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (text != null) e.textContent = text; svg.appendChild(e); return e; };
  for (let v = 0; v <= 30; v += 10) { el('line', { x1: box.l, x2: box.r, y1: sy(v), y2: sy(v), class: 'pd-grid' }); el('text', { x: box.l - 8, y: sy(v) + 4, 'text-anchor': 'end', class: 'pd-text' }, v); }
  for (const v of [0.12, 0.16, 0.2, 0.24]) el('text', { x: sx(v), y: box.b + 16, 'text-anchor': 'middle', class: 'pd-text' }, v.toFixed(2));
  el('line', { x1: box.l, x2: box.r, y1: box.b, y2: box.b, class: 'pd-axis' });
  el('line', { x1: box.l, x2: box.l, y1: box.t, y2: box.b, class: 'pd-axis' });
  el('text', { x: (box.l + box.r) / 2, y: box.b + 34, 'text-anchor': 'middle', class: 'pd-title' }, 'Perception: LPIPS');
  el('text', { x: 12, y: (box.t + box.b) / 2, 'text-anchor': 'middle', transform: `rotate(-90 12 ${(box.t + box.b) / 2})`, class: 'pd-title' }, 'Distortion: MSE ×10⁻³');
  el('line', { x1: box.l, x2: box.r, y1: sy(sweep.sigma2), y2: sy(sweep.sigma2), class: 'pd-ref' });
  el('text', { x: box.r - 4, y: sy(sweep.sigma2) + 14, 'text-anchor': 'end', class: 'pd-text' }, 'σ̂²: irreducible error');
  el('line', { x1: sx(sweep.best_perception), x2: sx(sweep.best_perception), y1: box.t, y2: box.b, class: 'pd-ref' });
  const tip = document.createElementNS(NS, 'g'); tip.setAttribute('class', 'pd-tip'); tip.style.display = 'none';
  const tipR = document.createElementNS(NS, 'rect'), tipT = document.createElementNS(NS, 'text');
  tipR.setAttribute('rx', 4); tip.append(tipR, tipT);
  const showTip = (x, y, s) => {
    tipT.textContent = s; tip.style.display = '';
    const w = s.length * 6.1 + 12, tx = Math.min(Math.max(x - w / 2, 2), 358 - w), ty = y - 30;
    tipR.setAttribute('x', tx); tipR.setAttribute('y', ty); tipR.setAttribute('width', w); tipR.setAttribute('height', 20);
    tipT.setAttribute('x', tx + 6); tipT.setAttribute('y', ty + 14);
  };
  for (const o of sweep.others) {
    const y = Math.min(o.mse, Y1);
    const c = el('circle', { cx: sx(o.lpips), cy: sy(y), r: 5, class: 'pd-other' });
    const hit = el('circle', { cx: sx(o.lpips), cy: sy(y), r: 12, fill: 'transparent' });
    const label = `${o.name}: LPIPS ${fmt(o.lpips, 3)}, MSE ${fmt(o.mse, 1)}`;
    hit.addEventListener('pointerenter', () => showTip(sx(o.lpips), sy(y), label));
    hit.addEventListener('pointerleave', () => (tip.style.display = 'none'));
    c.setAttribute('aria-label', label);
    if (o.mse > Y1) el('text', { x: sx(o.lpips) - 8, y: sy(Y1) + 4, 'text-anchor': 'end', class: 'pd-text' }, `${o.name} (${fmt(o.mse, 0)}) ↑`);
  }
  el('polyline', { points: sweep.sweep.map((s) => `${sx(s.lpips)},${sy(s.mse)}`).join(' '), class: 'pd-line' });
  const cur = el('circle', { r: 9, class: 'pd-cur' });
  const curLabel = el('text', { class: 'pd-title' });
  sweep.sweep.forEach((s, i) => {
    const d = el('circle', { cx: sx(s.lpips), cy: sy(s.mse), r: 4.5, class: 'pd-dot', tabindex: 0, role: 'button',
      'aria-label': `alpha ${s.alpha}: LPIPS ${fmt(s.lpips, 3)}, MSE ${fmt(s.mse, 2)}` });
    const go = () => { $('alpha').value = i; setAlpha(i); };
    d.addEventListener('click', go); d.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); go(); } });
    d.addEventListener('pointerenter', () => showTip(sx(s.lpips), sy(s.mse), `α = ${s.alpha}: LPIPS ${fmt(s.lpips, 3)}, MSE ${fmt(s.mse, 2)}`));
    d.addEventListener('pointerleave', () => (tip.style.display = 'none'));
  });
  svg.appendChild(tip);

  function show() {
    const a = alphas[ai], r = W.rows[a];
    $('a-sample').src = `${D}weights/a${a}_s${si}.png`;
    $('a-std').src = `${D}weights/a${a}_std.png`;
    $('a-idx').textContent = si + 1;
    $('a-metric').textContent = `${fmt(r.psnr[si], 1)} dB · LPIPS ${fmt(r.lpips[si], 3)}`;
    $('a-std-metric').textContent = `mean ${fmt(r.std_mean, 3)}`;
  }
  function setAlpha(i) {
    ai = i;
    $('alpha-out').textContent = alphas[i];
    const s = sweep.sweep[i];
    cur.setAttribute('cx', sx(s.lpips)); cur.setAttribute('cy', sy(s.mse));
    curLabel.setAttribute('x', sx(s.lpips) + 12); curLabel.setAttribute('y', sy(s.mse) - 10); curLabel.textContent = `α = ${s.alpha}`;
    show();
  }
  for (let a = 0; a < alphas.length; a++) for (let s = 0; s < W.samples; s++) { const im = new Image(); im.src = `${D}weights/a${alphas[a]}_s${s}.png`; }
  $('alpha').addEventListener('input', (e) => setAlpha(Number(e.target.value)));
  $('resample').addEventListener('click', () => { si = (si + 1) % W.samples; show(); });
  setAlpha(ai);
}

/* ----------------------------------------------------------------------------------------------- 4. the table */
// Table 1 of the paper.
function results() {
  const rows = table1.rows;
  const best = (k, lo) => rows.reduce((b, r) => (r[k] != null && (b == null || (lo ? +r[k] < +b : +r[k] > +b)) ? r[k] : b), null);
  const bp = best('psnr'), bs = best('ssim'), bl = best('lpips', true), bla = best('la_psnr');
  $('results').innerHTML = '<thead><tr><th>Method</th><th>PSNR ↑</th><th>SSIM ↑</th><th>LPIPS ↓</th><th>FID ↓</th><th>long-axis PSNR ↑</th><th>time ↓</th></tr></thead><tbody>' +
    rows.map((r) => `<tr class="${r.method === 'Ours' ? 'ours' : ''}"><td>${r.method}</td>` +
      [['psnr', bp], ['ssim', bs], ['lpips', bl], ['fid', null], ['la_psnr', bla]].map(([k, b]) => `<td class="${r[k] === b ? 'best' : ''}">${r[k] ?? '–'}</td>`).join('') +
      `<td>${r.time}</td></tr>`).join('') + '</tbody>';
  $('results-note').textContent = 'UK Biobank test set, 100 subjects, every other short-axis slice withheld; long-axis views are never given. Time per subject on one RTX A6000. Best per column in blue.';
}

/* ------------------------------------------------------------------- 5. robustness to sparser input: PSNR per level */
function sparsity() {
  const NS = 'http://www.w3.org/2000/svg', G = sparse.given;
  const SHOWN = ['Ours', 'CaLID', 'Meta-learned init.', 'Gaussian fitting', 'Linear interpolation'];
  const SHORT = { 'Meta-learned init.': 'Meta-learned SIREN', 'Linear interpolation': 'Linear interp.' };
  function chart(id, key) {
    const svg = $(id), box = { l: 38, r: 318, t: 18, b: 248 };
    const el = (tag, attrs, text, parent = svg) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (text != null) e.textContent = text; parent.appendChild(e); return e; };
    const rows = SHOWN.map((n) => ({ n, v: G.map((g) => sparse[key][g][sparse.methods.indexOf(n)]) })).filter((s) => s.v.every((x) => x != null));
    const all = rows.flatMap((s) => s.v), y0 = Math.floor(Math.min(...all) - 0.3), y1 = Math.ceil(Math.max(...all) + 0.2);
    const sx = (i) => box.l + 34 + (i * (box.r - box.l - 68)) / (G.length - 1);
    const sy = (v) => box.b - ((v - y0) / (y1 - y0)) * (box.b - box.t);
    for (let v = y0; v <= y1; v += y1 - y0 > 6 ? 2 : 1) { el('line', { x1: box.l, x2: box.r, y1: sy(v), y2: sy(v), class: 'pd-grid' }); el('text', { x: box.l - 7, y: sy(v) + 4, 'text-anchor': 'end', class: 'pd-text' }, v); }
    el('line', { x1: box.l, x2: box.r, y1: box.b, y2: box.b, class: 'pd-axis' });
    G.forEach((g, i) => el('text', { x: sx(i), y: box.b + 17, 'text-anchor': 'middle', class: 'pd-text' }, g));
    el('text', { x: (box.l + box.r) / 2, y: box.b + 36, 'text-anchor': 'middle', class: 'pd-title' }, 'short-axis slice given');
    const cross = el('line', { y1: box.t, y2: box.b, class: 'sp-cross', visibility: 'hidden' });
    for (const s of rows.filter((r) => r.n !== 'Ours')) {
      el('polyline', { points: s.v.map((v, i) => `${sx(i)},${sy(v)}`).join(' '), class: 'sp-other' });
      s.v.forEach((v, i) => el('circle', { cx: sx(i), cy: sy(v), r: 3.5, class: 'pd-other' }));
    }
    const ours = rows.find((r) => r.n === 'Ours');
    el('polyline', { points: ours.v.map((v, i) => `${sx(i)},${sy(v)}`).join(' '), class: 'pd-line' });
    ours.v.forEach((v, i) => el('circle', { cx: sx(i), cy: sy(v), r: 4.5, class: 'pd-dot' }));
    // names at the right end of each line, moved apart only as far as needed to stay readable
    const ends = rows.map((s) => ({ s, y: sy(s.v.at(-1)) })).sort((a, b) => a.y - b.y);
    for (let i = 1; i < ends.length; i++) if (ends[i].y - ends[i - 1].y < 14) ends[i].y = ends[i - 1].y + 14;
    for (const e of ends) el('text', { x: sx(G.length - 1) + 12, y: e.y + 4, class: e.s.n === 'Ours' ? 'pd-title' : 'pd-text' }, `${SHORT[e.s.n] || e.s.n} ${e.s.v.at(-1).toFixed(2)}`);
    // one readout per level with every shown method, on hover and on keyboard focus
    const tip = document.createElementNS(NS, 'g'); tip.setAttribute('class', 'pd-tip'); tip.setAttribute('visibility', 'hidden');
    const show = (i) => {
      tip.replaceChildren(); cross.setAttribute('x1', sx(i)); cross.setAttribute('x2', sx(i)); cross.setAttribute('visibility', 'visible');
      const sorted = [...rows].sort((a, b) => b.v[i] - a.v[i]), w = 168, h = 24 + sorted.length * 15;
      const x = i === G.length - 1 ? sx(i) - w - 10 : sx(i) + 10, y = box.t + 4;
      el('rect', { x, y, width: w, height: h, rx: 4 }, null, tip);
      el('text', { x: x + 9, y: y + 15 }, `${G[i]} slice given`, tip);
      sorted.forEach((s, k) => { el('text', { x: x + 9, y: y + 32 + k * 15, class: 'v' }, s.v[i].toFixed(2), tip); el('text', { x: x + 50, y: y + 32 + k * 15 }, SHORT[s.n] || s.n, tip); });
      tip.setAttribute('visibility', 'visible');
    };
    const hide = () => { tip.setAttribute('visibility', 'hidden'); cross.setAttribute('visibility', 'hidden'); };
    const band = (box.r - box.l - 68) / (G.length - 1);
    G.forEach((g, i) => {
      const hit = el('rect', { x: sx(i) - band / 2, y: box.t, width: band, height: box.b - box.t, class: 'sp-hit', tabindex: 0, role: 'img',
        'aria-label': `${g} slice given: ` + rows.map((s) => `${s.n} ${s.v[i].toFixed(2)} dB`).join(', ') });
      hit.addEventListener('pointerenter', () => show(i)); hit.addEventListener('pointerleave', hide);
      hit.addEventListener('focus', () => show(i)); hit.addEventListener('blur', hide);
    });
    svg.appendChild(tip);
    $(`${id}-desc`).textContent = rows.map((s) => `${s.n}: ${s.v.map((v) => v.toFixed(2)).join(', ')} dB`).join('. ') + '.';
  }
  chart('sparse-sax', 'psnr_withheld');
  chart('sparse-lax', 'psnr_lax');
  // the full table: every method, both sets of views
  const cols = [...G.map((g) => ['psnr_withheld', g]), ...G.map((g) => ['psnr_lax', g])];
  const best = cols.map(([k, g]) => Math.max(...sparse[k][g].filter((v) => v != null)));
  $('sparse-table').innerHTML = `<thead><tr class="grp"><th></th><th colspan="${G.length}" scope="colgroup">withheld short-axis slices</th><th colspan="${G.length}" scope="colgroup">long-axis views</th></tr>` +
    `<tr><th scope="col">Method</th>${cols.map(([, g]) => `<th scope="col">${g}</th>`).join('')}</tr></thead><tbody>` +
    sparse.methods.map((m, i) => `<tr class="${m === 'Ours' ? 'ours' : ''}"><td>${m}</td>` +
      cols.map(([k, g], c) => { const v = sparse[k][g][i]; return `<td class="${v === best[c] ? 'best' : ''}">${v == null ? '–' : v.toFixed(2)}</td>`; }).join('') + '</tr>').join('') + '</tbody>';
}

$('copy-bib').addEventListener('click', async () => {
  try { await navigator.clipboard.writeText($('bibtex').textContent); $('copy-bib').textContent = 'Copied'; }
  catch { const r = document.createRange(); r.selectNodeContents($('bibtex')); const s = getSelection(); s.removeAllRanges(); s.addRange(r); }
  setTimeout(() => ($('copy-bib').textContent = 'Copy'), 1600);
});

race();
alphaKnob();
results();
sparsity();
