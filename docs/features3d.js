// Interactive 3D view under the feature figure: a fixed slice and the subject's heart, its Gaussians in the figure's
// PCA colours. The reader turns the heart and moves it through the slice; the continuous feature map on the slice is
// rendered with the model's forward model (features3d_core.js, checked against the PyTorch renderer), in a worker.
// The six buttons put the heart back into the figure's planes. three.js loads only when the section comes near the
// viewport. Data: data/features/gaussians.{json,bin} from scripts/site/features3d_export.py.
const host = document.getElementById('f3d');
const V = new URL(import.meta.url).search;                         // the page's version tag, passed on to the imports
const N_FULL = 192, N_FAST = 112;
const PRESETS = [['base', 'Base'], ['middle', 'Middle'], ['apex', 'Apex'], ['2ch', '2CH'], ['3ch', '3CH'], ['4ch', '4CH']];
const NAMES = { base: 'Basal short-axis slice', middle: 'Middle short-axis slice', apex: 'Apical short-axis slice',
  '2ch': '2-chamber long-axis view', '3ch': '3-chamber long-axis view', '4ch': '4-chamber long-axis view' };
const SAX = ['base', 'middle', 'apex'];
// the slice, fixed in the scene: horizontal, image columns along +x, rows along +z (towards the viewer); normal -y
const E1 = [1, 0, 0], E2 = [0, 0, 1], NW = [0, -1, 0];
const R0 = 66, R1 = 80;                                            // the slice in 3D: a disc of R1 mm, soft from R0

const STYLE = `
.f3d-bar { display: flex; flex-wrap: wrap; gap: .6rem 1rem; align-items: center; justify-content: space-between; margin-bottom: .75rem; }
.f3d-bar .seg button { font-size: .8rem; padding: .34rem .78rem; }
.f3d-main { display: grid; grid-template-columns: minmax(0, 1.45fr) minmax(0, 1fr); gap: .8rem; align-items: stretch; }
.f3d-view { position: relative; background: var(--viewer, #0B1320); border-radius: 10px; overflow: hidden; min-height: 320px; }
.f3d-view canvas { position: absolute; inset: 0; width: 100%; height: 100%; display: block; touch-action: none; cursor: grab; outline: none; }
.f3d-view canvas:active { cursor: grabbing; }
.f3d-view canvas:focus-visible { box-shadow: inset 0 0 0 2px var(--accent); }
.f3d-tip, .f3d-msg, .f3d-status { position: absolute; font: .75rem/1.35 var(--sans, system-ui, sans-serif); color: var(--viewer-text, #C9D3DD); pointer-events: none; }
.f3d-tip { left: .8rem; right: .8rem; bottom: .6rem; opacity: .75; }
.f3d-msg { inset: 0; display: grid; place-items: center; padding: 1rem; text-align: center; }
.f3d-slicebox { position: relative; background: var(--viewer, #0B1320); border-radius: 10px; overflow: hidden; align-self: start; }
.f3d-slicebox canvas { display: block; width: 100%; height: auto; aspect-ratio: 1; }
.f3d-status { left: .75rem; top: .55rem; right: .75rem; }
@media (max-width: 760px) { .f3d-main { grid-template-columns: minmax(0, 1fr); } .f3d-view { min-height: 0; aspect-ratio: 1; } }
`;

if (host) {
  if (!document.getElementById('f3d-style')) {
    const s = document.createElement('style'); s.id = 'f3d-style'; s.textContent = STYLE; document.head.appendChild(s);
  }
  build();
  const io = new IntersectionObserver((es) => {
    if (es.some((e) => e.isIntersecting)) { io.disconnect(); init().catch((e) => msg(`3D view unavailable (${e.message || e}).`)); }
  }, { rootMargin: '600px 0px' });
  io.observe(host);
}

function msg(t) { const m = host.querySelector('.f3d-msg'); m.hidden = !t; m.textContent = t || ''; }

function build() {
  const seg = (k, label, items, on) => `<div class="seg" role="radiogroup" aria-label="${label}" data-k="${k}">${items.map(([v, l]) =>
    `<button type="button" role="radio" aria-checked="${v === on}" data-v="${v}">${l}</button>`).join('')}</div>`;
  host.innerHTML = `<div class="f3d-bar">${seg('set', 'Features', [['ours4', 'Gaussian tokens · layer 4'], ['reg8', 'Register tokens · layer 8']], 'ours4')}
    ${seg('preset', 'Put the heart into a plane of the figure', PRESETS, 'middle')}</div>
    <div class="f3d-main">
      <div class="f3d-view"><canvas class="f3d-gl" tabindex="0" aria-label="3D view: the heart's Gaussians coloured by their features, and the slice. Arrow keys turn the heart; Page Up and Page Down move it through the slice."></canvas>
        <span class="f3d-tip">Drag to turn the heart · shift-drag or right-drag (two fingers on touch) to move it through the slice</span>
        <span class="f3d-msg">Loading the 3D view…</span></div>
      <div class="f3d-slicebox"><canvas class="f3d-slice" width="${N_FULL}" height="${N_FULL}" role="img" aria-label="The feature map on the slice"></canvas>
        <span class="f3d-status"></span></div>
    </div>`;
}

const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

async function init() {
  const [THREE, meta, buf] = await Promise.all([
    import('three'),
    fetch('data/features/gaussians.json' + V).then((r) => r.json()),
    fetch('data/features/gaussians.bin' + V).then((r) => r.arrayBuffer()),
  ]);
  const core = await import(new URL('./features3d_core.js' + V, import.meta.url).href);
  const G = core.loadGaussians(meta, buf);
  const state = { set: 'ours4' };

  // the pose of the heart: rotation q about its centre, centre at (0, ty, 0); the slice is the plane y = 0
  const q = new THREE.Quaternion();
  let ty = 0;
  const v3 = (a) => new THREE.Vector3(a[0], a[1], a[2]);
  function presetPose(name) {                                      // the rotation that maps the preset's plane onto the slice
    const p = meta.presets[name], n = cross(p.e1, p.e2);
    const W = new THREE.Matrix4().makeBasis(v3(E1), v3(E2), v3(NW)), D = new THREE.Matrix4().makeBasis(v3(p.e1), v3(p.e2), v3(n));
    return { q: new THREE.Quaternion().setFromRotationMatrix(W.multiply(D.transpose())), ty: dot(n, p.o) };
  }
  function plane() {                                               // the slice in the data's frame, centred on the heart
    const qi = q.clone().invert();
    return { o: new THREE.Vector3(0, -ty, 0).applyQuaternion(qi).toArray(), e1: v3(E1).applyQuaternion(qi).toArray(), e2: v3(E2).applyQuaternion(qi).toArray() };
  }

  // the map: rendered by a worker (a preview while the heart moves, full resolution once it rests)
  const disp = host.querySelector('.f3d-slice'), dctx = disp.getContext('2d'), status = host.querySelector('.f3d-status');
  const off = Object.fromEntries([N_FAST, N_FULL].map((n) => { const c = document.createElement('canvas'); c.width = c.height = n;
    const x = c.getContext('2d'); return [n, { c, x, img: x.createImageData(n, n) }]; }));
  let three = null, worker = null, ready = false, busy = false, pending = null, idle = 0;
  function paint(n, data) {
    const o = off[n];
    o.img.data.set(data); o.x.putImageData(o.img, 0, 0);
    dctx.clearRect(0, 0, N_FULL, N_FULL); dctx.imageSmoothingEnabled = true; dctx.drawImage(o.c, 0, 0, N_FULL, N_FULL);
    if (three) three.update();
  }
  function pump() {
    if (busy || !pending || (worker && !ready)) return;
    busy = true; const m = pending; pending = null;
    if (worker) { worker.postMessage(m); return; }
    requestAnimationFrame(() => {                                  // no worker: on the main thread
      const img = off[m.n].x.createImageData(m.n, m.n);
      core.compose(core.renderPlane(G, meta, m.plane, m.n, m.set), img);
      busy = false; paint(m.n, img.data); pump();
    });
  }
  const request = (n) => { pending = { plane: plane(), n, set: state.set }; pump(); };
  try {
    worker = new Worker(new URL('./features3d_worker.js' + V, import.meta.url), { type: 'module' });
    worker.onmessage = (e) => {
      if (e.data.ready) { ready = true; pump(); return; }
      busy = false; paint(e.data.n, new Uint8ClampedArray(e.data.data)); pump();
    };
    worker.onerror = () => { worker = null; busy = false; pump(); };
    worker.postMessage({ init: true, meta, buf: buf.slice(0) });
  } catch { worker = null; }

  let at = 'middle';                                               // the preset the heart sits in, if any
  function describe() {
    if (at) { status.textContent = `${NAMES[at]} · ${SAX.includes(at) ? 'given to the model' : 'never given to the model'}`; return; }
    const p = plane(), n = cross(p.e1, p.e2);
    const given = Math.abs(n[2]) > 0.99995 && meta.sax_z.some((z) => Math.abs(z - p.o[2]) < 0.5);
    status.textContent = `Your slice · ${given ? 'a slice given to the model' : 'never given to the model'}`;
  }
  function changed(fast) {
    describe();
    if (three) three.pose(q, ty);
    clearTimeout(idle);
    if (fast) { request(N_FAST); idle = setTimeout(() => request(N_FULL), 160); } else request(N_FULL);
  }

  // presets: the heart glides into the figure's plane
  const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  let anim = null;
  function goTo(name) {
    const P = presetPose(name);
    anim = { q0: q.clone(), q1: P.q, t0: ty, t1: P.ty, start: performance.now(), dur: reduce ? 0 : 600 };
    at = name; step();
  }
  function step() {
    if (!anim) return;
    const u = anim.dur ? Math.min(1, (performance.now() - anim.start) / anim.dur) : 1, w = u < 0.5 ? 2 * u * u : 1 - (-2 * u + 2) ** 2 / 2;
    q.slerpQuaternions(anim.q0, anim.q1, w); ty = anim.t0 + (anim.t1 - anim.t0) * w;
    changed(u < 1);
    if (u < 1) requestAnimationFrame(step); else anim = null;
  }
  const presetSeg = host.querySelector('.seg[data-k=preset]');
  const leavePreset = () => { anim = null; if (at) { at = null; presetSeg.querySelectorAll('button').forEach((b) => b.setAttribute('aria-checked', 'false')); } };
  host.querySelectorAll('.f3d-bar .seg').forEach((g) => g.addEventListener('click', (ev) => {
    const b = ev.target.closest('button'); if (!b) return;
    g.querySelectorAll('button').forEach((x) => x.setAttribute('aria-checked', String(x === b)));
    if (g.dataset.k === 'preset') { goTo(b.dataset.v); return; }
    state.set = b.dataset.v; if (three) three.colour(state.set); changed(false);
  }));

  // turning the heart and moving it through the slice
  const turnBy = (dx, dy) => {
    if (!three) return;
    const k = 0.008, cam = three.camera.quaternion;
    const up = new THREE.Vector3(0, 1, 0).applyQuaternion(cam), right = new THREE.Vector3(1, 0, 0).applyQuaternion(cam);
    q.premultiply(new THREE.Quaternion().setFromAxisAngle(up, dx * k).multiply(new THREE.Quaternion().setFromAxisAngle(right, dy * k)));
    changed(true);
  };
  const moveBy = (mm) => { ty = Math.max(-80, Math.min(80, ty + mm)); changed(true); };
  const gl = host.querySelector('.f3d-gl'), pts = new Map();
  let mode = 'turn', lx = 0, ly = 0;
  const centroid = () => { let x = 0, y = 0; for (const [a, b] of pts.values()) { x += a; y += b; } return [x / pts.size, y / pts.size]; };
  gl.addEventListener('pointerdown', (e) => {
    gl.setPointerCapture(e.pointerId); pts.set(e.pointerId, [e.clientX, e.clientY]);
    mode = pts.size > 1 || e.button === 2 || e.shiftKey ? 'move' : 'turn'; [lx, ly] = centroid(); leavePreset();
  });
  gl.addEventListener('pointermove', (e) => {
    if (!pts.has(e.pointerId)) return;
    pts.set(e.pointerId, [e.clientX, e.clientY]);
    const [x, y] = centroid(), dx = x - lx, dy = y - ly; lx = x; ly = y;
    if (mode === 'move' || pts.size > 1) moveBy(-dy * 0.35); else turnBy(dx, dy);
  });
  const end = (e) => { pts.delete(e.pointerId); if (pts.size) [lx, ly] = centroid(); };
  gl.addEventListener('pointerup', end); gl.addEventListener('pointercancel', end);
  gl.addEventListener('contextmenu', (e) => e.preventDefault());
  gl.addEventListener('keydown', (e) => {
    const a = 0.12 / 0.008, keys = { ArrowLeft: () => turnBy(-a, 0), ArrowRight: () => turnBy(a, 0), ArrowUp: () => turnBy(0, -a),
      ArrowDown: () => turnBy(0, a), PageUp: () => moveBy(5), PageDown: () => moveBy(-5) };
    if (keys[e.key]) { e.preventDefault(); leavePreset(); keys[e.key](); }
  });

  try { three = scene3d(THREE, G, meta); msg(''); } catch (e) { msg(`3D view unavailable in this browser (${e.message || e}); the buttons still change the slice.`); }
  const P = presetPose('middle'); q.copy(P.q); ty = P.ty;
  changed(false);
}

function scene3d(THREE, G, meta) {
  const view = host.querySelector('.f3d-view'), cv = host.querySelector('.f3d-gl');
  const renderer = new THREE.WebGLRenderer({ canvas: cv, antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setClearColor(0x000000, 0);
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(32, 1, 10, 4000);
  camera.position.set(0, 128, 262); camera.lookAt(0, 4, 0);
  scene.add(camera);
  scene.add(new THREE.HemisphereLight(0xffffff, 0x2a3442, 1.25));
  const sun = new THREE.DirectionalLight(0xffffff, 1.5); sun.position.set(80, 160, 260); camera.add(sun);   // light from the viewer

  // the heart's Gaussians (blood pools, myocardium): the unit sphere mapped by the Cholesky factor of the covariance
  const heart = [...Array(G.K).keys()].filter((k) => G.label[k] > 0);
  const mesh = new THREE.InstancedMesh(new THREE.SphereGeometry(1, 18, 12), new THREE.MeshStandardMaterial({ roughness: 0.5, metalness: 0 }), heart.length);
  mesh.frustumCulled = false;
  const group = new THREE.Group(); group.add(mesh); scene.add(group);
  const M = new THREE.Matrix4(), col = new THREE.Color();
  heart.forEach((g, k) => {
    const c = G.cov.subarray(6 * g, 6 * g + 6), x = G.x.subarray(3 * g, 3 * g + 3);
    const l11 = Math.sqrt(Math.max(c[0], 1e-9)), l21 = c[1] / l11, l31 = c[2] / l11;
    const l22 = Math.sqrt(Math.max(c[3] - l21 * l21, 1e-9)), l32 = (c[4] - l31 * l21) / l22;
    const l33 = Math.sqrt(Math.max(c[5] - l31 * l31 - l32 * l32, 1e-9));
    M.set(l11, 0, 0, x[0], l21, l22, 0, x[1], l31, l32, l33, x[2], 0, 0, 0, 1);
    mesh.setMatrixAt(k, M);
  });
  function colour(set) {
    const c = G.colours[set];
    heart.forEach((g, k) => mesh.setColorAt(k, col.setRGB(c[3 * g] / 255, c[3 * g + 1] / 255, c[3 * g + 2] / 255, THREE.SRGBColorSpace)));
    mesh.instanceColor.needsUpdate = true; draw();
  }

  // the slice: the map as the texture of a disc around the heart (soft edge, light rim); texture rows run along +z
  const S = meta.plane.side_mm, k = N_FULL / S;
  const tc = document.createElement('canvas'); tc.width = tc.height = N_FULL;
  const tx = tc.getContext('2d'), src = host.querySelector('.f3d-slice');
  const tex = new THREE.CanvasTexture(tc);
  tex.colorSpace = THREE.SRGBColorSpace; tex.minFilter = THREE.LinearFilter; tex.generateMipmaps = false;
  const disc = new THREE.Mesh(new THREE.PlaneGeometry(S, S),
    new THREE.MeshBasicMaterial({ map: tex, transparent: true, opacity: 0.9, side: THREE.DoubleSide, depthWrite: false }));
  disc.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(new THREE.Vector3(...E1), new THREE.Vector3(...E2).negate(), new THREE.Vector3(...NW).negate()));
  disc.renderOrder = 2; scene.add(disc);
  const ink = new THREE.Color(getComputedStyle(document.documentElement).getPropertyValue('--viewer-text').trim() || '#C9D3DD');
  const rim = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(Array.from({ length: 160 }, (_, i) =>
    new THREE.Vector3(R1 * Math.cos((i / 160) * 2 * Math.PI), 0, R1 * Math.sin((i / 160) * 2 * Math.PI)))),
  new THREE.LineBasicMaterial({ color: ink, transparent: true, opacity: 0.75 }));
  rim.renderOrder = 3; scene.add(rim);
  function update() {
    const c = N_FULL / 2;
    tx.globalCompositeOperation = 'source-over'; tx.clearRect(0, 0, N_FULL, N_FULL); tx.drawImage(src, 0, 0);
    const g = tx.createRadialGradient(c, c, R0 * k, c, c, R1 * k);
    g.addColorStop(0, 'rgba(0,0,0,1)'); g.addColorStop(1, 'rgba(0,0,0,0)');
    tx.globalCompositeOperation = 'destination-in'; tx.fillStyle = g; tx.fillRect(0, 0, N_FULL, N_FULL);
    tex.needsUpdate = true; draw();
  }
  function pose(q, ty) { group.quaternion.copy(q); group.position.set(0, ty, 0); draw(); }

  let queued = false;                                              // render on demand
  function draw() { if (!queued) { queued = true; requestAnimationFrame(() => { queued = false; renderer.render(scene, camera); }); } }
  new ResizeObserver(() => {
    const w = view.clientWidth, h = view.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix(); draw();
  }).observe(view);
  colour('ours4');
  return { camera, colour, update, pose };
}
