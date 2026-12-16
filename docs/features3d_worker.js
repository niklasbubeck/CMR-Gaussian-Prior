// Renders the plane's map off the main thread (features3d_core.js), so that turning the heart stays smooth.
// Messages: {init, meta, buf} once, then {id, plane, n, set} -> {id, n, data: RGBA bytes}.
let core = null, meta = null, G = null;
self.onmessage = async (e) => {
  const m = e.data;
  if (m.init) {
    core = await import(new URL('./features3d_core.js' + new URL(import.meta.url).search, import.meta.url).href);
    meta = m.meta; G = core.loadGaussians(meta, m.buf);
    self.postMessage({ ready: true });
    return;
  }
  const img = new ImageData(m.n, m.n);
  core.compose(core.renderPlane(G, meta, m.plane, m.n, m.set), img);
  self.postMessage({ id: m.id, n: m.n, data: img.data.buffer }, [img.data.buffer]);
};
