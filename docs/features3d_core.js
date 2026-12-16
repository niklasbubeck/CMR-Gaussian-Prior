// The model's forward model on one plane, in the browser (as slice_render.render_fields with the PSF on): every pixel
// is the normalised mixture of its 32 nearest Gaussians (candidates: the 64 nearest to the pixel's 4 x 4 block), each
// Gaussian blurred by the slice profile (FWHM 8 mm along the normal, the figure's pixel in-plane) and weighted by
// sqrt(det S / det(S + S_psf)). Data: data/features/gaussians.{json,bin} from scripts/site/features3d_export.py.

export function loadGaussians(meta, buf) {
  const K = meta.n, F = new Float32Array(buf, 0, 10 * K), U = new Uint8Array(buf, 40 * K);
  const colours = {};
  meta.sets.forEach((s, i) => (colours[s] = U.subarray(3 * K * i, 3 * K * (i + 1))));
  const o = 3 * K * meta.sets.length;
  return { K, x: F.subarray(0, 3 * K), cov: F.subarray(3 * K, 9 * K), f: F.subarray(9 * K, 10 * K), colours, label: U.subarray(o, o + K) };
}

export const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const det3 = (m) => m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6]);
function inv3(m) {
  const d = det3(m), r = new Float64Array(9);
  r[0] = (m[4] * m[8] - m[5] * m[7]) / d; r[1] = (m[2] * m[7] - m[1] * m[8]) / d; r[2] = (m[1] * m[5] - m[2] * m[4]) / d;
  r[3] = (m[5] * m[6] - m[3] * m[8]) / d; r[4] = (m[0] * m[8] - m[2] * m[6]) / d; r[5] = (m[2] * m[3] - m[0] * m[5]) / d;
  r[6] = (m[3] * m[7] - m[4] * m[6]) / d; r[7] = (m[1] * m[6] - m[0] * m[7]) / d; r[8] = (m[0] * m[4] - m[1] * m[3]) / d;
  return r;
}

// partially reorders idx[0..len) so that its first k entries index the k smallest dist (Hoare selection)
function selectSmallest(idx, dist, len, k) {
  let lo = 0, hi = len - 1;
  while (lo < hi) {
    const pv = dist[idx[(lo + hi) >> 1]];
    let i = lo, j = hi;
    while (i <= j) {
      while (dist[idx[i]] < pv) i++;
      while (dist[idx[j]] > pv) j--;
      if (i <= j) { const t = idx[i]; idx[i] = idx[j]; idx[j] = t; i++; j--; }
    }
    if (k - 1 <= j) hi = j; else if (k - 1 >= i) lo = i; else break;
  }
}

// plane {o, e1, e2} (columns along e1, rows along e2), n x n pixels over side_mm; returns intensity in [0, 1], the
// mixture of the colour set (rgb in [0, 1]) and the field-of-view mask (the SAX stack's cylinder)
export function renderPlane(G, meta, plane, n, set) {
  const { K, x, cov, f } = G, col = G.colours[set];
  const side = meta.plane.side_mm, fw = 2 * Math.sqrt(2 * Math.log(2));
  const kNN = meta.forward.knn, nC = Math.min(meta.forward.candidates, K), B = meta.forward.block;
  const { o, e1, e2 } = plane, nr = cross(e1, e2);
  const si = (meta.forward.psf_fwhm_inplane_mm / fw) ** 2, sn = (meta.forward.psf_fwhm_normal_mm / fw) ** 2;
  const psf = new Float64Array(9);
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) psf[3 * r + c] = si * (e1[r] * e1[c] + e2[r] * e2[c]) + sn * nr[r] * nr[c];
  // per Gaussian, in plane coordinates (a along e1, b along e2, h along the normal): the projected centre and the
  // quadratic form of the blurred covariance, maha = Paa da^2 + 2 Pab da db + Pbb db^2 + la da + lb db + c0
  const A = new Float64Array(K), Bc = new Float64Array(K), H2 = new Float64Array(K), W = new Float64Array(K);
  const Q = new Float64Array(6 * K), S = new Float64Array(9), S2 = new Float64Array(9);
  const E = [e1, e2, nr];
  for (let i = 0; i < K; i++) {
    const c6 = cov.subarray(6 * i, 6 * i + 6);
    S[0] = c6[0]; S[1] = S[3] = c6[1]; S[2] = S[6] = c6[2]; S[4] = c6[3]; S[5] = S[7] = c6[4]; S[8] = c6[5];
    for (let k = 0; k < 9; k++) S2[k] = S[k] + psf[k];
    W[i] = Math.sqrt(Math.max(det3(S) / det3(S2), 1e-24));
    const P = inv3(S2);
    const d = [x[3 * i] - o[0], x[3 * i + 1] - o[1], x[3 * i + 2] - o[2]];
    A[i] = dot(e1, d); Bc[i] = dot(e2, d); const h = dot(nr, d); H2[i] = h * h;
    const PE = E.map((e) => [P[0] * e[0] + P[1] * e[1] + P[2] * e[2], P[3] * e[0] + P[4] * e[1] + P[5] * e[2], P[6] * e[0] + P[7] * e[1] + P[8] * e[2]]);
    const pab = (u, v) => dot(E[u], PE[v]);
    const hp = -h;                                                     // the pixel's offset along the normal
    Q[6 * i] = pab(0, 0); Q[6 * i + 1] = 2 * pab(0, 1); Q[6 * i + 2] = pab(1, 1);
    Q[6 * i + 3] = 2 * pab(0, 2) * hp; Q[6 * i + 4] = 2 * pab(1, 2) * hp; Q[6 * i + 5] = pab(2, 2) * hp * hp;
  }
  const t = (k) => ((k + 0.5) / n - 0.5) * side;
  const I = new Float32Array(n * n), rgb = new Float32Array(3 * n * n), mask = new Float32Array(n * n);   // coverage in [0, 1]
  const cy = meta.cylinder, idx = new Int32Array(K), dist = new Float64Array(K), cand = new Int32Array(nC), cd = new Float64Array(K);
  const cidx = new Int32Array(nC);
  for (let r = 0; r < n; r++) {                                       // the field of view first: blocks outside it are skipped
    const pb = t(r);
    for (let c = 0; c < n; c++) {
      const pa = t(c), X = o[0] + pa * e1[0] + pb * e2[0], Y = o[1] + pa * e1[1] + pb * e2[1], Zp = o[2] + pa * e1[2] + pb * e2[2];
      const sd = Math.min(cy.radius - Math.hypot(X - cy.centre[0], Y - cy.centre[1]), Zp - cy.z0, cy.z1 - Zp);   // mm inside
      mask[r * n + c] = Math.min(Math.max(sd / (side / n) + 0.5, 0), 1);                                           // anti-aliased edge
    }
  }
  for (let br = 0; br < n / B; br++) {
    for (let bc = 0; bc < n / B; bc++) {
      let any = 0;
      for (let r = B * br; r < B * br + B && !any; r++) for (let c = B * bc; c < B * bc + B; c++) any ||= mask[r * n + c] > 0;
      if (!any) continue;
      const ta = ((B * bc + B / 2) / n - 0.5) * side, tb = ((B * br + B / 2) / n - 0.5) * side;
      for (let i = 0; i < K; i++) { idx[i] = i; const da = ta - A[i], db = tb - Bc[i]; dist[i] = da * da + db * db + H2[i]; }
      selectSmallest(idx, dist, K, nC);
      for (let j = 0; j < nC; j++) cand[j] = idx[j];
      for (let r = B * br; r < B * br + B; r++) {
        const pb = t(r);
        for (let c = B * bc; c < B * bc + B; c++) {
          const pa = t(c), p = r * n + c;
          for (let j = 0; j < nC; j++) { const i = cand[j], da = pa - A[i], db = pb - Bc[i]; cd[i] = da * da + db * db + H2[i]; cidx[j] = i; }
          selectSmallest(cidx, cd, nC, kNN);
          let gs = 0, fi = 0, cr = 0, cg = 0, cb = 0;
          for (let j = 0; j < kNN; j++) {
            const i = cidx[j], q = 6 * i, da = pa - A[i], db = pb - Bc[i];
            const m = Q[q] * da * da + Q[q + 1] * da * db + Q[q + 2] * db * db + Q[q + 3] * da + Q[q + 4] * db + Q[q + 5];
            const g = W[i] * Math.exp(-0.5 * Math.max(m, 0));
            gs += g; fi += g * f[i]; cr += g * col[3 * i]; cg += g * col[3 * i + 1]; cb += g * col[3 * i + 2];
          }
          const z = gs + 1e-8;
          I[p] = Math.min(Math.max((fi / z + 1) / 2, 0), 1);
          rgb[3 * p] = cr / z / 255; rgb[3 * p + 1] = cg / z / 255; rgb[3 * p + 2] = cb / z / 255;
        }
      }
    }
  }
  return { I, rgb, mask, n };
}

// the figure's look: colour x brightness inside the field of view (h2_pca_render.compose), transparent outside
export function compose(R, img) {
  const { I, rgb, mask, n } = R, d = img.data;
  for (let p = 0; p < n * n; p++) {
    const k = 0.45 + 0.75 * I[p];
    d[4 * p] = 255 * Math.min(1, Math.min(1, rgb[3 * p]) * k);
    d[4 * p + 1] = 255 * Math.min(1, Math.min(1, rgb[3 * p + 1]) * k);
    d[4 * p + 2] = 255 * Math.min(1, Math.min(1, rgb[3 * p + 2]) * k);
    d[4 * p + 3] = 255 * mask[p];
  }
  return img;
}
