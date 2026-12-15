"""Sample spread of the prior for one subject: an uncertainty map.

The same conditioning, N independent samples (different noise), each rendered
on the subject's SAX grid and -- when available -- on its acquired LAX planes.
The voxel-wise standard deviation across samples is where the prior is unsure.

What to look for: on the acquired SAX slices the conditioning pins the anatomy
down, so the spread should be low there; between the slices (visible on the LAX
planes) it is the prior's own guess, so it should be higher. The ratio
`lax_std_between / lax_std_on_slice` summarises exactly that.

Renders are in model intensity units (no per-sample LAX calibration, which would
change the gain from sample to sample and fake or hide spread).
"""

from __future__ import annotations

import numpy as np
import torch

from ...evaluation.volume import render_to_grid
from ..flow.matching import euler_sample


@torch.no_grad()
def sample_uncertainty(probe, i, denoiser, cond, cfg, n, device, progress=None, guidance_fn=None):
    """Returns (scalars, panel) for probe subject index `i` (a dataset index)."""
    ds = probe.ds
    s = ds[i]; sid = s['subject']
    f = s.get('features')
    tok = cond(s['slices'][None].to(device), s['geometry'][None].to(device),
               f[None].to(device) if f is not None else None)
    sub, ls = probe._geom[sid]
    planes = probe.planes.get(sid) if getattr(probe, 'planes', None) else None
    vols, lax = [], {}
    for j in range(n):
        z = euler_sample(denoiser, s['z1'][None].shape, tok, cfg, device,
                         guidance=guidance_fn(s) if guidance_fn is not None else None)
        gen = ds.denormalise(z[0].cpu()).numpy()
        vols.append(render_to_grid(gen, sub, ls, device, k_neigh=probe.k_neigh))
        if planes is not None:
            for v in planes.views:
                lax.setdefault(v, []).append(planes.render(gen, v, device, calibrate=False))
        if progress is not None:
            progress(j + 1, n)
    vols = np.stack(vols)                                   # (n, X, Y, Z)
    mean, std = vols.mean(0), vols.std(0)
    heart = np.asarray(sub.label) > 0
    sc = {'unc/sax_std_heart': float(std[heart].mean()) if heart.any() else float('nan'),
          'unc/sax_std_all': float(std.mean()), 'unc/n_samples': n}
    panel = {'sid': sid, 'n': n, 'sax': [], 'lax': []}
    lv = np.where(heart.any((0, 1)))[0]
    zs = (np.linspace(lv.min(), lv.max(), 3).round().astype(int) if len(lv)
          else np.linspace(0, mean.shape[2] - 1, 3).round().astype(int))
    for zz in zs:
        panel['sax'].append({'name': f'SAX slice {zz} (acquired)', 'acquired': probe.ref[sid][..., zz],
                             'mean': mean[..., zz], 'std': std[..., zz], 'sample': vols[0][..., zz]})
    on, between = [], []
    for v, stack in lax.items():
        st = np.stack(stack); m, sd = st.mean(0), st.std(0)
        pv = planes.views[v]
        d = np.abs(pv['k'] - np.round(pv['k'])) * pv['spacing']        # mm to nearest slice centre
        sd_fov = sd[pv['mask']]
        on.append(sd_fov[d < 1.5]); between.append(sd_fov[d > 3.5])
        panel['lax'].append({'name': f'{v} (never seen)', 'acquired': planes.acquired(v), 'mean': m,
                             'std': np.where(pv['mask'], sd, 0.0), 'sample': st[0], 'mask': pv['mask']})
    if on:
        a, b = np.concatenate(on), np.concatenate(between)
        sc['unc/lax_std_on_slice'] = float(a.mean()) if a.size else float('nan')
        sc['unc/lax_std_between'] = float(b.mean()) if b.size else float('nan')
        sc['unc/lax_between_over_on'] = sc['unc/lax_std_between'] / max(sc['unc/lax_std_on_slice'], 1e-8)
    return sc, panel


def uncertainty_figure(panel, title=''):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = panel['sax'] + panel['lax']
    vmax = float(np.percentile(np.concatenate([r['std'].ravel() for r in rows]), 99.5)) or 1e-3
    fig, axes = plt.subplots(len(rows), 4, figsize=(11, 2.6 * len(rows)), squeeze=False,
                             constrained_layout=True)
    for a, r in zip(axes, rows):
        crop = (slice(None), slice(None))
        if 'mask' in r and r['mask'].any():
            ys, xs = np.where(r['mask']); crop = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
        for c, (key, lab) in enumerate((('acquired', r['name']), ('mean', f'mean of {panel["n"]} samples'),
                                         ('std', 'std across samples'), ('sample', 'one sample'))):
            ax = a[c]; ax.axis('off'); ax.set_title(lab, fontsize=7)
            if key == 'std':
                im = ax.imshow(r[key][crop], cmap='magma', vmin=0, vmax=vmax)
            else:
                ax.imshow(r[key][crop], cmap='gray', vmin=-1, vmax=1)
    fig.colorbar(im, ax=axes[:, 2].tolist(), shrink=0.5, location='right', label='std (intensity units)')
    if title:
        fig.suptitle(title, fontsize=8)
    return fig
