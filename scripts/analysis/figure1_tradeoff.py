"""Panel (d) of Figure 1: how the rendering-loss weight w_max controls the spread of the samples. For one validation
subject, three samples (seeds) of each model of the weight sweep (the runs of the paper's Fig. 4) are rendered on the
4-chamber plane; their blood pools (render above --pool-level in the sampling region) are drawn as translucent outlines,
one image per weight with a common crop (holes filled for display): assets/figure1/assets/d_w<weight>.png and d_meta.json. No averaging: every
outline is one sample.

The subject is the first of --candidates whose blood pool (w_max = 50, seed 0) has no hole and shows both ventricles.

    python scripts/analysis/figure1_tradeoff.py

--schematic draws an illustration instead (labelled as such in the figure): one real blood pool (w_max = 50, seed 0,
two ventricles, smoothed) deformed by smooth random displacement fields whose size is proportional to the square root
of the sample variance the paper measured for each weight (assets/results/render_weight/variance_decomposition.json).

--schematic3d draws the 3D illustration used in the figure: the blood pools (3D) of three different validation subjects
(their model reconstructions, aligned in the canonical cardiac frame) as translucent shaded shapes, blended towards their
common shape with a factor sqrt(variance_w / variance_0) of the measured sample variance per weight. An illustration of
the concept, not samples of one subject.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from skimage.measure import find_contours

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'eval'))
from figure1_assets import display, unit  # noqa: E402
from paper_qualitative import WEIGHTS, setup  # noqa: E402

from cardiac_eval.sax import parse_la_views  # noqa: E402
from gaussgen.generative_prior.cardiac.probe_world import WorldSubject, sample_prior  # noqa: E402

OUT = Path('assets/figure1/assets')
PAL = [(0, 101, 189), (27, 169, 201), (142, 107, 216)]                                      # blue, cyan, violet


def view_of(ws, ds, sid, plane):
    """Heart centre and the radiological display convention of a long-axis plane (as figure1_assets)."""
    nii = nib.load(str(Path(ds.image_root) / sid / 'SAX_seg.nii.gz'))
    seg = np.asarray(nii.dataobj); seg = seg[..., 0] if seg.ndim == 4 else seg
    heart = (nii.affine @ np.c_[np.argwhere(seg > 0).mean(0)[None], 1].T)[:3, 0]
    R = np.asarray(json.load(open(Path(ds.image_root) / sid / 'SAX_centre.json'))['scanner_to_world'], np.float64)[:3, :3]
    Ap = np.asarray(plane['A'].cpu(), np.float64)
    nrm = unit(np.cross(Ap[:, 0], Ap[:, 1]))
    ax = int(np.argmax(np.abs(R.T @ nrm)))
    view, up = [(-R[:, 0], R[:, 2]), (R[:, 1], R[:, 2]), (-R[:, 2], R[:, 1])][ax]
    return heart, Ap, Ap[:, 3], view, up


def draw(masks, r0, r1, c0, c1, path, SS=4):
    """Translucent fills and outlines of the given masks (one colour each), cropped, saved at half the drawing scale."""
    comp = Image.new('RGBA', ((c1 - c0) * SS, (r1 - r0) * SS), (0, 0, 0, 0))
    for colr, m_ in zip(PAL, masks):
        im_ = Image.new('RGBA', comp.size, (0, 0, 0, 0))
        d_ = ImageDraw.Draw(im_, 'RGBA')
        for cont in find_contours(ndi.gaussian_filter(m_[r0:r1, c0:c1].astype(float), 1.0), 0.5):
            pts = [(float(x_ * SS), float(y_ * SS)) for y_, x_ in cont]
            if len(pts) > 8:
                d_.polygon(pts, fill=colr + (46,))
                d_.line(pts + [pts[0]], fill=colr + (245,), width=6, joint='curve')
        comp = Image.alpha_composite(comp, im_)
    comp.resize((comp.width // 2, comp.height // 2), Image.LANCZOS).save(path)


def schematic(a):
    """Illustration of (d): smooth deformations of one real blood pool, spread set by the measured variance per weight."""
    dev = torch.device('cuda')
    w50 = dict(WEIGHTS)['50 (ours)']
    run, cfg, ds, gfn = setup(w50, dev)
    cfg.n_sampling_steps = a.steps
    sid = list(ds.ids)[a.subject]
    ws = WorldSubject(ds, sid, dev, 'stride2', ['psnr'], parse_la_views('4ch'))
    plane = {q['view']: q for q in ws.sax.la_planes(0)}['4ch']
    heart, Ap, org, view, up = view_of(ws, ds, sid, plane)
    m = plane['mask'].cpu().numpy()
    dm = display(m.astype(float), Ap, org, heart, view, up, order=1) > 0.5
    p = sample_prior(run['den'], run['cond'], cfg, ds, ds.conditioning(sid), ws.kept, dev, gfn, 0, stats=run['stats'])
    img = np.where(dm, display(ws.render_of(p)(plane, [0])[0].cpu().numpy() * m, Ap, org, heart, view, up), 0.0)
    dms = ndi.binary_erosion(ndi.gaussian_filter(dm.astype(float), 4.0) > 0.5, iterations=7)
    mk = (img > a.pool_level) & dms
    cc, n = ndi.label(mk)
    keep = 1 + np.argsort(np.bincount(cc.ravel())[1:])[::-1][:2]                            # the two ventricles
    base = ndi.binary_fill_holes(np.isin(cc, keep))
    base = ndi.gaussian_filter(base.astype(float), 4.0)                                    # smooth outline (illustration)
    var = json.load(open('assets/results/render_weight/variance_decomposition.json'))
    rng = np.random.default_rng(7)
    H, W = base.shape
    yy, xx = np.mgrid[:H, :W].astype(float)
    shapes, meta = {}, dict(mode='schematic', subject_index=a.subject, base='blood pool of seed 0, w_max = 50 (h2_latest), 4-chamber plane, two largest regions, smoothed 4 px',
                            deformation='smooth random displacement (Gaussian-filtered noise, 30 px), amplitude proportional to sqrt(variance per pixel)', weights={})
    fields = [(ndi.gaussian_filter(rng.normal(size=(H, W)), 30), ndi.gaussian_filter(rng.normal(size=(H, W)), 30)) for _ in range(3)]
    fields = [(fy / np.abs(fy).max(), fx / np.abs(fx).max()) for fy, fx in fields]
    for w in ('0', '5', '50'):
        amp = a.amp50 * np.sqrt(var[w]['var'] / var['50']['var'])
        ms = [ndi.map_coordinates(base, [yy + amp * fy, xx + amp * fx], order=1) > 0.5 for fy, fx in fields]
        shapes[w] = ms
        meta['weights'][w] = dict(variance_per_pixel_1e3=round(var[w]['var'] * 1e3, 1), amplitude_px=round(float(amp), 1))
    allm = np.any(np.concatenate([np.stack(v) for v in shapes.values()]), 0)
    ys_, xs_ = np.nonzero(allm)
    pad = 12
    r0, r1, c0, c1 = max(ys_.min() - pad, 0), min(ys_.max() + pad, H), max(xs_.min() - pad, 0), min(xs_.max() + pad, W)
    for w, ms in shapes.items():
        draw(ms, r0, r1, c0, c1, OUT / f'd_w{w}.png')
    json.dump(meta, open(OUT / 'd_meta.json', 'w'), indent=1)
    print(json.dumps(meta, indent=1))


def schematic3d(a):
    """3D illustration of (d): three subjects' blood pools, merged towards their common shape as the weight grows."""
    from figure1_assets import field, raymarch
    dev = torch.device('cuda')
    run, cfg, ds, gfn = setup('runs/lrz_ckpt/h2', dev)
    cfg.n_sampling_steps = a.steps
    sdfs, hearts, cams = [], [], None
    half, step = 66.0, 1.0
    var = json.load(open('assets/results/render_weight/variance_decomposition.json'))
    infos = []
    for idx in a.subjects3d:
        sid = list(ds.ids)[idx]
        ws = WorldSubject(ds, sid, dev, 'stride2', ['psnr'], parse_la_views('4ch'))
        nii = nib.load(str(Path(ds.image_root) / sid / 'SAX_seg.nii.gz'))
        seg = np.asarray(nii.dataobj); seg = seg[..., 0] if seg.ndim == 4 else seg
        infos.append((idx, sid, ws, seg, nii.affine))
        hearts.append((nii.affine @ np.c_[np.argwhere(seg > 0).mean(0)[None], 1].T)[:3, 0])
    centre = np.mean(hearts, 0)
    ax3 = [np.arange(centre[i] - half, centre[i] + half + 1e-6, step) for i in range(3)]
    G = np.stack(np.meshgrid(*ax3, indexing='ij'), -1)
    for idx, sid, ws, seg, aff in infos:
        p = sample_prior(run['den'], run['cond'], cfg, ds, ds.conditioning(sid), ws.kept, dev, gfn, 0, stats=run['stats'])
        f = field(p, G.reshape(-1, 3)).reshape(G.shape[:3])
        A = np.asarray(ws.sax.planes(0)[0]['A'].cpu(), np.float64)
        px = np.linalg.norm(aff[:3, :3], axis=0)
        sdf2 = np.stack([ndi.distance_transform_edt(seg[..., k] == 0, sampling=px[:2]) - ndi.distance_transform_edt(seg[..., k] > 0, sampling=px[:2]) for k in ws.kept], -1)
        ijk = (G.reshape(-1, 3) - A[:, 3]) @ np.linalg.inv(np.stack([A[:, 0], A[:, 1], A[:, 2]], 1)).T
        kf = np.interp(ijk[:, 2], ws.kept, np.arange(len(ws.kept)), left=-9, right=99)
        region = ndi.map_coordinates(sdf2, [ijk[:, 0], ijk[:, 1], kf], order=1, mode='constant', cval=60.0).reshape(G.shape[:3]) < 4.0
        mk = (ndi.gaussian_filter(f, 1.0) > a.pool_level) & region
        cc, n = ndi.label(mk)
        sizes = np.bincount(cc.ravel())[1:]
        mk = np.isin(cc, 1 + np.nonzero(sizes > 0.08 * sizes.max())[0])
        mk = ndi.binary_fill_holes(mk)
        sdf = ndi.distance_transform_edt(~mk) - ndi.distance_transform_edt(mk)            # mm, negative inside
        sdfs.append(ndi.gaussian_filter(sdf, 2.0))
        if cams is None:                                                                    # the camera of (a): first subject
            R = np.asarray(json.load(open(Path(ds.image_root) / sid / 'SAX_centre.json'))['scanner_to_world'], np.float64)[:3, :3]
            n_apex = np.array([0.0, 0.0, 1.0])
            side0 = unit(R[:, 1] - (R[:, 1] @ n_apex) * n_apex)
            left = unit(-R[:, 0] + (R[:, 0] @ n_apex) * n_apex)
            az, el = np.radians(55.0), np.radians(18.0)
            side = unit(np.cos(az) * side0 + np.sin(az) * left)
            w_ = unit(np.cos(el) * side - np.sin(el) * n_apex)
            v_ = unit(-n_apex - (-n_apex @ w_) * w_)
            cams = (np.cross(v_, w_), v_, w_)
    ref = np.mean(sdfs, 0)
    light = unit(-0.45 * cams[0] + 0.65 * cams[1] + 0.6 * cams[2])
    cols = [np.array(c_) / 255 for c_ in PAL]
    meta = dict(mode='schematic3d', subjects=a.subjects3d, model='h2 (main model), seed 0, 10 steps',
                shape='blood pool f(x) > pool level within 4 mm of the segmentation of the given slices; signed distance, smoothed 2 mm',
                blend='sdf_ref + alpha (sdf_i - sdf_ref), sdf_ref = mean of the three; alpha = sqrt(variance_w / variance_0)', weights={})
    imgs = {}
    for w in ('0', '5', '50'):
        alpha = float(np.sqrt(var[w]['var'] / var['0']['var']))
        layers = []
        for i, sd in enumerate(sdfs):
            sh_ = ref + alpha * (sd - ref)
            dens = np.clip(0.5 - sh_ / 1.2, 0, 1) * 1.2                                     # solid inside, soft 1.2 mm edge
            gx, gy, gz = np.gradient(sh_)
            nrm = np.stack([gx, gy, gz], -1); nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True) + 1e-9
            lam = np.abs(nrm @ light)
            col = cols[i][None, None, None] * (0.55 + 0.45 * lam[..., None]) + 0.25 * lam[..., None] ** 12
            rgba = np.concatenate([np.clip(col, 0, 1), dens[..., None]], -1)
            im = raymarch(rgba, np.array([x_[0] for x_ in ax3]), np.array([x_[-1] for x_ in ax3]), cams, centre, (900, 900), 62.0, 62.0, n_steps=500)
            layers.append(im)
        imgs[w] = layers
        meta['weights'][w] = dict(alpha=round(alpha, 3), variance_per_pixel_1e3=round(var[w]['var'] * 1e3, 1))
    allm = np.any([l[..., 3] > 0.05 for ls in imgs.values() for l in ls], 0)
    ys_, xs_ = np.nonzero(allm)
    pad = 10
    r0, r1, c0, c1 = max(ys_.min() - pad, 0), min(ys_.max() + pad, 900), max(xs_.min() - pad, 0), min(xs_.max() + pad, 900)
    for w, layers in imgs.items():
        comp = Image.new('RGBA', (c1 - c0, r1 - r0), (0, 0, 0, 0))
        for i, im in enumerate(layers):
            rgb = (np.clip(im[r0:r1, c0:c1, :3], 0, 1) * 255).astype(np.uint8)
            al = (np.clip(im[r0:r1, c0:c1, 3], 0, 1) * 0.33 * 255).astype(np.uint8)
            comp = Image.alpha_composite(comp, Image.fromarray(np.dstack([rgb, al]), 'RGBA'))
        SS = 3
        line_im = Image.new('RGBA', ((c1 - c0) * SS, (r1 - r0) * SS), (0, 0, 0, 0))
        d_ = ImageDraw.Draw(line_im, 'RGBA')
        for i, im in enumerate(layers):
            for cont in find_contours(ndi.gaussian_filter(im[r0:r1, c0:c1, 3], 1.0), 0.5):
                pts = [(float(x_ * SS), float(y_ * SS)) for y_, x_ in cont]
                if len(pts) > 12:
                    d_.line(pts + [pts[0]], fill=PAL[i] + (245,), width=5, joint='curve')
        comp = Image.alpha_composite(comp, line_im.resize(comp.size, Image.LANCZOS))
        comp.save(OUT / f'd_w{w}.png')
    json.dump(meta, open(OUT / 'd_meta.json', 'w'), indent=1)
    print(json.dumps(meta, indent=1))


def seg3d(a):
    """Illustration of (d) in the segmentation-surface style: the acquired segmentations (LV blood pool, myocardium, RV
    blood pool) of three subjects, interpolated between their slices into 3D, merged towards their common shape by
    sqrt(variance_w / variance_0); per weight the first subject's merged anatomy opaque, and the outlines of all three."""
    from figure1_assets import raymarch
    dev = torch.device('cuda')
    run, cfg, ds, gfn = setup('runs/lrz_ckpt/h2', dev)
    var = json.load(open('assets/results/render_weight/variance_decomposition.json'))
    infos, hearts = [], []
    for idx in a.subjects3d:
        sid = list(ds.ids)[idx]
        ws = WorldSubject(ds, sid, dev, 'stride2', ['psnr'], parse_la_views('4ch'))
        nii = nib.load(str(Path(ds.image_root) / sid / 'SAX_seg.nii.gz'))
        seg = np.asarray(nii.dataobj); seg = seg[..., 0] if seg.ndim == 4 else seg
        infos.append((sid, seg, nii.affine))
        if len(infos) == 1:
            ws_first = ws
        hearts.append((nii.affine @ np.c_[np.argwhere(seg > 0).mean(0)[None], 1].T)[:3, 0])
    centre = np.mean(hearts, 0)
    half, step = 66.0, 0.75
    ax3 = [np.arange(centre[i] - half, centre[i] + half + 1e-6, step) for i in range(3)]
    G = np.stack(np.meshgrid(*ax3, indexing='ij'), -1)
    shapes = []                                                                             # per subject: (3, X, Y, Z) signed distances (mm)
    for sid, seg, aff in infos:
        px = np.linalg.norm(aff[:3, :3], axis=0)
        ijk = (np.linalg.inv(aff) @ np.c_[G.reshape(-1, 3), np.ones(G[..., 0].size)].T)[:3]
        kmm = np.linalg.norm(aff[:3, 2])
        k_lv = [k for k in range(seg.shape[2]) if (seg[..., k] == 1).any()]
        base_k = min(k_lv) if aff[2, 2] * 0 == 0 else None
        out = []
        for c_ in (1, 2, 3):
            m2 = seg == c_ if c_ != 2 else (seg == 2) | (seg == 1)                           # myocardium surface: the outer wall (epicardium)
            sd = np.stack([ndi.distance_transform_edt(~m2[..., k], sampling=px[:2]) - ndi.distance_transform_edt(m2[..., k], sampling=px[:2])
                           if m2[..., k].any() else np.full(m2.shape[:2], 40.0) for k in range(seg.shape[2])], -1)
            sd = np.concatenate([np.full(sd.shape[:2] + (1,), 40.0), sd, np.full(sd.shape[:2] + (1,), 40.0)], -1)   # closed caps half a slice beyond
            v = ndi.map_coordinates(sd, [ijk[0], ijk[1], ijk[2] + 1], order=1, mode='nearest').reshape(G.shape[:3])
            out.append(ndi.gaussian_filter(v, 2.0 / step))
        lv, epi, rv = out
        myo = np.maximum(epi, -lv)                                                          # the wall: epicardium minus the LV cavity
        kk = ijk[2].reshape(G.shape[:3])
        apex_side = np.sign(np.mean([k_lv[-1] - k_lv[0]]))                                  # slices run from base to apex
        cut = (base_k + 0.35 - kk) * kmm * apex_side                                       # > 0 above the cut plane near the base
        shapes.append(np.stack([np.maximum(lv, cut), np.maximum(myo, cut), np.maximum(rv, cut)]))
    ref = np.mean(shapes, 0)
    R = np.asarray(json.load(open(Path(ds.image_root) / infos[0][0] / 'SAX_centre.json'))['scanner_to_world'], np.float64)[:3, :3]
    sid_a = list(ds.ids)[3]
    R = np.asarray(json.load(open(Path(ds.image_root) / sid_a / 'SAX_centre.json'))['scanner_to_world'], np.float64)[:3, :3]
    n_apex = np.array([0.0, 0.0, 1.0])
    side0 = unit(R[:, 1] - (R[:, 1] @ n_apex) * n_apex); left = unit(-R[:, 0] + (R[:, 0] @ n_apex) * n_apex)
    az, el = np.radians(55.0), np.radians(a.elevation_d)
    side = unit(np.cos(az) * side0 + np.sin(az) * left)
    w_ = unit(np.cos(el) * side - np.sin(el) * n_apex); v_ = unit(-n_apex - (-n_apex @ w_) * w_)
    cam = (np.cross(v_, w_), v_, w_)
    light = unit(-0.5 * cam[0] + 0.7 * cam[1] + 0.5 * cam[2])
    TIS = [np.array([0.80, 0.15, 0.20]), np.array([0.20, 0.62, 0.25]), np.array([0.93, 0.85, 0.20])]   # LV red, myocardium green, RV yellow
    lo, hi = np.array([x_[0] for x_ in ax3]), np.array([x_[-1] for x_ in ax3])

    def colour_density(sd3):
        wts = np.exp(-np.clip(sd3, -20, 20) / 1.0); wts /= wts.sum(0, keepdims=True)        # nearest tissue dominates, smooth everywhere
        rgb = np.zeros(sd3.shape[1:] + (3,))
        for c_ in range(3):
            sdc = ndi.gaussian_filter(sd3[c_], 1.0)
            gx, gy, gz = np.gradient(sdc)
            nrm = np.stack([gx, gy, gz], -1); nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True) + 1e-9
            lam = np.clip(nrm @ light, 0, 1)
            col = TIS[c_][None, None, None] * (0.45 + 0.55 * lam[..., None]) + 0.2 * lam[..., None] ** 14
            rgb += col * wts[c_][..., None]
        sdm = sd3.min(0)
        den = a.surface * np.exp(-(sd3 / 1.1) ** 2).sum(0) + a.interior * (sdm < 0)          # glass: surfaces stronger than the interior
        return np.clip(rgb, 0, 1), den

    A1 = np.asarray(ws_first.sax.planes(0)[0]['A'].cpu(), np.float64)
    nz = unit(A1[:, 2])
    seg1 = infos[0][1]
    k_lv = [k for k in ws_first.kept if (seg1[..., k] > 0).any()]
    shown_k = [k_lv[0], k_lv[len(k_lv) // 2], k_lv[-1]]
    tdev = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device='cuda')   # noqa: E731
    slabs = dict(origins=[tdev(A1[:, 3] + k * A1[:, 2]) for k in shown_k],
                 centres=[tdev(centre + ((A1[:, 3] + k * A1[:, 2] - centre) @ nz) * nz) for k in shown_k],
                 images=[tdev(ws_first.sax.image(0, k, [0])[0].cpu().numpy()) for k in shown_k], normal=tdev(nz), half=0.7, radius=46.0,
                 pinv=tdev(np.linalg.pinv(np.stack([A1[:, 0], A1[:, 1]], 1))), base=2.4, gain=0.0)

    top_cut = ((G - (A1[:, 3] + shown_k[0] * A1[:, 2])) @ nz) * -np.sign(nz @ (A1[:, 3] + shown_k[-1] * A1[:, 2] - A1[:, 3] - shown_k[0] * A1[:, 2]))
    def render(merged):
        rgb_t = np.zeros(merged[0].shape[1:] + (3,)); den_t = np.zeros(merged[0].shape[1:])
        merged = [np.maximum(mg, top_cut[None] + 2.0) for mg in merged]                     # the anatomy starts 2 mm below the top slice
        for mg, st in zip(merged, a.opacities):
            rgb, den = colour_density(mg)
            rgb_t += rgb * (den * st)[..., None]; den_t += den * st
        rgba = np.concatenate([rgb_t / np.maximum(den_t, 1e-9)[..., None], den_t[..., None]], -1)
        return raymarch(rgba, lo, hi, cam, centre, (900, 900), 64.0, 64.0, n_steps=900, slabs=slabs if a.with_slices else None)

    meta = dict(mode='seg3d', subjects=a.subjects3d, shape='acquired segmentations: LV blood pool, myocardial wall (epicardium minus LV cavity), RV blood pool; signed distance per slice, linear between slices, closed half a slice beyond the stack, smoothed 2 mm, cut open just below the basal LV slice',
                blend='sdf_ref + alpha (sdf_i - sdf_ref) per tissue; alpha = sqrt(variance_w / variance_0)', weights={})
    imgs = {}
    for w in ('0', '5', '50'):
        alpha = float(np.sqrt(var[w]['var'] / var['0']['var']))
        merged = [ref + alpha * (sh_ - ref) for sh_ in shapes]
        main_im = render(merged)
        sil = []
        for mg in merged:
            occ = np.clip(0.5 - mg.min(0) / 0.9, 0, 1)
            rgba = np.concatenate([np.ones(occ.shape + (3,)), (occ * 3.0)[..., None]], -1)
            sil.append(raymarch(rgba, lo, hi, cam, centre, (900, 900), 64.0, 64.0, n_steps=400)[..., 3])
        imgs[w] = (main_im, sil)
        meta['weights'][w] = dict(alpha=round(alpha, 3), variance_per_pixel_1e3=round(var[w]['var'] * 1e3, 1))
    allm = np.any([s_ > 0.3 for _, sl in imgs.values() for s_ in sl] + [im_[..., 3] > 0.3 for im_, _ in imgs.values()], 0)
    meta['opacities'] = a.opacities
    meta['slices'] = dict(subject=a.subjects3d[0], shown=[int(k) for k in shown_k], note='top, middle and bottom given SAX slices of the first subject, as image planes like (a); drawn only with --with-slices', drawn=bool(a.with_slices))
    ys_, xs_ = np.nonzero(allm)
    pad = 10
    r0, r1, c0, c1 = max(ys_.min() - pad, 0), min(ys_.max() + pad, 900), max(xs_.min() - pad, 0), min(xs_.max() + pad, 900)
    for w, (im_, sil) in imgs.items():
        rgb = (np.clip(im_[r0:r1, c0:c1, :3], 0, 1) * 255).astype(np.uint8)
        al = (np.clip(im_[r0:r1, c0:c1, 3], 0, 1) * 255).astype(np.uint8)
        comp = Image.fromarray(np.dstack([rgb, al]), 'RGBA')
        SS = 3
        line_im = Image.new('RGBA', ((c1 - c0) * SS, (r1 - r0) * SS), (0, 0, 0, 0))
        d_ = ImageDraw.Draw(line_im, 'RGBA')
        for i, sl in enumerate(sil):
            for cont in find_contours(ndi.gaussian_filter(sl[r0:r1, c0:c1], 1.0), 0.5):
                pts = [(float(x_ * SS), float(y_ * SS)) for y_, x_ in cont]
                if len(pts) > 12:
                    d_.line(pts + [pts[0]], fill=PAL[i] + (255,), width=6, joint='curve')
        comp = Image.alpha_composite(comp, line_im.resize(comp.size, Image.LANCZOS))
        comp.save(OUT / f'd_w{w}.png')
    json.dump(meta, open(OUT / 'd_meta.json', 'w'), indent=1)
    print(json.dumps(meta, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--weights', nargs='+', default=['0', '5', '50 (ours)'])
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--candidates', type=int, nargs='+', default=list(range(0, 40)))
    ap.add_argument('--steps', type=int, default=10)
    ap.add_argument('--pool-level', type=float, default=0.55)
    ap.add_argument('--schematic', action='store_true')
    ap.add_argument('--schematic3d', action='store_true')
    ap.add_argument('--seg3d', action='store_true')
    ap.add_argument('--opacities', type=float, nargs=3, default=[1.0, 0.6, 0.35], help='--seg3d: relative strength of the three anatomies')
    ap.add_argument('--with-slices', action='store_true', help='--seg3d: also draw the top, middle and bottom given slices')
    ap.add_argument('--elevation-d', type=float, default=18.0, help='--seg3d: camera elevation (degrees), as in (a)')
    ap.add_argument('--surface', type=float, default=0.12, help='--seg3d: absorption per mm on the surfaces of the anatomies')
    ap.add_argument('--interior', type=float, default=0.008, help='--seg3d: absorption per mm inside the anatomies')
    ap.add_argument('--subjects3d', type=int, nargs=3, default=[2, 3, 5])
    ap.add_argument('--subject', type=int, default=2, help='--schematic: subject of the base shape')
    ap.add_argument('--amp50', type=float, default=10.0, help='--schematic: displacement amplitude (display pixels) at w_max = 50')
    a = ap.parse_args()
    if a.seg3d:
        return seg3d(a)
    if a.schematic3d:
        return schematic3d(a)
    if a.schematic:
        return schematic(a)
    dev = torch.device('cuda')
    runs = {w: setup(p, dev) for w, p in WEIGHTS if w in a.weights}

    def renders(w, ws, e, plane, conv):
        run, cfg, ds, gfn = runs[w]
        cfg.n_sampling_steps = a.steps
        heart, Ap, org, view, up = conv
        m = plane['mask'].cpu().numpy()
        dm = display(m.astype(float), Ap, org, heart, view, up, order=1) > 0.5
        out = []
        for s in a.seeds:
            p = sample_prior(run['den'], run['cond'], cfg, ds, e, ws.kept, dev, gfn, s, stats=run['stats'])
            out.append(np.where(dm, display(ws.render_of(p)(plane, [0])[0].cpu().numpy() * m, Ap, org, heart, view, up), 0.0))
        return np.stack(out), dm

    def pool(img, dm):
        dms = ndi.binary_erosion(ndi.gaussian_filter(dm.astype(float), 4.0) > 0.5, iterations=7)
        mk = ndi.gaussian_filter(((img > a.pool_level) & dms).astype(float), 2.0) > 0.5
        cc, n = ndi.label(mk)
        if n:
            sizes = np.bincount(cc.ravel())[1:]
            mk = np.isin(cc, 1 + np.nonzero(sizes > 0.02 * sizes.max())[0])
        return mk

    def pool_filled(img, dm):
        return ndi.binary_fill_holes(pool(img, dm))                                       # display: holes filled

    ref = '50 (ours)' if '50 (ours)' in runs else a.weights[-1]
    _, _, ds, _ = runs[ref]
    chosen = None
    for idx in a.candidates:
        sid = list(ds.ids)[idx]
        ws = WorldSubject(ds, sid, dev, 'stride2', ['psnr'], parse_la_views('4ch'))
        la = {q['view']: q for q in ws.sax.la_planes(0)}
        if '4ch' not in la:
            continue
        conv = view_of(ws, ds, sid, la['4ch'])
        x, dm = renders(ref, ws, ds.conditioning(sid), la['4ch'], conv)
        mk = pool(x[0], dm)
        holes = int((ndi.binary_fill_holes(mk) & ~mk).sum())
        cc, n = ndi.label(mk)
        big = np.sort(np.bincount(cc.ravel())[1:])[::-1] if n else np.array([0])
        print(f'subject {idx}: holes {holes} px, components {n}, largest {big[:3].tolist()}', flush=True)
        if holes < 15 and n >= 2 and big[1] > 0.25 * big[0]:
            chosen = (idx, sid, ws, la['4ch'], conv)
            break
    assert chosen, 'no candidate without holes'
    idx, sid, ws, plane, conv = chosen
    e = ds.conditioning(sid)
    data = {w: renders(w, ws, e, plane, conv) for w in a.weights}
    masks = {w: np.stack([pool_filled(x, dm) for x in xs]) for w, (xs, dm) in data.items()}
    allm = np.any(np.concatenate(list(masks.values())), 0)
    ys_, xs_ = np.nonzero(allm)
    pad, SS = 12, 4
    r0, r1, c0, c1 = max(ys_.min() - pad, 0), min(ys_.max() + pad, allm.shape[0]), max(xs_.min() - pad, 0), min(xs_.max() + pad, allm.shape[1])
    meta = dict(subject_index=idx, seeds=a.seeds, steps=a.steps, pool_level=a.pool_level, plane='4ch', weights={})
    for w, mk in masks.items():
        comp = Image.new('RGBA', ((c1 - c0) * SS, (r1 - r0) * SS), (0, 0, 0, 0))
        for colr, m_ in zip(PAL, mk):
            im_ = Image.new('RGBA', comp.size, (0, 0, 0, 0))
            d_ = ImageDraw.Draw(im_, 'RGBA')
            for cont in find_contours(ndi.gaussian_filter(m_[r0:r1, c0:c1].astype(float), 1.0), 0.5):
                pts = [(float(x_ * SS), float(y_ * SS)) for y_, x_ in cont]
                if len(pts) > 8:
                    d_.polygon(pts, fill=colr + (46,))
                    d_.line(pts + [pts[0]], fill=colr + (245,), width=6, joint='curve')
            comp = Image.alpha_composite(comp, im_)
        tag = w.split()[0]
        comp.resize((comp.width // 2, comp.height // 2), Image.LANCZOS).save(OUT / f'd_w{tag}.png')
        iou = [float((mk[i] & mk[j]).sum() / max((mk[i] | mk[j]).sum(), 1)) for i in range(len(mk)) for j in range(i + 1, len(mk))]
        xs, dm = data[w]
        meta['weights'][tag] = dict(run=dict(WEIGHTS)[w], iou_pairs=[round(v, 3) for v in iou], mean_iou=round(float(np.mean(iou)), 3),
                                    std_between_samples=round(float(xs.std(0)[dm].mean()), 4))
    json.dump(meta, open(OUT / 'd_meta.json', 'w'), indent=1)
    print(json.dumps(meta, indent=1))


if __name__ == '__main__':
    main()
