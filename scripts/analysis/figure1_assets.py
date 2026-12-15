"""The image assets of Figure 1, from one validation subject and the main model (every other SAX slice given):
assets/figure1/assets/*.png and meta.json.

Everything is drawn with one orthographic camera. --view axis (default): the long axis is vertical with the base up,
seen from the patient's anterior side and from above the planes. --view frontal: the frontal view of the patient. The patient axes come from the preprocessing's scanner_to_world
rotation; nothing is mirrored (the view basis is right-handed).

  stack.png         the SAX stack on its acquired planes (given slices as images, withheld positions as outlines);
                    the slice spacing is multiplied by --explode for display
  hero.png          the generated Gaussians as shaded ellipsoids {x: (x - mu)^T Sigma^-1 (x - mu) = k^2}, coloured by
                    their intensity coefficient; rings mark the four planes rendered in the tiles
  detail.png        a close-up of the same ellipsoids
  flow_*.png        states of the same sampling path (noise ... sample), same camera and drawing
  render_*.png, acquired_*.png   renders of the Gaussians and the acquired images on a withheld SAX plane and the
                    2-, 3- and 4-chamber planes, resampled to the radiological display convention
  sample.png, mean.png, std.png  one sample, the mean of --samples samples and their standard deviation (withheld slice)

    python scripts/analysis/figure1_assets.py --index 3
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import torch
from PIL import Image
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'eval'))
from paper_qualitative import scores, setup  # noqa: E402

from cardiac_eval import metrics as ce  # noqa: E402
from cardiac_eval.sax import parse_la_views  # noqa: E402
from gaussgen.generative_prior.cardiac import slice_render as sr  # noqa: E402
from gaussgen.generative_prior.cardiac.probe_world import WorldSubject, sample_prior  # noqa: E402

OUT = Path('assets/figure1/assets')
RAMP = np.array([[0.03, 0.14, 0.27], [0.02, 0.33, 0.45], [0.05, 0.52, 0.60], [0.20, 0.74, 0.86], [0.66, 0.93, 0.97]])   # navy ... pale cyan
BLUE, NAVY = np.array([0.0, 0.396, 0.741]), np.array([0.0, 0.2, 0.35])
TISSUE = np.array([[0.62, 0.70, 0.76], [0.80, 0.15, 0.24], [0.12, 0.55, 0.20], [0.88, 0.80, 0.14]])   # other, LV pool, myocardium, RV pool
OUTSIDE = 0.22
VIEW_STYLE = {'sax': ('#0065BD', (-0.2, -1)), '2ch': ('#7B5EA7', (-1, 0.25)), '3ch': ('#0E8A9A', (0.15, 1)), '4ch': ('#E37222', (1, 0.1))}   # colour, screen direction of the label                                                                    # grey of tile pixels outside the sampling region
LIGHT = np.array([-0.45, 0.55, 0.70]) / np.linalg.norm([-0.45, 0.55, 0.70])                 # in view coordinates (right, up, to viewer)


def unit(x):
    return x / np.linalg.norm(x)


def ramp(t):
    t = np.clip(t, 0, 1) * (len(RAMP) - 1)
    i = np.minimum(t.astype(int), len(RAMP) - 2)
    return RAMP[i] * (1 - (t - i))[:, None] + RAMP[i + 1] * (t - i)[:, None]


class Canvas:
    """Orthographic RGBA canvas around `centre`: pixel (row, col) <-> view coordinates (a right, b up) in mm."""

    def __init__(self, cam, centre, ext_x, ext_y, ppmm):
        self.R, self.c, self.ex, self.ey, self.pp = np.stack(cam), centre, ext_x, ext_y, ppmm
        self.W, self.H = int(2 * ext_x * ppmm), int(2 * ext_y * ppmm)
        self.rgb, self.a = np.zeros((self.H, self.W, 3)), np.zeros((self.H, self.W))   # premultiplied

    def ab(self, r0=0, r1=None, c0=0, c1=None):
        r1, c1 = self.H if r1 is None else r1, self.W if c1 is None else c1
        a = (np.arange(c0, c1) + 0.5) / self.pp - self.ex
        b = self.ey - (np.arange(r0, r1) + 0.5) / self.pp
        return np.meshgrid(a, b)

    def over(self, col, al, r0=0, r1=None, c0=0, c1=None):
        sl = np.s_[r0:r1, c0:c1]
        self.rgb[sl] = self.rgb[sl] * (1 - al[..., None]) + col * al[..., None]
        self.a[sl] = self.a[sl] * (1 - al) + al

    def screen(self, p):
        """World point -> (x, y) as fractions of the canvas."""
        q = self.R @ (p - self.c)
        return float((q[0] + self.ex) / (2 * self.ex)), float((self.ey - q[1]) / (2 * self.ey))

    def save(self, path, crop=True, fade=0.0):
        a = self.a.copy()
        if fade:
            yy, xx = np.mgrid[:self.H, :self.W]
            a *= np.clip((1 - np.hypot(xx / self.W - 0.5, yy / self.H - 0.5) * 2) / fade, 0, 1)
        im = np.dstack([self.rgb / np.maximum(self.a, 1e-6)[..., None], a])
        im = Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8), 'RGBA')
        box = im.getbbox() if crop else None
        (im.crop(box) if box else im).save(path)
        return box or (0, 0, self.W, self.H)


def ellipsoids(cv: Canvas, mu, prec, rgb, alpha, k=1.0):
    """Shaded ellipsoids (x - mu)^T prec (x - mu) = k^2, painted far to near: the front surface of each one is found
    per pixel, lit by one light (diffuse + highlight) and made more opaque towards its silhouette."""
    m = (mu - cv.c) @ cv.R.T
    M = cv.R @ prec @ cv.R.T
    hvec = unit(LIGHT + np.array([0, 0, 1.0]))
    for i in np.argsort(m[:, 2]):
        if alpha[i] < 0.004:
            continue
        Mi = M[i]
        S = Mi[:2, :2] - np.outer(Mi[:2, 2], Mi[:2, 2]) / Mi[2, 2]
        C2 = k * k * np.linalg.inv(S)
        ha, hb = np.sqrt(C2[0, 0]), np.sqrt(C2[1, 1])
        c0, c1 = int(np.floor((m[i, 0] - ha + cv.ex) * cv.pp)), int(np.ceil((m[i, 0] + ha + cv.ex) * cv.pp))
        r0, r1 = int(np.floor((cv.ey - m[i, 1] - hb) * cv.pp)), int(np.ceil((cv.ey - m[i, 1] + hb) * cv.pp))
        c0, c1, r0, r1 = max(c0, 0), min(c1, cv.W), max(r0, 0), min(r1, cv.H)
        if c1 <= c0 or r1 <= r0:
            continue
        a, b = cv.ab(r0, r1, c0, c1)
        a, b = a - m[i, 0], b - m[i, 1]
        q = (S[0, 0] * a * a + 2 * S[0, 1] * a * b + S[1, 1] * b * b) / (k * k)
        lin = Mi[0, 2] * a + Mi[1, 2] * b
        disc = lin * lin - Mi[2, 2] * (Mi[0, 0] * a * a + 2 * Mi[0, 1] * a * b + Mi[1, 1] * b * b - k * k)
        s = (-lin + np.sqrt(np.maximum(disc, 0))) / Mi[2, 2]
        nx, ny, nz = Mi[0, 0] * a + Mi[0, 1] * b + Mi[0, 2] * s, Mi[0, 1] * a + Mi[1, 1] * b + Mi[1, 2] * s, lin + Mi[2, 2] * s
        nn = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-12
        nx, ny, nz = nx / nn, ny / nn, nz / nn
        diff = np.clip(nx * LIGHT[0] + ny * LIGHT[1] + nz * LIGHT[2], 0, 1)
        spec = np.clip(nx * hvec[0] + ny * hvec[1] + nz * hvec[2], 0, 1) ** 60
        rim = (1 - np.clip(nz, 0, 1)) ** 2
        col = rgb[i] * (0.34 + 0.66 * diff)[..., None] + 0.55 * spec[..., None] + 0.22 * rim[..., None] * np.array([0.75, 0.93, 1.0])
        aa = np.clip((1 - q) * np.sqrt(min(ha, hb) * max(ha, hb)) * cv.pp * 0.5, 0, 1) * (q < 1)
        al = np.maximum(alpha[i] * (0.62 + 0.38 * rim), 0.75 * spec * min(1.0, alpha[i] * 3)) * aa
        cv.over(np.clip(col, 0, 1), al, r0, r1, c0, c1)


def plane_coords(cv: Canvas, A, origin):
    """Per canvas pixel: the (i, j) grid coordinates where its view ray meets the plane origin + i A0 + j A1, and the
    world point."""
    a, b = cv.ab()
    o = cv.c + a[..., None] * cv.R[0] + b[..., None] * cv.R[1]
    sol = (o - origin) @ np.linalg.inv(np.stack([A[:, 0], A[:, 1], -cv.R[2]], 1)).T
    return sol[..., 0], sol[..., 1], origin + sol[..., :1] * A[:, 0] + sol[..., 1:2] * A[:, 1]


def ring(cv: Canvas, A, origin, heart, radius, color, width=0.9, fill=0.0, dashed=False, alpha=0.9):
    """A disc of `radius` mm around the plane's point nearest to `heart`, as an outline (and a faint fill)."""
    n = unit(np.cross(A[:, 0], A[:, 1]))
    c = heart - ((heart - origin) @ n) * n
    _, _, P = plane_coords(cv, A, origin)
    d = P - c
    r = np.linalg.norm(d, axis=-1)
    line = np.clip((width / 2 - np.abs(r - radius + width / 2)) * cv.pp + 0.5, 0, 1)
    if dashed:
        e1 = unit(A[:, 0])
        ang = np.arctan2(d @ np.cross(n, e1), d @ e1)
        line = line * ((np.floor(ang / (2 * np.pi) * 44) % 2) == 0)
    cv.over(np.broadcast_to(color, cv.rgb.shape), np.maximum(line * alpha, fill * (r < radius)))
    return c, n


def image_disc(cv: Canvas, img, A, origin, heart, radius, alpha=1.0, mask=None):
    n = unit(np.cross(A[:, 0], A[:, 1]))
    c = heart - ((heart - origin) @ n) * n
    i, j, P = plane_coords(cv, A, origin)
    val = ndi.map_coordinates(img, [i, j], order=1, mode='constant', cval=0.0)
    inside = (np.linalg.norm(P - c, axis=-1) < radius) & (i > 0) & (j > 0) & (i < img.shape[0] - 1) & (j < img.shape[1] - 1)
    if mask is not None:
        inside = inside & (ndi.map_coordinates(mask.astype(float), [i, j], order=1, mode='constant', cval=0.0) > 0.5)
    cv.over(np.repeat(np.clip(val, 0, 1)[..., None], 3, -1), inside.astype(float) * alpha)


def display(img, A, origin, heart, view, up, size=118.0, n=448, order=3):
    """The plane image resampled to a square display grid of `size` mm around the heart: `view` points from the plane
    to the viewer, `up` is the world direction shown upwards (both are projected onto the plane)."""
    nrm = unit(np.cross(A[:, 0], A[:, 1]))
    nrm = nrm if nrm @ view >= 0 else -nrm
    t = unit(up - (up @ nrm) * nrm)
    r = np.cross(t, nrm)                                                          # right x up = towards the viewer
    c = heart - ((heart - origin) @ nrm) * nrm
    d = size / n
    q, p = np.meshgrid((np.arange(n) + 0.5 - n / 2) * d, (np.arange(n) + 0.5 - n / 2) * d)
    W = c + q[..., None] * r - p[..., None] * t
    ij = (W - origin) @ np.linalg.pinv(A[:, :2]).T
    return ndi.map_coordinates(img, [ij[..., 0], ij[..., 1]], order=order, mode='constant', cval=0.0)


@torch.no_grad()
def field(params, pts, eps=1e-6, chunk=16384):
    """The PoU intensity field f(x) = sum_j c_j G_j(x) / (sum_k G_k(x) + eps) of chol-layout params at world points (M, 3)."""
    p = torch.as_tensor(np.asarray(params)[:, :10], dtype=torch.float32, device='cuda')
    mu = p[:, :3] * sr.LAYOUT['length_scale']
    L = sr.chol_L(p)
    c = torch.nn.functional.softplus(p[:, 9])
    out = []
    for i in range(0, len(pts), chunk):
        x = torch.as_tensor(pts[i:i + chunk], dtype=torch.float32, device='cuda')
        q = torch.einsum('mkd,kde->mke', x[:, None, :] - mu[None], L)
        g = torch.exp(-0.5 * (q * q).sum(-1))
        out.append(((g * c).sum(-1) / (g.sum(-1) + eps)).cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def raymarch(vol, lo, hi, cam, centre, size_px, ext_x, ext_y, n_steps=900, slabs=None):
    """Orthographic emission-absorption render of an RGBA volume (X, Y, Z, 4: colour, absorption per mm) on the world
    box [lo, hi]. Returns RGBA (H, W, 4), colour not premultiplied."""
    v = torch.as_tensor(np.ascontiguousarray(vol), dtype=torch.float32, device='cuda').permute(3, 2, 1, 0)[None]
    u_, v_, w_ = (torch.as_tensor(a, dtype=torch.float32, device='cuda') for a in cam)
    lo_t, hi_t = (torch.as_tensor(a, dtype=torch.float32, device='cuda') for a in (lo, hi))
    c = torch.as_tensor(centre, dtype=torch.float32, device='cuda')
    W_, H_ = size_px
    sx = ((torch.arange(W_, device='cuda') + 0.5) / W_ * 2 - 1) * ext_x
    sy = (1 - (torch.arange(H_, device='cuda') + 0.5) / H_ * 2) * ext_y
    Bv, Av = torch.meshgrid(sy, sx, indexing='ij')
    depth = float(torch.linalg.norm(hi_t - lo_t))
    dt = depth / n_steps
    col = torch.zeros(H_, W_, 3, device='cuda'); T = torch.ones(H_, W_, device='cuda')
    jit = torch.rand(H_, W_, device='cuda', generator=torch.Generator(device='cuda').manual_seed(0)) * dt   # breaks up banding
    for t in torch.linspace(depth / 2, -depth / 2, n_steps, device='cuda'):
        P = c + Av[..., None] * u_ + Bv[..., None] * v_ + (t - jit)[..., None] * w_
        g = (P - lo_t) / (hi_t - lo_t) * 2 - 1
        smp = torch.nn.functional.grid_sample(v, g[None, None], align_corners=True, padding_mode='zeros')[0, :, 0]
        sig, rgb = smp[3], smp[:3].permute(1, 2, 0)
        if slabs is not None:                                                         # acquired slabs, evaluated exactly
            occ_all = torch.zeros_like(sig); sig_s = torch.zeros_like(sig); val_s = torch.zeros_like(sig)
            for o, cc, img in zip(slabs['origins'], slabs['centres'], slabs['images']):
                d = (P - o) @ slabs['normal']
                q = P - cc; q = q - (q @ slabs['normal'])[..., None] * slabs['normal']
                r = torch.linalg.norm(q, dim=-1)
                occ = ((slabs['half'] - d.abs()) / 0.3 + 0.5).clamp(0, 1) * ((slabs['radius'] - r) / 0.5 + 0.5).clamp(0, 1)
                ij = (P - o) @ slabs['pinv'].T                                              # pixel coordinates (i, j)
                gg = torch.stack([ij[..., 1] / (img.shape[1] - 1) * 2 - 1, ij[..., 0] / (img.shape[0] - 1) * 2 - 1], -1)
                val = torch.nn.functional.grid_sample(img[None, None], gg[None], align_corners=True, padding_mode='border')[0, 0]
                val = torch.where(r > slabs['radius'] - 1.2, torch.full_like(val, 0.35), val)
                val_s = torch.where(occ > occ_all, val, val_s); occ_all = torch.maximum(occ_all, occ)
            sig_s = occ_all * (slabs['base'] + slabs['gain'] * val_s.clamp(0, 1) ** 1.4)
            sig = sig * (1 - 0.7 * occ_all)
            tot = sig + sig_s
            rgb = (rgb * sig[..., None] + (0.06 + 0.94 * val_s.clamp(0, 1))[..., None] * sig_s[..., None]) / tot.clamp_min(1e-9)[..., None]
            sig = tot
        a = 1 - torch.exp(-sig * dt)
        col += (T * a)[..., None] * rgb
        T = T * (1 - a)
    al = 1 - T
    return torch.cat([(col / al.clamp_min(1e-6)[..., None]).clamp(0, 1), al[..., None]], -1).cpu().numpy()


def draw_lines(cv: Canvas, polylines, color, alpha, width_mm=0.35, ss=3):
    """Antialiased polylines (lists of world points) over the canvas, one colour and opacity."""
    from PIL import ImageDraw
    img = Image.new('L', (cv.W * ss, cv.H * ss), 0)
    d = ImageDraw.Draw(img)
    for pl in polylines:
        q = (np.asarray(pl) - cv.c) @ cv.R.T
        xy = np.stack([(q[:, 0] + cv.ex) * cv.pp * ss, (cv.ey - q[:, 1]) * cv.pp * ss], 1)
        if len(xy) > 1:
            d.line([tuple(p) for p in xy], fill=255, width=max(1, int(round(width_mm * cv.pp * ss))), joint='curve')
    m = np.asarray(img.resize((cv.W, cv.H), Image.BOX), np.float32) / 255
    cv.over(np.broadcast_to(np.asarray(matplotlib.colors.to_rgb(color)), cv.rgb.shape), m * alpha)


def save_gray(a, path):
    Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).save(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', default='runs/lrz_ckpt/h2')
    ap.add_argument('--index', type=int, default=3)
    ap.add_argument('--split', default='val')
    ap.add_argument('--out', default=None, help='default: assets/figure1/assets')
    ap.add_argument('--steps', type=int, default=10)
    ap.add_argument('--samples', type=int, default=8)
    ap.add_argument('--explode', type=float, default=3.0, help='display factor on the slice spacing of the stack')
    ap.add_argument('--k', type=float, default=1.0, help='ellipsoid level in standard deviations')
    ap.add_argument('--view', default='axis', choices=['axis', 'frontal'], help='axis: long axis vertical, base up; frontal: frontal view of the patient')
    ap.add_argument('--hero-view', default='axis', choices=['axis', 'frontal'], help='view of the Gaussians and of the sampling path')
    ap.add_argument('--elevation', type=float, default=18.0, help='axis view: angle (degrees) between the view direction and the SAX planes')
    ap.add_argument('--color', default='tissue', choices=['tissue', 'intensity'], help='colour of the solid ellipsoids')
    ap.add_argument('--stack-radius', type=float, default=70.0, help='radius (mm) of the circular crop of the stack slices')
    ap.add_argument('--lax-ring', type=float, default=50.0, help='radius (mm) of the long-axis plane outlines in the hero')
    ap.add_argument('--azimuth', type=float, default=55.0, help='axis view: degrees from anterior towards the patient\'s left')
    ap.add_argument('--slab-half', type=float, default=0.7, help='half thickness (mm) of the image planes in (a)')
    ap.add_argument('--disc-view', default='sax', help="plane rendered inside the Gaussians: sax (the withheld slice of (c)), 2ch, 3ch, 4ch, or 'auto' for the long-axis view facing the camera most")
    ap.add_argument('--slab-base', type=float, default=2.4, help='slab absorption per mm where the image is black')
    ap.add_argument('--slab-gain', type=float, default=0.0, help='extra slab absorption per mm where the image is white')
    ap.add_argument('--slab-radius', type=float, default=46.0, help='radius (mm) of the acquired slabs in (a)')
    ap.add_argument('--disc', type=float, default=42.0, help='radius (mm) of the rendered plane inside the hero')
    ap.add_argument('--front', type=float, default=0.6, help='opacity factor of the ellipsoids in front of that plane')
    ap.add_argument('--window', type=float, default=0.07, help='SAX plane in the hero: opacity factor of the ellipsoids between that plane and the camera')
    ap.add_argument('--detail', type=float, nargs=2, default=[34.0, -22.0], help='centre of the close-up (mm right, up of the heart)')
    ap.add_argument('--near', type=float, default=5.0, help='Gaussians within this distance (mm) of the ventricles are drawn solid')
    a = ap.parse_args()
    global OUT
    OUT = Path(a.out) if a.out else OUT
    OUT.mkdir(parents=True, exist_ok=True)
    dev = torch.device('cuda')
    lp = ce.LPIPS(dev)
    run, cfg, ds, gfn = setup(a.run, dev, a.split)
    cfg.n_sampling_steps = a.steps
    sid = list(ds.ids)[a.index]
    ws = WorldSubject(ds, sid, dev, 'stride2', ['psnr'], parse_la_views('2ch,3ch,4ch'))
    e = ds.conditioning(sid)
    S = ws.sax.n_slices(0)
    A = np.asarray(ws.sax.planes(0)[0]['A'].cpu(), np.float64)
    la = {q['view']: q for q in ws.sax.la_planes(0)}
    # --- anatomy from the segmentation of the acquired stack (for the heart's position and for display only)
    nii = nib.load(str(Path(ds.image_root) / sid / 'SAX_seg.nii.gz'))
    seg = np.asarray(nii.dataobj); seg = seg[..., 0] if seg.ndim == 4 else seg
    aff = nii.affine
    frame_err = float(np.abs(aff[:3, :4] - A).max())
    idx = np.argwhere(seg > 0)
    heart = (aff @ np.c_[idx.mean(0)[None], 1].T)[:3, 0]
    dist = ndi.distance_transform_edt(seg == 0, sampling=np.linalg.norm(aff[:3, :3], axis=0))
    area = [(seg[..., k] > 0).sum() for k in range(seg.shape[2])]
    # --- patient axes in the canonical world frame (z: base -> apex), from the preprocessing's scanner_to_world
    R = np.asarray(json.load(open(Path(ds.image_root) / sid / 'SAX_centre.json'))['scanner_to_world'], np.float64)[:3, :3]
    right_p, ant, sup = R[:, 0], R[:, 1], R[:, 2]                                 # scanner RAS+ axes as world vectors
    n_apex = np.array([0.0, 0.0, 1.0])
    ks = [k for k in range(S) if area[k] > 0]
    apex_k = ks[-1] if (A[:, 2] @ n_apex) > 0 else ks[0]
    # --- camera: the frontal view of the patient (seen from anterior, superior up, the patient's left on the right)
    if a.view == 'frontal':
        w, v = ant, sup
    else:                                                                         # long axis vertical, base up: seen from the anterior side, from above
        side0 = unit(ant - (ant @ n_apex) * n_apex)
        left = unit(-right_p + (right_p @ n_apex) * n_apex)                                    # RAS +x is the patient's right
        az = np.radians(a.azimuth)
        side = unit(np.cos(az) * side0 + np.sin(az) * left)
        el = np.radians(a.elevation)
        w = unit(np.cos(el) * side - np.sin(el) * n_apex)
        v = unit(-n_apex - (-n_apex @ w) * w)
    u = np.cross(v, w)
    cam = (u, v, w)
    cam_h = (np.cross(sup, ant), sup, ant) if a.hero_view == 'frontal' else cam    # camera of the Gaussians
    meta = dict(subject_index=a.index, split=a.split, model=f"{run['name']}@{run['step']}", sampling_steps=a.steps, given_slices=[int(k) for k in ws.kept],
                withheld_slices=[int(k) for k in ws.held], frame_check_max_abs_diff_to_nifti_affine=frame_err, scanner_to_world_det=float(np.linalg.det(R)), long_axis_in_scanner_RAS=(R.T @ n_apex).round(3).tolist(),
                apex_slice=int(apex_k), basal_area_px=int(area[ks[0] if apex_k == ks[-1] else ks[-1]]), apical_area_px=int(area[apex_k]),
                view=a.view, camera=dict(right=u.round(3).tolist(), up=v.round(3).tolist(), to_viewer=w.round(3).tolist()), explode=a.explode, ellipsoid_sigma=a.k)
    # --- one sample and its path
    traj = []
    params = sample_prior(run['den'], run['cond'], cfg, ds, e, ws.kept, dev, gfn, 0, stats=run['stats'], trajectory=traj)
    mean, std = run['stats']
    samples = [params] + [sample_prior(run['den'], run['cond'], cfg, ds, e, ws.kept, dev, gfn, s, stats=run['stats']) for s in range(1, a.samples)]

    def geometry(p):
        t = torch.as_tensor(p[:, :10], dtype=torch.float32)
        L = sr.chol_L(t).double().numpy()
        st = sr.chol_state(t)
        inten = next(np.asarray(val).reshape(len(p), -1)[:, 0] for key, val in st.items() if 'int' in key or 'feat' in key or 'amp' in key)
        return (t[:, :3] * sr.LAYOUT['length_scale']).double().numpy(), L @ L.transpose(0, 2, 1), inten, L

    mu, prec, inten, L = geometry(params)
    ijk = np.rint((np.linalg.inv(aff) @ np.c_[mu, np.ones(len(mu))].T)[:3].T).astype(int)
    ok = np.all((ijk >= 0) & (ijk < np.array(seg.shape)), 1)
    d_heart = np.full(len(mu), 1e3); d_heart[ok] = dist[ijk[ok, 0], ijk[ok, 1], ijk[ok, 2]]
    sig_max = 1.0 / np.sqrt(np.linalg.eigvalsh(prec)[:, 0])
    near = (d_heart <= a.near) & (sig_max < 22)
    lo, hi = np.percentile(inten[near], [3, 97])
    tone = (inten - lo) / (hi - lo + 1e-9)
    vol = 1.0 / np.sqrt(np.linalg.det(prec))                                      # prod of the three sigmas
    ghost = 0.05 * np.clip(120.0 / vol, 0.05, 1.0) ** 0.5
    alpha = np.where(near, 0.80, ghost)
    lab = np.zeros(len(mu), int); lab[ok] = seg[ijk[ok, 0], ijk[ok, 1], ijk[ok, 2]]   # tissue at the centre: 1 LV pool, 2 myocardium, 3 RV pool
    col = ramp(tone)
    if a.color == 'tissue':
        col = np.where(near[:, None], TISSUE[np.clip(lab, 0, 3)], col)
    meta_tissue = {n: int((near & (lab == i)).sum()) for i, n in enumerate(('other', 'LV blood pool', 'LV myocardium', 'RV blood pool'))}
    meta.update(gaussians=int(len(mu)), drawn_solid=int(near.sum()), intensity_range=[float(lo), float(hi)])
    # --- hero: the ellipsoids, with the render of one plane in place (default: the withheld short-axis slice of (c))
    rend = ws.render_of(params)
    planes = {'sax': None, **{vname: la[vname] for vname in ('2ch', '3ch', '4ch') if vname in la}}
    kh = min(ws.held, key=lambda q: abs(q - S / 2))
    planes['sax'] = ws.sax.planes(0)[kh]
    org_h = A[:, 3] + kh * A[:, 2]
    A_of = lambda v: np.asarray(planes[v]['A'].cpu(), np.float64)                         # noqa: E731
    org_of = lambda v: org_h if v == 'sax' else A_of(v)[:, 3]                              # noqa: E731
    nrm_of = lambda v: unit(np.cross(A_of(v)[:, 0], A_of(v)[:, 1]))                         # noqa: E731
    dv = a.disc_view if a.disc_view != 'auto' else max([v for v in ('2ch', '3ch', '4ch') if v in planes], key=lambda v: abs(nrm_of(v) @ cam_h[2]))
    nd = nrm_of(dv)
    front = (mu - org_of(dv)) @ nd * np.sign(nd @ cam_h[2]) > 0                              # on the viewer's side of that plane
    cv = Canvas(cam_h, heart, *((88, 80, 15) if a.hero_view == 'frontal' else (58, 62, 16)))
    ellipsoids(cv, mu[~front], prec[~front], col[~front], alpha[~front], a.k)
    image_disc(cv, rend(planes[dv], [0])[0].cpu().numpy(), A_of(dv), org_of(dv), heart, a.disc, mask=planes[dv]['mask'].cpu().numpy())
    # line of sight of every centre onto that plane: `hides` are the Gaussians between its disc and the camera
    cd = heart - ((heart - org_of(dv)) @ nd) * nd
    s_hit = ((org_of(dv) - mu) @ nd) / (cam_h[2] @ nd)
    on_disc = np.linalg.norm(mu + s_hit[:, None] * cam_h[2] - cd, axis=1)
    hides = front & (on_disc < a.disc)
    fade = np.where(hides, a.window, 1.0) if dv == 'sax' else np.where(near, a.front, 1.0)   # SAX: open a window onto the plane
    ellipsoids(cv, mu[front], prec[front], col[front], (alpha * fade)[front], a.k)
    anchors = {}
    for vname, (colr, d) in VIEW_STYLE.items():
        if vname not in planes:
            continue
        rad = a.disc if vname == dv else a.lax_ring
        c, nrm = ring(cv, A_of(vname), org_of(vname), heart, rad, np.asarray(matplotlib.colors.to_rgb(colr)), width=0.8 if vname == dv else 0.7, alpha=0.95)
        b1 = unit(A_of(vname)[:, 0] - (A_of(vname)[:, 0] @ nrm) * nrm); b2 = np.cross(nrm, b1)
        phi = np.linspace(0, 2 * np.pi, 720, endpoint=False)
        pts = c + rad * (np.cos(phi)[:, None] * b1 + np.sin(phi)[:, None] * b2)
        sd = d[0] * cam_h[0] + d[1] * cam_h[1]
        anchors[vname] = cv.screen(pts[int(np.argmax(pts @ sd))])
    box = cv.save(OUT / 'hero.png', fade=0.22)
    meta['hero'] = dict(colour=a.color, solid_by_tissue=meta_tissue, view=a.hero_view, ppmm=cv.pp, canvas=[cv.W, cv.H], crop=list(box), disc_view=dv, disc_radius_mm=a.disc,
                        in_front_of_plane=int((front & near).sum()), behind_plane=int((~front & near).sum()), anchors=anchors,
                        view_colours={k: v[0] for k, v in VIEW_STYLE.items()})
    # --- detail: a close-up at the heart's centre
    from gaussgen.gaussian_splatting_chol.implemented import render as grender
    psf_cov = grender.psf_covariance64(ws.fm['psf'], planes['sax'], torch.device('cpu'))   # SAX profile: its 8 mm axis is visible in this view
    psf_cov = np.zeros((3, 3)) if psf_cov is None else psf_cov.cpu().numpy().astype(np.float64)
    prec_psf = np.linalg.inv(np.linalg.inv(prec) + psf_cov[None])
    sig = 1.0 / np.sqrt(np.linalg.eigvalsh(prec))                                   # ascending precision -> descending sigma
    nzs = unit(A[:, 2])
    sig_n = np.sqrt(np.einsum('i,kij,j->k', nzs, np.linalg.inv(prec), nzs))                  # extent along the SAX normal
    # candidates must be seen: on the viewer's side of the rendered plane, or with a line of sight that misses its disc
    seen = (front & ~hides) | (~front & (on_disc > a.disc + 4))
    cand = np.nonzero(near & (seen if dv == 'sax' else front) & (sig[:, 0] > 2.5) & (sig[:, 0] < 7.0))[0]
    low = [c_ for c_ in cand if cv.screen(mu[c_])[1] > 0.62 and cv.screen(mu[c_])[0] < 0.62]          # near the inset (lower left)
    if dv == 'sax':                                                                # keep the inset's box clear of the plane's label
        lx_, ly_ = anchors['sax']
        low = [c_ for c_ in low if not (lx_ - 0.07 < cv.screen(mu[c_])[0] < lx_ + 0.19 and ly_ - 0.12 < cv.screen(mu[c_])[1] < ly_ + 0.07)]
    cand = np.array(low) if len(low) else cand
    # the one the slice profile changes most on screen: growth of its extent along the screen's vertical (the SAX normal)
    vv = cam_h[1]
    cov = np.linalg.inv(prec)
    grow = np.sqrt(np.einsum('i,kij,j->k', vv, cov + psf_cov[None], vv) / np.einsum('i,kij,j->k', vv, cov, vv))
    pick = cand[np.argmax(grow[cand] * (lab[cand] > 0))] if len(cand) else int(np.argmax(near))
    jx = int(pick)
    pext = float(max(6.0, 1.25 * np.sqrt(np.linalg.eigvalsh(np.linalg.inv(prec_psf[jx]))).max()))
    one = lambda P, colr: (lambda c_: (ellipsoids(c_, mu[[jx]], P[None], np.asarray(colr)[None], np.array([0.92]), a.k), c_)[1])(Canvas(cam_h, mu[jx], pext, pext, 450 / pext))   # noqa: E731
    one(prec[jx], col[jx]).save(OUT / 'psf_gauss.png', crop=False)
    one(np.linalg.inv(psf_cov + 1e-9 * np.eye(3)), np.array([0.55, 0.60, 0.66])).save(OUT / 'psf_profile.png', crop=False)
    one(prec_psf[jx], col[jx]).save(OUT / 'psf_sum.png', crop=False)
    meta['psf_gaussian'] = dict(plane='sax', index=jx, growth_on_screen=round(float(grow[jx]), 2), sigma_along_normal_mm=round(float(sig_n[jx]), 2), tissue=int(lab[jx]), sigma_mm=sig[jx].round(2).tolist(), sigma_with_psf_mm=(1.0 / np.sqrt(np.linalg.eigvalsh(prec_psf[jx]))).round(2).tolist(),
                                screen=cv.screen(mu[jx]), panel_mm=2 * pext)
    nz = unit(A[:, 2])
    meta['detail'] = dict(centre_offset_mm=list(a.detail), width_mm=30, height_mm=30, psf_cov_mm2=psf_cov.round(3).tolist(),
                          psf_sigma_mm=np.sqrt(np.linalg.eigvalsh(psf_cov)).round(2).tolist(), slice_normal_on_screen=[float(nz @ cam_h[0]), float(nz @ cam_h[1])])
    # --- the sampling path, same camera
    card = lab > 0                                                                # final centre in LV pool, myocardium or RV pool
    rng = np.random.default_rng(1)
    rand = matplotlib.colors.hsv_to_rgb(np.stack([rng.uniform(0, 1, len(mu)), np.full(len(mu), 0.62), np.full(len(mu), 0.88)], 1))
    for t_frac in (0.0, 0.3, 0.6):
        i = min(round(t_frac * a.steps), len(traj) - 1)
        zmu, zprec, zint, _ = geometry((traj[i][0] * std + mean).numpy())
        zvol = 1.0 / np.sqrt(np.linalg.det(zprec))
        b = t_frac ** 0.8
        zcol = (1 - b) * rand + b * TISSUE[np.clip(lab, 0, 3)]
        cv = Canvas(cam_h, heart, 72, 72, 9)
        ellipsoids(cv, zmu[card], zprec[card], zcol[card], (0.75 * np.clip(150.0 / zvol, 0.04, 1.0) ** 0.5)[card], a.k)
        cv.save(OUT / f'flow_{t_frac:.1f}.png', crop=False, fade=0.45)
    meta['flow'] = dict(shown=int(card.sum()), colour='random hue at noise, blended towards the tissue colour with weight t^0.8')
    # --- (a): the given slices as grey slabs with their images; around them the intensity field of the sample (blue)
    ez = unit(A[:, 2])
    half3 = np.array([78.0, 78.0, 68.0]); step3 = 0.5
    ax3 = [np.arange(heart[i] - half3[i], heart[i] + half3[i] + 1e-6, step3) for i in range(3)]
    lo3, hi3 = np.array([x_[0] for x_ in ax3]), np.array([x_[-1] for x_ in ax3])
    G3 = np.stack(np.meshgrid(*ax3, indexing='ij'), -1)
    fvol = field(params, G3.reshape(-1, 3)).reshape(G3.shape[:3])
    # display crop: within 6 mm of the segmentation of the given slices, interpolated linearly between them
    pxmm = np.linalg.norm(aff[:3, :3], axis=0)
    sdf = np.stack([ndi.distance_transform_edt(seg[..., k] == 0, sampling=pxmm[:2]) - ndi.distance_transform_edt(seg[..., k] > 0, sampling=pxmm[:2])
                    for k in ws.kept], -1)
    Minv = np.linalg.inv(np.stack([A[:, 0], A[:, 1], A[:, 2]], 1))
    ijk3 = (G3.reshape(-1, 3) - A[:, 3]) @ Minv.T
    kf = np.interp(ijk3[:, 2], ws.kept, np.arange(len(ws.kept)), left=-9, right=99)
    dmap = ndi.map_coordinates(sdf, [ijk3[:, 0], ijk3[:, 1], kf], order=1, mode='constant', cval=60.0).reshape(G3.shape[:3])
    region = 1 / (1 + np.exp((dmap - 6.0) / 1.5))
    b = np.clip((fvol - 0.30) / 0.50, 0, 1)
    bs = ndi.gaussian_filter(b, 1.5)
    gx, gy, gz = np.gradient(bs)
    nrm = np.stack([gx, gy, gz], -1); nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True) + 1e-9
    light = unit(-0.45 * cam[0] + 0.65 * cam[1] + 0.6 * cam[2])
    lam = np.abs(nrm @ light)
    deep, cyan = np.array([0.0, 0.33, 0.70]), np.array([0.22, 0.80, 0.95])
    colr = (deep[None, None, None] * (1 - b[..., None]) + cyan[None, None, None] * b[..., None]) * (0.45 + 0.55 * lam[..., None]) + 0.25 * lam[..., None] ** 10
    dens = region * (0.010 + 0.80 * b ** 2)
    rgba = np.concatenate([np.clip(colr, 0, 1), dens[..., None]], -1)
    tdev = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device='cuda')    # noqa: E731
    slabs = dict(origins=[tdev(A[:, 3] + k * A[:, 2]) for k in ws.kept],
                 centres=[tdev(heart + ((A[:, 3] + k * A[:, 2] - heart) @ ez) * ez) for k in ws.kept],
                 images=[tdev(ws.sax.image(0, k, [0])[0].cpu().numpy()) for k in ws.kept], normal=tdev(ez), half=a.slab_half, radius=a.slab_radius,
                 pinv=tdev(np.linalg.pinv(np.stack([A[:, 0], A[:, 1]], 1))), base=a.slab_base, gain=a.slab_gain)
    ext_x, ext_y = 78.0, 78.0
    ppmm = 9.0
    im3 = raymarch(rgba, lo3, hi3, cam, heart, (int(2 * ext_x * ppmm), int(2 * ext_y * ppmm)), ext_x, ext_y, slabs=slabs)
    out = Image.fromarray((np.clip(im3, 0, 1) * 255).astype(np.uint8), 'RGBA')
    bb = out.getbbox(); out.crop(bb).save(OUT / 'stack.png')
    meta['stack3d'] = dict(slabs=[int(k) for k in ws.kept], slab_radius_mm=a.slab_radius, plane_half_thickness_mm=a.slab_half, elevation_deg=a.elevation, azimuth_deg=a.azimuth,
                           volume='intensity field f(x) of the shown sample (seed 0), bright structures (blood pools) opaque, 0.5 mm grid',
                           crop='within 6 mm of the segmentation of the given slices, linear between them (display only)', no_display_stretch=True)
    # --- tiles in the radiological display convention
    meta['planes'] = {}

    def convention(name, nrm):
        if name == 'sax':
            return n_apex, ant, 'seen from the apex, anterior up'
        ax = int(np.argmax(np.abs(R.T @ nrm)))
        return [(-right_p, sup, 'sagittal-like: seen from the patient\'s left, superior up'),
                (ant, sup, 'coronal-like: seen from the front, superior up'),
                (-sup, ant, 'axial-like: seen from the feet, anterior up')][ax]

    tiles = {}
    for name, p in planes.items():
        Ap = np.asarray(p['A'].cpu(), np.float64)
        org = Ap[:, 3] + (float(p['k']) if name == 'sax' else 0.0) * Ap[:, 2]
        m = p['mask'].cpu().numpy()
        img = rend(p, [0])[0].cpu().numpy(); gt = ws.sax.plane_image(p, [0])[0].cpu().numpy()
        view, up, text = convention(name, unit(np.cross(Ap[:, 0], Ap[:, 1])))
        dm = display(m.astype(float), Ap, org, heart, view, up, order=1) > 0.5
        tiles[name] = (Ap, org, view, up, dm, m, gt)
        save_gray(np.where(dm, display(img * m, Ap, org, heart, view, up), OUTSIDE), OUT / f'render_{name}.png')
        save_gray(np.where(dm, display(gt, Ap, org, heart, view, up), OUTSIDE), OUT / f'acquired_{name}.png')
        ps, ss, lpv = scores(img, gt, m, lp)
        meta['planes'][name] = dict(display=text, normal=unit(np.cross(Ap[:, 0], Ap[:, 1])).round(3).tolist(), psnr=round(ps, 2), ssim=round(ss, 3), lpips=round(lpv, 3))
    # --- sample, mean and spread on the withheld slice
    Ap, org, view, up, dm, m, gt = tiles['sax']
    p = planes['sax']
    xs = np.stack([rend(p, [0])[0].cpu().numpy()] + [ws.render_of(q)(p, [0])[0].cpu().numpy() for q in samples[1:]])
    save_gray(display(xs[0] * m, Ap, org, heart, view, up) * dm, OUT / 'sample.png')
    save_gray(display(xs.mean(0) * m, Ap, org, heart, view, up) * dm, OUT / 'mean.png')
    sd = np.clip(display(xs.std(0) * m, Ap, org, heart, view, up, order=1) / 0.12, 0, 1) * dm
    Image.fromarray((plt.get_cmap('magma')(sd)[..., :3] * 255).astype(np.uint8)).save(OUT / 'std.png')
    meta['withheld_slice'] = dict(shown=int(kh), samples=a.samples, psnr_sample=round(scores(xs[0], gt, m, lp)[0], 2), psnr_mean=round(scores(xs.mean(0), gt, m, lp)[0], 2),
                                  std_colour_range=[0, 0.12])
    json.dump(meta, open(OUT / 'meta.json', 'w'), indent=1)
    print(json.dumps(meta, indent=1))


if __name__ == '__main__':
    main()
