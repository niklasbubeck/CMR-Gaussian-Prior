"""
Whole-subject evaluation, the same for every method (cardiac_eval; the implicit baselines' training and
fine-tuning scripts, gaussgen through its own render callback): every SAX slice and the
loaded long-axis views (2ch / 3ch / 4ch planes, never trained on: an interpolation test with ground truth) of a subject
rendered at all loaded frames (shared/render.py, each plane through its own PSF) and compared with the acquired images
over the sampling region (PSNR), the repository's shared montages (cardiac_eval.images) as PNG stills and, with more
than one frame loaded, videos: one montage for the SAX stack (per slice GT | rendering(s), each rendering labelled with
its PSNR, held-out slices marked), one for the LA views (GT | rendering through the long-axis profile | without PSF |
the SAX stack linearly interpolated onto the view | rendering through the SAX profile), one for the planes halfway
between adjacent SAX slices, which have no ground truth (GT k | rendering(s) | GT k + 1). Every image is shown as the
metrics see it: black outside the sampling region, the ground truth included. Optionally the renderings are saved as
NIfTI with the subject's / view's affine. Plus the argument groups.
"""
from pathlib import Path

import torch

from . import images as ce_images, metrics as ce
from .cli import str2bool

save_stills, write_video = ce_images.save_stills, ce_images.write_video


def add_video_args(g, subjects_help: str, save_nifti: bool = False, volume_eval: bool = True,
                   render_points: bool = True, video_subjects: int = 2) -> None:
    """--volume-eval, --video-subjects, --video-scale, --video-fps, --render-points, --save-nifti (default save_nifti)
    into group g."""
    if volume_eval:
        g.add_argument("--volume-eval", type=str2bool, default=True, metavar="BOOL",
                       help="Run the whole-subject evaluation (videos, stills) at all. Default: %(default)s")
    g.add_argument("--video-subjects", type=int, default=video_subjects,
                   help=f"{subjects_help} Default: %(default)s")
    g.add_argument("--video-scale", type=float, default=1.0,
                   help="Extra scale of the montage images, on top of their automatic integer enlargement to ~320 px "
                        "(cardiac_eval.images.DISPLAY_PX; nearest neighbour). Default: %(default)s")
    g.add_argument("--video-fps", type=int, default=10, help="Default: %(default)s")
    if render_points:
        g.add_argument("--render-points", type=int, default=2 ** 18,
                       help="Network points per forward pass when rendering (pixels x PSF samples). "
                            "Default: %(default)s")
    add_nifti_arg(g, save_nifti)


def add_nifti_arg(g, default: bool) -> None:
    g.add_argument("--save-nifti", type=str2bool, default=default, metavar="BOOL",
                   help="Save the renderings of the whole-subject evaluation as uint8 NIfTI with the subject's / view's "
                        "affine (SAX: X, Y, slices, frames; each LA view: X, Y, 1, frames) to predictions/. "
                        "Default: %(default)s")


def psnr(gt: list[torch.Tensor], rec: list[torch.Tensor], masks: list[torch.Tensor] | None = None) -> float:
    """PSNR pooled over all region pixels (masks[s] (X, Y); all pixels without masks) of all slices (T, X, Y)."""
    sse = n = 0.0
    for i, (g, r) in enumerate(zip(gt, rec)):
        a, b = ce.squared_error(r, g, None if masks is None else masks[i])
        sse, n = sse + a, n + b
    return ce.psnr_from_mse(sse / n) if n else float("nan")


def apply_masks(vols: list[torch.Tensor], masks: list[torch.Tensor]) -> list[torch.Tensor]:
    """Slices (T, X, Y) blacked out outside masks (X, Y)."""
    return [ce.blackout(v, m) for v, m in zip(vols, masks)]


def _slug(label: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in label).strip("_")


@torch.no_grad()
def stack_linear_on_plane(sax, si: int, plane: dict, kept, frames, device) -> torch.Tensor:
    """The acquired SAX stack of subject si sampled at the region pixels of `plane` (a long-axis view) from the
    slices `kept` only: bilinear within a slice and linear between the two nearest kept slices around each pixel, the
    nearest kept slice beyond the kept range (the long-axis counterpart of holdout.linear) -- black outside the
    slices' crop and sampling region. (F', X, Y) in [0, 1] at the plane's loaded frames `frames`, each from the SAX
    frame of the nearest cardiac phase. Display only (the long-axis montage), never a metric. Geometry in float64."""
    dev = torch.device(device)
    frames = list(frames)
    out = torch.zeros(len(frames), plane["X"], plane["Y"], device=dev)
    ij = plane["mask"].to(dev).nonzero()
    kept = sorted(int(k) for k in kept)
    if not len(ij) or not kept or not frames:
        return out
    A = plane["A"].to(dev, torch.float64)                                        # (3, 4): plane ijk -> world mm
    x = ij[:, :1].double() * A[:, 0] + ij[:, 1:2].double() * A[:, 1] + float(plane["k"]) * A[:, 2] + A[:, 3]
    g = sax.planes(si)[0]
    As = g["A"].to(dev, torch.float64)                                           # (3, 4): SAX ijk -> world mm
    ijk = torch.linalg.solve(As[:, :3], (x - As[:, 3]).T).T                      # (N, 3) SAX voxel coordinates
    kt = torch.tensor(kept, dtype=torch.float64, device=dev)
    kf = ijk[:, 2].clamp(kt[0], kt[-1])               # beyond the kept range: the nearest kept slice (holdout.linear)
    pos = torch.searchsorted(kt, kf.contiguous())                                # first kept slice >= kf
    ia, ib = (pos - 1).clamp(min=0), pos.clamp(max=len(kept) - 1)
    hit = (pos < len(kept)) & (kt[ib] == kf)                                     # exactly on a kept slice
    ia = torch.where(hit, ib, ia)
    ka, kb = kt[ia], kt[ib]
    w = torch.where(kb > ka, (kf - ka) / (kb - ka), torch.zeros_like(kf)).float()
    X, Y = sax.shape(si)
    inside = (ijk[:, 0] >= 0) & (ijk[:, 0] <= X - 1) & (ijk[:, 1] >= 0) & (ijk[:, 1] <= Y - 1)
    t = torch.tensor(frames, dtype=torch.float64) * plane["frame_step"]          # cardiac phase of each frame
    f_sax = (t / g["frame_step"]).round().long().clamp(0, sax.n_frames(si) - 1).tolist()
    S = sax.n_slices(si)
    vol = torch.stack([sax.image(si, k, f_sax) for k in range(S)]).to(dev)      # (S, F', X, Y)
    reg = torch.stack([sax.mask(si, k) for k in range(S)]).to(dev).float()       # (S, X, Y)
    i0, j0 = ijk[:, 0].floor(), ijk[:, 1].floor()
    di, dj = (ijk[:, 0] - i0).float(), (ijk[:, 1] - j0).float()
    i0, j0 = i0.long(), j0.long()
    ka_i, kb_i = kt[ia].long(), kt[ib].long()

    def bilinear(k):                                                             # (N, F') of slices k (N,)
        acc = 0.0
        for oi, oj, wt in ((0, 0, (1 - di) * (1 - dj)), (1, 0, di * (1 - dj)), (0, 1, (1 - di) * dj), (1, 1, di * dj)):
            a, b = (i0 + oi).clamp(0, X - 1), (j0 + oj).clamp(0, Y - 1)
            acc = acc + wt[:, None] * vol[k, :, a, b]
        return acc

    def nearest_region(k):
        return reg[k, ijk[:, 0].round().long().clamp(0, X - 1), ijk[:, 1].round().long().clamp(0, Y - 1)]

    val = (1 - w)[:, None] * bilinear(ka_i) + w[:, None] * bilinear(kb_i)                # (N, F')
    ok = inside & ((1 - w) * nearest_region(ka_i) + w * nearest_region(kb_i) >= 0.5)
    out[:, ij[:, 0], ij[:, 1]] = torch.where(ok[:, None], val, torch.zeros_like(val)).T
    return out.clamp_(0, 1)


def _la_columns(sax, si: int, planes: list[dict], frames: list, renders: list, recs: list, held,
                device) -> list[tuple[str, list]]:
    """The long-axis montage's predictions when every render callback honours slice-profile overrides
    (cardiac_eval.planes): per method its rendering through the views' own (long-axis) slice profile and without a
    PSF, then the SAX stack's fitted slices linearly interpolated onto the views (stack_linear_on_plane), then per
    method its rendering through the SAX slice profile -- the counterpart of that interpolation."""
    g = sax.planes(si)[0]
    sa_profile = dict(axes=g["axes"], spacing=g["spacing"], kind="sax")
    held = {int(k) for k in held}
    kept = [k for k in range(sax.n_slices(si)) if k not in held]
    own = [(f"{label} LA PSF", rec) for (label, _), rec in zip(renders, recs)]
    nopsf = [(f"{label} no PSF", [r(dict(p, profile="none"), f) for p, f in zip(planes, frames)])
             for label, r in renders]
    lin = [("SA linear", [stack_linear_on_plane(sax, si, p, kept, f, device) for p, f in zip(planes, frames)])]
    sapsf = [(f"{label} SA PSF", [r(dict(p, profile=sa_profile), f) for p, f in zip(planes, frames)])
             for label, r in renders]
    return own + nopsf + lin + sapsf


@torch.no_grad()
def evaluate_subject(sax, si: int, renders: list[tuple[str, object]], device, stem: Path, *, fps: int = 10,
                     scale: float = 1.0, video: bool = True, nifti_dir: Path | None = None, interp: bool = True,
                     held=(), title: str = "", la_profiles: bool = True) -> dict:
    """Subject si of sax rendered by each (label, render(plane, frames)) of renders at all its SAX slices and loaded
    long-axis views, all loaded frames. Returns {"psnr": {label: SAX PSNR}, "psnr_la": {label: LA PSNR} (empty without
    LA views), "files": {...}} -- PSNR over the sampling regions. video: the montages (cardiac_eval.images) <stem>.png
    (SAX: per slice GT | renderings, PSNR per rendering, held: the held-out slice indices, marked), <stem>_la.png (LA
    views) and <stem>_interp.png (the planes halfway between adjacent SAX slices, no ground truth: GT k | renderings |
    GT k + 1; interp=False: none), each end-diastole over ~end-systole, plus <stem>.mp4 / _la.mp4 / _interp.mp4 when
    more than one frame is loaded; title: the montages' first header line (default: the stem name); nifti_dir:
    <nifti_dir>/<stem name>_<label>_sax.nii.gz and ..._la<view>.nii.gz.
    la_profiles (default) and render callbacks that honour slice-profile overrides (`supports_profiles`,
    cardiac_eval.planes; both shared renderers do): the LA montage shows per view GT | <label> LA PSF (the view's own
    profile, the metric's rendering) | <label> no PSF | SA linear (the kept SAX slices linearly interpolated onto the
    view, stack_linear_on_plane) | <label> SA PSF (through the SAX slices' profile, the counterpart of SA linear) --
    display only: the returned PSNRs and every metric stay those of the views' own profile."""
    out = dict(psnr={}, psnr_la={}, files={})
    stem, title = Path(stem), title or Path(stem).name
    held_names = {f"s{k}" for k in held}
    for group, planes in (("sax", sax.planes(si)), ("la", sax.la_planes(si))):
        if not planes:
            continue
        frames = [range(p["F"]) for p in planes]
        masks = [p["mask"].to(device) for p in planes]
        gt = [ce.blackout(sax.plane_image(p).to(device), m) for p, m in zip(planes, masks)]   # as the metrics see it
        recs = [[render(p, f) for p, f in zip(planes, frames)] for _, render in renders]
        out["psnr" if group == "sax" else "psnr_la"] = {label: psnr(gt, rec, masks)
                                                        for (label, _), rec in zip(renders, recs)}
        if video:
            suffix = "" if group == "sax" else "_la"
            names = [f"s{p['index']}" for p in planes] if group == "sax" else [p["view"] for p in planes]
            head = (f"{title}: SAX slices" if group == "sax" else
                    f"{title}: long-axis views {'/'.join(names)} (never fitted)")
            preds = [(label, rec) for (label, _), rec in zip(renders, recs)]
            if group == "la" and la_profiles and all(getattr(r, "supports_profiles", False) for _, r in renders):
                preds = _la_columns(sax, si, planes, frames, renders, recs, held, device)
                head += ("; LA PSF / SA PSF: rendered through the long-axis / SAX slice profile, no PSF: point "
                         "samples, SA linear: the fitted SAX slices linearly interpolated onto the view")
            frames_, _ = ce_images.comparison(gt, preds, masks, names, head, scale, held=held_names)
            out["files"].update({k + suffix: v for k, v in ce_images.save(frames_, stem.with_name(stem.name + suffix),
                                                                           fps).items()})
        if video and interp and group == "sax" and len(planes) > 1:
            mids = sax.intermediate_planes(si)
            mid_recs = [[render(m, range(sax.n_frames(si))) for m in mids] for _, render in renders]
            a, b = zip(*(m["between"] for m in mids))
            frames_ = ce_images.between([gt[k] for k in a], [(label, r) for (label, _), r in zip(renders, mid_recs)],
                                        [gt[k] for k in b], [masks[k] for k in a], [masks[k] for k in b],
                                        [(f"s{i}", f"s{i}.5", f"s{j}") for i, j in zip(a, b)],
                                        f"{title}: planes halfway between SAX slices", scale)
            out["files"].update({k + "_interp": v for k, v in
                                 ce_images.save(frames_, stem.with_name(stem.name + "_interp"), fps).items()})
        if nifti_dir is not None:
            for (label, _), rec in zip(renders, recs):
                base = Path(nifti_dir) / f"{stem.name}_{_slug(label)}"
                if group == "sax":
                    sax.save_nifti(si, torch.stack(rec), base.with_name(base.name + "_sax.nii.gz"))
                else:
                    for p, r in zip(planes, rec):
                        sax.save_plane_nifti(p, r, base.with_name(base.name + f"_la{p['view']}.nii.gz"))
    return out
