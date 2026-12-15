"""
The evaluation (and INR training) data of a set of subjects, every method's ground truth: the preprocessed short-axis
cines held in memory (GPU by default, or pinned host RAM).

Per subject three files are read for training: SAX.nii.gz (the cropped cine, uint8), SAX_region.nii.gz (the sampling
region, fixed at preprocessing: pixels within the crop radius of the canonical z axis that are real image, not padding)
and SAX_centre.json (checked: a regular stack). Segmentations are never opened. For evaluation only, the long-axis
views (la_views, of the subjects la_subjects) are loaded too: LAX_<view>.nii.gz and LAX_<view>_region.nii.gz (the
plane's cut through the same sampling cylinder), in the same canonical pose and with the SAX stack's intensity clip,
so a network trained on SAX slices can be rendered and scored along them.

In memory:
  images     one flat uint8 buffer, per subject its full crop as (slices S, frames F, X, Y) -- the intensities as stored
             (uint8 = round(255 min(raw / clip, 1))), converted to [0, 1] floats only for what is drawn or shown.
             Slice-major, so one slice over all frames is contiguous (rendering, videos). Only the requested frames
             are read (--frames; frames are the slowest axis on disk, so ED-only reads the start of each file).
  masks      the sampling regions, one flat bool buffer, per subject (S, X, Y).
  rows       the pixels of the sampling regions: rows_ij (N, 2) int16 pixel indices and rows_k (N,) uint8 slice
             indices, grouped by subject (row_off) and slice -- what the samplers draw from.
  geometry   per subject the NIfTI affine (voxel (i, j, k) -> canonical world mm), unit pixel axes and the slice normal
             (for the PSF), pixel spacing, the cine's frame count T and the frame stride of the load.
  la         per subject with long-axis views: {view: (frames F, X, Y) uint8, region mask, affine, ...} (small).
No coordinates are stored: world positions are computed per draw from the affine (A @ [i, j, k, 1]).

Peak host memory while loading: the subjects being read by the worker threads (about 6 MB each); each is copied
straight into the preallocated buffer on its device.

Planes (for rendering and evaluation) are dicts {si, kind, k, index, between, view, mask, X, Y, F, A, axes, spacing,
frame_step}, each with its own geometry -- affine A (3, 4: voxel (i, j, k) -> world mm), unit pixel axes and normal
(axes, rows), pixel spacing, t per loaded frame (frame_step) -- so a renderer places pixels and orients the PSF per
plane: the acquired SAX slices (planes(si), kind 'sax', k = index), the planes halfway between adjacent slices
(intermediate_planes(si), kind 'interp', k = index + 0.5, region = the intersection of the two slices' regions; no
ground truth) and the long-axis views (la_planes(si), kind 'la', k = 0). plane_image() gives a plane's acquired
image. Predictions are stored back as NIfTI with the subject's / view's affine (save_nifti, save_plane_nifti).
"""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from . import subjects as subj
from .psf import PSF


def frame_slice(spec: str, n_frames: int) -> slice:
    """--frames all / ed / integer stride k -> the slice of frame numbers to load."""
    spec = str(spec).strip().lower()
    if spec == "all":
        return slice(0, n_frames, 1)
    if spec == "ed":
        return slice(0, 1, 1)
    try:
        k = int(spec)
    except ValueError:
        raise SystemExit(f"--frames {spec}: expected all, ed or a positive integer stride") from None
    if k < 1:
        raise SystemExit(f"--frames {spec}: the stride must be >= 1")
    return slice(0, n_frames, k)


LA_VIEWS = ("2ch", "3ch", "4ch")


def parse_la_views(spec) -> tuple[str, ...]:
    """--la-views '2ch,3ch,4ch' / 'none' / '' -> the views."""
    if spec is None or str(spec).strip().lower() in ("", "none", "off"):
        return ()
    views = tuple(v.strip().lower() for v in str(spec).split(",") if v.strip())
    bad = [v for v in views if v not in LA_VIEWS]
    if bad:
        raise SystemExit(f"--la-views: unknown views {bad} (choose from {', '.join(LA_VIEWS)})")
    return views


def _geometry(affine: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(A (3, 4), axes (3, 3) rows: unit pixel axes i, j and the plane normal, spacing (2,) mm) of a NIfTI affine."""
    A = np.asarray(affine, np.float64)[:3, :4]
    sp = np.linalg.norm(A[:, :2], axis=0)
    ui, uj = A[:, 0] / sp[0], A[:, 1] / sp[1]
    n = np.cross(ui, uj)
    return A, np.stack([ui, uj, n / np.linalg.norm(n)]), sp


geometry = _geometry                                      # public name: (A, axes, spacing) of a NIfTI affine


def _read_la(data_dir: Path, sid: str, view: str, frames: str) -> dict | None:
    """Long-axis view `view` of subject sid: image (F, X, Y) uint8 at the --frames selection, region mask (X, Y) and
    geometry; None if its files are missing or its region is empty."""
    d = Path(data_dir) / sid
    ip, rp = d / f"LAX_{view}.nii.gz", d / f"LAX_{view}_region.nii.gz"
    if not (ip.exists() and rp.exists()):
        return None
    img = nib.load(str(ip))
    if len(img.shape) != 4 or img.shape[2] != 1:
        raise ValueError(f"{sid}: LAX_{view} has shape {img.shape}, expected (X, Y, 1, frames)")
    if img.get_data_dtype() != np.uint8 or not (img.dataobj.slope == 1 and img.dataobj.inter == 0):
        raise ValueError(f"{sid}: LAX_{view} is not unscaled uint8")
    X, Y, _, T = (int(v) for v in img.shape)
    sl = frame_slice(frames, T)
    a = np.ascontiguousarray(np.asanyarray(img.dataobj[..., sl])[:, :, 0].transpose(2, 0, 1))      # (F, X, Y)
    m = np.asanyarray(nib.load(str(rp)).dataobj).reshape(X, Y) > 0
    if not m.any():
        return None
    A, axes, sp = _geometry(img.affine)
    return dict(view=view, image=a, mask=m, X=X, Y=Y, T=T, stride=sl.step, A=A, axes=axes, spacing=sp,
                affine=np.asarray(img.affine, np.float64), zooms=tuple(float(z) for z in img.header.get_zooms()),
                units=img.header.get_xyzt_units())


def _read_header(data_dir: Path, sid: str, radius_mm: float) -> dict:
    """Header, geometry and sampling region of one subject (the image intensities are not read)."""
    d = Path(data_dir) / sid
    meta = json.loads((d / "SAX_centre.json").read_text())
    if meta.get("layout", "stack") != "stack":
        raise ValueError(f"{sid}: SAX layout {meta.get('layout')} (single-slice files) is not supported")
    cyl = meta.get("cylinder") or {}
    if cyl and abs(float(cyl.get("radius_mm", radius_mm)) - radius_mm) > 1e-6:
        raise ValueError(f"{sid}: sampling radius {cyl['radius_mm']} mm, the directory's is {radius_mm} mm")
    img = nib.load(str(d / "SAX.nii.gz"))
    if len(img.shape) != 4:
        raise ValueError(f"{sid}: SAX.nii.gz has shape {img.shape}, expected (X, Y, slices, frames)")
    if img.get_data_dtype() != np.uint8:
        raise ValueError(f"{sid}: SAX.nii.gz is {img.get_data_dtype()}, expected uint8")
    slope, inter = img.dataobj.slope, img.dataobj.inter
    if not (slope == 1 and inter == 0):
        raise ValueError(f"{sid}: SAX.nii.gz has intensity scaling (slope {slope}, inter {inter})")
    X, Y, S, T = (int(v) for v in img.shape)
    if max(X, Y) >= 2 ** 15 or S > 255:
        raise ValueError(f"{sid}: crop {X} x {Y} x {S} exceeds the int16 / uint8 index tables")
    reg = nib.load(str(d / "SAX_region.nii.gz"))
    m = np.asanyarray(reg.dataobj)
    m = m.reshape(m.shape[:3])
    if m.shape != (X, Y, S):
        raise ValueError(f"{sid}: region mask {m.shape} does not match the image {(X, Y, S)}")
    if not np.allclose(reg.affine, img.affine, atol=1e-4):
        raise ValueError(f"{sid}: region mask and image affines differ")
    mask = np.ascontiguousarray((m > 0).transpose(2, 0, 1))                 # (S, X, Y)
    if not mask.any(axis=(1, 2)).all():
        raise ValueError(f"{sid}: a slice has an empty sampling region")
    return dict(id=sid, X=X, Y=Y, S=S, T=T, affine=np.asarray(img.affine, np.float64),
                zooms=tuple(float(z) for z in img.header.get_zooms()), units=img.header.get_xyzt_units(), mask=mask)


def _read_frames(data_dir: Path, sid: str, sl: slice) -> np.ndarray:
    """The requested frames of SAX.nii.gz as (S, F, X, Y) uint8, C-contiguous."""
    img = nib.load(str(Path(data_dir) / sid / "SAX.nii.gz"))
    a = np.asanyarray(img.dataobj[..., sl])                                  # (X, Y, S, F) uint8, no float copy
    if a.dtype != np.uint8:
        raise ValueError(f"{sid}: read {a.dtype}, expected uint8")
    return np.ascontiguousarray(a.transpose(2, 3, 0, 1))


class SaxSet:
    """The SAX cines and sampling regions of `ids` from the preprocessed directory `data_dir` (see the module
    docstring), on `device` ('cuda' or 'cpu'; cpu memory is pinned when CUDA is available); for evaluation also the
    long-axis views la_views of the subjects la_subjects (indices into ids; None: all)."""

    def __init__(self, data_dir: Path, ids: list[str], frames: str = "all", device: str = "cuda", workers: int = 8,
                 la_views=(), la_subjects=None):
        if not ids:
            raise ValueError("no subjects")
        self.data_dir, self.subjects, self.frames = Path(data_dir), list(ids), str(frames)
        self.device = torch.device(device)
        self.prep = subj.prep_config(self.data_dir)
        self.radius_mm = float(self.prep["prep"]["crop_radius_mm"])
        workers = max(1, workers)
        with ThreadPoolExecutor(workers) as ex:
            heads = list(ex.map(lambda s: _read_header(self.data_dir, s, self.radius_mm), self.subjects))
        self._heads = heads
        sls = [frame_slice(self.frames, h["T"]) for h in heads]
        F = [len(range(*sl.indices(h["T"]))) for sl, h in zip(sls, heads)]
        if min(F) < 1:
            raise ValueError("no frames selected")
        n = len(heads)
        sizes = [h["S"] * f * h["X"] * h["Y"] for h, f in zip(heads, F)]
        img_off = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
        msizes = [h["S"] * h["X"] * h["Y"] for h in heads]
        mask_off = np.concatenate([[0], np.cumsum(msizes)]).astype(np.int64)

        # the images: one preallocated buffer, filled subject by subject from the loader threads
        pin = self.device.type == "cpu" and torch.cuda.is_available()
        self.images = torch.empty(int(img_off[-1]), dtype=torch.uint8, device=self.device, pin_memory=pin)

        def fill(i):
            a = _read_frames(self.data_dir, self.subjects[i], sls[i])
            if a.shape != (heads[i]["S"], F[i], heads[i]["X"], heads[i]["Y"]):
                raise ValueError(f"{self.subjects[i]}: read {a.shape}")
            self.images[int(img_off[i]):int(img_off[i + 1])].copy_(torch.from_numpy(a).reshape(-1))

        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(fill, range(n)))

        # sampling regions and their pixel tables (grouped by subject, then slice)
        masks = np.concatenate([h["mask"].reshape(-1) for h in heads])
        rows = [np.argwhere(h["mask"]) for h in heads]                       # (N_s, 3): k, i, j, sorted
        row_off = np.concatenate([[0], np.cumsum([len(r) for r in rows])]).astype(np.int64)
        rows = np.concatenate(rows)
        dev = self.device
        self.masks = torch.from_numpy(masks).to(dev)
        self.rows_k = torch.from_numpy(rows[:, 0].astype(np.uint8)).to(dev)
        self.rows_ij = torch.from_numpy(rows[:, 1:].astype(np.int16)).to(dev)
        self.row_off = torch.from_numpy(row_off).to(dev)
        self.img_off = torch.from_numpy(img_off[:-1].copy()).to(dev)
        self.mask_off = torch.from_numpy(mask_off[:-1].copy()).to(dev)
        self._img_off, self._mask_off = img_off, mask_off
        self.dims = torch.tensor([[h["S"], f, h["X"], h["Y"]] for h, f in zip(heads, F)], dtype=torch.long,
                                 device=dev)                                 # S, F, X, Y
        self.T = torch.tensor([h["T"] for h in heads], dtype=torch.float32, device=dev)
        self.stride = torch.tensor([sl.step for sl in sls], dtype=torch.long, device=dev)
        self._F, self._stride = F, [sl.step for sl in sls]

        # geometry: affine (voxel -> world mm), unit pixel axes and slice normal, pixel spacing
        A = np.stack([h["affine"][:3, :4] for h in heads])                    # (n, 3, 4)
        sp = np.linalg.norm(A[:, :, :2], axis=1)                              # (n, 2) mm per pixel along i, j
        ui, uj = A[:, :, 0] / sp[:, :1], A[:, :, 1] / sp[:, 1:]
        nrm = np.cross(ui, uj)
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        self.A = torch.tensor(A, dtype=torch.float32, device=dev)
        self.axes = torch.tensor(np.stack([ui, uj, nrm], 1), dtype=torch.float32, device=dev)   # (n, 3, 3) rows
        self.spacing = torch.tensor(sp, dtype=torch.float32, device=dev)

        # long-axis views (evaluation only): small per-subject tensors
        self.la_views = tuple(la_views)
        self.la = [dict() for _ in range(n)]
        want = range(n) if la_subjects is None else sorted(set(int(i) for i in la_subjects))
        jobs = [(si, v) for si in want for v in self.la_views]
        with ThreadPoolExecutor(workers) as ex:
            got = list(ex.map(lambda j: _read_la(self.data_dir, self.subjects[j[0]], j[1], self.frames), jobs))
        for (si, v), r in zip(jobs, got):
            if r is None:
                print(f"note: {self.subjects[si]} has no usable LAX_{v} (missing or empty region); skipped")
                continue
            r["image"] = torch.from_numpy(r["image"]).to(dev)
            r["mask"] = torch.from_numpy(r["mask"]).to(dev)
            for key, val in (("A", r["A"]), ("axes", r["axes"]), ("spacing", r["spacing"])):
                r[key] = torch.tensor(val, dtype=torch.float32, device=dev)
            self.la[si][v] = r

    # ---------------------------------------------------------------------------------------------- sizes
    def __len__(self) -> int:
        return len(self.subjects)

    def n_slices(self, si: int) -> int:
        return self._heads[si]["S"]

    def n_frames(self, si: int) -> int:
        """Frames loaded for subject si."""
        return self._F[si]

    def shape(self, si: int) -> tuple[int, int]:
        return self._heads[si]["X"], self._heads[si]["Y"]

    @property
    def nbytes(self) -> dict:
        la = sum(r["image"].numel() + r["mask"].numel() for d in self.la for r in d.values())
        return dict(images=self.images.numel(), masks=self.masks.numel(),
                    rows=self.rows_ij.numel() * 2 + self.rows_k.numel(), la=la)

    def summary(self) -> str:
        S = [h["S"] for h in self._heads]
        crops = sorted({f"{h['X']}x{h['Y']}" for h in self._heads})
        b = self.nbytes
        return (f"{len(self)} subjects ({self.subjects[0]} .. {self.subjects[-1]}), {sum(S)} slices ({min(S)}-{max(S)} "
                f"per subject), frames {self.frames} ({min(self._F)}-{max(self._F)} loaded), crops "
                f"{', '.join(crops[:4])}{' ...' if len(crops) > 4 else ''}; {self.rows_k.numel() / 1e6:.2f} M region "
                f"pixels; images {b['images'] / 2 ** 20:.1f} MB + masks {b['masks'] / 2 ** 20:.1f} MB + region index "
                f"{b['rows'] / 2 ** 20:.1f} MB on {self.device}"
                + (f"; long-axis {'/'.join(self.la_views)} of {sum(1 for d in self.la if d)} subjects "
                   f"({b['la'] / 2 ** 20:.1f} MB)" if self.la_views else ""))

    # -------------------------------------------------------------------------------------------- images
    def volume_u8(self, si: int) -> torch.Tensor:
        """Subject si's stored crop (S, F, X, Y) uint8 (a view)."""
        S, F, X, Y = self._heads[si]["S"], self._F[si], self._heads[si]["X"], self._heads[si]["Y"]
        return self.images[int(self._img_off[si]):int(self._img_off[si + 1])].view(S, F, X, Y)

    def image(self, si: int, k: int, frames=None) -> torch.Tensor:
        """Slice k of subject si at the loaded frames `frames` (local indices; None: all) -> (F', X, Y) float32 in
        [0, 1], the full crop (mask it with mask())."""
        v = self.volume_u8(si)[k]
        if frames is not None:
            v = v[torch.as_tensor(list(frames), dtype=torch.long, device=v.device)]
        return v.float() / 255.0

    def mask(self, si: int, k: int) -> torch.Tensor:
        """The sampling region (X, Y) bool of slice k of subject si."""
        S, X, Y = self._heads[si]["S"], self._heads[si]["X"], self._heads[si]["Y"]
        return self.masks[int(self._mask_off[si]):int(self._mask_off[si + 1])].view(S, X, Y)[k]

    def frame_times(self, si: int, frames) -> torch.Tensor:
        """Cardiac phase t = original frame / T of the loaded frames `frames` (local indices) of subject si."""
        f = torch.as_tensor(list(frames), dtype=torch.float32, device=self.device)
        return f * self._stride[si] / self._heads[si]["T"]

    # -------------------------------------------------------------------------------------------- planes
    def _sax_geometry(self, si: int) -> dict:
        X, Y = self.shape(si)
        return dict(si=si, X=X, Y=Y, F=self._F[si], A=self.A[si], axes=self.axes[si], spacing=self.spacing[si],
                    frame_step=self._stride[si] / self._heads[si]["T"], view=None)

    def planes(self, si: int) -> list[dict]:
        """The acquired SAX slices of subject si as planes."""
        g = self._sax_geometry(si)
        return [dict(g, kind="sax", k=float(k), index=k, between=None, mask=self.mask(si, k))
                for k in range(self.n_slices(si))]

    def intermediate_planes(self, si: int) -> list[dict]:
        """The planes halfway between adjacent SAX slices of subject si (no ground truth); their region is the
        intersection of the two slices' regions."""
        g = self._sax_geometry(si)
        return [dict(g, kind="interp", k=k + 0.5, index=None, between=(k, k + 1),
                     mask=self.mask(si, k) & self.mask(si, k + 1))
                for k in range(self.n_slices(si) - 1)]

    def la_planes(self, si: int) -> list[dict]:
        """The loaded long-axis views of subject si as planes (empty if none were loaded)."""
        out = []
        for v, r in self.la[si].items():
            out.append(dict(si=si, kind="la", k=0.0, index=None, between=None, view=v, mask=r["mask"], X=r["X"],
                            Y=r["Y"], F=int(r["image"].shape[0]), A=r["A"], axes=r["axes"], spacing=r["spacing"],
                            frame_step=r["stride"] / r["T"]))
        return out

    def plane_image(self, plane: dict, frames=None) -> torch.Tensor:
        """The acquired image of a SAX or long-axis plane at the loaded frames `frames` (local indices; None: all):
        (F', X, Y) float32 in [0, 1], the full crop."""
        if plane["kind"] == "sax":
            return self.image(plane["si"], plane["index"], frames)
        if plane["kind"] != "la":
            raise ValueError(f"no acquired image for a plane of kind {plane['kind']}")
        v = self.la[plane["si"]][plane["view"]]["image"]
        if frames is not None:
            v = v[torch.as_tensor(list(frames), dtype=torch.long, device=v.device)]
        return v.float() / 255.0

    # ------------------------------------------------------------------------------------------ geometry
    def world_points(self, s: torch.Tensor, ijk: torch.Tensor, psf: PSF | None = None,
                     gen: torch.Generator | None = None) -> torch.Tensor:
        """World mm of voxel positions ijk (M, 3) (float pixel / slice indices) of subjects s (M,): (M, K, 3), K = the
        PSF's sample count -- each position plus K Gaussian offsets along its slice's pixel axes and normal -- or
        K = 1 without a PSF (psf None or psf.samples 0)."""
        A = self.A[s]                                                         # (M, 3, 4)
        p = torch.einsum("mij,mj->mi", A[:, :, :3], ijk.float()) + A[:, :, 3]
        if psf is None or not psf.enabled:
            return p[:, None]
        d = torch.randn(len(s), psf.k, 3, generator=gen, device=p.device) * psf.sigma_mm(self.spacing[s])[:, None]
        return p[:, None] + torch.einsum("mkc,mcd->mkd", d, self.axes[s])

    def affine(self, si: int) -> np.ndarray:
        return self._heads[si]["affine"].copy()

    # ----------------------------------------------------------------------------------------------- I/O
    def save_nifti(self, si: int, vol: torch.Tensor, path: Path) -> Path:
        """A predicted volume (S, F', X, Y) in [0, 1] of subject si (the loaded frames) -> uint8 NIfTI (X, Y, S, F')
        with the subject's affine (canonical world) and the frame interval of the load."""
        a = (vol.detach().float().clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy().transpose(2, 3, 0, 1)
        h = self._heads[si]
        img = nib.Nifti1Image(np.ascontiguousarray(a), h["affine"])
        z = h["zooms"]
        dt = z[3] * self._stride[si] if len(z) > 3 else 1.0
        img.header.set_zooms((z[0], z[1], z[2], dt))
        img.header.set_xyzt_units(*h["units"])
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        nib.save(img, str(path))
        return path

    def save_plane_nifti(self, plane: dict, vol: torch.Tensor, path: Path) -> Path:
        """A predicted long-axis plane (F', X, Y) in [0, 1] -> uint8 NIfTI (X, Y, 1, F') with the view's affine."""
        if plane["kind"] != "la":
            raise ValueError("save_plane_nifti is for long-axis planes; SAX volumes use save_nifti")
        r = self.la[plane["si"]][plane["view"]]
        a = (vol.detach().float().clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy().transpose(1, 2, 0)
        img = nib.Nifti1Image(np.ascontiguousarray(a[:, :, None]), r["affine"])
        z = r["zooms"]
        img.header.set_zooms((z[0], z[1], z[2], (z[3] if len(z) > 3 else 1.0) * r["stride"]))
        img.header.set_xyzt_units(*r["units"])
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        nib.save(img, str(path))
        return path
