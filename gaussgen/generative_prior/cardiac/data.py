"""
Pairing fitted cardiac primitives (targets) with sparse SAX slices (conditioning).

This is the only place in `generative_prior` that touches cardiac data. The core
modules stay faithful to the paper; everything domain-specific lives here.

What the data actually is
-------------------------
* **Targets**: primitive sets fitted to the diffusion-densified volumes, read
  from a `build_dataset` directory. D = 12 (mean 3, log-scale 3, quaternion 4,
  logit-weight 1, intensity 1) rather than the paper's 14, because there is no
  RGB -- MR intensity is a single channel.

* **Conditioning**: `sa_ED_cropped.nii.gz`, the end-diastolic short-axis stack,
  (128, 128, n_slices). In-plane 1.83 mm, **through-plane 10 mm** -- the sparse
  acquisition the whole proposal is about.

Conditioning and target come from the same file
-----------------------------------------------
This module used to read the 4D cine `sa_cropped.nii.gz` and pick the ED phase
itself, as the argmax of LV cavity volume in `seg_sa_cropped.nii.gz`. That was
wrong in three ways at once, because the *target* primitives are fitted to a
volume densified from `sa_ED_cropped.nii.gz`:

1. **Different crop.** The two files share an affine 3x3 but not its
   translation: `sa_cropped` sits a near-integer voxel offset away, measured at
   a consistent -44 in y plus a subject-varying x shift. Same acquisition,
   different window.
2. **Different normalisation.** `sa_ED_cropped` reaches exactly 1.0; the cine
   tops out anywhere in 0.70-1.00.
3. **Different phase.** The LV-argmax rule disagreed with the frame in
   `sa_ED_cropped` by one phase on most subjects sampled, and by more on some.

Reading the ED file directly removes all three by construction -- conditioning
and target are now the same voxels -- and drops a `get_fdata()` over a ~65 MB 4D
segmentation per subject that existed only to recompute a phase the filename
already states.

The SAX slice normal matches the densified frame exactly (0.00 degrees on all 16
subjects checked) and the in-plane axes agree, so slices map into the cardiac
frame through the affine with no resampling ambiguity.
"""

from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch


# --------------------------------------------------------------------------- #
# Geometry
# --------------------------------------------------------------------------- #

def slice_geometry(affine: np.ndarray, shape: tuple[int, int], n_slices: int,
                   R: np.ndarray, origin: np.ndarray, length_scale_mm: float,
                   thickness_mm: float) -> np.ndarray:
    """Per-pixel geometry of a SAX stack, in the cardiac frame.

    This replaces the paper's Plucker ray coordinates. Plucker encodes a *line*,
    which is the right object for a perspective camera. An MR slice is not a
    line -- it is a parallel-projection sample of a plane, integrating over a
    slab of tissue. So each pixel carries instead:

        0:3  its 3D position in the normalised cardiac frame
        3:6  the slice normal in the cardiac frame
        6:7  slice thickness in mm, scaled

    The thickness channel is the one that matters most for this problem: it is
    how the model is told *how much tissue each observation averages over*, which
    is precisely the partial-observation gap the reconstruction has to fill.

    Voxel index i is array axis 0 (the image row), j is axis 1 (the column).
    Until 2026-10-09 these were swapped, which put the position of pixel (c, r)
    at pixel (r, c) -- an in-plane transpose; a subject's own fit rendered at
    those positions scored ~14 dB against its slices instead of 38-40 dB. Models
    trained on the transposed channels are refused at resume/evaluation time
    (cfg['geometry'] != 'fixed'), so the old convention cannot come back.

    Returns:
        (n_slices, 7, H, W)
    """
    H, W = shape
    ii, jj = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')   # i = row, j = column
    normal_world = affine[:3, 2] / max(np.linalg.norm(affine[:3, 2]), 1e-8)
    normal_card = R @ normal_world

    out = np.zeros((n_slices, 7, H, W), dtype=np.float32)
    for k in range(n_slices):
        ijk = np.stack([ii.ravel(), jj.ravel(),
                        np.full(ii.size, k, dtype=float)], axis=1)
        world = ijk @ affine[:3, :3].T + affine[:3, 3]
        card = (world - origin) @ R.T / length_scale_mm
        out[k, 0:3] = card.T.reshape(3, H, W)
        out[k, 3:6] = normal_card[:, None, None]
        out[k, 6] = thickness_mm / length_scale_mm
    return out


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #

class CardiacSparseDataset(torch.utils.data.Dataset):
    """Fitted primitives + the sparse SAX stack that should explain them."""

    def __init__(self, dataset_root: str | Path, sparse_root: str | Path,
                 split: str = 'train',
                 n_views: int = 8, image_size: int = 224, seed: int = 0,
                 stats: tuple[torch.Tensor, torch.Tensor] | None = None,
                 slice_name: str = 'sa_ED_cropped.nii.gz',
                 random_views: bool = False, min_views: int = 1):
        self.root = Path(dataset_root)
        self.sparse_root = Path(sparse_root)
        self.slice_name = slice_name
        self.n_views = n_views
        # random_views: draw a random slice count k in [min_views, n_views] per
        # sample and pad to n_views with a validity mask, so the model learns to
        # condition on however many slices it is given. n_views is then the
        # padding width (max), not a fixed count. Off -> the original fixed-count
        # behaviour, for eval and the fixed-k rungs of the slice-count study.
        self.random_views = random_views
        self.min_views = min_views
        self.image_size = image_size
        self.rng = np.random.default_rng(seed)

        self.manifest = json.loads((self.root / 'manifest.json').read_text())
        self.ids = self.manifest['splits'][split]
        self._cache: dict[str, dict] = {}

        if stats is not None:
            self.mean, self.std = stats
        else:
            npz = np.load(self.root / 'stats.npz')
            self.mean = torch.as_tensor(npz['mean'])
            self.std = torch.as_tensor(npz['std'])

    def _raw_params(self, sid: str) -> np.ndarray:
        npz = np.load(self.root / 'subjects' / f'{sid}.npz')
        return npz['params'].astype(np.float32)

    def __len__(self):
        return len(self.ids)

    # ------------------------------------------------------------- loading --
    def _load(self, sid: str) -> dict:
        if sid in self._cache:
            return self._cache[sid]

        npz = np.load(self.root / 'subjects' / f'{sid}.npz')
        params = self._raw_params(sid)

        sa = nib.load(self.sparse_root / sid / self.slice_name)
        stack = np.clip(np.asarray(sa.dataobj, dtype=np.float32), 0.0, 1.0)
        if stack.ndim != 3:
            raise ValueError(
                f'{sid}: expected a 3D ED stack from {self.slice_name}, got '
                f'{stack.shape}. Pass slice_name= a single-phase file.')

        thickness = float(np.linalg.norm(sa.affine[:3, 2]))
        geom = slice_geometry(np.asarray(sa.affine, dtype=np.float64),
                              stack.shape[:2], stack.shape[2],
                              npz['R'].astype(np.float64),
                              npz['origin'].astype(np.float64),
                              float(npz['length_scale_mm']), thickness)

        entry = {
            'params': torch.from_numpy(params),
            'slices': torch.from_numpy(stack.transpose(2, 0, 1)[:, None]),  # (V,1,H,W)
            'geometry': torch.from_numpy(geom),                             # (V,7,H,W)
            'n_slices': stack.shape[2], 'features': None,
        }
        self._cache[sid] = entry
        return entry

    # -------------------------------------------------------------- sample --
    def __getitem__(self, i) -> dict:
        # (index, k) from views.SliceCountBatchSampler: condition on k slices,
        # padded to k (the batch's shared count). A plain index pads to n_views.
        i, k_batch = i if isinstance(i, tuple) else (i, None)
        width = self.n_views if k_batch is None else int(k_batch)
        sid = self.ids[i]
        e = self._load(sid)
        V = e['n_slices']

        # How many real slices this sample conditions on: the batch's k, else
        # n_views, or with random_views a per-sample draw in [min_views, n_views].
        k = width
        if self.random_views and k_batch is None:
            k = int(self.rng.integers(self.min_views, self.n_views + 1))
        k = min(k, V)

        # k unique slices, sorted so geometry stays base->apex ordered.
        sel = np.sort(self.rng.choice(V, k, replace=False))
        img = e['slices'][sel]
        geo = e['geometry'][sel]
        feats = e['features'][sel] if e['features'] is not None else None
        if img.shape[-1] != self.image_size:
            img = torch.nn.functional.interpolate(
                img, size=(self.image_size, self.image_size),
                mode='bilinear', align_corners=False)
            geo = torch.nn.functional.interpolate(
                geo, size=(self.image_size, self.image_size),
                mode='bilinear', align_corners=False)

        # Pad the slice/geometry tensors to `width` so a batch stacks into one
        # tensor; `mask` marks the k real slices. Padding is zeros -- the padded
        # tokens are hidden in attention, so their content never matters.
        mask = torch.zeros(width, dtype=torch.bool)
        mask[:k] = True
        if k < width:
            pad = width - k
            img = torch.cat([img, img.new_zeros((pad, *img.shape[1:]))], 0)
            geo = torch.cat([geo, geo.new_zeros((pad, *geo.shape[1:]))], 0)
            if feats is not None:
                feats = torch.cat(
                    [feats, feats.new_zeros((pad, *feats.shape[1:]))], 0)

        z1 = (e['params'] - self.mean) / self.std
        out = {'z1': z1, 'slices': img, 'geometry': geo, 'mask': mask,
               'subject': sid}
        if feats is not None:
            out['features'] = feats
        return out

    # ----------------------------------------------------------- caching --
    @torch.no_grad()
    def precompute_features(self, conditioner, device, batch: int = 8):
        """Encode every slice once and cache it.

        The conditioning slices are static -- one fixed ED phase per subject --
        so the frozen backbone would otherwise recompute identical features on
        every step. Caching turns the encoder from the dominant cost into a
        one-off.
        """
        for sid in self.ids:
            e = self._load(sid)
            img = e['slices']
            if img.shape[-1] != self.image_size:
                img = torch.nn.functional.interpolate(
                    img, size=(self.image_size, self.image_size),
                    mode='bilinear', align_corners=False)
            e['features'] = conditioner.encode_stack(img[None].to(device))[0].cpu()
        return self

    # --------------------------------------------------------------- utils --
    def denormalise(self, z: torch.Tensor) -> torch.Tensor:
        return z * self.std.to(z.device) + self.mean.to(z.device)

    @property
    def n_channels(self) -> int:
        return int(self.mean.numel())
