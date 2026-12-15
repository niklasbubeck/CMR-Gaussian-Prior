"""
Anatomy-aware initialisation of the canonical primitive set.

`Gaussian3D.__init__` seeds `mu` with `randn(K, 3) * 0.3`, which is fine
for a shape smoke test and useless for fitting: most primitives start outside
the heart, and the myocardium -- the thinnest structure -- is the last thing to
receive capacity.

Here primitives are sampled from the volume with a per-label weighting that
oversamples myocardium, and the remaining canonical parameters are seeded from
the data: scales from the achievable inter-primitive spacing and intensity from
the voxel value. The segmentation is used only to weight *where* primitives
start -- it is not modelled.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from .labels import BG, LV, MYO, RV
from .loading import Subject

# Relative sampling density per label. Myocardium is oversampled because it is
# thin (a few voxels across) while the cavities are large and homogeneous, so
# uniform sampling spends most of the budget on easy interior voxels.
DEFAULT_LABEL_WEIGHTS = {BG: 0.3, LV: 1.0, MYO: 4.0, RV: 1.0}


def sample_positions(subject: Subject, n_primitives: int, length_scale_mm: float,
                     label_weights: dict[int, float] | None = None,
                     generator: np.random.Generator | None = None):
    """Draw `n_primitives` seed voxels from the volume, weighted by label.

    Returns:
        coords: (K, 3) float32 normalised cardiac coordinates.
        inten:  (K,)   float32 intensity at each seed.
        lab:    (K,)   int64 label at each seed (for the report only).
    """
    rng = generator if generator is not None else np.random.default_rng(0)
    weights = dict(DEFAULT_LABEL_WEIGHTS if label_weights is None else label_weights)

    ijk = np.argwhere(np.ones_like(subject.label, dtype=bool))
    lab = subject.label.reshape(-1)
    p = np.array([weights.get(int(l), 0.0) for l in lab], dtype=np.float64)
    if p.sum() <= 0:
        raise ValueError('all label weights are zero')
    p /= p.sum()

    # Sampling with replacement is deliberate: at large K there are fewer
    # voxels than primitives in the myocardium, and duplicates are separated by
    # the jitter below and then pulled apart by the fit.
    pick = rng.choice(len(ijk), size=n_primitives, replace=True, p=p)
    seed_ijk = ijk[pick].astype(np.float64)

    # Jitter by half a voxel so duplicates do not start exactly coincident.
    seed_ijk = seed_ijk + rng.uniform(-0.5, 0.5, size=seed_ijk.shape)

    world = subject.voxel_to_world(seed_ijk)
    coords = subject.world_to_canonical(world, length_scale_mm)
    return (coords.astype(np.float32),
            subject.intensity.reshape(-1)[pick].astype(np.float32),
            lab[pick].astype(np.int64))


def initialise(model, subject: Subject, length_scale_mm: float,
               label_weights: dict[int, float] | None = None,
               seed: int = 0) -> dict:
    """Seed a `Gaussian3D` in place from one subject.

    `log_s` starts at the mean spacing implied by the primitive budget and the
    volume size, clamped below by half the voxel size: primitives smaller than
    the sampling grid cannot be resolved by the data and only make the fit
    stiff.

    Returns a report of the initialisation.
    """
    K = model.mu.shape[0]
    rng = np.random.default_rng(seed)
    coords, inten, lab = sample_positions(subject, K, length_scale_mm,
                                          label_weights, generator=rng)

    volume_mm3 = float(subject.intensity.size) * float(np.prod(subject.zooms))
    spacing_mm = (volume_mm3 / max(K, 1)) ** (1.0 / 3.0)
    init_scale_mm = max(spacing_mm * 0.5, float(subject.zooms.min()) * 0.5)

    dev, dt = model.mu.device, model.mu.dtype
    with torch.no_grad():
        model.mu.copy_(torch.as_tensor(coords, dtype=dt, device=dev))
        model.log_s.fill_(math.log(init_scale_mm / length_scale_mm))

        quat = torch.zeros(K, 4, dtype=dt, device=dev)
        quat[:, 0] = 1.0
        model.quat.copy_(quat)

        model.logit_w.fill_(0.0)

        feat = torch.zeros(K, model.cfg.n_channels, dtype=dt, device=dev)
        feat[:, 0] = torch.as_tensor(inten, dtype=dt, device=dev)
        model.feat.copy_(feat)

    counts = {name: int((lab == L).sum())
              for L, name in [(BG, 'background'), (LV, 'lv_cavity'),
                              (MYO, 'myocardium'), (RV, 'rv_cavity')]}
    return {
        'n_primitives': K,
        'seed_label_counts': counts,
        'mean_spacing_mm': round(spacing_mm, 3),
        'init_scale_mm': round(init_scale_mm, 3),
    }
