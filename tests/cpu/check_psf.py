"""The analytic slice-profile PSF (gaussian_splatting/model/psf.py).

  * psf_covariance: FWHM = thickness along the slice normal, one pixel in-plane, rotated into the fitting frame
  * det3 / inv3: the closed-form 3 x 3 determinant and inverse
  * blur: a Gaussian convolved with the PSF -- checked against a Monte Carlo convolution
"""

from __future__ import annotations

import math
import sys

import numpy as np
import torch

from gaussgen.gaussian_splatting.model.psf import FWHM_PER_SIGMA, blur, psf_covariance

torch.manual_seed(0)
FAIL = []


def check(name, ok, detail=''):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f'  ({detail})' if detail else ''))
    if not ok:
        FAIL.append(name)


# An oblique stack: 1.8 mm pixels, 10 mm slice spacing, rotated in the world.
q, _ = np.linalg.qr(np.random.default_rng(0).normal(size=(3, 3)))
A = np.eye(4); A[:3, :3] = q @ np.diag([1.8, 1.8, 10.0])
P = psf_covariance(A, np.eye(3), 1.0, 8.0)
n = q[:, 2]
check('PSF variance along the normal = (8 mm / FWHM)^2', abs(n @ P @ n - (8.0 / FWHM_PER_SIGMA) ** 2) < 1e-9)
check('PSF variance in-plane = (1 px / FWHM)^2', abs(q[:, 0] @ P @ q[:, 0] - (1.8 / FWHM_PER_SIGMA) ** 2) < 1e-9)
check('fitting frame: R P R^T, / length scale^2',
      np.allclose(psf_covariance(A, q.T, 60.0, 8.0), q.T @ P @ q / 3600.0))

from gaussgen.gaussian_splatting.model.psf import det3, inv3
Mt = torch.randn(50, 3, 3, dtype=torch.float64); Mt = Mt @ Mt.transpose(1, 2) + 0.1 * torch.eye(3, dtype=torch.float64)
check('det3 / inv3 match torch.linalg', torch.allclose(det3(Mt), torch.linalg.det(Mt))
      and torch.allclose(inv3(Mt), torch.linalg.inv(Mt), rtol=1e-8, atol=1e-10))

# blur == convolution with the (normalised) PSF, for an unnormalised Gaussian kernel exp(-x^T S^-1 x / 2).
Sig = torch.tensor([[9.0, 2.0, 0.5], [2.0, 4.0, 0.3], [0.5, 0.3, 1.0]], dtype=torch.float64)
Pt = torch.tensor(P, dtype=torch.float64)
S2, w2 = blur(Sig[None], torch.ones(1, dtype=torch.float64), Pt)
x = torch.tensor([1.5, -0.7, 2.0], dtype=torch.float64)
z = torch.distributions.MultivariateNormal(torch.zeros(3, dtype=torch.float64), Pt).sample((400_000,))
d = x - z
mc = torch.exp(-0.5 * torch.einsum('ni,ij,nj->n', d, torch.linalg.inv(Sig), d)).mean()
an = w2[0] * torch.exp(-0.5 * x @ torch.linalg.inv(S2[0]) @ x)
check('blur matches a Monte Carlo convolution', abs(float(mc - an)) < 3e-3 * float(an), f'{float(mc):.5f} vs {float(an):.5f}')
check('blur keeps the mass: w sqrt(det S) unchanged',
      math.isclose(float(w2[0] * torch.linalg.det(S2[0]).sqrt()), float(torch.linalg.det(Sig).sqrt()), rel_tol=1e-9))

print(f"\n{'ALL PSF CHECKS PASSED' if not FAIL else 'FAILED: ' + ', '.join(FAIL)}")
sys.exit(1 if FAIL else 0)
