# `gaussian_splatting` — shared primitives of the older fitter

The first Gaussian fitter of the project (quaternion and log-scale parameters, MCMC densification). The paper's
fitter is `gaussgen/gaussian_splatting_chol`. This package is kept because other code imports from it:

```
model/       psf.py        analytic slice-profile PSF: a voxel sees the field through the slice profile, which for a
                           Gaussian is Sigma + Sigma_PSF with weight sqrt(det Sigma / det(Sigma + Sigma_PSF))
             gaussians3d.py, gaussians4d.py, gaussians_fourier.py, render.py     primitives and the k-nearest renderer
data/        loading, frames and initialisation of a subject
fitting/     fitter.py and its densification strategies
evaluation/  metrics and figures of a fit
```

Its fitting and packing scripts (LMDB target stores of an earlier version of the project) are not part of this
release.
