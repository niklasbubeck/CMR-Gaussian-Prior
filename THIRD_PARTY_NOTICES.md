# Third-party notices

This repository is released under the Apache License 2.0 (`LICENSE`). The parts below come from other projects.

| path | origin | licence |
|---|---|---|
| `gaussgen/dmcvr/beatgans`, `gaussgen/dmcvr/medformer`, `gaussgen/dmcvr/model.py`, `sampler.py`, `interpolate.py` | the DMCVR reimplementation of the CaLID repository (`github.com/niklasbubeck/calid`, `src/models/beatgans` and `src/models/segmentation/dim2`, commit `7fb61f4`). That repository's `THIRD_PARTY_NOTICES.md` names the origin of the BeatGANs / DiffAE and MedFormer code. | Apache-2.0 |
| `gaussgen/gaussian_splatting_chol/original_gaussian_fitting_code/` | the Gaussian intensity-field fitting code of an earlier project (`gaussian-segmentation`), which `gaussgen/gaussian_splatting_chol/implemented` extends; copied without changes apart from digit separators in one numeric default | not yet stated: to be settled before this repository is made public |
| `gaussgen/calid` | a wrapper only. The CaLID / MedCLDM code and weights are not included and are loaded from `$GAUSSGEN_CALID_ROOT`. | (not distributed here) |

Methods that the code follows without copying code are cited in the paper (Free-Range Gaussians, SIREN, Reptile,
NeSVoR's slice-profile sampling, DINOv2, ViTa, DMCVR, CaLID, HyperDiffusion).

The dependency `torch-fidelity` is installed from the fork `github.com/niklasbubeck/torch-fidelity-med` (see
`pyproject.toml`); it is not part of this repository.
