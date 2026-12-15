"""DMCVR baseline (He et al., MICCAI 2023): a conditional diffusion autoencoder that generates the SAX slice between
two given slices by interpolating their latent codes. Network code and trained weights are the DMCVR reimplementation
of the CaLID repository (github.com/niklasbubeck/calid, src/models/beatgans); see README.md."""
from .model import DMCVR, load_dmcvr  # noqa: F401
from .interpolate import densify, interpolate, reconstruct  # noqa: F401
