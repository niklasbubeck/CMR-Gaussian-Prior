"""Distributional fidelity (FID / KID): the repository's shared implementation (cardiac_eval.metrics), with
torch-fidelity's (torch-fidelity-med's for the medical extractors and the 2.5D volume mode) feature extractors and
distances. fid_2_5d: 2.5D FID between two directories of NIfTI volumes (axial, sagittal, coronal and their mean);
write_nifti_set writes [0, 1] volumes for it. FID is biased by sample size: compare values at the same N only."""
from cardiac_eval.metrics import (DEFAULT_EXTRACTOR, MEDICAL_EXTRACTORS, FeatureExtractor, fid,  # noqa: F401
                                  fid_2_5d, kid, write_nifti_set)

ALTERNATIVES = ('radimagenet-resnet50', 'dinov2-vit-b-14', 'med3dnet-50', *MEDICAL_EXTRACTORS)

__all__ = ['fid_2_5d', 'write_nifti_set', 'FeatureExtractor', 'fid', 'kid', 'DEFAULT_EXTRACTOR', 'ALTERNATIVES']
