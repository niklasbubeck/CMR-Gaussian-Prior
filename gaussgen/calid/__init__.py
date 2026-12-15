"""CaLID densification: sparse SAX stacks -> isotropic volumes.

Wraps the trained model in the separate MedCLDM checkout; see `model.py` for
which checkpoint is the real one and `densify.py` for the through-plane
geometry, which differs deliberately from the released volumes.
"""

from .densify import (bisected_affine, densify, iterations_for_isotropy,
                      legacy_affine, segment, slices_after)

__all__ = ['densify', 'segment', 'iterations_for_isotropy', 'slices_after',
           'bisected_affine', 'legacy_affine']
