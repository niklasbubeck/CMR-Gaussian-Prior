"""Data-free checks (CPU, ~3 min): `pytest tests/`. Each check is a standalone script that exits non-zero on
failure; tests/gpu holds the checks that need a GPU and the data (run by hand)."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CHECKS = {
    'rope': [sys.executable, 'tests/cpu/check_rope.py'],                      # 3D RoPE: shapes, relativity, off-switch
    'recipe': [sys.executable, 'tests/cpu/check_recipe.py'],                  # training-recipe pieces (registers, TREAD, ...)
    'psf': [sys.executable, 'tests/cpu/check_psf.py'],                        # analytic slice-profile PSF, both fitters
    'cardiac_eval': [sys.executable, 'tests/cpu/check_cardiac_eval.py'],      # shared metrics / hold-outs / images
    'selftest': [sys.executable, '-m', 'gaussgen.generative_prior.scripts.selftest'],   # FRG model end to end
}


@pytest.mark.parametrize('name', list(CHECKS))
def test_check(name):
    r = subprocess.run(CHECKS[name], cwd=ROOT, capture_output=True, text=True, env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONPATH': str(ROOT)})
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
