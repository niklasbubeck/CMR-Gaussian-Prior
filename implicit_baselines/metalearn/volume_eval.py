"""
Rendering of per-subject INR weights: the predict function of one subject's weights, and the render callback of the
shared evaluation code (shared/render.py renders planes through the PSF forward model, shared/volume.py and
shared/evaluation.py compute the metrics and videos).
"""
from implicit_baselines.shared import render


def subject_params(params: dict, si: int) -> dict:
    """The weights of subject si from per-subject weights {name: (S, ...)} -> {name: (1, ...)}."""
    return {k: v[si:si + 1] for k, v in params.items()}


def predictor(net, params1: dict):
    """predict(x (N, 4)) -> (N,): the INR with single-subject weights {name: (1, ...)}."""
    return lambda x: net(x[None], params1)[0]


def renderer(net, params: dict, sax, row_of=None, **kw):
    """render(plane, frames) with per-subject weights params {name: (S, ...)}; row_of(si): the weight row of SaxSet
    subject si (default si); kw: psf, norm, device, amp_dtype, chunk (shared.render.renderer)."""
    row_of = row_of or (lambda si: si)
    return render.renderer(lambda si: predictor(net, subject_params(params, row_of(si))), sax, **kw)
