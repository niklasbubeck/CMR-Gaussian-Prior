"""Data-free checks of the shared evaluation (cardiac_eval) and of gaussgen's shims over it.

  python tests/cpu/check_cardiac_eval.py            (CARDIAC_EVAL_NETWORKS=1 also runs LPIPS and the Inception FID /
                                                     KID, which download their weights on first use)
"""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cardiac_eval import holdout, images, metrics  # noqa: E402

# ---- hold-out protocols: keep8 is gaussgen's legacy protocol exactly; every<K> the implicit baselines' --holdout-every
h = holdout.Holdout("keep8")
for S in range(1, 20):
    kept = sorted(set(np.linspace(0, S - 1, 8).round().astype(int).tolist()))
    assert h.kept(S) == kept and h.held(S) == [k for k in range(S) if k not in kept], S
assert holdout.Holdout(2).held(6) == [1, 3, 5] and holdout.Holdout("every2") == holdout.Holdout(2)
assert not holdout.Holdout("none") and holdout.Holdout(0).held(9) == []
assert holdout.Holdout("keep8").value == "keep8" and holdout.Holdout("every3").value == 3
# stride<K>: 1 slice in every K kept; the (S - 1) % K leftover slices split over both ends, the larger half at the end
for S in range(1, 21):
    assert holdout.Holdout("stride2").held(S) == holdout.Holdout("every2").held(S)              # 1 of every 2 out
    for K in range(2, 7):
        hs = holdout.Holdout(f"stride{K}")
        kept = hs.kept(S)
        assert kept and all(b - a == K for a, b in zip(kept, kept[1:])), (K, S, kept)
        before, after = kept[0], S - 1 - kept[-1]                 # held-out slices beyond the kept range, each end
        assert before + after == (S - 1) % K and after - before in (0, 1), (K, S, kept)
        assert sorted(kept + hs.held(S)) == list(range(S)) and [hs.is_held(k, S) for k in range(S)] == [
            k not in kept for k in range(S)]
assert holdout.Holdout("stride3").kept(10) == [0, 3, 6, 9] and holdout.Holdout("stride3").kept(9) == [1, 4, 7]
assert holdout.Holdout("stride3").kept(8) == [0, 3, 6]                                         # 7 held out at the end
assert [holdout.Holdout("stride4").kept(S) for S in (7, 8, 9, 10, 11, 12)] == [
    [1, 5], [1, 5], [0, 4, 8], [0, 4, 8], [1, 5, 9], [1, 5, 9]]
assert holdout.Holdout("STRIDE4").value == "stride4" and holdout.Holdout("stride4") == holdout.Holdout("stride4")
assert not holdout.Holdout("stride1") and holdout.Holdout("stride1") == holdout.Holdout("none")
for size_dependent in ("stride3", "keep8"):                       # no slice-index-only predicate for these
    try:
        holdout.Holdout(size_dependent)(1)
        raise AssertionError(size_dependent)
    except TypeError:
        pass
for bad in ("stride0", "every0", "keep0", "stride", "every-2"):
    try:
        holdout.Holdout(bad)
        raise AssertionError(bad)
    except ValueError:
        pass
stack = np.arange(5 * 4 * 4, dtype=np.float32).reshape(5, 4, 4)
lin = holdout.linear(stack, [0, 2, 4], [1, 3], axis=0)
assert np.allclose(lin[1], (stack[0] + stack[2]) / 2) and np.allclose(lin[3], (stack[2] + stack[4]) / 2)
assert np.allclose(holdout.linear(stack, [1, 2], [0], axis=0)[0], stack[1])          # beyond the kept range: copy
lt = holdout.linear(torch.from_numpy(stack).permute(1, 2, 0), [0, 4], [1], axis=-1)
assert torch.allclose(lt[1], torch.from_numpy(0.75 * stack[0] + 0.25 * stack[4]))

# ---- PSNR only over the region; SSIM on whole images, the ground truth blacked out like the prediction
rng = np.random.default_rng(0)
yy, xx = np.mgrid[:64, :64]
mask = (yy - 32) ** 2 + (xx - 32) ** 2 < 28 ** 2
gt = rng.random((64, 64)).astype(np.float32)
pred = np.clip(gt + rng.normal(0, 0.05, gt.shape), 0, 1).astype(np.float32) * mask
mse = ((pred - gt)[mask] ** 2).mean()
assert abs(metrics.psnr(pred, gt, mask) - 10 * np.log10(1 / mse)) < 1e-6
assert abs(metrics.psnr(pred, gt, mask) - metrics.psnr(pred, gt * mask, mask)) < 1e-9   # outside never counts
assert abs(metrics.ssim2d(pred, gt, mask) - float(metrics.ssim(pred, gt * mask)[0])) < 1e-6
assert metrics.ssim2d(gt, gt) > 0.999 and metrics.psnr(gt, gt) == float("inf")
vol_p, vol_g, vol_m = (np.stack([a] * 9, -1) for a in (pred, gt, mask))
vm = metrics.volume_metrics(vol_p, vol_g, vol_m, lpips=False)
vs = metrics.volume_scores(vol_p, vol_g, vol_m)
assert abs(vm["psnr"] - metrics.psnr(pred, gt, mask)) < 1e-6 and abs(vs["psnr"] - vm["psnr"]) < 1e-6
assert abs(vm["psnr2d"] - vm["psnr"]) < 1e-6 and 0 < vs["ssim"] <= 1

# ---- images: labelled montage, masked ground truth
frames, scores = images.comparison([torch.from_numpy(gt)] * 2, [("model", [torch.from_numpy(pred)] * 2)],
                                   [torch.from_numpy(mask)] * 2, ["s0", "s1"], "check", held={"s1"})
assert frames.dtype == np.uint8 and frames.shape[1] % 16 == 0 and frames.shape[2] % 16 == 0
assert abs(scores["model"] - metrics.psnr(pred, gt, mask)) < 1e-6
with tempfile.TemporaryDirectory() as d:
    files = images.save(frames, Path(d) / "montage")
    assert files["still"].exists() and "video" not in files

# ---- gaussgen's shims
from gaussgen.evaluation import image_metrics as gim  # noqa: E402
from gaussgen.generative_prior.cardiac.logging import RunLogger, flatten_config  # noqa: E402

assert gim.psnr is metrics.psnr and gim.image_metrics is metrics.image_metrics
try:                                                      # needs gaussgen's data stack (lmdb, ...)
    from gaussgen.evaluation.heldout import keep_split
    assert keep_split(12, 8) == (h.kept(12), h.held(12))
except ModuleNotFoundError as e:
    print(f"(gaussgen.evaluation.heldout not importable here: {e}; keep_split shim not checked)")
log = RunLogger(enabled=False)
log.log({"a": 1.0}, step=3)
log.summary({"b": 2})
log.finish()
assert flatten_config({"x": 1, "y": [1]}) == {"x": 1, "y": "[1]"}

if os.environ.get("CARDIAC_EVAL_NETWORKS"):
    lp = metrics.lpips2d(pred, gt, mask)
    assert 0 <= lp < 0.1, lp
    fe = metrics.FeatureExtractor(device="cpu")
    a = torch.rand(30, 64, 64)
    fa, fb = fe(a), fe((a + 0.3 * torch.rand_like(a)).clamp(0, 1))
    assert abs(metrics.fid(fa, fa)) < 1e-3 and metrics.fid(fa, fb) > 1 and metrics.kid(fa, fb, 20, 20)[0] > 0
print("cardiac_eval: ok")
