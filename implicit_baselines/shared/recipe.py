"""
The locked-in INR recipe (2026-11-08): the defaults of single_subject/train.py, and of metalearn/ (the architecture of
meta_train.py, the optimiser and schedule of finetune.py), so a metalearn epoch-0 network fine-tuned with the defaults
is exactly the single-subject baseline's training (apart from the number of steps).

Architecture, from the single-subject search of 2026-11-07 (40 runs of 32k steps on 3 subjects at 10 / 50 / 100 %
compression, then 100k-step runs on 10 subjects; ED only):
  architecture   SIREN (sine, omega 30), depth 5, no positional encoding, width from --param-fraction / --params
                 (shared/sizing.py). omega 30 beat 10 / 20 / 40 and Fourier features + ReLU (with Adam or Muon) on
                 every subject; at 50 / 100 % the margins are ~0.1 dB, at 10 % ~0.2-1.4 dB.
Optimiser and length, "schedule A" of the lr x length test of 2026-11-12 (first val subject, no hold-out, the
Gaussian-matched 3 / 12 / 50 % = 2560 / 10240 / 40960 params, 1k-50k steps; user decision):
  optimiser      Adam with a linear warm-up over WARMUP_FRACTION of the steps (25 of 5k) and, since 2026-11-14,
                 an exponential (geometric) decay (LR_SCHEDULE; cosine before -- the test below used cosine) to
                 LR_MIN_FACTOR x lr at the last step; peak lr LR = 1e-3 at every compression (lr 1e-3 -> 1e-5).
                 1e-3 beat 1e-4 at every length at 3 / 12 % (+0.2-0.85 dB) and up to 10k steps at 50 %; a floor of
                 1e-6 instead of 1e-5 changed nothing. Longer runs of wide networks at 1e-3 collapse: at 50 % the
                 25k / 50k-step runs blew up after ~6-7k steps (long_run_warning) -- pass a lower --lr there (1e-4
                 was stable). Before 2026-11-12 the peak lr shrank with the compression: 1e-3 at 10 %, 3e-4 at 50 %,
                 2e-4 at 100 % (log-log in between).
  single subject 5k steps of 4096 voxels x 16 PSF samples (was 100k; since 2026-11-19 STEPS 10k, POINTS 8192 in
                 every pipeline -- the compression-study protocol): 5k was within 0.6-0.8 dB of 50k steps at 1/10 of the
                 time (each doubling of the length gains about half the previous one; most of it in the cosine tail);
                 evaluation (and a checkpoint) at 0, 1, 2, 4, ..., 4096, every 5000 steps and the last step. The
                 long-axis PSNR does not depend on the lr or the length.
"""
OMEGA = 30.0
DEPTH = 5
LR = 1e-3                                  # peak learning rate at every compression (schedule A, 2026-11-12)
LR_SCHEDULE = "exponential"               # since 2026-11-14 (user); cosine before
WARMUP_FRACTION = 0.005
LR_MIN_FACTOR = 0.01                       # -> 1e-5 at the last step
STEPS = 10_000                              # every pipeline's per-subject fit (5000 before 2026-11-19)
EVAL_EVERY = 5000
POINTS = 8192                               # voxels per step, every pipeline (4096 before 2026-11-19)
COLLAPSE_COMPRESSION, COLLAPSE_STEPS = 0.25, 10_000   # long_run_warning: where lr 1e-3 collapsed (50 %, >= 25k steps)


def compression(size: dict) -> float:
    """The compression of a sizing record (shared/sizing.py): --param-fraction, or with an explicit --width / --params
    the realised parameters / voxels (as the compr_<c> folder names it)."""
    return size["param_fraction"] if size["width_from"] == "--param-fraction" else size["params_over_voxels"]


def lr_for(fraction: float) -> float:
    """The peak learning rate for a network of `fraction` x a typical subject's voxels: LR at every compression
    (schedule A; before 2026-11-12 it shrank with the compression)."""
    return LR


def long_run_warning(lr: float, fraction: float, steps: int) -> str | None:
    """A warning when the default lr meets a long run of a wide network, the setting in which it collapsed."""
    if lr >= LR and fraction >= COLLAPSE_COMPRESSION and steps > COLLAPSE_STEPS:
        return (f"Warning: lr {lr:g} with {steps} steps at {100 * fraction:.0f} % compression: in the 2026-11-12 test "
                f"lr 1e-3 collapsed after ~6-7k steps in 25k / 50k-step runs at 50 % (1e-4 was stable); consider a "
                f"lower --lr")
    return None


def warmup_for(steps: int) -> int:
    return round(WARMUP_FRACTION * steps)

