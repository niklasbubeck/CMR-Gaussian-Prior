"""Scores the INRs sampled from the generative prior over SIREN weights (the HyperDiffusion-style baseline,
compression_results/gen_inr/.../infer_best/<split>_ho-<holdout>/samples/<subject>.pt) with the evaluation of the
single-subject SIREN baseline, without any fitting step: the per-subject trainer is started from each subject's own
sample (--steps 0), so that its step-0 evaluation -- PSNR / SSIM / LPIPS and the FID / KID features -- is the
sample's. The numbers other than FID reproduce infer_best/.../prior/summary.json; FID is what that folder lacks.

    python scripts/eval/inr_prior_samples_eval.py --samples <.../infer_best/test_ho-every2/samples> -- \
        --data-dir <sa_la_lowmotion400> --split test --n-subjects 100 --holdout every2 --depth 5 --width 49 \
        --param-fraction 0.1 --compr-label 12 --steps 0 --metrics psnr,ssim,lpips,fid,kid --video-subjects 0 \
        --save-nifti false --pooled-fid false --wandb disabled --out-root runs/final_eval/hyperdiffusion --run-name test_ho-every2_infer
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'implicit_baselines' / 'single_subject')]      # train.py imports its models.py by name
from implicit_baselines.shared import per_subject as PS  # noqa: E402
import train as T  # noqa: E402  (implicit_baselines/single_subject/train.py)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--samples', required=True, help='folder with <subject>.pt, the sampled INR of every subject')
    a, rest = ap.parse_known_args()
    rest = [r for r in rest if r != '--']
    fit_subject = PS.fit_subject

    def wrapped(spec, args, run_dir, sid, position, ctx):
        ctx['init_state'], info = PS.load_init(Path(a.samples) / f'{sid}.pt', spec, ctx['cfg'], ctx['norm'])
        if position == 0:
            print(f'started from the sampled INRs of {a.samples} (e.g. {info})', flush=True)
        return fit_subject(spec, args, run_dir, sid, position, ctx)

    PS.fit_subject = wrapped
    sys.argv = [sys.argv[0]] + rest
    T.main()


if __name__ == '__main__':
    main()
