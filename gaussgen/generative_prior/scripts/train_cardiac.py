"""
Example FRG training run on the cardiac data.

    python -m gaussgen.generative_prior.cardiac.train --steps 2000

What this is
------------
A demonstration that the pipeline runs end to end: fitted primitives as targets,
sparse SAX slices as conditioning, flow matching in between. It is **not** a
model. Twelve training subjects against a paper that used ~140K objects, 700K
iterations and 64 H200s for six days. Expect it to memorise the training
subjects and generalise to nothing.

Deviations from the paper, all forced by what is available here
----------------------------------------------------------------
* **No rendering loss, no photometric gradient guidance.** Both need a 3DGS
  rasteriser; `gsplat` is not installed. Table 3 measures their absence at
  -1.83 dB and -0.40 dB respectively, so this is the single largest gap between
  this run and the method.
* **D = 12, not 14.** No RGB; MR intensity is one channel.
* **Slice geometry instead of Plucker rays** (see `conditioning.py`).

Evaluation
----------
Reported in *denormalised parameter* space, not pixels, because there is no
rasteriser: per-channel MAE against the target set, plus a chamfer distance over
primitive positions as an order-independent check. Both are weak proxies for
reconstruction quality; they answer "did it learn anything" and nothing more.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

from ..model.config import FRGConfig
from ..model.dit import FRGDenoiser
from ..flow.guidance import ParameterNormaliser
from ..flow.matching import (euler_sample, flow_matching_loss, interpolate, prior_noise, couple_noise,
                             set_coupling_workers, paired_ahead,
                             sample_timesteps, sample_t, channel_weights, render_weight)
from ..training.loop import build_optimizer
from ..cardiac.conditioning import SliceConditioner
from ..cardiac import blocks as B
from ..cardiac.data import CardiacSparseDataset
from ..cardiac.data_lmdb import CardiacLMDBDataset
from ..cardiac.views import SliceCountBatchSampler, allow_recompiles
from ..cardiac.probe import VolumePSNRProbe
from ..cardiac.slice_render import BATCHED, slice_l1, slice_l1_batched, CardiacGuidance, renderer_from_batch
from ..cardiac.logging import RunLogger, flatten_config
from ..cardiac.rendering import (figure_reconstruction, load_source_volume,
                                 subject_geometry, timelapse_frames)


def setup_distributed():
    """Initialise DDP from torchrun's environment, or return single-process.

    `--batch-size` stays *per GPU*, so adding ranks raises the effective batch
    rather than splitting the one given. That keeps per-rank memory and step
    time comparable across launches; the effective batch is logged so a run is
    interpretable later.
    """
    if 'LOCAL_RANK' not in os.environ:
        return 0, 1, 0
    local_rank = int(os.environ['LOCAL_RANK'])
    # Generous, so a slow rank (e.g. rank 0 rendering figures) never trips it.
    import datetime
    minutes = int(os.environ.get('GAUSSGEN_DIST_TIMEOUT_MIN', '180'))
    dist.init_process_group('nccl', timeout=datetime.timedelta(minutes=minutes))
    torch.cuda.set_device(local_rank)
    return dist.get_rank(), dist.get_world_size(), local_rank


from ..training.ema import EMA
from gaussgen import paths


def unwrap(m):
    """Strip DDP and torch.compile wrappers, in that order.

    Both rename state_dict keys -- DDP prefixes 'module.', torch.compile
    prefixes '_orig_mod.' -- so a checkpoint saved without unwrapping both
    cannot be loaded by a plain FRGDenoiser, and the evaluation scripts build
    one of those. The order matters: compile is applied inside DDP here, so
    DDP must come off first.
    """
    if isinstance(m, DDP):
        m = m.module
    return getattr(m, '_orig_mod', m)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description='Example FRG run on cardiac data.')
    p.add_argument('--dataset', default=str(paths.DATA_ROOT / 'frg_dataset'))
    p.add_argument('--sparse-root', default=str(paths.DATA_ROOT / 'sparse_acquisition'))
    p.add_argument('--out', default='runs/frg_cardiac')
    p.add_argument('--n-views', type=int, default=None,
                   help='SAX slices per sample; with --random-views the maximum '
                        'of the random count, otherwise the fixed count. Default: 13 '
                        'for the world-space data (the longest stacks), 8 for the LMDB path')
    p.add_argument('--random-views', action=argparse.BooleanOptionalAction, default=True,
                   help='condition on a random slice count k in [min_views, '
                        'n_views], drawn once per batch (views.SliceCountBatchSampler): '
                        'every sample in the batch uses k slices (fewer if the '
                        'subject has fewer, masked), padded to exactly k, so the '
                        'sequence is only as long as the batch needs and each k '
                        'compiles once. Trains a model robust to how many slices it '
                        'gets. On by default; validation and test always use n_views')
    p.add_argument('--min-views', type=int, default=1)
    p.add_argument('--image-size', type=int, default=None,
                   help='default: 128 for --encoder patchify (native SAX '
                        'resolution), 224 for the pretrained encoders')
    # Model B, the anchor of the experiment plan (and the size of the old ladder).
    p.add_argument('--hidden-dim', type=int, default=768)
    p.add_argument('--blocks', type=int, default=12)
    p.add_argument('--heads', type=int, default=12)
    p.add_argument('--batch-size', type=int, default=2,
                   help='micro-batch per GPU; effective batch is this x '
                        '--grad-accum x world size')
    p.add_argument('--amp', action=argparse.BooleanOptionalAction, default=True,
                   help='bf16 autocast for the denoiser forward/backward. '
                        'No GradScaler is needed: bf16 has fp32 exponent '
                        'range, and gradients are already clipped. Changes '
                        'numerics, so a run started without it should not be '
                        'resumed with it.')
    p.add_argument('--compile', action=argparse.BooleanOptionalAction, default=True,
                   help='torch.compile the denoiser. Costs ~1 min of warmup per '
                        'shape: with --random-views one per slice count k, each '
                        'compiled on its first batch')
    p.add_argument('--compile-dynamic', action='store_true',
                   help='compile with dynamic shapes: one graph for every slice '
                        'count instead of one per k (fewer compiles, less '
                        'specialised kernels)')
    p.add_argument('--tf32', action=argparse.BooleanOptionalAction, default=True,
                   help='allow TF32 matmuls. Torch defaults this off, which '
                        'leaves the A100 tensor cores idle in fp32 runs.')
    # ------------------------------------------------- training recipe --
    # Defaults are the agreed recipe since 2026-10-06 (TUM restart): EMA,
    # v-prediction, logit-normal t, 32 registers, compile, no CFG dropout,
    # grad clip 5, patchify. TREAD stays OFF by default (its own ablation).
    # The old behaviour is one flag away (e.g. --prediction x --registers 16
    # --ema-decay 0 --no-compile) if an LRZ-era run ever needs reproducing.
    # Changing a default changes every job that imports this file at start:
    # check nothing is queued before touching them.
    p.add_argument('--prediction', choices=('x', 'v'), default='v',
                   help="network output: 'x' clean sample (the FRG paper) or "
                        "'v' velocity (SiT / SD3 / LightningDiT). Saved in the "
                        'checkpoint cfg; a checkpoint is only valid under the '
                        'type it was trained with')
    p.add_argument('--timestep-schedule', default='logit_normal',
                   choices=('cosine', 'uniform', 'logit_normal'),
                   help="training t density. 'logit_normal' is SD3's "
                        "lognorm(m, s); 'cosine' is the old config default")
    p.add_argument('--t-logit-mean', type=float, default=0.0)
    p.add_argument('--t-logit-std', type=float, default=1.0)
    p.add_argument('--registers', type=int, default=32,
                   help='learnable register tokens. Changes the parameter '
                        'shape, so a run cannot resume across a change')
    p.add_argument('--ema-decay', type=float, default=0.9999,
                   help='EMA of trainable weights (0 = off). 0.9999 is the '
                        'DiT value. When on, probes, figures and best.pt use '
                        'the EMA weights, and val loss is logged for both')
    p.add_argument('--tread-ratio', type=float, default=0.0,
                   help='TREAD: fraction of tokens routed past blocks '
                        '--tread-start..--tread-end (inclusive), training '
                        'only. 0 disables. Reference: 0.5 over blocks 2..8 '
                        'of 12')
    p.add_argument('--tread-start', type=int, default=2)
    p.add_argument('--tread-end', type=int, default=8)
    p.add_argument('--tread-tokens', choices=('gauss', 'all'), default='gauss',
                   help="'gauss' routes Gaussian tokens only; 'all' also "
                        'routes image tokens. Registers are never routed')
    # ------------------------------------------------------- 3D RoPE --
    # Ablation d (model/rope.py). Off by default = the position-free DiT.
    p.add_argument('--rope', action='store_true',
                   help='3D rotary position encoding in attention: Gaussian '
                        'tokens at their noisy means, image tokens at their '
                        'patch centres, registers unrotated')
    p.add_argument('--rope-dims', type=int, default=48,
                   help='rotated channels per head (multiple of 6, <= head dim)')
    p.add_argument('--rope-wavelengths', type=float, nargs=2, default=(5.0, 300.0),
                   metavar=('MIN_MM', 'MAX_MM'))
    p.add_argument('--no-rope-t-scale', action='store_true',
                   help='do not scale the angle by t (default: inert at pure noise)')
    # ---------------------------------------------- semantic channels --
    # Per-Gaussian DINOv2 features + segmentation labels, looked up at each
    # Gaussian's centre (CardiacLMDBDataset._semantic).
    # Off unless --semantic-dims > 0 or --semantic-labels.
    p.add_argument('--semantic-lmdb', default=None)
    p.add_argument('--semantic-dims', type=int, default=0,
                   help='leading PCA channels to use from the store (stores 64)')
    p.add_argument('--semantic-labels', action='store_true',
                   help='add 4 class-probability channels (BG/LV/MYO/RV)')
    p.add_argument('--semantic-loss-weight', type=float, default=1.0,
                   help='loss weight of each semantic channel relative to a '
                        'geometry/appearance channel (1 = all equal)')
    p.add_argument('--grad-clip', type=float, default=5.0,
                   help='global grad-norm clip; <=0 disables. The TREAD '
                        'reference trains unclipped, and LightningDiT found '
                        'clipping hurts once logit-normal t and a velocity '
                        'loss are in use')
    p.add_argument('--no-tread-fp32-after', action='store_true',
                   help='skip the reference fp32 block after re-insertion')
    p.add_argument('--grad-accum', type=int, default=1,
                   help='micro-batches per optimiser step. Decouples effective '
                        'batch from memory, which is what lets a larger model '
                        'hold the same effective batch as a smaller one -- '
                        'without it, capacity and batch size change together '
                        'and the comparison means nothing')
    p.add_argument('--steps', type=int, default=2000)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--lr-schedule', default='constant', choices=['constant', 'cosine'],
                   help="'constant' holds lr flat after warmup; 'cosine' is the paper")
    p.add_argument('--lr-min', type=float, default=None,
                   help="--lr-schedule cosine: the learning rate reached at --steps (cosine from --lr after the "
                        "warm-up; default: the config's 5e-6)")
    p.add_argument('--superres-root', default=str(paths.DATA_ROOT / 'superresolution'),
                   help='source volumes, for the reconstruction figure')
    p.add_argument('--seg-name', default='dense_synth_seg_sa_ED_cropped.nii.gz',
                   help='segmentation beside the densified volume, for the '
                        'myocardium-masked PSNR')
    p.add_argument('--k-neigh', type=int, default=32)
    p.add_argument('--superres-name', default='superresolution.nii',
                   help="'dense_synth_sa_ED_cropped.nii.gz' for gaussgen/calid output")
    p.add_argument('--eval-subjects', type=int, default=16,
                   help='cap on subjects swept by the periodic L_FM eval; 0 = all')
    p.add_argument('--final-eval', action=argparse.BooleanOptionalAction, default=True,
                   help='sample and score train/val subjects after training (off for speed/memory tests)')
    p.add_argument('--sample-subjects', type=int, default=8,
                   help='cap on subjects given a full Euler solve; 0 = all')
    p.add_argument('--probe-every', type=int, default=25000,
                   help='rendered-volume PSNR on val and test; 0 disables')
    p.add_argument('--probe-subjects', type=int, default=128,
                   help='subjects per split for the PSNR probe')
    p.add_argument('--probe-splits', default='train,val',
                   help='splits for the rendered-PSNR probe. train+val is the '
                        'pair that shows overfitting -- their difference is the '
                        'signal -- and it leaves test genuinely held out')
    p.add_argument('--timelapse-frames', type=int, default=24,
                   help='frames in the sampling timelapse video; 0 disables it')
    p.add_argument('--timelapse-fps', type=int, default=8)
    p.add_argument('--ckpt-every', type=int, default=10000,
                   help='periodic checkpoint; essential for long runs')
    p.add_argument('--resume', default='auto',
                   help="'auto' continues from <out>/checkpoint.pt if it exists, "
                        "'none' always starts fresh, or an explicit path. A 1M-step "
                        "run outlives any single SLURM allocation, so this is what "
                        "makes requeueing safe")
    p.add_argument('--init-from', default=None,
                   help='path to a checkpoint whose *weights* seed a fresh run '
                        '(step, optimiser and scheduler are reset). The DiT has '
                        'no K-dependent parameters, so the state_dict loads for '
                        'any K. Ignored when <out>/checkpoint.pt exists '
                        '(auto-resume takes over on requeue).')
    p.add_argument('--cfg-dropout', type=float, default=0.0,
                   help='probability of zeroing the conditioning tokens during '
                        'training; <0 keeps the config default (0.10, which was '
                        'silently active with guidance off). Set 1.0 '
                        'for a genuinely unconditional run -- the marginal-only '
                        'floor any conditional model must beat')
    p.add_argument('--warmup-steps', type=int, default=20000,
                   help='linear lr warmup. Default 20k for the long (~2M-step) '
                        'runs; short smoke tests need a smaller value or they '
                        'never reach the full lr. 0 = min(500, steps//100)')
    p.add_argument('--device', default='cuda')
    p.add_argument('--seed', type=int, default=0)

    p.add_argument('--log-every', type=int, default=25)
    p.add_argument('--val-every', type=int, default=1000,
                   help='validation L_FM interval; cheap (no sampling)')
    p.add_argument('--sample-every', type=int, default=25000,
                   help='full sampling + figures during training; 0 = only at the end')
    # W&B: the repository's conventions (cardiac_eval.wandb_log; like the INR baselines' runs): project
    # GaussPriors, job type and first tag 'generative_prior', group = the experiment
    # generative_prior/<target dataset>/<run folder> (cardiac/logging.py).
    from cardiac_eval.wandb_log import add_wandb_args
    add_wandb_args(p)                 # --wandb online|offline|disabled, --wandb-project / -entity / -group / -tags
    p.add_argument('--wandb-name', default=None, help='default: <target dataset>/<run folder>')
    p.add_argument('--no-wandb', action='store_true', help='older spelling of --wandb disabled')

    # LRZ data adapter: read targets from the packed LMDB and conditioning
    # from processed_seg_allax.npz per subject. Skips the frg_dataset layout
    # entirely; --dataset / --sparse-root become irrelevant.
    # ------------------------------------------------- world-space data --
    p.add_argument('--world-gaussians', default='data/worldspace_preprocess/mean_psf_gaussians_k1024',
                   help='the world-space Gaussian dataset (default: K = 1024, the anchor of the '
                        'experiment plan; _k2048 / _k4096 for the K ablation). Targets in the chol '
                        "layout, conditioning from --world-images. 'none' falls back to the old "
                        '--lmdb / --dataset data')
    p.add_argument('--world-images', default='data/worldspace_preprocess/sa_la_lowmotion',
                   help='the preprocessed SAX stacks the Gaussians were fit to (+ split lists)')
    p.add_argument('--world-limit', type=int, default=0,
                   help='use only the first N subjects of each split (smoke runs)')
    p.add_argument('--train-subjects', type=int, default=0,
                   help='data scaling: train on a nested random subset of this many training '
                        'subjects (fixed order, so 4K is inside 8K); 0 = all')
    p.add_argument('--lmdb', default=None,
                   help='path to sparse_gauss_bf16.lmdb. When set, this dataset '
                        'replaces --dataset/--sparse-root and only the first 12 '
                        '"static" channels of the packed dynamic primitives are '
                        'used')
    p.add_argument('--mri-root', default=None,
                   help='directory of {sid}/processed_seg_allax.npz files')
    p.add_argument('--splits-json', default=None,
                   help='json {train/val/test: [ids]}')
    p.add_argument('--stats-cache', default=None,
                   help='.npz to read/write per-channel mean/std for the LMDB')
    p.add_argument('--render-loss', action='store_true',
                   help="FRG's timestep-weighted rendering loss: the predicted clean "
                        "Gaussians rendered at the conditioning slices (R_Seen) and the "
                        "subject's other acquired slices (R_Held), L1 against the real "
                        "pixels, weighted by w(t) = scale * min(1, t/0.9)^5")
    p.add_argument('--render-loss-scale', type=float, default=50.0,
                   help='scale of w(t) (the paper uses 50)')
    p.add_argument('--lpips-loss-scale', type=float, default=0.0,
                   help='LPIPS between the rendered and the real slices (seen + held-out, the render loss\'s '
                        'renders, both blacked outside the region) as an extra loss term, for samples with '
                        't >= --lpips-t-min: the L1 render loss alone regresses x-hat_1 to the conditional '
                        'median, which blurs what the slices leave open. 0 = off; needs --render-loss')
    p.add_argument('--lpips-t-min', type=float, default=0.8,
                   help='LPIPS only where x-hat_1 should already be sharp (at small t the posterior mean is '
                        'the right, blurry, target)')
    p.add_argument('--lpips-net', default='alex', choices=('alex', 'vgg'),
                   help='LPIPS backbone (alex: the evaluation metric; vgg: the usual choice as a loss)')
    p.add_argument('--gan-loss-scale', type=float, default=0.0,
                   help='adversarial term on the rendered slices (seen + held-out, as LPIPS): a PatchGAN '
                        'discriminator (spectral norm, hinge loss, its own Adam) judges rendered against real '
                        'slices of the t >= --gan-t-min samples; the generator term is scale x -D(render). '
                        '0 = off. Needs --render-loss')
    p.add_argument('--gan-t-min', type=float, default=0.8, help='GAN terms only for t >= this')
    p.add_argument('--gan-warmup', type=int, default=2000,
                   help='discriminator-only updates before the generator term starts (counted in the '
                        'discriminator state, so a resumed run does not warm up again)')
    p.add_argument('--gan-lr', type=float, default=1e-4, help='discriminator learning rate (Adam, betas 0.5, 0.9)')
    p.add_argument('--fork-from', default=None,
                   help='first launch of a new --out: start from this checkpoint.pt in full (weights, optimiser, '
                        'schedule, EMA, step), as --resume would; later launches resume <out>/checkpoint.pt. '
                        'For fine-tuning runs branched off another run (a new W&B run)')
    p.add_argument('--noise-scale-xyz', type=float, default=1.0,
                   help='prior std of the centre channels (normalised units; flow/matching.py prior_noise). '
                        '1 = the paper; < 1 starts the centres nearer the population mean. Training and sampling')
    p.add_argument('--noise-coupling', default='ot_xyz', choices=('independent', 'ot_xyz', 'ot_all'),
                   help='pairing of noise rows with Gaussians in training (flow/matching.py couple_noise): '
                        'ot_xyz (default) / ot_all = optimal assignment on the centre distance in mm / on all '
                        'normalised channels (same noise set, short paths); independent = the paper. Stored in the '
                        'checkpoint; a resumed run keeps its own (runs from before 2026-11-23 without it: independent)')
    p.add_argument('--prior-xyz', default='gaussian', choices=('statistics', 'gaussian'),
                   help='the prior of the centre channels, in training (the noise end of every pair) and in sampling '
                        '(the start at t = 0; flow/matching.py prior_noise): statistics = a draw from the data-driven '
                        'soft box of the training centres (U(-h, h) + N(0, s^2) per axis, fitted at launch: one (h, s) '
                        'for x and y, one for z; the box alone, --noise-scale-xyz does not apply); gaussian = '
                        'N(0, --noise-scale-xyz^2) '
                        '(the paper). Stored in the checkpoint; a resumed run keeps its own (runs from before '
                        '2026-11-23: gaussian). Evaluating a checkpoint with another start: heldout_world.py '
                        '--prior-xyz')
    p.add_argument('--coupling-workers', type=int, default=-1,
                   help='processes solving the assignments of --noise-coupling ot_* in parallel (flow/matching.py '
                        'couple_noise; 0 = in-process; -1 = min(batch size, CPUs / 2, 8))')
    p.add_argument('--val-gaussians', default=None,
                   help="world data: folder of the val subjects' fits (<eid>/gaussians.npz, the same recipe as the "
                        'training fits, e.g. compression_results/single_subject/gauss_pou/compr_12/val_ho-none for '
                        'K = 1024); default: the --world-gaussians folder. Val subjects come from the image folder\'s '
                        'val_subjects.txt either way: one without a fit is probed on its images (no val/l_fm, no '
                        'target_* row)')
    p.add_argument('--test-gaussians', default=None, help='the same for the test split (default: --world-gaussians)')
    p.add_argument('--val-subjects', type=int, default=0,
                   help='world data: val subjects of the probe (the first N of the list with held-out slices, fixed '
                        'for the run); 0 (default) = --probe-subjects, i.e. the same 100 val subjects as every earlier '
                        'run. A small N is a short, noisy check only; the full val split: '
                        'scripts/eval/heldout_world.py on <run>/checkpoints/step_*.pt')
    p.add_argument('--ckpt-history', action=argparse.BooleanOptionalAction, default=True,
                   help='also keep <run>/checkpoints/step_<s>.pt (weights + EMA, no optimiser) at every power of two '
                        's >= --ckpt-history-from, for evaluations of the whole split afterwards')
    p.add_argument('--ckpt-history-from', type=int, default=1024)
    p.add_argument('--ckpt-keep-every', type=int, default=0,
                   help='also keep <run>/checkpoints/step_<s>.pt every N optimiser steps, each in its own file (e.g. '
                        '10000: step_0010000.pt, step_0020000.pt, ...): the EMA weights as the model weights, no '
                        'optimiser (heldout_world.py evaluates them directly). 0 = off')
    p.add_argument('--traj-subjects', type=int, default=4,
                   help='world data: at every probe, sample this many probe subjects recording every Euler state and '
                        'log the movement of the Gaussian centres (cardiac/trajectories.py): traj/* scalars and, in '
                        'figures/step<N>/, traj_movement / traj_snapshots / traj_paths (.png, .gif) + trajectories.npz '
                        '-- 0 = off')
    p.add_argument('--traj-paths', type=int, default=80, help='Gaussians drawn as paths in traj_paths.png')
    p.add_argument('--no-traj-gif', action='store_true', help='skip the traj_paths.gif animation')
    p.add_argument('--traj-select', default='auto', choices=('auto', 'all', 'slab', 'random'),
                   help='which Gaussians the dot figures draw (cardiac/trajectories.py visible): auto = all up to 300, '
                        'above that those whose final centre lies in a --traj-slab-mm slab (z for x-y, y for x-z)')
    p.add_argument('--traj-slab-mm', type=float, default=10.0, help='slab thickness of --traj-select slab / auto')
    p.add_argument('--pairs-subjects', type=int, default=64,
                   help='world data: training subjects of figures/training_pairs.png (centre travel of the training '
                        "pairs under this run's prior and coupling vs the paper's; once, at the start). 0 = off")
    p.add_argument('--held-views', type=int, default=-1,
                   help='held-out slices per sample for R_Held (-1: 8 with --render-loss, else 0)')
    p.add_argument('--probe-steps', type=int, default=0,
                   help='Euler steps for the in-training probe and uncertainty map (0 = the '
                        'model default, 50). 25 is ~2x faster and ~0.8 dB lower in absolute PSNR, '
                        'same for every run (runs/sampling_steps); final evaluations keep 50')
    # PSF DEFAULT (2026-11-10, the repository's convention -- cardiac_eval: the slice-profile PSF is always on):
    # on the world-space data the photometric terms (render loss, gradient channels, guidance) render through
    # the SAX slice profile unless --no-render-psf. Before, they rendered point samples unless --render-psf was
    # passed, although the targets are PSF fits and are only meaningful through the PSF. Runs trained without
    # the flag before this date used no PSF in those terms (cfg.render_psf in their checkpoint says which).
    # The old --lmdb / --dataset data keeps its default (off). The world probe and scripts/eval/heldout_world.py
    # always evaluate through the dataset's PSF, whatever this flag says.
    p.add_argument('--render-method', choices=('auto', 'knn', 'splat'), default='auto',
                   help='how the photometric terms render the Gaussians (slice_render.RENDER): splat = every '
                        'Gaussian splatted onto each slice, knn = each pixel from its k nearest; auto = the '
                        "forward model the dataset's fits were trained with (builder.trainer 'splat' -> splat)")
    p.add_argument('--render-psf', action=argparse.BooleanOptionalAction, default=None,
                   help='photometric terms through the SAX slice profile (default: on for the world-space '
                        'data, see the note above; --no-render-psf: point samples). Old data: also the probes')
    p.add_argument('--probe-holdout', default=None,
                   help='world data: the hold-out protocol of the probe (cardiac_eval.holdout): every<K>, '
                        'stride<K>, keep<N> or none. Default: every2 -- every other SAX slice is held out, so each '
                        'held-out slice has acquired neighbours and a ground truth')
    p.add_argument('--probe-metrics', default='psnr,ssim',
                   help='world data: metrics of the probe (cardiac_eval: psnr, ssim, lpips)')
    p.add_argument('--probe-la-views', default='2ch,3ch,4ch',
                   help="world data: long-axis views the probe also scores ('none': SAX only)")
    p.add_argument('--probe-media-subjects', type=int, default=4,
                   help='world data: probe subjects (of the val probe) whose montages are logged per probe')
    p.add_argument('--probe-keep', type=int, default=0,
                   help='probes condition on this many evenly spaced slices (held-out protocol '
                        'keep-k, e.g. 4; 0 = the random-view samples) and log 2D metrics '
                        'separately for withheld (held_*) and conditioning (seen_*) slices. World data: '
                        'the older spelling of --probe-holdout keep<k>')
    p.add_argument('--image-metrics', action='store_true',
                   help='PSNR probe also reports SSIM and LPIPS (vs target and vs the '
                        'acquired volume; mean over SAX slices). Off by default so '
                        'runs started without it log exactly what they always did')
    p.add_argument('--lax-probe', action='store_true',
                   help='PSNR probe also renders each sample (and its target) on the '
                        'subject\'s acquired 2ch/3ch/4ch planes, logs lax_* metrics '
                        'and a figure (media/lax_planes). TUM / instant phase only')
    p.add_argument('--uncertainty-samples', type=int, default=0,
                   help='at every probe, sample the first val probe subject this many '
                        'times and log the spread (media/uncertainty and unc/*), on the '
                        'SAX slices and, with --lax-probe, between them on the LAX '
                        'planes. 0 = off')
    p.add_argument('--eval-keepalive-min', type=float, default=4.0,
                   help='During an evaluation, commit an eval/progress row to '
                        'wandb at most this often (0 = off). wandb shows a '
                        'resumed run as crashed after a few minutes without '
                        'history rows, and the probe runs ~30 min silently.')
    p.add_argument('--eval-at-start', action='store_true',
                   help='run validation, the PSNR probe and figures once at the '
                        'starting step (e.g. right after a resume), then train')
    p.add_argument('--valid-ids', default=None,
                   help='comma-separated subject ids the stores cover; default '
                        '<splits dir>/lrz_valid_ids.txt (filtered for the LRZ NPZs)')
    p.add_argument('--ed-lmdb', default=None,
                   help='packed image store. Its phase tag '
                        'must match the target store\'s (see '
                        'cardiac/phase.py); the dataset refuses to start otherwise')
    p.add_argument('--phase-frame', type=int, default=None,
                   help='targets = the fitted series evaluated at this acquisition '
                        'frame, on the fly from the 84-channel --lmdb. Must match '
                        'the --ed-lmdb frame. Default: '
                        'the stored static channels (old behaviour)')
    p.add_argument('--allow-phase-mismatch', action='store_true',
                   help='train even if targets and conditioning images show '
                        'different moments of the cycle. Only for reproducing '
                        'old runs: this is the LRZ bug')
    p.add_argument('--frames-root', default=None,
                   help='directory of per-subject frame NPZs {R, origin, affine, '
                        'length_scale_mm, volume_shape}. This is the frame the '
                        'primitives were fit in (identity R, volume-centre '
                        'origin, real SAX affine); without it, the dataset '
                        'refits an approximate frame from the segmentation')
    p.add_argument('--no-feature-cache', action='store_true',
                   help='skip precomputing DINO features. Necessary when '
                        'training over tens of thousands of subjects, which '
                        'would not fit the frozen features in RAM')
    p.add_argument('--max-cache-subjects', type=int, default=256,
                   help='per-worker LRU size for decoded subjects. With '
                        '--coord cardiac each entry carries the (V,7,H,W) '
                        'geometry tensor, so an entry costs 5.4 MB instead of '
                        '1.3 MB and 32 workers x 256 needs ~44 GB of host RAM '
                        '-- enough to get OOM-killed. Lower it when geometry '
                        'is on; the ED store makes a miss cheap.')
    p.add_argument('--data-cache', choices=('auto', 'lazy'), default='auto',
                   help='world data (--world-gaussians): auto = every training subject in RAM (compact: uint8 frame, '
                        'region, affine, targets; the per-pixel geometry is computed from the affine) when the '
                        "job's free RAM allows, then, after --vram-cache-after steps, as many as fit next to the "
                        'measured training peak in VRAM (batches built on the GPU); otherwise, and with lazy, the '
                        'per-worker LRU (--max-cache-subjects). Default: %(default)s')
    p.add_argument('--ram-margin-gb', type=float, default=8.0,
                   help='--data-cache auto: RAM left free next to the cache. Default: %(default)s')
    p.add_argument('--vram-cache-after', type=int, default=20,
                   help='--data-cache auto: optimiser steps after a (re)start at which the peak GPU memory of '
                        'training is measured and the cache moved to VRAM within total - peak - margin. '
                        'Default: %(default)s')
    p.add_argument('--vram-margin-gb', type=float, default=2.0,
                   help='--data-cache auto: VRAM left free next to the measured peak (at least 8 %% of the GPU). '
                        'Default: %(default)s')
    p.add_argument('--num-workers', type=int, default=8,
                   help='DataLoader workers, only used when --lmdb is set. The '
                        'frg_dataset path keeps num_workers=0 because subjects '
                        'live in the driver process cache')

    B.add_arguments(p)
    args = p.parse_args(argv)
    if str(args.world_gaussians).lower() in ('', 'none'):
        args.world_gaussians = None
    if args.n_views is None:
        args.n_views = 13 if args.world_gaussians else 8
    if args.image_size is None:
        args.image_size = 128 if args.encoder == 'patchify' else 224
    return args


def chamfer(a: np.ndarray, b: np.ndarray) -> float:
    """Symmetric mean nearest-neighbour distance between two point sets.

    Order-independent, so it measures the *set* rather than the array -- the
    right check when the model may permute primitives relative to the target.
    """
    from scipy.spatial import cKDTree
    d_ab, _ = cKDTree(b).query(a)
    d_ba, _ = cKDTree(a).query(b)
    return float(0.5 * (d_ab.mean() + d_ba.mean()))


@torch.no_grad()
def validation_loss(denoiser, cond, ds, cfg, device, n_repeat: int = 4,
                    max_subjects: int = 0, rank: int = 0, world: int = 1,
                    group=None) -> float:
    """L_FM on held-out subjects. No sampling, so it is cheap enough to run often.

    Averaged over several noise/timestep draws because with a handful of
    subjects a single draw is almost pure variance.

    `max_subjects` caps the sweep. At 12 subjects the full pass was free; at 400
    it is 1600 forward passes every `--val-every` steps and would dominate the
    run. A fixed prefix keeps the number comparable across evaluations.
    """
    denoiser.eval()
    total, count = 0.0, 0
    n = len(ds) if max_subjects <= 0 else min(max_subjects, len(ds))
    for i in range(rank, n, world):          # every rank takes its share
        s = ds[i]
        if s['z1'] is None:                  # an evaluation subject without a fit: no flow-matching target
            continue
        z1 = s['z1'][None].to(device)
        f = s.get('features')
        tok = cond(s['slices'][None].to(device), s['geometry'][None].to(device),
                   f[None].to(device) if f is not None else None)
        for _ in range(n_repeat):
            t = sample_t(1, device, cfg)
            eps = couple_noise(z1, prior_noise(None, cfg, like=z1), cfg.noise_coupling, ds.std[:3])
            z_t = interpolate(z1, eps, t)
            total += float(flow_matching_loss(denoiser(z_t, t, tok), z_t, z1,
                                              eps, t, cfg.prediction,
                                              channel_weights(cfg, device)))
            count += 1
    denoiser.train()
    if world > 1:
        parts = [None] * world
        dist.all_gather_object(parts, (total, count), group=group)
        total, count = sum(p[0] for p in parts), sum(p[1] for p in parts)
    return total / count if count else None


def render_l1(phys, geometry, slices, mask, region=None, return_render=False):
    """(B,) rendering loss of a batch at the given slices: one batched render (slice_render.slice_l1_batched),
    or the per-subject loop with slice_render.BATCHED off. return_render: also the render (B, V, H, W)."""
    if BATCHED['on']:
        return slice_l1_batched(phys, geometry, slices, mask, region, return_render=return_render)
    if return_render:
        raise SystemExit('--lpips-loss-scale needs the batched renderer (slice_render.BATCHED on)')
    return torch.stack([slice_l1(phys[b], geometry[b], slices[b], mask[b],
                                 region=None if region is None else region[b]) for b in range(len(phys))])


class RenderLPIPS:
    """LPIPS (lpips package, frozen) between rendered and real slices, as cardiac_eval scores it: both in [-1, 1],
    blacked out outside the region, grayscale replicated to RGB. (B,) per subject, the mean over its valid slices."""

    def __init__(self, net: str, device):
        import lpips
        self.model = lpips.LPIPS(net=net, verbose=False).to(device).eval()
        for q in self.model.parameters():
            q.requires_grad_(False)

    def __call__(self, pred, slices, mask=None, region=None):
        B, V, H, W = pred.shape
        tgt = slices[:, :, 0].to(pred) * 2.0 - 1.0
        if region is not None:
            r = region[:, :, 0].to(pred.device) > 0.5
            pred, tgt = torch.where(r, pred, -1.0), torch.where(r, tgt, -1.0)
        x = pred.clamp(-1.0, 1.0).reshape(B * V, 1, H, W).expand(-1, 3, -1, -1)
        y = tgt.reshape(B * V, 1, H, W).expand(-1, 3, -1, -1)
        d = self.model(x, y).view(B, V).float()
        m = torch.ones_like(d) if mask is None else mask.to(d)
        return (d * m).sum(1) / m.sum(1).clamp_min(1.0)


class PatchDiscriminator(nn.Module):
    """pix2pix-style PatchGAN on single-channel slices in [-1, 1] (outside the region -1): 4 strided convolutions
    with spectral norm and LeakyReLU, one logit per ~46 px patch."""

    def __init__(self, ch: int = 64, n_layers: int = 3):
        super().__init__()
        sn = nn.utils.spectral_norm
        layers, c = [sn(nn.Conv2d(1, ch, 4, 2, 1)), nn.LeakyReLU(0.2, True)], ch
        for i in range(1, n_layers):
            c2 = min(ch * 2 ** i, 512)
            layers += [sn(nn.Conv2d(c, c2, 4, 2, 1)), nn.LeakyReLU(0.2, True)]
            c = c2
        c2 = min(c * 2, 512)
        layers += [sn(nn.Conv2d(c, c2, 4, 1, 1)), nn.LeakyReLU(0.2, True), sn(nn.Conv2d(c2, 1, 4, 1, 1))]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class RenderGAN:
    """Adversarial term on the rendered slices. The discriminator is trained here (hinge loss, its own Adam, one
    update per micro-batch with any late-t sample); under DDP its gradients are averaged by hand, so it needs no
    DDP wrapper. `images` prepares slices as RenderLPIPS does (region outside -1, only the valid slices)."""

    def __init__(self, device, lr: float, warmup: int, world: int = 1):
        self.D = PatchDiscriminator().to(device)
        self.opt = torch.optim.Adam(self.D.parameters(), lr=lr, betas=(0.5, 0.9))
        self.warmup, self.world, self.n_updates = int(warmup), int(world), 0

    @staticmethod
    def images(pred, slices, mask=None, region=None):
        B, V, H, W = pred.shape
        tgt = slices[:, :, 0].to(pred) * 2.0 - 1.0
        if region is not None:
            r = region[:, :, 0].to(pred.device) > 0.5
            pred, tgt = torch.where(r, pred, -1.0), torch.where(r, tgt, -1.0)
        keep = (torch.ones(B, V, dtype=torch.bool, device=pred.device) if mask is None
                else mask.to(pred.device).bool()).reshape(-1)
        fake = pred.clamp(-1.0, 1.0).reshape(B * V, 1, H, W)[keep]
        real = tgt.reshape(B * V, 1, H, W)[keep]
        return fake, real

    @property
    def active(self) -> bool:
        return self.n_updates >= self.warmup

    def g_loss(self, fake):
        """Generator hinge term, -D(fake), mean over patches and images; D's weights get no gradient."""
        for q in self.D.parameters():
            q.requires_grad_(False)
        out = -self.D(fake).mean()
        for q in self.D.parameters():
            q.requires_grad_(True)
        return out

    def d_step(self, fake, real) -> dict:
        """One discriminator update on detached renders; returns its loss and mean logits."""
        n = torch.tensor([float(len(fake))], device=next(self.D.parameters()).device)
        self.opt.zero_grad(set_to_none=True)
        if len(fake):
            lr_, lf_ = self.D(real), self.D(fake.detach())
            loss = torch.relu(1.0 - lr_).mean() + torch.relu(1.0 + lf_).mean()
            loss.backward()
            out = {'train/gan_d': float(loss.detach()), 'train/d_real': float(lr_.detach().mean()),
                   'train/d_fake': float(lf_.detach().mean())}
        else:                     # no late-t sample on this rank: zero gradients, still all-reduced
            out = {}
        for q in self.D.parameters():
            if q.grad is None:
                q.grad = torch.zeros_like(q)
        if self.world > 1:
            dist.all_reduce(n)
            for q in self.D.parameters():
                dist.all_reduce(q.grad)
                q.grad /= self.world
        if float(n) > 0:          # the same decision on every rank
            self.opt.step()
            self.n_updates += 1
        return out

    def state_dict(self):
        return {'D': self.D.state_dict(), 'opt': self.opt.state_dict(), 'n_updates': self.n_updates}

    def load_state_dict(self, st):
        self.D.load_state_dict(st['D']); self.opt.load_state_dict(st['opt'])
        self.n_updates = int(st.get('n_updates', 0))


def _guidance_for(sample, cfg, blk, normaliser, max_points: int):
    """CardiacGuidance for one subject, or None when the block is off.

    Built per subject because R_Seen is defined against *that* subject's
    observed slices -- the gradient has no meaning against anyone else's.
    """
    if blk['guidance'] == 'none':
        return None
    rend = None
    if blk['use_photometric']:
        batch = {'geometry': sample['geometry'][None],
                 'slices': sample['slices'][None]}
        if 'mask' in sample:                       # padded slices are not data
            batch['mask'] = sample['mask'][None]
        if 'region' in sample:                     # world data: the region the fits saw
            batch['region'] = sample['region'][None]
        rend = renderer_from_batch(batch, max_points=max_points)
    return CardiacGuidance(cfg, renderer=rend, normaliser=normaliser,
                           use_cfg=blk['use_cfg'])


@torch.no_grad()
def sample_and_score(denoiser, cond, ds, cfg, device,
                     max_subjects: int = 0, blk=None, normaliser=None,
                     pg_max_points: int = 20000) -> list[dict]:
    """Full Euler sampling per subject, with set-level metrics.

    Capped for the same reason as `validation_loss`: a full Euler solve per
    subject over 400 subjects is not an evaluation, it is a second training run.
    """
    denoiser.eval()
    rows = []
    n = len(ds) if max_subjects <= 0 else min(max_subjects, len(ds))
    for i in range(n):
        s = ds[i]
        if s['z1'] is None:
            continue
        z1 = s['z1'][None].to(device)
        f = s.get('features')
        tok = cond(s['slices'][None].to(device), s['geometry'][None].to(device),
                   f[None].to(device) if f is not None else None)
        gd = (_guidance_for(s, cfg, blk, normaliser, pg_max_points)
              if blk is not None else None)
        z = euler_sample(denoiser, z1.shape, tok, cfg, device, guidance=gd)
        pred = ds.denormalise(z[0].cpu())
        targ = ds.denormalise(z1[0].cpu())
        mae = (pred - targ).abs().mean(0)
        rows.append({
            'subject': s['subject'],
            'mae_overall': float(mae.mean()),
            'mae_position': float(mae[:3].mean()),
            'chamfer_position': chamfer(pred[:, :3].numpy(), targ[:, :3].numpy()),
            # A random draw, denormalised, already has the right marginal
            # statistics -- so this is a *strong* baseline, not a trivial one.
            'chamfer_vs_noise': chamfer(
                ds.denormalise(torch.randn_like(z1[0]).cpu())[:, :3].numpy(),
                targ[:, :3].numpy()),
            '_pred': pred.numpy(), '_targ': targ.numpy(),
        })
    denoiser.train()
    return rows


def log_render_figures(logger, rows, ds, args, device, tag: str, step=None,
                       max_subjects: int = 2):
    """Reconstruction figures for a few subjects.

    The TUM path reads the geometry dict from the built dataset's per-subject
    NPZ and the source volume from a densified NIfTI. The LRZ path exposes
    `ds.geometry(sid)` on the LMDB dataset (canonical frame) and drops the
    source panel because there is no densified reference here -- the SAX
    stack we do have is only 9 slices at 10 mm spacing.
    """
    for r in rows[:max_subjects]:
        sid = r['subject']
        geom = None
        src = None
        if hasattr(ds, 'geometry'):                  # LRZ / LMDB path
            try:
                geom = ds.geometry(sid)
                # Show the ED SAX stack (128,128,9) as the source panel; on
                # LRZ this replaces the densified `superresolution.nii` we do
                # not have. `figure_reconstruction` maps [-1, 1] intensity;
                # the stack lives in [0, 1] so scale accordingly.
                if hasattr(ds, 'sax_ed'):
                    src = ds.sax_ed(sid).astype(np.float32) * 2.0 - 1.0
            except Exception as e:                   # noqa: BLE001
                print(f'  [warn] {sid} ds.geometry: {e}')
        else:                                        # TUM / frg_dataset path
            try:
                geom = subject_geometry(args.dataset, sid)
                src = load_source_volume(args.superres_root, sid, args.superres_name)
            except Exception as e:                   # noqa: BLE001
                print(f'  [warn] {sid} render figures: {e}')
        if geom is None:
            continue
        logger.log_figure(f'media/{tag}_reconstruction',
                          figure_reconstruction(r['_pred'], r['_targ'], sid, geom,
                                                device, source=src,
                                                psf=bool(getattr(args, 'render_psf', False))), step=step)


@torch.no_grad()
def log_timelapse(logger, ds, denoiser, cond, cfg, args, device, step=None,
                  index: int = 0):
    """Sample one subject again, recording the integration path, and log a video.

    A second solve rather than reusing the one in `sample_and_score`: keeping
    the trajectory would mean holding `n_frames` copies of every subject's
    parameters, and only one subject is ever animated.
    """
    if args.timelapse_frames <= 0:
        return
    try:
        denoiser.eval()
        s = ds[index]
        z1 = s['z1'][None].to(device)
        f = s.get('features')
        tok = cond(s['slices'][None].to(device), s['geometry'][None].to(device),
                   f[None].to(device) if f is not None else None)
        traj = []
        euler_sample(denoiser, z1.shape, tok, cfg, device,
                     trajectory=traj, n_frames=args.timelapse_frames)
        geom = (ds.geometry(s['subject']) if hasattr(ds, 'geometry')
                else subject_geometry(args.dataset, s['subject']))
        frames = timelapse_frames(traj, geom, device, denormalise=ds.denormalise)
        logger.log_video(f'media/sampling_timelapse', frames,
                         fps=args.timelapse_fps, step=step)
    except Exception as e:                       # a video must never end a run
        print(f'  [warn] timelapse: {e}')
    finally:
        denoiser.train()


def save_checkpoint(path, denoiser, cond, cfg, step, opt=None, sched=None,
                    ema=None, gan=None):
    """Write via a temporary file, then rename.

    A rename is atomic on POSIX, so a job killed mid-write leaves the previous
    checkpoint intact rather than a truncated one. Over a multi-week run that
    difference is the whole point of checkpointing.
    """
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    torch.save({'step': step, 'denoiser': unwrap(denoiser).state_dict(),
                'cond': unwrap(cond).state_dict(), 'cfg': cfg.__dict__,
                'opt': opt.state_dict() if opt else None,
                'sched': sched.state_dict() if sched else None,
                'ema': ema.state_dict() if ema is not None else None,
                'gan': gan.state_dict() if gan is not None else None}, tmp)
    tmp.replace(path)


def check_geometry(ck, args, path):
    """Refuse checkpoints trained on the transposed geometry channels (before
    2026-10-09) when this run uses geometry: the data now carries the corrected
    positions, and resuming would silently change what the model sees."""
    uses_geometry = getattr(args, 'coord', 'cardiac') != 'none' or getattr(args, 'rope', False)
    if uses_geometry and (ck.get('cfg') or {}).get('geometry') != 'fixed':
        raise SystemExit(
            f'{path} was trained on the old, in-plane transposed geometry channels '
            f'(no cfg["geometry"] == "fixed"). Only the corrected geometry exists now; '
            f'start a new run (fresh --out) instead of resuming this one.')


def _maybe_init_from(args, denoiser, cond, device) -> int:
    """Load only weights from --init-from and reset step to 0.

    The DiT and slice conditioner have no K-dependent parameters -- every
    weight shape is a function of `hidden_dim`, `n_blocks`, etc., not of the
    sequence length, so a checkpoint loads into a model with a different K.
    """
    if not getattr(args, 'init_from', None):
        return 0
    path = Path(args.init_from)
    if not path.exists():
        raise SystemExit(f'--init-from {path} does not exist')
    ck = torch.load(path, map_location=device, weights_only=False)
    check_geometry(ck, args, path)
    try:
        unwrap(denoiser).load_state_dict(ck['denoiser'])
        unwrap(cond).load_state_dict(ck['cond'])
    except RuntimeError as e:
        raise SystemExit(
            f'cannot init from {path}: state_dict shape mismatch.\n'
            f'  {type(e).__name__}: {str(e)[:200]}\n'
            f"This should only happen if the block flags (encoder, channels, "
            f"hidden_dim, ...) differ from the run that wrote the checkpoint.")
    print(f'initialised from {path} (step reset to 0)', flush=True)
    return 0


def maybe_resume(args, out, denoiser, cond, opt, sched, device) -> int:
    """Restore denoiser, conditioner, optimiser and schedule. Returns the step."""
    if args.resume == 'none':
        return _maybe_init_from(args, denoiser, cond, device)
    path = out / 'checkpoint.pt' if args.resume == 'auto' else Path(args.resume)
    if args.resume == 'auto' and not path.exists() and getattr(args, 'fork_from', None):
        path = Path(args.fork_from)
        if not path.exists():
            raise SystemExit(f'--fork-from {path} does not exist')
        print(f'first launch of {out}: forking {path}', flush=True)
    if not path.exists():
        if args.resume not in ('auto', 'none'):
            raise SystemExit(f'--resume {path} does not exist')
        # No local checkpoint means either a fresh run, or the first launch
        # of a run that should seed weights from --init-from.
        return _maybe_init_from(args, denoiser, cond, device)
    ck = torch.load(path, map_location=device, weights_only=False)
    check_geometry(ck, args, path)
    try:
        unwrap(denoiser).load_state_dict(ck['denoiser'])
        unwrap(cond).load_state_dict(ck['cond'])
    except RuntimeError as e:
        # Changing a block changes tensor shapes, so a checkpoint from a
        # different configuration cannot be resumed. Say so plainly -- a raw
        # state_dict dump gives no hint that the cause is a block flag.
        raise SystemExit(
            f'cannot resume {path}: it was written by a different block '
            f'configuration.\n  {type(e).__name__}: {str(e)[:200]}\n'
            f'Use a fresh --out for each configuration, or --resume none.')
    if ck.get('opt'):
        opt.load_state_dict(ck['opt'])
    if ck.get('sched'):
        sched.load_state_dict(ck['sched'])
    step = int(ck.get('step', 0))
    # Handed to main() for the EMA, which is built after this returns. A
    # checkpoint written before EMA existed has None here, and the EMA then
    # starts from the resumed weights.
    args._resume_ema = ck.get('ema')
    args._resume_gan = ck.get('gan')
    args._resume_cfg = ck.get('cfg')
    print(f'resumed from {path} at step {step}'
          + (' (with EMA)' if args._resume_ema else ''), flush=True)
    return step


def main(argv=None):
    args = parse_args(argv)
    rank, world, local_rank = setup_distributed()
    is_main = rank == 0
    # Evaluation is sharded over all ranks and its results gathered on a CPU
    # (gloo) group. Waiting there is plain CPU blocking: a rank parked in an
    # NCCL collective instead blocks in a CUDA sync, which stalls its NCCL
    # watchdog thread, and after 480 s the heartbeat monitor kills the job --
    # all three ablations died this way in the 128-subject probe.
    eval_pg = None
    if world > 1:
        import datetime
        eval_pg = dist.new_group(backend='gloo', timeout=datetime.timedelta(
            minutes=int(os.environ.get('GAUSSGEN_DIST_TIMEOUT_MIN', '180'))))
    # Seeds differ per rank so the noise and timestep draws are not identical
    # across GPUs -- with the same seed everywhere, a larger world size would
    # only repeat the same gradient rather than average distinct ones.
    torch.manual_seed(args.seed + rank)
    device = (torch.device(f'cuda:{local_rank}') if world > 1
              else torch.device(args.device if torch.cuda.is_available() else 'cpu'))
    out = Path(args.out)
    if is_main:
        out.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------- data --
    blk = B.resolve(args)
    data_cache = None                               # --data-cache auto on the world data: preload() info
    if args.world_gaussians:
        from ..cardiac.data_world import WorldGaussianDataset
        from ..cardiac.slice_render import set_layout
        if args.held_views < 0:
            args.held_views = 12 if args.render_loss else 0
        wcommon = dict(gauss_root=args.world_gaussians, image_root=args.world_images,
                       n_views=args.n_views, image_size=args.image_size, seed=args.seed,
                       held_views=args.held_views, semantic_lmdb=args.semantic_lmdb,
                       semantic_dims=args.semantic_dims, limit=args.world_limit,
                       max_cache_subjects=args.max_cache_subjects)
        train_ds = WorldGaussianDataset(**wcommon, split='train', random_views=args.random_views,
                                        min_views=args.min_views, stats_cache=args.stats_cache,
                                        subset=args.train_subjects)
        # Evaluation splits: every listed subject with images; fits (targets) where --val/--test-gaussians has them
        val_ds = WorldGaussianDataset(**wcommon, split='val', stats=(train_ds.mean, train_ds.std),
                                      fits_root=args.val_gaussians, require_fits=False)
        test_ds = WorldGaussianDataset(**wcommon, split='test', stats=(train_ds.mean, train_ds.std),
                                       fits_root=args.test_gaussians, require_fits=False)
        print(f'  val: {len(val_ds)} subjects, {sum(map(val_ds.has_fit, val_ds.ids))} with a fit '
              f'({val_ds.fits_root})')
        set_layout('chol', train_ds.length_scale_mm, train_ds.min_scale_mm, train_ds.max_scale_mm,
                   additive=train_ds.additive)
        if args.render_method == 'auto':
            args.render_method = train_ds.render_method
        if args.data_cache == 'auto':
            from ..cardiac.data_world import gpu_busy
            n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 8)
            with gpu_busy(device):                      # the cluster ends jobs whose GPU idles for 20-40 min
                data_cache = train_ds.preload(ram_margin_gb=args.ram_margin_gb, workers=max(4, min(32, n_cpu)))
            if data_cache['mode'] != 'ram':
                data_cache = None
    elif args.lmdb:
        if not (args.mri_root and args.splits_json):
            raise SystemExit('--lmdb also requires --mri-root and --splits-json')
        # The per-pixel geometry tensor is read only by the conditioner (when
        # coord_dim > 0) and by the photometric renderer. With neither active
        # it is built, cached, interpolated and transferred to the GPU on every
        # step and then discarded, so skip producing it at all.
        need_geometry = blk['coord_dim'] > 0 or blk['use_photometric']
        if not need_geometry:
            print('  geometry: not built (coord_dim=0, no photometric guidance)')
        if args.held_views < 0:
            args.held_views = 8 if args.render_loss else 0
        common = dict(lmdb_path=args.lmdb, mri_root=args.mri_root,
                      held_views=args.held_views,
                      splits_json=args.splits_json,
                      frames_root=args.frames_root,
                      ed_lmdb=args.ed_lmdb,
                      valid_ids_file=args.valid_ids,
                      allow_phase_mismatch=args.allow_phase_mismatch,
                      phase_frame=args.phase_frame,
                      need_geometry=need_geometry,
                      max_cache_subjects=args.max_cache_subjects,
                      n_views=args.n_views, image_size=args.image_size,
                      seed=args.seed,
                      semantic_lmdb=args.semantic_lmdb,
                      semantic_dims=args.semantic_dims,
                      semantic_labels=args.semantic_labels,
                      # Keyed by store name too: a smoke run on a small test
                      # store must never write the cache production loads.
                      semantic_stats=(f'{paths.DATA_ROOT}/lrz_stats_sem{args.semantic_dims}'
                                      f'{"L" if args.semantic_labels else ""}_'
                                      f'{Path(args.semantic_lmdb).stem if args.semantic_lmdb else "none"}'
                                      f'.npz'))
        train_ds = CardiacLMDBDataset(**common, split='train',
                                      random_views=args.random_views,
                                      min_views=args.min_views,
                                      stats_cache=args.stats_cache)
        val_ds = CardiacLMDBDataset(**common, split='val',
                                    stats=(train_ds.mean, train_ds.std))
        test_ds = CardiacLMDBDataset(**common, split='test',
                                     stats=(train_ds.mean, train_ds.std))
    else:
        train_ds = CardiacSparseDataset(args.dataset, args.sparse_root, 'train',
                                        n_views=args.n_views,
                                        image_size=args.image_size, seed=args.seed,
                                        random_views=args.random_views,
                                        min_views=args.min_views)
        # Validation inherits the training statistics -- fitting its own would leak.
        val_ds = CardiacSparseDataset(args.dataset, args.sparse_root, 'val',
                                      n_views=args.n_views,
                                      image_size=args.image_size, seed=args.seed,
                                      stats=(train_ds.mean, train_ds.std))
        test_ds = CardiacSparseDataset(args.dataset, args.sparse_root, 'test',
                                       n_views=args.n_views,
                                       image_size=args.image_size, seed=args.seed,
                                       stats=(train_ds.mean, train_ds.std))
    D = train_ds.n_channels
    normaliser = ParameterNormaliser(train_ds.mean, train_ds.std).to(device)
    lpips_fn = RenderLPIPS(args.lpips_net, device) if args.lpips_loss_scale > 0 else None
    gan_fn = (RenderGAN(device, args.gan_lr, args.gan_warmup, world) if args.gan_loss_scale > 0 else None)
    N = train_ds[0]['z1'].shape[0]
    print(f'train {len(train_ds)} subjects | val {len(val_ds)} | '
          f'{N} primitives x {D} channels | {args.n_views} slices/sample')

    # ------------------------------------------------------------ model --
    print('  ' + B.summary_line(blk))
    cfg = FRGConfig(
        c_gaussian=D, n_gaussians=N, hidden_dim=args.hidden_dim,
        n_blocks=args.blocks, n_heads=args.heads,
        head_dim=args.hidden_dim // args.heads,
        n_registers=args.registers, image_size=args.image_size,
        concat_render_grad=blk['concat_render_grad'],
        cfg_scale=blk['cfg_scale'], lambda_pg=blk['lambda_pg'],
        lr=args.lr, total_steps=args.steps,
        warmup_steps=(args.warmup_steps if args.warmup_steps > 0
                      else min(500, max(1, args.steps // 100))),
        lr_schedule=args.lr_schedule,
    )
    if args.lr_min is not None:
        cfg.lr_min = float(args.lr_min)
    if args.cfg_dropout >= 0:
        cfg.cfg_dropout = args.cfg_dropout
    cfg.prediction = args.prediction
    if args.timestep_schedule:
        cfg.timestep_schedule = args.timestep_schedule
    cfg.t_logit_mean, cfg.t_logit_std = args.t_logit_mean, args.t_logit_std
    cfg.tread_ratio = args.tread_ratio
    cfg.tread_start, cfg.tread_end = args.tread_start, args.tread_end
    cfg.tread_tokens = args.tread_tokens
    cfg.tread_fp32_after = not args.no_tread_fp32_after
    cfg.geometry = 'fixed'          # pixel positions after the 2026-10-09 fix; checked on resume
    cfg.noise_scale_xyz, cfg.noise_coupling = float(args.noise_scale_xyz), args.noise_coupling
    cfg.render_loss = bool(args.render_loss)
    # A per-run override of the rendering-loss weight, read at every start: <out>/render_loss_scale holding a number.
    # Already queued segments of a run pick it up without being resubmitted (h2_final, h2_ot: 50 -> 150, 2026-12-01).
    _rls = out / 'render_loss_scale'
    if _rls.is_file():
        args.render_loss_scale = float(_rls.read_text().split()[0])
        print(f'  render-loss scale {args.render_loss_scale:g} (from {_rls})', flush=True)
    cfg.render_weight_scale = float(args.render_loss_scale)
    if args.lpips_loss_scale > 0 and not args.render_loss:
        raise SystemExit('--lpips-loss-scale needs --render-loss (it scores the render loss\'s renders)')
    cfg.lpips_loss_scale, cfg.lpips_t_min, cfg.lpips_net = (float(args.lpips_loss_scale), float(args.lpips_t_min),
                                                            args.lpips_net)
    if args.gan_loss_scale > 0 and not args.render_loss:
        raise SystemExit('--gan-loss-scale needs --render-loss (it judges the render loss\'s renders)')
    cfg.gan_loss_scale, cfg.gan_t_min, cfg.gan_warmup = (float(args.gan_loss_scale), float(args.gan_t_min),
                                                         int(args.gan_warmup))
    cfg.rope, cfg.rope_dims = args.rope, args.rope_dims
    cfg.rope_min_wavelength_mm, cfg.rope_max_wavelength_mm = args.rope_wavelengths
    cfg.rope_length_scale_mm = float(getattr(train_ds, 'length_scale_mm', 60.0))
    # --render-psf: probes AND the photometric terms (render loss, gradient channels, guidance) render
    # through the slice profile the targets were fit with.
    if args.render_psf is None:                # default: on for the world-space data (note at --render-psf)
        args.render_psf = bool(args.world_gaussians)
    cfg.render_psf = bool(args.render_psf)
    from ..cardiac.slice_render import set_psf
    set_psf(cfg.render_psf, 8.0, cfg.rope_length_scale_mm)
    cfg.rope_t_scale = not args.no_rope_t_scale
    # Saved with the checkpoint so evaluation can rebuild matching targets.
    n_sem = getattr(train_ds, 'n_semantic', 0)
    cfg.base_channels = D - n_sem
    # The data a checkpoint was trained on, so eval rebuilds the same pairing
    # and can refuse a store from a different moment of the cycle.
    cfg.lmdb, cfg.ed_lmdb, cfg.stats_cache = args.lmdb, args.ed_lmdb, args.stats_cache
    cfg.world_gaussians, cfg.world_images = args.world_gaussians, args.world_images
    cfg.layout = 'chol' if args.world_gaussians else 'mcmc'
    # The photometric terms render like the fits (slice_render.set_layout above): 'additive' or 'pou'.
    cfg.render_mode = 'additive' if getattr(train_ds, 'additive', False) else 'pou'
    if args.render_method == 'auto':
        args.render_method = 'knn'
    cfg.render_method = args.render_method
    from ..cardiac.slice_render import set_render_method
    set_render_method(cfg.render_method)
    # Everything evaluation needs to rebuild the conditioner and the normalisation exactly.
    cfg.blocks = {k: blk[k] for k in ('encoder', 'coord', 'channels', 'coord_dim', 'use_intensity',
                                     'patch_size', 'patch_dim', 'use_photometric')}
    cfg.stats_mean = [float(x) for x in train_ds.mean]
    cfg.stats_std = [float(x) for x in train_ds.std]
    # The sampler's start (inference only; flow/matching.py sampler_start); a resumed run keeps its own (below)
    cfg.prior_xyz = args.prior_xyz
    if cfg.prior_xyz == 'statistics' and args.noise_scale_xyz != 1.0:
        raise SystemExit('--noise-scale-xyz does not apply to --prior-xyz statistics (the soft box alone)')
    if hasattr(train_ds, 'centre_soft_box'):
        cfg.prior_box_h, cfg.prior_box_s = train_ds.centre_soft_box()
    elif cfg.prior_xyz == 'statistics':
        raise SystemExit('--prior-xyz statistics needs the world-space data (per-subject centres); pass '
                         '--prior-xyz gaussian')
    cfg.splits_json, cfg.valid_ids = args.splits_json, args.valid_ids
    cfg.phase_frame = args.phase_frame
    cfg.target_phase = getattr(train_ds, 'target_phase', None)
    cfg.image_phase = getattr(train_ds, 'image_phase', None)
    cfg.semantic_lmdb = args.semantic_lmdb
    cfg.semantic_dims = args.semantic_dims
    cfg.semantic_labels = args.semantic_labels
    cfg.semantic_loss_weight = args.semantic_loss_weight
    if n_sem:
        print(f'  semantic: {D - n_sem} base + '
              f'{4 if args.semantic_labels else 0} labels + {args.semantic_dims} {Path(args.semantic_lmdb).stem} '
              f'= {D} channels, loss weight {args.semantic_loss_weight}', flush=True)
    print(f'  recipe : prediction={cfg.prediction} t~{cfg.timestep_schedule}'
          + (f'({cfg.t_logit_mean},{cfg.t_logit_std})'
             if cfg.timestep_schedule == 'logit_normal' else '')
          + f' registers={cfg.n_registers} cfg_dropout={cfg.cfg_dropout}'
          + f' ema={args.ema_decay or "off"}'
          + (f' tread={cfg.tread_ratio}@{cfg.tread_start}..{cfg.tread_end}'
             f'/{cfg.tread_tokens}' if cfg.tread_ratio > 0 else ' tread=off')
          + (f' rope={cfg.rope_dims}/{cfg.head_dim}ch '
             f'{cfg.rope_min_wavelength_mm:g}-{cfg.rope_max_wavelength_mm:g}mm'
             f'{"*t" if cfg.rope_t_scale else ""}' if cfg.rope else ' rope=off'),
          flush=True)
    if device.type == 'cuda':
        print(f'  device: {device} = {torch.cuda.get_device_name(device)}')
    if args.tf32 and device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision('high')
        print('  tf32   : on')
    denoiser = FRGDenoiser(cfg).to(device)
    if cfg.rope:
        denoiser.set_position_stats(train_ds.mean, train_ds.std)
    cond_kw = dict(coord_dim=blk['coord_dim'], use_intensity=blk['use_intensity'],
                   patch_size=blk['patch_size'], patch_dim=blk['patch_dim'])
    cond = (SliceConditioner.with_dino(cfg, **cond_kw)
            if blk['encoder'] == 'dinov2'
            else SliceConditioner(cfg, encoder=blk['encoder'], **cond_kw)).to(device)
    n_cond = sum(p.numel() for p in cond.parameters() if p.requires_grad)
    print(f'denoiser {denoiser.n_parameters()/1e6:.1f}M trainable | '
          f'conditioner {n_cond/1e6:.2f}M trainable '
          f'({cond.token_dim} ch -> {cfg.hidden_dim}, encoder={args.encoder})')

    opt, sched = build_optimizer(nn.ModuleList([denoiser, cond]), cfg)

    # Token grid per slice: the image divided by the encoder's patch stride. This is logged rather
    # than used, but it is the number that decides the DiT sequence length --
    # image tokens are already the majority of it -- so getting it wrong in
    # the run config makes two arms look comparable when they are not.
    _stride = {'dinov2': 14, 'conv': 16, 'patchify': args.patch_size}
    n_img_tokens = args.n_views * (args.image_size // _stride[blk['encoder']]) ** 2

    if blk['encoder'] == 'dinov2' and not args.no_feature_cache:
        print('  caching frozen backbone features ...', end='', flush=True)
        train_ds.precompute_features(cond, device)
        val_ds.precompute_features(cond, device)
        print(' done')
    elif args.no_feature_cache:
        print('  feature cache disabled (--no-feature-cache); encoder runs '
              'per step')

    probes = {}
    if args.probe_every:
        print('  building PSNR probes (ceiling renders are cached) ...',
              end='', flush=True)
        available = {'train': train_ds, 'val': val_ds, 'test': test_ds}
        for name in [x.strip() for x in args.probe_splits.split(',') if x.strip()]:
            pds = available[name]
            if len(pds) and args.world_gaussians:
                # keep-k on the world data, inside the SAX region (probe_world.py)
                from ..cardiac.probe_world import WorldProbe
                probes[name] = WorldProbe(
                    pds, device, n_subjects=(args.val_subjects if name == 'val' and args.val_subjects
                                             else args.probe_subjects),
                    holdout=args.probe_holdout or (f'keep{args.probe_keep}' if args.probe_keep else 'every2'),
                    rank=rank, world=world, metrics=args.probe_metrics, la_views=args.probe_la_views,
                    seed=args.seed)
            elif len(pds):
                probes[name] = VolumePSNRProbe(
                    pds, args.superres_root, args.superres_name,
                    args.seg_name, device, n_subjects=args.probe_subjects,
                    k_neigh=args.k_neigh, rank=rank, world=world,
                    image_metrics=args.image_metrics, lax=args.lax_probe,
                    psf=args.render_psf, keep=args.probe_keep)
        print(f' done ({", ".join(f"{k}={p.idx.__len__()}" for k, p in probes.items())}'
              f'{f" on rank {rank}" if world > 1 else ""})')

    # On the frg_dataset layout every subject fits in RAM and workers add nothing.
    # The LMDB dataset loads a ~5 MB NPZ per subject from a shared filesystem;
    # keeping this at num_workers=0 stalls the GPU on I/O. LMDB env is opened
    # lazily per worker (fork-safe) so multi-worker fetch is safe here.
    load_kw = dict(num_workers=(args.num_workers if (args.lmdb or args.world_gaussians) else 0),
                   persistent_workers=bool((args.lmdb or args.world_gaussians) and args.num_workers),
                   pin_memory=(device.type == 'cuda'))
    if args.random_views:
        # One slice count per batch, the same on every rank (views.py).
        sampler = SliceCountBatchSampler(len(train_ds), min(args.batch_size, len(train_ds)),
                                         args.min_views, args.n_views, rank=rank, world=world,
                                         seed=args.seed)
    else:
        sampler = (torch.utils.data.distributed.DistributedSampler(
            train_ds, num_replicas=world, rank=rank, shuffle=True)
            if world > 1 else None)

    def make_loader(on_gpu: bool = False):
        # on_gpu: subjects (partly) in VRAM, samples built on the GPU -> in this process, no pinning
        kw = dict(num_workers=0, pin_memory=False) if on_gpu else load_kw
        if args.random_views:
            return torch.utils.data.DataLoader(train_ds, batch_sampler=sampler, **kw)
        return torch.utils.data.DataLoader(
            train_ds, batch_size=min(args.batch_size, len(train_ds)),
            shuffle=(sampler is None), sampler=sampler, drop_last=False, **kw)
    loader = make_loader()

    # ------------------------------------------------------------ train --
    step = maybe_resume(args, out, denoiser, cond, opt, sched, device)
    _rc = getattr(args, '_resume_cfg', None)
    if _rc is not None:       # a resumed run keeps its sampler start (written before 2026-11-23: gaussian)
        _prev = _rc.get('prior_xyz', 'gaussian')
        if _prev != cfg.prior_xyz:
            print(f'  prior xyz: {_prev} (from the checkpoint; --prior-xyz {cfg.prior_xyz} applies to new runs only)',
                  flush=True)
        cfg.prior_xyz = _prev
        for _k in ('prior_box_h', 'prior_box_s'):
            if _rc.get(_k) is not None:
                setattr(cfg, _k, _rc[_k])
        # the pairing and the prior's width are part of what the run trains on: a resumed run keeps its own
        for _k, _old in (('noise_coupling', 'independent'), ('noise_scale_xyz', 1.0)):
            _v = _rc.get(_k, _old)
            if _v != getattr(cfg, _k):
                print(f'  {_k}: {_v} (from the checkpoint; the command line\'s {getattr(cfg, _k)} applies to new runs '
                      'only)', flush=True)
            setattr(cfg, _k, _v)
    if cfg.noise_coupling != 'independent':
        _cw = args.coupling_workers if args.coupling_workers >= 0 else min(
            args.batch_size, max(1, (len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity')
                                     else (os.cpu_count() or 2)) // 2), 8)
        set_coupling_workers(_cw)
        print(f'  noise coupling: {cfg.noise_coupling}, {_cw} assignment workers', flush=True)
    print(f'  prior xyz (training pairs and sampler start): {cfg.prior_xyz}'
          + (f' (soft box h {[round(x, 2) for x in cfg.prior_box_h]}, s {[round(x, 2) for x in cfg.prior_box_s]}, '
             f'no added noise)' if cfg.prior_xyz == 'statistics' else
             f' (prior noise sigma {cfg.noise_scale_xyz:g})'), flush=True)
    if gan_fn is not None:
        if getattr(args, '_resume_gan', None):
            gan_fn.load_state_dict(args._resume_gan)
        print(f'  gan    : PatchGAN {sum(q.numel() for q in gan_fn.D.parameters())/1e6:.2f}M, scale '
              f'{args.gan_loss_scale}, t >= {args.gan_t_min}, warm-up {args.gan_warmup} D updates '
              f'({gan_fn.n_updates} done)', flush=True)
    if is_main:
        # The hardware of this launch, one segment per (re)start in <out>/hardware.json (cardiac_eval.hardware, as
        # the baselines record it), so training times can be mapped to the baselines' A40 times.
        from cardiac_eval import hardware
        if step == 0:
            (out / hardware.FILE).unlink(missing_ok=True)
        hardware.add_segment(out, device, start_step=step, n_gpus=world)
    # One wandb run per training run, across every launch: the id is written
    # to <out>/wandb_run_id.txt by the first launch and resumed by every later
    # one (see RunLogger).
    wandb_id = None
    if args.no_wandb:
        args.wandb = 'disabled'
    wandb_on = args.wandb != 'disabled'
    from ..cardiac.logging import BASELINE, experiment
    exp = experiment(args.world_gaussians or args.lmdb, out)
    if is_main and wandb_on:
        idf = out / 'wandb_run_id.txt'
        if idf.exists():
            wandb_id = idf.read_text().strip()
        else:
            import wandb
            wandb_id = (wandb.util.generate_id() if hasattr(wandb.util, 'generate_id')
                        else __import__('secrets').token_hex(4))        # newer wandb: no util.generate_id
            idf.write_text(wandb_id + '\n')
    logger = RunLogger(run_id=wandb_id,
        enabled=wandb_on and is_main, project=args.wandb_project, mode=args.wandb, entity=args.wandb_entity,
        name=args.wandb_name or exp.split('/', 1)[1], group=args.wandb_group or exp, job_type=BASELINE, dir=out,
        tags=[BASELINE, 'train', *exp.split('/')[1:], blk['encoder'], blk['guidance'],
              *(t for t in args.wandb_tags.split(',') if t)],
        config=flatten_config(args, cfg, {
            'baseline': BASELINE, 'experiment': exp, 'run_dir': str(out),
            'n_primitives': N, 'n_channels': D,
            'n_train_subjects': len(train_ds), 'n_val_subjects': len(val_ds),
            'denoiser_params_M': round(denoiser.n_parameters() / 1e6, 2),
            'n_image_tokens': n_img_tokens,
            'n_gaussian_tokens': N // cfg.patch_size,
            'render_loss': bool(cfg.render_loss),
            'photometric_guidance': blk['use_photometric'],
            **B.describe(blk),
        }))
    # Centre travel of the training pairs (cardiac/trajectories.py): this run's prior / coupling against the paper's
    # independent N(0, I), on the targets of a few training subjects. Data only, so once per run folder.
    if is_main and args.world_gaussians and args.pairs_subjects > 0 and not (out / 'figures' / 'training_pairs.png').exists():
        try:
            from ..cardiac import trajectories as TJ
            import matplotlib.pyplot as _plt
            _ids = train_ds.ids[:args.pairs_subjects] if N <= 1024 else train_ds.ids[:min(8, args.pairs_subjects)]
            _Z = torch.stack([(torch.from_numpy(train_ds._read_params(s_)) - train_ds.mean) / train_ds.std
                              for s_ in _ids])
            _arms = {TJ.label('independent', 1.0): ('independent', 1.0)}
            _arms[TJ.label(cfg.noise_coupling, cfg.noise_scale_xyz)
                  + (', statistics prior' if cfg.prior_xyz == 'statistics' else '') + ' (this run)'] = (
                cfg.noise_coupling, cfg)
            _tr = TJ.pair_travel(_Z, train_ds.std, train_ds.length_scale_mm, _arms, draws=2 if N <= 1024 else 1)
            (out / 'figures').mkdir(parents=True, exist_ok=True)
            _fig = TJ.pairs_figure(_tr, N, f'{out.name}: training pairs, {len(_ids)} training subjects, K = {N}')
            _fig.savefig(out / 'figures' / 'training_pairs.png', dpi=130, bbox_inches='tight')
            logger.log_figure('media/training_pairs', _fig, step=step)
            _plt.close(_fig)
            _own = list(_tr)[-1]
            logger.log({'pairs/travel_median_mm': float(np.median(_tr[_own])),
                        'pairs/travel_median_mm_paper': float(np.median(_tr[list(_tr)[0]]))}, step=step, echo=True)
        except Exception as e:                         # a figure must never stop a training run
            print(f'  [warn] training-pair figure: {e!r}', flush=True)

    # Built here: after resume so it starts from the restored weights, and
    # before compile/DDP so it holds the raw modules' parameters (the wrappers
    # share those Parameter objects, so updates and swaps reach them). On every
    # rank, since every rank evaluates its share: DDP keeps the parameters
    # identical, so the shadows stay identical too.
    ema = None
    if args.ema_decay > 0:
        ema = EMA({'denoiser': denoiser, 'cond': cond}, decay=args.ema_decay)
        st = getattr(args, '_resume_ema', None)
        if st:
            ema.load_state_dict(st)
        else:
            ema.n_updates = step      # warm-up continues from a resumed step
        print(f'  ema    : decay {args.ema_decay}, '
              f'{sum(t.numel() for v in ema.shadow.values() for t in v.values())/1e6:.1f}M '
              f'shadowed, {"restored" if st else "initialised from weights"}',
              flush=True)

    def eval_weights():
        """Evaluate on the EMA weights when there are any."""
        return ema.applied() if ema is not None else contextlib.nullcontext()

    if args.compile:
        # Compiled after any resume load: torch.compile rewraps the module and
        # prefixes state_dict keys with '_orig_mod.', which would not match a
        # checkpoint written by an uncompiled run.
        if args.random_views and not args.compile_dynamic:
            allow_recompiles(args.n_views - args.min_views + 1)      # one graph per k
        denoiser = torch.compile(denoiser, dynamic=True if args.compile_dynamic else False)
        print(f'  compile: on, {"dynamic shapes" if args.compile_dynamic else "static shapes"} '
              f'(first steps include warmup' + (', and the first batch of every slice count)'
                                               if args.random_views and not args.compile_dynamic
                                               else ')'), flush=True)
    if world > 1:
        # Frozen backbone parameters carry requires_grad=False, so DDP ignores
        # them and no unused-parameter handling is needed.
        denoiser = DDP(denoiser, device_ids=[local_rank])
        cond = DDP(cond, device_ids=[local_rank])
        print(f'  rank {rank}/{world}  effective batch '
              f'{args.batch_size * world * args.grad_accum}', flush=True)
    if args.amp:
        print('  amp    : bf16 autocast', flush=True)
    hist, t0 = [], time.time()
    # Keep the peak separately from the latest. On a small dataset the run is
    # expected to pass its best point and then degrade, so `checkpoint.pt`
    # (which resume needs) and `best.pt` (which evaluation wants) are different
    # objects and both are written.
    # best.json carries the best score across resumed launches (best.pt is only replaced by a better probe)
    best = {'metric': float('-inf'), 'step': 0}
    if step > 0 and (out / 'best.json').exists() and (out / 'best.pt').exists():
        best = json.loads((out / 'best.json').read_text())
    last_t, last_step = t0, step
    epoch, micro = 0, 0
    vram_at = step + args.vram_cache_after if data_cache is not None and device.type == 'cuda' else None
    def keepalive(ka, step, frac):
        """Commit an eval/progress row (rank 0, rate-limited). A resumed wandb
        run with no history rows for a few minutes is shown as crashed, and a
        probe runs ~30 min without logging. Each committed row spends a wandb
        step, so at most log_every - 2 per evaluation: the next training row
        (step + log_every) must still land after them."""
        if (not is_main or not args.eval_keepalive_min
                or ka['n'] >= max(args.log_every - 2, 0)
                or time.time() - ka['t'] < 60 * args.eval_keepalive_min):
            return
        logger.log({'eval/progress': round(float(frac), 3)}, step=step, commit=True)
        ka['t'], ka['n'] = time.time(), ka['n'] + 1

    def evaluate(step, force=False):
        # Rows from this evaluation may land after committed keepalive rows;
        # clamp_past puts them at wandb's next free step (with eval/model_step).
        logger.clamp_past = True
        try:
            _evaluate(step, force)
        finally:
            logger.clamp_past = False

    def _evaluate(step, force=False):
        """Validation loss, PSNR probe and figures. Validation and the probe are
        sharded over all ranks and reduced onto rank 0, which logs; figures are
        rank 0 alone while the others wait on the CPU group. `force` runs all
        three regardless of the cadence -- used by --eval-at-start."""
        nonlocal best
        shard = dict(rank=rank, world=world, group=eval_pg)
        ran = False
        ka = {'t': time.time(), 'n': 0}
        if args.val_every and (force or step % args.val_every == 0 or step == args.steps):
            ran = True
            vl = validation_loss(unwrap(denoiser), unwrap(cond), val_ds, cfg, device,
                                 max_subjects=args.eval_subjects, **shard)
            tl = validation_loss(unwrap(denoiser), unwrap(cond), train_ds, cfg, device,
                                 max_subjects=args.eval_subjects, **shard)
            rec_v = {'train/l_fm_eval': tl}
            if vl is not None:                    # val subjects with a fit (none: nothing to log)
                rec_v.update({'val/l_fm': vl, 'val/gap': vl - tl})
            if ema is not None:
                with ema.applied():
                    vle = validation_loss(
                        unwrap(denoiser), unwrap(cond), val_ds, cfg, device,
                        max_subjects=args.eval_subjects, **shard)
                if vle is not None:
                    rec_v['val/l_fm_ema'] = vle
                rec_v['train/ema_decay'] = ema.current_decay()
            if is_main:
                logger.log(rec_v, step=step, echo=True)

        if probes and (force or step % args.probe_every == 0):
            ran = True
            rec = {}
            # A model trained with gradient channels must also get them (and the
            # photometric / CFG guidance it was built for) when it is sampled.
            gfn = ((lambda s: _guidance_for(s, cfg, blk, normaliser, args.pg_max_points))
                   if blk['guidance'] != 'none' else None)
            pcfg = cfg                                 # probe sampling steps (cfg itself is saved)
            if args.probe_steps:
                import copy as _copy
                pcfg = _copy.copy(cfg); pcfg.n_sampling_steps = args.probe_steps
            with eval_weights():
                for j, (name, probe) in enumerate(probes.items()):
                    mkw = {}
                    if args.world_gaussians and is_main and args.probe_media_subjects and (
                            name == 'val' or 'val' not in probes):
                        mkw = dict(media_dir=out / 'figures' / f'step{step:07d}',
                                   media_subjects=args.probe_media_subjects)
                    part = probe.scores(
                        unwrap(denoiser), unwrap(cond), pcfg, guidance_fn=gfn,
                        progress=lambda d, n, j=j: keepalive(
                            ka, step, (j + d / max(n, 1)) / len(probes)), **mkw)
                    parts = [part]
                    if world > 1:
                        parts = [None] * world
                        dist.all_gather_object(parts, part, group=eval_pg)
                    for k, v in probe.reduce(parts).items():
                        rec[f'{name}/{k}'] = v
                unc = None
                if is_main and args.uncertainty_samples > 0 and not args.world_gaussians:
                    from ..cardiac.uncertainty import sample_uncertainty
                    up = probes.get('val') or next(iter(probes.values()))
                    unc = sample_uncertainty(up, up.idx[0], unwrap(denoiser), unwrap(cond), pcfg,
                                             args.uncertainty_samples, device,
                                             progress=lambda d, n: keepalive(ka, step, 1.0),
                                             guidance_fn=gfn)
            if is_main:
                logger.log(rec, step=step, echo=True)
                try:                                  # log_probe.csv + figures/probe_curves.png (as the baselines)
                    from ..cardiac.probe_log import append as _plog_append, plot as _plog_plot
                    _plog_append(out / 'log_probe.csv', step, rec)
                    _plog_plot(out / 'log_probe.csv', out / 'figures' / 'probe_curves.png', out.name)
                except Exception as e:
                    print(f'  [warn] probe log: {e!r}', flush=True)
                lp = probes.get('val') or next(iter(probes.values()))
                if unc is not None:
                    from ..cardiac.uncertainty import uncertainty_figure
                    import matplotlib.pyplot as _plt
                    logger.log(unc[0], step=step)
                    _fig = uncertainty_figure(unc[1], f'{unc[1]["sid"]} @ step {step}: '
                                                      f'{unc[1]["n"]} samples, same conditioning')
                    logger.log_figure('media/uncertainty', _fig, step=step)
                    _plt.close(_fig)
                if getattr(lp, 'last_media', None):           # world probe: the shared montages
                    _media = {}                               # image/<sid>, image_la/<sid>, image_interp/<sid>
                    for _sid, _files in lp.last_media:
                        _media.update(logger.media(_files, _sid, f'step {step}, {lp.hold.spec}'))
                    if _media:
                        logger.log(_media, step=step)
                if args.world_gaussians and args.traj_subjects > 0 and getattr(lp, 'subjects', None):
                    # Centre paths of the sampler (cardiac/trajectories.py), EMA weights, the probe's steps and seed
                    try:
                        from ..cardiac import trajectories as TJ
                        import matplotlib.pyplot as _plt
                        _sids = list(lp.idx[:args.traj_subjects])
                        with eval_weights():
                            _X = np.stack([TJ.sample_paths(unwrap(denoiser), unwrap(cond), pcfg, lp.ds, s_,
                                                           lp.subjects[s_].kept, device, gfn, args.seed,
                                                           (train_ds.mean, train_ds.std)) for s_ in _sids])
                        _sc, _files = TJ.log_run_paths(_X, _sids, out.name, cfg.noise_coupling, cfg.noise_scale_xyz,
                                                       out / 'figures' / f'step{step:07d}', gif=not args.no_traj_gif,
                                                       n_paths=args.traj_paths, step=step,
                                                       select=args.traj_select, slab_mm=args.traj_slab_mm)
                        logger.log({f'traj/{k}': v for k, v in _sc.items()}, step=step, echo=True)
                        if logger.run is not None:
                            logger.log({f'media/{k}': (logger.video(f) if f.suffix == '.gif' else logger.image(f))
                                        for k, f in _files.items()}, step=step)
                    except Exception as e:                 # a figure must never stop a training run
                        print(f'  [warn] trajectory figures: {e!r}', flush=True)
                if args.lax_probe and getattr(lp, 'last_lax', None):
                    from ..cardiac.lax_views import lax_figure
                    import matplotlib.pyplot as _plt
                    _fig = lax_figure(lp.last_lax['panel'], f'{lp.last_lax["sid"]} @ step {step}')
                    logger.log_figure('media/lax_planes', _fig, step=step)
                    _plt.close(_fig)
                # best.pt: the held-out-slice PSNR against the real images (world probe), else the
                # sample vs the target fit (the old probe has no held-out slices)
                key = 'val/psnr_holdout' if 'val/psnr_holdout' in rec else 'val/psnr_vs_target'
                score = rec.get(key)
                if score is not None and (best.get('key') != key or score > best['metric']):
                    best = {'metric': score, 'step': step, 'key': key}
                    save_checkpoint(out / 'best.pt', denoiser, cond, cfg, step,
                                    opt, sched, ema=ema, gan=gan_fn)
                    (out / 'best.json').write_text(json.dumps(best))
                    logger.log({f'val/best_{key.split("/")[1]}': score,
                                'val/best_step': step}, step=step)

        sample_due = bool(args.sample_every) and (force or step % args.sample_every == 0)
        ran = ran or sample_due
        if is_main and sample_due:
            # Both splits: the train figure is the best case the model can
            # currently manage, so a val figure that looks poor is only
            # informative next to it -- if train looks equally poor the
            # limit is capacity or the representation, not generalisation.
            # `with`, not manual enter/exit: an exception here must not
            # leave the EMA weights swapped into the model being trained.
            with eval_weights():
                for tag, sds in (('train', train_ds), ('val', val_ds)):
                    rows = sample_and_score(unwrap(denoiser), unwrap(cond), sds,
                                            cfg, device,
                                            max_subjects=args.sample_subjects,
                                            blk=blk, normaliser=normaliser,
                                            pg_max_points=args.pg_max_points)
                    logger.log({f'{tag}/chamfer_position':
                                float(np.mean([r['chamfer_position'] for r in rows])),
                                f'{tag}/mae_overall':
                                float(np.mean([r['mae_overall'] for r in rows]))},
                               step=step)
                    log_render_figures(logger, rows, sds, args, device, tag,
                                       step=step, max_subjects=1)
                    keepalive(ka, step, 1.0)
                log_timelapse(logger, val_ds, unwrap(denoiser), unwrap(cond), cfg, args, device,
                              step=step)
        if ran and world > 1:
            dist.barrier(group=eval_pg)       # CPU wait, see eval_pg

    if args.eval_at_start:
        # Score the resumed (or fresh) model before any further update, so a
        # restart reports where it stands immediately (on all ranks, see
        # evaluate).
        evaluate(step, force=True)        # clamped: visible even behind wandb's counter
    opt.zero_grad(set_to_none=True)
    while step < args.steps:
        if sampler is not None:
            sampler.set_epoch(epoch)          # or every rank repeats one order
        epoch += 1
        # ot_* couplings: each batch's pairing is solved in the pool while the previous batch trains
        _pairs_ahead = cfg.noise_coupling != 'independent'
        for batch in (paired_ahead(loader, cfg, train_ds.std[:3], device) if _pairs_ahead else loader):
            batch, _paired = batch if _pairs_ahead else (batch, None)
            if step >= args.steps:
                break
            z1 = batch['z1'].to(device)
            sl = batch['slices'].to(device)
            geo = batch['geometry'].to(device)
            Bsz, V = sl.shape[0], sl.shape[1]

            feats = batch.get('features')
            tokens = cond(sl, geo, feats.to(device) if feats is not None else None)
            # Expand the per-slice validity mask to per-token: each slice
            # produces tokens_per_slice patch tokens (true for DINO/conv, which
            # encode slices independently). Hidden padded slices -> hidden
            # tokens. None when every slice is real in a fixed-count run; with
            # random views always passed, even when all-True, so the compiled
            # graph per slice count does not split into a with- and a
            # without-mask variant.
            token_mask = None
            if 'mask' in batch and (args.random_views or not batch['mask'].all()):
                tps = tokens.shape[1] // V
                token_mask = batch['mask'].to(device).repeat_interleave(tps, dim=1)
            if cfg.cfg_dropout > 0:                       # unconditional branch
                drop = torch.rand(Bsz, device=device) < cfg.cfg_dropout
                tokens = tokens * (~drop).view(Bsz, 1, 1).to(tokens.dtype)

            t = sample_t(Bsz, device, cfg)
            eps = (_paired.result() if _paired is not None else
                   couple_noise(z1, prior_noise(None, cfg, like=z1), cfg.noise_coupling, train_ds.std[:3]))
            z_t = interpolate(z1, eps, t)

            # Sec. 3.3: grad R_Seen is concatenated to the noisy input during
            # training as well as inference, so the model learns to read it.
            rgrad = None
            if cfg.concat_render_grad:
                rend = renderer_from_batch(batch, max_points=args.pg_max_points)
                rgrad = rend.batch_grad(z_t, normaliser=normaliser)
            with torch.autocast('cuda', torch.bfloat16, enabled=args.amp):
                zhat1 = denoiser(z_t, t, tokens, rgrad, token_mask=token_mask)
            # The loss is computed in fp32: it is a mean of squares over the
            # whole tensor, where bf16's 8-bit mantissa costs real precision.
            loss = flow_matching_loss(zhat1.float(), z_t, z1, eps, t,
                                      cfg.prediction,
                                      channel_weights(cfg, device)) / args.grad_accum
            r_parts, l_fm_only = None, float(loss.detach()) * args.grad_accum
            if cfg.render_loss:
                # x-hat_1 from the model output, rendered at real pixels: the
                # conditioning slices (R_Seen) and the held-out ones (R_Held).
                x1hat = (zhat1.float() if cfg.prediction == 'x'
                         else z_t + (1.0 - t).view(-1, 1, 1) * zhat1.float())
                phys = normaliser.denormalise(x1hat)
                want = lpips_fn is not None or gan_fn is not None
                r_seen = render_l1(phys, batch['geometry'], batch['slices'], batch['mask'],
                                   batch.get('region'), return_render=want)
                views = [(r_seen, 'slices', 'mask', 'region')]
                if 'held_slices' in batch:
                    r_held = render_l1(phys, batch['held_geometry'], batch['held_slices'],
                                       batch['held_mask'], batch.get('held_region'), return_render=want)
                    views.append((r_held, 'held_slices', 'held_mask', 'held_region'))
                if want:
                    r_seen, r_held = r_seen[0], (r_held[0] if 'held_slices' in batch else None)
                r = r_seen + (r_held if 'held_slices' in batch else 0.0)
                w_t = render_weight(t, cfg.render_weight_scale, cfg.render_weight_knee,
                                    cfg.render_weight_power)
                loss = loss + (w_t * r).mean() / args.grad_accum
                r_parts = (float(r_seen.detach().mean()),
                           float(r_held.detach().mean()) if 'held_slices' in batch else None,
                           float((w_t * r).detach().mean()))
                lp_mean, gan_pair, gan_g = None, None, None
                if gan_fn is not None:
                    # Renders of the late-t samples, real slices beside them; the discriminator is updated on
                    # them after the backward pass, the generator term enters the loss once it has warmed up.
                    gidx = (t >= cfg.gan_t_min).nonzero(as_tuple=True)[0]
                    ims = [RenderGAN.images(rv[1][gidx], batch[k][gidx.cpu()].to(device),
                                            batch[km][gidx.cpu()].to(device),
                                            batch[kr][gidx.cpu()] if kr in batch else None)
                           for rv, k, km, kr in views]
                    fake = torch.cat([a for a, _ in ims]); real = torch.cat([b for _, b in ims])
                    gan_pair = (fake, real)
                    if gan_fn.active and len(fake):
                        gl = gan_fn.g_loss(fake)
                        # scaled by the share of late samples, as the LPIPS term's batch mean
                        loss = loss + cfg.gan_loss_scale * gl * (len(gidx) / Bsz) / args.grad_accum
                        gan_g = float(gl.detach())
                if lpips_fn is not None:
                    # LPIPS only on the late-t samples; the others contribute 0 (the batch mean keeps the
                    # term's scale independent of how many samples pass the threshold).
                    idx = (t >= cfg.lpips_t_min).nonzero(as_tuple=True)[0]
                    if len(idx):
                        lp = sum(lpips_fn(rv[1][idx], batch[k][idx.cpu()].to(device),
                                          batch[km][idx.cpu()].to(device),
                                          batch[kr][idx.cpu()] if kr in batch else None)
                                 for rv, k, km, kr in views)
                        loss = loss + cfg.lpips_loss_scale * lp.sum() / Bsz / args.grad_accum
                        lp_mean = float(lp.detach().mean())

            # Under DDP, skip the allreduce on all but the last micro-batch:
            # gradients accumulate locally and are synchronised once per
            # optimiser step rather than once per micro-batch.
            last = (micro + 1) % args.grad_accum == 0
            ctx = (denoiser.no_sync() if (world > 1 and not last)
                   else contextlib.nullcontext())
            with ctx:
                loss.backward()
            if gan_fn is not None:
                # every rank, every micro-batch (the gradient all-reduce must match up across ranks)
                gan_parts = gan_fn.d_step(*(gan_pair if gan_pair is not None else
                                            (torch.zeros(0, 1, 8, 8, device=device),) * 2))
                if gan_g is not None:
                    gan_parts['train/gan_g'] = gan_g
            micro += 1
            if not last:
                continue
            # Pre-clip, so the log shows what the clip is actually absorbing.
            # max_norm=inf still returns the norm, so the log is unchanged
            # when clipping is off.
            gnorm = float(torch.nn.utils.clip_grad_norm_(
                unwrap(denoiser).parameters(),
                args.grad_clip if args.grad_clip > 0 else float('inf')))
            opt.step(); sched.step(); step += 1
            opt.zero_grad(set_to_none=True)
            if ema is not None:
                ema.update()

            if is_main and (step % args.log_every == 0 or step == 1):
                now = time.time()
                sps = (step - last_step) / max(now - last_t, 1e-9)
                last_t, last_step = now, step
                rec = {'train/l_fm': l_fm_only,
                       **({'train/r_seen': r_parts[0], 'train/render_term': r_parts[2],
                           'train/loss_total': l_fm_only + r_parts[2]} if r_parts else {}),
                       **({'train/r_held': r_parts[1]} if r_parts and r_parts[1] is not None else {}),
                       **({'train/lpips': lp_mean} if cfg.render_loss and lp_mean is not None else {}),
                       **(gan_parts if gan_fn is not None and gan_parts else {}),
                       'train/grad_norm': gnorm,
                       'train/lr': sched.get_last_lr()[0],
                       'train/t_mean': float(t.mean()),
                       'train/steps_per_sec': sps,
                       **({'train/peak_mem_gb': torch.cuda.max_memory_allocated(device) / 2**30}
                          if device.type == 'cuda' else {})}
                hist.append({'step': step, **rec})
                logger.log(rec, step=step, echo=(step % (args.log_every * 8) == 0
                                                 or step == 1))

            evaluate(step)

            if is_main and args.ckpt_every and step % args.ckpt_every == 0:
                save_checkpoint(out / 'checkpoint.pt', denoiser, cond, cfg, step,
                                opt, sched, ema=ema, gan=gan_fn)
            if is_main and args.ckpt_keep_every and step % args.ckpt_keep_every == 0:
                # every N steps, one file each: the EMA weights only (what every evaluation samples from; ~half the
                # size of weights + EMA). checkpoint.pt keeps the full state for resuming.
                (out / 'checkpoints').mkdir(exist_ok=True)
                with (ema.applied() if ema is not None else contextlib.nullcontext()):
                    save_checkpoint(out / 'checkpoints' / f'step_{step:07d}.pt', denoiser, cond, cfg, step)
            elif (is_main and args.ckpt_history and step >= args.ckpt_history_from
                    and step & (step - 1) == 0):     # powers of two: the val curve of the whole split, afterwards
                (out / 'checkpoints').mkdir(exist_ok=True)
                save_checkpoint(out / 'checkpoints' / f'step_{step:07d}.pt', denoiser, cond, cfg, step, ema=ema)

            if vram_at is not None and step >= vram_at:
                # The cache (in RAM) to VRAM as far as it fits next to the measured training peak: all of it when it
                # does, else the first subjects (the rest stays in RAM and is moved per batch).
                vram_at = None
                total = torch.cuda.get_device_properties(device).total_memory
                peak = torch.cuda.max_memory_reserved(device)
                budget = int(total - peak - max(args.vram_margin_gb * 2 ** 30, 0.08 * total))
                n_gpu, b_gpu = train_ds.promote_to_gpu(device, budget)
                print(f'  data cache: training peak {peak / 2**30:.1f} of {total / 2**30:.1f} GB VRAM; '
                      f'{n_gpu} / {len(train_ds)} subjects ({b_gpu / 2**30:.2f} GB) moved to VRAM'
                      + ('' if n_gpu == len(train_ds) else ', the rest stays in RAM'), flush=True)
                if n_gpu:
                    loader = make_loader(on_gpu=True)
                    break                             # continue with the rebuilt loader (next epoch)

    if world > 1:
        dist.barrier()
    train_seconds = round(time.time() - t0, 1)
    if not is_main:
        dist.destroy_process_group()
        return None

    # --------------------------------------------------------- evaluate --
    denoiser.eval(); cond.eval()
    report = {'config': vars(args), 'train_seconds': train_seconds,
              'history': hist, 'eval': {}}

    for name, ds in (('train', train_ds), ('val', val_ds)) if args.final_eval else ():
        rows = sample_and_score(unwrap(denoiser), unwrap(cond), ds, cfg, device,
                                max_subjects=args.sample_subjects,
                                blk=blk, normaliser=normaliser,
                                pg_max_points=args.pg_max_points)
        log_render_figures(logger, rows, ds, args, device, name)
        clean = [{k: v for k, v in r.items() if not k.startswith('_')} for r in rows]
        report['eval'][name] = clean
        logger.log_table(f'eval/{name}', clean)

        agg = {f'eval/{name}/mae_overall': float(np.mean([r['mae_overall'] for r in clean])),
               f'eval/{name}/mae_position': float(np.mean([r['mae_position'] for r in clean])),
               f'eval/{name}/chamfer_position': float(np.mean([r['chamfer_position'] for r in clean])),
               f'eval/{name}/chamfer_vs_noise': float(np.mean([r['chamfer_vs_noise'] for r in clean]))}
        logger.summary(agg)
        ch = agg[f'eval/{name}/chamfer_position']
        cn = agg[f'eval/{name}/chamfer_vs_noise']
        print(f'{name:>5}: MAE {agg[f"eval/{name}/mae_overall"]:.4f} | '
              f'chamfer(pos) {ch:.4f} vs noise baseline {cn:.4f}  '
              f'({cn/max(ch,1e-9):.2f}x better)')

    logger.summary({'train_seconds': train_seconds,
                    'steps_per_sec': round(args.steps / max(train_seconds, 1e-9), 2),
                    **({'peak_mem_gb': round(torch.cuda.max_memory_allocated(device) / 2**30, 2)}
                       if device.type == 'cuda' else {})})

    report['best'] = best
    if best['step']:
        print(f"best {best.get('key', 'val/psnr_vs_target')} {best['metric']:.3f} at step {best['step']}"
              f"  -> {out / 'best.pt'}")
    (out / 'report.json').write_text(json.dumps(report, indent=2, default=str))
    save_checkpoint(out / 'checkpoint.pt', denoiser, cond, cfg, args.steps, opt, sched,
                    ema=ema, gan=gan_fn)
    logger.finish()
    print(f'\nwrote {out}/report.json and checkpoint.pt  [{train_seconds}s]')
    return report


if __name__ == '__main__':
    main()
