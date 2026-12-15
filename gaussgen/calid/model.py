"""
Loading the trained CaLID densification model from the MedCLDM checkout.

CaLID lives in a separate repository with its own dependency stack, so nothing
here reimplements it -- this module puts that checkout on `sys.path` and builds
the objects `Calid.upsample` needs: the model, a `SpacedSampler` over the
training beta schedule, and the spherical-linear latent interpolator.

Two paths in the shipped config are stale and are overridden here:

* `model.params.ckpt_path` points at `outputs/calid/2d_calid/...`, which does
  not exist. The trained weights are under the repository's former name,
  `outputs/medcldm/2d_medcldm/train/models/ckpt.2.pt`. Confirmed by structure:
  the checkpoint carries `unet` / `vae` / `clip` / `controlnet` submodules and
  `controlnet.input_hint_block.0.weight` of shape (16, 6, 3, 3), matching
  `hint_channels: 6`.
* The MedFormer segmentation checkpoint is listed under a `Calid/` directory
  that is likewise absent; it resolves under `CaLID_saved/`.

`mode` is left at its default `"original"`, which is what the trained weights
correspond to: conditioning concatenates the raw neighbour slices
(`c_img = cat([prev, next])`). The `"VAE"` variants in `configs/calid/` have
`ckpt_path: null` and were never trained.
"""

from __future__ import annotations

import contextlib
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf
from gaussgen import paths

MEDCLDM_ROOT = paths.CALID_ROOT / 'MedCLDM'
CONFIG_PATH = MEDCLDM_ROOT / 'configs/calid/2d_calid_w.yaml'
CALID_CKPT = paths.CALID_ROOT / 'checkpoints' / 'calid_2d.pt'
SEG_CKPT = paths.CALID_ROOT / 'checkpoints' / 'medformer_seg.pt'

# --- spatio-temporal variant -------------------------------------------------
# Same `Calid` class with `dims: 3`, trained on [T, H, W] volumes: the two
# interpolation endpoints are adjacent *spatial* slices, each carried as a whole
# cine, so one pass emits every frame at the intermediate slice position.
CONFIG_PATH_3D = MEDCLDM_ROOT / 'configs/calid/3d_calid_s.yaml'
CALID_CKPT_3D = MEDCLDM_ROOT / ('outputs/medcldm/3d_medcldm_s/train/models/'
                                'ckpt.3.pt')

# The VAE downsamples by 4 (num_channels has 3 entries) and the UNet by 8
# (channel_mult has 4), so the frame count fed to the 3D model must be a
# multiple of 32. 25 -- the number we actually want -- is not reachable; 32 is
# the smallest admissible value above it.
CALID_T_3D = 32


# MedCLDM's package is also called `src`, and so is this one. Its modules are
# parked here on the way out so the imported classes keep their module globals
# and are never garbage collected.
_PARKED: dict = {}


@contextlib.contextmanager
def _medcldm_namespace(root: Path):
    """Make `src` resolve to MedCLDM's package for the duration of the block.

    Aliasing MedCLDM's package under another name does not work: while nearly
    all of its imports are relative, `src/models/models.py` does
    `from src.utils import *`, which hard-codes the top-level name. So `src`
    genuinely has to point at MedCLDM while its modules load, and be handed back
    to GaussGen afterwards.

    Everything the model needs -- import *and* construction -- must happen
    inside the block.
    """
    root = Path(root)
    if not (root / 'src' / 'models' / 'models.py').exists():
        raise FileNotFoundError(
            f'MedCLDM checkout not found at {root}. Pass --medcldm-root.')

    ours = {k: v for k, v in list(sys.modules.items())
            if k == 'src' or k.startswith('src.')}
    saved_path = list(sys.path)
    for k in ours:
        sys.modules.pop(k, None)
    sys.modules.update(_PARKED)                 # reuse on a second call
    sys.path.insert(0, str(root))
    try:
        yield
    finally:
        for k in [k for k in sys.modules if k == 'src' or k.startswith('src.')]:
            _PARKED[k] = sys.modules.pop(k)
        sys.modules.update(ours)
        sys.path[:] = saved_path


def load_calid(config_path: Path = CONFIG_PATH, ckpt_path: Path = CALID_CKPT,
               medcldm_root: Path = MEDCLDM_ROOT, device: str = 'cuda',
               medaekl_path: Path | None = None, ema: bool = False):
    """Build the CaLID model, its sampler and its interpolator.

    Returns:
        model:        `Calid`, in eval mode on `device`.
        sampler:      `SpacedSampler` over the training beta schedule.
        interpolator: `SphericalLinearInterpolator`.
        cfg:          the resolved model params, for provenance.
    """
    conf = OmegaConf.load(config_path)
    # Left as a DictConfig, not converted: `Calid.__init__` reaches into the
    # sub-configs by attribute (`unet_cfg.dims`), which a plain dict does not
    # support.
    params = conf.model.params
    beta = _sampler_cfg(conf)

    ckpt_path = Path(ckpt_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f'CaLID checkpoint not found: {ckpt_path}')
    params.ckpt_path = str(ckpt_path)             # the shipped path is stale

    if medaekl_path is not None:                  # the config's path is relative to the training machine
        params.medaekl_path = str(medaekl_path)
    medaekl = Path(params['medaekl_path'])
    if not medaekl.exists():
        raise FileNotFoundError(f'MedAEKL VAE checkpoint not found: {medaekl}')

    with _medcldm_namespace(medcldm_root), _trusted_torch_load():
        from src.diffusions.gaussian_diffusion import make_beta_schedule
        from src.interpolators.general import SphericalLinearInterpolator
        from src.models.models import Calid
        from src.samplers.spaced_sampler import SpacedSampler

        model = Calid(**params)
        if ema:
            # `Calid.init_from_ckpt` loads the raw weights; the repository evaluates the EMA model
            # (interface: `ema_model.ema_model`), stored next to them under the prefix `ema_model.`.
            state = torch.load(ckpt_path, map_location='cpu', mmap=True)['ema_model']
            model.load_state_dict({k[len('ema_model.'):]: v for k, v in state.items()
                                   if k.startswith('ema_model.')}, strict=True)
        model = model.to(device).eval()
        sampler = SpacedSampler(make_beta_schedule(**beta)).to(device)
        interpolator = SphericalLinearInterpolator().to(device)
    return model, sampler, interpolator, params


@contextlib.contextmanager
def _trusted_torch_load():
    """Restore `torch.load(weights_only=False)` for the duration of the block.

    MedCLDM's `init_from_ckpt` calls `torch.load` without the argument, and
    PyTorch >= 2.6 defaults it to True. The 3D checkpoint stores numpy scalars
    in its metadata, which that loader refuses.

    The narrower fix -- `torch.serialization.add_safe_globals` -- does not work
    here. Under numpy 2 the symbol registers as `numpy._core.multiarray.scalar`
    while the file, pickled under numpy 1, names it `numpy.core.multiarray
    .scalar`; the strings never match and the allow-list is ignored. Hence the
    override, kept to the smallest possible scope: these checkpoints are our own
    training output, so the trust assumption is explicit rather than global.
    """
    orig = torch.load

    def _load(*a, **kw):
        kw.setdefault('weights_only', False)
        return orig(*a, **kw)

    torch.load = _load
    try:
        yield
    finally:
        torch.load = orig


def _sampler_cfg(conf):
    """The beta schedule, wherever this config happens to keep it.

    `2d_calid_w.yaml` defines `sampler_cfg` at the top level as a YAML anchor.
    `3d_calid_s.yaml` has no top-level copy -- the same six values appear only
    inside each entry of `evaluation_cfg` / `test_cfg`. They are identical
    across every occurrence, so the first one found is taken.
    """
    if 'sampler_cfg' in conf:
        return OmegaConf.to_container(conf.sampler_cfg, resolve=True)
    for group in ('evaluation_cfg', 'test_cfg'):
        for entry in conf.get(group) or []:
            sc = (entry.get('params') or {}).get('sampler_cfg')
            if sc is not None:
                return OmegaConf.to_container(sc, resolve=True)
    raise KeyError('no sampler_cfg found at top level or under '
                   'evaluation_cfg/test_cfg')


def load_calid_3d(config_path: Path = CONFIG_PATH_3D,
                  ckpt_path: Path = CALID_CKPT_3D,
                  medcldm_root: Path = MEDCLDM_ROOT, device: str = 'cuda'):
    """The spatio-temporal CaLID: one pass per gap emits all frames.

    Identical construction to `load_calid`; the differences are entirely in the
    config it reads. Two of them matter:

    * the beta schedule is nested rather than top level (see `_sampler_cfg`);
    * `model.params` carries no `ckpt_path` at all, where the 2D config carries
      a stale one. Either way it is set here.
    """
    return load_calid(config_path=config_path, ckpt_path=ckpt_path,
                      medcldm_root=medcldm_root, device=device)


def load_segmenter(ckpt_path: Path = SEG_CKPT, medcldm_root: Path = MEDCLDM_ROOT,
                   device: str = 'cuda'):
    """MedFormer 2D segmenter, applied slice-by-slice to the densified stack.

    `gaussian_splatting/data/loading.py` requires
    `superresolution_segmentation.nii` alongside the volume -- it fits the
    cardiac frame and weights initialisation from it -- so densification is not
    complete without this.
    """
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f'MedFormer checkpoint not found: {ckpt_path}')

    # Same weights_only issue as the CaLID checkpoints: MedFormer's
    # `init_from_ckpt` calls torch.load without the argument.
    with _medcldm_namespace(medcldm_root), _trusted_torch_load():
        from src.models.segmentation.dim2.medformer import MedFormer
        seg = MedFormer(in_chan=3, num_classes=4, ckpt_path=str(ckpt_path))
        seg = seg.to(device).eval()
    return seg


@torch.no_grad()
def free(*modules):
    for m in modules:
        if m is not None:
            m.cpu()
    torch.cuda.empty_cache()
