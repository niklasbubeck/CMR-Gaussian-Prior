"""The DMCVR model: a diffusion autoencoder (BeatGANs U-Net) whose denoiser is conditioned on a global style code of
the slice (its own encoder) and on the bottleneck features of a frozen MedFormer segmentation network.

The class reproduces `src.models.models.DMCVR` of the CaLID repository without its training framework, so that the
trained checkpoint loads with unchanged parameter names (`segmodel.*`, `bg_autoenc.*`). Images are 3-channel (the slice
repeated), 128 x 128, in [-1, 1].
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import yaml

from .beatgans.dmcvr_unet_autoenc import DMCVRAutoencModel
from .medformer import MedFormer

CKPT = Path('/path/to/dmcvr/ckpt.pt')
MEAN_SAX_LV_VALUE = 222.7909                                # raw UK Biobank intensity of the LV blood pool (training data)


class Config(dict):
    """A dict with attribute access (the networks read their configuration as `conf.name`, as from OmegaConf)."""
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


class DMCVR(nn.Module):

    def __init__(self, medformer_cfg: dict, unet_cfg: dict, encoder_cfg: dict):
        super().__init__()
        self.segmodel = MedFormer(**medformer_cfg)
        self.bg_autoenc = DMCVRAutoencModel(Config(unet_cfg), Config(encoder_cfg))
        for p in self.segmodel.parameters():
            p.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        self.segmodel.eval()                                # the segmentation network stays frozen
        return self

    @torch.no_grad()
    def condition(self, x: torch.Tensor) -> dict:
        """The two codes of slices x (B, 3, H, W) in [-1, 1]: `style` (B, 512) and `seg_style` (segmentation features)."""
        return dict(seg_style=self.segmodel.encode(x), style=self.bg_autoenc.encode(x))

    def forward(self, x, t, cond: dict, **kw):
        """The predicted noise of x at diffusion steps t (original numbering 0 ... 999)."""
        return self.bg_autoenc.forward(None, x, t, None, cond['style'], None, None, None, cond['seg_style'], **kw)


def lv_normalise(img, lv_mean: float | None = None):
    """Intensities as in training: scaled so that the LV blood pool is 0.5, clipped to [0, 1], mapped to [-1, 1].
    `lv_mean`: the mean LV blood-pool intensity of `img` in its own units (default: raw UK Biobank intensities)."""
    lv = MEAN_SAX_LV_VALUE if lv_mean is None else float(lv_mean)
    return (img / (lv / 0.5)).clamp(0, 1) * 2 - 1


def load_dmcvr(ckpt: str | Path = CKPT, device='cuda', ema: bool = True) -> DMCVR:
    """The trained model. The network configuration is read from model_config.yaml of the training run (two folders
    above the checkpoint); the EMA weights are used as in the repository's evaluation."""
    ckpt = Path(ckpt)
    cfg = yaml.safe_load(open(ckpt.parent.parent / 'model_config.yaml'))['model']['params']
    model = DMCVR(cfg['medformer_cfg'], cfg['unet_cfg'], cfg['encoder_cfg'])
    state = torch.load(ckpt, map_location='cpu', mmap=True, weights_only=False)
    if ema and 'ema_model' in state:
        sd = {k[len('ema_model.'):]: v for k, v in state['ema_model'].items() if k.startswith('ema_model.')}
    else:
        sd = state['model']
    sd = {k[len('module.'):] if k.startswith('module.') else k: v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    model.info = dict(ckpt=str(ckpt), epoch=state.get('epoch'), steps=state.get('steps'), ema=bool(ema and 'ema_model' in state))
    return model.to(device).eval()
