"""Correctness tests for the training-recipe changes.

Each test checks a property, not merely that code runs:
  * v-prediction / x-prediction maths, including that an oracle velocity field
    integrated by `euler_sample` lands exactly on the data
  * logit-normal sampling statistics, and that the old cosine path is unchanged
  * TREAD: inert at eval, keeps registers, reaches every parameter, static
    shapes, works with key masks and with 'all' routing
  * EMA: closed-form decay, exact swap-and-restore, state round-trip, never
    shadows frozen weights
  * torch.compile: matches eager, and does not recompile step to step
  * 32 registers
"""

from __future__ import annotations

import copy
import math
import sys

import torch
import torch.nn as nn

from gaussgen.generative_prior.model.config import FRGConfig
from gaussgen.generative_prior.model.dit import FRGDenoiser
from gaussgen.generative_prior.flow.matching import (
    flow_matching_loss, interpolate, model_to_velocity, model_to_x,
    sample_t, sample_timesteps, euler_sample, timestep_bounds)
from gaussgen.generative_prior.training.ema import EMA

dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.manual_seed(0)
FAIL = []


def check(name, ok, detail=''):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f'  ({detail})' if detail else ''))
    if not ok:
        FAIL.append(name)


def small_cfg(**kw):
    c = FRGConfig(c_gaussian=12, n_gaussians=256, hidden_dim=128, n_blocks=6,
                  n_heads=4, head_dim=32, n_registers=16, image_size=128,
                  concat_render_grad=False, cfg_scale=1.0, lambda_pg=0.0)
    for k, v in kw.items():
        setattr(c, k, v)
    return c


print('== prediction maths ==')
B, N, C = 3, 256, 12
z1, eps = torch.randn(B, N, C), torch.randn(B, N, C)
t = torch.rand(B) * 0.9 + 0.05
zt = interpolate(z1, eps, t)
v_true = z1 - eps
check('v: model_to_x(v_true) recovers z1',
      torch.allclose(model_to_x(v_true, zt, t, 'v'), z1, atol=1e-5))
check('v: loss is 0 at the true velocity',
      float(flow_matching_loss(v_true, zt, z1, eps, t, 'v')) < 1e-10)
check('x: loss is 0 at the true sample (old path intact)',
      float(flow_matching_loss(z1, zt, z1, eps, t, 'x')) < 1e-8)
check('x and v agree on the velocity they imply',
      torch.allclose(model_to_velocity(z1, zt, t, 'x'),
                     model_to_velocity(v_true, zt, t, 'v'), atol=1e-4))


class Oracle(nn.Module):
    """Exact conditional flow for a single data point: v = (z1 - z_t)/(1 - t)."""
    def __init__(self, target, pred):
        super().__init__(); self.target, self.pred = target, pred
    def forward(self, z, t, tok):
        if self.pred == 'x':
            return self.target.expand_as(z)
        tt = t.view(-1, 1, 1)
        return (self.target - z) / (1 - tt)


for pred in ('x', 'v'):
    cfg = small_cfg(prediction=pred)
    tgt = torch.randn(1, N, C, device=dev)
    out = euler_sample(Oracle(tgt, pred), (2, N, C), None, cfg, dev)
    err = float((out - tgt).abs().max())
    check(f'{pred}: euler_sample on an oracle field lands on the data', err < 1e-3,
          f'max err {err:.2e}')

print('== timesteps ==')
cfg = small_cfg(timestep_schedule='logit_normal', prediction='v')
ts = sample_t(400_000, dev, cfg)
lg = torch.log(ts / (1 - ts))
check('logit-normal: logit(t) has mean ~0', abs(float(lg.mean())) < 0.01,
      f'{float(lg.mean()):+.4f}')
check('logit-normal: logit(t) has std ~1', abs(float(lg.std()) - 1) < 0.01,
      f'{float(lg.std()):.4f}')
check('v-prediction bounds use the full interval',
      timestep_bounds(cfg) == (1e-5, 1 - 1e-5))
cfg_old = small_cfg()                                   # defaults
torch.manual_seed(7); a = sample_t(1000, dev, cfg_old)
torch.manual_seed(7); b = sample_timesteps(1000, dev, 'cosine')
check('default config reproduces the old cosine sampler exactly',
      torch.equal(a, b) and float(a.max()) <= 0.99 + 1e-6)  # 0.99 in fp32 = 0.99000001

print('== TREAD ==')
cfg_t = small_cfg(tread_ratio=0.5, tread_start=1, tread_end=4)
m_t = FRGDenoiser(cfg_t).to(dev)
for blk in m_t.blocks:                # make the zero-init modulation non-trivial
    nn.init.normal_(blk.ada[1].weight, std=0.02)
# adaLN-Zero zero-inits the output projection, so an untouched model emits
# exactly 0 and sends no gradient upstream -- perturb it, or the routing and
# gradient checks below would pass or fail for the wrong reason.
nn.init.normal_(m_t.final.ada[1].weight, std=0.02)
nn.init.normal_(m_t.final.proj.weight, std=0.02)
m_0 = FRGDenoiser(small_cfg()).to(dev); m_0.load_state_dict(m_t.state_dict())
z = torch.randn(2, N, C, device=dev); tt = torch.rand(2, device=dev)
img = torch.randn(2, 64, 128, device=dev)
m_t.eval(); m_0.eval()
with torch.no_grad():
    check('TREAD is inert at eval (identical to a routing-free model)',
          torch.equal(m_t(z, tt, img), m_0(z, tt, img)))
m_t.train()
keep = m_t._tread_keep(2, N // 2, N // 2 + 16 + 64, dev)
regs = set(range(N // 2, N // 2 + 16))
check('registers are never routed',
      all(regs <= set(row.tolist()) for row in keep))
check('kept count = M - int(M * ratio), image tokens kept in gauss mode',
      keep.shape[1] == (N // 2 - int(N // 2 * 0.5)) + 16 + 64)
out = m_t(z, tt, img)
out.square().mean().backward()
nograd = [n for n, p in m_t.named_parameters() if p.requires_grad and
          (p.grad is None or p.grad.abs().sum() == 0)]
check('every parameter receives gradient under routing', not nograd,
      f'{len(nograd)} without' if nograd else '')
check('routed output differs from unrouted (routing is active)',
      not torch.allclose(out.detach(), m_0.train()(z, tt, img).detach()))
cfg_all = small_cfg(tread_ratio=0.5, tread_start=1, tread_end=4, tread_tokens='all')
m_a = FRGDenoiser(cfg_all).to(dev).train()
mask = torch.ones(2, 64, dtype=torch.bool, device=dev); mask[1, 40:] = False
o = m_a(z, tt, img, token_mask=mask)
check("'all' routing with a key-padding mask runs and is finite",
      o.shape == z.shape and bool(torch.isfinite(o).all()))
try:
    FRGDenoiser(small_cfg(tread_ratio=0.5, tread_start=4, tread_end=6))
    check('invalid route (end >= n_blocks) is rejected', False)
except ValueError:
    check('invalid route (end >= n_blocks) is rejected', True)

print('== EMA ==')
lin = nn.Linear(4, 4).to(dev); frozen = nn.Linear(4, 4).to(dev)
frozen.requires_grad_(False)
holder = nn.ModuleDict({'a': lin, 'f': frozen})
w0 = lin.weight.detach().clone()
ema = EMA({'m': holder}, decay=0.9, warmup=False)
check('EMA never shadows frozen parameters',
      all(not k.startswith('f.') for k in ema.shadow['m']))
for _ in range(5):
    with torch.no_grad(): lin.weight.add_(1.0)
    ema.update()
# shadow_k = 0.9 shadow + 0.1 (w0 + k), k = 1..5
exp = w0.clone()
for k in range(1, 6): exp = 0.9 * exp + 0.1 * (w0 + k)
check('EMA matches the closed form', torch.allclose(ema.shadow['m']['a.weight'], exp, atol=1e-5))
live = lin.weight.detach().clone()
with ema.applied():
    inside = lin.weight.detach().clone()
check('applied() loads the EMA weights', torch.allclose(inside, exp, atol=1e-5))
check('applied() restores the live weights exactly', torch.equal(lin.weight.detach(), live))
sd = ema.state_dict()
ema2 = EMA({'m': holder}, decay=0.9, warmup=False); ema2.load_state_dict(sd)
check('EMA state round-trips', torch.equal(ema2.shadow['m']['a.weight'], ema.shadow['m']['a.weight'])
      and ema2.n_updates == 5)
e3 = EMA({'m': holder}, decay=0.9999)
check('warm-up: decay starts low and approaches the cap',
      e3.current_decay() == 0.1 and
      (setattr(e3, 'n_updates', 10**6) or e3.current_decay() == 0.9999))

print('== registers ==')
check('32 registers -> parameter shape (1, 32, d)',
      FRGDenoiser(small_cfg(n_registers=32)).registers.shape == (1, 32, 128))

if dev.type == 'cuda':
    print('== torch.compile ==')
    import torch._dynamo as dyn
    dyn.reset()
    base = FRGDenoiser(small_cfg(tread_ratio=0.5, tread_start=1, tread_end=4)).to(dev)
    for blk in base.blocks: nn.init.normal_(blk.ada[1].weight, std=0.02)
    nn.init.normal_(base.final.proj.weight, std=0.02)
    comp = torch.compile(base)
    base.eval()
    with torch.no_grad():
        e, c = base(z, tt, img), comp(z, tt, img)
    check('compiled eval output matches eager', torch.allclose(e, c, atol=2e-3, rtol=2e-3),
          f'max diff {float((e - c).abs().max()):.1e}')
    base.train()
    opt = torch.optim.AdamW(base.parameters(), lr=1e-4)
    from torch._dynamo.utils import counters
    counters.clear()
    for i in range(6):
        with torch.autocast('cuda', torch.bfloat16):
            loss = comp(torch.randn_like(z), torch.rand(2, device=dev), img).float().square().mean()
        loss.backward(); opt.step(); opt.zero_grad()
        if i == 1:
            after_warm = dict(counters['stats'])
    recompiles = counters['stats'].get('unique_graphs', 0) - after_warm.get('unique_graphs', 0)
    check('compiled TREAD training does not recompile step to step', recompiles == 0,
          f'{recompiles} new graphs after warm-up')
    check('compiled TREAD training loss is finite', bool(torch.isfinite(loss)))

print(f"\n{'ALL RECIPE TESTS PASSED' if not FAIL else 'FAILED: ' + ', '.join(FAIL)}")
sys.exit(1 if FAIL else 0)
