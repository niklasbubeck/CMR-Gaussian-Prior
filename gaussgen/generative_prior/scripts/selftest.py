"""
Self-checks for the FRG implementation. Run:  python -m gaussgen.generative_prior.tests

These verify the structural claims the paper makes, not reconstruction quality:
shapes, patchification, the flow-matching
identities, and classifier-free guidance wiring.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from .. import (C_GAUSSIAN, FRGConfig, FRGDenoiser, ImageConditioner,
               ParameterNormaliser, patchify, plucker_rays, unpatchify)
from ..flow.matching import (euler_sample, flow_matching_loss, interpolate,
                             render_weight, sample_timesteps, velocity_from_x)
from ..model.layers import DiTBlock

OK, FAIL = '  ok  ', ' FAIL '
results = []


def check(name, cond, detail=''):
    results.append(cond)
    print(f'[{OK if cond else FAIL}] {name}' + (f'   {detail}' if detail else ''))


def main():
    torch.manual_seed(0)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'

    # ---------------------------------------------------------- config ----
    cfg = FRGConfig(n_gaussians=256, n_blocks=4, n_input_views=2, image_size=112)
    check('C = 14 = 3+3+4+1+3 (Sec. 3.1)', C_GAUSSIAN == 14)
    check('image token dim = 768+32+3+6 = 809 (Sec. 3.4)',
          cfg.image_token_dim == 809, f'got {cfg.image_token_dim}')
    check('hidden 1024 = 16 heads x 64 (Sec. 3.4)',
          FRGConfig().n_heads * FRGConfig().head_dim == FRGConfig().hidden_dim)

    # --------------------------------------------------- patchification ----
    N = cfg.n_gaussians
    x = torch.randn(2, N, C_GAUSSIAN)
    check('patchify N x C -> N/2 x 2C (Sec. 3.2)',
          patchify(x, 2).shape == (2, N // 2, 2 * C_GAUSSIAN))
    check('unpatchify inverts patchify',
          torch.equal(unpatchify(patchify(x, 2), 2), x))

    # ---------------------------------------------------------- flow ------
    B = 4
    z1 = torch.randn(B, 64, C_GAUSSIAN)
    eps = torch.randn_like(z1)
    t = torch.rand(B).clamp(0.05, 0.95)
    z_t = interpolate(z1, eps, t)
    check('z_t = (1-t)eps + t z1  at t->1 gives z1',
          torch.allclose(interpolate(z1, eps, torch.ones(B) - 1e-6), z1, atol=1e-4))
    check('z_t at t->0 gives noise',
          torch.allclose(interpolate(z1, eps, torch.zeros(B) + 1e-6), eps, atol=1e-4))

    # with a perfect x-prediction the derived velocity must equal z1 - eps
    v = velocity_from_x(z1, z_t, t)
    check('v_t = (zhat1 - z_t)/(1-t) equals z1 - eps for a perfect prediction',
          torch.allclose(v, z1 - eps, atol=1e-4),
          f'max err {(v - (z1 - eps)).abs().max():.2e}')
    check('L_FM is zero for a perfect prediction',
          flow_matching_loss(z1, z_t, z1, eps, t).item() < 1e-8)

    # w(t) = 50 (min(1, t/0.9))^5
    w = render_weight(torch.tensor([0.0, 0.45, 0.9, 1.0]))
    check('w(t) = 50 (min(1,t/0.9))^5 (Sec. 3.3)',
          math.isclose(w[0].item(), 0.0, abs_tol=1e-8)
          and math.isclose(w[2].item(), 50.0, rel_tol=1e-5)
          and math.isclose(w[3].item(), 50.0, rel_tol=1e-5)
          and math.isclose(w[1].item(), 50 * 0.5 ** 5, rel_tol=1e-5),
          f'{[round(v, 3) for v in w.tolist()]}')

    ts = sample_timesteps(20000, 'cpu', 'cosine')
    check('cosine timestep sampler respects (t_min, t_max)',
          bool((ts >= 1e-3).all() and (ts <= 0.99).all()), f'mean {ts.mean():.3f}')

    # L_FM = ||zhat1 - z1||^2 / (1-t)^2 exactly -- the identity that explains
    # why t must be capped away from 1.
    zh = torch.randn_like(z1)
    ok_ident = True
    for tv in (0.5, 0.9, 0.99):
        tv_ = torch.full((B,), tv)
        lhs = flow_matching_loss(zh, interpolate(z1, eps, tv_), z1, eps, tv_)
        rhs = ((zh - z1) ** 2).mean() / (1 - tv) ** 2
        ok_ident &= bool(torch.allclose(lhs, rhs, rtol=1e-4))
    check('L_FM == ||zhat1-z1||^2 / (1-t)^2 (algebraic identity)', ok_ident)

    # -------------------------------------------------------- plucker ----
    K = torch.eye(3).expand(1, 2, 3, 3).clone()
    K[..., 0, 0] = K[..., 1, 1] = 50.0
    K[..., 0, 2] = K[..., 1, 2] = 16.0
    c2w = torch.eye(4).expand(1, 2, 4, 4).clone()
    c2w[:, 1, :3, 3] = torch.tensor([0.5, 0.0, -2.0])
    pl = plucker_rays(K, c2w, 32, 32)
    check('Plucker map is (B,V,6,H,W)', pl.shape == (1, 2, 6, 32, 32))
    d, m = pl[:, :, :3], pl[:, :, 3:]
    check('Plucker direction is unit norm',
          torch.allclose(d.norm(dim=2), torch.ones_like(d.norm(dim=2)), atol=1e-5))
    check('Plucker moment is orthogonal to direction',
          (d * m).sum(2).abs().max().item() < 1e-4)
    # the moment is independent of which point on the ray is chosen -- the
    # property that makes Plucker a canonical line encoding
    o = c2w[0, 0, :3, 3]
    d0 = d[0, 0, :, 5, 7]
    m_a = torch.cross(o, d0, dim=0)
    m_b = torch.cross(o + 3.7 * d0, d0, dim=0)
    check('Plucker moment is origin-invariant along the ray',
          torch.allclose(m_a, m_b, atol=1e-5))

    # ----------------------------------------------------- denoiser ------
    small = FRGConfig(n_gaussians=64, n_blocks=2, hidden_dim=128, n_heads=4,
                      head_dim=32, n_registers=4)
    model = FRGDenoiser(small).to(dev)
    Ng = small.n_gaussians
    zt = torch.randn(2, Ng, C_GAUSSIAN, device=dev)
    tt = torch.rand(2, device=dev)
    img = torch.randn(2, 37, small.hidden_dim, device=dev)
    out = model(zt, tt, img)
    check('denoiser output shape == input shape (x-prediction)',
          out.shape == zt.shape, f'{tuple(out.shape)}')
    check('denoiser runs unconditionally (CFG branch)',
          model(zt, tt, None).shape == zt.shape)
    check('output is exactly zero at init (zero-init final layer, as in DiT)',
          float(out.detach().abs().max()) == 0.0)

    # With a zero-init final projection, step 0 updates only that layer -- the
    # standard DiT warm start. Gradient must reach it, and reach earlier layers
    # once it is non-zero.
    target = torch.randn_like(zt)
    gf = torch.autograd.grad(((model(zt, tt, img) - target) ** 2).mean(),
                             model.final.proj.weight)[0]
    check('gradient reaches the final projection at init',
          gf.abs().sum().item() > 0, f'|grad| = {gf.abs().sum().item():.3e}')

    # Break the zero-init so the equivariance check is not comparing zeros.
    with torch.no_grad():
        for m_ in (model.final.proj, model.final.ada[1]):
            m_.weight.normal_(0, 0.02); m_.bias.normal_(0, 0.02)
        for blk in model.blocks:
            blk.ada[1].weight.normal_(0, 0.02); blk.ada[1].bias.normal_(0, 0.02)
        out2 = model(zt, tt, img)
    check('output is non-trivial once the final layer is perturbed',
          float(out2.abs().max()) > 1e-3, f'max|out| = {float(out2.abs().max()):.3f}')
    gi = torch.autograd.grad(((model(zt, tt, img) - target) ** 2).mean(),
                             model.gauss_in.weight)[0]
    check('gradient then reaches the input projection',
          gi.abs().sum().item() > 0, f'|grad| = {gi.abs().sum().item():.3e}')

    # order-equivariance: the DiT has no positional encoding on Gaussian tokens,
    # so permuting *patches* must permute the output identically
    with torch.no_grad():
        perm = torch.randperm(Ng // 2, device=dev)
        a = unpatchify(patchify(model(zt, tt, img), 2)[:, perm], 2)
        b = model(unpatchify(patchify(zt, 2)[:, perm], 2), tt, img)
    check('DiT is permutation-equivariant over Gaussian tokens (Sec. 3.2)',
          torch.allclose(a, b, atol=1e-4) and float(a.abs().max()) > 1e-3,
          f'max err {(a-b).abs().max():.2e} on non-zero output')

    # ------------------------------------------------------- sampler -----
    z = euler_sample(model, (2, Ng, C_GAUSSIAN), img, small, dev)
    check('Euler sampler returns the right shape', z.shape == (2, Ng, C_GAUSSIAN))
    check('Euler sampler output is finite', bool(torch.isfinite(z).all()))

    # ---------------------------------------------------- normaliser -----
    data = torch.randn(6, 128, C_GAUSSIAN) * torch.linspace(0.01, 5, C_GAUSSIAN)
    nz = ParameterNormaliser.from_dataset(data)
    zn = nz.normalise(data)
    check('per-parameter normalisation gives ~unit std (Sec. 3.1)',
          bool((zn.reshape(-1, C_GAUSSIAN).std(0) - 1).abs().max() < 0.05))
    check('normalisation round-trips',
          torch.allclose(nz.denormalise(zn), data, atol=1e-4))

    # ------------------------------------------ end-to-end learnability ---
    # Overfit a single target set: if L_FM does not fall, something upstream of
    # the loss is disconnected.
    learn = FRGDenoiser(FRGConfig(n_gaussians=32, n_blocks=2, hidden_dim=128,
                                  n_heads=4, head_dim=32, n_registers=4,
                                  concat_render_grad=False)).to(dev)
    Nl = 32
    z1_fix = torch.randn(1, Nl, C_GAUSSIAN, device=dev)
    cond = torch.randn(1, 8, 128, device=dev)
    opt = torch.optim.AdamW(learn.parameters(), lr=1e-3)
    torch.manual_seed(0)
    losses = []
    for i in range(300):
        tt_ = sample_timesteps(8, dev, 'cosine')
        z1b = z1_fix.expand(8, -1, -1)
        e = torch.randn_like(z1b)
        zt_ = interpolate(z1b, e, tt_)
        pred = learn(zt_, tt_, cond.expand(8, -1, -1))
        loss = flow_matching_loss(pred, zt_, z1b, e, tt_)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(learn.parameters(), 1.0)   # as in FRGTrainer
        opt.step()
        losses.append(float(loss.detach()))
    check('L_FM decreases when overfitting one target (end-to-end)',
          np.mean(losses[-20:]) < 0.5 * np.mean(losses[:20]),
          f'{np.mean(losses[:20]):.3f} -> {np.mean(losses[-20:]):.3f}')

    # ------------------------------------------------------ full model ---
    full = FRGConfig()
    big = FRGDenoiser(full)
    check('full-size denoiser builds (18 blocks, d=1024)',
          len(big.blocks) == 18 and big.cfg.hidden_dim == 1024,
          f'{big.n_parameters()/1e6:.1f}M trainable params')

    print(f'\n{sum(results)}/{len(results)} checks passed')
    return all(results)


if __name__ == '__main__':
    raise SystemExit(0 if main() else 1)
