"""
Unit tests for the 3D RoPE (ablation d, model/rope.py). Runs on CPU or GPU:

    python tests/cpu/check_rope.py            # eager checks
    python tests/cpu/check_rope.py --compile  # + torch.compile vs eager (GPU)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from gaussgen.generative_prior.model.config import FRGConfig                 # noqa: E402
from gaussgen.generative_prior.model.dit import FRGDenoiser                  # noqa: E402
from gaussgen.generative_prior.model.rope import apply_rope, rope_omega, rope_tables  # noqa: E402
from gaussgen.generative_prior.cardiac.conditioning import SliceConditioner  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--compile', action='store_true')
args = ap.parse_args()
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.manual_seed(0)
fails = []


def check(name, ok, detail=''):
    print(f'  [{"PASS" if ok else "FAIL"}] {name}' + (f'  ({detail})' if detail else ''))
    if not ok:
        fails.append(name)


def make_cfg(**kw):
    cfg = FRGConfig(c_gaussian=12, n_gaussians=128, hidden_dim=96, n_blocks=4, n_heads=2,
                    head_dim=48, n_registers=4, image_size=32,
                    concat_render_grad=False)
    cfg.prediction = 'v'
    cfg.rope, cfg.rope_dims = True, 36
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


def make_model(cfg):
    torch.manual_seed(1)
    m = FRGDenoiser(cfg).to(dev)
    if cfg.rope: m.set_position_stats(torch.tensor([0.1, -0.2, 0.05, *[0.0] * 9]),
                         torch.tensor([0.5, 0.6, 0.4, *[1.0] * 9]))
    # The output layer is zero-initialised; randomise it so outputs differ.
    for p in m.parameters():
        if p.dim() > 1 and p.abs().sum() == 0:
            torch.nn.init.normal_(p, std=0.02)
    for blk in m.blocks:              # AdaLN gates start at zero -> blocks are
        torch.nn.init.normal_(blk.ada[1].weight, std=0.02)  # identities; wake them
        torch.nn.init.normal_(blk.ada[1].bias, std=0.1)
    torch.nn.init.normal_(m.final.ada[1].weight, std=0.02)
    return m


B, N, L_img, d = 2, 2 ** 7, 24, 96
cfg = make_cfg()
z = torch.randn(B, N, 12, device=dev)
img = torch.randn(B, L_img, d, device=dev)
img_pos = torch.rand(B, L_img, 3, device=dev) * 2 - 1
tok = torch.cat([img, img_pos], -1)

print('rope primitives')
om = rope_omega(36, 5.0, 300.0, dev)
check('wavelengths span 5..300 mm', abs(2 * torch.pi / om[0] - 5) < 1e-3
      and abs(2 * torch.pi / om[-1] - 300) < 1e-2, f'{(2*torch.pi/om).tolist()}')
q = torch.randn(B, 2, 10, 48, device=dev)
k = torch.randn(B, 2, 10, 48, device=dev)
pos = torch.randn(B, 10, 3, device=dev) * 50
one = torch.ones(B, device=dev)
def scores(p):
    c, s = rope_tables(p, one, om)
    return apply_rope(q, c, s) @ apply_rope(k, c, s).transpose(-1, -2)
shift = torch.tensor([13.0, -7.5, 40.0], device=dev)
check('scores depend only on relative position (translation)',
      torch.allclose(scores(pos), scores(pos + shift), atol=1e-3),
      f'max diff {(scores(pos) - scores(pos + shift)).abs().max():.2e}')
check('scores change when positions change non-uniformly',
      not torch.allclose(scores(pos), scores(pos * 1.3), atol=1e-2))
c, s = rope_tables(pos, one, om)
qr = apply_rope(q, c, s)
check('rotation preserves the norm', torch.allclose(qr.norm(dim=-1), q.norm(dim=-1), atol=1e-4))
check('channels beyond rope_dims pass through', torch.equal(qr[..., 36:], q[..., 36:]))

print('denoiser')
m = make_model(cfg).eval()
cfg0 = make_cfg(rope=False)
m0 = make_model(cfg0).eval()
m0.load_state_dict({k: v for k, v in m.state_dict().items()
                    if not k.startswith(('rope_omega', 'pos_'))})
with torch.no_grad():
    t0 = torch.zeros(B, device=dev)
    check('inert at t = 0 (equals the rope-free model)',
          torch.allclose(m(z, t0, tok), m0(z, t0, img), atol=1e-5))
    t1 = torch.full((B,), 0.9, device=dev)
    diff = (m(z, t1, tok) - m0(z, t1, img)).abs().max().item()
    check('active at t > 0', diff > 1e-4, f'max diff {diff:.2e}')

    rope = m._rope(z, t1, img_pos, N // cfg.patch_size, B)
    R0, R1 = N // cfg.patch_size, N // cfg.patch_size + cfg.n_registers
    check('registers unrotated (cos = 1, sin = 0)',
          torch.equal(rope[0][:, :, R0:R1], torch.ones_like(rope[0][:, :, R0:R1]))
          and torch.equal(rope[1][:, :, R0:R1], torch.zeros_like(rope[1][:, :, R0:R1])))
    # A Gaussian token's position is the mean of its Gaussians' denormalised means
    # (patch_size = 1: the Gaussian's own position).
    gm = (z[0, :cfg.patch_size, :3] * m.pos_std + m.pos_mean).mean(0) * cfg.rope_length_scale_mm
    c_ref, _ = rope_tables(gm[None, None], t1[:1], m.rope_omega)
    check('Gaussian token at the mean of its Gaussians (cardiac -> mm)',
          torch.allclose(rope[0][0, 0, 0], c_ref[0, 0, 0], atol=1e-5))

    # Translating the WHOLE scene (Gaussians + image tokens) only changes the
    # output through the registers, whose position is fixed at 0. With no
    # image tokens and the registers far less influential, test the exact
    # property on the attention scores instead (above); here check that a
    # translation is not ignored outright either.
    zs = z.clone(); zs[..., :3] += (shift[:3] / 60.0 / m.pos_std)
    out_s = m(zs, t1, torch.cat([img, img_pos + shift / 60.0], -1))
    check('model runs on translated scene', torch.isfinite(out_s).all())

    check('unconditional branch (image_tokens=None) works',
          torch.isfinite(m(z, t1, None)).all())
    mask = torch.ones(B, L_img, dtype=torch.bool, device=dev); mask[:, -8:] = False
    check('key-padding mask still works', torch.isfinite(m(z, t1, tok, token_mask=mask)).all())

print('TREAD')
# ratio so small that no token is actually routed: keep = every routable token
# in a random order. Attention is permutation-equivariant, so the output must
# equal the unrouted one -- but only if the rope tables were permuted with the
# tokens. (The routed blocks' output is scattered back to the original order.)
cfg_t = make_cfg(tread_ratio=1e-4, tread_start=1, tread_end=2, tread_fp32_after=False)
mt = make_model(cfg_t)
mt.load_state_dict(m.state_dict())
mt.train()
with torch.no_grad():
    torch.manual_seed(5)
    out_t = mt(z, t1, tok)
    mt.eval()
    out_e = mt(z, t1, tok)
check('positions travel with routed tokens', torch.allclose(out_t, out_e, atol=1e-4),
      f'max diff {(out_t - out_e).abs().max():.2e}')
cfg_t2 = make_cfg(tread_ratio=0.5, tread_start=1, tread_end=2)
mt2 = make_model(cfg_t2); mt2.load_state_dict(m.state_dict()); mt2.train()
out = mt2(z, t1, tok)
out.square().mean().backward()
check('TREAD 0.5 + rope: forward/backward finite',
      torch.isfinite(out).all() and all(torch.isfinite(p.grad).all()
                                        for p in mt2.parameters() if p.grad is not None))

print('gradients')
m.train(); m.zero_grad()
m(z, t1, tok).square().mean().backward()
check('gradients reach every trainable parameter',
      all(p.grad is not None and torch.isfinite(p.grad).all()
          for p in m.parameters() if p.requires_grad))
check('position buffers are not trainable', not m.pos_mean.requires_grad)
check('buffers are saved with the weights',
      {'rope_omega', 'pos_mean', 'pos_std'} <= set(m.state_dict()))

print('conditioner')
cfg_c = make_cfg(hidden_dim=96)
cond = SliceConditioner(cfg_c, encoder='patchify', coord_dim=7, patch_size=8,
                        patch_dim=64).to(dev)
V, H = 3, 32
sl = torch.rand(1, V, 1, H, H, device=dev)
geo = torch.randn(1, V, 7, H, H, device=dev)
out = cond(sl, geo)
h = H // 8
ref = geo[0, :, :3].reshape(V, 3, h, 8, h, 8).mean((3, 5))       # (V, 3, h, h)
ref = ref.flatten(2).transpose(1, 2).reshape(V * h * h, 3)
check('appends 3 position channels', out.shape == (1, V * h * h, 96 + 3))
check('appended position = mean of the patch pixels',
      torch.allclose(out[0, :, -3:], ref, atol=1e-5))
cfg_n = make_cfg(rope=False)
cond_n = SliceConditioner(cfg_n, encoder='patchify', coord_dim=7, patch_size=8, patch_dim=64).to(dev)
check('rope off: token width unchanged', cond_n(sl, geo).shape == (1, V * h * h, 96))

if args.compile:
    print('torch.compile')
    m.eval()
    mc = torch.compile(m)
    with torch.no_grad():
        a, b = m(z, t1, tok), mc(z, t1, tok)
    check('compiled == eager', torch.allclose(a, b, atol=1e-4), f'{(a - b).abs().max():.2e}')

print(f'\n{"ALL PASSED" if not fails else f"{len(fails)} FAILED: {fails}"}')
sys.exit(1 if fails else 0)
