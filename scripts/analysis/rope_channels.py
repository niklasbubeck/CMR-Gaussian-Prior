"""What the rotated and the unrotated attention channels do. In every head, 3D RoPE rotates the first cfg.rope_dims
(48) of the 64 query / key channels by the tokens' positions; the other 16 pass through unrotated. The attention logit
is a sum over the channels, so it splits exactly into s = s_rot + s_plain. Per layer, for the attention among the
Gaussian tokens of --subjects validation subjects at --t (1: the subject's own Gaussians, as paper_attention.py):

    std_*    spread of the logits over the keys (per query; mean over queries and heads): how strongly each part
             can shape the attention; corr: the correlation of the two parts over the keys
    dist_*   mean attention distance (mm) of softmax(s), softmax(s_rot), softmax(s_plain); dist_uniform
    same_*   share of that attention on the query's own tissue class; same_chance
    neff_*   effective number of attended Gaussians, exp(entropy)
    mass_*_gauss / _reg / _img   with all tokens as keys: the share of a Gaussian token's attention on the Gaussian
             tokens, the registers and the image tokens, under softmax(s), softmax(s_rot), softmax(s_plain)

    python scripts/analysis/rope_channels.py --run runs/lrz_ckpt/h2 --subjects 50
    -> assets/results/representations/rope_channels.json   {run, step, t, subjects, rope_dims, head_dim, layers: {layer: {key: [per subject]}}}
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'eval'))
import h2_representations as H  # noqa: E402
from heldout_world import guidance_fn, load_run  # noqa: E402

from gaussgen.generative_prior.cardiac import slice_render as sr  # noqa: E402
from gaussgen.generative_prior.cardiac.data_world import WorldGaussianDataset  # noqa: E402
from gaussgen.generative_prior.model.rope import apply_rope  # noqa: E402


class RopeHooks(H.Hooks):
    """As H.Hooks, but the attention hook stores the statistics of the two parts of the logits (self.heads[layer])."""

    def _att(self, i):
        def f(m, args, out):
            x, rope = args[0], args[2]
            with torch.no_grad(), torch.autocast('cuda', enabled=False):
                B, L, _ = x.shape
                q, k, _v = m.qkv(x.float()).view(B, L, 3, m.n_heads, m.head_dim).unbind(2)
                q, k = m.q_norm(q).transpose(1, 2), m.k_norm(k).transpose(1, 2)
                rc = tuple(r.float() for r in rope)
                R, G, c = 2 * rc[0].shape[-1], self.G, self.ctx
                q, ka = apply_rope(q, *rc)[0, :, :G], apply_rope(k, *rc)[0]                # (H, G, Dh) Gaussian queries; (H, L, Dh) all keys
                res = {'rope_dims': R}
                a_r = q[..., :R] @ ka[..., :R].transpose(-1, -2) / m.head_dim ** 0.5       # all tokens as keys: where the attention goes
                a_p = q[..., R:] @ ka[..., R:].transpose(-1, -2) / m.head_dim ** 0.5
                for name, s in (('full', a_r + a_p), ('rot', a_r), ('plain', a_p)):
                    a = s.softmax(-1)
                    res[f'mass_{name}_gauss'] = float(a[..., :G].sum(-1).mean())
                    res[f'mass_{name}_reg'] = float(a[..., G:G + self.R].sum(-1).mean())
                    res[f'mass_{name}_img'] = float(a[..., G + self.R:].sum(-1).mean())
                s_r, s_p = a_r[..., :G], a_p[..., :G]                                      # Gaussian keys only, as the other attention analyses
                for name, s in (('full', s_r + s_p), ('rot', s_r), ('plain', s_p)):
                    a = s.softmax(-1)
                    res[f'dist_{name}'] = float((a * c['D']).sum(-1).mean())
                    res[f'same_{name}'] = float((a * c['same']).sum(-1).mean())
                    res[f'neff_{name}'] = float((-(a * a.clamp_min(1e-20).log()).sum(-1)).exp().mean())
                    res[f'std_{name}'] = float(s.std(-1).mean())
                zr, zp = s_r - s_r.mean(-1, keepdim=True), s_p - s_p.mean(-1, keepdim=True)
                res['corr'] = float(((zr * zp).sum(-1) / (zr.norm(dim=-1) * zp.norm(dim=-1)).clamp_min(1e-12)).mean())
                res['dist_uniform'], res['same_chance'] = float(c['D'].mean()), float(c['same'].mean())
                self.heads[i] = res
                self.a[i] = torch.zeros(1)
        return f


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', default='runs/lrz_ckpt/h2')
    ap.add_argument('--split', default='val')
    ap.add_argument('--subjects', type=int, default=50)
    ap.add_argument('--t', type=float, default=1.0)
    ap.add_argument('--out', default='assets/results/representations/rope_channels.json')
    a = ap.parse_args()
    dev = torch.device('cuda')
    run = load_run(Path(a.run), dev)
    cfg = run['cfg']
    ds = WorldGaussianDataset(cfg.world_gaussians, cfg.world_images, a.split, image_size=cfg.image_size, stats=run['stats'])
    sr.set_layout('chol', ds.length_scale_mm, ds.min_scale_mm, ds.max_scale_mm, additive=ds.additive)
    sr.set_psf(bool(getattr(cfg, 'render_psf', False)), 8.0, ds.length_scale_mm)
    sr.set_render_method(getattr(cfg, 'render_method', ds.render_method))
    gfn = guidance_fn(run, dev)
    H.Hooks = RopeHooks                                   # run_subject builds its hooks from the module's name
    rng = np.random.default_rng(0)
    layers, rope_dims = {}, None
    ids = list(ds.ids)[:a.subjects]
    for n, sid in enumerate(ids):
        r = H.run_subject(run, ds, sid, dev, gfn, [a.t], True, 8, rng)
        for i, d in r['heads'][a.t].items():
            rope_dims = d.pop('rope_dims')
            for k, v in d.items():
                layers.setdefault(str(i), {}).setdefault(k, []).append(float(v))
        del r
        if (n + 1) % 10 == 0:
            print(n + 1, 'subjects', flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(dict(run=run['name'], step=int(run['step']), t=a.t, subjects=len(ids), rope_dims=rope_dims,
                                           head_dim=int(cfg.head_dim), layers=layers)))
    print(f'{run["name"]}@{run["step"]}: {rope_dims} of {cfg.head_dim} channels rotated; mean over {len(ids)} subjects')
    keys = ('std_rot', 'std_plain', 'corr', 'dist_full', 'dist_rot', 'dist_plain', 'dist_uniform', 'same_full', 'same_rot', 'same_plain', 'same_chance',
            'neff_full', 'neff_rot', 'neff_plain', 'mass_full_gauss', 'mass_full_reg', 'mass_full_img', 'mass_rot_img', 'mass_plain_img', 'mass_plain_reg')
    print('layer ' + ' '.join(f'{k:>12s}' for k in keys))
    for i in sorted(layers, key=int):
        print(f'{i:>5s} ' + ' '.join(f'{np.mean(layers[i][k]):12.3f}' for k in keys))


if __name__ == '__main__':
    main()
