"""Why Hungarian noise pairing changes what the denoiser attends to: the final model (h2_ot, Hungarian pairing on the
Gaussian centres) against its control (h2_final, independent pairing; the two configurations differ only in
cfg.noise_coupling). One forward pass per setting, no sampling; test subjects, all short-axis slices given (as the
attention figure).

1. attention   per layer the mean attention distance between Gaussian tokens (mm), the share of attention on image
               tokens and on the same tissue class, at t in --ts. z_t = (1 - t) eps + t z1 with eps paired with z1 the way
               each model was trained (independent / Hungarian on the centres), so every model sees inputs from its own
               training distribution. (scripts/analysis/paper_attention.py pairs independently for both models.)
2. implied noise at t = 1
               the models predict the velocity v = z1 - eps, so at z_t = z1 the model's estimate of the noise its Gaussian
               started from is eps_hat = z1 - v_hat; its centre channels give the estimated START of every Gaussian (mm).
               Independent pairing: E[eps | z1] = 0, every Gaussian 'started' at the population-mean centre. Hungarian
               pairing: E[eps | z1] is the expected partner of a minimum-cost assignment of the whole set -- a function
               of where ALL Gaussians are. Reference: the partner averaged over --draws fresh noise sets, each assigned
               exactly as in training (couple_noise 'ot_xyz', cost isotropic in mm).
3. long-range sensitivity
               the Gaussians of one peripheral region (the --region share nearest the Gaussian farthest from the centroid)
               moved outward by --shift-mm in z_t; the change of the predicted velocity of every OTHER Gaussian (centre
               channels, mm) against its distance to that region, at every t of --sens-ts, for both models; at t = 1 also
               the change of the Hungarian reference (same noise draws before and after).

    python scripts/analysis/pairing_mechanism.py --subjects 100 --out runs/final_eval/pairing
    -> <out>/pairing_mechanism.json (per subject: attention per t and layer, noise-estimate statistics, sensitivity
       profiles) and <out>/example_<sid>.npz (the example subject: centres, labels, estimated and reference starts).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'eval'))
from h2_representations import Hooks, attention_stats, seg_info  # noqa: E402
from heldout_world import guidance_fn, load_run  # noqa: E402

from gaussgen.generative_prior.cardiac import slice_render as sr  # noqa: E402
from gaussgen.generative_prior.cardiac.data_world import WorldGaussianDataset  # noqa: E402
from gaussgen.generative_prior.flow.matching import couple_noise, prior_noise, set_coupling_workers  # noqa: E402

BINS = np.array([0, 10, 20, 30, 40, 50, 60, 80, 1e9])                      # mm, distance to the moved region


def setup(run_dir, dev, split):
    run = load_run(Path(run_dir), dev)
    cfg = run['cfg']
    ds = WorldGaussianDataset(cfg.world_gaussians, cfg.world_images, split, image_size=cfg.image_size, stats=run['stats'])
    sr.set_layout('chol', ds.length_scale_mm, ds.min_scale_mm, ds.max_scale_mm, additive=ds.additive)
    sr.set_psf(bool(getattr(cfg, 'render_psf', False)), 8.0, ds.length_scale_mm)
    sr.set_render_method(getattr(cfg, 'render_method', ds.render_method))
    return run, ds, guidance_fn(run, dev)


def to_mm(eps_xyz, mean, std, L):
    """A point of the normalised centre space (noise or centre) in mm."""
    return (eps_xyz * std[:3] + mean[:3]) * L


def expected_partner(z1, w, cfg, draws, seed):
    """E[Hungarian partner | z1] over `draws` noise sets (the training assignment), centre channels; also returns the
    individual draws' partners so a perturbed set can be assigned against the same noise (common random numbers)."""
    g = torch.Generator(device=z1.device).manual_seed(seed)
    Z = z1.expand(draws, -1, -1).contiguous()
    E = prior_noise(None, cfg, like=Z, generator=g)
    P = couple_noise(Z, E, 'ot_xyz', w)
    return P[..., :3].mean(0), E


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', nargs=2, default=['runs/lrz_ckpt/h2_final', 'runs/lrz_ckpt/h2_ot'])
    ap.add_argument('--split', default='test')
    ap.add_argument('--subjects', type=int, default=100)
    ap.add_argument('--ts', type=float, nargs='+', default=[0.1, 0.3, 0.5, 0.7, 0.9, 1.0])
    ap.add_argument('--sens-ts', type=float, nargs='+', default=[0.5, 0.9, 1.0], help='t of the sensitivity test')
    ap.add_argument('--draws', type=int, default=32, help='noise sets for the expected Hungarian partner')
    ap.add_argument('--region', type=float, default=0.15, help='share of the Gaussians moved in the sensitivity test')
    ap.add_argument('--shift-mm', type=float, default=10.0)
    ap.add_argument('--example', type=int, default=3, help='index of the subject saved for the figure (3 = subject D)')
    ap.add_argument('--workers', type=int, default=16, help='processes for the assignments')
    ap.add_argument('--out', default='runs/final_eval/pairing')
    a = ap.parse_args()
    dev = torch.device('cuda')
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    set_coupling_workers(a.workers)
    models = []
    for rd in a.runs:
        run, ds, gfn = setup(rd, dev, a.split)
        models.append(dict(name=run['name'], step=int(run['step']), run=run, ds=ds, gfn=gfn,
                           coupling=getattr(run['cfg'], 'noise_coupling', 'independent')))
        print(rd, 'step', run['step'], 'coupling', models[-1]['coupling'], flush=True)
    ds = models[0]['ds']
    cfg0 = models[0]['run']['cfg']
    mean, std = [torch.as_tensor(x).float().cpu() for x in models[0]['run']['stats']]
    for m in models[1:]:                                                    # one normalisation for both (the same training data)
        assert torch.allclose(torch.as_tensor(m['run']['stats'][0]).float().cpu(), mean) and torch.allclose(torch.as_tensor(m['run']['stats'][1]).float().cpu(), std)
    L = float(ds.length_scale_mm)
    w = std[:3].to(dev)                                                     # the trainer's assignment weights: cost isotropic in mm
    G, R = cfg0.n_gaussians // cfg0.patch_size, cfg0.n_registers
    ids = list(ds.ids)[:a.subjects]
    res = dict(runs=[dict(name=m['name'], step=m['step'], coupling=m['coupling']) for m in models], split=a.split, ts=a.ts,
               draws=a.draws, region=a.region, shift_mm=a.shift_mm, bins_mm=BINS[:-1].tolist(), subjects=[])
    t0 = time.time()
    for n, sid in enumerate(ids):
        e = ds.conditioning(sid)
        ki = torch.arange(e['n_slices'])
        sl, geo, reg = ds._resize(e['slices'][ki], e['geometry'][ki], e['region'][ki])
        phys = ds._read_params(sid)[:, :10]
        mus = phys[:, :3] * L                                               # centres in mm
        lab, _vols, kz = seg_info(ds, sid, mus)
        z1 = ((torch.as_tensor(phys, dtype=torch.float32) - mean) / std)[None].to(dev)
        g = torch.Generator(device=dev).manual_seed(int(sid))
        eps = torch.randn(z1.shape, device=dev, generator=g)
        mean_d, std_d = mean.to(dev), std.to(dev)
        # the Hungarian reference: expected start of every Gaussian, and the noise draws for the perturbed set
        ref, E = expected_partner(z1, w, cfg0, a.draws, int(sid) + 1)
        ref_mm = to_mm(ref, mean_d, std_d, L).cpu().numpy()
        # the moved region: the share nearest the most peripheral Gaussian, pushed outward along centroid -> that Gaussian
        c = mus.mean(0)
        p = int(np.argmax(np.linalg.norm(mus - c, axis=1)))
        dp = np.linalg.norm(mus - mus[p], axis=1)
        region = np.argsort(dp)[:int(round(a.region * len(mus)))]
        others = np.setdiff1d(np.arange(len(mus)), region)
        u = (mus[p] - c) / np.linalg.norm(mus[p] - c)
        z1p = z1.clone()
        z1p[0, torch.as_tensor(region, device=dev), :3] += torch.as_tensor(a.shift_mm * u / L, device=dev, dtype=torch.float32) / std_d[:3]
        dist_region = np.min(np.linalg.norm(mus[others][:, None] - mus[region][None], axis=-1), axis=1)
        Zp = z1p.expand(a.draws, -1, -1).contiguous()
        refp = couple_noise(Zp, E, 'ot_xyz', w)[..., :3].mean(0)
        refp_mm = to_mm(refp, mean_d, std_d, L).cpu().numpy()
        rec = dict(sid=str(sid), n=len(mus), attn={}, noise={}, sens={})
        D_ref = np.linalg.norm(refp_mm[others] - ref_mm[others], axis=1)
        rec['sens']['reference'] = {'1.0': [float(D_ref[(dist_region >= lo) & (dist_region < hi)].mean()) if ((dist_region >= lo) & (dist_region < hi)).any()
                                    else None for lo, hi in zip(BINS[:-1], BINS[1:])]}
        cen = np.linalg.norm(mus - c, axis=1)                               # distance of every Gaussian from the subject's centroid
        pop = (mean[:3].numpy() * L)
        def affine_r2(y):                                                   # how much of y an affine map of the centres explains
            X = np.c_[np.ones(len(mus)), mus]
            res_ = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
            return float(1 - (res_ ** 2).sum() / ((y - y.mean(0)) ** 2).sum())
        rec['noise']['reference'] = dict(start_from_pop_mm=float(np.linalg.norm(ref_mm - pop, axis=1).mean()),
                                         travel_mm=float(np.linalg.norm(mus - ref_mm, axis=1).mean()), affine_r2=affine_r2(ref_mm))
        ex = {} if n != a.example else dict(sid=str(sid), mus_mm=mus, label=lab, ref_mm=ref_mm, pop_mm=pop, centroid=c,
                                            region=region, refp_mm=refp_mm)
        for m in models:
            run, gfn, den = m['run'], m['gfn'], m['run']['den']
            gd = gfn({'slices': sl, 'geometry': geo, 'region': reg, 'mask': torch.ones(len(ki), dtype=torch.bool)})
            with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
                tok = run['cond'](sl[None].to(dev), geo[None].to(dev), None)
            ep = couple_noise(z1, eps, m['coupling'], w) if m['coupling'] != 'independent' else eps
            # 1. attention at every t, the input from the model's own training distribution
            mus_t = torch.as_tensor(mus, dtype=torch.float32, device=dev)
            lt = torch.as_tensor(lab, device=dev)
            tps = (sl.shape[-1] // cfg0.blocks['patch_size']) ** 2 if isinstance(cfg0.blocks, dict) else 256
            ctx = {'D': torch.cdist(mus_t, mus_t), 'same': (lt[:, None] == lt[None]).float(), 'nS': int(e['n_slices']), 'tps': tps,
                   'near': torch.as_tensor(np.clip(np.rint(kz).astype(int), 0, int(e['n_slices']) - 1), device=dev)}
            hk = Hooks(den, G, R, True, ctx)
            outs = {}
            try:
                for t in a.ts:
                    tt = torch.full((1,), float(t), device=dev)
                    zt = (1 - t) * ep + t * z1
                    with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
                        v, _ = gd.predict(den, zt, tt, tok)
                    outs[t] = v.float()
                    r = {'label': lab, 'mus_mm': mus, 'kz': kz, 'n_slices': int(e['n_slices']), 'tok_per_slice': tps,
                         'attn': {t: dict(hk.a)}}
                    st = attention_stats(r, t, G, R)
                    rec['attn'].setdefault(m['name'], {})[str(t)] = {str(i): {k: d[k] for k in ('dist', 'mass_img', 'mass_gauss', 'same')}
                                                                     for i, d in st.items()}
            finally:
                hk.remove()
            # 2. the implied start at t = 1
            v1 = outs[1.0] if 1.0 in outs else None
            if v1 is None:
                with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
                    v1 = gd.predict(den, z1, torch.ones(1, device=dev), tok)[0].float()
            eh = z1 - v1                                                     # eps_hat
            st_mm = to_mm(eh[0, :, :3], mean_d, std_d, L).cpu().numpy()
            rr = ref_mm - ref_mm.mean(0)
            r2 = 1 - float(((st_mm - ref_mm) ** 2).sum() / (rr ** 2).sum())
            rec['noise'][m['name']] = dict(start_from_pop_mm=float(np.linalg.norm(st_mm - pop, axis=1).mean()),
                                           travel_mm=float(np.linalg.norm(mus - st_mm, axis=1).mean()),
                                           r2_vs_reference=r2,
                                           err_vs_reference_mm=float(np.linalg.norm(st_mm - ref_mm, axis=1).mean()),
                                           other_channels_abs=float(eh[0, :, 3:].abs().mean()),
                                           radial_corr=float(np.corrcoef(cen, np.linalg.norm(st_mm - mus, axis=1))[0, 1]),
                                           affine_r2=affine_r2(st_mm))
            # 3. long-range sensitivity: the same displacement of the region's centres in z_t, at every t of --sens-ts; the
            #    change of the predicted velocity of every OTHER Gaussian (centre channels, in mm per unit time; at t = 1
            #    this is the change of its implied start)
            dz = (z1p - z1)                                                  # the region's displacement, normalised units
            for t in a.sens_ts:
                tt = torch.full((1,), float(t), device=dev)
                zt = (1 - t) * ep + t * z1
                with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
                    v0 = outs[t] if t in outs else gd.predict(den, zt, tt, tok)[0].float()
                    vp = gd.predict(den, zt + dz, tt, tok)[0].float()
                dv = ((vp - v0)[0, :, :3] * std_d[:3] * L).cpu().numpy()
                Dm = np.linalg.norm(dv[others], axis=1)
                rec['sens'].setdefault(m['name'], {})[str(t)] = [
                    float(Dm[(dist_region >= lo) & (dist_region < hi)].mean()) if ((dist_region >= lo) & (dist_region < hi)).any()
                    else None for lo, hi in zip(BINS[:-1], BINS[1:])]
                if t == 1.0:
                    stp_mm = to_mm((z1p - vp)[0, :, :3], mean_d, std_d, L).cpu().numpy()
            if ex:
                ex['start_' + m['name']] = st_mm
                ex['startp_' + m['name']] = stp_mm
        res['subjects'].append(rec)
        if ex:
            np.savez_compressed(out / f"example_{ex['sid']}.npz", **{k: np.asarray(v) for k, v in ex.items()})
        if (n + 1) % 10 == 0 or n == 0:
            print(f'{n + 1} subjects, {time.time() - t0:.0f} s', {k: round(v['r2_vs_reference'], 3) for k, v in rec['noise'].items() if 'r2_vs_reference' in v},
                  flush=True)
            (out / 'pairing_mechanism.json').write_text(json.dumps(res))
    (out / 'pairing_mechanism.json').write_text(json.dumps(res))
    print('wrote', out / 'pairing_mechanism.json')


if __name__ == '__main__':
    main()
