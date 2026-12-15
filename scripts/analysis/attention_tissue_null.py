"""Is the same-tissue share of the attention more than locality? For every query Gaussian and layer (t = 1, all short-axis
slices given): the share of its attention (among the other Gaussians) on Gaussians of its own tissue class, against
(i) uniform attention and (ii) a DISTANCE-MATCHED baseline -- the share it would have if its attention depended on distance
only: each attended Gaussian j counts with the fraction of same-tissue Gaussians among all Gaussians at the same distance
from the query (5 mm bins). Reported over all Gaussians and over the heart Gaussians (tissue label > 0).
    python scripts/analysis/attention_tissue_null.py --subjects 100 --out runs/final_eval/pairing/attention_tissue_null.json"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'eval'))
from h2_representations import Hooks, seg_info  # noqa: E402
from pairing_mechanism import setup  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--runs', nargs='+', default=['runs/lrz_ckpt/h2_ot', 'runs/lrz_ckpt/h2_final'])
ap.add_argument('--subjects', type=int, default=100)
ap.add_argument('--bin-mm', type=float, default=5.0)
ap.add_argument('--out', default='runs/final_eval/pairing/attention_tissue_null.json')
a = ap.parse_args()
dev = torch.device('cuda'); res = {}
for rd in a.runs:
    run, ds, gfn = setup(rd, dev, 'test'); cfg = run['cfg']; den = run['den']
    mean, std = [torch.as_tensor(x).float() for x in run['stats']]; L = float(ds.length_scale_mm)
    G, R = cfg.n_gaussians // cfg.patch_size, cfg.n_registers
    acc = {}
    for sid in list(ds.ids)[:a.subjects]:
        e = ds.conditioning(sid); ki = torch.arange(e['n_slices'])
        sl, geo, reg = ds._resize(e['slices'][ki], e['geometry'][ki], e['region'][ki])
        phys = ds._read_params(sid)[:, :10]; mus = phys[:, :3] * L
        lab, _, kz = seg_info(ds, sid, mus)
        z1 = ((torch.as_tensor(phys, dtype=torch.float32) - mean) / std)[None].to(dev)
        gd = gfn({'slices': sl, 'geometry': geo, 'region': reg, 'mask': torch.ones(len(ki), dtype=torch.bool)})
        with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
            tok = run['cond'](sl[None].to(dev), geo[None].to(dev), None)
        tps = (sl.shape[-1] // cfg.blocks['patch_size']) ** 2 if isinstance(cfg.blocks, dict) else 256
        mt = torch.as_tensor(mus, dtype=torch.float32, device=dev); lt = torch.as_tensor(lab, device=dev)
        ctx = {'D': torch.cdist(mt, mt), 'same': (lt[:, None] == lt[None]).float(), 'nS': int(e['n_slices']), 'tps': tps,
               'near': torch.as_tensor(np.clip(np.rint(kz).astype(int), 0, int(e['n_slices']) - 1), device=dev)}
        hk = Hooks(den, G, R, True, ctx)
        try:
            with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
                gd.predict(den, z1, torch.ones(1, device=dev), tok)
            att = dict(hk.a)
        finally:
            hk.remove()
        D = np.linalg.norm(mus[:, None] - mus[None], axis=-1); S = (lab[:, None] == lab[None]).astype(np.float32)
        off = ~np.eye(G, dtype=bool)
        B = np.minimum((D / a.bin_mm).astype(int), 400)
        rows = np.repeat(np.arange(G), G).reshape(G, G)
        cnt = np.zeros((G, 401)); sm = np.zeros((G, 401))
        np.add.at(cnt, (rows[off], B[off]), 1); np.add.at(sm, (rows[off], B[off]), S[off])
        P = np.where(cnt > 0, sm / np.maximum(cnt, 1), 0.0)
        Pij = np.take_along_axis(P, B, axis=1)                                  # same-tissue rate at that distance from the query
        heart = lab > 0
        uni = (S * off).sum(1) / off.sum(1)
        for i, A in att.items():
            A = A.float().numpy()[:, :G] * off; A = A / A.sum(1, keepdims=True).clip(1e-12)
            act, null = (A * S).sum(1), (A * Pij).sum(1)
            for grp, sel in (('all', slice(None)), ('heart', heart)):
                d = acc.setdefault(str(i), {}).setdefault(grp, {'actual': [], 'distance_matched': [], 'uniform': []})
                d['actual'].append(float(act[sel].mean())); d['distance_matched'].append(float(null[sel].mean())); d['uniform'].append(float(uni[sel].mean()))
    res[run['name']] = {i: {g: {k: float(np.mean(v)) for k, v in d.items()} for g, d in v.items()} for i, v in acc.items()}
    for i in ('2', '6', '10', '11', '12'):
        print(run['name'], 'layer', i, {g: {k: round(x, 3) for k, x in res[run['name']][i][g].items()} for g in ('all', 'heart')}, flush=True)
    del run, den; torch.cuda.empty_cache()
Path(a.out).write_text(json.dumps(dict(subjects=a.subjects, bin_mm=a.bin_mm, t=1.0, **res)))
print('wrote', a.out)
