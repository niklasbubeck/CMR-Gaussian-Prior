"""What the h2 denoiser's Gaussian tokens attend to and encode.

Per subject: conditioned on all its SAX slices, the target Gaussians noised at t in --ts with a fixed noise draw, one
forward pass of the denoiser (its photometric gradient channels as in training), with hooks on every block.

  attention (--attn-subjects val subjects): for the Gaussian queries, per layer and head-mean, the attention mass on
    Gaussian / register / image tokens, the attention-weighted distance to the attended Gaussians (mm, target centres)
    against a uniform baseline, the share on Gaussians of the same tissue class against chance, the share of the
    image attention on the slice nearest to the query Gaussian, and example maps for three query Gaussians.
  representations (layers 0 = the input embedding, and --layers): k-nearest neighbours (cosine distance, no trained
    readout), the reference set from --train-subjects training subjects, scored on --val-subjects val subjects --
    per Gaussian (--per-subject random Gaussians each): tissue class at the target centre (SAX_seg at ED: 0
    background, 1 LV blood pool, 2 LV myocardium, 3 RV blood pool; balanced accuracy) and the target centre (R^2);
    per subject (Gaussian tokens averaged): LV / RV blood-pool volume and LV myocardial volume from SAX_seg (R^2).
    Baselines: the same probes on the target parameters themselves (z_1, 10 channels) and on the noisy input z_t.

    python scripts/analysis/h2_representations.py --run runs/lrz_ckpt/h2_latest --out runs/lrz_ckpt/h2_latest/repr
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'eval'))
from heldout_world import guidance_fn, load_run  # noqa: E402

from gaussgen.generative_prior.cardiac import slice_render as sr  # noqa: E402
from gaussgen.generative_prior.cardiac.data_world import WorldGaussianDataset  # noqa: E402
from gaussgen.generative_prior.model.rope import apply_rope  # noqa: E402

LABELS = ['background', 'LV blood pool', 'LV myocardium', 'RV blood pool']
VOLS = ['LV blood pool (ml)', 'LV myocardium (ml)', 'RV blood pool (ml)']


def seg_info(ds, sid, mus_mm):
    """Tissue label at each target centre (ED frame) and the subject's volumes (ml)."""
    img = nib.load(str(Path(ds.image_root) / sid / 'SAX_seg.nii.gz'))
    seg = np.asarray(img.dataobj)
    seg = seg[..., 0] if seg.ndim == 4 else seg
    A = img.affine
    ijk = (np.linalg.inv(A) @ np.c_[mus_mm, np.ones(len(mus_mm))].T)[:3].T
    idx = np.rint(ijk).astype(int)
    ok = np.all((idx >= 0) & (idx < np.array(seg.shape)), 1)
    lab = np.zeros(len(mus_mm), int)
    lab[ok] = seg[idx[ok, 0], idx[ok, 1], idx[ok, 2]]
    vox = abs(np.linalg.det(A[:3, :3])) / 1000.0
    return lab, np.array([(seg == c).sum() * vox for c in (1, 2, 3)]), ijk[:, 2]


class Hooks:
    """Block outputs (Gaussian tokens) and, optionally, Gaussian-query attention of every block."""

    def __init__(self, den, n_gauss, n_reg, attn: bool, ctx: dict | None = None, keep_heads=()):
        self.den, self.G, self.R, self.attn_on = den, n_gauss, n_reg, attn
        self.ctx, self.keep_heads = ctx, set(keep_heads)
        self.h, self.a, self.heads, self.head_maps = {}, {}, {}, {}
        self.hs = [den.blocks[0].register_forward_pre_hook(self._pre)]
        for i, blk in enumerate(den.blocks):
            self.hs.append(blk.register_forward_hook(self._out(i + 1)))
            if attn:
                self.hs.append(blk.attn.register_forward_hook(self._att(i + 1)))

    def _pre(self, m, args):
        self.h[0] = args[0][0, :self.G].float().cpu()

    def _out(self, i):
        def f(m, args, out):
            self.h[i] = out[0, :self.G].float().cpu()
        return f

    def _att(self, i):
        def f(m, args, out):
            x, mask, rope = args[0], args[1], args[2]
            with torch.no_grad(), torch.autocast('cuda', enabled=False):
                B, L, _ = x.shape
                qkv = m.qkv(x.float()).view(B, L, 3, m.n_heads, m.head_dim)
                q, k, _v = qkv.unbind(2)
                q, k = m.q_norm(q), m.k_norm(k)
                q, k = q.transpose(1, 2), k.transpose(1, 2)
                if rope is not None:
                    rc = tuple(r.float() for r in rope)
                    q, k = apply_rope(q, *rc), apply_rope(k, *rc)
                s = (q[:, :, :self.G] @ k.transpose(-1, -2)) / m.head_dim ** 0.5      # (1, H, G, L)
                if mask is not None:
                    s = s.masked_fill(~mask[:, :, :1, :].expand_as(s), float('-inf'))
                a = s.softmax(-1)[0]                                                  # (H, G, L)
                self.a[i] = a.mean(0).half().cpu()                                    # head mean (G, L)
                if i in self.keep_heads:
                    self.head_maps[i] = a[:, :, :self.G].half().cpu()                 # (H, G, G)
                c = self.ctx
                if c is not None:                                                     # per-head statistics
                    G, R, nS, tps = self.G, self.R, c['nS'], c['tps']
                    gg, im = a[:, :, :G], a[:, :, G + R:G + R + nS * tps]
                    ggn = gg / gg.sum(-1, keepdim=True).clamp_min(1e-12)
                    ps = im.reshape(a.shape[0], G, nS, tps).sum(-1)
                    psn = ps / ps.sum(-1, keepdim=True).clamp_min(1e-12)
                    near = psn.gather(-1, c['near'].view(1, G, 1).expand(a.shape[0], G, 1))[..., 0]
                    self.heads[i] = {
                        'mass_img': im.sum(-1).mean(-1).cpu().numpy(),
                        'mass_reg': a[:, :, G:G + R].sum(-1).mean(-1).cpu().numpy(),
                        'dist': (ggn * c['D']).sum(-1).mean(-1).cpu().numpy(),
                        'same': (ggn * c['same']).sum(-1).mean(-1).cpu().numpy(),
                        'near_slice': near.mean(-1).cpu().numpy()}
        return f

    def remove(self):
        for h in self.hs:
            h.remove()


def run_subject(run, ds, sid, dev, gfn, ts, attn, per_subject, rng, keep_heads=()):
    cfg, den = run['cfg'], run['den']
    e = ds.conditioning(sid)
    ki = torch.arange(e['n_slices'])
    sl, geo, reg = ds._resize(e['slices'][ki], e['geometry'][ki], e['region'][ki])
    gd = gfn({'slices': sl, 'geometry': geo, 'region': reg, 'mask': torch.ones(len(ki), dtype=torch.bool)})
    phys = ds._read_params(sid)[:, :10]
    mus_mm = phys[:, :3] * ds.length_scale_mm
    lab, vols, kz = seg_info(ds, sid, mus_mm)
    mean, std = run['stats']
    z1 = ((torch.as_tensor(phys, dtype=torch.float32) - mean) / std)[None].to(dev)
    g = torch.Generator(device=dev).manual_seed(int(sid))
    eps = torch.randn(z1.shape, device=dev, generator=g)
    pick = rng.choice(len(phys), min(per_subject, len(phys)), replace=False)
    res = {'sid': sid, 'label': lab, 'vols': vols, 'mus_mm': mus_mm, 'pick': pick, 'kz': kz,
           'n_slices': int(e['n_slices']), 'z1': z1[0].cpu().numpy(), 'tokens': {}, 'pooled': {}, 'attn': {},
           'heads': {}, 'head_maps': {}}
    # slice planes: the k index of each conditioning slice in the SAX grid
    res['slice_k'] = np.arange(e['n_slices'])
    G = cfg.n_gaussians // cfg.patch_size
    ctx = None
    if attn:
        tps = (sl.shape[-1] // cfg.blocks['patch_size']) ** 2 if isinstance(cfg.blocks, dict) else 256
        mt = torch.as_tensor(mus_mm, dtype=torch.float32, device=dev)
        lt = torch.as_tensor(lab, device=dev)
        ctx = {'D': torch.cdist(mt, mt), 'same': (lt[:, None] == lt[None]).float(), 'nS': int(e['n_slices']),
               'tps': tps, 'near': torch.as_tensor(np.clip(np.rint(kz).astype(int), 0, int(e['n_slices']) - 1),
                                                   device=dev)}
    hk = Hooks(den, G, cfg.n_registers, attn, ctx, keep_heads)
    try:
        for t in ts:
            tt = torch.full((1,), float(t), device=dev)
            zt = (1 - t) * eps + t * z1
            with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
                tok = run['cond'](sl[None].to(dev), geo[None].to(dev), None)
                gd.predict(den, zt, tt, tok)
            res['tokens'][t] = {i: h[pick].numpy() for i, h in hk.h.items()}
            res['pooled'][t] = {i: h.mean(0).numpy() for i, h in hk.h.items()}
            res['zt_' + str(t)] = zt[0].float().cpu().numpy()
            if attn:
                res['attn'][t] = dict(hk.a)
                res['heads'][t] = dict(hk.heads)
                if hk.head_maps:
                    res['head_maps'][t] = dict(hk.head_maps)
    finally:
        hk.remove()
    res['tok_per_slice'] = (sl.shape[-1] // cfg.blocks['patch_size']) ** 2 if isinstance(cfg.blocks, dict) else 256
    return res


# ------------------------------------------------------------------------------------------------- analysis --
def attention_stats(r, t, G, R):
    """Per layer: mass on Gaussians / registers / image, weighted distance vs uniform, same-label share vs chance,
    image attention on the nearest slice."""
    lab, mus = r['label'], r['mus_mm']
    D = np.linalg.norm(mus[:, None] - mus[None], axis=-1)
    same = (lab[:, None] == lab[None]).astype(np.float32)
    nS, tps = r['n_slices'], r['tok_per_slice']
    near = np.clip(np.rint(r['kz']).astype(int), 0, nS - 1)                  # nearest slice per Gaussian
    out = {}
    for i, A in r['attn'][t].items():
        A = A.float().numpy()                                                 # (G, L)
        gg, rg, im = A[:, :G], A[:, G:G + R], A[:, G + R:G + R + nS * tps]
        ggn = gg / gg.sum(1, keepdims=True).clip(1e-12)
        per_slice = im.reshape(G, nS, tps).sum(-1)
        per_slice_n = per_slice / per_slice.sum(1, keepdims=True).clip(1e-12)
        out[i] = dict(mass_gauss=float(gg.sum(1).mean()), mass_reg=float(rg.sum(1).mean()),
                      mass_img=float(im.sum(1).mean()),
                      dist=float((ggn * D).sum(1).mean()), dist_uniform=float(D.mean()),
                      same=float((ggn * same).sum(1).mean()), same_chance=float(same.mean(1).mean()),
                      near_slice=float(per_slice_n[np.arange(G), near].mean()), near_chance=1.0 / nS)
    return out


def probes(train, val, ts, layers):
    from sklearn.metrics import balanced_accuracy_score, r2_score
    from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    # kNN only: what lies close in the representation (cosine distance after per-feature standardisation),
    # no trained readout
    knn_c = lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(20, metric='cosine', weights='distance'))  # noqa: E731
    knn_r = lambda k=20: make_pipeline(StandardScaler(), KNeighborsRegressor(k, metric='cosine', weights='distance'))  # noqa: E731

    def gauss_xy(rs, t, i):
        X = np.concatenate([r['tokens'][t][i] for r in rs])
        y = np.concatenate([r['label'][r['pick']] for r in rs])
        P = np.concatenate([r['mus_mm'][r['pick']] for r in rs])
        return X, y, P

    def base_xy(rs, key):
        X = np.concatenate([r[key][r['pick']] for r in rs])
        return X

    res = {}
    for t in ts:
        res[t] = {'gauss_label': {}, 'gauss_pos': {}, 'subject': {}}
        feats = {f'layer {i}': i for i in [0] + layers}
        for name, i in feats.items():
            Xtr, ytr, Ptr = gauss_xy(train, t, i)
            Xva, yva, Pva = gauss_xy(val, t, i)
            clf = knn_c().fit(Xtr, ytr)
            res[t]['gauss_label'][name] = float(balanced_accuracy_score(yva, clf.predict(Xva)))
            reg = knn_r().fit(Xtr, Ptr)
            res[t]['gauss_pos'][name] = float(r2_score(Pva, reg.predict(Xva)))
            Str = np.stack([r['pooled'][t][i] for r in train]); Sva = np.stack([r['pooled'][t][i] for r in val])
            vtr = np.stack([r['vols'] for r in train]); vva = np.stack([r['vols'] for r in val])
            sreg = knn_r(10).fit(Str, vtr)
            pv = sreg.predict(Sva)
            res[t]['subject'][name] = [float(r2_score(vva[:, j], pv[:, j])) for j in range(3)]
        for bname, key in (('target params z1', 'z1'), ('noisy input z_t', 'zt_' + str(t))):
            Xtr, Xva = base_xy(train, key), base_xy(val, key)
            ytr = np.concatenate([r['label'][r['pick']] for r in train]); yva = np.concatenate([r['label'][r['pick']] for r in val])
            clf = knn_c().fit(Xtr, ytr)
            res[t]['gauss_label'][bname] = float(balanced_accuracy_score(yva, clf.predict(Xva)))
            Str = np.stack([np.r_[r[key].mean(0), r[key].std(0)] for r in train])
            Sva = np.stack([np.r_[r[key].mean(0), r[key].std(0)] for r in val])
            vtr = np.stack([r['vols'] for r in train]); vva = np.stack([r['vols'] for r in val])
            pv = knn_r(10).fit(Str, vtr).predict(Sva)
            res[t]['subject'][bname + ' (mean, std)'] = [float(r2_score(vva[:, j], pv[:, j])) for j in range(3)]
    return res


def pca_analysis(train, val, ts, layers, n_comp=10, n_subj_comp=5):
    """Unsupervised: per layer, PCA of the Gaussian tokens (fitted on the training subjects' tokens) and of the
    subject-averaged tokens. For the val subjects: the variance share of the first components and the absolute
    Pearson correlation of each component with position, intensity and tissue class (Gaussians), and with the volumes
    (subjects)."""
    from sklearn.decomposition import PCA
    out = {}
    for t in ts:
        out[t] = {}
        for i in [0] + layers:
            Xtr = np.concatenate([r['tokens'][t][i] for r in train]); Xva = np.concatenate([r['tokens'][t][i] for r in val])
            mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
            pca = PCA(n_comp).fit((Xtr - mu) / sd)
            Z = pca.transform((Xva - mu) / sd)
            lab = np.concatenate([r['label'][r['pick']] for r in val])
            pos = np.concatenate([r['mus_mm'][r['pick']] for r in val])
            inten = np.concatenate([r['z1'][r['pick'], 9] for r in val])
            feats = {'x': pos[:, 0], 'y': pos[:, 1], 'z': pos[:, 2], 'intensity': inten,
                     **{LABELS[c]: (lab == c).astype(float) for c in range(4)}}
            corr = {k: [float(abs(np.corrcoef(Z[:, j], v)[0, 1])) if v.std() > 0 else 0.0 for j in range(n_comp)]
                    for k, v in feats.items()}
            Str = np.stack([r['pooled'][t][i] for r in train]); Sva = np.stack([r['pooled'][t][i] for r in val])
            m2, s2 = Str.mean(0), Str.std(0) + 1e-6
            sp = PCA(n_subj_comp).fit((Str - m2) / s2)
            Zs = sp.transform((Sva - m2) / s2)
            vva = np.stack([r['vols'] for r in val])
            scorr = {VOLS[j]: [float(abs(np.corrcoef(Zs[:, c], vva[:, j])[0, 1])) for c in range(n_subj_comp)]
                     for j in range(3)}
            out[t][i] = dict(var=pca.explained_variance_ratio_.tolist(), corr=corr,
                             subj_var=sp.explained_variance_ratio_.tolist(), subj_corr=scorr)
    return out


def figures(out, attn_rs, val, ts, G, R, layers):
    figs = {}
    # attention summary curves
    for t in ts:
        S = [attention_stats(r, t, G, R) for r in attn_rs]
        L = sorted(S[0])
        avg = lambda k: np.array([np.mean([s[i][k] for s in S]) for i in L])        # noqa: E731
        fig, ax = plt.subplots(1, 4, figsize=(17, 3.6))
        ax[0].stackplot(L, avg('mass_gauss'), avg('mass_reg'), avg('mass_img'),
                        labels=['Gaussians', 'registers', 'image tokens'], colors=['#2a78d6', '#eda100', '#1baf7a'])
        ax[0].set_title('attention mass of Gaussian queries'); ax[0].legend(fontsize=8, loc='lower left')
        ax[1].plot(L, avg('dist'), 'o-', color='#2a78d6', label='attention-weighted')
        ax[1].plot(L, avg('dist_uniform'), '--', color='gray', label='uniform')
        ax[1].set_title('distance to attended Gaussians (mm)'); ax[1].legend(fontsize=8)
        ax[2].plot(L, avg('same'), 'o-', color='#2a78d6', label='attention-weighted')
        ax[2].plot(L, avg('same_chance'), '--', color='gray', label='chance')
        ax[2].set_title('share on the same tissue class'); ax[2].legend(fontsize=8)
        ax[3].plot(L, avg('near_slice'), 'o-', color='#2a78d6', label='nearest slice')
        ax[3].plot(L, avg('near_chance'), '--', color='gray', label='chance (1 / slices)')
        ax[3].set_title('image attention on the nearest slice'); ax[3].legend(fontsize=8)
        for a in ax:
            a.set_xlabel('layer'); a.set_xticks(L)
        fig.suptitle(f'h2: attention of the Gaussian tokens, t = {t} ({len(attn_rs)} val subjects, head mean)')
        fig.tight_layout(); p = out / f'attention_t{t}.png'; fig.savefig(p, dpi=120); plt.close(fig); figs[f'attention_t{t}'] = p
        (out / f'attention_t{t}.json').write_text(json.dumps({str(i): {k: float(np.mean([s[i][k] for s in S]))
                                                                       for k in S[0][i]} for i in L}, indent=1))
    # example query maps (first attention subject, t = max)
    r, t = attn_rs[0], max(ts)
    lab, mus = r['label'], r['mus_mm']
    qs = [int(np.flatnonzero(lab == c)[len(np.flatnonzero(lab == c)) // 2]) for c in (2, 1, 3) if (lab == c).any()]
    show = [l for l in (2, 6, 12) if l in r['attn'][t]]
    fig, ax = plt.subplots(len(qs), len(show), figsize=(4.2 * len(show), 4 * len(qs)), squeeze=False)
    for a_, q in enumerate(qs):
        for b_, l in enumerate(show):
            w = r['attn'][t][l][q, :G].float().numpy()
            o = np.argsort(w)
            ax[a_, b_].scatter(mus[o, 0], mus[o, 1], c=w[o], s=10, cmap='viridis')
            ax[a_, b_].scatter(*mus[q, :2], marker='*', s=200, c='red', edgecolors='white')
            ax[a_, b_].set_title(f'query in {LABELS[lab[q]]}, layer {l}', fontsize=10)
            ax[a_, b_].set_aspect('equal'); ax[a_, b_].set_xticks([]); ax[a_, b_].set_yticks([])
    fig.suptitle(f'attention over Gaussians (x-y projection of the centres; colour = weight), subject {r["sid"]}, t = {t}')
    fig.tight_layout(); p = out / 'attention_queries.png'; fig.savefig(p, dpi=110); plt.close(fig); figs['attention_queries'] = p
    # PCA of tokens of one val subject at layers, coloured by tissue
    from sklearn.decomposition import PCA
    r = val[0]; t = max(ts)
    show = [0] + [l for l in layers if l in r['tokens'][t]][::2] + [layers[-1]]
    show = list(dict.fromkeys(show))
    fig, ax = plt.subplots(1, len(show), figsize=(3.8 * len(show), 3.8))
    cols = np.array(['#c3c2b7', '#e34948', '#2a78d6', '#1baf7a'])
    for a_, l in zip(ax, show):
        X = r['tokens'][t][l]
        Y = PCA(2).fit_transform((X - X.mean(0)) / (X.std(0) + 1e-6))
        a_.scatter(Y[:, 0], Y[:, 1], c=cols[r['label'][r['pick']]], s=8)
        a_.set_title(f'layer {l}'); a_.set_xticks([]); a_.set_yticks([])
    fig.suptitle(f'PCA of Gaussian tokens, subject {r["sid"]}, t = {t}; grey background, red LV blood pool, blue LV myocardium, green RV')
    fig.tight_layout(); p = out / 'pca_tokens.png'; fig.savefig(p, dpi=110); plt.close(fig); figs['pca_tokens'] = p
    return figs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--train-subjects', type=int, default=400)
    ap.add_argument('--val-subjects', type=int, default=100)
    ap.add_argument('--attn-subjects', type=int, default=4)
    ap.add_argument('--per-subject', type=int, default=200)
    ap.add_argument('--ts', default='0.5,0.9,1.0')
    ap.add_argument('--layers', default='2,4,6,8,10,12')
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device('cuda')
    run = load_run(Path(a.run), dev)
    cfg = run['cfg']
    ts = [float(x) for x in a.ts.split(',')]
    layers = [int(x) for x in a.layers.split(',')]
    mk = lambda split: WorldGaussianDataset(cfg.world_gaussians, cfg.world_images, split, image_size=cfg.image_size,  # noqa: E731
                                            stats=run['stats'])
    tr_ds, va_ds = mk('train'), mk('val')
    sr.set_layout('chol', va_ds.length_scale_mm, va_ds.min_scale_mm, va_ds.max_scale_mm, additive=va_ds.additive)
    sr.set_psf(bool(getattr(cfg, 'render_psf', False)), 8.0, va_ds.length_scale_mm)
    sr.set_render_method(getattr(cfg, 'render_method', va_ds.render_method))
    gfn = guidance_fn(run, dev)
    rng = np.random.default_rng(0)
    G, R = cfg.n_gaussians // cfg.patch_size, cfg.n_registers
    print(f"{run['name']}@{run['step']}: {a.train_subjects} train / {a.val_subjects} val subjects, t {ts}", flush=True)
    t0 = time.time()
    train = [run_subject(run, tr_ds, s, dev, gfn, ts, False, a.per_subject, rng) for s in tr_ds.ids[:a.train_subjects]]
    print(f'  train done {time.time() - t0:.0f} s', flush=True)
    val = [run_subject(run, va_ds, s, dev, gfn, ts, i < a.attn_subjects, a.per_subject, rng)
           for i, s in enumerate(va_ds.ids[:a.val_subjects])]
    print(f'  val done {time.time() - t0:.0f} s', flush=True)
    attn_rs = [r for r in val if r['attn']]
    figs = figures(out, attn_rs, val, ts, G, R, layers)
    heads = {str(t): {str(i): {k: np.mean([r['heads'][t][i][k] for r in attn_rs], 0).tolist()
                               for k in attn_rs[0]['heads'][t][i]} for i in attn_rs[0]['heads'][t]} for t in ts}
    (out / 'heads.json').write_text(json.dumps(heads, indent=0))
    pr = probes(train, val, ts, layers)
    (out / 'probes.json').write_text(json.dumps({str(t): v for t, v in pr.items()}, indent=1))
    pc = pca_analysis(train, val, ts, layers)
    (out / 'pca.json').write_text(json.dumps({str(t): {str(i): v for i, v in x.items()} for t, x in pc.items()}, indent=1))
    for t in ts:
        print(f'PCA t={t}: per layer, var(PC1..3) and max |corr| over the 10 components', flush=True)
        for i, v in pc[t].items():
            mx = {k: max(c) for k, c in v['corr'].items()}
            smx = {k: max(c) for k, c in v['subj_corr'].items()}
            print(f"  layer {i:2d}  var {sum(v['var'][:3]):.2f}  " + '  '.join(f'{k} {x:.2f}' for k, x in mx.items())
                  + '  | subjects: ' + '  '.join(f'{k.split(" (")[0]} {x:.2f}' for k, x in smx.items()), flush=True)
    lines = [f"# h2 representations: {run['name']} @ {run['step']}", '',
             f'{len(train)} train / {len(val)} val subjects, {a.per_subject} Gaussians each; t = {ts}', '']
    for t in ts:
        lines += [f'## t = {t}', '', '| features | tissue (bal. acc.) | centre R^2 | ' + ' | '.join(VOLS) + ' |',
                  '|---|---|---|---|---|---|']
        for name in pr[t]['gauss_label']:
            sub = pr[t]['subject'].get(name) or pr[t]['subject'].get(name + ' (mean, std)') or [np.nan] * 3
            pos = pr[t]['gauss_pos'].get(name, np.nan)
            lines.append(f"| {name} | {pr[t]['gauss_label'][name]:.3f} | {pos:.3f} | " + ' | '.join(f'{x:.3f}' for x in sub) + ' |')
        lines.append('')
    (out / 'summary.md').write_text('\n'.join(lines))
    print('\n'.join(lines))
    print('figures:', {k: str(v) for k, v in figs.items()})


if __name__ == '__main__':
    main()
