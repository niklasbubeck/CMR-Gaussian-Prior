"""Downstream tasks of the ViTa paper on frozen subject features: ridge regression (phenotypes, physiological /
anthropometric) and logistic regression (sex, diseases), 5-fold cross-validation on the same subjects and folds for
every feature set (the subjects with ViTa features), regularisation chosen inside each training fold.

    python scripts/analysis/downstream_probes.py --dir /path/to/downstream
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegressionCV, RidgeCV
from sklearn.metrics import average_precision_score, mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REG = ['LVEDV', 'LVESV', 'LVSV', 'LVEF', 'LVCO', 'LVM', 'RVEDV', 'RVESV', 'RVSV', 'RVEF',
       'SBP', 'pulse', 'BMI', 'height', 'weight', 'age']
CLS = ['sex', 'CAD', 'infarct', 'hypertension', 'diabetes']
# ViTa paper (Zhang et al. 2025), fine-tuned on ~42k subjects, test 1000: MAE (Tables 1, 3) and AUC (Table 4)
PAPER_MAE = {'LVEDV': 6.193, 'LVSV': 5.190, 'LVEF': 2.955, 'LVCO': 0.622, 'LVM': 4.146, 'RVEDV': 7.277, 'RVESV': 4.693,
             'RVSV': 6.839, 'RVEF': 3.225, 'SBP': 11.638, 'pulse': 6.619, 'BMI': 1.518, 'height': 5.743, 'weight': 4.216,
             'age': 3.738}
PAPER_AUC = {'CAD': 0.770, 'infarct': 0.817, 'hypertension': 0.746, 'diabetes': 0.813}
ED_ONLY_OK = {'LVEDV', 'LVM', 'RVEDV'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    ap.add_argument('--only', nargs='*', default=None, help='feature sets to compute; the others are kept from the existing probes.json '
                    '(same subjects and folds)')
    a = ap.parse_args()
    D = Path(a.dir)
    lab = pd.read_csv(D / 'labels.csv', dtype={'eid': str}).set_index('eid')
    h2 = np.load(D / 'feats_h2.npz', allow_pickle=True)
    vt = np.load(D / 'feats_vita.npz', allow_pickle=True)
    eid = h2['eid'].astype(str)
    assert (vt['eid'].astype(str) == eid).all()
    sets = {
        'Gaussian stats (mean, std)': h2['local_parameter mean, std'],
        'Gaussian intensity x distance histogram': h2['local_intensity x distance histogram'],
        'DINOv2 mean': h2['local_DINOv2 mean (64)'],
        'h2 layer 4, t = 1': h2['h2_t1.0_l4'], 'h2 layer 8, t = 1': h2['h2_t1.0_l8'], 'h2 layer 12, t = 1': h2['h2_t1.0_l12'],
        'h2 layer 8, t = 0.9': h2['h2_t0.9_l8'],
        'ViTa CLS': vt['vita_cls'], 'ViTa mean token': vt['vita_mean'], 'ViTa mean SAX ED': vt['vita_mean_sax_ed'],
    }
    rg = D / 'feats_h2_registers.npz'                # h2_register_features.py: the mean register token per layer
    if rg.exists():
        z = np.load(rg, allow_pickle=True)
        assert (z['eid'].astype(str) == eid).all()
        for l in (4, 8, 12):
            sets[f'h2 registers layer {l}, t = 1'] = z[f'h2_reg_t1.0_l{l}']
        sets['h2 tokens + registers layer 8, t = 1'] = np.concatenate([h2['h2_t1.0_l8'], z['h2_reg_t1.0_l8']], 1)
    keep = vt['ok'].astype(bool) & np.isin(eid, lab.index)
    eid = eid[keep]
    sets = {k: v[keep].astype(np.float64) for k, v in sets.items()}
    L = lab.loc[eid]
    print(f'{len(eid)} subjects with every feature set')
    res = {'reg': {}, 'cls': {}, 'n': int(len(eid))}
    todo = {k: v for k, v in sets.items() if not a.only or k in a.only}
    if a.only:
        res = json.loads((D / 'probes.json').read_text())
        assert res['n'] == len(eid), 'the existing probes.json is for other subjects'
    for tgt in REG:
        y = L[tgt].to_numpy(float); m = np.isfinite(y)
        folds = list(KFold(5, shuffle=True, random_state=0).split(np.flatnonzero(m)))
        res['reg'].setdefault(tgt, {}).update(mean_guess_mae=float(np.mean(np.abs(y[m] - y[m].mean()))), n=int(m.sum()))
        for name, X in todo.items():
            Xm, ym = X[m], y[m]; pred = np.zeros_like(ym)
            for tr, te in folds:
                mdl = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 5, 15))).fit(Xm[tr], ym[tr])
                pred[te] = mdl.predict(Xm[te])
            res['reg'][tgt][name] = {'mae': float(mean_absolute_error(ym, pred)), 'r2': float(r2_score(ym, pred))}
        print(tgt, {k: round(v['r2'], 3) for k, v in res['reg'][tgt].items() if isinstance(v, dict)}, flush=True)
    for tgt in CLS:
        y = L[tgt].to_numpy(float); m = np.isfinite(y); ym = y[m].astype(int)
        folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(m.sum()), ym))
        res['cls'].setdefault(tgt, {}).update(prevalence=float(ym.mean()), n=int(m.sum()))
        for name, X in todo.items():
            Xm = X[m]; prob = np.zeros(len(ym))
            for tr, te in folds:
                mdl = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=np.logspace(-4, 1, 8), cv=3, scoring='roc_auc', n_jobs=-1,
                                                                           class_weight='balanced', max_iter=3000))
                prob[te] = mdl.fit(Xm[tr], ym[tr]).predict_proba(Xm[te])[:, 1]
            res['cls'][tgt][name] = {'auc': float(roc_auc_score(ym, prob)), 'ap': float(average_precision_score(ym, prob))}
        print(tgt, {k: round(v['auc'], 3) for k, v in res['cls'][tgt].items() if isinstance(v, dict)}, flush=True)
    (D / 'probes.json').write_text(json.dumps(res, indent=1))
    names = [n for n in sets if n in res['reg'][REG[0]]]
    lines = [f'# Downstream tasks of the ViTa paper on frozen subject features ({len(eid)} subjects, 5-fold CV)', '',
             '## Regression: R^2 (MAE)', '',
             '| target | mean-guess MAE | ' + ' | '.join(names) + ' | ViTa paper MAE (fine-tuned) |',
             '|' + '---|' * (len(names) + 3)]
    for tgt in REG:
        r = res['reg'][tgt]
        lines.append(f"| {tgt}{'' if tgt in ED_ONLY_OK or tgt not in ('LVESV','LVSV','LVEF','LVCO','RVESV','RVSV','RVEF') else ' *'} | "
                     f"{r['mean_guess_mae']:.2f} | " + ' | '.join(f"{r[n]['r2']:.2f} ({r[n]['mae']:.2f})" for n in names)
                     + f" | {PAPER_MAE.get(tgt, float('nan')):.2f} |")
    lines += ['', '\\* needs end-systole; h2 and the Gaussian features see end-diastole only.', '', '## Classification: AUC (AP)', '',
              '| target | prevalence | ' + ' | '.join(names) + ' | ViTa paper AUC (fine-tuned) |', '|' + '---|' * (len(names) + 3)]
    for tgt in CLS:
        r = res['cls'][tgt]
        lines.append(f"| {tgt} | {r['prevalence']:.3f} | " + ' | '.join(f"{r[n]['auc']:.3f} ({r[n]['ap']:.3f})" for n in names)
                     + f" | {PAPER_AUC.get(tgt, float('nan')):.3f} |")
    (D / 'summary.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
