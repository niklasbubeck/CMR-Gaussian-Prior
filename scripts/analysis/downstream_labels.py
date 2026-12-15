"""Downstream labels of the ViTa paper (Zhang et al., MedIA 2025) for a list of subjects, from the UK Biobank tables
(one CSV per field instance, rows aligned with eid.csv):

  SA phenotypes (imaging visit, instance 2): LVEDV LVESV LVSV LVEF LVCO LVM RVEDV RVESV RVSV RVEF (fields 24100-24109)
  physiological / anthropometric (instance 2 where it exists): systolic BP (4080), pulse rate (102), BMI (21001),
    height (50), weight (21002); age at recruitment (21003-0.0); sex (31-0.0)
  diseases (ICD-10, field 41270, any array index), codes as in the paper's appendix F: CAD, infarct, stroke,
    hypertension, diabetes

    python scripts/analysis/downstream_labels.py --subjects ids.txt --out labels.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

T = Path('/path/to/ukbb/tabular')
SA = {'LVEDV': 24100, 'LVESV': 24101, 'LVSV': 24102, 'LVEF': 24103, 'LVCO': 24104, 'LVM': 24105,
      'RVEDV': 24106, 'RVESV': 24107, 'RVSV': 24108, 'RVEF': 24109}
PHYS = {'SBP': '4080-2.0', 'pulse': '102-2.0', 'BMI': '21001-2.0', 'height': '50-2.0', 'weight': '21002-2.0',
        'age': '21003-0.0', 'sex': '31-0.0'}
ICD = {
    'CAD': 'I200 I201 I208 I209 I220 I221 I228 I229 I210 I211 I212 I213 I214 I219 I240 I248 I249 I250 I251 I252 I253 I254 '
           'I255 I256 I258 I259',
    'infarct': 'I210 I211 I212 I213 I214 I219 I252',
    'stroke': 'I630 I631 I632 I633 I634 I635 I636 I638 I639',
    'hypertension': 'I10 I110 I119 I120 I129 I130 I131 I132 I139 I150 I151 I152 I158 I159',
    'diabetes': ' '.join([f'E10{i}' for i in range(10)] + [f'E11{i}' for i in range(10)] + [f'E12{i}' for i in range(10)]
                         + [f'E13{i}' for i in range(10)] + [f'E14{i}' for i in range(10)]),
}


def column(path: Path, rows: np.ndarray):
    s = pd.read_csv(path, usecols=[0], dtype=str, na_values=['NA']).iloc[:, 0].to_numpy()
    return s[rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--subjects', required=True, help='text file, one eid per line')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    sids = [s.strip() for s in open(a.subjects) if s.strip()]
    eid = pd.read_csv(T / 'phenos' / 'eid.csv', dtype=str).iloc[:, 0].to_numpy()
    pos = {e: i for i, e in enumerate(eid)}
    keep = [s for s in sids if s in pos]
    rows = np.array([pos[s] for s in keep])
    df = pd.DataFrame({'eid': keep})
    for k, f in SA.items():
        df[k] = pd.to_numeric(column(T / 'phenos' / f'{f}-2.0.csv', rows), errors='coerce')
    for k, f in PHYS.items():
        df[k] = pd.to_numeric(column(T / 'phenos' / f'{f}.csv', rows), errors='coerce')
    deid = pd.read_csv(T / 'diagnoses' / 'eid.csv', dtype=str).iloc[:, 0].to_numpy() if (T / 'diagnoses' / 'eid.csv').exists() else eid
    dpos = {e: i for i, e in enumerate(deid)}
    drows = np.array([dpos.get(s, -1) for s in keep])
    codes = [set() for _ in keep]
    for f in sorted((T / 'diagnoses').glob('41270-0.*.csv')):
        col = pd.read_csv(f, usecols=[0], dtype=str).iloc[:, 0].to_numpy()
        for j, r in enumerate(drows):
            if r >= 0 and isinstance(col[r], str):
                codes[j].add(col[r])
    for k, cs in ICD.items():
        cs = set(cs.split())
        df[k] = [int(bool(c & cs)) for c in codes]
    df.to_csv(a.out, index=False)
    print(df.describe(include='all').T[['count', 'mean']].to_string())


if __name__ == '__main__':
    main()
