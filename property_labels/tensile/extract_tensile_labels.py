"""Tensile property labels (sigma_u, U_T) from Bluehill Universal CSV exports (Supplementary Note 7).

One export file per formulation (e.g. ``bES-JA3F.csv``) holds the specimens of that formulation:
a "Results Table 1" block (one row per specimen, with its label and thickness) followed by one
raw-data block per specimen (Time, Displacement, Tensile strain, Force, Tensile stress,
Tensile displacement). Stress is the engineering stress computed by Bluehill from the entered
width and thickness; strain is crosshead displacement over the initial grip separation, in %.

For every specimen the pipeline of ``stress_strain.process`` is applied (truncate at the last
non-positive force, downsample to 160 points keeping the maximum, remove the initial slack,
sigma_u = maximum stress, U_T = trapezoidal area / 100 in MJ m^-3). Specimens whose Bluehill
label starts with "X" are treated as excluded. The formulation label is the mean of the valid
specimens (Supplementary Note 7).

Usage:
    python extract_tensile_labels.py RAW_DIR [RAW_DIR ...] --out labels_dir
writes labels_dir/specimens.csv and labels_dir/formulations.csv.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import stress_strain as SS


def scan(raw_dirs, pattern='*.csv'):
    rows = []
    for d in raw_dirs:
        for f in sorted(Path(d).glob(pattern)):
            _, res = SS.read_results_table(f)
            labels = list(res['Specimen'].astype(str)) if len(res) else []
            for j, chunk in enumerate(SS.get_dfs(f)):
                curve = SS.specimen_curve(chunk)
                label = labels[j] if j < len(labels) else ''
                r = dict(folder=str(d), file=f.name, formulation=f.stem, specimen=j + 1, label=label,
                         excluded=label.upper().startswith('X'),
                         thickness_mm=float(res.iloc[j]['Thickness']) if len(res) > j and 'Thickness' in res else np.nan)
                if len(curve) >= 10:
                    P = SS.process(curve)
                    r.update(sigma_u_MPa=P['sigma_u'], U_T_MJ_m3=P['ut'], strain_end_pct=P['eps_end'],
                             n_points_raw=len(curve))
                else:
                    r.update(excluded=True, note='fewer than 10 data points')
                rows.append(r)
    return pd.DataFrame(rows)


def formulation_table(sp: pd.DataFrame) -> pd.DataFrame:
    v = sp[~sp.excluded & sp.sigma_u_MPa.notna()]
    g = v.groupby('formulation')
    out = pd.DataFrame({
        'n_valid': g.size(),
        'sigma_u_MPa_mean': g.sigma_u_MPa.mean(), 'sigma_u_MPa_sd': g.sigma_u_MPa.std(ddof=1),
        'U_T_MJ_m3_mean': g.U_T_MJ_m3.mean(), 'U_T_MJ_m3_sd': g.U_T_MJ_m3.std(ddof=1),
    }).reset_index()
    out['meets_min_3_valid'] = out.n_valid >= 3
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('raw_dirs', nargs='+', help='folders with Bluehill CSV exports, one file per formulation')
    ap.add_argument('--pattern', default='*.csv', help='file glob inside each folder (default: *.csv)')
    ap.add_argument('--out', default='tensile_labels', help='output folder')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sp = scan(a.raw_dirs, a.pattern)
    sp.to_csv(out / 'specimens.csv', index=False)
    fm = formulation_table(sp)
    fm.to_csv(out / 'formulations.csv', index=False)
    print(f'{len(sp)} specimens, {len(fm)} formulations -> {out}/')


if __name__ == '__main__':
    main()
