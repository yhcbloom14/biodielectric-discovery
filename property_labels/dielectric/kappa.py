"""Dielectric constant (kappa) from impedance spectra (Methods; Supplementary Note 7, Eqs. S10-S11).

    C*(w) = 1 / [j w Z*(w)] = C'(w) - j C''(w),   w = 2 pi f
    eps'(w) = C'(w) d / (eps0 A),  eps''(w) = C''(w) d / (eps0 A),  tan(delta) = eps'' / eps'

d is the measured film thickness and A the electrode area. kappa is eps' at the reporting
frequency (100 kHz). No series-resistance, open or short correction is applied. One spectrum is
recorded on each of three independently prepared films of a formulation; the per-film kappa values
are averaged to give one label per formulation.

Input spectra (one file per film):
  --format nova   Autolab NOVA export (.xlsx, .csv or ';'-separated .txt) with columns
                  "Frequency (Hz)", "Z' (Ω)", "-Z'' (Ω)"
  --format robot  CSV written by the automated stage (Index, Frequency, H_Real, H_Imaginary, ...),
                  where H_Real = Z' and H_Imaginary = -Z'' (both positive for a capacitive film)
Thickness table: CSV with columns  spectrum (file stem; one row per film), formulation
(formulation/sample ID), thickness_um. A column named film, as in older tables, is read as the
formulation.

Usage:
    python kappa.py SPECTRA_DIR --thickness thickness.csv --format nova --area-cm2 1.0 --out kappa_out
writes kappa_out/spectra/<stem>.csv (C', C'', eps', eps'', tan delta per frequency),
kappa_out/films.csv (kappa and tan delta per film) and kappa_out/formulations.csv (number of films,
mean and s.d. of kappa per formulation).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

EPS0 = 8.8541878128e-12  # F/m

FORMATS = {
    'nova': ("Frequency (Hz)", "Z' (Ω)", "-Z'' (Ω)"),
    'robot': ("Frequency", "H_Real", "H_Imaginary"),
}


def read_spectrum(path: Path, fmt: str) -> pd.DataFrame:
    fcol, rcol, mxcol = FORMATS[fmt]
    if path.suffix.lower() in ('.xlsx', '.xls'):
        d = pd.read_excel(path)
    elif path.suffix.lower() == '.txt':
        d = pd.read_csv(path, sep=';')
    else:
        d = pd.read_csv(path)
    d.columns = [str(c).strip() for c in d.columns]
    f = pd.to_numeric(d[fcol], errors='coerce').to_numpy(float)
    zr = pd.to_numeric(d[rcol], errors='coerce').to_numpy(float)
    mzi = pd.to_numeric(d[mxcol], errors='coerce').to_numpy(float)
    ok = np.isfinite(f) & np.isfinite(zr) & np.isfinite(mzi)
    return pd.DataFrame({'frequency_Hz': f[ok], 'Z_real_ohm': zr[ok], 'minus_Z_imag_ohm': mzi[ok]})


def permittivity(spec: pd.DataFrame, thickness_um: float, area_cm2: float) -> pd.DataFrame:
    w = 2 * np.pi * spec.frequency_Hz.to_numpy()
    z = spec.Z_real_ohm.to_numpy() - 1j * spec.minus_Z_imag_ohm.to_numpy()   # Z* = Z' + j Z''
    c = 1.0 / (1j * w * z)                                                     # C* = C' - j C''
    d_m, a_m2 = thickness_um * 1e-6, area_cm2 * 1e-4
    out = spec.copy()
    out['C_real_F'] = c.real
    out['C_imag_F'] = -c.imag
    out['eps_real'] = out.C_real_F * d_m / (EPS0 * a_m2)
    out['eps_imag'] = out.C_imag_F * d_m / (EPS0 * a_m2)
    out['tan_delta'] = out.eps_imag / out.eps_real
    return out.sort_values('frequency_Hz', ascending=False).reset_index(drop=True)


def value_at(df: pd.DataFrame, f_hz: float, rel_tol: float = 0.02, col: str = 'eps_real') -> float:
    """Value at the recorded frequency closest to f_hz (no interpolation); NaN if none within rel_tol."""
    i = (df.frequency_Hz - f_hz).abs().idxmin()
    if abs(df.frequency_Hz[i] - f_hz) > rel_tol * f_hz:
        return float('nan')
    return float(df.loc[i, col])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('spectra_dir')
    ap.add_argument('--thickness', required=True, help='CSV: spectrum, formulation, thickness_um')
    ap.add_argument('--format', choices=sorted(FORMATS), default='nova')
    ap.add_argument('--area-cm2', type=float, default=1.0, help='electrode area (Methods: 1 cm x 1 cm)')
    ap.add_argument('--report-hz', type=float, nargs='*', default=[1e5],
                    help='reporting frequencies; the first is kappa (default 100 kHz)')
    ap.add_argument('--out', default='kappa_out')
    a = ap.parse_args()

    out = Path(a.out)
    (out / 'spectra').mkdir(parents=True, exist_ok=True)
    th = pd.read_csv(a.thickness)
    if 'formulation' not in th.columns and 'film' in th.columns:
        th = th.rename(columns={'film': 'formulation'})   # older tables named the formulation column "film"
    th['spectrum'] = th['spectrum'].astype(str)
    rows = []
    for _, t in th.iterrows():
        hits = [p for p in Path(a.spectra_dir).iterdir() if p.stem == t.spectrum and p.is_file()]
        if not hits:
            print(f'missing spectrum for {t.spectrum}')
            continue
        df = permittivity(read_spectrum(hits[0], a.format), float(t.thickness_um), a.area_cm2)
        df.to_csv(out / 'spectra' / f'{t.spectrum}.csv', index=False)
        r = dict(spectrum=t.spectrum, formulation=t.formulation, thickness_um=float(t.thickness_um),
                 area_cm2=a.area_cm2)
        for f in a.report_hz:
            r[f'kappa_{f:g}Hz'] = value_at(df, f)
            r[f'tan_delta_{f:g}Hz'] = value_at(df, f, col='tan_delta')
        rows.append(r)
    films = pd.DataFrame(rows)                      # one row per film (one spectrum each)
    films.to_csv(out / 'films.csv', index=False)
    k = f'kappa_{a.report_hz[0]:g}Hz'
    form = films.groupby('formulation')[k].agg(['count', 'mean', 'std']).reset_index()
    form.columns = ['formulation', 'n_films', f'{k}_mean', f'{k}_sd']
    form.to_csv(out / 'formulations.csv', index=False)
    print(f'{len(films)} films, {len(form)} formulations -> {out}/')


if __name__ == '__main__':
    main()
