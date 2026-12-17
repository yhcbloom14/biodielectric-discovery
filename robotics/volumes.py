"""Aliquot volumes for one OT-2 mixture (Supplementary Note 4).

The arithmetic is that of the batch preparation used during the study; ``generate_protocol.py`` uses it to
write the ``<batch>.samples.csv`` table of a batch:

    vol_uL = round(total_mass_mg * mass_fraction / stock_mg_per_mL * 1000)
    50 uL <= vol_uL < 100 uL  -> 100 uL   (minimum pipetting volume)
    vol_uL < 50 uL            -> component dropped
    realised mass fraction    = vol_uL * stock / sum(vol_uL * stock)

Deionized water is then added up to the target volume; water volumes below the
pipette minimum (100 uL) are skipped.

Usage
-----
    python volumes.py                      # reproduces the table of Supplementary Note 4
    python volumes.py --fractions MMT=0.5 CMC=0.15 ALG=0.10 CAR=0.25 \
                      --stocks MMT=10 CMC=7.5 ALG=15 CAR=15 --mass 30 --volume 4000
"""
from __future__ import annotations

import argparse
from pathlib import Path

MIN_PIPETTE_UL = 100   # minimum pipetting volume (P1000)
DROP_BELOW_UL = 50     # volumes below 50 uL are dropped


def aliquot_volumes(fractions: dict, stocks: dict, total_mass_mg: float = 30.0,
                    total_volume_ul: float = 4000.0) -> dict:
    """Return per-component volumes (uL), masses (mg), realised fractions and the water volume."""
    rows = []
    for name, frac in fractions.items():
        if frac <= 0:
            continue
        conc = float(stocks[name])                       # mg/mL
        vol = round(total_mass_mg * frac / conc * 1000)  # uL
        if vol < MIN_PIPETTE_UL:
            vol = MIN_PIPETTE_UL if vol >= DROP_BELOW_UL else 0
        if vol > 0:
            rows.append(dict(component=name, stock_mg_per_ml=conc, target_fraction=frac,
                             volume_ul=vol, mass_mg=vol / 1000 * conc))
    mass_now = sum(r['mass_mg'] for r in rows)
    for r in rows:
        r['realised_fraction'] = r['mass_mg'] / mass_now
    solids_ul = sum(r['volume_ul'] for r in rows)
    water_ul = total_volume_ul - solids_ul
    if water_ul < MIN_PIPETTE_UL:
        water_ul = 0
    return dict(components=rows, total_mass_mg=mass_now, stock_volume_ul=solids_ul,
                water_ul=water_ul, total_volume_ul=solids_ul + water_ul)


def _pairs(items):
    out = {}
    for it in items or []:
        k, v = it.split('=')
        out[k.strip()] = float(v)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--fractions', nargs='*', help='NAME=mass_fraction (sum 1)')
    ap.add_argument('--stocks', nargs='*', help='NAME=stock concentration (mg/mL)')
    ap.add_argument('--config', help='YAML file with ot2.stock_concentrations_mg_per_ml')
    ap.add_argument('--mass', type=float, default=30.0, help='dry solids per mixture (mg)')
    ap.add_argument('--volume', type=float, default=4000.0, help='total volume per mixture (uL)')
    a = ap.parse_args()

    stocks = {}
    if a.config:
        import yaml
        cfg = yaml.safe_load(Path(a.config).read_text())
        stocks.update(cfg['ot2']['stock_concentrations_mg_per_ml'])
    stocks.update(_pairs(a.stocks))
    fractions = _pairs(a.fractions)
    if not fractions:   # Supplementary Note 4 example
        fractions = {'MMT': 0.50, 'CMC': 0.15, 'ALG': 0.10, 'CAR': 0.25}
        stocks = {**{'MMT': 10.0, 'CMC': 7.5, 'ALG': 15.0, 'CAR': 15.0}, **stocks}

    res = aliquot_volumes(fractions, stocks, a.mass, a.volume)
    print(f"{'Component':<10}{'Stock (mg/mL)':>15}{'Mass (mg)':>12}{'Volume (mL)':>13}")
    for r in res['components']:
        print(f"{r['component']:<10}{r['stock_mg_per_ml']:>15.2f}{r['mass_mg']:>12.2f}{r['volume_ul'] / 1000:>13.2f}")
    print(f"{'Total':<10}{'-':>15}{res['total_mass_mg']:>12.2f}{res['stock_volume_ul'] / 1000:>13.2f}")
    print(f"{'Water':<10}{'-':>15}{'-':>12}{res['water_ul'] / 1000:>13.2f}")


if __name__ == '__main__':
    main()
