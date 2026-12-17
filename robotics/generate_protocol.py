"""Generate OT-2 protocols for a batch of film-forming mixtures (Methods, "Robotic preparation of nanocomposite films").

Reads a table of mixtures and a configuration file, writes the batch table ``<batch_sid>.samples.csv`` and calls
``matal.robot.ot2.OT2ProcGeneratorV7``, which writes one folder per protocol into ``--out``:

    <out>/<batch_sid>.samples.csv              one row per mixture: sample_sid, src{i}_sid/_frc/_mas/_vol, mass
    <out>/<proc_sid>/<proc_sid>.ot2_proc.json  Opentrons JSON protocol (schema 7), loaded in the Opentrons App
    <out>/<proc_sid>/<proc_sid>.debug.*        configs (YAML), samples, wells, steps and sources tables (CSV)
    <out>/<proc_sid>/<proc_sid>.labels.pdf     sample labels (only with --label-types; needs Ghostscript)

The mixture table is either
  * a composition table: one row per mixture, one column per component code (e.g. MMT, CMC), values = target mass
    fractions (sum 1); an optional ``sample_sid`` column keeps given IDs. Volumes follow Supplementary Note 4
    (``volumes.aliquot_volumes``: 30 mg of dry solids, 100 uL minimum, components below 50 uL dropped; the realised
    fractions are recomputed from the pipetted masses); or
  * a ready batch table with the columns ``sample_sid, src1_sid, src1_frc, src1_mas, src1_vol, ..., mass``, which is
    passed to the generator unchanged.

Configuration (YAML or JSON; see examples/config.yaml):
  batch_sid           batch ID, e.g. bEB-T100 (must start with generator.proj_code)
  total_mass_mg       dry solids per mixture (default 30)
  total_volume_ul     total volume per mixture (default generator.water_target_vol, else 4000)
  sources             component code -> {sid: <source ID>, concentration_mg_per_ml: <stock concentration>}
  generator           settings passed to OT2ProcGeneratorV7 (labware, slots, water target, delays, ...);
                      defaults in get_default_configs() of matal/robot/ot2/protocol_v7.py

Usage (from robotics/):
    python generate_protocol.py examples/compositions.csv --config examples/config.yaml --out demo_output
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))          # makes matal/ and volumes.py importable from any working directory

from volumes import aliquot_volumes    # noqa: E402

FRC_ONE = 10000                        # fractions are stored as integers x 10^4 (frc_one of the generator)
NULL_SOURCE = 'NUL-0000'               # placeholder source of unused src{i} columns


def load_config(path: Path) -> dict:
    text = path.read_text()
    if path.suffix.lower() == '.json':
        return json.loads(text)
    import yaml
    return yaml.safe_load(text)


def build_samples(compositions: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Batch table from a composition table (one src{i} block per pipetted component)."""
    from matal.utils import get_sid

    sources = cfg['sources']
    total_mass = float(cfg.get('total_mass_mg', 30))
    total_volume = float(cfg.get('total_volume_ul', cfg.get('generator', {}).get('water_target_vol') or 4000))
    max_n_srcs = int(cfg.get('max_sources_per_sample', 4))
    stocks = {code: float(s['concentration_mg_per_ml']) for code, s in sources.items()}

    comp_cols = [c for c in compositions.columns if c != 'sample_sid']
    unknown = [c for c in comp_cols if c not in sources]
    if unknown:
        raise SystemExit(f'components without an entry in "sources" of the configuration: {unknown}')

    rows = []
    for i, row in enumerate(compositions.itertuples(index=False), start=1):
        rec = row._asdict()
        fractions = {c: float(rec[c]) for c in comp_cols if pd.notna(rec[c]) and float(rec[c]) > 0}
        mix = aliquot_volumes(fractions, stocks, total_mass_mg=total_mass, total_volume_ul=total_volume)
        sid = rec.get('sample_sid')
        line = {'sample_sid': sid if isinstance(sid, str) and sid else get_sid('Sample', cfg['batch_sid'], i)}
        for k, comp in enumerate(mix['components'], start=1):
            line[f'src{k}_sid'] = sources[comp['component']]['sid']
            line[f'src{k}_frc'] = round(comp['realised_fraction'] * FRC_ONE)
            line[f'src{k}_mas'] = comp['mass_mg']
            line[f'src{k}_vol'] = comp['volume_ul']
        line['n'] = len(mix['components'])
        line['mass'] = mix['total_mass_mg']
        if abs(mix['total_mass_mg'] - total_mass) > 1e-9:
            print(f"{line['sample_sid']}: {mix['total_mass_mg']:.4f} mg of solids after rounding the volumes "
                  f"(target {total_mass:g} mg)")
        rows.append(line)

    n_cols = max([max_n_srcs] + [r['n'] for r in rows])
    out = []
    for r in rows:
        line = {'sample_sid': r['sample_sid']}
        for k in range(1, n_cols + 1):
            for f, empty in (('sid', NULL_SOURCE), ('frc', 0), ('mas', 0), ('vol', 0)):
                line[f'src{k}_{f}'] = r.get(f'src{k}_{f}', empty)
        line['mass'] = r['mass']
        line['additional_flags'] = ''
        out.append(line)
    return pd.DataFrame(out)


def generator_configs(cfg: dict, label_types: str | None) -> dict:
    gen = dict(cfg.get('generator', {}))
    gen['batch_sid'] = cfg['batch_sid']
    gen['sources'] = {s['sid']: {'concentration': f"{float(s['concentration_mg_per_ml']):g} mg/mL"}
                      for s in cfg['sources'].values()}
    if label_types is not None:
        gen['label_types'] = label_types
    gen.setdefault('label_types', '')
    return gen


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('samples', type=Path, help='composition table or batch table (CSV)')
    ap.add_argument('--config', type=Path, required=True, help='configuration (YAML or JSON)')
    ap.add_argument('--out', type=Path, required=True, help='output folder')
    ap.add_argument('--label-types', default=None,
                    help="label sheets to print, e.g. 'ot2_src,ot2_dst' (default: none; needs Ghostscript)")
    a = ap.parse_args(argv)

    warnings.simplefilter('ignore', UserWarning)
    cfg = load_config(a.config)
    table = pd.read_csv(a.samples)
    a.out.mkdir(parents=True, exist_ok=True)

    if 'src1_sid' in table.columns:
        samples = table
    else:
        samples = build_samples(table, cfg)
    samples_csv = a.out / f"{cfg['batch_sid']}.samples.csv"
    samples.to_csv(samples_csv, index=False, float_format='%.4f')
    samples = pd.read_csv(samples_csv)     # the generator reads the batch table as written

    from matal.robot.ot2 import OT2ProcGeneratorV7
    gen = OT2ProcGeneratorV7(samples, configs=generator_configs(cfg, a.label_types))
    proc_sids = gen.generate(out_dir=str(a.out))

    print(f'{len(samples)} mixtures -> {samples_csv}')
    for p in proc_sids:
        print(f'protocol {p}: {a.out / p / (p + ".ot2_proc.json")}')


if __name__ == '__main__':
    main()
