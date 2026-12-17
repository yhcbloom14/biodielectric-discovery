"""Augmentation-ratio and ensemble-averaging study (Fig. 3g; Supplementary Note 10; Supplementary Fig. 19).

For every virtual-to-experimental ratio (0, 10, 100, 1000) and every loop K (1-8), the full protocol of
scripts/train_hierarchical_ensemble.py is run (hyperparameter search with UIP at that ratio inside every fold,
diversity selection, retraining) and the overall test MRE of the ensemble mean and of the best single network, and
the wall time of the search and training, are recorded.

  python scripts/uip_ratio_study.py --feasibility feasibility.csv --properties properties.csv --out runs/uip_study
  # cheaper variant with the fixed members of Supplementary Table 7 (no search):
  python scripts/uip_ratio_study.py ... --fixed-members configs/hierarchical_members_table7.json

Writes <out>/summary.csv (ratio, loop, MREs, seconds) and one sub-folder per (ratio, loop).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from formulation_ml import pipeline  # noqa: E402
from formulation_ml.data import PROPERTIES, load_feasibility, load_properties  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feasibility", required=True)
    ap.add_argument("--properties", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ratios", type=int, nargs="+", default=[0, 10, 100, 1000])
    ap.add_argument("--loops", type=int, nargs="+", default=list(range(1, 9)))
    ap.add_argument("--search-space", default=str(ROOT / "configs/hierarchical_search_space.json"))
    ap.add_argument("--n-trials", type=int, default=None)
    ap.add_argument("--fixed-members", default=None)
    ap.add_argument("--epochs", type=int, default=10000)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    fe_all = load_feasibility(args.feasibility)
    prop = load_properties(args.properties)
    sp = json.load(open(args.search_space))
    fixed = json.load(open(args.fixed_members))["members"] if args.fixed_members else None
    rows = []
    for ratio in args.ratios:
        for loop in args.loops:
            fe, train, test = pipeline.prepare(fe_all, prop, loop)
            out = Path(args.out) / f"ratio{ratio}_loop{loop}"
            kw = {"ratio": ratio, "epochs": args.epochs, "max_steps": args.max_steps, "device": args.device}
            members, info = pipeline.fit_ensemble(fe, train, out, space=sp["space"],
                                                  n_trials=args.n_trials or sp["n_trials"], fixed=fixed,
                                                  seed=args.seed, train_kw=kw)
            _, res = pipeline.evaluate(members, test)
            row = {"ratio": ratio, "loop": loop, "n_train_formulations": info["n_train_formulations"],
                   "hpo_seconds": info["hpo_seconds"], "training_seconds": info["final_training_seconds"]}
            for which in ("ensemble", "best_single"):
                for p in list(PROPERTIES) + ["overall"]:
                    row[f"mre_{which}_{p}"] = res.get(which, {}).get(p)
            rows.append(row)
            pd.DataFrame(rows).to_csv(Path(args.out) / "summary.csv", index=False)
            print(row, flush=True)


if __name__ == "__main__":
    main()
