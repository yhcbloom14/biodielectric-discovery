"""Train the hierarchical ANN ensemble after active-learning loop K and evaluate it on the independent testing set
(Methods; Supplementary Notes 9 and 10).

  # hyperparameter search (Optuna TPE, five-fold CV, UIP 100:1 inside every fold) + diversity selection + retraining
  python scripts/train_hierarchical_ensemble.py --feasibility feasibility.csv --properties properties.csv \
      --max-loop 8 --out runs/hier_loop8 --n-trials 150 --storage sqlite:///runs/hier_loop8.db
  # retrain the five members of Supplementary Table 7 without a search
  python scripts/train_hierarchical_ensemble.py --feasibility feasibility.csv --properties properties.csv \
      --max-loop 8 --out runs/hier_table7 --fixed-members configs/hierarchical_members_table7.json

The protocol re-optimizes the hyperparameters after every loop: run once per loop with --max-loop 1..8.
Outputs in --out: member_<rank>.pt (+ _history.csv training-loss curves), selection.json, test_predictions.csv,
test_metrics.json (per-property and overall MRE of the ensemble mean and of the best single network).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from formulation_ml import pipeline  # noqa: E402
from formulation_ml.data import load_feasibility, load_properties  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feasibility", required=True, help="feasibility table; rows with split == test are dropped")
    ap.add_argument("--properties", required=True, help="property table with loop and split columns")
    ap.add_argument("--max-loop", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--search-space", default=str(ROOT / "configs/hierarchical_search_space.json"))
    ap.add_argument("--n-trials", type=int, default=None, help="default: n_trials of the search-space file")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--fixed-members", default=None, help="JSON with 'members': [{'cfg': {...}}, ...]; skip the search")
    ap.add_argument("--storage", default=None)
    ap.add_argument("--ratio", type=int, default=100, help="UIP virtual-to-experimental ratio")
    ap.add_argument("--epochs", type=int, default=10000)
    ap.add_argument("--max-steps", type=int, default=None, help="cap on optimizer steps (smoke tests only)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    out = Path(args.out)
    fe = load_feasibility(args.feasibility)
    prop = load_properties(args.properties)
    fe, train, test = pipeline.prepare(fe, prop, args.max_loop)
    print(f"feasibility rows {len(fe)}, training property rows {len(train)} "
          f"({train['formulation_id'].nunique()} formulations), testing rows {len(test)}", flush=True)
    sp = json.load(open(args.search_space))
    fixed = json.load(open(args.fixed_members))["members"] if args.fixed_members else None
    train_kw = {"ratio": args.ratio, "epochs": args.epochs, "max_steps": args.max_steps, "device": args.device}
    members, info = pipeline.fit_ensemble(fe, train, out, space=sp["space"], n_trials=args.n_trials or sp["n_trials"],
                                          n_folds=args.folds, k=args.k, fixed=fixed, seed=args.seed,
                                          storage=args.storage, train_kw=train_kw)
    pred, res = pipeline.evaluate(members, test)
    if len(pred):
        pred.to_csv(out / "test_predictions.csv", index=False)
    res.update({"max_loop": args.max_loop, "ratio": args.ratio, "hpo_seconds": info["hpo_seconds"],
                "final_training_seconds": info["final_training_seconds"]})
    (out / "test_metrics.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
