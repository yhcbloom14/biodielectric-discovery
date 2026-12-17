"""Train and evaluate the ANN classifier ensemble for film feasibility (Methods; Supplementary Note 2).

  python scripts/train_feasibility_classifier.py --data feasibility.csv --out runs/classifier --n-trials 200
  # initial ensemble on the diversity-driven exploration only (used to select the refinement batch):
  python scripts/train_feasibility_classifier.py --data feasibility.csv --only-stage exploration --test-fraction 0 \
      --out runs/classifier_initial
  # retrain the selected configuration of Supplementary Note 2 without a search:
  python scripts/train_feasibility_classifier.py --data feasibility.csv --fixed configs/feasibility_classifier_selected.json

Writes split.csv, member_<k>.pth + member_<k>.json (state_dict and hyperparameters), members.json and
test_metrics.json (accuracy, class-specific precision/recall/F1 and confusion counts of the ensemble mean at 0.75).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from formulation_ml import classifier as C  # noqa: E402
from formulation_ml.components import COMPONENTS  # noqa: E402
from formulation_ml.data import FEASIBLE, ID, load_feasibility, random_split  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="feasibility table (CSV/XLSX)")
    ap.add_argument("--sheet", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only-stage", default=None, help="keep rows with this value in the 'stage' column")
    ap.add_argument("--test-fraction", type=float, default=0.10)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--n-trials", type=int, default=200)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--k", type=int, default=5, help="ensemble size (configurations with the highest CV F1)")
    ap.add_argument("--threshold", type=float, default=C.THRESHOLD)
    ap.add_argument("--search-space", default=str(ROOT / "configs/feasibility_classifier_search_space.json"))
    ap.add_argument("--storage", default=None, help="optuna storage URL, e.g. sqlite:///classifier.db")
    ap.add_argument("--fixed", nargs="*", default=None, help="JSON files with a 'params' dict; skip the search")
    ap.add_argument("--seed", type=int, default=0, help="search and CV seed")
    ap.add_argument("--max-epochs", type=int, default=None, help="cap on epochs (smoke tests only)")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = load_feasibility(args.data, args.sheet)
    if args.only_stage:
        df = df[df["stage"].astype(str) == args.only_stage].reset_index(drop=True)
    if "split" not in df.columns:
        df["split"] = df[ID].astype(str).map(random_split(df[ID], args.test_fraction, args.split_seed))
    df[[ID, "split"]].to_csv(out / "split.csv", index=False)
    tr, te = df[df["split"] == "train"], df[df["split"] == "test"]
    x_tr, y_tr = tr[list(COMPONENTS)].to_numpy(float), tr[FEASIBLE].to_numpy(int)
    print(f"train {len(tr)} ({int(y_tr.sum())} feasible), test {len(te)}", flush=True)

    if args.fixed:
        configs = [{"number": None, "f1": None, "params": json.load(open(p))["params"]} for p in args.fixed]
    else:
        space = json.load(open(args.search_space))["space"]
        study = C.run_hpo(x_tr, y_tr, space, args.n_trials, storage=args.storage, seed=args.seed,
                          n_folds=args.folds, threshold=args.threshold, max_epochs=args.max_epochs)
        configs = C.top_configs(study, args.k)

    models = []
    for i, c in enumerate(configs, start=1):
        m = C.train_classifier(x_tr, y_tr, c["params"], seed=1, max_epochs=args.max_epochs)
        torch.save(m.state_dict(), out / f"member_{i}.pth")
        json.dump({"params": c["params"], "trial": c["number"], "cv_f1": c["f1"]}, open(out / f"member_{i}.json", "w"), indent=1)
        models.append(m)
    json.dump(configs, open(out / "members.json", "w"), indent=1, default=str)

    if len(te):
        x_te, y_te = te[list(COMPONENTS)].to_numpy(float), te[FEASIBLE].to_numpy(int)
        flag, mean, var = C.classify(models, x_te, args.threshold)
        res = {"threshold": args.threshold, "n_members": len(models),
               "ensemble": C.binary_metrics(y_te, flag.astype(int)),
               "members": [C.binary_metrics(y_te, (C.predict_proba([m], x_te)[0] >= args.threshold).astype(int))
                           for m in models]}
        json.dump(res, open(out / "test_metrics.json", "w"), indent=1)
        print(json.dumps(res["ensemble"], indent=1))


if __name__ == "__main__":
    main()
