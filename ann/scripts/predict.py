"""Ensemble prediction for any table of formulations: mean, s.d. and prediction uncertainty (equation 1).

Input: a CSV/XLSX/Parquet table with the 19 component columns (mass fractions summing to 1) and, optionally,
formulation_id. Output: one row per input row with formulation_id (if given), n_members, <target>_mean,
<target>_sd (population s.d. over the members) and, for properties, <target>_uncertainty_pct = s.d. / mean x 100%,
plus the flag `feasible` (ensemble-mean feasibility probability >= --threshold: 0.60 for hierarchical, 0.75 for
classifier).

Kinds of weight files:
  hierarchical  member_<rank>.pt written by scripts/train_hierarchical_ensemble.py; targets FE (feasibility
                probability) and TVis, sigma_u, U_T, kappa in physical units
  classifier    state_dict .pth of the feasibility classifier; parameters from --params (a JSON with a 'params' or
                'architecture' dict, e.g. configs/feasibility_classifier_selected.json) or from <file>.json beside
                it; target p_feasible

  python scripts/predict.py --kind hierarchical --weights runs/hier_loop8/member_*.pt --input candidates.csv \
      --out pred.csv
  python scripts/predict.py --kind classifier --weights runs/classifier/member_1.pth \
      --params configs/feasibility_classifier_selected.json --input candidates.csv --out feas.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from formulation_ml import acquisition as A  # noqa: E402
from formulation_ml import classifier as C  # noqa: E402
from formulation_ml import hierarchical as H  # noqa: E402
from formulation_ml.components import as_matrix  # noqa: E402
from formulation_ml.data import ID, read_table  # noqa: E402
from formulation_ml.metrics import ensemble_columns  # noqa: E402


def run_hierarchical(paths, x, args) -> dict:
    """Columns of the hierarchical ensemble (all five heads)."""
    members = [H.load_member(p) for p in paths]
    pm = H.member_outputs(members, x)
    cols = H.summarize(pm).to_dict("series")
    cols["feasible"] = pm["FE"].mean(axis=0) >= args.threshold
    return cols


def run_classifier(paths, x, args) -> dict:
    """Columns of the classifier ensemble (feasibility probability)."""
    prob = C.predict_proba(C.load_members(paths, args.params), x)
    cols = ensemble_columns("p_feasible", prob, uncertainty=False)
    cols["feasible"] = prob.mean(axis=0) >= args.threshold
    return cols


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", choices=["hierarchical", "classifier"], required=True)
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--params", default=None, help="classifier: JSON with the network parameters of every file")
    ap.add_argument("--threshold", type=float, default=None,
                    help="feasibility threshold (default: 0.60 for hierarchical, 0.75 for classifier)")
    args = ap.parse_args(argv)
    if args.threshold is None:
        args.threshold = A.FEAS_THRESHOLD if args.kind == "hierarchical" else C.THRESHOLD

    df = read_table(args.input)
    x = as_matrix(df)
    run = {"hierarchical": run_hierarchical, "classifier": run_classifier}[args.kind]
    out = pd.DataFrame(run(args.weights, x, args))
    if ID in df.columns:
        out.insert(0, ID, df[ID].to_numpy())
    out.insert(1 if ID in df.columns else 0, "n_members", len(args.weights))
    out.to_csv(args.out, index=False)
    print(f"wrote {len(out)} rows to {args.out}")


if __name__ == "__main__":
    main()
