"""Cumulative recognition of the dominant components across active-learning loops (Fig. 3h; Supplementary Note 9).

For every loop k and seed s, the hierarchical ANN ensemble is retrained retrospectively on the training
formulations measured up to loop k, with the architectures and hyperparameters of the final ensemble, 100:1 UIP and
seed s (the independent testing set stays out). SHAP values of the retrained ensemble (DeepExplainer, member
average) are computed for the distinct feasible active-learning formulations, and each component's share of the
total mean |SHAP| is averaged over the seeds. Evidence e_k = share * (n_k / n_8), divided by the largest such
product among the displayed components and loops of that property; C_k = 1 - prod_{j<=k} (1 - e_j).

  python scripts/recognition_scores.py --final-members runs/hier_loop8/member_*.pt \
      --feasibility feasibility.csv --properties properties.csv --out runs/recognition
  # recompute only the scores from saved shares:
  python scripts/recognition_scores.py --shares runs/recognition/shares.csv --properties properties.csv --out ...
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from formulation_ml import attribution as AT  # noqa: E402
from formulation_ml import hierarchical as H  # noqa: E402
from formulation_ml import pipeline  # noqa: E402
from formulation_ml.components import as_matrix  # noqa: E402
from formulation_ml.data import ID, load_feasibility, load_properties  # noqa: E402

# Displayed rows of Fig. 3h (defaults; override with --features PROP=A,B,C).
FEATURES = {"sigma_u": ["MMT", "CHS", "ALG", "CAR"], "U_T": ["GLY", "CMC", "CNC", "CHS"], "kappa": ["GLY", "CMC", "Oxides"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final-members", nargs="*", default=[])
    ap.add_argument("--feasibility", default=None)
    ap.add_argument("--properties", required=True)
    ap.add_argument("--shares", default=None, help="existing shares.csv: skip retraining and SHAP")
    ap.add_argument("--loops", type=int, nargs="+", default=list(range(1, 9)))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--ratio", type=int, default=100)
    ap.add_argument("--epochs", type=int, default=10000)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--features", nargs="*", default=[], help="e.g. sigma_u=MMT,CHS,ALG,CAR")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    feats = dict(FEATURES)
    for f in args.features:
        k, v = f.split("=", 1)
        feats[k] = v.split(",")
    prop = load_properties(args.properties)
    _, train_all, _ = pipeline.prepare(None, prop, max(args.loops))

    if args.shares:
        shares = pd.read_csv(args.shares)
    else:
        fe = load_feasibility(args.feasibility) if args.feasibility else None
        cfgs = [H.load_member(p).cfg for p in args.final_members]
        explain = train_all.drop_duplicates(subset=[ID]).reset_index(drop=True)
        x = as_matrix(explain)
        rows = []
        for k in args.loops:
            fe_k, train_k, _ = pipeline.prepare(fe, prop, k)
            for s in args.seeds:
                members = [H.train_member(c, fe_k, train_k, seed=100 * s + i, ratio=args.ratio, epochs=args.epochs,
                                          max_steps=args.max_steps) for i, c in enumerate(cfgs, start=1)]
                for p in feats:
                    sv, _ = AT.deep_shap([H.HeadView(m.net, p) for m in members], x)
                    for f, v in AT.shap_shares(sv).items():
                        rows.append({"property": p, "loop": k, "seed": s, "feature": f, "share": float(v)})
                print(f"loop {k} seed {s} done", flush=True)
        shares = pd.DataFrame(rows)
        shares.to_csv(out / "shares.csv", index=False)

    mean = shares.groupby(["property", "loop", "feature"])["share"].mean()
    tables = []
    for p, fl in feats.items():
        n_train = {k: int(train_all.loc[(train_all["loop"] <= k) & np.isfinite(train_all[p]), ID].nunique())
                   for k in args.loops}
        tab = mean.loc[p].unstack("feature")
        t = AT.recognition_scores(tab, n_train, fl)
        t.insert(0, "property", p)
        tables.append(t)
    res = pd.concat(tables, ignore_index=True)
    res.to_csv(out / "recognition_scores.csv", index=False)
    print(res[res["loop"] == max(args.loops)].to_string(index=False))


if __name__ == "__main__":
    main()
