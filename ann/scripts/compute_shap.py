"""SHAP attributions and Spearman rank correlations (Fig. 4a; Supplementary Figs. 11 and 21; Supplementary Note 12).

  # property heads of the hierarchical ensemble, explained over the distinct feasible active-learning formulations
  python scripts/compute_shap.py --kind hierarchical --members runs/hier_loop8/member_*.pt \
      --explain properties.csv --split train --out runs/shap
  # feasibility classifier, explained over the feasibility dataset
  python scripts/compute_shap.py --kind classifier --members runs/classifier/member_*.pth \
      --explain feasibility.csv --out runs/shap_classifier

Outputs per target: shap_<target>.npz (member-averaged raw SHAP, loadings, formulation ids), shap19_<target>.csv
(19 components, normalized by the largest |SHAP|), spearman19_<target>.csv and, for sigma_u and U_T, the nine
features of Fig. 4a with grouped oxides (shap9_<target>.csv, spearman9_<target>.csv).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from formulation_ml import attribution as AT  # noqa: E402
from formulation_ml import classifier as C  # noqa: E402
from formulation_ml import hierarchical as H  # noqa: E402
from formulation_ml.components import COMPONENTS, as_matrix  # noqa: E402
from formulation_ml.data import ID, read_table  # noqa: E402


def write(out: Path, target: str, sv: np.ndarray, x: np.ndarray, ids, nine: bool):
    np.savez_compressed(out / f"shap_{target}.npz", shap=sv, x=x, ids=np.asarray(ids, dtype=str),
                        components=np.array(COMPONENTS))
    norm19 = AT.normalize_max_abs(sv)
    pd.DataFrame(norm19, columns=list(COMPONENTS)).assign(**{ID: ids}).to_csv(out / f"shap19_{target}.csv", index=False)
    AT.spearman_table(x, norm19, COMPONENTS).to_csv(out / f"spearman19_{target}.csv", index=False)
    if nine:
        g, gx = AT.group_features(sv, x)
        norm9 = AT.normalize_max_abs(g)
        pd.DataFrame(norm9, columns=list(AT.FIG4A_FEATURES)).assign(**{ID: ids}).to_csv(out / f"shap9_{target}.csv", index=False)
        AT.spearman_table(gx, norm9, AT.FIG4A_FEATURES).to_csv(out / f"spearman9_{target}.csv", index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", choices=["hierarchical", "classifier"], required=True)
    ap.add_argument("--members", nargs="+", required=True)
    ap.add_argument("--explain", required=True, help="table of formulations to explain")
    ap.add_argument("--split", default=None, help="keep rows with this split value (e.g. train)")
    ap.add_argument("--targets", nargs="+", default=["sigma_u", "U_T", "kappa"])
    ap.add_argument("--background", type=int, default=AT.BACKGROUND_SIZE)
    ap.add_argument("--seed", type=int, default=AT.BACKGROUND_SEED)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = read_table(args.explain)
    if args.split:
        df = df[df["split"].astype(str) == args.split]
    df = df.drop_duplicates(subset=[ID]).reset_index(drop=True)      # one row per distinct formulation
    x = as_matrix(df)
    ids = df[ID].astype(str).to_numpy()
    if args.kind == "classifier":
        sv, _ = AT.deep_shap(C.load_members(args.members), x, args.background, args.seed)
        write(out, "feasibility_logit", sv, x, ids, nine=False)
    else:
        members = [H.load_member(p) for p in args.members]
        for t in args.targets:
            sv, _ = AT.deep_shap([H.HeadView(m.net, t) for m in members], x, args.background, args.seed)
            write(out, t, sv, x, ids, nine=t in ("sigma_u", "U_T"))
    print(f"explained {len(x)} formulations; outputs in {out}")


if __name__ == "__main__":
    main()
