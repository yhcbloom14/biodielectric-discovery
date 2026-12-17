"""Select a feasibility-screening batch by Monte Carlo replacement (Supplementary Note 2).

  # diversity-driven exploration, equations (S1)-(S3)
  python scripts/select_screening_batch.py --mode diversity --n-select 105 --n-iters 1000000 --out batch.csv
  # uncertainty-based refinement, equations (S4)-(S5), with the initial classifier ensemble
  python scripts/select_screening_batch.py --mode refinement --classifier runs/classifier_initial/member_*.pth \
      --n-select 105 --n-iters 1000000 --out batch.csv

Constraints applied here: up to --max-components components, each >= --min-frac, each <= --max-frac. The
liquid-handling constraints of Supplementary Note 4 are not encoded; add them through acquisition.diversity_stream's
filter_fn if needed.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from formulation_ml import acquisition as A  # noqa: E402
from formulation_ml import classifier as C  # noqa: E402
from formulation_ml.components import COMPONENTS, as_matrix  # noqa: E402
from formulation_ml.data import read_table  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["diversity", "refinement"], required=True)
    ap.add_argument("--classifier", nargs="*", default=[], help="member_<k>.pth files (with member_<k>.json beside)")
    ap.add_argument("--existing", default=None, help="optional table of formulations already screened; their "
                    "distance then also enters D (not part of equations S2-S5)")
    ap.add_argument("--n-select", type=int, required=True)
    ap.add_argument("--n-iters", type=int, default=1_000_000)
    ap.add_argument("--max-components", type=int, default=4)
    ap.add_argument("--min-frac", type=float, default=0.02)
    ap.add_argument("--max-frac", type=float, default=0.80)
    ap.add_argument("--require-structural", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    kw = dict(max_components=args.max_components, min_frac=args.min_frac, require_structural=args.require_structural)
    cap = (lambda x: x.max(axis=1) <= args.max_frac + 1e-12)
    if args.mode == "diversity":
        stream = A.diversity_stream(rng, filter_fn=cap, **kw)
    else:
        if not args.classifier:
            ap.error("--mode refinement needs --classifier")
        stream = A.refinement_stream(C.load_members(args.classifier), rng, filter_fn=cap, **kw)
    existing = None
    if args.existing:
        existing = as_matrix(read_table(args.existing))
    res = A.monte_carlo_select(stream, args.n_select, args.n_iters, existing=existing, rng=rng, progress=True)
    df = pd.DataFrame(res["x"], columns=list(COMPONENTS))
    df.insert(0, "score", res["score"])
    df.insert(1, "D", res["D"])
    df.insert(2, "factor", res["factor"])
    for k, v in res["extra"].items():
        df[k] = v
    df.to_csv(args.out, index=False)
    print(f"wrote {len(df)} formulations to {args.out}")


if __name__ == "__main__":
    main()
