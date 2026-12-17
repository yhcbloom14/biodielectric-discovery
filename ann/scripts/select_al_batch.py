"""Select the formulations of one active-learning loop (Methods equation 3; Supplementary Note 9; Supplementary
Table 6).

  python scripts/select_al_batch.py --members runs/hier_loop2/member_*.pt --existing properties.csv \
      --loop 3 --n-iters 100000000 --out loop3_batch.csv

Stage 1 (loops 1-2): one distance-only search shared by the three objectives (loop 1 has no earlier formulations;
from loop 2 the distance to the earlier formulations enters D). Stages 2-3: one search per objective (sigma_u, U_T,
kappa) with the exponents of configs/acquisition_schedule.json and the mechanical constraint (predicted sigma_u >
30 MPa or U_T > 5 MJ m-3); the three sets are concatenated. --reserve adds 10-15% reserves per objective.
The independent testing set (32 formulations, set aside before active learning) is selected the same way:
  python scripts/select_al_batch.py --members ... --loop 1 --n-select 32 --out test_set.csv
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from formulation_ml import acquisition as A  # noqa: E402
from formulation_ml import hierarchical as H  # noqa: E402
from formulation_ml.components import COMPONENTS, as_matrix  # noqa: E402
from formulation_ml.data import read_table  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--members", nargs="+", required=True, help="hierarchical member_<rank>.pt files")
    ap.add_argument("--existing", nargs="*", default=[], help="tables of formulations sampled in earlier loops")
    ap.add_argument("--loop", type=int, required=True)
    ap.add_argument("--schedule", default=str(ROOT / "configs/acquisition_schedule.json"))
    ap.add_argument("--n-select", type=int, default=None, help="override the schedule (Stage 1 or test-set selection)")
    ap.add_argument("--reserve", type=float, default=0.0, help="extra fraction selected as reserves (0.10-0.15)")
    ap.add_argument("--n-iters", type=int, default=1_000_000, help="Monte Carlo iterations per search (paper: 1e8)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sched = json.load(open(args.schedule))
    loop = sched["loops"][str(args.loop)]
    members = [H.load_member(p) for p in args.members]
    existing = np.concatenate([as_matrix(read_table(p)) for p in args.existing]) if args.existing else None
    if args.loop == 1 and existing is not None:
        print("note: loop 1 ignores --existing (equations S2-S3)")
        existing = None
    mech = sched["mechanical_constraint"]
    constraint = args.loop >= int(mech["from_loop"])
    rng = np.random.default_rng(args.seed)
    frames = []
    if loop["shared"]:
        targets = [(None, (1, 0, 0), args.n_select or loop["n_select"])]
    else:
        targets = [(p, tuple(loop["exponents"][p]), args.n_select or loop["n_select"][p]) for p in ("sigma_u", "U_T", "kappa")]
    for prop, ex, n_sel in targets:
        n_sel = int(math.ceil(n_sel * (1.0 + args.reserve)))
        stream = A.al_stream(members, prop, ex, rng, mechanical_constraint=constraint,
                             feas_threshold=float(sched["feasibility_threshold"]),
                             sigma_u_min=float(mech["sigma_u_gt_MPa"]), u_t_min=float(mech["U_T_gt_MJ_m3"]))
        res = A.monte_carlo_select(stream, n_sel, args.n_iters, existing=existing, n_exp=ex[0], rng=rng, progress=True)
        df = pd.DataFrame(res["x"], columns=list(COMPONENTS))
        df.insert(0, "objective", prop or "shared")
        df.insert(1, "rank", np.arange(1, len(df) + 1))
        df.insert(2, "score", res["score"])
        df.insert(3, "D", res["D"])
        for k, v in res["extra"].items():
            df[k] = v
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out.insert(0, "loop", args.loop)
    out.to_csv(args.out, index=False)
    print(f"wrote {len(out)} formulations to {args.out}")


if __name__ == "__main__":
    main()
