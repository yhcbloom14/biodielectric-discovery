"""Formulation-space and design-space counts (Supplementary Notes 3, 9 and 14; Supplementary Fig. 6).

  python scripts/count_spaces.py                      # closed-form counts, seconds
  python scripts/count_spaces.py --members runs/hier_loop8/member_*.pt --enumerate-grid 0.02
      # also counts the grid formulations predicted to be feasible (mean probability >= 0.60); this evaluates
      # the 7.26e7 formulations of the 2 wt.% grid (about 10 min on a laptop CPU). The formulations predicted to
      # be feasible formed the pool of the sampling comparison (Supplementary Note 11; scripts/sampling_benchmark.py).

Prints and writes JSON (--out).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from formulation_ml import components as K  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--members", nargs="*", default=[], help="hierarchical member files for the feasible count")
    ap.add_argument("--enumerate-grid", type=float, default=None, help="grid step for the predicted-feasible count")
    ap.add_argument("--require-structural", action="store_true", help="grid enumeration: at least one clay or biopolymer")
    ap.add_argument("--threshold", type=float, default=0.60)
    ap.add_argument("--n-feasible", type=float, default=7.73e6, help="predicted-feasible formulations on the 2 wt.%% grid "
                    "(Supplementary Note 14) used for the design-space product when not enumerated")
    ap.add_argument("--sims", type=int, default=39)
    ap.add_argument("--sim-minutes", type=float, default=111.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    res: dict = {}
    # Supplementary Note 3, equation (S6), and Supplementary Fig. 6
    res["note3_per_n_components_2wt"] = {n: K.count_formulations(n, step=0.02) for n in range(1, 8)}
    res["note3_up_to_4_components_2wt"] = K.count_formulation_space(4, step=0.02)
    # Supplementary Note 9: 1 wt.% resolution, >= 2 wt.% each, up to 4 components, >= 1 clay or biopolymer
    res["note9_1wt_structural"] = K.count_formulation_space(4, step=0.01, min_frac=0.02, require_structural=True)
    res["note9_1wt_any"] = K.count_formulation_space(4, step=0.01, min_frac=0.02)
    # Supplementary Note 14
    lay = K.idc_layouts()
    pairs = sorted({(w, g) for w, g, _ in lay})
    t = K.thicknesses_um()
    n_feas = args.n_feasible
    if args.members and args.enumerate_grid:
        from formulation_ml import hierarchical as H
        members = [H.load_member(p) for p in args.members]
        n_feas = 0
        for x in K.grid_compositions(step=args.enumerate_grid, require_structural=args.require_structural):
            p = H.member_outputs(members, x)["FE"].mean(axis=0)
            n_feas += int((p >= args.threshold).sum())
        res["predicted_feasible_on_grid"] = n_feas
    combos = len(lay) * len(t)
    res["note14"] = {"width_gap_pairs": len(pairs), "layouts": len(lay),
                     "n_max_range": [min(max(n for w2, g2, n in lay if (w2, g2) == pg) for pg in pairs),
                                     max(n for *_, n in lay)],
                     "thicknesses": len(t), "layout_thickness_combinations": combos,
                     "predicted_feasible_formulations": n_feas, "design_space": n_feas * combos,
                     "exhaustive_comsol_days": combos * args.sim_minutes / args.sims / 60 / 24,
                     "fraction_simulated": args.sims / combos}
    txt = json.dumps(res, indent=1, default=float)
    print(txt)
    if args.out:
        Path(args.out).write_text(txt)


if __name__ == "__main__":
    main()
