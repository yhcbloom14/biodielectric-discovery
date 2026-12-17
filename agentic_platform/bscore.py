"""Design qualification, Balance Score (B-Score) ranking and four-role selection of the agentic design workflow
(Methods, "Design qualification and ranking", equations (4) and (5); Supplementary Notes 15 and 16).

Run a self-contained demonstration without COMSOL or an LLM API key:
    python bscore.py --demo
"""
from __future__ import annotations

import argparse
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm

Z95 = 1.959963984540054  # two-sided 95 % normal quantile

# Exponents (alpha_C, alpha_M, alpha_E) of equation (5) resolved from the confirmed design specification.
EXPONENTS: dict[str, tuple[float, float, float]] = {
    "none": (1.0, 1.0, 1.0),
    "mechanical": (1.0, 2.0, 1.0),
    "fabrication": (1.0, 1.0, 2.0),
    "both": (1.0, 2.0, 2.0),
}


def resolve_exponents(mechanical_priority: bool = False, fabrication_priority: bool = False) -> tuple[float, float, float]:
    """Return (alpha_C, alpha_M, alpha_E) of equation (5): prioritized criteria receive exponent 2, others 1."""
    if mechanical_priority and fabrication_priority:
        return EXPONENTS["both"]
    if mechanical_priority:
        return EXPONENTS["mechanical"]
    if fabrication_priority:
        return EXPONENTS["fabrication"]
    return EXPONENTS["none"]


def parse_formulation_wt(spec: Mapping[str, float] | str) -> dict[str, float]:
    """Parse a formulation mapping or 'COMP:wt|...' string into {component: wt_pct} for nonzero components."""
    if isinstance(spec, Mapping):
        return {str(k).strip(): float(v) for k, v in spec.items() if float(v) > 0.0}
    out: dict[str, float] = {}
    for token in str(spec).split("|"):
        token = token.strip()
        if not token:
            continue
        code, val = token.split(":")
        wt = float(val)
        if wt > 0.0:
            out[code.strip()] = wt
    return out


def passes_composition_limits(spec: Mapping[str, float] | str, *,
                              max_gly_wt_pct: float = 40.0, min_component_wt_pct: float = 2.0) -> bool:
    """Composition limits of Methods ('Design qualification and ranking'):
    at most `max_gly_wt_pct` GLY and at least `min_component_wt_pct` for every component present."""
    comp = parse_formulation_wt(spec)
    if not comp:
        return False
    if comp.get("GLY", 0.0) > max_gly_wt_pct:
        return False
    return all(wt >= min_component_wt_pct for wt in comp.values())


def capacitance_tolerance_probability(c_exp: np.ndarray | float, c_sd: np.ndarray | float,
                                      c_target: float, rel_tol: float = 0.15) -> np.ndarray:
    """Probability P_in that the device capacitance lies within [C_target*(1 - rel_tol), C_target*(1 + rel_tol)]
    under a Gaussian predictive distribution N(c_exp, c_sd^2)."""
    c_exp_arr = np.asarray(c_exp, dtype=float)
    c_sd_arr = np.maximum(np.asarray(c_sd, dtype=float), 1e-12)
    lo = c_target * (1.0 - rel_tol)
    hi = c_target * (1.0 + rel_tol)
    return norm.cdf((hi - c_exp_arr) / c_sd_arr) - norm.cdf((lo - c_exp_arr) / c_sd_arr)


def component_scores(c_exp: np.ndarray | float, c_ci95_half: np.ndarray | float,
                     u_sigma: np.ndarray | float, u_ut: np.ndarray | float,
                     width_mm: np.ndarray | float, gap_mm: np.ndarray | float,
                     *, c_target: float = 60.0, rel_tol: float = 0.15) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Component utility scores (S_C, S_M, S_E) in [0, 1] of equation (4):
      - S_C = clip((delta - |C_exp - C_target| - h) / delta, 0, 1), where delta = rel_tol * C_target and h is the 95 % CI half-width
      - S_M = clip((0.10 - max(u_sigma, u_ut)) / 0.09, 0, 1), where u is s.d. / mean
      - S_E = clip(min(w, g) / 1.25, 0, 1), with finger width w and gap g in mm
    """
    delta = float(rel_tol) * float(c_target)
    c_dev = np.abs(np.asarray(c_exp, dtype=float) - float(c_target))
    h_arr = np.asarray(c_ci95_half, dtype=float)
    sc = np.clip((delta - c_dev - h_arr) / delta, 0.0, 1.0)
    u_max = np.maximum(np.asarray(u_sigma, dtype=float), np.asarray(u_ut, dtype=float))
    sm = np.clip((0.10 - u_max) / 0.09, 0.0, 1.0)
    min_feat = np.minimum(np.asarray(width_mm, dtype=float), np.asarray(gap_mm, dtype=float))
    se = np.clip(min_feat / 1.25, 0.0, 1.0)
    return sc, sm, se


def balance_score(sc: np.ndarray | float, sm: np.ndarray | float, se: np.ndarray | float,
                  exponents: Sequence[float] = (1.0, 1.0, 1.0)) -> np.ndarray:
    """Weighted geometric mean B-Score of equation (5): (S_C^a_C * S_M^a_M * S_E^a_E)^(1 / (a_C + a_M + a_E))."""
    ac, am, ae = (float(e) for e in exponents)
    total = ac + am + ae
    sc_a = np.asarray(sc, dtype=float)
    sm_a = np.asarray(sm, dtype=float)
    se_a = np.asarray(se, dtype=float)
    prod = np.power(np.maximum(sc_a, 0.0), ac) * np.power(np.maximum(sm_a, 0.0), am) * np.power(np.maximum(se_a, 0.0), ae)
    zero_mask = ((ac > 0) & (sc_a <= 0)) | ((am > 0) & (sm_a <= 0)) | ((ae > 0) & (se_a <= 0))
    out = np.power(prod, 1.0 / total)
    return np.where(zero_mask, 0.0, out)


def balanced_mechanical_limits(sigma_lb: np.ndarray, ut_lb: np.ndarray, kappa_mean: np.ndarray,
                               min_kappa_span_fraction: float = 0.85) -> dict[str, float]:
    """Common percentile rule of Supplementary Note 16 and Supplementary Fig. 25b:
    find the highest integer percentile q in [0, 99] of the lower bounds (mean - 1 s.d.) of sigma_u and U_T at which
    formulations meeting both thresholds still span >= `min_kappa_span_fraction` of the grid's kappa range."""
    k_full = float(np.max(kappa_mean) - np.min(kappa_mean))
    best_q = 0
    best_su, best_ut = float(np.min(sigma_lb)), float(np.min(ut_lb))
    for q in range(0, 100):
        su_thr = float(np.percentile(sigma_lb, q))
        ut_thr = float(np.percentile(ut_lb, q))
        keep = (sigma_lb >= su_thr) & (ut_lb >= ut_thr)
        if np.sum(keep) < 2:
            break
        span = float(np.max(kappa_mean[keep]) - np.min(kappa_mean[keep]))
        if span >= min_kappa_span_fraction * k_full:
            best_q, best_su, best_ut = q, su_thr, ut_thr
    return {"percentile": float(best_q), "sigma_u_min": best_su, "U_T_min": best_ut}


def qualify_and_score(df: pd.DataFrame, *, c_target: float = 60.0, rel_tol: float = 0.15,
                      sigma_u_min: float = 26.6, ut_min: float = 4.4, max_mech_rel_sd: float = 0.15,
                      max_gly_wt_pct: float = 40.0, min_component_wt_pct: float = 2.0,
                      exponents: Sequence[float] = (1.0, 1.0, 1.0)) -> pd.DataFrame:
    """Qualify candidate layout-thickness-formulation rows and compute P_in, S_C, S_M, S_E and B-Score
    (Methods, 'Design qualification and ranking'; Supplementary Note 15, 'Score tools: qualification and scoring')."""
    out = df.copy()
    c_lo, c_hi = c_target * (1.0 - rel_tol), c_target * (1.0 + rel_tol)
    ci95 = Z95 * out["c_sd"].to_numpy(float)
    out["c_ci95_half"] = ci95
    out["p_in"] = capacitance_tolerance_probability(out["c_exp"], out["c_sd"], c_target, rel_tol)
    out["u_sigma"] = out["sigma_u_sd"] / np.maximum(out["sigma_u_mean"], 1e-9)
    out["u_ut"] = out["U_T_sd"] / np.maximum(out["U_T_mean"], 1e-9)
    out["sigma_u_lb"] = out["sigma_u_mean"] - out["sigma_u_sd"]
    out["U_T_lb"] = out["U_T_mean"] - out["U_T_sd"]

    if "formulation" in out.columns:
        comp_ok = np.array([
            passes_composition_limits(f, max_gly_wt_pct=max_gly_wt_pct, min_component_wt_pct=min_component_wt_pct)
            for f in out["formulation"]
        ], dtype=bool)
    else:
        comp_ok = np.ones(len(out), dtype=bool)
    out["composition_ok"] = comp_ok

    cap_ok = (out["c_exp"] - ci95 >= c_lo) & (out["c_exp"] + ci95 <= c_hi)
    unc_ok = (out["u_sigma"] <= max_mech_rel_sd) & (out["u_ut"] <= max_mech_rel_sd)
    mech_ok = (out["sigma_u_lb"] >= sigma_u_min) & (out["U_T_lb"] >= ut_min)
    out["qualified"] = comp_ok & cap_ok & unc_ok & mech_ok

    sc, sm, se = component_scores(
        out["c_exp"], ci95, out["u_sigma"], out["u_ut"], out["width_mm"], out["gap_mm"],
        c_target=c_target, rel_tol=rel_tol,
    )
    out["S_C"], out["S_M"], out["S_E"] = sc, sm, se
    out["B_score"] = balance_score(sc, sm, se, exponents)
    return out.sort_values(["qualified", "B_score", "S_C"], ascending=[False, False, False]).reset_index(drop=True)


def select_role_cards(qualified_df: pd.DataFrame, *, c_target: float = 60.0,
                      max_card_dev_rel: float = 0.05) -> dict[str, Mapping]:
    """Select the four role designs of Supplementary Note 15 ('Select tools: selection and report'):
    each selected design requires P_in >= 0.95 and |C_exp - C_target| <= max_card_dev_rel * C_target;
    Balanced (highest B-Score with u_sigma, u_ut <= 0.10), Most accurate (highest S_C with u_sigma, u_ut <= 0.10),
    Most robust (highest sigma_u lower bound), and Easiest fabrication (widest min(w, g), fewest fingers N)."""
    near_target = np.abs(qualified_df["c_exp"].to_numpy(float) - float(c_target)) <= float(max_card_dev_rel) * float(c_target)
    q = qualified_df[qualified_df["qualified"] & (qualified_df["p_in"] >= 0.95) & near_target].copy()
    if q.empty:
        return {}
    strict = q[(q["u_sigma"] <= 0.10) & (q["u_ut"] <= 0.10)]
    cards: dict[str, Mapping] = {}
    if not strict.empty:
        cards["Balanced"] = strict.sort_values(["B_score", "S_C"], ascending=[False, False]).iloc[0].to_dict()
        cards["Most accurate"] = strict.sort_values(
            ["S_C", "c_ci95_half", "B_score"], ascending=[False, True, False]
        ).iloc[0].to_dict()
    cards["Most robust"] = q.sort_values(["sigma_u_lb", "B_score"], ascending=[False, False]).iloc[0].to_dict()
    q["min_feature_mm"] = np.minimum(q["width_mm"], q["gap_mm"])
    cards["Easiest fabrication"] = q.sort_values(
        ["min_feature_mm", "n_fingers", "B_score"], ascending=[False, True, False]
    ).iloc[0].to_dict()
    return cards


def _demo() -> None:
    sample = pd.DataFrame([
        {"design_id": "D1", "layout": "w0.75_g0.75_N30_h170", "width_mm": 0.75, "gap_mm": 0.75, "n_fingers": 30,
         "formulation": "CMC:31|CNC:25|GLY:23|TIO:21", "c_exp": 60.1, "c_sd": 0.62,
         "sigma_u_mean": 33.0, "sigma_u_sd": 0.4, "U_T_mean": 7.0, "U_T_sd": 0.11},
        {"design_id": "D2", "layout": "w0.50_g0.75_N38_h140", "width_mm": 0.50, "gap_mm": 0.75, "n_fingers": 38,
         "formulation": "CMC:45|CNC:21|GLY:30|ZNO:4", "c_exp": 60.0, "c_sd": 0.25,
         "sigma_u_mean": 65.0, "sigma_u_sd": 3.2, "U_T_mean": 13.0, "U_T_sd": 0.45},
        {"design_id": "D3", "layout": "w0.50_g0.50_N38_h150", "width_mm": 0.50, "gap_mm": 0.50, "n_fingers": 38,
         "formulation": "CMC:55|CNC:28|GLY:17", "c_exp": 59.1, "c_sd": 0.75,
         "sigma_u_mean": 105.0, "sigma_u_sd": 3.1, "U_T_mean": 14.8, "U_T_sd": 0.95},
        {"design_id": "D4", "layout": "w1.00_g1.00_N24_h200", "width_mm": 1.00, "gap_mm": 1.00, "n_fingers": 24,
         "formulation": "CMC:34|CNC:10|GLY:40|TIO:16", "c_exp": 59.6, "c_sd": 0.66,
         "sigma_u_mean": 27.5, "sigma_u_sd": 0.6, "U_T_mean": 8.5, "U_T_sd": 0.30},
    ])
    scored = qualify_and_score(sample)
    print(scored[["design_id", "layout", "qualified", "p_in", "S_C", "S_M", "S_E", "B_score"]].to_string(index=False))
    cards = select_role_cards(scored)
    for role, row in cards.items():
        print(f"  {role:20s} -> {row['design_id']} ({row['layout']}, B={row['B_score']:.3f})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--demo", action="store_true", help="run synthetic qualification and B-Score ranking demo")
    args = ap.parse_args()
    _demo()
