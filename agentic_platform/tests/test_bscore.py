"""Unit tests for equations (4)-(5), composition limits, 95 % CI qualification, role selection and the 16-tool manifest."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import bscore as B  # noqa: E402


def test_tool_schemas_count_and_groups():
    doc = json.loads((ROOT / "tool_schemas.json").read_text())
    groups = {g["group"]: [t["name"] for t in g["tools"]] for g in doc["groups"]}
    assert list(groups) == ["Ask", "Plan", "FEA", "ANN", "Score", "Select"]
    assert sum(len(v) for v in groups.values()) == 16


def test_equations_4_and_5_and_composition_limits():
    sc, sm, se = B.component_scores(
        c_exp=59.7, c_ci95_half=1.2, u_sigma=0.02, u_ut=0.04, width_mm=0.75, gap_mm=1.00,
        c_target=60.0, rel_tol=0.15,
    )
    assert np.isclose(sc, (9.0 - 0.3 - 1.2) / 9.0)
    assert np.isclose(sm, (0.10 - 0.04) / 0.09)
    assert np.isclose(se, 0.75 / 1.25)
    b_eq = B.balance_score(sc, sm, se, B.resolve_exponents())
    assert np.isclose(b_eq, (sc * sm * se) ** (1.0 / 3.0))
    b_mech = B.balance_score(sc, sm, se, B.resolve_exponents(mechanical_priority=True))
    assert np.isclose(b_mech, (sc * (sm ** 2) * se) ** 0.25)

    assert B.passes_composition_limits("CMC:34|CNC:10|GLY:40|TIO:16")
    assert not B.passes_composition_limits("CMC:30|CNC:10|GLY:44|TIO:16")
    assert not B.passes_composition_limits("CMC:47|CNC:21|GLY:31|ZRO:1")


def test_qualification_and_four_roles():
    df = pd.DataFrame([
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
        {"design_id": "FAR_TARGET", "layout": "w1.00_g1.00_N24_h190", "width_mm": 1.00, "gap_mm": 1.00, "n_fingers": 24,
         "formulation": "CMC:33|CNC:14|GLY:39|ZRO:14", "c_exp": 54.0, "c_sd": 0.50,
         "sigma_u_mean": 34.0, "sigma_u_sd": 0.5, "U_T_mean": 9.0, "U_T_sd": 0.20},
        {"design_id": "BAD_CI", "layout": "w0.75_g0.75_N30_h120", "width_mm": 0.75, "gap_mm": 0.75, "n_fingers": 30,
         "formulation": "CMC:35|CNC:20|GLY:30|TIO:15", "c_exp": 53.0, "c_sd": 2.0,
         "sigma_u_mean": 35.0, "sigma_u_sd": 1.0, "U_T_mean": 16.0, "U_T_sd": 1.0},
        {"design_id": "BAD_GLY", "layout": "w1.00_g1.00_N24_h200", "width_mm": 1.00, "gap_mm": 1.00, "n_fingers": 24,
         "formulation": "CMC:29|CNC:13|GLY:46|TIO:12", "c_exp": 60.0, "c_sd": 0.4,
         "sigma_u_mean": 30.0, "sigma_u_sd": 0.6, "U_T_mean": 9.0, "U_T_sd": 0.3},
    ])
    scored = B.qualify_and_score(df)
    assert not bool(scored.loc[scored["design_id"] == "BAD_CI", "qualified"].iloc[0])
    assert not bool(scored.loc[scored["design_id"] == "BAD_GLY", "qualified"].iloc[0])
    assert bool(scored.loc[scored["design_id"] == "FAR_TARGET", "qualified"].iloc[0])  # passes 15% gate, excluded from 5% cards

    cards = B.select_role_cards(scored)
    assert cards["Balanced"]["design_id"] == "D1"
    assert cards["Most accurate"]["design_id"] == "D2"
    assert cards["Most robust"]["design_id"] == "D3"
    assert cards["Easiest fabrication"]["design_id"] == "D4"
