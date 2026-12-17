"""Uncertainty-informed perturbation (UIP) for data augmentation (Methods; Supplementary Note 10).

For each measured training formulation, n_v virtual examples are generated (n_v = 100 at the deployed 100:1 ratio):
    x_i' = max[0, x_i (1 + delta_i)]          for every non-zero mass fraction (equation S14); zeros stay zero
    y_p' = max[0, y_p (1 + eta_p)]            for TVis, sigma_u, U_T and kappa (equation S15)
with delta_i, eta_p ~ N(0, 0.05^2) drawn anew for every component, property and virtual example. The perturbed
mass fractions are renormalized to sum to 1, and the original formulation is kept. Missing labels stay missing.
Apply to training rows only (never to validation or testing formulations).

The composition step (equation S14), perturb_compositions, is also used by the active-learning strategy of
scripts/sampling_benchmark.py (Supplementary Note 11), which keeps the labels unchanged.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .components import COMPONENTS
from .data import ID, PROPERTIES

REL_SD = 0.05
RATIO = 100


def perturb_compositions(x: np.ndarray, n_virtual: int, rel_sd: float,
                         rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Equation (S14) for every row of x (n, 19): n_virtual perturbed copies per row, renormalized to sum to 1.
    Returns (parent row index of each copy, copies), copies ordered by parent."""
    x = np.asarray(x, dtype=float)
    rep = np.repeat(np.arange(len(x)), int(n_virtual))
    xp = x[rep]
    delta = rng.normal(0.0, rel_sd, size=xp.shape)
    xv = np.where(xp != 0, np.maximum(0.0, xp * (1.0 + delta)), 0.0)
    dead = xv.sum(axis=1) <= 0                  # every fraction clipped to zero (practically impossible at 5%)
    xv[dead] = xp[dead]
    xv /= xv.sum(axis=1, keepdims=True)
    return rep, xv


def uip_augment(train: pd.DataFrame, ratio: int = RATIO, rel_sd: float = REL_SD, seed: int = 0,
                labels: tuple[str, ...] = PROPERTIES) -> pd.DataFrame:
    """Equations (S14) and (S15). Return the original rows (is_virtual False) followed by `ratio` virtual copies of
    each row (is_virtual True, parent_id = the parent's formulation_id; the copy keeps the parent's formulation_id so
    that formulation-level grouping still holds)."""
    if int(ratio) != ratio or ratio < 0:
        raise ValueError("ratio must be a non-negative integer")
    base = train.copy()
    base["is_virtual"] = False
    base["parent_id"] = base[ID].astype(str)
    if ratio == 0 or len(base) == 0:
        return base.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    rep, xv = perturb_compositions(base[list(COMPONENTS)].to_numpy(dtype=float), int(ratio), rel_sd, rng)
    copies = base.iloc[rep].reset_index(drop=True)
    copies["is_virtual"] = True
    copies[list(COMPONENTS)] = xv

    for p in labels:
        if p not in base.columns:
            continue
        y = base[p].to_numpy(dtype=float)[rep]
        eta = rng.normal(0.0, rel_sd, size=y.shape)
        copies[p] = np.where(np.isfinite(y), np.maximum(0.0, y * (1.0 + eta)), np.nan)
    return pd.concat([base, copies], ignore_index=True)
