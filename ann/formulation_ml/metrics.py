"""Error and uncertainty measures of the main text: prediction uncertainty (equation 1) and mean relative error
(equation 2); ensemble summaries used by every prediction output."""
from __future__ import annotations

from typing import Mapping

import numpy as np

from .data import PROPERTIES


def mre(y_true, y_pred) -> float:
    """Equation (2): mean of |(y - y_hat) / y| over the testing formulations, in per cent."""
    y, p = np.asarray(y_true, float), np.asarray(y_pred, float)
    m = np.isfinite(y) & np.isfinite(p) & (y != 0)
    return float(np.mean(np.abs((y[m] - p[m]) / y[m])) * 100.0) if m.any() else float("nan")


def overall_mre(per_property: Mapping[str, float], properties=PROPERTIES) -> float:
    """Equal-weight mean of the four property MREs (feasibility head excluded; Fig. 3g, Supplementary Note 9)."""
    v = [per_property[p] for p in properties if p in per_property and np.isfinite(per_property[p])]
    return float(np.mean(v)) if len(v) == len(properties) else float("nan")


def prediction_uncertainty(member_preds: np.ndarray) -> np.ndarray:
    """Equation (1): population s.d. of the M member predictions (physical units) divided by their mean, x 100%."""
    v = np.asarray(member_preds, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return v.std(axis=0) / np.abs(v.mean(axis=0)) * 100.0


def ensemble_columns(name: str, member_preds: np.ndarray, uncertainty: bool) -> dict[str, np.ndarray]:
    """Columns <name>_mean and <name>_sd (population s.d. over the members) and, if `uncertainty`,
    <name>_uncertainty_pct (equation 1) of an (n_members, n) array of member predictions."""
    v = np.asarray(member_preds, float)
    out = {f"{name}_mean": v.mean(axis=0), f"{name}_sd": v.std(axis=0)}
    if uncertainty:
        out[f"{name}_uncertainty_pct"] = prediction_uncertainty(v)
    return out
