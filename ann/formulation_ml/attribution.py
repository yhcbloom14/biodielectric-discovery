"""SHAP attribution, Spearman rank correlations and the cumulative recognition score (Methods; Supplementary
Notes 9 and 12).

- SHAP values: shap.DeepExplainer on every member network (one output: a property head of the hierarchical
  ensemble, or the classifier logit), background = 100 formulations drawn without replacement from the explained set
  with numpy.random.default_rng(0); member SHAP values are averaged.
- Oxides: the attributions (and loadings) of MGO, ZNO, TIO, ZRO, SIF and ZRF are summed (equation S20).
- Normalization for display: divide by the largest absolute value over all explained formulations and displayed
  features (nine features for the property panels of Fig. 4a, 19 for Supplementary Figs. 11 and 21).
- Spearman rho between loading and normalized attribution over all explained formulations, zero loadings included,
  average ranks for ties (scipy.stats.spearmanr).
- Recognition score (Fig. 3h): share_k(c) = mean |SHAP| of component c / sum over all 19 components, averaged over
  seeds; evidence e_k = share_k * (n_k / n_8), divided by the largest such product among the displayed components
  and loops of that property; cumulative score C_k = 1 - prod_{j<=k} (1 - e_j).
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd
import torch

from .components import COMPONENTS, OXIDES

BACKGROUND_SIZE = 100
BACKGROUND_SEED = 0
# Features displayed in the property panels of Fig. 4a (Supplementary Note 12).
FIG4A_FEATURES: tuple[str, ...] = ("MMT", "CMC", "CNC", "CHS", "ALG", "CAR", "GLY", "XYL", "Oxides")


def background_indices(n: int, size: int = BACKGROUND_SIZE, seed: int = BACKGROUND_SEED) -> np.ndarray:
    """Indices of the SHAP background: `size` formulations drawn without replacement with default_rng(seed)."""
    return np.random.default_rng(seed).choice(n, size=min(size, n), replace=False)


def deep_shap(modules: Sequence[torch.nn.Module], x_explain: np.ndarray, background_size: int = BACKGROUND_SIZE,
              seed: int = BACKGROUND_SEED, check_additivity: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """SHAP values of equations (S18)-(S19) by DeepExplainer: the member-averaged values (n, 19) and the per-member
    array (n_members, n, 19). Each module maps (n, 19) -> (n, 1)."""
    import shap
    x = torch.tensor(np.asarray(x_explain, np.float32))
    bg = x[background_indices(len(x), background_size, seed)]
    per = []
    for mod in modules:
        mod.eval()
        sv = shap.DeepExplainer(mod, bg).shap_values(x, check_additivity=check_additivity)
        sv = np.asarray(sv[0] if isinstance(sv, list) else sv).reshape(len(x), -1)
        per.append(sv)
    per = np.stack(per)
    return per.mean(axis=0), per


def group_features(values: np.ndarray, x: np.ndarray, features: Sequence[str] = FIG4A_FEATURES,
                   columns: Sequence[str] = COMPONENTS) -> tuple[np.ndarray, np.ndarray]:
    """Select or sum feature columns: 'Oxides' = sum of the six oxide columns (equation (S20)); other names are
    single components. Returns (grouped values, grouped loadings)."""
    cols = list(columns)
    v_out, x_out = [], []
    for f in features:
        idx = [cols.index(c) for c in OXIDES] if f == "Oxides" else [cols.index(f)]
        v_out.append(values[:, idx].sum(axis=1))
        x_out.append(x[:, idx].sum(axis=1))
    return np.stack(v_out, axis=1), np.stack(x_out, axis=1)


def normalize_max_abs(values: np.ndarray) -> np.ndarray:
    """Divide by the largest absolute value over all formulations and features (display scale -1..1)."""
    m = np.abs(values).max()
    return values / m if m > 0 else values


def spearman_table(loadings: np.ndarray, attributions: np.ndarray, features: Sequence[str]) -> pd.DataFrame:
    """Spearman rho between loading and normalized attribution for each feature, over all explained formulations
    (zero loadings included, average ranks for ties), sorted by decreasing rho."""
    from scipy.stats import spearmanr
    rows = []
    for j, f in enumerate(features):
        a, b = loadings[:, j], attributions[:, j]
        rho = spearmanr(a, b)[0] if (np.std(a) > 0 and np.std(b) > 0) else np.nan
        rows.append({"feature": f, "spearman_rho": float(rho), "mean_abs_attribution": float(np.abs(b).mean()),
                     "n_nonzero_loading": int((a > 0).sum())})
    return pd.DataFrame(rows).sort_values("spearman_rho", ascending=False, ignore_index=True)


def shap_shares(values: np.ndarray, columns: Sequence[str] = COMPONENTS) -> pd.Series:
    """Each component's share of the total mean |SHAP| (19 components), plus the summed 'Oxides' share."""
    imp = np.abs(values).mean(axis=0)
    s = pd.Series(imp / imp.sum(), index=list(columns))
    s["Oxides"] = s[list(OXIDES)].sum()
    return s


def recognition_scores(shares: pd.DataFrame, n_train: Mapping[int, int], features: Sequence[str]) -> pd.DataFrame:
    """shares: rows = loops (1..8), columns = features, values = share averaged over seeds (one property).
    n_train: loop -> number of training formulations after that loop. Returns long table with weight, evidence and
    cumulative score per (loop, feature)."""
    loops = sorted(shares.index)
    n_last = n_train[loops[-1]]
    w = pd.Series({k: n_train[k] / n_last for k in loops})
    raw = shares.loc[loops, list(features)].mul(w, axis=0)
    e = raw / raw.to_numpy().max()
    c = 1.0 - (1.0 - e).cumprod(axis=0)
    out = []
    for k in loops:
        for f in features:
            out.append({"loop": k, "feature": f, "share": float(shares.loc[k, f]), "weight": float(w[k]),
                        "evidence": float(e.loc[k, f]), "cumulative_score": float(c.loc[k, f])})
    return pd.DataFrame(out)
