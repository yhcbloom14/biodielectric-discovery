"""Component library, composition sampling, grid enumeration and space counts (Supplementary Notes 3, 9 and 14).

Compositions are 19-dimensional vectors of dry mass fractions that sum to 1, in the column order ``COMPONENTS``
(the input order of every network: the feasibility classifier and the hierarchical ANN ensemble).
"""
from __future__ import annotations

import itertools
import math
from typing import Iterator, Sequence

import numpy as np
import pandas as pd

# Column order of every composition vector and network input.
COMPONENTS: tuple[str, ...] = (
    "LAP", "MMT", "CMC", "CNC", "SLK", "GEL", "CHS", "ALG", "CAR",
    "GLY", "XYL", "PHA", "LAC",
    "MGO", "ZNO", "TIO", "ZRO", "SIF", "ZRF",
)
N_COMPONENTS = len(COMPONENTS)

# Component classes (Supplementary Note 2, latent-map colours; Supplementary Table 3).
CLASSES: dict[str, tuple[str, ...]] = {
    "biopolymer": ("CMC", "CNC", "SLK", "GEL", "CHS", "ALG", "CAR"),
    "clay": ("LAP", "MMT"),
    "plasticizer": ("GLY", "XYL", "PHA", "LAC"),
    "oxide": ("MGO", "ZNO", "TIO", "ZRO", "SIF", "ZRF"),
}
CLASS_OF: dict[str, str] = {c: k for k, members in CLASSES.items() for c in members}
# Every active-learning candidate contains at least one clay or biopolymer (Supplementary Note 9).
STRUCTURAL: tuple[str, ...] = CLASSES["clay"] + CLASSES["biopolymer"]
OXIDES: tuple[str, ...] = CLASSES["oxide"]

STRUCTURAL_MASK = np.array([c in STRUCTURAL for c in COMPONENTS])


def as_matrix(df: pd.DataFrame, columns: Sequence[str] = COMPONENTS, check_sum: bool = True,
              atol: float = 1e-3) -> np.ndarray:
    """Composition matrix (n, 19) from a table with one column per component (missing columns are an error)."""
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"composition columns missing: {missing}")
    x = df[list(columns)].to_numpy(dtype=np.float64)
    if np.isnan(x).any():
        raise ValueError("composition columns contain NaN")
    if (x < 0).any():
        raise ValueError("negative mass fractions")
    if check_sum:
        s = x.sum(axis=1)
        bad = np.abs(s - 1.0) > atol
        if bad.any():
            raise ValueError(f"{int(bad.sum())} rows do not sum to 1 (within {atol}); pass mass fractions, not wt.%")
    return x


def predominant_class(x: np.ndarray, order: Sequence[str] = tuple(CLASSES)) -> np.ndarray:
    """Name of the component class with the largest summed mass fraction for each row (Fig. 2e colours).
    Ties go to the class that comes first in ``order``."""
    order = list(order)
    sums = np.stack([x[:, [COMPONENTS.index(c) for c in CLASSES[k]]].sum(axis=1) for k in order], axis=1)
    return np.array(order)[sums.argmax(axis=1)]


# ----------------------------------------------------------------------------------------------- random sampling
def _rescale_min_frac(c: np.ndarray, min_frac: float, max_rounds: int = 100) -> np.ndarray | None:
    """Iteratively rescale the non-zero fractions below min_frac and renormalize, until every non-zero fraction is
    >= min_frac (Supplementary Note 9). Returns None if the rows do not converge within max_rounds."""
    c = c / c.sum(axis=1, keepdims=True)
    for _ in range(max_rounds):
        low = (c != 0) & (c < min_frac)
        if not low.any():
            return c
        c[low] *= 1.5 * (min_frac / np.mean(c[low]))
        c /= c.sum(axis=1, keepdims=True)
    return None


def random_compositions(n: int, rng: np.random.Generator, max_components: int = 4, min_frac: float = 0.02,
                        exact_components: bool = False, require_structural: bool = True,
                        batch: int = 4096) -> np.ndarray:
    """Random compositions for the Monte Carlo searches (Supplementary Notes 2 and 9).

    Each row has up to ``max_components`` non-zero components (exactly ``max_components`` if exact_components) and
    at least one clay or biopolymer (if require_structural). Mass fractions are sampled continuously and normalized
    to unity, and fractions below min_frac are iteratively rescaled so that every non-zero fraction is >= min_frac.
    As in the composition generator used during the study, 4 of 5 batches draw the fractions from a flat Dirichlet
    distribution over the selected components and 1 of 5 from independent uniform numbers shifted by min_frac.
    """
    out: list[np.ndarray] = []
    total = 0
    while total < n:
        b = batch
        if exact_components:
            k = np.full(b, max_components)
        else:
            k = rng.integers(1, max_components + 1, size=b)
        # choose k components per row: the k smallest of 19 uniform keys
        keys = rng.random((b, N_COMPONENTS))
        ranks = keys.argsort(axis=1).argsort(axis=1)
        mask = ranks < k[:, None]
        if require_structural:
            ok = (mask & STRUCTURAL_MASK).any(axis=1)
            mask, k = mask[ok], k[ok]
        if len(mask) == 0:
            continue
        if rng.integers(0, 5):          # flat Dirichlet (4 of 5 batches)
            g = rng.standard_gamma(1.0, size=mask.shape) * mask
            c = (g / g.sum(axis=1, keepdims=True) + min_frac) / (1 + min_frac) * mask
        else:                           # shifted uniform numbers (1 of 5 batches)
            c = (rng.random(mask.shape) + min_frac) / (1 + min_frac) * mask
        c = _rescale_min_frac(c, min_frac)
        if c is None:
            continue
        out.append(c)
        total += len(c)
    return np.concatenate(out)[:n]


# ----------------------------------------------------------------------------------------------- grid enumeration
def integer_compositions(total: int, parts: int, minimum: int) -> np.ndarray:
    """All ways to write `total` as an ordered sum of `parts` integers, each >= minimum (shape (count, parts))."""
    r = total - parts * minimum
    if r < 0:
        return np.zeros((0, parts), dtype=np.int64)
    if parts == 1:
        return np.array([[total]], dtype=np.int64)
    cuts = np.array(list(itertools.combinations(range(r + parts - 1), parts - 1)), dtype=np.int64)
    edges = np.concatenate([np.full((len(cuts), 1), -1), cuts, np.full((len(cuts), 1), r + parts - 1)], axis=1)
    return np.diff(edges, axis=1) - 1 + minimum


def grid_compositions(step: float = 0.02, max_components: int = 4, min_frac: float | None = None,
                      require_structural: bool = False) -> Iterator[np.ndarray]:
    """Yield every grid composition with 1..max_components non-zero components, chunk by chunk (one chunk per
    component subset; every formulation appears once). Loadings are multiples of `step`; each selected component has
    >= min_frac (default: step). At step 0.02 and up to four components this enumerates the 7.26 x 10^7 formulations
    of equation (S6) (Supplementary Note 3), also the grid of the sampling-comparison pool (Supplementary Note 11)
    and of the predicted-feasible count of Supplementary Note 14 (scripts/count_spaces.py --enumerate-grid)."""
    k_total = int(round(1.0 / step))
    m = int(round((min_frac if min_frac is not None else step) / step))
    for n in range(1, max_components + 1):
        parts = integer_compositions(k_total, n, m) / k_total
        for subset in itertools.combinations(range(N_COMPONENTS), n):
            if require_structural and not STRUCTURAL_MASK[list(subset)].any():
                continue
            x = np.zeros((len(parts), N_COMPONENTS))
            x[:, subset] = parts
            yield x


def count_formulations(n_components: int, step: float = 0.02, min_frac: float | None = None,
                       n_library: int = N_COMPONENTS, require_structural: bool = False,
                       n_structural: int = int(STRUCTURAL_MASK.sum())) -> int:
    """Number of grid formulations with exactly n_components non-zero components (one term of equation (S6)).

    With step 0.02 and min_frac 0.02: C(19, n) * C(49, n - 1)."""
    k_total = int(round(1.0 / step))
    m = int(round((min_frac if min_frac is not None else step) / step))
    r = k_total - n_components * m
    if r < 0:
        return 0
    subsets = math.comb(n_library, n_components)
    if require_structural:
        subsets -= math.comb(n_library - n_structural, n_components)
    return subsets * math.comb(r + n_components - 1, n_components - 1)


def count_formulation_space(max_components: int = 4, **kw) -> int:
    """Equation (S6): sum over n = 1..max_components of count_formulations(n)."""
    return sum(count_formulations(n, **kw) for n in range(1, max_components + 1))


# ----------------------------------------------------------------------------------------------- design space
def idc_layouts(widths_mm: Sequence[float] = tuple(np.arange(0.5, 2.0001, 0.25)),
                gaps_mm: Sequence[float] = tuple(np.arange(0.5, 3.0001, 0.25)),
                pattern_width_mm: float = 48.0, n_min: int = 2) -> list[tuple[float, float, int]]:
    """Electrode layouts of the 60 pF request (Supplementary Note 14): finger width w <= gap g, every even number of
    fingers N from n_min up to the largest N with N*w + (N - 1)*g <= pattern_width_mm (48 mm on a 50 x 50 mm film).
    Returns (w, g, N) tuples; the default grid gives 56 width-gap pairs and 472 layouts."""
    out = []
    for w in widths_mm:
        for g in gaps_mm:
            if w > g + 1e-12:
                continue
            n_max = 2 * math.floor((pattern_width_mm + g) / (2 * (w + g)) + 1e-12)
            out += [(round(float(w), 4), round(float(g), 4), n) for n in range(n_min, n_max + 1, 2)]
    return out


def thicknesses_um(t_min: int = 100, t_max: int = 200, step: int = 5) -> list[int]:
    """Film thicknesses of the 60 pF request (Supplementary Note 14): 100-200 um in 5 um steps (21 values)."""
    return list(range(t_min, t_max + 1, step))
