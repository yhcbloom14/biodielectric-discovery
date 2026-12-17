"""Monte Carlo candidate selection (Supplementary Notes 2 and 9; Methods equation 3; Supplementary Table 6).

One Monte Carlo replacement procedure serves every sampling stage:
  - pool of N distinct candidates satisfying the constraints;
  - each pool member i gets a distance D_i = min( min_{j != i} ||C_i - C_j||,  min_{k in M} ||C_i - C_k|| ), where M
    is the set of formulations sampled earlier (empty for the diversity-driven exploration and for loop 1);
  - its score is U_i = (D_i / sqrt(2))^n * s_i, with a per-candidate factor s_i (1 for pure diversity;
    Var(C_i) for uncertainty-based refinement, equation S4; sigma_p^m * mu_p^l for active learning, equation S12);
  - in every iteration a new candidate C_x is drawn, its D_x is its minimum distance to the current pool and to M,
    and C_x replaces the lowest-scoring pool member if U_x exceeds that member's score (equations S3, S5).
Distances are Euclidean on the 19 mass fractions; sqrt(2) is the largest possible distance between two
compositions, so D / sqrt(2) lies in [0, 1] (a constant factor does not change any ranking).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Iterator

import numpy as np

from .components import random_compositions

D_NORM = math.sqrt(2.0)
FEAS_THRESHOLD = 0.60
# Stage 2-3 mechanical constraint (ensemble-mean predictions, physical units).
SIGMA_U_MIN_PRED = 30.0
U_T_MIN_PRED = 5.0


def min_dist(a: np.ndarray, b: np.ndarray, chunk: int = 4096) -> np.ndarray:
    """For every row of a, its minimum Euclidean distance to the rows of b (inf if b is empty); the distance terms
    of equations (S2), (S3) and (S13)."""
    if b is None or len(b) == 0:
        return np.full(len(a), np.inf)
    out = np.empty(len(a))
    for i in range(0, len(a), chunk):
        d = np.sqrt(((a[i:i + chunk, None, :] - b[None, :, :]) ** 2).sum(-1))
        out[i:i + chunk] = d.min(axis=1)
    return out


def acquisition(d_norm: np.ndarray, sigma: np.ndarray, mu: np.ndarray, n: float, m: float, l: float) -> np.ndarray:
    """Equation (3)/(S12): A = D^n * sigma^m * mu^l (D normalized; sigma, mu on the min-max-scaled training scale).
    Negative scaled means are clipped at 0 before the power (they cannot be ranked as performance)."""
    sigma = np.maximum(np.asarray(sigma, float), 0.0)
    mu = np.maximum(np.asarray(mu, float), 0.0)
    return np.power(d_norm, n) * np.power(sigma, m) * np.power(mu, l)


@dataclass
class Candidates:
    """A batch of candidate formulations with their per-candidate score factors s_i."""
    x: np.ndarray            # (n, 19)
    factor: np.ndarray       # (n,) per-candidate score factor s_i
    extra: dict              # optional per-candidate columns (predictions) for the report


def monte_carlo_select(stream: Iterator[Candidates], n_select: int, n_iters: int, existing: np.ndarray | None = None,
                       n_exp: float = 1.0, rng: np.random.Generator | None = None, progress: bool = False) -> dict:
    """Monte Carlo replacement procedure (equations (S2)-(S5); equation (3)/(S12) with the distance of (S13)).

    Draws n_select distinct candidates from `stream`, then runs n_iters iterations; `existing` holds the
    formulations sampled earlier (the set M of equation (S13)). Returns {"x", "score", "D", "factor", "extra",
    "history"} sorted by decreasing score."""
    rng = rng or np.random.default_rng(0)

    def draw():
        while True:
            c = next(stream)
            for i in range(len(c.x)):
                yield c.x[i], c.factor[i], {k: v[i] for k, v in c.extra.items()}

    gen = draw()
    pool_x, pool_f, pool_e = [], [], []
    seen = set()
    while len(pool_x) < n_select:
        x, f, e = next(gen)
        key = tuple(np.round(x, 6))
        if key in seen:
            continue
        seen.add(key)
        pool_x.append(x), pool_f.append(f), pool_e.append(e)
    px = np.array(pool_x)
    pf = np.array(pool_f, float)
    d_ex = min_dist(px, existing)
    dm = np.sqrt(((px[:, None, :] - px[None, :, :]) ** 2).sum(-1))
    np.fill_diagonal(dm, np.inf)

    def scores():
        d = np.minimum(dm.min(axis=1), d_ex)
        return np.power(d / D_NORM, n_exp) * pf, d

    sc, d = scores()
    history = []
    it = 0
    while it < n_iters:
        x, f, e = next(gen)
        it += 1
        dx_pool = np.sqrt(((px - x) ** 2).sum(-1))
        dx = min(dx_pool.min(), float(min_dist(x[None, :], existing)[0]))
        ux = (dx / D_NORM) ** n_exp * f
        j = int(np.argmin(sc))
        if ux > sc[j]:
            px[j], pf[j], pool_e[j] = x, f, e
            d_ex[j] = float(min_dist(x[None, :], existing)[0])
            dx_pool[j] = np.inf
            dm[j, :] = dx_pool
            dm[:, j] = dx_pool
            sc, d = scores()
            history.append((it, j, float(sc.min()), float(sc.mean())))
        if progress and it % 100000 == 0:
            print(f"{it}/{n_iters} iterations, min score {sc.min():.4g}", flush=True)
    order = np.argsort(-sc)
    extra = {k: np.array([pool_e[i][k] for i in order]) for k in (pool_e[0].keys() if pool_e else [])}
    return {"x": px[order], "score": sc[order], "D": d[order], "factor": pf[order], "extra": extra,
            "history": np.array(history)}


# ------------------------------------------------------------------------------------------------- streams
def diversity_stream(rng: np.random.Generator, batch: int = 4096, filter_fn: Callable | None = None,
                     **sampling_kw) -> Iterator[Candidates]:
    """Candidates for diversity-driven exploration (Supplementary Note 2, equations S1-S3): factor 1.
    filter_fn(x) -> bool mask can impose the liquid-handling constraints of Supplementary Note 4."""
    while True:
        x = random_compositions(batch, rng, **sampling_kw)
        if filter_fn is not None:
            x = x[filter_fn(x)]
        if len(x):
            yield Candidates(x, np.ones(len(x)), {})


def refinement_stream(classifier_models, rng: np.random.Generator, batch: int = 4096,
                      filter_fn: Callable | None = None, **sampling_kw) -> Iterator[Candidates]:
    """Uncertainty-based refinement (equations S4-S5): factor = variance of the feasibility probabilities of the
    members of the initial classifier ensemble."""
    from .classifier import predict_proba
    while True:
        x = random_compositions(batch, rng, **sampling_kw)
        if filter_fn is not None:
            x = x[filter_fn(x)]
        if not len(x):
            continue
        p = predict_proba(classifier_models, x)
        yield Candidates(x, p.var(axis=0), {"p_feasible_mean": p.mean(axis=0), "p_feasible_var": p.var(axis=0)})


def al_stream(members, prop: str | None, exponents: tuple[float, float, float], rng: np.random.Generator,
              mechanical_constraint: bool, batch: int = 4096, feas_threshold: float = FEAS_THRESHOLD,
              sigma_u_min: float = SIGMA_U_MIN_PRED, u_t_min: float = U_T_MIN_PRED,
              max_empty_batches: int = 1000, **sampling_kw) -> Iterator[Candidates]:
    """Active-learning candidates (Supplementary Note 9): predicted feasible (mean probability of the feasibility
    heads >= 0.60); in Stages 2-3 also predicted sigma_u > 30 MPa or U_T > 5 MJ m-3 (ensemble means); factor =
    sigma_p^m * mu_p^l on the min-max-scaled scale (prop None or m = l = 0: factor 1, pure distance)."""
    from .hierarchical import member_outputs
    _, m_exp, l_exp = exponents
    empty = 0
    while True:
        x = random_compositions(batch, rng, **sampling_kw)
        phys = member_outputs(members, x)
        keep = phys["FE"].mean(axis=0) >= feas_threshold
        if mechanical_constraint:
            keep &= (phys["sigma_u"].mean(axis=0) > sigma_u_min) | (phys["U_T"].mean(axis=0) > u_t_min)
        if not keep.any():
            empty += 1
            if empty >= max_empty_batches:
                raise RuntimeError(f"no candidate passed the feasibility/mechanical filters in {empty} batches of "
                                   f"{batch}; check the ensemble or the thresholds")
            continue
        empty = 0
        x = x[keep]
        extra = {f"{h}_mean": phys[h][:, keep].mean(axis=0) for h in phys}
        if prop is None or (m_exp == 0 and l_exp == 0):
            factor = np.ones(len(x))
        else:
            sc = member_outputs(members, x, scaled=True)[prop]
            sigma, mu = sc.std(axis=0), sc.mean(axis=0)
            factor = acquisition(np.ones(len(x)), sigma, mu, 0.0, m_exp, l_exp)
            extra[f"{prop}_sigma_scaled"] = sigma
            extra[f"{prop}_mu_scaled"] = mu
        yield Candidates(x, factor, extra)
