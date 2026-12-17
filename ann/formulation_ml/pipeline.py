"""Training pipeline of the hierarchical ANN ensemble after a given active-learning loop (Supplementary Note 9):
data preparation, hyperparameter search with five-fold CV, diversity-based member selection, retraining of the
members on all training formulations, and evaluation on the independent testing set."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from . import hierarchical as H
from .components import COMPONENTS
from .data import ID, PROPERTIES
from .metrics import mre, overall_mre


def prepare(fe: pd.DataFrame | None, prop: pd.DataFrame, max_loop: int | None) -> tuple[pd.DataFrame | None, pd.DataFrame, pd.DataFrame]:
    """Training feasibility rows, training property rows (loop <= max_loop) and testing property rows.
    Property rows with split == "test" form the independent testing set."""
    if fe is not None and "split" in fe.columns:
        fe = fe[fe["split"].astype(str) == "train"].reset_index(drop=True)
    split = prop["split"].astype(str) if "split" in prop.columns else pd.Series("train", index=prop.index)
    test = prop[split == "test"].reset_index(drop=True)
    train = prop[split != "test"]
    if max_loop is not None and "loop" in train.columns:
        train = train[train["loop"].astype(float) <= max_loop]
    train = train.reset_index(drop=True)
    return fe, train, test


def fit_ensemble(fe: pd.DataFrame | None, train: pd.DataFrame, out: Path, *, space: Mapping | None = None,
                 n_trials: int = 150, n_folds: int = 5, k: int = 5, fixed: Sequence[Mapping] | None = None,
                 seed: int = 0, storage: str | None = None, train_kw: Mapping[str, Any] | None = None) -> tuple[list[H.Member], dict]:
    """HPO + diversity selection + retraining (or retraining of `fixed` member configurations). Writes
    member_<rank>.pt, member_<rank>_history.csv and selection.json into `out`."""
    out.mkdir(parents=True, exist_ok=True)
    train_kw = dict(train_kw or {})
    t0 = time.time()
    if fixed is None:
        study = H.run_hpo(fe, train, space, n_trials=n_trials, storage=storage, seed=seed, n_folds=n_folds, **train_kw)
        chosen = H.select_members(H.study_records(study), k=k)
        hpo_seconds = time.time() - t0
    else:
        chosen = [{"number": None, "value": None, "cfg": dict(m["cfg"] if "cfg" in m else m)} for m in fixed]
        hpo_seconds = 0.0
    members = []
    t1 = time.time()
    for rank, rec in enumerate(chosen, start=1):
        cfg = H.HierConfig.from_dict(rec["cfg"])
        m = H.train_member(cfg, fe, train, seed=1000 + rank, **train_kw)
        H.save_member(out / f"member_{rank}.pt", m, {"rank": rank, "trial": rec.get("number"), "cv_objective": rec.get("value")})
        m.history.to_csv(out / f"member_{rank}_history.csv", index=False)
        members.append(m)
    info = {"members": [{"rank": i + 1, "trial": r.get("number"), "cv_objective": r.get("value"),
                         "cv_rank": r.get("cv_rank"), "cfg": r["cfg"], "n_parameters": H.n_parameters(m.net)}
                        for i, (r, m) in enumerate(zip(chosen, members))],
            "hpo_seconds": hpo_seconds, "final_training_seconds": time.time() - t1,
            "n_train_formulations": int(train[ID].nunique()), "train_kw": train_kw}
    (out / "selection.json").write_text(json.dumps(info, indent=1, default=str))
    return members, info


def evaluate(members: Sequence[H.Member], test: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Ensemble-mean predictions for the testing formulations, per-property MRE (equation 2), overall MRE (equal-weight
    mean of the four properties) and the MRE of the best single network (rank 1 = lowest CV objective)."""
    if not len(test):
        return pd.DataFrame(), {}
    x = test[list(COMPONENTS)].to_numpy(float)
    pm = H.member_outputs(members, x)
    pred = pd.concat([test[[ID]].reset_index(drop=True), H.summarize(pm)], axis=1)
    res: dict[str, Any] = {"ensemble": {}, "best_single": {}}
    for p in PROPERTIES:
        y = test[p].to_numpy(float)
        res["ensemble"][p] = mre(y, pm[p].mean(axis=0))
        res["best_single"][p] = mre(y, pm[p][0])
        pred[f"{p}_measured"] = y
    res["ensemble"]["overall"] = overall_mre(res["ensemble"])
    res["best_single"]["overall"] = overall_mre(res["best_single"])
    return pred, res
