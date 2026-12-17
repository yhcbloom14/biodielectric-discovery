"""Hierarchical ANN ensemble for property prediction (Methods; Supplementary Note 9; Supplementary Table 7).

Network: 19 mass fractions -> shared residual encoder (linear projection to width_e, followed by depth_e residual
hidden blocks of width_e with LayerNorm, activation and dropout p_e) -> linear latent layer (latent units, no
activation) -> five heads (feasibility logit; TVis, sigma_u, U_T, kappa on the min-max-scaled training scale), each
with hidden layers of `head_widths` units (256-128 by default) and one output unit.

Loss: lam_fe * BCE(feasibility logit; positive weight = n_infeasible / n_feasible of the training formulations)
      + MSE(TVis) + MSE(sigma_u) + MSE(U_T) + MSE(kappa), each term averaged over the examples that carry its label.
Each training step draws a mini-batch of `batch` (2,048) examples for every head (each head cycles through its own
shuffled training examples) and takes one AdamW step. One epoch = ceil(n_largest_head / batch) steps, where
n_largest_head is the number of training examples (after UIP) of the head with the most examples. Networks are
trained for up to 10,000 epochs with plateau early stopping over a 2,000-epoch sliding window.

Hyperparameter search: Optuna TPE; objective = validation loss of each head divided by that of a constant
prediction (the training mean for a regression head, the training fraction of feasible formulations for the
feasibility head), averaged over the heads and the five formulation-level folds. Member selection: trials in order
of increasing objective; a trial is skipped if its architecture (depth_e, width_e, latent, head_widths) repeats that
of a member already taken, until five members are selected. Each member is then retrained on all training
formulations.
"""
from __future__ import annotations

import dataclasses
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from .components import COMPONENTS
from .data import FEASIBLE, HEADS, ID, PROPERTIES, MinMaxTargets, group_folds, suggest_from_space
from .metrics import ensemble_columns
from .uip import REL_SD, RATIO, uip_augment

FORMAT = "hierarchical-member-v2"      # tag stored in every member file
EPOCHS = 10000
BATCH = 2048
EARLY_STOP_MIN_EPOCH = 4000
EARLY_STOP_WINDOW = 2000
EARLY_STOP_REL_IMPROVE = 0.035
ACTS: dict[str, type[nn.Module]] = {"relu": nn.ReLU, "elu": nn.ELU, "silu": nn.SiLU}


@dataclass
class HierConfig:
    """Hyperparameters of one member (the fields of Supplementary Table 7 and of configs/hierarchical_search_space)."""
    depth_e: int = 10                                  # residual blocks in the shared encoder
    width_e: int = 640                                 # encoder width
    latent: int = 192                                  # linear latent layer
    act: str = "relu"                                  # activation of encoder and head hidden layers
    p_e: float = 0.0                                   # dropout after each encoder residual block
    head_widths: tuple[int, ...] = (256, 128)          # hidden layer widths per head
    lr: float = 1.0e-3                                 # AdamW learning rate
    wd: float = 1.0e-4                                 # AdamW weight decay
    lam_fe: float = 1.30                               # feasibility-loss weight
    batch: int = BATCH                                 # mini-batch per head

    def arch_key(self) -> tuple[int, int, int, tuple[int, ...]]:
        """Architecture used by the diversity rule of member selection: numbers and widths of hidden layers."""
        return (int(self.depth_e), int(self.width_e), int(self.latent), tuple(int(w) for w in self.head_widths))

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "HierConfig":
        names = {f.name for f in dataclasses.fields(cls)}
        kw: dict[str, Any] = {k: v for k, v in d.items() if k in names}
        if "head_widths" in kw:
            hw = kw["head_widths"]
            if isinstance(hw, str):
                kw["head_widths"] = tuple(int(x) for x in hw.replace("–", "-").split("-") if x.strip())
            else:
                kw["head_widths"] = tuple(int(x) for x in hw)
        elif "depth_h" in d and "width_h" in d:
            kw["head_widths"] = tuple([int(d["width_h"])] * int(d["depth_h"]))
        return cls(**kw)


class ResBlock(nn.Module):
    """One residual block of the shared encoder: Linear -> LayerNorm -> Activation (-> Dropout) + identity skip."""

    def __init__(self, width: int, act: str = "relu", p: float = 0.0):
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(int(width), int(width)), nn.LayerNorm(int(width)), ACTS[act]()]
        if p and float(p) > 0.0:
            layers.append(nn.Dropout(float(p)))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


def _head_mlp(n_in: int, head_widths: Sequence[int], act: str) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = int(n_in)
    for w in head_widths:
        layers += [nn.Linear(d, int(w)), ACTS[act]()]
        d = int(w)
    layers.append(nn.Linear(d, 1))
    return nn.Sequential(*layers)


class HierarchicalNet(nn.Module):
    """Shared residual encoder -> linear latent layer -> five heads (Supplementary Note 9; Supplementary Fig. 15a)."""

    def __init__(self, cfg: HierConfig, n_inputs: int = len(COMPONENTS)):
        super().__init__()
        if cfg.act not in ACTS:
            raise ValueError(f"act must be one of {tuple(ACTS)}")
        self.cfg = cfg
        w = int(cfg.width_e)
        blocks: list[nn.Module] = [nn.Linear(int(n_inputs), w)]
        blocks += [ResBlock(w, cfg.act, cfg.p_e) for _ in range(int(cfg.depth_e))]
        self.encoder = nn.Sequential(*blocks)
        self.latent = nn.Linear(w, int(cfg.latent))
        self.heads = nn.ModuleDict({h: _head_mlp(int(cfg.latent), cfg.head_widths, cfg.act) for h in HEADS})

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.latent(self.encoder(x))

    def head(self, x: torch.Tensor, name: str) -> torch.Tensor:
        return self.heads[name](self.encode(x)).squeeze(-1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        z = self.encode(x)
        return {h: self.heads[h](z).squeeze(-1) for h in HEADS}


class HeadView(nn.Module):
    """x -> (n, 1) output of one head (feasibility logit or min-max-scaled property); used by SHAP DeepExplainer."""

    def __init__(self, net: HierarchicalNet, name: str):
        super().__init__()
        self.net = net
        self.name = name

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net.head(x, self.name).unsqueeze(-1)


def n_parameters(net: nn.Module) -> int:
    """Number of trainable parameters (Supplementary Table 7)."""
    return int(sum(p.numel() for p in net.parameters()))


# ------------------------------------------------------------------------------------------------- training data
def _seeds(seed: int) -> tuple[int, int]:
    """Two independent seeds (UIP draws, mini-batch order) derived from one member seed."""
    s = np.random.SeedSequence(int(seed)).generate_state(2)
    return int(s[0]), int(s[1])


def build_pools(fe: pd.DataFrame | None, prop: pd.DataFrame | None, scalers: MinMaxTargets,
                device: torch.device | str = "cpu") -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """{head: (X, y)} tensors. FE: 0/1 labels. Properties: min-max-scaled labels; rows without a label are skipped."""
    pools: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    if fe is not None and len(fe):
        x = torch.tensor(fe[list(COMPONENTS)].to_numpy(np.float32), device=device)
        y = torch.tensor(fe[FEASIBLE].to_numpy(np.float32), device=device)
        pools["FE"] = (x, y)
    if prop is not None and len(prop):
        for p in PROPERTIES:
            if p not in prop.columns or p not in scalers.lo:
                continue
            m = np.isfinite(prop[p].to_numpy(dtype=float))
            if not m.any():
                continue
            x = torch.tensor(prop.loc[m, list(COMPONENTS)].to_numpy(np.float32), device=device)
            y = torch.tensor(scalers.transform(p, prop.loc[m, p].to_numpy(dtype=float)).astype(np.float32),
                             device=device)
            pools[p] = (x, y)
    return pools


class _Cycler:
    """Cycles through a head's examples in freshly shuffled order."""

    def __init__(self, n: int, gen: torch.Generator, device):
        self.n, self.gen, self.device = n, gen, device
        self.perm = torch.randperm(n, generator=gen).to(device)
        self.ptr = 0

    def take(self, b: int) -> torch.Tensor:
        b = min(b, self.n)
        if self.ptr + b > self.n:
            rest = self.perm[self.ptr:]
            self.perm = torch.randperm(self.n, generator=self.gen).to(self.device)
            self.ptr = b - len(rest)
            return torch.cat([rest, self.perm[:self.ptr]])
        idx = self.perm[self.ptr:self.ptr + b]
        self.ptr += b
        return idx


def head_loss(net: HierarchicalNet, head: str, x: torch.Tensor, y: torch.Tensor, pos_weight: float | None) -> torch.Tensor:
    """Loss term of one head: BCE on the feasibility logit (positive weight pos_weight), MSE for a property head."""
    out = net.head(x, head)
    if head == "FE":
        pw = None if pos_weight is None else torch.tensor(float(pos_weight), dtype=out.dtype, device=out.device)
        return F.binary_cross_entropy_with_logits(out, y, pos_weight=pw)
    return F.mse_loss(out, y)


@dataclass
class Member:
    """A trained network with its configuration, target scalers and training record."""
    cfg: HierConfig
    net: HierarchicalNet
    scalers: MinMaxTargets
    pos_weight: float
    seed: int = 0
    ratio: int = RATIO
    epochs: int = EPOCHS
    steps: int = 0
    seconds: float = 0.0
    history: pd.DataFrame = field(default_factory=pd.DataFrame)
    info: dict = field(default_factory=dict)


def train_member(cfg: HierConfig, fe_train: pd.DataFrame | None, prop_train: pd.DataFrame | None, *,
                 epochs: int = EPOCHS, ratio: int = RATIO, rel_sd: float = REL_SD, seed: int = 0,
                 device: str | torch.device = "cpu", max_steps: int | None = None,
                 early_stop: bool = True, min_epochs: int = EARLY_STOP_MIN_EPOCH,
                 es_window: int = EARLY_STOP_WINDOW, es_rel_improve: float = EARLY_STOP_REL_IMPROVE,
                 log: bool = False) -> Member:
    """Train one network: min-max scalers and the FE positive weight from the measured training rows, UIP
    augmentation of the property rows, then up to `epochs` AdamW epochs with plateau early stopping."""
    t0 = time.time()
    uip_seed, gen_seed = _seeds(seed)
    torch.manual_seed(int(seed))
    scalers = MinMaxTargets.fit(prop_train) if prop_train is not None and len(prop_train) else MinMaxTargets()
    pos_weight = 1.0
    if fe_train is not None and len(fe_train):
        n_pos = int(fe_train[FEASIBLE].sum())
        n_neg = int(len(fe_train) - n_pos)
        pos_weight = n_neg / n_pos if n_pos > 0 else 1.0
    aug = uip_augment(prop_train, ratio=ratio, rel_sd=rel_sd, seed=uip_seed) if prop_train is not None else None
    pools = build_pools(fe_train, aug, scalers, device)
    if not pools:
        raise ValueError("no training labels")
    net = HierarchicalNet(cfg).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=float(cfg.lr), weight_decay=float(cfg.wd))
    gen = torch.Generator().manual_seed(gen_seed)
    cyclers = {h: _Cycler(len(xy[1]), gen, device) for h, xy in pools.items()}
    steps_per_epoch = max(1, math.ceil(max(len(xy[1]) for xy in pools.values()) / int(cfg.batch)))
    total = int(epochs) * steps_per_epoch
    if max_steps is not None:
        total = min(total, int(max_steps))
    hist: list[dict] = []
    epoch_totals: list[float] = []
    acc = {h: 0.0 for h in pools}
    n_acc = 0
    ran_steps = 0
    ran_epochs = 0
    net.train()
    for step in range(1, total + 1):
        opt.zero_grad(set_to_none=True)
        loss = torch.zeros((), device=device)
        terms = {}
        for h, (x, y) in pools.items():
            idx = cyclers[h].take(int(cfg.batch))
            t = head_loss(net, h, x[idx], y[idx], pos_weight if h == "FE" else None)
            loss = loss + (float(cfg.lam_fe) * t if h == "FE" else t)
            terms[h] = t.detach()
        loss.backward()
        opt.step()
        for h, t in terms.items():
            acc[h] += float(t)
        n_acc += 1
        ran_steps = step
        if step % steps_per_epoch == 0 or step == total:
            epoch = math.ceil(step / steps_per_epoch)
            ran_epochs = epoch
            tot_epoch_loss = 0.0
            for h in pools:
                hl = acc[h] / n_acc
                hist.append({"epoch": epoch, "head": h, "train_loss": hl})
                tot_epoch_loss += (float(cfg.lam_fe) * hl if h == "FE" else hl)
            epoch_totals.append(tot_epoch_loss)
            if log and (epoch % 500 == 0 or step == total):
                print(f"epoch {epoch}: " + ", ".join(f"{h} {acc[h] / n_acc:.4g}" for h in pools), flush=True)
            acc = {h: 0.0 for h in pools}
            n_acc = 0
            if early_stop and max_steps is None and epoch >= min_epochs and len(epoch_totals) > es_window:
                half = max(1, es_window // 2)
                prev_mean = float(np.mean(epoch_totals[-es_window:-half]))
                curr_mean = float(np.mean(epoch_totals[-half:]))
                if prev_mean > 0 and (prev_mean - curr_mean) / prev_mean < es_rel_improve:
                    break
    net.eval()
    return Member(cfg=cfg, net=net, scalers=scalers, pos_weight=pos_weight, seed=int(seed), ratio=int(ratio),
                  epochs=ran_epochs, steps=ran_steps, seconds=time.time() - t0, history=pd.DataFrame(hist),
                  info={"steps_per_epoch": steps_per_epoch, "max_epochs": int(epochs),
                        "n_train": {h: int(len(xy[1])) for h, xy in pools.items()}})


# ------------------------------------------------------------------------------------------------- validation
@torch.no_grad()
def validation_ratios(member: Member, fe_train: pd.DataFrame | None, prop_train: pd.DataFrame | None,
                      fe_val: pd.DataFrame | None, prop_val: pd.DataFrame | None) -> dict[str, float]:
    """{head: validation loss / constant-prediction loss}. FE: unweighted BCE vs the training positive rate;
    properties: MSE on the min-max scale vs the training mean (measured training rows only)."""
    dev = next(member.net.parameters()).device
    val = build_pools(fe_val, prop_val, member.scalers, dev)
    ratios: dict[str, float] = {}
    for h, (x, y) in val.items():
        if len(y) == 0:
            continue
        loss = float(head_loss(member.net, h, x, y, None))
        if h == "FE":
            p = float(fe_train[FEASIBLE].mean()) if fe_train is not None and len(fe_train) else 0.5
            p = min(max(p, 1e-6), 1 - 1e-6)
            yy = y.double()
            base = float(-(yy * math.log(p) + (1 - yy) * math.log(1 - p)).mean())
        else:
            ytr = prop_train[h].to_numpy(dtype=float)
            ytr = member.scalers.transform(h, ytr[np.isfinite(ytr)])
            base = float(((y.double().cpu().numpy() - ytr.mean()) ** 2).mean())
        ratios[h] = loss / base if base > 0 else float("nan")
    return ratios


def cross_validate(cfg: HierConfig, fe: pd.DataFrame | None, prop: pd.DataFrame | None, *, n_folds: int = 5,
                   fold_seed: int = 0, train_seed: int = 0, **train_kw) -> dict:
    """Formulation-level n-fold CV. Scalers, positive weight and UIP copies come from the training folds only."""
    ids = pd.concat([d[ID].astype(str) for d in (fe, prop) if d is not None and len(d)])
    folds = group_folds(ids, n_folds, fold_seed)
    fold_obj, fold_ratios = [], []
    for f in range(n_folds):
        def part(d, inside):
            if d is None or not len(d):
                return None
            m = d[ID].astype(str).map(folds).to_numpy() == f
            return d[m if inside else ~m].reset_index(drop=True)
        fe_tr, fe_va, pr_tr, pr_va = part(fe, False), part(fe, True), part(prop, False), part(prop, True)
        mem = train_member(cfg, fe_tr, pr_tr, seed=train_seed + f, **train_kw)
        r = validation_ratios(mem, fe_tr, pr_tr, fe_va, pr_va)
        fold_ratios.append(r)
        vals = [v for v in r.values() if np.isfinite(v)]
        fold_obj.append(float(np.mean(vals)) if vals else float("nan"))
    heads = sorted({h for r in fold_ratios for h in r}, key=list(HEADS).index)
    mean_ratios = {h: float(np.nanmean([r.get(h, np.nan) for r in fold_ratios])) for h in heads}
    return {"objective": float(np.mean(fold_obj)), "fold_objectives": fold_obj, "mean_ratios": mean_ratios}


# ------------------------------------------------------------------------------------------------- search
def run_hpo(fe: pd.DataFrame | None, prop: pd.DataFrame | None, space: Mapping[str, Sequence], *, n_trials: int,
            storage: str | None = None, study_name: str = "hierarchical_ensemble", seed: int = 0, n_folds: int = 5,
            **train_kw):
    """Optuna TPE search minimizing the CV objective of cross_validate (Supplementary Note 9). Returns the study."""
    import optuna
    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="minimize", study_name=study_name, storage=storage, sampler=sampler,
                                load_if_exists=True)

    def objective(trial):
        cfg = HierConfig.from_dict(suggest_from_space(trial, space))
        res = cross_validate(cfg, fe, prop, n_folds=n_folds, fold_seed=seed, train_seed=seed, **train_kw)
        cfg_dict = dataclasses.asdict(cfg)
        cfg_dict["head_widths"] = list(cfg.head_widths)
        trial.set_user_attr("cfg", cfg_dict)
        trial.set_user_attr("arch", [cfg.depth_e, cfg.width_e, cfg.latent, list(cfg.head_widths)])
        trial.set_user_attr("fold_objectives", res["fold_objectives"])
        trial.set_user_attr("mean_ratios", res["mean_ratios"])
        return res["objective"]

    study.optimize(objective, n_trials=n_trials)
    return study


def select_members(records: Iterable[Mapping[str, Any]], k: int = 5) -> list[dict]:
    """Diversity rule: COMPLETE trials with a finite objective in order of (objective, trial number); a trial whose
    architecture key repeats that of a member already taken is skipped; stop at k members.
    A record: {"number", "state", "value", "cfg"} (cfg = HierConfig fields)."""
    ok = [r for r in records if str(r["state"]).endswith("COMPLETE") and r["value"] is not None
          and np.isfinite(r["value"])]
    ok.sort(key=lambda r: (float(r["value"]), int(r["number"])))
    taken, keys = [], set()
    for rank, r in enumerate(ok, start=1):
        key = HierConfig.from_dict(r["cfg"]).arch_key()
        if key in keys:
            continue
        keys.add(key)
        taken.append({**r, "cv_rank": rank})
        if len(taken) == k:
            break
    if len(taken) < k:
        raise ValueError(f"only {len(taken)} distinct architectures among {len(ok)} completed trials")
    return taken


def study_records(study) -> list[dict]:
    """The trials of a study as records for select_members."""
    return [{"number": t.number, "state": t.state.name, "value": t.value, "cfg": t.user_attrs.get("cfg", t.params)}
            for t in study.get_trials(deepcopy=False)]


# ------------------------------------------------------------------------------------------------- I/O, prediction
def save_member(path: str | Path, m: Member, extra: Mapping[str, Any] | None = None) -> None:
    """Write member_<rank>.pt: weights, configuration, min-max scalers, positive weight and training record."""
    cfg_dict = dataclasses.asdict(m.cfg)
    cfg_dict["head_widths"] = list(m.cfg.head_widths)
    doc = {"format": FORMAT, "components": list(COMPONENTS), "heads": list(HEADS), "cfg": cfg_dict,
           "state_dict": {k: v.detach().cpu() for k, v in m.net.state_dict().items()},
           "scalers": m.scalers.to_dict(), "pos_weight": float(m.pos_weight), "seed": int(m.seed),
           "ratio": int(m.ratio), "epochs": int(m.epochs), "steps": int(m.steps), "seconds": float(m.seconds),
           "info": dict(m.info, **(extra or {}))}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(doc, path)


def load_member(path: str | Path, device: str | torch.device = "cpu") -> Member:
    """Read a member file written by save_member (the network is returned in eval mode)."""
    doc = torch.load(path, map_location=device, weights_only=True)
    if doc.get("format") not in (FORMAT, "hierarchical-member-v1"):
        raise ValueError(f"{path}: not a {FORMAT} file")
    if list(doc["components"]) != list(COMPONENTS):
        raise ValueError(f"{path}: component order differs")
    cfg = HierConfig.from_dict(doc["cfg"])
    net = HierarchicalNet(cfg).to(device)
    net.load_state_dict(doc["state_dict"])
    net.eval()
    return Member(cfg=cfg, net=net, scalers=MinMaxTargets.from_dict(doc["scalers"]), pos_weight=doc["pos_weight"],
                  seed=doc["seed"], ratio=doc["ratio"], epochs=doc["epochs"], steps=doc["steps"],
                  seconds=doc["seconds"], info=doc.get("info", {}))


@torch.no_grad()
def member_outputs(members: Sequence[Member], x: np.ndarray, scaled: bool = False, chunk: int = 65536) -> dict[str, np.ndarray]:
    """{head: (n_members, n)}. FE: feasibility probability. Properties: physical units (scaled=False) or the
    min-max-scaled training scale (scaled=True)."""
    out = {h: [] for h in HEADS}
    for m in members:
        dev = next(m.net.parameters()).device
        parts = {h: [] for h in HEADS}
        for i in range(0, len(x), chunk):
            xb = torch.tensor(np.asarray(x[i:i + chunk], dtype=np.float32), device=dev)
            o = m.net(xb)
            for h in HEADS:
                parts[h].append(o[h].cpu().numpy().astype(float))
        for h in HEADS:
            v = np.concatenate(parts[h]) if parts[h] else np.zeros(0)
            if h == "FE":
                v = 1.0 / (1.0 + np.exp(-v))
            elif not scaled:
                v = m.scalers.inverse(h, v) if h in m.scalers.lo else np.full_like(v, np.nan)
            out[h].append(v)
    return {h: np.stack(v) for h, v in out.items()}


def summarize(member_preds: Mapping[str, np.ndarray]) -> pd.DataFrame:
    """Per head: <head>_mean, <head>_sd (population s.d. over the members) and, for the property heads,
    <head>_uncertainty_pct (equation 1: s.d. / mean x 100%)."""
    cols: dict[str, np.ndarray] = {}
    for h, v in member_preds.items():
        cols.update(ensemble_columns(h, v, uncertainty=h != "FE"))
    return pd.DataFrame(cols)
