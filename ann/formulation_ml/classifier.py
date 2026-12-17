"""ANN classifier ensemble for film feasibility (Methods; Supplementary Note 2).

The network class ``DecreasingHiddenLayerNetwork`` is kept exactly as it was used in the study, so that the trained
weight files load into it (among them X3BBRNYZKXHFDZPFTMQGCSJ6.pth, the network of the Fig. 2e latent map). Hidden
widths decrease linearly from ``initial_hidden_size`` to 2 over ``num_hidden_layers`` layers; every hidden layer
except the last (two-unit bottleneck) is followed by the activation and dropout; the bottleneck feeds the single
output logit.
The selected configuration of Supplementary Note 2 is 19-208-156-105-54-2-1, tanh, dropout 0.155, Kaiming-uniform
weights, zero biases, class-weighted BCE on the logit (positive weight 13.17), Adam (lr 1.15e-4, weight decay
3.0e-4), batch 256, 40,000 epochs (configs/feasibility_classifier_selected.json).

Protocol: one formulation-level 90/10 split; Optuna maximizes the five-fold cross-validated F1 score of the
feasible class within the training partition; the configurations with the highest CV F1 form the ensemble, each
retrained on the whole training partition; a formulation is feasible when the ensemble-mean probability >= 0.75.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from .data import suggest_from_space

THRESHOLD = 0.75
# Constructor arguments of DecreasingHiddenLayerNetwork; the other keys of a parameter set (lr, l2, batch_size,
# num_epochs, class_weight) are training settings.
NETWORK_KEYS = ("input_size", "initial_hidden_size", "output_size", "num_hidden_layers", "activation",
                "output_activation", "weight_init", "input_dropout", "output_dropout", "hidden_dropout")


# ------------------------------------------------------------------ network (as used in the study, unchanged)
available_activations = torch.nn.modules.activation.__all__
activation_name_lut = {n.lower(): getattr(torch.nn.modules.activation, n) for n in available_activations}


def get_activation(name):
    if callable(name):
        return name
    elif name.lower() in activation_name_lut:
        return activation_name_lut[name.lower()]
    elif name == 'identity':
        return nn.Identity
    else:
        raise ValueError()


class DecreasingHiddenLayerNetwork(nn.Module):
    def __init__(self, input_size=19, initial_hidden_size=128, output_size=1,
                 num_hidden_layers=7, activation='relu',
                 output_activation='none', weight_init=None,
                 input_dropout=0.0, output_dropout=0.0, hidden_dropout=0.0,
                 **kwargs
                 ):
        super(DecreasingHiddenLayerNetwork, self).__init__()

        self.layers = nn.ModuleList([])

        if input_dropout:
            self.layers.append(nn.Dropout(input_dropout))

        prev_size = input_size

        if num_hidden_layers >= 1:
            hidden_sizes = list(np.linspace(initial_hidden_size, 2, num=num_hidden_layers, endpoint=True))
        else:
            hidden_sizes = []

        for si, s in enumerate(hidden_sizes):
            curr_size = int(round(s))
            self.layers.append(nn.Linear(prev_size, curr_size))

            if weight_init is not None and weight_init != 'none':
                getattr(torch.nn.init, weight_init)(self.layers[-1].weight)
                torch.nn.init.zeros_(self.layers[-1].bias)

            # Add activation and dropout for all hidden layers except the last one (latent layer)
            if si < len(hidden_sizes) - 1:
                if activation and activation != 'none':
                    self.layers.append(get_activation(activation)())
                if hidden_dropout:
                    self.layers.append(nn.Dropout(hidden_dropout))

            prev_size = curr_size

        self.layers.append(nn.Linear(prev_size, output_size))
        if weight_init is not None and weight_init != 'none':
            getattr(torch.nn.init, weight_init)(self.layers[-1].weight)
            torch.nn.init.zeros_(self.layers[-1].bias)

        if output_activation and output_activation != 'none':
            self.layers.append(get_activation(output_activation)())

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def get_embedding(self, x):
        """Output of the two-unit bottleneck layer (all layers except the final output layer)."""
        for layer in self.layers[:-1]:
            x = layer(x)
        return x


# ------------------------------------------------------------------ building and loading
def set_seed(seed: int) -> None:
    """Seed torch, numpy and random (the fixed training seed of Supplementary Note 2)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def build(params: Mapping[str, Any]) -> DecreasingHiddenLayerNetwork:
    """Network with 19 inputs and one output logit from a parameter set; keys that are not constructor arguments
    (training settings) are ignored."""
    kw = {"input_size": 19, "output_size": 1}
    kw.update({k: params[k] for k in NETWORK_KEYS if k in params})
    return DecreasingHiddenLayerNetwork(**kw)


def read_config(path: str | Path) -> dict:
    """Network parameters from a JSON file: its 'params' dict (members written by
    scripts/train_feasibility_classifier.py, configs/feasibility_classifier_selected.json) or its 'architecture'
    dict (configs/classifier_X3BB_trial37.json)."""
    doc = json.loads(Path(path).read_text())
    for key in ("params", "architecture"):
        if key in doc:
            return dict(doc[key])
    raise ValueError(f"{path}: no 'params' or 'architecture' entry")


def load_network(weights: str | Path, config: str | Path | None = None,
                 device: str = "cpu") -> DecreasingHiddenLayerNetwork:
    """One trained network in eval mode (dropout off). `config` defaults to the JSON file beside the weights
    (member_<k>.json). The state_dict must match the architecture exactly."""
    weights = Path(weights)
    net = build(read_config(config if config is not None else weights.with_suffix(".json")))
    state = torch.load(weights, map_location=device, weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    net.load_state_dict(state)
    return net.to(device).eval()


def load_members(paths: Sequence[str | Path], config: str | Path | None = None,
                 device: str = "cpu") -> list[DecreasingHiddenLayerNetwork]:
    """The networks of an ensemble (see load_network)."""
    return [load_network(p, config, device) for p in paths]


# ------------------------------------------------------------------ training, prediction, metrics and search


def train_classifier(x: np.ndarray, y: np.ndarray, params: Mapping[str, Any], seed: int = 1,
                     max_epochs: int | None = None, device: str = "cpu") -> DecreasingHiddenLayerNetwork:
    """Train one network (Supplementary Note 2): class-weighted BCE on the logit (pos_weight = class_weight),
    Adam(lr, weight_decay = l2), shuffled mini-batches, a fixed number of epochs (num_epochs, or max_epochs if
    smaller) and a fixed seed."""
    set_seed(seed)
    xt = torch.tensor(np.asarray(x, np.float32))
    yt = torch.tensor(np.asarray(y, np.float32))
    loader = DataLoader(TensorDataset(xt, yt), batch_size=int(params["batch_size"]), shuffle=True)
    model = build(params).to(device)
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([float(params.get("class_weight", 1.0))], device=device))
    opt = optim.Adam(model.parameters(), lr=float(params["lr"]), weight_decay=float(params["l2"]))
    n_epochs = int(params["num_epochs"]) if max_epochs is None else min(int(params["num_epochs"]), int(max_epochs))
    for _ in range(n_epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(model(xb).squeeze(-1), yb)
            loss.backward()
            opt.step()
    model.eval()
    return model


@torch.no_grad()
def predict_proba(models: Sequence[nn.Module], x: np.ndarray) -> np.ndarray:
    """(n_members, n) feasibility probabilities (sigmoid of the logit)."""
    xt = torch.tensor(np.asarray(x, np.float32))
    out = []
    for m in models:
        m.eval()
        dev = next(m.parameters()).device
        out.append(torch.sigmoid(m(xt.to(dev)).squeeze(-1)).cpu().numpy().astype(float))
    return np.stack(out)


def classify(models: Sequence[nn.Module], x: np.ndarray, threshold: float = THRESHOLD) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(feasible flag, ensemble-mean probability, variance across members). A formulation is feasible when the
    ensemble-mean probability is >= threshold (0.75); the variance is the uncertainty term Var(C) of equation (S4)."""
    p = predict_proba(models, x)
    mean = p.mean(axis=0)
    return mean >= threshold, mean, p.var(axis=0)


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Accuracy, confusion counts and class-specific precision, recall and F1 (Supplementary Fig. 10b)."""
    from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    return {"accuracy": float(accuracy_score(y_true, y_pred)), "tn": int(tn), "fp": int(fp), "fn": int(fn),
            "tp": int(tp), "precision": {"infeasible": float(p[0]), "feasible": float(p[1])},
            "recall": {"infeasible": float(r[0]), "feasible": float(r[1])},
            "f1": {"infeasible": float(f[0]), "feasible": float(f[1])}, "support": {"infeasible": int(s[0]), "feasible": int(s[1])}}


def cv_f1(x: np.ndarray, y: np.ndarray, params: Mapping[str, Any], n_folds: int = 5, threshold: float = THRESHOLD,
          seed: int = 0, train_seed: int = 1, max_epochs: int | None = None) -> dict:
    """Hyperparameter-search objective (Supplementary Note 2): stratified n-fold CV within the training partition,
    mean F1 of the feasible class at `threshold`."""
    from sklearn.metrics import f1_score
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    f1s = []
    for tr, va in skf.split(x, y):
        m = train_classifier(x[tr], y[tr], params, seed=train_seed, max_epochs=max_epochs)
        p = predict_proba([m], x[va])[0]
        f1s.append(float(f1_score(y[va], (p >= threshold).astype(int), zero_division=0)))
    return {"f1": float(np.mean(f1s)), "fold_f1": f1s}


def run_hpo(x: np.ndarray, y: np.ndarray, space: Mapping[str, Sequence], n_trials: int, *, storage: str | None = None,
            study_name: str = "feasibility_classifier", seed: int = 0, n_folds: int = 5, threshold: float = THRESHOLD,
            max_epochs: int | None = None):
    """Optuna TPE search maximizing the CV F1 of the feasible class (Supplementary Note 2). Returns the study."""
    import optuna
    study = optuna.create_study(direction="maximize", study_name=study_name, storage=storage,
                                sampler=optuna.samplers.TPESampler(seed=seed), load_if_exists=True)

    def objective(trial):
        params = suggest_from_space(trial, space)
        res = cv_f1(x, y, params, n_folds=n_folds, threshold=threshold, seed=seed, max_epochs=max_epochs)
        trial.set_user_attr("params", params)
        trial.set_user_attr("fold_f1", res["fold_f1"])
        return res["f1"]

    study.optimize(objective, n_trials=n_trials)
    return study


def top_configs(study, k: int = 5) -> list[dict]:
    """The ensemble configurations (Supplementary Note 2): the k COMPLETE trials with the highest CV F1 (ties: smaller
    trial number)."""
    ok = [t for t in study.get_trials(deepcopy=False) if t.state.name == "COMPLETE" and t.value is not None]
    ok.sort(key=lambda t: (-float(t.value), t.number))
    return [{"number": t.number, "f1": float(t.value), "params": t.user_attrs.get("params", t.params)} for t in ok[:k]]
