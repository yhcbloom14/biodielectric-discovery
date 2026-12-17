"""Two-dimensional latent map of one feasibility-classifier network (Fig. 2e; Supplementary Note 2).

Each formulation, a 19-dimensional vector of mass fractions, is propagated through one trained network of the
classifier ensemble (the selected configuration 19-208-156-105-54-2-1 for Fig. 2e). The two values of the two-unit
bottleneck layer, read before the output logit, are the map coordinates ("latent dimension #1/#2"); they are not
scaled or transformed. Because the bottleneck has no activation and feeds the output logit directly, the prediction
of this network is fully determined by the two coordinates. Symbol fill shows the measured feasibility label, and
colour the component class with the largest summed mass fraction (ties go to the first class in the order clays,
biopolymers, plasticizers, oxides).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
import torch

from .components import predominant_class

# Class names of the map, in the tie-breaking order, with their display names and colours.
TIE_ORDER: tuple[str, ...] = ("clay", "biopolymer", "plasticizer", "oxide")
DISPLAY_NAME = {"clay": "Layered clays", "biopolymer": "Biopolymers", "plasticizer": "Plasticizers",
                "oxide": "Oxide fillers"}
COLOR = {"clay": "tab:red", "biopolymer": "tab:green", "plasticizer": "tab:blue", "oxide": "tab:orange"}
# Legend order as written in Supplementary Note 2.
LEGEND_ORDER: tuple[str, ...] = ("biopolymer", "clay", "plasticizer", "oxide")


@torch.no_grad()
def latent_coordinates(model: torch.nn.Module, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(n, 2) bottleneck coordinates and (n,) output logits of one network in eval mode (dropout off)."""
    model.eval()
    xt = torch.tensor(np.asarray(x, dtype=np.float32))
    z = model.get_embedding(xt).cpu().numpy()
    logit = model(xt).cpu().numpy().reshape(-1)
    if z.shape[1] != 2:
        raise ValueError(f"the bottleneck layer has {z.shape[1]} units; the latent map needs 2")
    return z, logit


def map_classes(x: np.ndarray) -> np.ndarray:
    """Class of each formulation for the map colours (names of TIE_ORDER)."""
    return predominant_class(np.asarray(x), order=TIE_ORDER)


def map_table(ids: Sequence, z: np.ndarray, measured_feasible: np.ndarray, classes: np.ndarray,
              logit: np.ndarray, id_col: str = "formulation_id") -> pd.DataFrame:
    """Source table of the map. network_logit and network_probability describe this single network only; screening
    uses the ensemble-mean probability."""
    return pd.DataFrame({
        id_col: np.asarray(ids).astype(str),
        "latent_dimension_1": z[:, 0],
        "latent_dimension_2": z[:, 1],
        "measured_feasible": np.asarray(measured_feasible, dtype=bool),
        "predominant_class": [DISPLAY_NAME[c] for c in classes],
        "network_logit": logit,
        "network_probability": 1.0 / (1.0 + np.exp(-np.asarray(logit, dtype=np.float64))),
    })
