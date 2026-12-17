"""Smoke test of the latent map (Fig. 2e): random weights with the architecture of configs/classifier_X3BB_trial37.json
and 60 synthetic formulations. Needs no data files.

    python -m pytest tests/test_latent_map.py -q -p no:cacheprovider
    python tests/test_latent_map.py          # the same as a script; prints the output folder
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import latent_map  # noqa: E402
from formulation_ml import classifier as C  # noqa: E402
from formulation_ml.components import COMPONENTS  # noqa: E402

ARCH = ROOT / "configs" / "classifier_X3BB_trial37.json"


def synthetic_table(n=60, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = np.zeros((n, len(COMPONENTS)))
    for i in range(n):
        k = rng.integers(1, 5)                                   # 1-4 components, as in the screening
        idx = rng.choice(len(COMPONENTS), size=k, replace=False)
        x[i, idx] = rng.dirichlet(np.ones(k))
    df = pd.DataFrame(x, columns=list(COMPONENTS))
    df.insert(0, "formulation_id", [f"SYN-{i:03d}" for i in range(n)])
    df["feasible"] = (rng.random(n) < 0.15).astype(int)
    return df


def run_smoke(tmp: Path) -> Path:
    net = C.build(C.read_config(ARCH))
    widths = [m.out_features for m in net.layers if hasattr(m, "out_features")]
    assert widths == [208, 156, 105, 54, 2, 1]                    # 19-208-156-105-54-2-1 (Supplementary Note 2)
    torch.manual_seed(0)
    net = C.build(C.read_config(ARCH))
    torch.save(net.state_dict(), tmp / "random_weights.pth")
    df = synthetic_table()
    df.to_csv(tmp / "formulations.csv", index=False)

    outs = latent_map.main(["--weights", str(tmp / "random_weights.pth"), "--arch", str(ARCH),
                            "--formulations", str(tmp / "formulations.csv"), "--expect-n", "60",
                            "--out", str(tmp / "map.pdf"), "--png-dpi", "50", "--figsize", "4", "3"])
    for p in outs:
        assert Path(p).exists() and Path(p).stat().st_size > 0, p
    src = pd.read_csv(tmp / "map_source.csv")
    assert len(src) == 60
    assert list(src.columns) == ["formulation_id", "latent_dimension_1", "latent_dimension_2", "measured_feasible",
                                 "predominant_class", "network_logit", "network_probability"]
    net.eval()
    with torch.no_grad():
        z = net.get_embedding(torch.tensor(df[list(COMPONENTS)].to_numpy(np.float32))).numpy()
    assert np.allclose(src[["latent_dimension_1", "latent_dimension_2"]].to_numpy(), z, atol=1e-6)
    assert src["measured_feasible"].sum() == df["feasible"].sum()
    return tmp


def test_latent_map(tmp_path):
    run_smoke(tmp_path)


if __name__ == "__main__":
    out = Path(tempfile.mkdtemp(prefix="latent_map_smoke_"))
    run_smoke(out)
    print(f"outputs in {out}")
    print("latent_map smoke test passed")
