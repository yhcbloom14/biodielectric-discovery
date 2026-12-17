"""Computational comparison of sampling strategies (Methods; Supplementary Note 11; Fig. 3i, Supplementary Fig. 20).

Random sampling, diversity sampling, Bayesian optimization (BO) and multi-stage active learning (AL) select
formulations one at a time from a fixed pool; the oracle value of an entry is known only once the entry is selected.
In every run, all strategies start from the same --n-seeds random entries. At each step, the three non-random
strategies score the union of --n-subsets random subsets of --subset unselected entries and select the best
candidate. After every selection, the highest oracle value among the selected entries (best-so-far) is recorded.

  diversity  largest minimum Euclidean distance to the selected formulations (greedy maximin)
  BO         Gaussian process with a constant x Matern (nu = 2.5, one length scale per component) + white-noise
             kernel; probability of improvement, equation (S16)
  AL         five networks with the layers and training settings of the Supplementary Table 7 members, trained on the
             selected entries and their UIP copies; acquisition A = d^n x mu^l, equation (S17), with
             (n, l) = (1, 0), (1, 1) and (1, 4) in Stages 1, 2 and 3

The defaults are the settings of Supplementary Note 11. Without --pool, the pool is synthetic: random compositions
with a smooth synthetic oracle.

  # demo: synthetic pool, small settings, on a CPU
  python scripts/sampling_benchmark.py --runs 5 --budget 60 --stage-ends 20 45 --retrain-every 5 --n-virtual 20 \\
      --epochs 50 --out demo_output/sampling_benchmark
  # protocol of the study on a pool table with the 19 composition columns and one oracle column
  python scripts/sampling_benchmark.py --pool pool.parquet --oracle-col sigma_u_mean --device cuda \\
      --ylabel "Predicted σu (MPa)" --out runs/sampling_sigma_u

Outputs in --out: best_so_far.pdf and best_so_far.png (mean best-so-far value over the runs, 95% bootstrap confidence
interval of the mean, dashed lines at the stage boundaries), best_so_far.csv (strategy, selection, n_runs,
mean_best_so_far, ci95_lo, ci95_hi, p2_5, p97_5) and step_final_runs.csv (strategy, run, final_best_so_far;
per-run final values as in Supplementary Fig. 20b,c).
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from formulation_ml.components import COMPONENTS, random_compositions  # noqa: E402
from formulation_ml.data import read_table  # noqa: E402
from formulation_ml.hierarchical import HierarchicalNet, HierConfig  # noqa: E402
from formulation_ml.uip import REL_SD, perturb_compositions  # noqa: E402

STRATEGIES = {"random": "Random sampling", "diversity": "Diversity sampling", "bo": "Bayesian optimization",
              "al": "Multi-stage active learning"}
COLORS = {"random": "#0072B2", "diversity": "#E69F00", "bo": "#009E73", "al": "#CC79A7"}
EXPONENTS = ((1.0, 0.0), (1.0, 1.0), (1.0, 4.0))      # (n, l) of equation (S17) in Stages 1, 2 and 3
CHUNK = 50_000                                         # candidates per prediction call (memory only)


def synthetic_pool(n: int, seed) -> tuple[np.ndarray, np.ndarray]:
    """The random compositions of the Monte Carlo searches (up to four of the 19 components, >= 2 wt.% each, at
    least one clay or biopolymer) and a smooth synthetic oracle: a linear trend plus three pairwise synergies."""
    rng = np.random.default_rng(seed)
    x = random_compositions(n, rng)
    w = rng.normal(0.0, 1.0, x.shape[1])
    pairs = rng.choice(x.shape[1], size=(3, 2), replace=False)
    return x, x @ w + sum(8.0 * x[:, i] * x[:, j] for i, j in pairs)


def candidates(rng, free: np.ndarray, size: int, n_subsets: int) -> np.ndarray:
    """Union of n_subsets random subsets of `size` unselected entries (all unselected entries if fewer remain)."""
    idx = np.flatnonzero(free)
    if len(idx) <= size:
        return idx
    return np.unique(np.concatenate([rng.choice(idx, size, replace=False) for _ in range(n_subsets)]))


def select(x, seeds, rng, args, score) -> list[int]:
    """From the seeds to the budget, add the candidate with the highest score(candidates, chosen, d), where d is the
    minimum distance of each candidate to the selected formulations."""
    chosen = [int(i) for i in seeds]
    free = np.ones(len(x), dtype=bool)
    free[chosen] = False
    dmin = np.min([np.linalg.norm(x - x[i], axis=1) for i in chosen], axis=0)
    while len(chosen) < args.budget:
        cand = candidates(rng, free, args.subset, args.n_subsets)
        nxt = int(cand[np.argmax(score(cand, chosen, dmin[cand]))])
        chosen.append(nxt)
        free[nxt] = False
        dmin = np.minimum(dmin, np.linalg.norm(x - x[nxt], axis=1))
    return chosen


def run_random(x, y, seeds, rng, args):
    """Uniform draws without replacement from the entries that are not seeds."""
    rest = rng.choice(np.setdiff1d(np.arange(len(x)), seeds), args.budget - len(seeds), replace=False)
    return list(seeds) + list(rest)


def run_diversity(x, y, seeds, rng, args):
    """Greedy maximin: the candidate farthest from the selected formulations; no oracle values used."""
    return select(x, seeds, rng, args, lambda cand, chosen, d: d)


def run_bo(x, y, seeds, rng, args):
    """Compositions standardized with the seed entries; kernel hyperparameters refitted after every selection
    (log-marginal likelihood); PI = Phi((mu - y_best - xi) / sigma)."""
    scaler = StandardScaler().fit(x[seeds])
    kernel = ConstantKernel(1.0) * Matern(length_scale=np.ones(x.shape[1]), nu=2.5) + WhiteKernel(1e-6)
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True)      # other settings: scikit-learn defaults

    def score(cand, chosen, d):
        xc = scaler.transform(x[cand])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")                              # convergence warnings at the bounds
            gp.fit(scaler.transform(x[chosen]), y[chosen])               # refits the kernel hyperparameters
            parts = [gp.predict(xc[i:i + CHUNK], return_std=True) for i in range(0, len(xc), CHUNK)]
        mu, sd = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
        return norm.cdf((mu - y[chosen].max() - args.xi) / np.maximum(sd, 1e-12))

    return select(x, seeds, rng, args, score)


def train_network(cfg: HierConfig, x, y, epochs: int, seed: int, device: str):
    """One network from new random weights: the encoder, latent layer and one property head of a member (all property
    heads have the same layers), MSE on labels min-max scaled to the training set, AdamW(lr, weight decay) and
    mini-batches of the member."""
    torch.manual_seed(seed)
    full = HierarchicalNet(cfg, n_inputs=x.shape[1])
    net = torch.nn.Sequential(full.encoder, full.latent, full.heads["sigma_u"]).to(device)
    xt = torch.as_tensor(x, dtype=torch.float32, device=device)
    yt = torch.as_tensor((y - y.min()) / max(y.max() - y.min(), 1e-12), dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
    net.train()
    for _ in range(epochs):
        for idx in torch.randperm(len(xt), device=device).split(cfg.batch):
            opt.zero_grad()
            torch.nn.functional.mse_loss(net(xt[idx]).squeeze(-1), yt[idx]).backward()
            opt.step()
    return net.eval()


def ensemble_mean(nets, x, device: str) -> np.ndarray:
    """mu of equation (S17): the mean prediction of the networks (scaled training units)."""
    out = np.empty(len(x))
    with torch.no_grad():
        for i in range(0, len(x), CHUNK):
            xb = torch.as_tensor(x[i:i + CHUNK], dtype=torch.float32, device=device)
            out[i:i + CHUNK] = np.mean([net(xb).squeeze(-1).cpu().numpy() for net in nets], axis=0)
    return out


def norm01(v: np.ndarray) -> np.ndarray:
    """Min-max normalization over the candidates, clipped to [1e-6, 1]."""
    return np.clip((v - v.min()) / (v.max() - v.min() + 1e-12), 1e-6, 1.0)


def run_al(x, y, seeds, rng, args):
    """Equation (S17); the networks are trained at the end of Stage 1 and after every retrain_every selections, on
    the selected entries plus n_virtual perturbed copies of each (equation (S14), oracle labels unchanged)."""
    nets = []
    first = args.stage_ends[0]

    def score(cand, chosen, d):
        t = len(chosen)                                                  # entries selected so far
        n_exp, l_exp = EXPONENTS[sum(t >= e for e in args.stage_ends)]
        if t >= first and (t - first) % args.retrain_every == 0:        # end of Stage 1, then every retrain_every
            rep, xv = perturb_compositions(x[chosen], args.n_virtual, args.rel_sd, rng)
            x_train = np.vstack([x[chosen], xv])
            y_train = np.concatenate([y[chosen], y[chosen][rep]])
            nets[:] = [train_network(cfg, x_train, y_train, args.epochs, int(rng.integers(2**31)), args.device)
                       for cfg in args.configs]
        mu = ensemble_mean(nets, x[cand], args.device) if l_exp else np.ones(len(cand))
        return norm01(d) ** n_exp * norm01(mu) ** l_exp

    return select(x, seeds, rng, args, score)


RUNNERS = {"random": run_random, "diversity": run_diversity, "bo": run_bo, "al": run_al}


def plot(table: pd.DataFrame, args, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.5, 3.0))
    for name in args.strategies:
        t = table[table["strategy"] == STRATEGIES[name]]
        ax.fill_between(t["selection"], t["ci95_lo"], t["ci95_hi"], color=COLORS[name], alpha=0.15, lw=0)
        ax.plot(t["selection"], t["mean_best_so_far"], color=COLORS[name], lw=1.5, label=STRATEGIES[name])
    for s in args.stage_ends:
        if s < args.budget:
            ax.axvline(s, color="0.3", lw=0.8, ls="--")
    ax.set(xlim=(0, args.budget), xlabel="Number of selected formulations", ylabel=args.ylabel)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    for suffix in (".pdf", ".png"):
        fig.savefig(out / f"best_so_far{suffix}", bbox_inches="tight", dpi=300)
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pool", help="pool table (.csv or .parquet); default: a synthetic pool")
    p.add_argument("--oracle-col", help="oracle column of --pool, e.g. sigma_u_mean or U_T_mean")
    p.add_argument("--composition-cols", nargs="+", default=list(COMPONENTS),
                   help="composition columns of --pool (default: the 19 components)")
    p.add_argument("--pool-size", type=int, default=20_000, help="formulations in the synthetic pool")
    p.add_argument("--strategies", nargs="+", choices=list(STRATEGIES), default=list(STRATEGIES))
    p.add_argument("--runs", type=int, default=64, help="independently seeded runs")
    p.add_argument("--n-boot", type=int, default=2000,
                   help="bootstrap resamples for the 95%% confidence interval of the mean")
    p.add_argument("--base-seed", type=int, default=0,
                   help="root of the random streams (numpy SeedSequence): synthetic pool, then one per run")
    p.add_argument("--n-seeds", type=int, default=10, help="random seed entries, shared by all strategies in a run")
    p.add_argument("--budget", type=int, default=300, help="selections per run, seeds included")
    p.add_argument("--subset", type=int, default=200_000, help="unselected entries in each random subset")
    p.add_argument("--n-subsets", type=int, default=4, help="subsets whose union is scored at each step")
    p.add_argument("--xi", type=float, default=0.01, help="xi of equation (S16), in units of the oracle")
    p.add_argument("--stage-ends", type=int, nargs=2, default=[30, 200], help="last selections of Stages 1 and 2")
    p.add_argument("--retrain-every", type=int, default=10, help="selections between trainings of the networks")
    p.add_argument("--n-virtual", type=int, default=1000, help="UIP copies per selected formulation")
    p.add_argument("--rel-sd", type=float, default=REL_SD, help="relative s.d. of the composition perturbation")
    p.add_argument("--networks", default=str(ROOT / "configs" / "hierarchical_members_table7.json"),
                   help="member configurations of the active-learning networks (default: Supplementary Table 7)")
    p.add_argument("--epochs", type=int, default=5000, help="training epochs of every network")
    p.add_argument("--device", default="cpu", help="torch device of the networks, e.g. cuda")
    p.add_argument("--ylabel", default="Best-so-far oracle value")
    p.add_argument("--out", required=True, help="output folder")
    return p


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.pool and not args.oracle_col:
        parser.error("--pool needs --oracle-col")
    if not args.n_seeds <= args.stage_ends[0] <= args.stage_ends[1]:
        parser.error("expected n_seeds <= first stage end <= second stage end")
    args.configs = [HierConfig.from_dict(m["cfg"]) for m in json.loads(Path(args.networks).read_text())["members"]]
    pool_seq, *run_seqs = np.random.SeedSequence(args.base_seed).spawn(args.runs + 1)
    if args.pool:                                                        # composition columns + oracle column
        df = read_table(args.pool, columns=args.composition_cols + [args.oracle_col])
        x, y = df[args.composition_cols].to_numpy(dtype=float), df[args.oracle_col].to_numpy(dtype=float)
    else:
        x, y = synthetic_pool(args.pool_size, pool_seq)
    if args.budget > len(x) or not np.isfinite(y).all():
        parser.error(f"the pool needs at least {args.budget} entries (--budget) and finite oracle values")
    print(f"pool: {len(x):,} formulations, oracle maximum {y.max():.4g}", flush=True)

    curves = {name: np.empty((args.runs, args.budget)) for name in args.strategies}
    for r, run_seq in enumerate(run_seqs):
        seed_seq, *strategy_seqs = run_seq.spawn(len(STRATEGIES) + 1)
        seeds = np.random.default_rng(seed_seq).choice(len(x), args.n_seeds, replace=False)
        for name, seq in zip(STRATEGIES, strategy_seqs):
            if name in args.strategies:                                  # own random stream per strategy
                rng = np.random.default_rng(seq)
                curves[name][r] = np.maximum.accumulate(y[RUNNERS[name](x, y, seeds, rng, args)])
        print(f"run {r + 1}/{args.runs}, final best-so-far: "
              + ", ".join(f"{name} {curves[name][r, -1]:.4g}" for name in args.strategies), flush=True)

    rng_boot = np.random.default_rng(args.base_seed)
    rows = []
    final_rows = []
    for name in args.strategies:
        idx = rng_boot.integers(0, args.runs, size=(args.n_boot, args.runs))
        boot_means = curves[name][idx].mean(axis=1)
        ci95_lo, ci95_hi = np.percentile(boot_means, [2.5, 97.5], axis=0)
        lo, hi = np.percentile(curves[name], [2.5, 97.5], axis=0)
        rows.append(pd.DataFrame({"strategy": STRATEGIES[name], "selection": np.arange(1, args.budget + 1),
                                  "n_runs": args.runs, "mean_best_so_far": curves[name].mean(axis=0),
                                  "ci95_lo": ci95_lo, "ci95_hi": ci95_hi, "p2_5": lo, "p97_5": hi}))
        final_rows.append(pd.DataFrame({"strategy": STRATEGIES[name], "run": np.arange(1, args.runs + 1),
                                        "final_best_so_far": curves[name][:, -1]}))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table = pd.concat(rows, ignore_index=True)
    table.to_csv(out / "best_so_far.csv", index=False)
    pd.concat(final_rows, ignore_index=True).to_csv(out / "step_final_runs.csv", index=False)
    plot(table, args, out)
    print(f"wrote best_so_far.pdf, best_so_far.png, best_so_far.csv and step_final_runs.csv to {out}")


if __name__ == "__main__":
    main()
