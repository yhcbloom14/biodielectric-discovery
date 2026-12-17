"""Two-dimensional latent map of the film-feasibility classifier (Fig. 2e; Supplementary Note 2).

Each formulation (19 mass fractions) is propagated through one trained network of the classifier ensemble; the two
values of its two-unit bottleneck layer, before the output logit, are the map coordinates, without scaling or other
transformation. Filled symbols mark films measured as feasible (detachable and uniform), open symbols films measured
as infeasible; colours give the component class with the largest summed mass fraction (formulation_ml/latent.py).
The dashed outline of Fig. 2e was drawn by hand and is not produced here.

  python scripts/latent_map.py --weights X3BBRNYZKXHFDZPFTMQGCSJ6.pth --arch configs/classifier_X3BB_trial37.json \
      --formulations feasibility.csv --out output/fig2e_latent_map.pdf

With several weight files, one map is written per network (the stem of the weight file is appended to the output
name). Outputs: the figure at --out (a PDF also gets a PNG with the same stem) and <stem>_source.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from formulation_ml import classifier as C  # noqa: E402
from formulation_ml import latent as L  # noqa: E402
from formulation_ml.components import COMPONENTS  # noqa: E402
from formulation_ml.data import FEASIBLE, ID, read_table  # noqa: E402


def read_formulations(path: Path, sheet: str | None, id_col: str, label_col: str,
                      id_regex: str | None) -> tuple[pd.DataFrame, np.ndarray]:
    """The formulation table (.csv, .xlsx/.xls or .parquet) and its measured labels as booleans."""
    df = read_table(path, sheet)
    missing = [c for c in list(COMPONENTS) + [label_col] if c not in df.columns]
    if missing:
        raise SystemExit(f"formulation table is missing columns: {missing}")
    if id_col not in df.columns:
        df[id_col] = np.arange(len(df)).astype(str)
    if id_regex:
        df = df[df[id_col].astype(str).str.match(id_regex)].reset_index(drop=True)

    lab = df[label_col]
    if lab.dtype == bool:
        feasible = lab.to_numpy()
    else:
        mapped = lab.astype(str).str.strip().str.lower().map(
            {"true": True, "false": False, "1": True, "0": False, "1.0": True, "0.0": False})
        if mapped.isna().any():
            raise SystemExit(f"label column {label_col!r} has values that are not boolean: "
                             f"{lab[mapped.isna()].unique()[:5]}")
        feasible = mapped.astype(bool).to_numpy()

    sums = df[list(COMPONENTS)].sum(axis=1).to_numpy()
    if np.any(np.abs(sums - 1.0) > 1e-3):
        print(f"[warning] {np.sum(np.abs(sums - 1.0) > 1e-3)} rows do not sum to 1 (mass fractions expected).",
              file=sys.stderr)
    return df, feasible


def plot_map(z, feasible, classes, out: Path, figsize=(16.0, 12.0), png_dpi=600, legend=True) -> list[Path]:
    """Scatter of the map (filled first, then open symbols); returns the written figure files."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    colors = np.array([L.COLOR[c] for c in classes])
    fig, ax = plt.subplots(figsize=figsize)
    ax.scatter(z[feasible, 0], z[feasible, 1], marker="o", c=colors[feasible], s=20, alpha=0.65)
    ax.scatter(z[~feasible, 0], z[~feasible, 1], marker="o", facecolors="none",
               edgecolors=colors[~feasible], s=20, alpha=0.65, linewidths=0.5)
    ax.set_xlabel("Latent dimension #1")
    ax.set_ylabel("Latent dimension #2")
    if legend:
        handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor=L.COLOR[k], markersize=8,
                          label=L.DISPLAY_NAME[k]) for k in L.LEGEND_ORDER]
        handles += [
            Line2D([0], [0], marker="o", color="w", markerfacecolor="0.3", markeredgecolor="0.3",
                   markersize=8, label="Feasible (measured)"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor="none", markeredgecolor="0.3",
                   markersize=8, label="Infeasible (measured)"),
        ]
        ax.legend(handles=handles, loc="best")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", dpi=png_dpi if out.suffix.lower() == ".png" else None)
    written = [out]
    if out.suffix.lower() != ".png" and png_dpi:
        png = out.with_suffix(".png")
        fig.savefig(png, bbox_inches="tight", dpi=png_dpi)
        written.append(png)
    plt.close(fig)
    return written


def run(args) -> list[Path]:
    df, feasible = read_formulations(args.formulations, args.sheet, args.id_col, args.label_col, args.id_regex)
    x = df[list(COMPONENTS)].to_numpy(dtype=np.float32)
    classes = L.map_classes(x)
    n, n_f = len(df), int(feasible.sum())
    print(f"{n} formulations: {n_f} measured feasible (filled), {n - n_f} infeasible (open)")
    if args.expect_n is not None and n != args.expect_n:
        print(f"[warning] {n} rows plotted; expected {args.expect_n} (--expect-n).", file=sys.stderr)

    outputs: list[Path] = []
    weights = [Path(w) for w in args.weights]
    for w in weights:
        model = C.load_network(w, args.arch)
        z, logit = L.latent_coordinates(model, x)
        out = Path(args.out)
        if len(weights) > 1:
            out = out.with_name(f"{out.stem}_{w.stem}{out.suffix}")
        written = plot_map(z, feasible, classes, out, figsize=tuple(args.figsize), png_dpi=args.png_dpi,
                           legend=not args.no_legend)
        src = out.with_name(f"{out.stem}_source.csv")
        L.map_table(df[args.id_col], z, feasible, classes, logit, id_col=args.id_col).to_csv(src, index=False)
        written.append(src)
        outputs += written
        print(f"network {w.name}: wrote " + ", ".join(str(p) for p in written))
    return outputs


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", nargs="+", required=True, help="state_dict file(s) (.pth) of classifier networks")
    p.add_argument("--arch", default=None, help="JSON with the network parameters ('params' or 'architecture'), "
                   "e.g. configs/classifier_X3BB_trial37.json; default: <weights>.json beside each weight file")
    p.add_argument("--formulations", required=True,
                   help="formulation table (.csv/.xlsx/.parquet) with the 19 component columns and the label")
    p.add_argument("--sheet", default=None, help="sheet name for .xlsx input (default: first sheet)")
    p.add_argument("--id-col", default=ID, help="formulation ID column (default %(default)s)")
    p.add_argument("--label-col", default=FEASIBLE, help="measured feasibility label column (default %(default)s)")
    p.add_argument("--id-regex", default=None, help="keep only rows whose ID matches this regular expression")
    p.add_argument("--expect-n", type=int, default=3300,
                   help="expected number of rows; a warning is printed if it differs (default %(default)s)")
    p.add_argument("--out", required=True, help="figure path (.pdf or .png); a PNG and a source CSV go next to it")
    p.add_argument("--png-dpi", type=int, default=600)
    p.add_argument("--figsize", type=float, nargs=2, default=(16.0, 12.0), metavar=("W", "H"))
    p.add_argument("--no-legend", action="store_true")
    return p


def main(argv=None):
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
