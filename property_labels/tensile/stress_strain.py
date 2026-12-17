"""Reader for Bluehill CSV exports and the stress-strain pipeline of Supplementary Note 7.

Used to draw Supplementary Fig. 12 and to recompute specimen-level sigma_u and U_T.
The processing functions keep the logic and constants of the lab analysis used during the study:
  get_dfs        parse the sections of a raw export
  truncate       start at the last Force <= 0, re-zero strain, first stress = 0
  shrink_df      160 points, keep the maximum, sort by strain
  trim_initial_plateau  1% of the maximum, centred 5-point window, re-zero strain
  sigma_U = y.max(); U_T = np.trapz(y, x) / 100
"""
import io
import re

import numpy as np
import pandas as pd

COLS = ["Time", "Displacement", "Tensile strain", "Force", "Tensile stress", "Tensile displacement"]


def read_results_table(path):
    """Specimen rows of 'Results Table 1' (label, length, width, thickness, ..., break values)."""
    with open(path, "r", errors="replace") as f:
        lines = f.readlines()
    sid = None
    for ln in lines[:5]:
        m = re.match(r'Sample text inputs : Sample ID,"(.*)"', ln.strip())
        if m:
            sid = m.group(1)
    rows = []
    try:
        i0 = next(i for i, ln in enumerate(lines) if ln.startswith("Results Table 1"))
    except StopIteration:
        return sid, pd.DataFrame()
    hdr = next(io.StringIO(lines[i0 + 1]))
    names = [h.strip() for h in hdr.split(",")]
    for ln in lines[i0 + 3:]:
        if not ln.strip():
            break
        vals = next(iter(pd.read_csv(io.StringIO(ln), header=None).itertuples(index=False)))
        rows.append(list(vals))
    df = pd.DataFrame(rows)
    df.columns = (["Specimen"] + names[1:])[:df.shape[1]]
    return sid, df


def get_dfs(file_path):
    """Split a raw export into its sections (logic of the lab analysis, unchanged)."""
    with open(file_path, "r") as f:
        lines = f.readlines()
    header_indices = []
    for i, line in enumerate(lines):
        if re.match(r"^\d+,Time,", line.strip()):
            header_indices.append(i)
    dataframes = []
    for idx, start in enumerate(header_indices):
        end = header_indices[idx + 1] if idx < len(header_indices) - 1 else len(lines)
        chunk_lines = lines[start:end]
        df_chunk = pd.read_csv(io.StringIO("".join(chunk_lines)), header=0, sep=",", low_memory=False)
        df_chunk = df_chunk.drop(df_chunk.columns[0], axis=1)
        df_chunk.columns = COLS
        dataframes.append(df_chunk)
    return dataframes


def specimen_curve(df_chunk):
    """Drop the units row and convert to numeric values, as in the lab analysis."""
    d = df_chunk.iloc[1:].copy()
    d = d.dropna(how="all")
    for c in COLS:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=["Tensile strain", "Force", "Tensile stress"]).reset_index(drop=True)
    return d


def truncate(df):
    """Start at the last data point with non-positive force; re-zero strain; first stress = 0.

    Only deviation from the lab analysis: if a record has no non-positive force (45 of 805 valid AL specimens),
    the lab analysis kept `last_neg` from the previous file of its loop; here the record starts at its first point.
    """
    neg_indices = df.index[df["Force"] <= 0]
    last_neg = neg_indices[-1] if len(neg_indices) > 0 else 0
    df = df.loc[last_neg:].reset_index(drop=True)
    first_strain = df.loc[0, "Tensile strain"]
    df["Tensile strain"] = df["Tensile strain"] - first_strain
    df.loc[0, "Tensile stress"] = 0
    return df, int(last_neg)


def shrink_df(df_curve):
    """Downsample to 160 points, keeping the maximum (logic of the lab analysis, unchanged)."""
    target_n = 160
    max_idx = df_curve["Tensile stress"].idxmax()
    max_row = df_curve.loc[[max_idx]]
    df_rest = df_curve.drop(max_idx)
    n_rest = len(df_rest)
    keep_n_rest = target_n - 1
    if n_rest > keep_n_rest:
        sampled_idx = np.linspace(0, n_rest - 1, keep_n_rest, dtype=int)
        df_sampled = df_rest.iloc[sampled_idx]
    else:
        df_sampled = df_rest.copy()
    df_down = pd.concat([df_sampled, max_row], ignore_index=True)
    df_down = df_down.sort_values("Tensile strain").reset_index(drop=True)
    return df_down


def trim_initial_plateau(df, stress_col="Tensile stress", strain_col="Tensile strain",
                         frac_of_max=0.01, min_consecutive=5):
    """Remove the initial slack (logic of the lab analysis, unchanged); also returns start_idx."""
    y = df[stress_col].to_numpy()
    max_stress = y.max()
    threshold = frac_of_max * max_stress
    above = (y > threshold).astype(int)
    window = np.ones(min_consecutive, dtype=int)
    consecutive = np.convolve(above, window, mode="same")
    start_idx = np.argmax(consecutive >= min_consecutive)
    df_trim = df.iloc[start_idx:].copy().reset_index(drop=True)
    df_trim[strain_col] = df_trim[strain_col] - df_trim[strain_col].iloc[0]
    return df_trim, int(start_idx)


def process(df_raw):
    """Full pipeline on one specimen (numeric dataframe with COLS). Returns dict of stages and labels."""
    df_t, i0 = truncate(df_raw.copy())
    df_curve = df_t[["Tensile strain", "Tensile stress"]].copy()
    df_down = shrink_df(df_curve)
    df_trim, k = trim_initial_plateau(df_down)
    x = df_trim["Tensile strain"].values.astype(float)
    y = df_trim["Tensile stress"].values.astype(float)
    return dict(df_t=df_t, i0=i0, df_down=df_down, k=k, df_trim=df_trim,
                sigma_u=float(y.max()), ut=float(np.trapz(y, x) / 100.0), eps_end=float(x[-1]))
