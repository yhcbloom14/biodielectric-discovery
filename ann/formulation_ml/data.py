"""Input tables, formulation-level splits, min-max target scaling and search-space specifications
(Methods; Supplementary Notes 2 and 9).

Feasibility table (CSV, XLSX or Parquet), one row per screened formulation:
    formulation_id (or SampleID), the 19 component columns (mass fractions summing to 1), feasible (0/1 or True/False)
    optional: stage ("exploration" | "refinement", or "distance-based" | "variance-based"), split ("train" | "test")
Property table, one row per formulation (or per replicate measurement of a formulation):
    formulation_id (or SampleID), the 19 component columns, loop/Round (1-8), split ("train" | "test"),
    TVis (%), sigma_u (MPa), U_T (MJ m-3), kappa (at 100 kHz); missing labels are empty cells.

Two-sheet Zenodo workbooks (sheets "Training" and "Testing", with title/note rows above the header row) are also
accepted directly when `sheet` is omitted.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .components import COMPONENTS, as_matrix

ID = "formulation_id"
FEASIBLE = "feasible"
PROPERTIES: tuple[str, ...] = ("TVis", "sigma_u", "U_T", "kappa")
HEADS: tuple[str, ...] = ("FE",) + PROPERTIES

# Column aliases used in the Zenodo Supplementary Data workbooks.
COLUMN_ALIASES: dict[str, str] = {
    "SampleID": ID,
    "Sample ID": ID,
    "Feasibility": FEASIBLE,
    "Stage": "stage",
    "Round": "loop",
    "Objective": "objective",
    "TransVis (%)": "TVis",
    "TensileStrength (MPa)": "sigma_u",
    "TensileToughness (MJ/m3)": "U_T",
    "TensileToughness (MJ m-3)": "U_T",
    "DielectricConstant (100 kHz)": "kappa",
}
STAGE_ALIASES: dict[str, str] = {
    "distance-based": "exploration",
    "variance-based": "refinement",
}

def _read_excel_sheet(path: Path, sheet_name: str | int) -> pd.DataFrame:
    """Read one Excel sheet, automatically locating the header row when title/note banners precede the table."""
    preview = pd.read_excel(path, sheet_name=sheet_name, header=None, nrows=12)
    header_row = 0
    for r in range(len(preview)):
        row_vals = {str(v).strip() for v in preview.iloc[r].tolist() if pd.notna(v)}
        if ("LAP" in row_vals and "CMC" in row_vals) or ID in row_vals or "SampleID" in row_vals:
            header_row = r
            break
    df = pd.read_excel(path, sheet_name=sheet_name, header=header_row)
    return df.dropna(how="all").reset_index(drop=True)


def _normalize_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Map Zenodo workbook column names, boolean feasibility flags, stage labels and wt.% compositions."""
    df = df.copy()
    rename = {c: COLUMN_ALIASES[c] for c in df.columns if c in COLUMN_ALIASES and COLUMN_ALIASES[c] not in df.columns}
    if rename:
        df = df.rename(columns=rename)
    if "stage" in df.columns:
        s = df["stage"].astype(str).str.strip()
        df["stage"] = s.map(lambda v: STAGE_ALIASES.get(v, v))
    if all(c in df.columns for c in COMPONENTS) and len(df):
        x = df[list(COMPONENTS)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        row_sums = np.nansum(x, axis=1)
        med = float(np.nanmedian(row_sums)) if len(row_sums) else 1.0
        if 99.0 <= med <= 101.0:
            x = x / 100.0
        df[list(COMPONENTS)] = x
    return df


def read_table(path: str | Path, sheet: str | None = None, columns: Sequence[str] | None = None) -> pd.DataFrame:
    """Read a .csv, .xlsx/.xls or .parquet table; two-sheet Zenodo workbooks ('Training' + 'Testing') are merged with a
    `split` column when `sheet` is None."""
    path = Path(path)
    suffix = path.suffix.lower()
    cols = list(columns) if columns is not None else None
    if suffix in (".xlsx", ".xls"):
        if sheet is None:
            xl = pd.ExcelFile(path)
            names = list(xl.sheet_names)
            if "Training" in names and "Testing" in names:
                tr = _normalize_schema(_read_excel_sheet(path, "Training"))
                te = _normalize_schema(_read_excel_sheet(path, "Testing"))
                if "split" not in tr.columns:
                    tr["split"] = "train"
                if "split" not in te.columns:
                    te["split"] = "test"
                df = pd.concat([tr, te], ignore_index=True)
            else:
                df = _normalize_schema(_read_excel_sheet(path, 0))
        else:
            df = _normalize_schema(_read_excel_sheet(path, sheet))
        return df[cols] if cols is not None else df
    if suffix == ".parquet":
        return _normalize_schema(pd.read_parquet(path, columns=cols))
    df = _normalize_schema(pd.read_csv(path))
    return df[cols] if cols is not None else df


def _coerce_feasible(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series.astype(int)
    mapped = series.map(
        lambda v: 1 if v in (1, True, "1", "True", "true", "TRUE")
        else (0 if v in (0, False, "0", "False", "false", "FALSE") else v)
    )
    return pd.to_numeric(mapped, errors="raise").astype(int)


def load_feasibility(path: str | Path, sheet: str | None = None) -> pd.DataFrame:
    """Read and check a feasibility table (19 composition columns summing to 1, a 0/1 `feasible` label)."""
    df = read_table(path, sheet)
    for c in (ID, FEASIBLE):
        if c not in df.columns:
            raise ValueError(f"feasibility table needs column {c!r}")
    as_matrix(df)
    df[FEASIBLE] = _coerce_feasible(df[FEASIBLE])
    if not set(df[FEASIBLE].unique()) <= {0, 1}:
        raise ValueError("feasible must be 0 or 1")
    return df.reset_index(drop=True)


def load_properties(path: str | Path, sheet: str | None = None) -> pd.DataFrame:
    """Read and check a property table; property columns that are missing are added as empty (NaN) labels."""
    df = read_table(path, sheet)
    if ID not in df.columns:
        raise ValueError(f"property table needs column {ID!r}")
    as_matrix(df)
    for p in PROPERTIES:
        if p not in df.columns:
            df[p] = np.nan
        df[p] = pd.to_numeric(df[p], errors="coerce")
    return df.reset_index(drop=True)


def random_split(ids: pd.Series, test_fraction: float, seed: int) -> pd.Series:
    """Formulation-level split (Supplementary Note 2): a Series formulation_id -> "train" | "test"."""
    uniq = np.array(sorted(pd.unique(ids.astype(str))))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(uniq))
    n_test = int(round(test_fraction * len(uniq)))
    split = np.full(len(uniq), "train", dtype=object)
    split[perm[:n_test]] = "test"
    return pd.Series(split, index=uniq, name="split")


def group_folds(ids: pd.Series, n_folds: int, seed: int) -> pd.Series:
    """Formulation-level fold assignment (Supplementary Note 9): formulation_id -> fold (0..n_folds-1). All rows of
    a formulation (replicates, UIP copies) share one fold."""
    uniq = np.array(sorted(pd.unique(ids.astype(str))))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(uniq))
    fold = np.empty(len(uniq), dtype=int)
    fold[perm] = np.arange(len(uniq)) % n_folds
    return pd.Series(fold, index=uniq, name="fold")


@dataclass
class MinMaxTargets:
    """Min-max scaling of the property targets (Supplementary Note 9), fitted on the measured training rows only
    (no UIP copies). A constant property gets a span of 1."""
    lo: dict[str, float] = field(default_factory=dict)
    hi: dict[str, float] = field(default_factory=dict)

    @classmethod
    def fit(cls, df: pd.DataFrame) -> "MinMaxTargets":
        lo, hi = {}, {}
        for p in PROPERTIES:
            y = df[p].to_numpy(dtype=float)
            y = y[np.isfinite(y)]
            if len(y):
                lo[p], hi[p] = float(y.min()), float(y.max())
        return cls(lo, hi)

    def span(self, p: str) -> float:
        s = self.hi[p] - self.lo[p]
        return s if s > 0 else 1.0

    def transform(self, p: str, y):
        return (np.asarray(y, dtype=float) - self.lo[p]) / self.span(p)

    def inverse(self, p: str, z):
        return np.asarray(z, dtype=float) * self.span(p) + self.lo[p]

    def to_dict(self) -> dict:
        return {"lo": dict(self.lo), "hi": dict(self.hi)}

    @classmethod
    def from_dict(cls, d: dict) -> "MinMaxTargets":
        return cls({k: float(v) for k, v in d["lo"].items()}, {k: float(v) for k, v in d["hi"].items()})


def compositions(df: pd.DataFrame) -> np.ndarray:
    """(n, 19) composition matrix of a table, in the column order COMPONENTS."""
    return as_matrix(df, COMPONENTS)


def suggest_from_space(trial, space: Mapping[str, Sequence]) -> dict[str, Any]:
    """Draw one configuration for an Optuna trial from a search-space specification of configs/*.json:
    {name: ["int", lo, hi(, step)] | ["float", lo, hi] | ["log", lo, hi] | ["cat", [choices]] | ["fixed", value]}."""
    v: dict[str, Any] = {}
    for name, spec in space.items():
        kind = spec[0]
        if kind == "int":
            v[name] = trial.suggest_int(name, int(spec[1]), int(spec[2]), step=int(spec[3]) if len(spec) > 3 else 1)
        elif kind == "float":
            v[name] = trial.suggest_float(name, float(spec[1]), float(spec[2]))
        elif kind == "log":
            v[name] = trial.suggest_float(name, float(spec[1]), float(spec[2]), log=True)
        elif kind == "cat":
            v[name] = trial.suggest_categorical(name, list(spec[1]))
        elif kind == "fixed":
            v[name] = spec[1]
        else:
            raise ValueError(f"unknown kind {kind!r} for {name}")
    return v
