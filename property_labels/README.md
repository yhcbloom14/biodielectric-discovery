# property_labels: tensile and dielectric labels from measured curves

Scripts that turn the curves recorded by the robotic tensile and dielectric measurements into the property labels
used to train the models: ultimate tensile strength σu and tensile toughness UT from stress–strain curves, and the
dielectric constant κ from impedance spectra.

## Where it is used in the article

| Article item | Files |
|---|---|
| Supplementary Note 7, "Tensile testing and specimen handling" (stress–strain processing, σu and UT, equation (S9)); Supplementary Fig. 12 | `tensile/stress_strain.py`, `tensile/extract_tensile_labels.py` |
| Methods "Automated dielectric characterization"; Supplementary Note 7, "Dielectric measurement" (equations (S10) and (S11)) | `dielectric/kappa.py` |
| Supplementary Note 8 (robotic and manual measurements) | the same scripts, applied to both methods |

## Contents

| Path | What it computes |
|---|---|
| `tensile/stress_strain.py` | Reads Bluehill Universal CSV exports and processes each curve: start at the last non-positive force, re-zero strain, first stress = 0; downsample to 160 points keeping the maximum; remove the initial slack (first point whose centred 5-point window lies above 1% of the maximum stress), re-zero strain; σu = maximum engineering stress; UT = trapezoidal area (MPa × %) / 100 in MJ m⁻³. |
| `tensile/extract_tensile_labels.py` | Applies `stress_strain.process` to every specimen of every export and averages the valid specimens of each formulation. Specimens whose label starts with "X" are excluded. |
| `dielectric/kappa.py` | Equations (S10) and (S11): C* = 1/(jωZ*), ε′ = C′d/(ε₀A), ε″ = C″d/(ε₀A), tan δ = ε″/ε′; κ = ε′ at 100 kHz (closest recorded frequency, no interpolation); one spectrum per film, and the κ values of the three independently prepared films of a formulation are averaged. |
| `tensile/examples/`, `dielectric/examples/` | Synthetic demo input (not measured data from the study). |

## System requirements

- Tested on macOS 26.6 (Apple M2, 8 CPU cores, 16 GB RAM) with Python 3.12.4. `requirements.txt` gives Python
  3.10–3.12; the tested versions are in `requirements-tested.txt`.
- No special hardware. The scripts read exports of Instron Bluehill Universal (stress–strain curves) and Metrohm
  Autolab NOVA or the automated measurement stage (impedance spectra).

## Installation

```bash
python -m pip install -r requirements.txt
```

## Demo

Input:
- `tensile/examples/synthetic_film.csv`, in the layout of a Bluehill Universal CSV export: a results table and one
  raw-data block for each of four specimens; specimen `X4` is marked as excluded;
- `dielectric/examples/spectra/`, two impedance spectra in the NOVA export layout, computed for an ideal parallel RC
  film (50 µm, 1 cm², relative permittivity 10.0 and 10.4, loss tangent 0.02 at 100 kHz), and
  `dielectric/examples/thickness.csv`, which assigns both films to one formulation.

Run from the `property_labels/` folder:

```bash
python -m pip install -r requirements.txt
cd tensile && python extract_tensile_labels.py examples --out demo_output && cd ..
cd dielectric && python kappa.py examples/spectra --thickness examples/thickness.csv --format nova --area-cm2 1.0 --out demo_output && cd ..
```

Expected output:
- **Tensile.** `tensile/demo_output/specimens.csv` has 4 specimens; `X4` is excluded. `formulations.csv` gives
  `synthetic_film` with n_valid = 3, σu = 40.0 ± 5.0 MPa and UT = 2.46 ± 0.31 MJ m⁻³ (mean ± s.d.).
- **Dielectric.** `dielectric/demo_output/films.csv` gives κ = 10.0 and 10.4 at 100 kHz (tan δ = 0.020) for the two
  films of `synthetic_formulation`; `formulations.csv` gives a mean of 10.2 and an s.d. of 0.28. Per-frequency
  tables are written to `dielectric/demo_output/spectra/`.

## Instructions for use

Run each line from the `property_labels/` folder:

```bash
python tensile/extract_tensile_labels.py RAW_DIR --out tensile_labels                         # σu, UT
python dielectric/kappa.py SPECTRA_DIR --thickness thickness.csv --format nova --area-cm2 1.0 --out kappa_out   # κ
```

- `extract_tensile_labels.py`: one or more folders of exports; `--pattern` selects the files (default `*.csv`).
- `kappa.py`: `--format nova` reads NOVA exports and `--format robot` the CSV files of the automated stage;
  `--report-hz` sets the reporting frequencies, the first of which is used for κ (default 100 kHz).

Input formats:

| Data | Form | Expected columns / content |
|---|---|---|
| Tensile exports | Bluehill CSV, one file per formulation | "Results Table 1" (specimen label, width, thickness, …) + per-specimen blocks `Time, Displacement, Tensile strain, Force, Tensile stress, Tensile displacement` (s, mm, %, N, MPa, mm) |
| Impedance exports | NOVA .xlsx/.csv/.txt (`--format nova`) or stage CSV (`--format robot`), one file per film | `Frequency (Hz), Z' (Ω), -Z'' (Ω)` or `Frequency, H_Real, H_Imaginary` |
| Thickness tables | CSV | `spectrum,formulation,thickness_um`, one row per film (spectrum = file name without extension) |

Outputs:
- `extract_tensile_labels.py` writes `specimens.csv` (formulation, specimen, label, excluded, thickness_mm,
  sigma_u_MPa, U_T_MJ_m3, strain_end_pct) and `formulations.csv` (n_valid, mean and s.d. of sigma_u and U_T,
  meets_min_3_valid).
- `kappa.py` writes `spectra/<spectrum>.csv` (frequency_Hz, Z', -Z'', C', C'', eps', eps'', tan delta),
  `films.csv` (κ and tan δ at 100 kHz per film) and `formulations.csv` (n_films, mean and s.d. of κ per formulation).

## Reproducing the results in the article

The processed formulation-level property labels of the study are provided in `Supplementary_Data_Properties.xlsx` in
the Zenodo record (https://doi.org/10.5281/zenodo.25223636). To extract labels from your own raw instrument exports:

| Result | Command |
|---|---|
| σu and UT labels; Supplementary Fig. 12 | `cd tensile && python extract_tensile_labels.py <tensile exports> --out tensile_labels` |
| κ labels (100 kHz) | `cd dielectric && python kappa.py <spectra> --thickness <thickness table> --format nova --area-cm2 1.0 --out kappa_out` |

`tensile_labels/formulations.csv` gives the σu and UT labels of each formulation (mean of the valid specimens) and
`kappa_out/formulations.csv` the κ label of each formulation (mean of its three independently prepared films at
100 kHz).

## Licence

MIT, see LICENSE at the repository root.
