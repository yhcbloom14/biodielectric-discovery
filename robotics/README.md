# robotics: OT-2 protocols for the film-forming mixtures

`generate_protocol.py` turns a table of mixtures into Opentrons OT-2 protocols with `OT2ProcGeneratorV7`
(package `matal`); `volumes.py` gives the aliquot volumes of one mixture. The robots and instruments are described in
Methods and Supplementary Notes 4–7.

## Where it is used in the article

| Article item | Files |
|---|---|
| Methods "Robotic preparation of nanocomposite films"; protocol generation for every batch | `generate_protocol.py`, `matal/robot/ot2/protocol_v7.py` (`OT2ProcGeneratorV7`) |
| Supplementary Note 4 (robotic dispensing volumes: 30 mg solids, 4.00 mL) | `volumes.py` |

## Contents

| Path | What it is |
|---|---|
| `generate_protocol.py` | Command-line tool: reads a composition table (or a ready batch table) and a configuration (YAML or JSON: source IDs and stock concentrations, labware, slots, water target), writes the batch table `<batch_sid>.samples.csv` (30 mg dry solids per mixture, water added to 4.00 mL) and calls `OT2ProcGeneratorV7`. |
| `volumes.py` | Aliquot volumes of one mixture: round(total mass × mass fraction / stock concentration); volumes of 50–100 µL are raised to 100 µL (minimum pipetting volume) and smaller ones dropped; water up to the total volume. `python volumes.py` prints the example of Supplementary Note 4. |
| `matal/` | Subset of the package `matal`: `robot/ot2/protocol_v7.py` (`OT2ProcGeneratorV7`) turns a batch table into an Opentrons JSON protocol (schema 7), a deck/source sheet, debug tables and label sheets; `robot/ot2/assets/template_v7.json` is the protocol template; `utils/` holds the ID and logging helpers. |
| `examples/` | Synthetic demo input (not a batch of the study): `compositions.csv`, six mixtures with target mass fractions (the first row is the example of Supplementary Note 4), and `config.yaml`, the batch ID, dry mass and volume per mixture, source IDs, stock concentrations and generator settings. |

## System requirements

- Tested on macOS 26.6 (Apple M2, 8 CPU cores, 16 GB RAM) with Python 3.12.4. `requirements.txt` gives Python
  3.10–3.12; the tested versions are in `requirements-tested.txt`.
- No special hardware is needed to generate protocols. The protocols run on an Opentrons OT-2 with a P1000
  single-channel GEN2 pipette and are loaded in the Opentrons App (JSON protocol schema 7).
- Ghostscript on the `PATH` only to print sample labels (`--label-types`); the demo runs without it.

## Installation

```bash
python -m pip install -r requirements.txt
```

## Demo

Run from the `robotics/` folder:

```bash
python volumes.py
python generate_protocol.py examples/compositions.csv --config examples/config.yaml --out demo_output
```

Expected output:
- **`volumes.py`** prints the Supplementary Note 4 example: MMT 1.50 mL, CMC 0.60 mL, ALG 0.20 mL, CAR 0.50 mL
  (2.80 mL of stocks, 30.00 mg of solids) plus 1.20 mL water.
- **`generate_protocol.py`** prints `6 mixtures -> demo_output/bEB-T100.samples.csv` and
  `protocol bEO-T101: demo_output/bEO-T101/bEO-T101.ot2_proc.json`. The batch table has the samples `bES-T101` to
  `bES-T106`; in `bES-T106` the glycerol aliquot (40 µL) is below 50 µL and is dropped, so the mixture has 29.40 mg
  of solids. `demo_output/bEO-T101/` holds the JSON protocol (schema 7, 317 commands), `debug.configs.yml`,
  `debug.samples.csv`, `debug.ot2_wells.csv`, `debug.ot2_steps.csv`, `debug.sources.csv` (seven stock tubes and
  13.74 mL of water) and an empty `labels.pdf`.

Running a protocol requires the OT-2.

## Instructions for use

```bash
python volumes.py --fractions MMT=0.5 CMC=0.15 ALG=0.10 CAR=0.25 --stocks MMT=10 CMC=7.5 ALG=15 CAR=15 --mass 30 --volume 4000
python generate_protocol.py compositions.csv --config config.yaml --out ot2_out
# compositions.csv: one row per mixture, one column per component code (MMT, CMC, ...), target mass fractions;
#                   or a ready batch table (sample_sid, src1_sid, src1_frc, src1_mas, src1_vol, ..., mass)
# -> ot2_out/<batch_sid>.samples.csv
# -> ot2_out/<proc_sid>/<proc_sid>.ot2_proc.json and debug tables (one folder per protocol of at most
#    n_samples_per_proc mixtures)
python generate_protocol.py compositions.csv --config config.yaml --out ot2_out --label-types ot2_src,ot2_dst   # with label sheets
```

The configuration has `batch_sid`, `total_mass_mg`, `total_volume_ul`, `sources` (component code → source ID and
stock concentration in mg/mL) and `generator` (settings passed to `OT2ProcGeneratorV7`); `examples/config.yaml` lists
them with comments. Liquid-handling settings of the generator (`get_default_configs()` in `protocol_v7.py`): P1000,
at most 800 µL per draw, aspiration 5 mm above the source bottom at 137.35 µL/s, 100 µL air gap, dispense near the
target rim, blow-out; per-source slow rates, waits and pauses are set per batch in the `generator` section.

Notes:
- `label_types=''` (the default) writes an empty label sheet. Printed labels need Ghostscript and the fonts Iosevka,
  Inconsolata LGC and OCR-B in `matal/robot/ot2/assets/fonts/`, which are not redistributed here.
- The command IDs (random UUIDs) and the `created` time stamp in the JSON protocol change from run to run; the steps,
  volumes and positions do not.
- Importing `matal` creates empty `cache/`, `batch/`, `model/` and `ot2_proc/` folders next to it
  (`matal/configs.py`).

## Licence

MIT, see LICENSE at the repository root.
