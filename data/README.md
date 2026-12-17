# Data

The machine-learning training and held-out testing datasets of the article are deposited in the Zenodo record
(https://doi.org/10.5281/zenodo.25223636, CC BY 4.0); they are not stored in this repository. Place the two Excel
workbooks into `data/ann/`. Only this README is tracked by git; everything else under `data/` is ignored.

## Layout

```
data/
└── ann/                model training and held-out testing datasets:
                        Supplementary_Data_Feasibility.xlsx (2,970 training + 330 testing formulations)
                        Supplementary_Data_Properties.xlsx  (286 training + 32 testing formulations)
```

## How each component finds its data

| Component | Inputs | How the code is pointed to it |
|---|---|---|
| `llm_mining/` | Synthetic demo records in `llm_mining/examples/` or live OpenAlex queries | Input and output paths are given on the command line of `llm_mining/pipeline/*` (see `llm_mining/README.md`). |
| `llm_validation/` | Synthetic demo records in `llm_validation/examples/` or user-supplied JSONL tables | Input and output paths are given on the command line of `llm_validation/validate/*` (see `llm_validation/README.md`). |
| `robotics/` | Synthetic demo table in `robotics/examples/` or user composition tables | Batch composition tables are given on the command line of `robotics/generate_protocol.py`. |
| `property_labels/` | Synthetic instrument exports in `property_labels/*/examples/` or user instrument exports | Folders and tables are given on the command line, e.g. `python tensile/extract_tensile_labels.py <tensile exports> --out tensile_labels`. |
| `ann/` | `data/ann/Supplementary_Data_Feasibility.xlsx` and `data/ann/Supplementary_Data_Properties.xlsx` | Excel/CSV tables and output folders are given on the command line of `ann/scripts/*` (see `ann/README.md`); `formulation_ml/data.py` reads the two-sheet Zenodo `.xlsx` workbooks directly. |
| `agentic_platform/` | — | Self-contained reference module (`agentic_platform/bscore.py`) and tool schemas (`agentic_platform/tool_schemas.json`); open-access forward prediction and run replay are hosted at https://design.miami-lab.org. |
