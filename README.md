# Code for "Robotic Discovery and Agentic Design of Biobased Dielectric Nanocomposites for Transient Electronics"

This repository holds the code of the study and the prompts and schemas of its LLM steps:
1. LLM-assisted literature mining to build a component library (prompt templates and a six-step pipeline), and its
   validation;
2. OT-2 protocols for the film-forming mixtures, and the extraction of the tensile and dielectric labels from the
   measured curves;
3. machine learning:
   - an ANN classifier ensemble for film feasibility, with the diversity-driven and uncertainty-based sampling;
   - a hierarchical ANN ensemble (a shared residual encoder with one feasibility head and four property heads) for
     property prediction, with Optuna hyperparameter search and multi-stage active learning;
   - uncertainty-informed data augmentation, SHAP attribution and the comparison of sampling strategies;
4. qualification, Balance Score (`B-Score`) ranking and structured tool definitions of the LLM agent that designs
   interdigitated capacitors with COMSOL simulations.

All code is plain Python scripts; there are no notebooks. The examples in this repository are synthetic; the
experimental training and testing datasets (`Supplementary_Data_Feasibility.xlsx` and
`Supplementary_Data_Properties.xlsx`) are deposited in the Zenodo record of the article
(https://doi.org/10.5281/zenodo.25223636); see Data below.

## Repository layout

| Folder | Article sections | Content |
|---|---|---|
| [`llm_mining/`](llm_mining/) | Methods, "LLM-assisted literature mining for component library construction"; Supplementary Note 1; Supplementary Tables 1 and 2; Supplementary Figs. 1–3 | Queries, prompt templates (Templates 1–3 and the additive-focused screening) and output schemas; six short pipeline steps: retrieval and record filters, eligibility screening, material extraction, merging and family counts, additive-focused searches by additive class, mechanical values; synthetic examples |
| [`llm_validation/`](llm_validation/) | Supplementary Note 1, "Validation"; Templates V1 and V2 | Validation prompts, system prompt and schemas; script checks, the independent re-check with Claude Opus 4.8, robustness of the claims, the blinded human sample and the validation-table measures; synthetic examples |
| [`robotics/`](robotics/) | Methods, "Robotic preparation of nanocomposite films"; Supplementary Note 4 | OT-2 protocol generator (`OT2ProcGeneratorV7`) and dispensing volumes |
| [`property_labels/`](property_labels/) | Methods, "Mechanical characterization", "Automated dielectric characterization"; Supplementary Notes 7 and 8 | Stress–strain curves → σu and UT; impedance spectra → κ |
| [`ann/`](ann/) | Methods, ANN sections, "Formulation selection during active learning", "Training-data augmentation and sensitivity analysis", "Feature attribution and rank correlation", "Computational comparison of sampling strategies"; Supplementary Notes 2, 3, 9–12 and 14 | Package `formulation_ml` and one script per analysis: classifier ensemble, screening batches, latent map (Fig. 2e), hierarchical ensemble, active-learning selection (equation 3), UIP and the augmentation-ratio study, SHAP and rank correlation, recognition scores, space counts, comparison of sampling strategies (Fig. 3i), forward prediction |
| [`agentic_platform/`](agentic_platform/) | Methods, "Agentic design workflow", "Electrostatic simulations", "Design qualification and ranking"; Supplementary Notes 15, 16 and 18; Figs. 5 and 6; Supplementary Movie 7 | Qualification and `B-Score` ranking module (equations 4 and 5), schemas of the 16 agent tools, and documentation of the open-access web platform |
| [`data/`](data/) | — | Where the two Zenodo datasets (https://doi.org/10.5281/zenodo.25223636) are placed; only its README is part of the repository |

**Where the article points to this repository**
- Code availability: the whole repository (`https://github.com/yhcbloom14/biodielectric-discovery`).
- Supplementary Note 1: the prompts, output schemas and scripts of the literature mining (`llm_mining/`) and the
  validation prompts, system prompt, schemas and validation scripts (`llm_validation/`).
- Supplementary Note 2: the sampling strategies and the classifier ensemble (`ann/formulation_ml/classifier.py`,
  `acquisition.py`; `ann/scripts/train_feasibility_classifier.py`, `select_screening_batch.py`); the code of Fig. 2e
  (`ann/scripts/latent_map.py`, with `ann/formulation_ml/latent.py`).
- Supplementary Notes 3 and 14, the counting code: `ann/scripts/count_spaces.py`.
- Supplementary Note 7, the curve-processing code (`property_labels/tensile/`) and the conversion code
  (`property_labels/dielectric/kappa.py`).
- Supplementary Note 9, the acquisition function, the hierarchical ANN ensemble and the retrospective retraining:
  `ann/formulation_ml/acquisition.py`, `hierarchical.py`, `pipeline.py`; `ann/scripts/select_al_batch.py`,
  `train_hierarchical_ensemble.py`, `recognition_scores.py`.
- Supplementary Note 10, the augmentation code: `ann/formulation_ml/uip.py`, `ann/scripts/uip_ratio_study.py`.
- Supplementary Note 11, the benchmark code: `ann/scripts/sampling_benchmark.py`.
- Supplementary Note 12, the SHAP and rank-correlation code: `ann/formulation_ml/attribution.py`,
  `ann/scripts/compute_shap.py`.
- Supplementary Notes 15, 16 and 18 and Code availability, the platform: `agentic_platform/`; see
  [Accessing the web platform](#accessing-the-web-platform) below and [`agentic_platform/README.md`](agentic_platform/README.md).

## System requirements

The code was tested on macOS (Apple Silicon, 8 CPU cores, 16 GB RAM) with Python 3.12. Each folder lists its packages
in `requirements.txt`; tested versions are in `requirements-tested.txt` where a folder has one.

| Folder | Python | Other requirements |
|---|---|---|
| `llm_mining/` | ≥ 3.10 | Network access to OpenAlex and an Anthropic API key, only to run the steps without `--mock` |
| `llm_validation/` | ≥ 3.9 (standard library) | An Anthropic API key, only for live model calls |
| `robotics/` | 3.10–3.12 | An Opentrons OT-2, only to run the protocols; Ghostscript, only to print labels |
| `property_labels/` | 3.10–3.12 | None; the scripts read instrument exports |
| `ann/` | 3.10–3.12 | A GPU (`--device cuda`), recommended for full-scale hyperparameter searches and retraining |
| `agentic_platform/` | ≥ 3.10 | None for `bscore.py` and tests; COMSOL Multiphysics licence and an LLM API key, only for live design on the platform |

## Installation

Use one virtual environment per folder, for example:

```bash
python3.12 -m venv .venv && source .venv/bin/activate
cd ann && python -m pip install -r requirements.txt
```

## Demo

Every folder README has a Demo section, with its input, commands and expected output. The demos use synthetic inputs
or mock LLM calls; none needs external data, an API key or instruments.

| Folder | Demo | Expected output |
|---|---|---|
| `llm_mining/` | the six steps in `--mock` mode on synthetic records | see `llm_mining/README.md` |
| `llm_validation/` | (i)–(iv) in `--mock` mode on synthetic articles | see `llm_validation/README.md` |
| `robotics/` | dispensing volumes; OT-2 protocol of six synthetic mixtures | see `robotics/README.md` |
| `property_labels/` | tensile labels and κ from synthetic files | see `property_labels/README.md` |
| `ann/` | tests, then every analysis on synthetic tables with small settings; a small comparison of sampling strategies | see `ann/README.md` |
| `agentic_platform/` | tests and synthetic qualification / `B-Score` ranking demo | see `agentic_platform/README.md` |

## Instructions for use

See the Instructions for use section of each folder README.

## Accessing the web platform

The web platform is hosted at https://design.miami-lab.org and supports both open access without sign-in and live
agentic design runs via an access code (full details in [`agentic_platform/README.md`](agentic_platform/README.md)):

1. **Open access without sign-in (forward prediction and 60-pF design demo)**
   - **Forward prediction** (`https://design.miami-lab.org/prediction`): choose up to four of the 19 library components
     and mass-fraction ranges to obtain feasible formulations with predicted $\sigma_{\text{u}}$, $U_{\text{T}}$ and
     $\kappa$ (ensemble mean ± 95 % CI) and CSV export.
   - **Interactive 60-pF design demo** (`https://design.miami-lab.org/device-design`): visitors open the recorded 60-pF
     agentic design run from the article (`39` simulations across five rounds) directly (or under the *Replay* toggle
     when signed in), stepping through the search event by event together with the audited report, the four selected
     role cards and the three-dimensional electric-potential views without waiting for new simulations.
2. **Live agentic device design (access code sign-in)**
   - Open `https://design.miami-lab.org/access` and enter an access code (or open the one-click reviewer sign-in link
     provided in the submission notes during peer review) to launch new live design runs on `/device-design`.
   - **Peer-review quota and queueing**: a shared pre-approved pool of **20 complete live runs** is reserved for
     anonymous peer review (`20 of 20 runs left` displayed after sign-in; one live run executes at a time and concurrent
     submissions queue automatically; ~2–3 hours per converged run).
   - **Requesting an access code**: researchers (or reviewers if additional runs are needed) can request an access code
     at `https://design.miami-lab.org/request-access` or from the corresponding author (`checp@umd.edu`).

## Reproducing the results in the article

After unpacking `Supplementary_Data_Feasibility.xlsx` (3,300 formulations: 2,970 training + 330 testing) and
`Supplementary_Data_Properties.xlsx` (318 formulations: 286 training + 32 testing) from the Zenodo record into
`data/ann/`:

```bash
cd ann
# Feasibility classifier ensemble (90/10 split; Fig. 2, Supplementary Note 2)
python scripts/train_feasibility_classifier.py --data ../data/ann/Supplementary_Data_Feasibility.xlsx \
    --fixed configs/feasibility_classifier_selected.json --out runs/classifier

# Hierarchical ANN ensemble (Supplementary Table 7 architectures; Fig. 3g, Supplementary Figs. 17 and 18)
python scripts/train_hierarchical_ensemble.py \
    --feasibility ../data/ann/Supplementary_Data_Feasibility.xlsx \
    --properties ../data/ann/Supplementary_Data_Properties.xlsx \
    --fixed-members configs/hierarchical_members_table7.json --device cuda --out runs/hier_loop8

# UIP augmentation-ratio study, SHAP attributions and component recognition scores (Figs. 3g, 3h and 4a)
python scripts/uip_ratio_study.py --feasibility ../data/ann/Supplementary_Data_Feasibility.xlsx \
    --properties ../data/ann/Supplementary_Data_Properties.xlsx \
    --fixed-members configs/hierarchical_members_table7.json --device cuda --out runs/uip
python scripts/compute_shap.py --kind hierarchical --members runs/hier_loop8/member_*.pt \
    --explain ../data/ann/Supplementary_Data_Properties.xlsx --split train --out runs/shap
python scripts/recognition_scores.py --final-members runs/hier_loop8/member_*.pt \
    --feasibility ../data/ann/Supplementary_Data_Feasibility.xlsx \
    --properties ../data/ann/Supplementary_Data_Properties.xlsx --out runs/recognition
```

## Data

This repository holds no measured experimental data. The datasets are provided as:
- **the Zenodo record of the article (https://doi.org/10.5281/zenodo.25223636, CC BY 4.0):**
  - training and held-out testing datasets of the film-forming feasibility and active-learning property-prediction
    models (`Supplementary_Data_Feasibility.xlsx` and `Supplementary_Data_Properties.xlsx`);
- **the paper and its Supplementary Information**, together with the open-access platform at
  https://design.miami-lab.org for forward prediction, replay of recorded agentic design runs and access-code sign-in
  for live design runs (see [`agentic_platform/README.md`](agentic_platform/README.md)).

Place the Zenodo files into `data/ann/` as described in [`data/README.md`](data/README.md).

## Licence

- Code: MIT (see [`LICENSE`](LICENSE)).
- Data in the Zenodo record: CC BY 4.0.

## Citation

Please cite the article and its companion Zenodo dataset record (https://doi.org/10.5281/zenodo.25223636); see [`CITATION.cff`](CITATION.cff).

## Contact

Po-Yen Chen (`checp@umd.edu`), Department of Chemical and Biomolecular Engineering, University of Maryland, College
Park, MD 20740, USA.
