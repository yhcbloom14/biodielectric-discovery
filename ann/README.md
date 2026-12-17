# Machine learning: feasibility classifier, hierarchical ANN ensemble, active learning, UIP, SHAP and sampling-strategy comparison

This folder holds the machine-learning code of the study, one Python package (`formulation_ml/`) with command-line
scripts (`scripts/`). It covers:
- **Film feasibility.** The ANN classifier ensemble trained on the screening data; the two Monte Carlo procedures
  that chose the screening batches, diversity-driven exploration and uncertainty-based refinement; and the
  two-dimensional latent map of one classifier network (Fig. 2e).
- **Property prediction.** The hierarchical ANN ensemble: a shared encoder, one feasibility head and four property
  heads (TVis, σu, UT and κ). Its hyperparameters are searched with five-fold cross-validation, and five members are
  chosen by a structural-diversity rule.
- **Active-learning selection.** Candidates are scored with the acquisition function of equation (3) inside a Monte
  Carlo search.
- **Uncertainty-informed perturbation (UIP).** Augmentation of the training data, and a study of augmentation ratios.
- **Attribution and counts.**
  - SHAP attributions and Spearman rank correlations, and the cumulative recognition score.
  - The sizes of the formulation space and of the design space.
- **Sampling-strategy comparison.** Random sampling, diversity sampling, Bayesian optimization and multi-stage
  active learning on a fixed pool of formulations, in one script (Fig. 3i, Supplementary Fig. 20).

## Where it is used in the article

| Article item | Files |
|---|---|
| Code availability; Data availability | this folder (code); the Zenodo record, https://doi.org/10.5281/zenodo.25223636 (training and testing datasets) |
| Methods, "ANN classifier ensemble for film feasibility"; Supplementary Note 2; Supplementary Figs. 10 and 11 | `formulation_ml/classifier.py`, `formulation_ml/acquisition.py`, `scripts/train_feasibility_classifier.py`, `scripts/select_screening_batch.py` |
| Supplementary Note 2, "Two-dimensional latent map of the feasibility classifier" (the note refers here for the code of Fig. 2e); Fig. 2e | `formulation_ml/latent.py`, `scripts/latent_map.py` |
| Methods, "Hierarchical ANN ensemble for property prediction"; Supplementary Note 9; Supplementary Table 7; Supplementary Figs. 15, 17 and 18; Fig. 3g | `formulation_ml/hierarchical.py`, `formulation_ml/pipeline.py`, `scripts/train_hierarchical_ensemble.py` |
| Methods, "Active-learning selection" (equation 3); Supplementary Note 9; Supplementary Table 6; Supplementary Fig. 16 | `formulation_ml/acquisition.py`, `scripts/select_al_batch.py`, `configs/acquisition_schedule.json` |
| Methods, "Training-data augmentation and sensitivity analysis"; Supplementary Note 10; Fig. 3g; Supplementary Fig. 19 | `formulation_ml/uip.py`, `scripts/uip_ratio_study.py` |
| Methods, "Computational comparison of sampling strategies"; Supplementary Note 11 (the note refers here for the benchmark code); Fig. 3i; Supplementary Fig. 20 | `scripts/sampling_benchmark.py` (with `formulation_ml/uip.py`, `formulation_ml/hierarchical.py` and `configs/hierarchical_members_table7.json`) |
| Methods, "Feature attribution and rank correlation"; Supplementary Note 12; Fig. 3h; Fig. 4a; Supplementary Figs. 11 and 21 | `formulation_ml/attribution.py`, `scripts/compute_shap.py`, `scripts/recognition_scores.py` |
| Supplementary Note 3 (size of the formulation space; Supplementary Fig. 6) and Supplementary Note 14 (size of the design space) | `formulation_ml/components.py`, `scripts/count_spaces.py` (with `--enumerate-grid`, the number of predicted-feasible grid formulations) |
| Equations (1) (prediction uncertainty) and (2) (MRE) | `formulation_ml/metrics.py`, `scripts/predict.py` |
| Forward prediction for any formulation table, outside the platform of Fig. 6 and Supplementary Note 18 | `scripts/predict.py` |

## Contents

| Path | Content |
|---|---|
| `formulation_ml/components.py` | Component order and classes. Random compositions for the Monte Carlo searches. Grid enumeration. Counts of equation (S6), the 1 wt.% grid and the interdigitated-capacitor (IDC) layouts. |
| `formulation_ml/data.py` | Input schemas and table reading. Formulation-level splits and folds. Min–max target scaling. Search-space format of `configs/`. |
| `formulation_ml/metrics.py` | Equations (1) and (2); ensemble mean, s.d. and uncertainty columns. |
| `formulation_ml/classifier.py` | Feasibility classifier: network, loading of weight files, training, five-fold CV F1, Optuna search, ensemble at a mean probability of 0.75. |
| `formulation_ml/latent.py` | Latent-map coordinates, class colours and source table of Fig. 2e. |
| `formulation_ml/hierarchical.py` | Hierarchical network: training loop, CV objective, Optuna search, diversity-based member selection, saving and loading, ensemble prediction. |
| `formulation_ml/uip.py` | UIP, equations (S14) and (S15). |
| `formulation_ml/acquisition.py` | Monte Carlo replacement search. Candidate streams for equations (S1)–(S5) and equation (3)/(S12)–(S13). |
| `formulation_ml/pipeline.py` | The train → select → evaluate pipeline after loop K. |
| `formulation_ml/attribution.py` | DeepExplainer SHAP averaged over members, grouping of oxides (equation (S20)), normalization, Spearman ρ, recognition score. |
| `scripts/train_feasibility_classifier.py` | Classifier: split, search, ensemble, test metrics (Supplementary Note 2). |
| `scripts/select_screening_batch.py` | A diversity-driven exploration or uncertainty-based refinement batch (Supplementary Note 2). |
| `scripts/latent_map.py` | Latent map of one classifier network: figure and source table (Fig. 2e). |
| `scripts/train_hierarchical_ensemble.py` | Search, selection, retraining and test MRE after loop K (Supplementary Note 9). `--fixed-members` retrains given members without a search. |
| `scripts/select_al_batch.py` | One active-learning batch, or the independent testing set (Supplementary Note 9, Supplementary Table 6). |
| `scripts/uip_ratio_study.py` | Augmentation ratios 0/10/100/1000 × loops 1–8, training times, and best single network vs ensemble (Supplementary Note 10). |
| `scripts/compute_shap.py` | SHAP and Spearman tables (Supplementary Note 12). |
| `scripts/recognition_scores.py` | Per-loop retraining, SHAP shares and cumulative recognition scores (Fig. 3h). |
| `scripts/count_spaces.py` | Counts of Supplementary Notes 3, 9 and 14; optionally, the number of grid formulations predicted to be feasible. |
| `scripts/sampling_benchmark.py` | Random sampling, diversity sampling, Bayesian optimization (equation (S16)) and multi-stage active learning (equation (S17)) over seeded runs on a pool of formulations, a synthetic pool or a table with an oracle column; best-so-far curves and their table (Supplementary Note 11; Fig. 3i, Supplementary Fig. 20). |
| `scripts/predict.py` | Ensemble mean ± s.d. and prediction uncertainty for any table of formulations, with the hierarchical ensemble or the classifier ensemble. |
| `configs/` | Component list; classifier search space and selected configuration (trial 37, also in the layout of the study database: `classifier_X3BB_trial37.json`); hierarchical search space; Supplementary Table 7 members (also the active-learning networks of `sampling_benchmark.py`); Supplementary Table 6 schedule. |
| `examples/` | Synthetic input tables in the documented schema, and `demo_schedule.json` for the demo. Not measured data. |
| `tests/` | Tests on synthetic data: package (`test_smoke.py`, including the space counts, the Zenodo workbook loader and the parameter counts of the five Supplementary Table 7 networks: 5,610,853; 4,625,029; 4,663,237; 4,259,077; 5,646,085) and latent map (`test_latent_map.py`). |

## System requirements

- Tested on macOS 26.6 (Apple M2, 8 CPU cores, 16 GB RAM) with Python 3.12.4. Any operating system with Python 3.12
  should work.
- Packages: numpy, pandas, scipy, scikit-learn, torch, optuna, shap, openpyxl, tqdm, matplotlib, pyarrow and pytest.
  Tested versions: `requirements.txt` and `requirements-tested.txt`.
- **Hardware.**
  - The demo runs on a CPU.
  - A GPU is recommended (`--device cuda`) for the full protocol, which runs 150 trials × 5 folds × up to 10,000 epochs
    (with plateau early stopping) per loop.
  - The full sampling-strategy comparison needs a GPU for active learning (`--device cuda`): 64 runs per property,
    each training the five networks 27 times. At the default of 5,000 epochs (`--epochs`), one network training
    takes 7.5 × 10⁴ (30 selections) to 7.1 × 10⁵ (290 selections) optimizer steps, because every selected entry
    brings 1,000 UIP copies (mini-batch size 2,048). Bayesian optimization predicts on up to 0.8 million candidates
    at every step. The full comparison has not been rerun with `sampling_benchmark.py`.

## Installation

```bash
python -m pip install -r requirements.txt
```

## Demo

The demo runs the main steps on the synthetic tables in `examples/`, with small settings. Run it inside this folder;
outputs go to `demo_output/`. The tests include the smoke test of the latent map.

```bash
python -m pytest tests -q -p no:cacheprovider
python scripts/train_feasibility_classifier.py --data examples/feasibility_synthetic.csv \
    --out demo_output/classifier --n-trials 4 --folds 2 --k 2 --max-epochs 50
python scripts/select_screening_batch.py --mode refinement --classifier demo_output/classifier/member_*.pth \
    --n-select 10 --n-iters 20000 --out demo_output/refinement_batch.csv
python scripts/latent_map.py --weights demo_output/classifier/member_1.pth \
    --formulations examples/feasibility_synthetic.csv --expect-n 60 --png-dpi 100 --out demo_output/latent_map.pdf
python scripts/train_hierarchical_ensemble.py --feasibility examples/feasibility_synthetic.csv \
    --properties examples/properties_synthetic.csv --out demo_output/hierarchical \
    --n-trials 4 --folds 2 --k 2 --ratio 2 --epochs 5 --max-steps 20
python scripts/select_al_batch.py --members demo_output/hierarchical/member_*.pt \
    --existing examples/properties_synthetic.csv --loop 2 --n-select 5 --n-iters 20000 \
    --schedule examples/demo_schedule.json --out demo_output/al_batch.csv
python scripts/compute_shap.py --kind hierarchical --members demo_output/hierarchical/member_*.pt \
    --explain examples/properties_synthetic.csv --split train --out demo_output/shap
python scripts/predict.py --kind hierarchical --weights demo_output/hierarchical/member_*.pt \
    --input examples/properties_synthetic.csv --out demo_output/predictions.csv
python scripts/count_spaces.py
```

Expected output:

| Step | Output |
|---|---|
| Tests | `11 passed` |
| Classifier | `demo_output/classifier/`: `member_1.pth`, `member_2.pth` with their `.json` files, `members.json`, `split.csv`, `test_metrics.json` |
| Screening batch | `wrote 10 formulations to demo_output/refinement_batch.csv` |
| Latent map | `60 formulations: 7 measured feasible (filled), 53 infeasible (open)`; `latent_map.pdf`, `latent_map.png`, `latent_map_source.csv` |
| Hierarchical ensemble | `demo_output/hierarchical/`: `member_1.pt`, `member_2.pt`, their training histories, `selection.json`, `test_predictions.csv`, `test_metrics.json` |
| Active-learning batch | `wrote 5 formulations to demo_output/al_batch.csv` (ranked, with score, distance D and predictions) |
| SHAP | `explained 19 formulations`; SHAP arrays (`.npz`) and the 19- and 9-feature SHAP and Spearman tables in `demo_output/shap/` |
| Prediction | `wrote 24 rows to demo_output/predictions.csv` (mean, s.d. and uncertainty for each property, and the feasibility flag) |
| Counts | JSON with the counts of Supplementary Notes 3, 9 and 14, e.g. 472 IDC layouts, 21 thicknesses and 9,912 layout–thickness combinations |

The metrics of the demo models are meaningless, because the tables are synthetic and the settings small. The demo
models predict a feasibility probability below 0.60 for every formulation, so `examples/demo_schedule.json` uses a
threshold of 0.

**Sampling-strategy comparison.** The script needs no input files: without `--pool` it builds a synthetic pool of
20,000 random compositions (up to four of the 19 components) with a smooth synthetic oracle. The demo makes 5 runs of
60 selections, with Stage 1 ending after 20 selections and Stage 2 after 45, retraining every 5 selections, 20 UIP
copies per selected formulation and 50 training epochs:

```bash
python scripts/sampling_benchmark.py --runs 5 --budget 60 --stage-ends 20 45 --retrain-every 5 --n-virtual 20 \
    --epochs 50 --out demo_output/sampling_benchmark
```

Expected output: the pool size and its oracle maximum; one line per run with the final best-so-far value of each
strategy; and, in `demo_output/sampling_benchmark/`, `best_so_far.pdf` and `best_so_far.png` (mean best-so-far curve
of each strategy, its 95% bootstrap confidence interval of the mean over 2,000 resamples, and dashed lines at the
stage boundaries), `best_so_far.csv` (the plotted values and run percentiles) and `step_final_runs.csv` (the per-run
final values, as in Supplementary Fig. 20b,c). The values depend on the synthetic oracle and are not those of the
article.

## Instructions for use

**Inputs.** All composition columns hold dry mass fractions that sum to 1, in the column order
`LAP MMT CMC CNC SLK GEL CHS ALG CAR GLY XYL PHA LAC MGO ZNO TIO ZRO SIF ZRF`. Tables can be CSV, XLSX or Parquet.

| Input | Content | Source |
|---|---|---|
| Feasibility table | `Supplementary_Data_Feasibility.xlsx` (`Training` + `Testing` sheets, 3,300 rows) or CSV with `formulation_id`, 19 components, `feasible` (0/1 or True/False); optional `stage` and `split`. Also the input of the latent map. | Zenodo record (https://doi.org/10.5281/zenodo.25223636) |
| Property table | `Supplementary_Data_Properties.xlsx` (`Training` + `Testing` sheets, 318 rows) or CSV with `formulation_id`, 19 components, `loop`/`Round` (1–8), `split` (`train`/`test`), `TVis` (%), `sigma_u` (MPa), `U_T` (MJ m⁻³), `kappa` (100 kHz) | Zenodo record (https://doi.org/10.5281/zenodo.25223636) |
| Candidates (`predict.py`) | 19 components, optional `formulation_id` | your table |
| Trained members | Classifier `member_<k>.pth` + `.json`; hierarchical `member_<rank>.pt` | trained with `scripts/train_feasibility_classifier.py` and `scripts/train_hierarchical_ensemble.py` |

**Commands of the full protocol**

```bash
# feasibility classifier and screening batches (Supplementary Note 2)
python scripts/train_feasibility_classifier.py --data feasibility.csv --only-stage exploration --test-fraction 0 \
    --out runs/classifier_initial
python scripts/select_screening_batch.py --mode refinement --classifier runs/classifier_initial/member_*.pth \
    --n-select 105 --n-iters 1000000 --out refinement_batch.csv
python scripts/train_feasibility_classifier.py --data feasibility.csv --out runs/classifier --n-trials 200

# latent map of Fig. 2e (Supplementary Note 2)
python scripts/latent_map.py --weights X3BBRNYZKXHFDZPFTMQGCSJ6.pth --arch configs/classifier_X3BB_trial37.json \
    --formulations feasibility.csv --out fig2e/latent_map.pdf

# hierarchical ensemble after loop K (Supplementary Note 9); repeat for K = 1..8
python scripts/train_hierarchical_ensemble.py --feasibility feasibility.csv --properties properties.csv \
    --max-loop 8 --out runs/hier_loop8 --storage sqlite:///runs/hier_loop8.db
python scripts/select_al_batch.py --members runs/hier_loop8/member_*.pt --existing properties.csv \
    --loop 8 --reserve 0.1 --n-iters 100000000 --out next_batch.csv

# augmentation ratios, SHAP, recognition scores (Supplementary Notes 9, 10 and 12)
python scripts/uip_ratio_study.py --feasibility feasibility.csv --properties properties.csv --out runs/uip
python scripts/compute_shap.py --kind hierarchical --members runs/hier_loop8/member_*.pt \
    --explain properties.csv --split train --out runs/shap
python scripts/compute_shap.py --kind classifier --members runs/classifier/member_*.pth \
    --explain feasibility.csv --out runs/shap_classifier
python scripts/recognition_scores.py --final-members runs/hier_loop8/member_*.pt \
    --feasibility feasibility.csv --properties properties.csv --out runs/recognition

# sampling-strategy comparison (Supplementary Note 11): 64 runs per strategy on the pool table, for σu and UT
python scripts/sampling_benchmark.py --pool pool.parquet --oracle-col sigma_u_mean --device cuda \
    --ylabel "Predicted σu (MPa)" --out fig3i
python scripts/sampling_benchmark.py --pool pool.parquet --oracle-col U_T_mean --device cuda \
    --ylabel "Predicted UT (MJ m-3)" --out figS20

# counts (Supplementary Notes 3, 9 and 14), with the predicted-feasible count of the 2 wt.% grid, and prediction for
# your own formulations
python scripts/count_spaces.py --out counts.json
python scripts/count_spaces.py --members runs/hier_loop8/member_*.pt --enumerate-grid 0.02 --out counts.json
python scripts/predict.py --kind hierarchical --weights runs/hier_loop8/member_*.pt --input candidates.csv --out pred.csv
python scripts/predict.py --kind classifier --weights X3BBRNYZKXHFDZPFTMQGCSJ6.pth \
    --params configs/feasibility_classifier_selected.json --input candidates.csv --out feas.csv
```

**Sampling-comparison settings** (defaults of `sampling_benchmark.py`, Supplementary Note 11). The pool table
(`--pool`, `.csv` or `.parquet`) holds the 19 composition columns and one oracle column (`--oracle-col`). In the
study, the pool was the formulations of the 2 wt.% grid with up to four components
(`formulation_ml.components.grid_compositions`) whose mean feasibility probability was ≥ 0.60, and the oracle was the
ensemble-mean σu or UT of the hierarchical ensemble: the columns `feasible`, `sigma_u_mean` and `U_T_mean` that
`predict.py --kind hierarchical` writes. Each run starts from 10 seed entries shared by all strategies and continues
to 300 selections, seeds included; at each step the non-random strategies score the union of 4 random subsets of
200,000 unselected entries. Bayesian optimization uses ξ = 0.01. Active learning trains five networks, with the
layers and training settings of the Supplementary Table 7 members (`--networks`), from new random weights for 5,000
epochs (`--epochs`), on the selected entries and 1,000 UIP copies of each (5% perturbation, labels unchanged), at the
end of Stage 1 and after every 10 further selections; its stages are (n, l) = (1, 0) up to 30 selections, (1, 1) up
to 200, then (1, 4). `--base-seed` fixes the seed entries and the random streams of every run. Evaluating the
7.26 × 10⁷ grid formulations with five members (`count_spaces.py --enumerate-grid 0.02`) takes about 10 min on the
CPU of the test machine (extrapolated from 10⁶ formulations).

## Outputs

These files and columns are the outputs of the scripts.

| Script | Files (in `--out`, or next to it) | Key columns or keys |
|---|---|---|
| `train_feasibility_classifier.py` | `split.csv` | `formulation_id`, `split` |
| | `member_<k>.pth`, `member_<k>.json` | `state_dict`; `params`, `trial`, `cv_f1` |
| | `members.json` | per member: `number`, `f1`, `params` |
| | `test_metrics.json` | `threshold`, `n_members`; `ensemble` and `members`: `accuracy`, `tn`, `fp`, `fn`, `tp`, `precision`, `recall`, `f1`, `support` (each per class: `infeasible`, `feasible`) |
| `select_screening_batch.py` | `--out` (CSV, by decreasing score) | `score`, `D`, `factor`, 19 components; refinement also `p_feasible_mean`, `p_feasible_var` |
| `latent_map.py` | the figure (PDF and PNG) | — |
| | `<stem>_source.csv` | `formulation_id` (the `--id-col`), `latent_dimension_1`, `latent_dimension_2`, `measured_feasible`, `predominant_class`, `network_logit`, `network_probability` |
| `train_hierarchical_ensemble.py` | `member_<rank>.pt` | weights, `cfg`, min–max `scalers`, `pos_weight`, `seed`, `ratio`, `epochs`, `steps`, `seconds` |
| | `member_<rank>_history.csv` (Supplementary Fig. 18) | `epoch`, `head` (`FE`, `TVis`, `sigma_u`, `U_T`, `kappa`), `train_loss` |
| | `selection.json` | `members` (`rank`, `trial`, `cv_objective`, `cv_rank`, `cfg`, `n_parameters`), `hpo_seconds`, `final_training_seconds`, `n_train_formulations` |
| | `test_predictions.csv` (Supplementary Fig. 17) | `formulation_id`; `<head>_mean`, `<head>_sd`; `<property>_uncertainty_pct`; `<property>_measured` |
| | `test_metrics.json` (Fig. 3g) | `ensemble` and `best_single`: MRE (%) of `TVis`, `sigma_u`, `U_T`, `kappa`, `overall`; `max_loop`, `ratio`, `hpo_seconds`, `final_training_seconds` |
| `select_al_batch.py` | `--out` (CSV) | `loop`, `objective` (`shared`, `sigma_u`, `U_T`, `kappa`), `rank`, `score`, `D`, 19 components, `<head>_mean`; for a property objective also `<property>_sigma_scaled`, `<property>_mu_scaled` |
| `uip_ratio_study.py` | `summary.csv` (Fig. 3g, Supplementary Fig. 19) | `ratio`, `loop`, `n_train_formulations`, `hpo_seconds`, `training_seconds`, `mre_ensemble_<p>` and `mre_best_single_<p>` for `TVis`, `sigma_u`, `U_T`, `kappa`, `overall` |
| | `ratio<r>_loop<k>/` | the member files, histories and `selection.json` of each run |
| `compute_shap.py` | `shap_<target>.npz` | `shap` (member-averaged raw SHAP), `x` (loadings), `ids`, `components` |
| | `shap19_<target>.csv` (Supplementary Figs. 11 and 21) | the 19 components (normalized SHAP), `formulation_id` |
| | `spearman19_<target>.csv` | `feature`, `spearman_rho`, `mean_abs_attribution`, `n_nonzero_loading` |
| | `shap9_<target>.csv`, `spearman9_<target>.csv` (Fig. 4a; σu and UT only) | `MMT`, `CMC`, `CNC`, `CHS`, `ALG`, `CAR`, `GLY`, `XYL`, `Oxides`; the Spearman columns as above |
| | | `<target>`: `sigma_u`, `U_T`, `kappa` (hierarchical) or `feasibility_logit` (classifier) |
| `recognition_scores.py` | `shares.csv` | `property`, `loop`, `seed`, `feature`, `share` |
| | `recognition_scores.csv` (Fig. 3h) | `property`, `loop`, `feature`, `share`, `weight`, `evidence`, `cumulative_score` |
| `count_spaces.py` | JSON (printed; `--out`) | `note3_per_n_components_2wt`, `note3_up_to_4_components_2wt`, `note9_1wt_structural`, `note9_1wt_any`, `note14` (`width_gap_pairs`, `layouts`, `n_max_range`, `thicknesses`, `layout_thickness_combinations`, `predicted_feasible_formulations`, `design_space`, `exhaustive_comsol_days`, `fraction_simulated`); `predicted_feasible_on_grid` with `--members` |
| `sampling_benchmark.py` | `best_so_far.pdf`, `best_so_far.png` (Fig. 3i, Supplementary Fig. 20a) | — |
| | `best_so_far.csv` | `strategy`, `selection`, `n_runs`, `mean_best_so_far`, `ci95_lo`, `ci95_hi` (95% bootstrap confidence interval of the mean, 2,000 resamples), `p2_5`, `p97_5` (2.5th and 97.5th percentiles over the runs) |
| | `step_final_runs.csv` (Supplementary Fig. 20b,c) | `strategy`, `run`, `final_best_so_far` |
| `predict.py` | `--out` (CSV) | `formulation_id` (if given), `n_members`; hierarchical: `<head>_mean`, `<head>_sd`, `<property>_uncertainty_pct`, `feasible`; classifier: `p_feasible_mean`, `p_feasible_sd`, `feasible` |

`<head>` is `FE` (feasibility probability), `TVis`, `sigma_u`, `U_T` or `kappa`; `<property>` is one of the last four.
Properties are in physical units: TVis in %, σu in MPa, UT in MJ m⁻³ and κ at 100 kHz.

## Reproducing the results in the article

Pass `Supplementary_Data_Feasibility.xlsx` and `Supplementary_Data_Properties.xlsx` from the Zenodo record directly to
the scripts above (`formulation_ml/data.py` automatically merges the `Training` and `Testing` sheets with `split=train`
and `split=test` and maps the workbook column names). Use `--fixed configs/feasibility_classifier_selected.json` for
the selected feasibility classifier of Supplementary Note 2 and `--fixed-members configs/hierarchical_members_table7.json`
to train the five structurally diverse members of Supplementary Table 7 directly.

## Notes

- **Implementation choices** (each is documented in the code):
  - one "epoch" when every head draws its own mini-batch;
  - the search ranges of the hyperparameters;
  - D divided by √2, which does not change the ranking;
  - in Stages 2–3, D also counts the other members of the batch;
  - candidates of 1–4 components drawn at random;
  - the active-learning networks of `sampling_benchmark.py` are the encoder, the latent layer and one property head
    of the Supplementary Table 7 members, trained on oracle labels min–max scaled to each training set; one epoch is
    one pass over the shuffled training rows in mini-batches of the member's batch size.
- **Latent map.** A formulation whose largest class sums are equal is coloured by the first class in this order:
  clays, biopolymers, plasticizers, oxides. The dashed outline in Fig. 2e was drawn by hand and is not produced by
  the script.
- **Classifier architecture.** The classifier network class `DecreasingHiddenLayerNetwork` is kept exactly as used in
  the study (`19–208–156–105–54–2–1`), including its two-unit bottleneck layer for the latent map of Fig. 2e.

## Licence

MIT; see `LICENSE` at the repository root.
