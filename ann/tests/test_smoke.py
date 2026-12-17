"""Smoke tests on synthetic data (seconds on a CPU): python -m pytest tests -q"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from formulation_ml import acquisition as A  # noqa: E402
from formulation_ml import attribution as AT  # noqa: E402
from formulation_ml import classifier as C  # noqa: E402
from formulation_ml import components as K  # noqa: E402
from formulation_ml import hierarchical as H  # noqa: E402
from formulation_ml import pipeline  # noqa: E402
from formulation_ml.data import ID, PROPERTIES, load_feasibility, load_properties  # noqa: E402
from formulation_ml.uip import uip_augment  # noqa: E402


def synthetic(n_fe=120, n_prop=40, seed=0):
    rng = np.random.default_rng(seed)
    x = K.random_compositions(n_fe + n_prop, rng)
    fe = pd.DataFrame(x[:n_fe], columns=K.COMPONENTS)
    fe.insert(0, ID, [f"F{i:04d}" for i in range(n_fe)])
    fe["feasible"] = (x[:n_fe, 2] + x[:n_fe, 3] > 0.3).astype(int)
    pr = pd.DataFrame(x[n_fe:], columns=K.COMPONENTS)
    pr.insert(0, ID, [f"J{i:04d}" for i in range(n_prop)])
    pr["loop"] = np.arange(n_prop) % 8 + 1
    pr["split"] = ["test" if i % 5 == 0 else "train" for i in range(n_prop)]
    xp = x[n_fe:]
    pr["TVis"] = 60 + 30 * xp[:, 9]
    pr["sigma_u"] = 20 + 150 * xp[:, 1]
    pr["U_T"] = 2 + 20 * xp[:, 9]
    pr["kappa"] = 3 + 50 * xp[:, 13:].sum(axis=1)
    return fe, pr


def test_counts():
    assert K.count_formulation_space(4) == 72_559_366                    # 7.26e7 (Supplementary Note 3)
    assert K.count_formulations(4) == 71_411_424                         # red square of Supplementary Fig. 6
    assert len(K.idc_layouts()) == 472                                   # Supplementary Note 14
    assert len({(w, g) for w, g, _ in K.idc_layouts()}) == 56
    assert len(K.thicknesses_um()) == 21
    first = next(K.grid_compositions(step=0.02, max_components=2))
    assert np.allclose(first.sum(axis=1), 1)


def test_random_compositions():
    x = K.random_compositions(500, np.random.default_rng(1))
    nz = (x > 0).sum(axis=1)
    assert np.allclose(x.sum(axis=1), 1) and nz.max() <= 4 and nz.min() >= 1
    assert (x[x > 0] >= 0.02 - 1e-9).all()
    assert (x[:, K.STRUCTURAL_MASK] > 0).any(axis=1).all()


def test_uip():
    _, pr = synthetic()
    aug = uip_augment(pr, ratio=10, seed=0)
    assert len(aug) == len(pr) * 11
    v = aug[aug.is_virtual]
    xv = v[list(K.COMPONENTS)].to_numpy()
    assert np.allclose(xv.sum(axis=1), 1)
    parent = pr.set_index(ID).loc[v[ID], list(K.COMPONENTS)].to_numpy()
    assert ((xv > 0) == (parent > 0)).all()                             # same components as the parent


def test_table7_parameter_count():
    members = json.load(open(ROOT / "configs/hierarchical_members_table7.json"))["members"]
    counts = [H.n_parameters(H.HierarchicalNet(H.HierConfig.from_dict(m["cfg"]))) for m in members]
    assert counts == [5_610_853, 4_625_029, 4_663_237, 4_259_077, 5_646_085]  # Supplementary Table 7


def test_zenodo_workbook_loader(tmp_path):
    import openpyxl
    fe, pr = synthetic(n_fe=12, n_prop=10)
    # Build a two-sheet Zenodo-formatted feasibility workbook with banner rows
    wb = openpyxl.Workbook()
    ws_tr = wb.active
    ws_tr.title = "Training"
    ws_tr.append(["Feasibility (Training)"])
    ws_tr.append(["Sample ID prefixes note"])
    ws_tr.append(["SampleID", "Stage", *K.COMPONENTS, "Feasibility"])
    for _, r in fe.iloc[:9].iterrows():
        ws_tr.append([r[ID], "distance-based", *[float(r[c]) for c in K.COMPONENTS], bool(r["feasible"])])
    ws_te = wb.create_sheet("Testing")
    ws_te.append(["Feasibility (Testing)"])
    ws_te.append(["SampleID", *K.COMPONENTS, "Feasibility"])
    for _, r in fe.iloc[9:].iterrows():
        ws_te.append([r[ID], *[float(r[c]) for c in K.COMPONENTS], "True" if r["feasible"] else "False"])
    fe_xlsx = tmp_path / "fe_zenodo.xlsx"
    wb.save(fe_xlsx)

    loaded_fe = load_feasibility(fe_xlsx)
    assert len(loaded_fe) == 12
    assert list(loaded_fe["split"]) == ["train"] * 9 + ["test"] * 3
    assert set(loaded_fe.loc[loaded_fe["split"] == "train", "stage"]) == {"exploration"}

    # Build a two-sheet Zenodo-formatted properties workbook
    wb2 = openpyxl.Workbook()
    p_tr = wb2.active
    p_tr.title = "Training"
    p_tr.append(["Active Learning Properties (Training)"])
    p_tr.append(["Sample ID prefixes note"])
    p_tr.append(["SampleID", "Stage", "Round", "Objective", *K.COMPONENTS,
                 "TransVis (%)", "TensileStrength (MPa)", "TensileToughness (MJ/m3)", "DielectricConstant (100 kHz)"])
    for _, r in pr.iloc[:8].iterrows():
        p_tr.append([r[ID], "Stage 1", int(r["loop"]), "Shared", *[float(r[c]) for c in K.COMPONENTS],
                     float(r["TVis"]), float(r["sigma_u"]), float(r["U_T"]), float(r["kappa"])])
    p_te = wb2.create_sheet("Testing")
    p_te.append(["Active Learning Properties (Testing)"])
    p_te.append(["SampleID", *K.COMPONENTS,
                 "TransVis (%)", "TensileStrength (MPa)", "TensileToughness (MJ/m3)", "DielectricConstant (100 kHz)"])
    for _, r in pr.iloc[8:].iterrows():
        p_te.append([r[ID], *[float(r[c]) for c in K.COMPONENTS],
                     float(r["TVis"]), float(r["sigma_u"]), float(r["U_T"]), float(r["kappa"])])
    pr_xlsx = tmp_path / "prop_zenodo.xlsx"
    wb2.save(pr_xlsx)

    loaded_pr = load_properties(pr_xlsx)
    assert len(loaded_pr) == 10
    assert list(loaded_pr["split"]) == ["train"] * 8 + ["test"] * 2
    assert set(PROPERTIES) <= set(loaded_pr.columns)


def test_classifier_architecture():
    p = json.load(open(ROOT / "configs/feasibility_classifier_selected.json"))["params"]
    net = C.build(p)
    widths = [m.out_features for m in net.layers if hasattr(m, "out_features")]
    assert widths == [208, 156, 105, 54, 2, 1]


def test_pipeline_end_to_end(tmp_path):
    fe, pr = synthetic()
    fe_tr, train, test = pipeline.prepare(fe, pr, 8)
    kw = {"ratio": 2, "epochs": 2, "max_steps": 5}
    space = dict(json.load(open(ROOT / "configs/hierarchical_search_space.json"))["space"])
    space.update({"depth_e": ["cat", [2, 4]], "width_e": ["cat", [64, 128]], "latent": ["cat", [32, 64]],
                  "head_widths": ["cat", ["32-16", "64-32"]], "batch": ["fixed", 64]})
    members, info = pipeline.fit_ensemble(fe_tr, train, tmp_path, space=space, n_trials=6, n_folds=2, k=2,
                                          train_kw=kw)
    pred, res = pipeline.evaluate(members, test)
    assert set(res["ensemble"]) == set(PROPERTIES) | {"overall"}
    m = H.load_member(tmp_path / "member_1.pt")
    out = H.member_outputs([m], test[list(K.COMPONENTS)].to_numpy())
    assert out["FE"].shape == (1, len(test))
    sv, _ = AT.deep_shap([H.HeadView(mm.net, "sigma_u") for mm in members], train[list(K.COMPONENTS)].to_numpy(), 10)
    assert sv.shape == (len(train), 19)
    tab = AT.spearman_table(*AT.group_features(sv, train[list(K.COMPONENTS)].to_numpy())[::-1], AT.FIG4A_FEATURES)
    assert len(tab) == 9
    stream = A.al_stream(members, "sigma_u", (1, 1, 1), np.random.default_rng(0), mechanical_constraint=False,
                         feas_threshold=0.0, batch=256)
    sel = A.monte_carlo_select(stream, 5, 50, existing=train[list(K.COMPONENTS)].to_numpy())
    assert sel["x"].shape == (5, 19) and np.all(np.diff(sel["score"]) <= 0)


def test_classifier_and_refinement():
    fe, _ = synthetic()
    x, y = fe[list(K.COMPONENTS)].to_numpy(), fe["feasible"].to_numpy()
    p = dict(json.load(open(ROOT / "configs/feasibility_classifier_selected.json"))["params"])
    p.update(initial_hidden_size=16, batch_size=32)
    models = [C.train_classifier(x, y, p, seed=s, max_epochs=2) for s in (1, 2)]
    flag, mean, var = C.classify(models, x)
    assert flag.shape == mean.shape == var.shape == (len(x),)
    stream = A.refinement_stream(models, np.random.default_rng(0), batch=256)
    sel = A.monte_carlo_select(stream, 5, 20)
    assert sel["x"].shape == (5, 19)


def test_recognition_scores():
    shares = pd.DataFrame({"MMT": [0.1, 0.3, 0.5], "CHS": [0.2, 0.1, 0.1]}, index=[1, 2, 3])
    t = AT.recognition_scores(shares, {1: 10, 2: 20, 3: 40}, ["MMT", "CHS"])
    c = t.pivot(index="loop", columns="feature", values="cumulative_score")
    assert (c.diff().dropna() >= 0).all().all() and np.isclose(t["evidence"].max(), 1.0)


def test_thresholds_counts_and_sampling_benchmark(tmp_path):
    from scripts import count_spaces, predict, sampling_benchmark

    # Standalone classifier threshold (0.75) vs hierarchical feasibility screening threshold (0.60)
    assert C.THRESHOLD == 0.75
    assert A.FEAS_THRESHOLD == 0.60
    sched = json.load(open(ROOT / "configs/acquisition_schedule.json"))
    assert sched["feasibility_threshold"] == 0.60

    # count_spaces.py defaults (Supplementary Note 14)
    counts_path = tmp_path / "counts.json"
    count_spaces.main(["--out", str(counts_path)])
    counts = json.loads(counts_path.read_text())
    assert counts["note14"]["layout_thickness_combinations"] == 9912
    assert np.isclose(counts["note14"]["predicted_feasible_formulations"], 7.73e6)
    assert np.isclose(counts["note14"]["design_space"], 7.73e6 * 9912)
    assert np.isclose(counts["note14"]["fraction_simulated"], 39 / 9912)
    assert np.isclose(counts["note14"]["exhaustive_comsol_days"], 9912 * 111.0 / 39 / 60 / 24)

    # sampling_benchmark.py defaults (Supplementary Note 11) and end-to-end smoke run
    defaults = sampling_benchmark.build_parser().parse_args(["--out", str(tmp_path / "bm")])
    assert defaults.runs == 64
    assert defaults.stage_ends == [30, 200]
    assert defaults.n_boot == 2000
    assert defaults.epochs == 5000

    small_nets = tmp_path / "small_nets.json"
    small_nets.write_text(json.dumps({"members": [
        {"member": 1, "cfg": {"depth_e": 1, "width_e": 16, "latent": 8, "head_widths": [8, 4], "batch": 16}},
        {"member": 2, "cfg": {"depth_e": 2, "width_e": 16, "latent": 8, "head_widths": [8, 4], "batch": 16}},
    ]}))
    bm_out = tmp_path / "bm_run"
    sampling_benchmark.main([
        "--pool-size", "60", "--runs", "3", "--n-boot", "50", "--n-seeds", "4", "--budget", "12",
        "--subset", "20", "--n-subsets", "2", "--stage-ends", "6", "9", "--retrain-every", "3",
        "--n-virtual", "2", "--epochs", "2", "--networks", str(small_nets), "--out", str(bm_out),
    ])
    bsf = pd.read_csv(bm_out / "best_so_far.csv")
    assert list(bsf.columns) == [
        "strategy", "selection", "n_runs", "mean_best_so_far", "ci95_lo", "ci95_hi", "p2_5", "p97_5"
    ]
    assert ((bsf["ci95_lo"] <= bsf["mean_best_so_far"] + 1e-9)
            & (bsf["mean_best_so_far"] <= bsf["ci95_hi"] + 1e-9)).all()
    sfr = pd.read_csv(bm_out / "step_final_runs.csv")
    assert list(sfr.columns) == ["strategy", "run", "final_best_so_far"]
    assert len(sfr) == 3 * len(sampling_benchmark.STRATEGIES)
    assert (bm_out / "best_so_far.pdf").exists() and (bm_out / "best_so_far.png").exists()

    # predict.py per-kind default thresholds (0.60 hierarchical, 0.75 classifier)
    fe, pr = synthetic(n_fe=20, n_prop=12)
    m = H.train_member(H.HierConfig(depth_e=1, width_e=16, latent=8, head_widths=(8, 4), batch=16),
                       fe, pr, epochs=2, ratio=1, max_steps=3)
    m_path = tmp_path / "m1.pt"
    H.save_member(m_path, m)
    cand_path = tmp_path / "cand.csv"
    pr[[ID, *K.COMPONENTS]].head(4).to_csv(cand_path, index=False)
    pred_h = tmp_path / "pred_h.csv"
    predict.main(["--kind", "hierarchical", "--weights", str(m_path), "--input", str(cand_path), "--out", str(pred_h)])
    df_h = pd.read_csv(pred_h)
    assert (df_h["feasible"] == (df_h["FE_mean"] >= 0.60)).all()
