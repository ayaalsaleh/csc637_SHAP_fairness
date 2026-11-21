"""D13 (Nov 14): ours_ctrl = ours with F*_k chosen among the server-load features only
(experiments.shap_select --candidates ctrl, reward/shap_reward.py). Run:  python -m pytest -q
"""
import copy
import json

import pandas as pd
import pytest

from env import FEATURES
from env.config import CLASSES
from experiments import evaluate, shap_select, theta, train
from experiments.runner import SCENARIOS
from reward import ADDONS, make_addon
from reward.shap_reward import ALL_VARIANTS, CTRL_FEATURES, VARIANTS, feature_part
from tests.test_step3a import fake_selection, rec, tiny_cfg  # noqa: F401  (fixture)


def test_ctrl_pool_is_server_loads():
    assert CTRL_FEATURES == [f"load_s{i}" for i in range(1, 6)]
    assert set(CTRL_FEATURES) <= set(FEATURES)
    assert "ours_ctrl" in ALL_VARIANTS and "ours_ctrl" not in VARIANTS      # full run's kappa unchanged


def test_select_features_ctrl_candidates():
    """Non-load features with a larger |Delta| are never chosen; same top-3 / min-2-seeds rule."""
    big = {f: 0.0 for f in FEATURES}
    big.update(host_battery=9.0, net_weak_share=8.0, msg_class=7.0)
    seeds = {}
    for s, (a, b, c) in enumerate([(0.5, 0.4, 0.1), (0.5, 0.1, 0.4), (0.5, 0.4, 0.3)]):
        d = dict(big)
        d.update(load_s1=a, load_s2=b, load_s3=c, load_s4=0.05, load_s5=0.01)
        seeds[s] = d
    sel = shap_select.select_features(seeds, 3, 2, candidates=CTRL_FEATURES)
    assert sel["features"] == ["load_s1", "load_s2", "load_s3"]
    assert sel["candidates"] == CTRL_FEATURES and sel["filled"] == []
    assert set(sel["counts"]) == set(CTRL_FEATURES)
    assert sum(sel["omega"].values()) == pytest.approx(1.0)
    assert sel["omega"]["load_s1"] == pytest.approx(0.5 / (0.5 + 0.3 + 0.8 / 3))
    assert len(sel["mean_abs_delta"]) == 16
    full = shap_select.select_features(seeds, 3, 2)                    # default pool unchanged
    assert full["features"] == ["host_battery", "net_weak_share", "load_s1"]


def test_ours_ctrl_feature_part_equals_ours():
    sel = fake_selection()["classes"]["Urgent"]
    x = rec(host_battery=0.9, msg_hss=0.1, load_s1=0.7)
    assert feature_part("ours_ctrl", sel, x) == pytest.approx(feature_part("ours", sel, x))


@pytest.fixture
def ctrl_cfg(tiny_cfg, tmp_path):                                      # noqa: F811
    c = copy.deepcopy(tiny_cfg)
    main, ctrl = fake_selection(), fake_selection()
    for k in CLASSES:
        ctrl["classes"][k].update(features=["load_s1", "load_s2"], omega={"load_s1": 0.6, "load_s2": 0.4})
    ctrl["kappa"] = {"ours_ctrl": 7.0}
    (tmp_path / "sel.json").write_text(json.dumps(main))
    (tmp_path / "sel_ctrl.json").write_text(json.dumps(ctrl))
    c["shap_reward"] = {"beta": 0.1, "window": 200, "v2_seed": 0,
                        "selection_file": str(tmp_path / "sel.json"),
                        "selection_file_ctrl": str(tmp_path / "sel_ctrl.json")}
    return c


def test_ours_ctrl_addon_reads_ctrl_file(ctrl_cfg, tmp_path):
    assert "ours_ctrl" in ADDONS and "ours_ctrl" in train.METHODS
    a = make_addon("ours_ctrl", ctrl_cfg, 0.2)
    assert a.variant == "ours_ctrl" and a.kappa == 7.0 and a.beta == 0.2
    assert a.classes["Urgent"]["features"] == ["load_s1", "load_s2"]
    assert make_addon("ours", ctrl_cfg, 0.2).kappa == 2.0              # ours still reads its own file
    assert train.run_name("ours_ctrl", 1, 0.05) == "ours_ctrl_b0.05_seed1"
    c = copy.deepcopy(ctrl_cfg)
    c["shap_reward"]["selection_file_ctrl"] = str(tmp_path / "none.json")
    with pytest.raises(SystemExit):
        make_addon("ours_ctrl", c, 0.1)


def test_ours_ctrl_trains_and_evaluates(ctrl_cfg, tmp_path):
    out, logdir = tmp_path / "run", tmp_path / "logs"
    train.main(["--method", "ours_ctrl", "--beta", "0.5", "--episodes", "2", "--out", str(out)], cfg=ctrl_cfg)
    meta = json.loads((out / "meta.json").read_text())
    assert meta["method"] == "ours_ctrl" and meta["addon_info"]["kappa"] == 7.0
    assert (pd.read_csv(out / "train_log.csv")["addon"] <= 0).all()
    evaluate.main(["--run", str(out), "--runs", "1", "--split", "validation", "--logdir", str(logdir)],
                  cfg=ctrl_cfg)
    assert sorted(p.name for p in logdir.glob("*.parquet")) == sorted(
        f"ours_ctrl_b0.5_seed0_{s}_val.parquet" for s in SCENARIOS)


def test_shap_select_ctrl_reuses_phi(tiny_cfg, tmp_path):             # noqa: F811
    """Full selection, then --candidates ctrl from the saved phi files: same Delta and xbar,
    F* only from load_s1-load_s5, own kappa, shap_selection.json and phi files untouched."""
    run, logdir, out = tmp_path / "runs" / "ngsac_m_seed0", tmp_path / "logs", tmp_path / "out"
    train.main(["--episodes", "1", "--out", str(run)], cfg=tiny_cfg)
    evaluate.main(["--run", str(run), "--runs", "2", "--split", "validation", "--logdir", str(logdir)],
                  cfg=tiny_cfg)
    th = theta.compute_theta(["ngsac_m"], "validation", logdir)
    th["frozen"] = True
    th["theta"] = {sc: {k: 1.0 for k in CLASSES} for sc in SCENARIOS}
    (tmp_path / "theta.json").write_text(json.dumps(th))
    common = ["--seeds", "0", "--min-seeds", "1", "--theta", str(tmp_path / "theta.json"),
              "--runs-dir", str(tmp_path / "runs"), "--out-dir", str(out)]
    full = shap_select.main(common + ["--per-group", "5", "--background", "9", "--nsamples", "20"],
                            cfg=tiny_cfg, logdir=logdir)
    before = (out / "shap_selection.json").read_bytes(), (out / "shap" / "phi_seed0.parquet").read_bytes()
    ctrl = shap_select.main(common + ["--candidates", "ctrl", "--phi-dir", str(out / "shap")],
                            cfg=tiny_cfg, logdir=logdir)
    assert before == ((out / "shap_selection.json").read_bytes(), (out / "shap" / "phi_seed0.parquet").read_bytes())
    saved = json.loads((out / "shap_selection_ctrl.json").read_text())
    assert saved["candidates"] == "ctrl" and set(saved["kappa"]) == {"ours_ctrl"}
    assert saved["kappa"]["ours_ctrl"] > 0 and saved["classes"] == ctrl["classes"]
    for k in CLASSES:
        c, f = saved["classes"][k], full["classes"][k]
        assert len(c["features"]) == 3 and set(c["features"]) <= set(CTRL_FEATURES)
        assert c["mean_abs_delta"] == pytest.approx(f["mean_abs_delta"])
        assert c["xbar"] == pytest.approx(f["xbar"])
    assert (out / "figures" / "diagnostics" / "shap_delta_bar_ctrl.png").exists()
