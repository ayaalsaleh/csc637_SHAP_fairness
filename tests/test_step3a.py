"""Step 3a: D11 theta (seed means, --freeze), select_beta with the seed-mean NG-SAC-M reference,
Step B (experiments/shap_select.py) and the Step C reward add-ons (reward/shap_reward.py).
Run:  python -m pytest -q

Fake logs reuse tests/test_step2f.py's helpers; training uses the tiny config (20-step shifts).
"""
import copy
import json

import numpy as np
import pandas as pd
import pytest
import torch

from env import FEATURES, load_config
from env.config import CLASSES
from experiments import evaluate, select_beta, shap_select, theta, train
from experiments.runner import SCENARIOS
from reward import ADDONS, make_addon
from reward.shap_reward import VARIANTS, ShapReward, feature_part
from tests.test_step2f import D, fake_log, write

W = {"Informative": 0.25, "Alert": 0.5, "Urgent": 1.0}


@pytest.fixture(scope="module")
def tiny_cfg():
    c = load_config()
    if c["scenario_mix"] is None:
        pytest.skip("run python -m experiments.calibrate_scenarios first")
    c = copy.deepcopy(c)
    c["shift"]["T"] = 20
    c["ngsac"].update(warmup=8, batch=8, actor_hidden=[32, 32, 16], critic_hidden=[32, 32],
                      mig_hidden=[16, 8])
    return c


# ---------------------------------------------------------------- theta (D11)

def test_theta_averages_seeds_not_max(tmp_path):
    """Two NG-SAC-M seeds: theta uses the mean of the seed means (0.75), not the better seed (0.9).
    Seed 1 has 1 run and seed 0 has 2, so the mean of seed means differs from the pooled mean."""
    logs = tmp_path / "logs"
    write(logs, "ngsac_m_seed0", lambda sc: fake_log([D(.8, .6, .5), D(.8, .6, .7)]))   # U mean .6
    write(logs, "ngsac_m_seed1", lambda sc: fake_log(D(.8, .6, .9), runs=1))
    res = theta.compute_theta(["ngsac_m"], "eval", logs)
    assert res["theta"]["Normal"]["Urgent"] == pytest.approx((.6 + .9) / 2)    # pooled would be .7
    assert res["D_k_per_seed"]["ngsac_m"]["Normal"]["1"]["Urgent"] == pytest.approx(.9)
    assert res["training_seeds"]["ngsac_m"] == [0, 1]


def freeze_logs(logs, seeds=(0, 1, 2)):
    for split in ("validation", "eval"):
        hi = .1 if split == "eval" else 0.0
        for s in seeds:
            write(logs, f"ngsac_m_seed{s}", lambda sc, s=s: fake_log(D(.8 + hi, .6, .4 + .1 * s)), split=split)
        write(logs, "priority_rule_seed0", lambda sc: fake_log(D(.3, .9, .8)), split=split)
        write(logs, "static_penalty_b0.1_seed0", lambda sc: fake_log(D(1, 1, 1)), split=split)


def test_theta_freeze(tmp_path, monkeypatch):
    logs = tmp_path / "logs"
    freeze_logs(logs)
    monkeypatch.setattr(theta, "results_dir", lambda cfg: tmp_path)
    cfg = {"setting": "sev"}
    out = theta.main(["--freeze"], logdir=logs, cfg=cfg)
    t = json.loads((tmp_path / "theta.json").read_text())
    te = json.loads((tmp_path / "theta_eval.json").read_text())
    assert t["split"] == "validation" and te["split"] == "eval"
    assert t["frozen"] and t["decision"] == "D11" and t["setting"] == "sev" and t["date"]
    assert t["methods"] == ["ngsac_m", "priority_rule"]
    assert t["training_seeds"] == {"ngsac_m": [0, 1, 2], "priority_rule": [0]}
    # static penalty (all 1.0) never sets a target; NG-SAC-M Urgent = mean(.4, .5, .6)
    assert t["theta"]["Normal"] == pytest.approx(D(.8, .9, .8))
    assert te["theta"]["Normal"]["Informative"] == pytest.approx(.9)
    assert out["validation"]["theta"] == t["theta"]
    with pytest.raises(SystemExit):                          # frozen: no silent overwrite
        theta.main(["--freeze"], logdir=logs, cfg=cfg)
    theta.main(["--freeze", "--force"], logdir=logs, cfg=cfg)
    with pytest.raises(SystemExit):                          # D11: static penalty not a target method
        theta.main(["--freeze", "--force", "--methods", "ngsac_m", "priority_rule",
                    "static_penalty_b0.1"], logdir=logs, cfg=cfg)


def test_theta_freeze_needs_three_ngsac_seeds(tmp_path, monkeypatch):
    logs = tmp_path / "logs"
    freeze_logs(logs, seeds=(0, 1))
    monkeypatch.setattr(theta, "results_dir", lambda cfg: tmp_path)
    with pytest.raises(SystemExit):
        theta.main(["--freeze"], logdir=logs, cfg={"setting": "sev"})
    assert not (tmp_path / "theta.json").exists()


# ---------------------------------------------------------------- select_beta

def test_select_beta_reference_is_seed_mean(tmp_path, monkeypatch):
    """NG-SAC-M energy = 1.0 (seed 0) and 1.2 (seed 1): reference 1.1. A candidate at 1.2 is
    within +10 % of the mean (1.091) but not of seed 0 alone. theta defaults to <results>/theta.json."""
    logs = tmp_path / "logs"
    th = {sc: D(.8, .8, .8) for sc in SCENARIOS}
    (tmp_path / "theta.json").write_text(json.dumps({"theta": th, "frozen": True, "split": "validation"}))
    for s, e in ((0, 1.0), (1, 1.2)):
        write(logs, f"ngsac_m_seed{s}", lambda sc, e=e: fake_log(D(.8, .6, .6), energy=e), split="validation")
    write(logs, "static_penalty_b0.1_seed0", lambda sc: fake_log(D(.8, .8, .8), energy=1.2), split="validation")
    monkeypatch.setattr(select_beta, "results_dir", lambda cfg: tmp_path)
    chosen, res = select_beta.main(["--method", "static_penalty", "--betas", "0.1"], logdir=logs)
    assert chosen == 0.1
    row = res[0.1]["scenarios"][0]
    assert row["energy_ratio"] == pytest.approx(1.2 / 1.1)
    saved = json.loads((tmp_path / "beta_static_penalty.json").read_text())
    assert saved["baseline_seeds"] == [0, 1] and saved["theta_frozen"]
    # one seed only -> ratio 1.2, outside the margin
    chosen, _ = select_beta.main(["--method", "static_penalty", "--betas", "0.1",
                                  "--baseline", "ngsac_m_seed0", "--out", str(tmp_path / "b.json")], logdir=logs)
    assert chosen is None


def test_select_beta_needs_theta(tmp_path, monkeypatch):
    monkeypatch.setattr(select_beta, "results_dir", lambda cfg: tmp_path)
    with pytest.raises(SystemExit):
        select_beta.main(["--method", "ours"], logdir=tmp_path)


# ---------------------------------------------------------------- Step C add-on

def fake_selection(theta_value=0.9):
    """A shap_selection.json-like dict with known features, omega, xbar and kappa."""
    xbar = {f: 0.5 for f in FEATURES}
    classes = {k: {"features": ["host_battery", "msg_hss", "load_s1"],
                   "omega": {"host_battery": 0.5, "msg_hss": 0.3, "load_s1": 0.2},
                   "xbar": xbar, "v2_feature": "load_s2"} for k in CLASSES}
    return {"classes": classes, "theta": {sc: {k: theta_value for k in CLASSES} for sc in SCENARIOS},
            "kappa": {"ours": 2.0, "v1": 3.0, "v2": 4.0, "v3": 5.0}}


def rec(cls="Urgent", on_time=False, **feat):
    r = {"class": cls, "on_time": on_time, **{"s_" + f: 0.5 for f in FEATURES}}
    r.update({"s_" + f: v for f, v in feat.items()})
    return r


def test_shap_reward_formula_and_zero_cases():
    sel = fake_selection(theta_value=0.8)
    a = ShapReward(0.2, 2.0, sel["classes"], sel["theta"], window=200, variant="ours")
    assert a(rec(on_time=True), "Normal") == 0.0                    # on time -> 0
    # window now [1, 0]: share 0.5, q = 0.5 / 0.8
    x = rec(host_battery=0.9, msg_hss=0.1, load_s1=0.5)
    g = 0.5 * 0.4 + 0.3 * 0.4 + 0.2 * 0.0
    assert a(x, "Normal") == pytest.approx(-0.2 * 2.0 * (1 - 0.5 / 0.8) * g)
    # q_k = 1 (share above target) -> 0 even for a late message
    b = ShapReward(0.2, 2.0, sel["classes"], sel["theta"], window=200, variant="ours")
    for _ in range(9):
        b(rec(on_time=True), "Normal")
    assert b(x, "Normal") == 0.0                                    # share 0.9 >= 0.8
    # windows are per (scenario, class): another class/scenario starts from its own history
    assert b(rec("Alert", host_battery=0.9), "Normal") < 0
    assert b(rec(host_battery=0.9), "FluOutbreak") < 0


def test_shap_reward_window_is_last_200():
    sel = fake_selection(theta_value=1.0)
    a = ShapReward(1.0, 1.0, sel["classes"], sel["theta"], window=200, variant="v1")
    for _ in range(300):
        a(rec(on_time=False), "Normal")
    for _ in range(100):
        a(rec(on_time=True), "Normal")
    assert a.q("Normal", "Urgent") == pytest.approx(100 / 200)
    assert len(a.windows[("Normal", "Urgent")]) == 200


def test_variants_differ_only_in_feature_part():
    sel = fake_selection(theta_value=1.0)
    x = rec(host_battery=0.9, msg_hss=0.1, load_s1=0.5, load_s2=0.2, net_avg_utilization=1.0)
    g = {v: feature_part(v, sel["classes"]["Urgent"], x) for v in VARIANTS}
    assert g["ours"] == pytest.approx(0.5 * 0.4 + 0.3 * 0.4)
    assert g["v1"] == 1.0
    assert g["v2"] == pytest.approx(0.3)                            # |load_s2 - 0.5|
    assert g["v3"] == pytest.approx((0.4 + 0.4 + 0.3 + 0.5) / 16)
    for v in VARIANTS:                                              # same beta, kappa, q -> ratio of g
        a = ShapReward(0.1, 1.0, sel["classes"], sel["theta"], variant=v)
        a(rec(on_time=True), "Normal")                              # window [1, 0] -> q = 0.5
        assert a(x, "Normal") == pytest.approx(-0.1 * 1.0 * 0.5 * g[v])


def test_shap_reward_state_roundtrip():
    sel = fake_selection()
    a = ShapReward(0.1, 1.0, sel["classes"], sel["theta"])
    for i in range(7):
        a(rec(on_time=i % 2 == 0), "COVIDWave")
    b = ShapReward(0.1, 1.0, sel["classes"], sel["theta"])
    b.load_state_dict(json.loads(json.dumps(a.state_dict())))
    assert b.q("COVIDWave", "Urgent") == a.q("COVIDWave", "Urgent")
    x = rec(host_battery=1.0)
    assert a(x, "COVIDWave") == b(x, "COVIDWave")


@pytest.fixture
def sel_cfg(tiny_cfg, tmp_path):
    c = copy.deepcopy(tiny_cfg)
    p = tmp_path / "shap_selection.json"
    p.write_text(json.dumps(fake_selection(theta_value=0.99)))
    c["shap_reward"] = {"beta": 0.1, "window": 200, "v2_seed": 0, "selection_file": str(p)}
    return c


def test_addons_registered(sel_cfg):
    for v in VARIANTS:
        assert v in ADDONS and v in train.METHODS
        a = make_addon(v, sel_cfg, 0.5)
        assert a.variant == v and a.beta == 0.5 and a.kappa == fake_selection()["kappa"][v]
    assert make_addon("ours", sel_cfg).beta == 0.1


def test_missing_selection_stops(tiny_cfg, tmp_path):
    c = copy.deepcopy(tiny_cfg)
    c["shap_reward"] = {"selection_file": str(tmp_path / "none.json")}
    with pytest.raises(SystemExit):
        make_addon("ours", c, 0.1)


def test_ours_trains_resumes_and_evaluates(sel_cfg, tmp_path):
    """Tiny 'ours' run: add-on in the log and meta; --max-hours 0 + --resume gives the same log as an
    uninterrupted run (the q_k windows are restored from meta.json); evaluation names the logs."""
    full, part = tmp_path / "full", tmp_path / "part"
    args = ["--method", "ours", "--beta", "0.5", "--episodes", "3"]
    train.main(args + ["--out", str(full)], cfg=sel_cfg)
    train.main(args + ["--out", str(part), "--max-hours", "0"], cfg=sel_cfg)
    meta = json.loads((part / "meta.json").read_text())
    assert meta["episodes_done"] == 1 and meta["addon_state"]["windows"]
    assert meta["addon_info"] == {"variant": "ours", "kappa": 2.0, "window": 200}
    train.main(args + ["--out", str(part), "--resume"], cfg=sel_cfg)
    a = pd.read_csv(full / "train_log.csv").drop(columns="seconds")
    b = pd.read_csv(part / "train_log.csv").drop(columns="seconds")
    pd.testing.assert_frame_equal(a, b)
    assert (a["addon"] <= 0).all() and (a["addon"] < 0).any()
    logdir = tmp_path / "logs"
    evaluate.main(["--run", str(full), "--runs", "1", "--split", "validation", "--logdir", str(logdir)],
                  cfg=sel_cfg)
    assert sorted(p.name for p in logdir.glob("*.parquet")) == sorted(
        f"ours_b0.5_seed0_{s}_val.parquet" for s in SCENARIOS)


# ---------------------------------------------------------------- Step B

def test_select_features_rule():
    def d(**kw):
        out = {f: 0.0 for f in FEATURES}
        out.update(kw)
        return out
    deltas = {0: d(host_battery=.9, msg_hss=-.5, load_s1=.4, load_s2=.1),
              1: d(host_battery=.8, msg_hss=.6, load_s2=.5, load_s1=.05),
              2: d(host_battery=-.7, load_s3=.6, load_s1=.3, msg_hss=.2)}
    sel = shap_select.select_features(deltas, top=3, min_seeds=2)
    # top 3: s0 {hb, hss, s1}, s1 {hb, hss, s2}, s2 {hb, s3, s1} -> >= 2 seeds: hb, hss, s1
    assert sel["features"] == ["host_battery", "msg_hss", "load_s1"] and sel["filled"] == []
    assert sel["counts"]["host_battery"] == 3 and sel["counts"]["load_s2"] == 1
    m = {"host_battery": .8, "msg_hss": 1.3 / 3, "load_s1": .75 / 3}
    assert sel["omega"] == pytest.approx({f: v / sum(m.values()) for f, v in m.items()})
    # only one feature in >= 2 seeds -> filled with the next by mean |Delta|
    deltas = {0: d(host_battery=.9, msg_hss=.5, load_s1=.4),
              1: d(host_battery=.8, load_s2=.7, load_s3=.6),
              2: d(host_battery=.7, load_s4=.65, load_s5=.3)}
    sel = shap_select.select_features(deltas)
    assert sel["features"][0] == "host_battery" and len(sel["features"]) == 3
    assert sel["filled"] == sel["features"][1:] == ["load_s2", "load_s4"]
    assert sum(sel["omega"].values()) == pytest.approx(1.0)
    # msg_class (constant within a class) is excluded before ranking, even with the largest
    # |Delta| in every seed; the next by mean |Delta| fills its place
    deltas = {0: d(msg_class=2., host_battery=.9, msg_hss=.5, load_s1=.4),
              1: d(msg_class=2., host_battery=.8, msg_hss=.6, load_s1=.3),
              2: d(msg_class=2., host_battery=.7, msg_hss=.4, load_s1=.2)}
    sel = shap_select.select_features(deltas)
    assert sel["features"] == ["host_battery", "msg_hss", "load_s1"]
    assert sel["excluded"] == ["msg_class"] and "msg_class" not in sel["counts"]
    assert all("msg_class" not in t for t in sel["top_per_seed"].values())
    assert sel["mean_abs_delta"]["msg_class"] == pytest.approx(2.0)      # kept for the plots


def test_compute_kappa():
    sel = fake_selection()
    late = pd.DataFrame([{"scenario": "Normal", "class": k, **{"s_" + f: 0.5 for f in FEATURES}}
                         for k in ("Urgent", "Urgent", "Informative")])
    late.loc[0, "s_host_battery"] = 1.0                       # g_ours = 0.5 * 0.5 = 0.25
    th = {sc: {"Informative": .8, "Alert": .8, "Urgent": .8} for sc in SCENARIOS}
    d_pi0 = {sc: {"Informative": .8, "Alert": .6, "Urgent": .4} for sc in SCENARIOS}   # q_U .5, q_I 1
    k = shap_select.compute_kappa(late, sel["classes"], th, d_pi0, W)
    # D12 (revised): the Informative message (q_I = 1, term inactive) is left out of BOTH means
    static = (1 + 1) / 2
    assert k["ours"]["n_late"] == 2 and k["ours"]["n_late_all"] == 3
    assert k["ours"]["active_pairs"] == ["Normal|Urgent"]
    assert k["ours"]["mean_static"] == pytest.approx(static)
    assert k["ours"]["mean_unscaled"] == pytest.approx((0.5 * 0.25 + 0.5 * 0.0) / 2)
    assert k["ours"]["kappa"] == pytest.approx(static / (0.125 / 2))
    assert k["v1"]["kappa"] == pytest.approx(static / ((0.5 + 0.5) / 2))
    # the scaled ours term has the static mean strength per late message where it is active (D12)
    assert k["ours"]["kappa"] * k["ours"]["mean_unscaled"] == pytest.approx(static)
    # no active pair at all -> stop rather than divide by zero
    with pytest.raises(SystemExit):
        shap_select.compute_kappa(late, sel["classes"], th, th, W)


def test_draw_v2_fixed_and_not_constant_feature():
    a, b = shap_select.draw_v2(0), shap_select.draw_v2(0)
    assert a == b and set(a) == set(CLASSES)
    assert "msg_class" not in a.values()


def test_explain_chosen_column_and_additivity():
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(16, 8), torch.nn.ReLU(), torch.nn.LayerNorm(8),
                              torch.nn.Linear(8, 6))
    rng = np.random.default_rng(0)
    bg, X = rng.random((20, 16)), rng.random((6, 16))
    actions = np.array([0, 0, 3, 3, 5, 1])
    phi = shap_select.explain(net, bg, X, actions, nsamples=400)
    with torch.no_grad():
        out = net(torch.tensor(X, dtype=torch.float32)).numpy()
        base = net(torch.tensor(bg, dtype=torch.float32)).numpy().mean(0)
    diff = out[np.arange(6), actions] - base[actions]
    assert phi.shape == (6, 16)
    assert np.abs(phi.sum(1) - diff).max() < 0.25 * np.abs(diff).max() + 0.02   # expected gradients ~ additive


def test_shap_select_end_to_end(tiny_cfg, tmp_path):
    """Tiny model + 1 validation run per scenario -> shap_selection.json, phi parquet and figures."""
    run, logdir, out = tmp_path / "runs" / "ngsac_m_seed0", tmp_path / "logs", tmp_path / "out"
    train.main(["--episodes", "1", "--out", str(run)], cfg=tiny_cfg)
    evaluate.main(["--run", str(run), "--runs", "2", "--split", "validation", "--logdir", str(logdir)],
                  cfg=tiny_cfg)
    th = theta.compute_theta(["ngsac_m"], "validation", logdir)
    th["frozen"] = True
    # theta from NG-SAC-M alone gives q_k = 1 everywhere (no active pair, D12 stops); targets 1.0
    # make every pair with a late message active
    th["theta"] = {sc: {k: 1.0 for k in CLASSES} for sc in SCENARIOS}
    (tmp_path / "theta.json").write_text(json.dumps(th))
    res = shap_select.main(["--seeds", "0", "--min-seeds", "1", "--per-group", "5", "--background", "9",
                            "--nsamples", "20", "--theta", str(tmp_path / "theta.json"),
                            "--runs-dir", str(tmp_path / "runs"), "--out-dir", str(out)],
                           cfg=tiny_cfg, logdir=logdir)
    saved = json.loads((out / "shap_selection.json").read_text())
    assert saved["explainer"] == "shap.GradientExplainer" and saved["seeds"] == [0]
    assert set(saved["kappa"]) == set(VARIANTS)
    for k in CLASSES:
        c = saved["classes"][k]
        assert len(c["features"]) == 3 and sum(c["omega"].values()) == pytest.approx(1.0)
        assert set(c["xbar"]) == set(FEATURES)
    phi = pd.read_parquet(out / "shap" / "phi_seed0.parquet")
    assert {"phi_" + f for f in FEATURES} <= set(phi.columns) and len(phi) <= 30
    assert (out / "figures" / "diagnostics" / "shap_delta_bar.png").exists()
    assert (out / "figures" / "diagnostics" / "shap_late_vs_ontime.png").exists()
    assert res["classes"] == saved["classes"]
