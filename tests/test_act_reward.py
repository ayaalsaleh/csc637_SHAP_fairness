"""SHAP-guided reward adjustment ours_act (reward/act_reward.py, experiments/act_select.py) and the splits.
Run:  python -m pytest -q
"""
import copy
import json

import numpy as np
import pandas as pd
import pytest

from env import FEATURES
from env.config import CLASSES
from experiments import act_select, evaluate, select_beta, train
from experiments.runner import SCENARIOS, SPLITS, log_name, split_suffix
from reward import ADDONS, make_addon
from reward.act_reward import ActReward, act_part, server_of
from reward.shap_reward import CTRL_FEATURES
from tests.test_shap_select import tiny_cfg  # noqa: F401  (fixture)

W = {"Informative": 0.25, "Alert": 0.5, "Urgent": 1.0}


def act_selection(theta_value=0.8, gamma=0.5):
    """shap_selection_act.json-like dict: per-server mean 0.3, sd 0.2."""
    servers = {f: {"mean": 0.3, "sd": 0.2, "n": 50} for f in CTRL_FEATURES}
    classes = {k: {"gamma": gamma, "server_stats": servers} for k in CLASSES}
    return {"classes": classes, "theta": {sc: {k: theta_value for k in CLASSES} for sc in SCENARIOS},
            "static_weights": W, "kappa": {"ours_act": 2.0}}


def rec(cls="Urgent", on_time=False, action=1, **feat):
    r = {"class": cls, "on_time": on_time, "action": action, **{"s_" + f: 0.3 for f in FEATURES}}
    r.update({"s_" + f: v for f, v in feat.items()})
    return r


def new(sel):
    return ActReward(0.5, 2.0, sel["classes"], sel["theta"], W)


def test_ours_act_larger_for_loaded_chosen_server():
    """Late Urgent message sent to server j: the term is more negative when server j was loaded (0.9)
    than when it was free (0.1), for every server j. The load of a server not chosen does not matter,
    and local processing gets factor 1."""
    sel = act_selection()
    base = -0.5 * 2.0 * 1.0 * 1.0                               # window [0]: q = 0
    for j in range(1, 6):
        loaded = new(sel)(rec(action=j, **{f"load_s{j}": 0.9}), "Normal")
        free = new(sel)(rec(action=j, **{f"load_s{j}": 0.1}), "Normal")
        assert loaded < free < 0
        assert loaded == pytest.approx(base * (1 + 0.5 * (0.9 - 0.3) / 0.2))      # gamma * z
        assert free == pytest.approx(base)                                        # max(0, z < 0)
    assert new(sel)(rec(action=3, load_s1=0.9), "Normal") == pytest.approx(base)  # other server
    assert new(sel)(rec(action=0, load_s1=0.9, load_s2=0.9), "Normal") == pytest.approx(base)


def test_gamma_scales_the_shap_part_and_sd_zero_gives_zero():
    x = rec(action=2, load_s2=0.7)
    assert act_part(act_selection(gamma=1.0)["classes"]["Alert"], x) == pytest.approx(2.0)
    assert act_part(act_selection(gamma=0.25)["classes"]["Alert"], x) == pytest.approx(0.5)
    sel = act_selection()["classes"]["Alert"]
    sel = {**sel, "server_stats": {**sel["server_stats"], "load_s2": {"mean": 0.3, "sd": 0.0, "n": 1}}}
    assert act_part(sel, x) == 0.0


def test_act_term_class_weight_target_switch_and_on_time():
    sel = act_selection(theta_value=0.8, gamma=0.0)                # gamma 0: factor 1
    a = ActReward(1.0, 1.0, sel["classes"], sel["theta"], W)
    assert a(rec(on_time=True), "Normal") == 0.0
    # window [1, 0]: share 0.5, q = 0.5 / 0.8
    assert a(rec("Urgent"), "Normal") == pytest.approx(-1.0 * (1 - 0.5 / 0.8))
    b = ActReward(1.0, 1.0, sel["classes"], sel["theta"], W)
    assert b(rec("Informative"), "Normal") == pytest.approx(-0.25)     # Informative weight 0.25
    c = ActReward(1.0, 1.0, sel["classes"], sel["theta"], W)
    for _ in range(9):
        c(rec(on_time=True), "Normal")
    assert c(rec(), "Normal") == 0.0                                    # share 0.9 >= target 0.8 -> off


def test_act_part_vectorised():
    sel = act_selection()["classes"]["Alert"]
    df = pd.DataFrame([rec("Alert", action=1, load_s1=0.9), rec("Alert", action=2, load_s1=0.9, load_s2=0.5),
                       rec("Alert", action=0)])
    assert np.allclose(act_part(sel, df), [1.5, 0.5, 0.0])


def test_z_cap_at_3():
    sel = act_selection(gamma=1.0)["classes"]["Urgent"]
    assert act_part(sel, rec(action=1, load_s1=0.3 + 10 * 0.2)) == pytest.approx(3.0)
    assert act_part(sel, rec(action=1, load_s1=0.3 + 2 * 0.2)) == pytest.approx(2.0)


def test_gamma_and_class_stats():
    mad = {f: 0.01 for f in FEATURES}
    mad.update(host_battery=0.4, load_s1=0.1, load_s2=0.1)
    assert act_select.gamma_of(mad) == pytest.approx((0.2 + 0.03) / 0.4)
    on = pd.DataFrame([{"class": "Urgent", "action": a, "s_load_s1": v, "s_load_s2": 0.9}
                       for a, v in [(1, 0.2), (1, 0.4), (2, 0.8), (0, 0.9)]])
    for f in ("load_s3", "load_s4", "load_s5"):
        on["s_" + f] = 0.0
    servers = act_select.class_stats(on, "Urgent")
    assert servers["load_s1"]["mean"] == pytest.approx(0.3)           # only messages sent to s1
    assert servers["load_s1"]["sd"] == pytest.approx(np.std([0.2, 0.4], ddof=1))
    assert servers["load_s2"] == {"mean": 0.9, "sd": 0.0, "n": 1}      # n < 2 -> sd 0 -> g = 0
    assert servers["load_s3"]["n"] == 0
    assert [server_of(f) for f in CTRL_FEATURES] == [1, 2, 3, 4, 5]


def fake_logs(n=60, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for sc in SCENARIOS:
        for i in range(n):
            r = {"scenario": sc, "run": i % 3, "step": i, "class": CLASSES[i % 3],
                 "on_time": bool(rng.random() < 0.5), "action": int(rng.integers(6)),
                 "energy": 1.0 + 0.1 * SCENARIOS.index(sc), "latency": 0.5, "delivered": True}
            r.update({"s_" + f: float(rng.random()) for f in FEATURES})
            rows.append(r)
    df = pd.DataFrame(rows)
    df["late"] = ~df["on_time"]
    return df


def test_kappa_act_matches_static_strength():
    """kappa * mean unscaled term = mean w_k over the late messages of the active (scenario, class) pairs."""
    late = fake_logs()
    late = late[late["late"]]
    sel = act_selection()
    d_pi0 = {sc: {"Informative": 0.9, "Alert": 0.4, "Urgent": 0.4} for sc in SCENARIOS}  # I inactive
    kap = act_select.compute_kappa_act(late, sel["classes"], sel["theta"], d_pi0, W)
    act = late[late["class"] != "Informative"]
    assert kap["n_late"] == len(act)
    assert kap["kappa"] * kap["mean_unscaled"] == pytest.approx(act["class"].map(W).mean())
    assert kap["mean_unscaled"] >= (act["class"].map(W) * 0.5).mean()     # factor >= 1, q = 0.5
    fs = act_select.factor_stats(late, sel["classes"])
    assert fs["Urgent"]["max"] >= fs["Urgent"]["mean"] >= 1.0
    with pytest.raises(SystemExit):                                     # no active pair
        act_select.compute_kappa_act(late, sel["classes"], sel["theta"], sel["theta"], W)


@pytest.fixture
def act_cfg(tiny_cfg, tmp_path):                               # noqa: F811
    c = copy.deepcopy(tiny_cfg)
    (tmp_path / "sel_act.json").write_text(json.dumps(act_selection()))
    c["act_reward"] = {"selection_file": str(tmp_path / "sel_act.json"), "beta": 0.2, "window": 200}
    return c


def test_registry_and_run_names(act_cfg):
    assert "ours_act" in ADDONS and "ours_act" in train.METHODS
    a = make_addon("ours_act", act_cfg, 0.5)
    assert a.kappa == 2.0 and a.beta == 0.5 and make_addon("ours_act", act_cfg).beta == 0.2
    assert train.run_name("ours_act", 1, 0.5) == "ours_act_b0.5_seed1"
    assert train.run_name("static_penalty", 2, 0.05) == "static_penalty_b0.05_seed2"
    assert train.run_name("ngsac_m", 3) == "ngsac_m_seed3"


def test_ours_act_trains_and_evaluates_test2(act_cfg, tmp_path):
    out, logdir = tmp_path / "run", tmp_path / "logs"
    train.main(["--method", "ours_act", "--beta", "0.5", "--episodes", "2", "--out", str(out)], cfg=act_cfg)
    log = pd.read_csv(out / "train_log.csv")
    assert len(log) == 2 and (log["addon"] <= 0).all()
    meta = json.loads((out / "meta.json").read_text())
    assert meta["method"] == "ours_act" and meta["n_state"] == 16 and meta["addon_info"]["kappa"] == 2.0
    evaluate.main(["--run", str(out), "--runs", "1", "--split", "test2", "--logdir", str(logdir)], cfg=act_cfg)
    names = sorted(p.name for p in logdir.glob("*.parquet"))
    assert names == sorted(f"ours_act_b0.5_seed0_{s}_test2.parquet" for s in SCENARIOS)
    assert pd.read_parquet(logdir / names[0])["eval_seed"].unique().tolist() == [200]


def test_splits():
    assert SPLITS["test2"] == tuple(range(200, 230)) and SPLITS["eval"] == tuple(range(42, 72))
    assert SPLITS["validation"] == tuple(range(100, 110))
    assert split_suffix("eval") == "" and split_suffix("test2") == "_test2"
    assert log_name("ours_act_b0.5_seed0", "Normal", "test2") == "ours_act_b0.5_seed0_Normal_test2.parquet"


def test_select_beta_seeds_and_tag(tmp_path, monkeypatch):
    """--seeds averages seeds per beta, --prefer-tag uses tagged logs first."""
    calls = []

    def fake_means(run, logdir, tag=None):
        calls.append((run, tag))
        if run.endswith("seed1") and tag is None:
            return None                                       # seed 1: only a tagged log
        if run.endswith("seed0") and tag:
            return None                                       # seed 0: only an untagged log
        v = 0.6 if run.endswith("seed0") else 0.8
        return {sc: {"D_I": v, "D_A": v, "D_U": v, "energy": 1.0, "latency": 0.5} for sc in SCENARIOS}

    monkeypatch.setattr(select_beta, "scenario_means", fake_means)
    m, used, tags = select_beta.grid_point_means("ours_act", 0.2, [0, 1], tmp_path, "screen100")
    assert used == [0, 1] and tags == {"0": None, "1": "screen100"}
    assert m["Normal"]["D_U"] == pytest.approx(0.7)
    assert ("ours_act_b0.2_seed1", "screen100") in calls


def test_select_beta_theta_defaults(tmp_path):
    """ours_act defaults to the parity targets, other methods to theta.json; another method scored on
    parity targets writes beta_<method>_parity.json."""
    assert select_beta.theta_choice("ours_act", None, tmp_path)[0] == tmp_path / "theta_parity.json"
    assert select_beta.theta_choice("static_penalty", None, tmp_path)[0] == tmp_path / "theta.json"
    assert select_beta.theta_choice("static_penalty", "x.json", tmp_path)[0].name == "x.json"
    assert select_beta.default_out("static_penalty", {"parity": True}, tmp_path).name == "beta_static_penalty_parity.json"
    assert select_beta.default_out("static_penalty", {"frozen": True}, tmp_path).name == "beta_static_penalty.json"
    assert select_beta.default_out("ours_act", {"parity": True}, tmp_path).name == "beta_ours_act.json"
