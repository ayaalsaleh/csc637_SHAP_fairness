"""D15 (ours_act, v1_act, v2_act), D16 (ours_act_lag) and the test2 split (Nov 16).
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
from reward.act_reward import (ACT_VARIANTS, V2_ACT_POOL, ActReward, LagActReward, act_part,
                               draw_v2_act, server_of)
from reward.shap_reward import CTRL_FEATURES
from tests.test_step3a import tiny_cfg  # noqa: F401  (fixture)

W = {"Informative": 0.25, "Alert": 0.5, "Urgent": 1.0}


def act_selection(theta_value=0.8, gamma=0.5):
    """shap_selection_act.json-like dict (revised D15): per-server mean 0.3, sd 0.2; v2 feature
    host_battery with mean 0.3, sd 0.1."""
    servers = {f: {"mean": 0.3, "sd": 0.2, "n": 50} for f in CTRL_FEATURES}
    classes = {k: {"gamma": gamma, "server_stats": servers, "v2_act_feature": "host_battery",
                   "v2_act_stats": {"mean": 0.3, "sd": 0.1, "n": 50}} for k in CLASSES}
    return {"classes": classes, "theta": {sc: {k: theta_value for k in CLASSES} for sc in SCENARIOS},
            "static_weights": W, "E_ref": {sc: 1.0 for sc in SCENARIOS},
            "kappa": {"ours_act": 2.0, "v1_act": 3.0, "v2_act": 4.0, "ours_act_lag": 2.0}}


def rec(cls="Urgent", on_time=False, action=1, **feat):
    r = {"class": cls, "on_time": on_time, "action": action, **{"s_" + f: 0.3 for f in FEATURES}}
    r.update({"s_" + f: v for f, v in feat.items()})
    return r


def new(sel, variant="ours_act"):
    return ActReward(0.5, 2.0, sel["classes"], sel["theta"], W, variant=variant)


def test_ours_act_larger_for_loaded_chosen_server():
    """Required check (D15, revised): late Urgent message sent to server j; the term is more
    negative when server j was loaded (0.9) than when it was free (0.1), for EVERY server j.
    The load of a server not chosen does not matter, and local processing gets factor 1."""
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
    assert act_part("ours_act", act_selection(gamma=1.0)["classes"]["Alert"], x) == pytest.approx(2.0)
    assert act_part("ours_act", act_selection(gamma=0.25)["classes"]["Alert"], x) == pytest.approx(0.5)
    sel = act_selection()["classes"]["Alert"]
    sel = {**sel, "server_stats": {**sel["server_stats"], "load_s2": {"mean": 0.3, "sd": 0.0, "n": 1}}}
    assert act_part("ours_act", sel, x) == 0.0


def test_act_term_class_weight_parity_switch_and_on_time():
    sel = act_selection(theta_value=0.8)
    a = ActReward(1.0, 1.0, sel["classes"], sel["theta"], W, variant="v1_act")
    assert a(rec(on_time=True), "Normal") == 0.0
    # window [1, 0]: share 0.5, q = 0.5 / 0.8; Informative weight 0.25
    assert a(rec("Urgent"), "Normal") == pytest.approx(-1.0 * (1 - 0.5 / 0.8))
    b = ActReward(1.0, 1.0, sel["classes"], sel["theta"], W, variant="v1_act")
    assert b(rec("Informative"), "Normal") == pytest.approx(-0.25)
    c = ActReward(1.0, 1.0, sel["classes"], sel["theta"], W, variant="v1_act")
    for _ in range(9):
        c(rec(on_time=True), "Normal")
    assert c(rec(), "Normal") == 0.0                           # share 0.9 >= parity 0.8 -> off


def test_v1_act_and_v2_act_feature_parts():
    sel = act_selection()["classes"]["Alert"]
    x = rec("Alert", action=1, load_s1=0.9, host_battery=0.1)
    assert act_part("v1_act", sel, x) == 0.0
    assert act_part("v2_act", sel, x) == pytest.approx(0.5 * 2.0)  # gamma |0.1 - 0.3| / 0.1, any action
    assert act_part("ours_act", sel, x) == pytest.approx(0.5 * 3.0)
    df = pd.DataFrame([x, rec("Alert", action=2, load_s1=0.9, load_s2=0.5), rec("Alert", action=0)])
    assert np.allclose(act_part("ours_act", sel, df), [1.5, 0.5, 0.0])      # vectorised (kappa)


def test_gamma_and_class_stats():
    mad = {f: 0.01 for f in FEATURES}
    mad.update(host_battery=0.4, load_s1=0.1, load_s2=0.1)
    assert act_select.gamma_of(mad) == pytest.approx((0.2 + 0.03) / 0.4)
    on = pd.DataFrame([{"class": "Urgent", "action": a, "s_load_s1": v, "s_load_s2": 0.9,
                        **{"s_" + f: 0.5 for f in V2_ACT_POOL}}
                       for a, v in [(1, 0.2), (1, 0.4), (2, 0.8), (0, 0.9)]])
    for f in ("load_s3", "load_s4", "load_s5"):
        on["s_" + f] = 0.0
    servers, v2 = act_select.class_stats(on, "Urgent", "host_battery")
    assert servers["load_s1"]["mean"] == pytest.approx(0.3)           # only messages SENT TO s1
    assert servers["load_s1"]["sd"] == pytest.approx(np.std([0.2, 0.4], ddof=1))
    assert servers["load_s2"] == {"mean": 0.9, "sd": 0.0, "n": 1}      # n < 2 -> sd 0 -> g = 0
    assert servers["load_s3"]["n"] == 0 and v2["n"] == 4


def test_v2_act_pool_and_draw():
    assert not set(V2_ACT_POOL) & set(CTRL_FEATURES) and "msg_class" not in V2_ACT_POOL
    assert len(V2_ACT_POOL) == 10
    d = draw_v2_act(0)
    assert d == draw_v2_act(0) and set(d) == set(CLASSES) and set(d.values()) <= set(V2_ACT_POOL)
    assert [server_of(f) for f in CTRL_FEATURES] == [1, 2, 3, 4, 5]


def test_lag_update_rule():
    """D16: beta_s <- clip(beta_s + eta (theta_U - D_U) - eta max(0, E/E_ref - 1.1), 0, 2)."""
    sel = act_selection(theta_value=0.8)
    a = LagActReward(0.2, 2.0, sel["classes"], sel["theta"], W, sel["E_ref"], eta=0.5)
    for ok in (1, 0, 0, 0):                                    # D_U window 0.25
        a(rec(on_time=bool(ok)), "Normal")
    out = a.end_episode("Normal", 1.0)                         # energy within margin
    assert out["beta_s"] == 0.2 and out["beta_s_next"] == pytest.approx(0.2 + 0.5 * (0.8 - 0.25))
    out = a.end_episode("Normal", 1.5)                         # energy 50 % over E_ref
    assert out["beta_s_next"] == pytest.approx(0.475 + 0.5 * 0.55 - 0.5 * 0.4)
    assert a.beta_for("FluOutbreak") == 0.2                    # per scenario
    for _ in range(20):
        a.end_episode("Normal", 1.0)
    assert a.beta_for("Normal") == 2.0                         # clipped
    for _ in range(40):
        a.end_episode("Normal", 9.0)
    assert a.beta_for("Normal") == 0.0
    b = LagActReward(0.2, 2.0, sel["classes"], sel["theta"], W, sel["E_ref"], eta=0.5)
    b.load_state_dict(json.loads(json.dumps(a.state_dict())))
    assert b.beta_for("Normal") == 0.0 and b.windows == a.windows


@pytest.fixture
def act_cfg(tiny_cfg, tmp_path):                               # noqa: F811
    c = copy.deepcopy(tiny_cfg)
    (tmp_path / "sel_act.json").write_text(json.dumps(act_selection()))
    c["act_reward"] = {"selection_file": str(tmp_path / "sel_act.json"), "eta": 0.05, "lag_beta0": 0.2}
    return c


def test_registry_and_run_names(act_cfg):
    for m in ACT_VARIANTS:
        assert m in ADDONS and m in train.METHODS
    assert make_addon("v2_act", act_cfg, 0.5).kappa == 4.0
    lag = make_addon("ours_act_lag", act_cfg, None, 0.2)
    assert lag.eta == 0.2 and lag.beta == 0.2 and lag.kappa == 2.0
    assert train.run_name("ours_act", 1, 0.5) == "ours_act_b0.5_seed1"
    assert train.run_name("ours_act_lag", 0, 0.2, 0.05) == "ours_act_lag_eta0.05_seed0"
    assert train.run_name("ours_act_lag", 0, 0.3, 0.05) == "ours_act_lag_eta0.05_b0.3_seed0"
    assert train.run_name("static_penalty", 2, 0.05) == "static_penalty_b0.05_seed2"   # unchanged


def test_lag_trains_logs_beta_s_and_evaluates_test2(act_cfg, tmp_path):
    out, logdir = tmp_path / "run", tmp_path / "logs"
    train.main(["--method", "ours_act_lag", "--eta", "0.2", "--episodes", "2", "--out", str(out)], cfg=act_cfg)
    log = pd.read_csv(out / "train_log.csv")
    assert {"beta_s", "beta_s_next", "D_U_window"} <= set(log.columns) and len(log) == 2
    assert (log["beta_s"] == 0.2).all()                        # 2 episodes, 2 different scenarios
    meta = json.loads((out / "meta.json").read_text())
    assert meta["eta"] == 0.2 and "beta_s" in meta["addon_state"]
    evaluate.main(["--run", str(out), "--runs", "1", "--split", "test2", "--logdir", str(logdir)], cfg=act_cfg)
    names = sorted(p.name for p in logdir.glob("*.parquet"))
    assert names == sorted(f"ours_act_lag_eta0.2_seed0_{s}_test2.parquet" for s in SCENARIOS)
    df = pd.read_parquet(logdir / names[0])
    assert df["eval_seed"].unique().tolist() == [200] and (df["eta"] == 0.2).all()


def test_eta_only_for_lag(act_cfg, tmp_path):
    with pytest.raises(SystemExit):
        train.main(["--method", "ours_act", "--eta", "0.1", "--episodes", "1", "--out", str(tmp_path)],
                   cfg=act_cfg)


def test_test2_split_is_new_and_eval_unchanged():
    assert SPLITS["test2"] == tuple(range(200, 230)) and SPLITS["eval"] == tuple(range(42, 72))
    assert SPLITS["validation"] == tuple(range(100, 110))
    assert split_suffix("eval") == "" and split_suffix("test2") == "_test2"
    assert log_name("ours_act_b0.5_seed0", "Normal", "test2") == "ours_act_b0.5_seed0_Normal_test2.parquet"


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
    """D12 rule with parity: kappa * mean unscaled = mean w_k over the active pairs' late messages."""
    df = fake_logs()
    late = df[df["late"]]
    sel = act_selection()
    theta = sel["theta"]
    d_pi0 = {sc: {"Informative": 0.9, "Alert": 0.4, "Urgent": 0.4} for sc in SCENARIOS}  # I inactive
    kap = act_select.compute_kappa_act(late, sel["classes"], theta, d_pi0, W)
    act = late[late["class"] != "Informative"]
    for v, d in kap.items():
        assert d["n_late"] == len(act)
        assert d["kappa"] * d["mean_unscaled"] == pytest.approx(act["class"].map(W).mean())
    assert kap["v1_act"]["mean_unscaled"] == pytest.approx((act["class"].map(W) * 0.5).mean())
    assert kap["ours_act"]["kappa"] <= kap["v1_act"]["kappa"]        # S >= 0
    fs = act_select.factor_stats(late, sel["classes"])
    assert fs["v1_act"]["Urgent"]["mean"] == 1.0 and fs["ours_act"]["Urgent"]["max"] >= 1.0
    e = act_select.energy_ref([df, df])
    assert e["Normal"] == pytest.approx(1.0) and e["MassCasualty"] == pytest.approx(1.3)


def test_select_beta_eta_grid_seeds_and_tag(tmp_path, monkeypatch):
    """--etas names runs by eta, --seeds averages seeds, --prefer-tag uses tagged logs first."""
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
    m, used, tags = select_beta.grid_point_means("ours_act_lag", 0.05, [0, 1], tmp_path, "eta", "screen100")
    assert used == [0, 1] and tags == {"0": None, "1": "screen100"}
    assert m["Normal"]["D_U"] == pytest.approx(0.7)
    assert ("ours_act_lag_eta0.05_seed1", "screen100") in calls


def test_select_beta_theta_defaults(tmp_path):
    """D16 note: revision methods default to the parity targets; earlier methods keep theta.json;
    an earlier method on parity writes beta_<method>_parity.json."""
    for m in ("ours_act", "ours_act_lag", "v1_act", "v2_act"):
        assert select_beta.theta_choice(m, None, tmp_path)[0] == tmp_path / "theta_parity.json"
    assert select_beta.theta_choice("static_penalty", None, tmp_path)[0] == tmp_path / "theta.json"
    assert select_beta.theta_choice("static_penalty", "x.json", tmp_path)[0].name == "x.json"
    assert select_beta.default_out("static_penalty", {"parity": True}, tmp_path).name == "beta_static_penalty_parity.json"
    assert select_beta.default_out("static_penalty", {"frozen": True}, tmp_path).name == "beta_static_penalty.json"
    assert select_beta.default_out("ours_act", {"parity": True}, tmp_path).name == "beta_ours_act.json"


def test_z_cap_at_3():
    """D15 3-sigma outlier cap: ours_act g <= 3 (z = 10 here), v2_act |z| <= 3 (both signs)."""
    sel = act_selection(gamma=1.0)["classes"]["Urgent"]
    assert act_part("ours_act", sel, rec(action=1, load_s1=0.3 + 10 * 0.2)) == pytest.approx(3.0)
    assert act_part("ours_act", sel, rec(action=1, load_s1=0.3 + 2 * 0.2)) == pytest.approx(2.0)
    assert act_part("v2_act", sel, rec(host_battery=0.3 + 0.5)) == pytest.approx(3.0)
    assert act_part("v2_act", sel, rec(host_battery=0.3 - 0.5)) == pytest.approx(3.0)
    a = ActReward(1.0, 1.0, {"Urgent": sel}, act_selection()["theta"], W, variant="ours_act")
    assert a(rec(action=2, load_s2=0.99), "Normal") >= -1.0 * (1 + 3.0) - 1e-12
