"""D19 ours_act_q_con (Nov 17): ours_act_q + energy cost -lambda_s e_msg / E_ref_s with a per-scenario
dual-ascent lambda_s. Run:  python -m pytest -q
"""
import json

import pandas as pd
import pytest

from agents.ngsac_m import NGSACM
from agents.q_obs import QOBS_METHODS
from experiments import evaluate, select_beta, train
from experiments.runner import SCENARIOS, log_name
from reward import ADDONS, TAKES_ETA, make_addon
from reward.act_reward import ACT_VARIANTS, ConActReward

C = {"Informative": 1.0, "Alert": 0.75, "Urgent": 0.25}         # D19 c_k = 1.25 - w_k
from tests.test_d15_act import W, act_cfg, act_selection, rec  # noqa: F401  (fixture)
from tests.test_step3a import tiny_cfg  # noqa: F401  (fixture)


def con(eta=0.5, e_ref=None, beta=0.5):
    sel = act_selection(theta_value=0.8)
    return ConActReward(beta, 2.0, sel["classes"], sel["theta"], W, e_ref or sel["E_ref"], eta=eta)


def erec(energy=1.0, **kw):
    r = rec(**kw)
    r["energy"] = energy
    return r


def test_lambda_rises_over_budget_and_falls_to_zero_under():
    """D19: lambda_s <- clip(lambda_s + eta (E_ep / E_ref - 1.10), 0, 5), start 0, per scenario."""
    a = con(eta=0.5)
    assert a.lambda_for("Normal") == 0.0
    out = a.end_episode("Normal", 1.5)                              # 50 % over E_ref = 1.0
    assert out["lambda_s"] == 0.0 and out["lambda_s_next"] == pytest.approx(0.5 * 0.4)
    assert out["energy_ratio_ref"] == pytest.approx(1.5)
    out = a.end_episode("Normal", 1.5)
    assert out["lambda_s_next"] == pytest.approx(0.4)               # keeps rising while over budget
    assert a.lambda_for("FluOutbreak") == 0.0                       # per scenario
    a.end_episode("Normal", 1.05)                                   # under 1.10: falls
    assert a.lambda_for("Normal") == pytest.approx(0.4 - 0.5 * 0.05)
    for _ in range(50):
        a.end_episode("Normal", 0.9)
    assert a.lambda_for("Normal") == 0.0                            # clipped at 0 when under budget
    a.end_episode("Normal", 1.10)                                   # exactly at budget: no change
    assert a.lambda_for("Normal") == 0.0
    for _ in range(100):
        a.end_episode("COVIDWave", 9.0)
    assert a.lambda_for("COVIDWave") == 5.0                         # clipped at 5


def test_energy_cost_on_every_message_plus_ours_act_term(act_cfg):   # noqa: F811
    """With lambda_s = 0 the reward equals ours_act_q (= ours_act); then -lambda c_k e / E_ref on every
    message (erec default class Urgent, c_U = 0.25)."""
    q = make_addon("ours_act_q", act_cfg, 0.5)
    c = make_addon("ours_act_q_con", act_cfg, 0.5, 0.1)
    assert c.kappa == q.kappa and c.beta == 0.5 and c.eta == 0.1
    for r in (erec(action=2, load_s2=0.9), erec(cls="Alert", action=0), erec(on_time=True)):
        assert c(dict(r), "Normal") == pytest.approx(q(dict(r), "Normal"))
    c.lambda_s["Normal"] = 2.0
    e_ref = 1.0                                                     # act_selection: E_ref = 1.0
    assert c(erec(energy=0.6, on_time=True), "Normal") == pytest.approx(-2.0 * 0.25 * 0.6 / e_ref)
    assert c(erec(energy=0.6, on_time=True), "FluOutbreak") == 0.0  # lambda 0 there
    # the energy terms of the episode are reported and reset by end_episode
    out = c.end_episode("Normal", 1.0)
    assert out["addon_energy"] == pytest.approx(-0.3) and c.ep_energy_term == 0.0
    # late message: ours_act term + energy term (fresh add-ons, same q_k window history)
    q2, c2 = make_addon("ours_act_q", act_cfg, 0.5), make_addon("ours_act_q_con", act_cfg, 0.5, 0.1)
    c2.lambda_s["Normal"] = 2.0
    late = erec(energy=0.6, action=2, load_s2=0.9)
    assert c2(dict(late), "Normal") == pytest.approx(q2(dict(late), "Normal") - 2.0 * 0.25 * 0.6)


def test_class_weighted_energy_cost():
    """D19 revision (gap diagnostic): c_k = 1.25 - w_k per class; Urgent costs less than Informative."""
    a = con()
    assert a.energy_c == pytest.approx(C)
    a.lambda_s["Normal"] = 1.0
    cost = {k: -a(erec(cls=k, energy=0.8, on_time=True), "Normal") for k in C}
    for k in C:
        assert cost[k] == pytest.approx(C[k] * 0.8)
    assert cost["Urgent"] < cost["Alert"] < cost["Informative"]
    # lambda update still uses total (unweighted) energy per message
    assert a.end_episode("Normal", 1.5)["lambda_s_next"] == pytest.approx(1.0 + 0.5 * 0.4)


def test_e_ref_is_per_scenario():
    a = con(e_ref={sc: 2.0 if sc == "MassCasualty" else 1.0 for sc in SCENARIOS})
    a.lambda_s = {"MassCasualty": 1.0, "Normal": 1.0}
    assert a(erec(cls="Informative", energy=1.0, on_time=True), "MassCasualty") == pytest.approx(-0.5)
    assert a(erec(cls="Informative", energy=1.0, on_time=True), "Normal") == pytest.approx(-1.0)
    assert a.end_episode("MassCasualty", 2.2)["energy_ratio_ref"] == pytest.approx(1.1)


def test_state_roundtrip():
    a = con()
    a(erec(on_time=False), "Normal")
    a.end_episode("Normal", 2.0)
    b = con()
    b.load_state_dict(json.loads(json.dumps(a.state_dict())))
    assert b.lambda_s == a.lambda_s and b.windows == a.windows


def test_registry_names_and_inputs(act_cfg, tiny_cfg):              # noqa: F811
    m = "ours_act_q_con"
    assert m in ACT_VARIANTS and m in ADDONS and m in TAKES_ETA and m in QOBS_METHODS
    assert m in train.METHODS and m in select_beta.REVISION_METHODS
    assert NGSACM(tiny_cfg, **train.METHODS[m]).n_state == 19
    assert train.run_name(m, 1, 0.5, 0.1) == "ours_act_q_con_b0.5_eta0.1_seed1"
    assert train.run_name("ours_act_lag", 0, 0.2, 0.05) == "ours_act_lag_eta0.05_seed0"   # unchanged
    assert train.run_name("ours_act_q", 0, 0.5) == "ours_act_q_b0.5_seed0"                  # unchanged
    d = make_addon(m, act_cfg, None, None)                          # defaults: beta 0.2, con_eta 0.1
    assert d.beta == 0.2 and d.eta == 0.1 and d.lambda_max == 5.0 and d.energy_tol == 0.10


def test_trains_logs_lambda_and_evaluates(act_cfg, tmp_path):       # noqa: F811
    out, logdir = tmp_path / "run", tmp_path / "logs"
    train.main(["--method", "ours_act_q_con", "--beta", "0.5", "--eta", "0.1", "--episodes", "2",
                "--out", str(out)], cfg=act_cfg)
    log = pd.read_csv(out / "train_log.csv")
    assert {"lambda_s", "lambda_s_next", "energy_ratio_ref", "addon_energy"} <= set(log.columns)
    assert (log["lambda_s"] == 0.0).all()                           # 2 episodes, 2 scenarios, start 0
    exp = (log["lambda_s"] + 0.1 * (log["energy_ratio_ref"] - 1.10)).clip(0, 5)
    assert log["lambda_s_next"].tolist() == pytest.approx(exp.tolist())
    meta = json.loads((out / "meta.json").read_text())
    assert meta["n_state"] == 19 and meta["beta"] == 0.5 and meta["eta"] == 0.1
    assert "lambda_s" in meta["addon_state"]
    evaluate.main(["--run", str(out), "--runs", "1", "--split", "validation", "--logdir", str(logdir)],
                  cfg=act_cfg)
    df = pd.read_parquet(logdir / log_name("ours_act_q_con_b0.5_eta0.1_seed0", "Normal", "validation"))
    assert {"obs_q_I", "obs_q_A", "obs_q_U"} <= set(df.columns)
    assert (df["beta"] == 0.5).all() and (df["eta"] == 0.1).all()


def test_select_beta_beta_eta_grid(tmp_path, monkeypatch):
    """D19: (beta, eta) grid points name runs <method>_b<beta>_eta<eta>_seed<s>; tuple keys select."""
    calls = []

    def fake_means(run, logdir, tag=None):
        calls.append(run)
        v = 0.9 if "_b0.5_" in run else 0.7
        return {sc: {"D_I": v, "D_A": v, "D_U": v, "energy": 1.0, "latency": 0.5} for sc in SCENARIOS}

    monkeypatch.setattr(select_beta, "scenario_means", fake_means)
    m, used, _ = select_beta.grid_point_means("ours_act_q_con", (0.5, 0.1), [0, 1], tmp_path, "beta_eta")
    assert used == [0, 1] and "ours_act_q_con_b0.5_eta0.1_seed1" in calls
    base = {sc: {"D_I": .8, "D_A": .8, "D_U": .8, "energy": 1.0, "latency": 0.5} for sc in SCENARIOS}
    theta = {sc: {"Informative": .8, "Alert": .8, "Urgent": .8} for sc in SCENARIOS}
    cands = {(0.2, 0.1): fake_means("ours_act_q_con_b0.2_eta0.1_seed0", tmp_path), (0.5, 0.1): m}
    chosen, _ = select_beta.select(cands, base, theta)
    assert chosen == (0.5, 0.1) and select_beta.fmt(chosen) == "b0.5_eta0.1" and select_beta.fmt(0.2) == "0.2"
