"""D17 (no-inversion targets), D18 (ours_act_q: 19 inputs) and the diagnostic bounds (Nov 16).
Run:  python -m pytest -q
"""
import copy
import json

import numpy as np
import pandas as pd
import pytest

from agents.ngsac_m import NGSACM
from agents.q_obs import QOBS_METHODS, QObsPolicy, ShortfallTracker
from agents.rules import BASELINES, EarliestFinish
from env import HospitalEnv
from env.config import CLASSES
from experiments import analyze, bounds, evaluate, train
from experiments import theta as theta_mod
from experiments.runner import SCENARIOS, SPLITS, TEST2_SEEDS, VAL_SEEDS, log_name, run_shift
from reward import make_addon
from reward.shap_reward import ShapReward
from tests.test_analyze import PARITY, THETA, D, fake
from tests.test_d15_act import act_cfg, act_selection, rec  # noqa: F401  (fixture)
from tests.test_step3a import tiny_cfg  # noqa: F401  (fixture)


# ---------------------------------------------------------------- D17
def ngsac_val_logs(logs, d_i=(0.7, 0.8, 0.9)):
    logs.mkdir(parents=True, exist_ok=True)
    for s, i in zip((0, 1, 2), d_i):
        for sc in SCENARIOS:
            fake(D(i, .5, .3), seeds=VAL_SEEDS).to_parquet(
                logs / log_name(f"ngsac_m_seed{s}", sc, "validation"), index=False)


def test_noinv_is_ngsac_validation_informative_rate(tmp_path):
    """D17: theta_k = NG-SAC-M's validation D_I (mean of the 3 seed means), the same for every class."""
    ngsac_val_logs(tmp_path / "logs")
    res = theta_mod.compute_noinv(tmp_path / "logs")
    for sc in SCENARIOS:
        assert all(res["theta"][sc][k] == pytest.approx(0.8) for k in CLASSES)
    assert res["noinv"] and res["decision"] == "D17"
    (tmp_path / "logs" / log_name("ngsac_m_seed2", "Normal", "validation")).unlink()
    with pytest.raises(SystemExit):
        theta_mod.compute_noinv(tmp_path / "logs")


def test_noinv_cli_writes_own_file_only(tmp_path, monkeypatch):
    ngsac_val_logs(tmp_path / "logs")
    (tmp_path / "theta.json").write_text('{"keep": 1}')
    (tmp_path / "theta_parity.json").write_text('{"keep": 2}')
    monkeypatch.setattr(theta_mod, "results_dir", lambda cfg: tmp_path)
    monkeypatch.setattr(theta_mod, "provenance", lambda cfg, logdir: {"date": "test"})
    theta_mod.main(["--noinv"], logdir=tmp_path / "logs", cfg={"setting": "sev"})
    saved = json.loads((tmp_path / "theta_noinv.json").read_text())
    assert saved["noinv"] and saved["decision"] == "D17" and not saved["frozen"]
    assert json.loads((tmp_path / "theta.json").read_text()) == {"keep": 1}
    assert json.loads((tmp_path / "theta_parity.json").read_text()) == {"keep": 2}
    with pytest.raises(SystemExit):                                  # no overwrite without --force
        theta_mod.main(["--noinv"], logdir=tmp_path / "logs", cfg={"setting": "sev"})


def build_test2(tmp_path, methods=("priority_rule", "ngsac_m", "ours_act_q_b0.5")):
    logs, runs = tmp_path / "logs", tmp_path / "runs"
    logs.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for m in methods:
        for s in ((0,) if m in analyze.RULES else (0, 1, 2)):
            run = f"{m}_seed{s}"
            if m not in analyze.RULES:
                (runs / run).mkdir(parents=True)
                (runs / run / "meta.json").write_text(json.dumps({"episodes_done": 300}))
            for sc in SCENARIOS:
                fake(D(.8, .7, .9 if m.startswith("ours") else .5), n=20, seeds=TEST2_SEEDS, rng=rng,
                     jitter=0.1).to_parquet(logs / log_name(run, sc, "test2"), index=False)
    (tmp_path / "theta.json").write_text(json.dumps({"frozen": True, "split": "validation", "theta": THETA}))
    (tmp_path / "theta_parity.json").write_text(json.dumps({"parity": True, "split": "validation",
                                                            "theta": PARITY}))
    noinv = {sc: {k: 0.8 for k in CLASSES} for sc in SCENARIOS}
    (tmp_path / "theta_noinv.json").write_text(json.dumps({"noinv": True, "split": "validation",
                                                           "theta": noinv}))
    return list(methods)


def test_analyze_test2_noinv_primary(tmp_path):
    methods = build_test2(tmp_path)
    summary, tests, crit = analyze.main(["--split", "test2", "--methods", *methods], res_dir=tmp_path, cfg={})
    assert set(summary.theta) == set(crit.theta) == {"frozen", "parity", "noinv"}
    assert set(summary[summary.primary].theta) == set(crit[crit.primary].theta) == {"noinv"}
    s = summary.set_index(["theta", "method", "scenario"])
    assert s.loc[("noinv", "ngsac_m", "Normal"), "q_U_mean"] == pytest.approx(0.5 / 0.8, abs=0.05)
    assert (tmp_path / "analysis_test2" / "summary.csv").exists()
    assert not (tmp_path / "analysis").exists()
    (tmp_path / "theta_noinv.json").unlink()                       # test2 needs the D17 file
    with pytest.raises(SystemExit):
        analyze.main(["--split", "test2", "--methods", *methods], res_dir=tmp_path, cfg={})


# ---------------------------------------------------------------- D18
def first_in(net):
    return net.net[0].in_features


def test_input_sizes_ngsac_16_ours_act_q_19(tiny_cfg):              # noqa: F811
    """Required check (D18): NG-SAC-M (and every other method) keeps 16 inputs; ours_act_q has 19
    (critics +1 for Phi, [9] Sec. 4.3)."""
    for m, kw in train.METHODS.items():
        a = NGSACM(tiny_cfg, **kw)
        n = 19 if m in QOBS_METHODS else 16
        assert (first_in(a.actor), first_in(a.mig), a.buffer.s.shape[1], a.buffer.s_mig.shape[1]) == (n,) * 4, m
        assert first_in(a.q1) == first_in(a.q2_t) == n + 1, m
    assert first_in(NGSACM(tiny_cfg).actor) == 16


def test_tracker_q_matches_reward_q():
    """Same q_k rule as the reward (ShapReward.q): window 200, parity theta, empty -> 1."""
    th = {sc: {k: 0.8 for k in CLASSES} for sc in SCENARIOS}
    tr = ShortfallTracker(th, window=3)
    tr.reset("Normal")
    assert tr.q().tolist() == [1.0, 1.0, 1.0]
    ref = ShapReward(1.0, 1.0, {}, th, window=3)
    for ok in (1, 0, 0, 1, 0):                                     # window keeps the last 3: 0, 1, 0
        tr.update({"class": "Urgent", "on_time": ok})
        ref.windows.setdefault(("Normal", "Urgent"), __import__("collections").deque(maxlen=3)).append(ok)
    assert tr.q()[2] == pytest.approx(ref.q("Normal", "Urgent")) == pytest.approx((1 / 3) / 0.8)
    assert tr.q()[:2].tolist() == [1.0, 1.0]
    tr.reset("Normal")                                             # new shift: empty again
    assert tr.q().tolist() == [1.0, 1.0, 1.0]
    assert tr.augment(np.zeros(16)).shape == (19,)


def test_ours_act_q_reward_equals_ours_act(act_cfg):               # noqa: F811
    a, q = make_addon("ours_act", act_cfg, 0.5), make_addon("ours_act_q", act_cfg, 0.5)
    assert a.kappa == q.kappa
    for r in (rec(action=2, load_s2=0.9), rec(cls="Alert", action=0), rec(on_time=True)):
        assert a(dict(r), "Normal") == pytest.approx(q(dict(r), "Normal"))


def test_policy_sees_q_before_message(act_cfg):                    # noqa: F811
    """Evaluation (D18): the q the agent saw for message t uses messages < t; window per shift."""
    th = act_selection()["theta"]
    agent = NGSACM(act_cfg, n_state=19)
    agent.greedy = True
    pol = QObsPolicy(agent, ShortfallTracker(th))
    env = HospitalEnv(act_cfg, mode="host")
    rows = run_shift(env, pol, 200, "Normal")
    df = pd.DataFrame(rows)
    first = df.groupby("class").head(1)
    assert (first[["obs_q_I", "obs_q_A", "obs_q_U"]] == 1.0).all().all()
    u = df[df["class"] == "Urgent"].reset_index(drop=True)
    for i in range(1, len(u)):
        share = u["on_time"].iloc[:i].astype(float).mean()
        assert u["obs_q_U"].iloc[i] == pytest.approx(min(share / 0.8, 1.0), abs=1e-6)
    rows2 = run_shift(env, pol, 200, "Normal")                      # same shift again: same q (reset)
    assert [r["obs_q_U"] for r in rows2] == df["obs_q_U"].tolist()


def test_ours_act_q_trains_and_evaluates(act_cfg, tmp_path):        # noqa: F811
    out, logdir = tmp_path / "run", tmp_path / "logs"
    train.main(["--method", "ours_act_q", "--beta", "0.5", "--episodes", "2", "--out", str(out)], cfg=act_cfg)
    meta = json.loads((out / "meta.json").read_text())
    assert meta["n_state"] == 19 and meta["method"] == "ours_act_q"
    ck = __import__("torch").load(out / "ckpt.pt", weights_only=False)
    assert ck["buffer"]["s"].shape[1] == ck["buffer"]["s2"].shape[1] == ck["buffer"]["s_mig"].shape[1] == 19
    assert ((ck["buffer"]["s"][:, 16:] >= 0) & (ck["buffer"]["s"][:, 16:] <= 1)).all()
    evaluate.main(["--run", str(out), "--runs", "1", "--split", "test2", "--logdir", str(logdir)], cfg=act_cfg)
    df = pd.read_parquet(logdir / log_name("ours_act_q_b0.5_seed0", "Normal", "test2"))
    assert {"obs_q_I", "obs_q_A", "obs_q_U"} <= set(df.columns)
    # other methods: 16 inputs, no obs_q columns
    out2 = tmp_path / "run2"
    train.main(["--method", "ours_act", "--beta", "0.5", "--episodes", "1", "--out", str(out2)], cfg=act_cfg)
    assert json.loads((out2 / "meta.json").read_text())["n_state"] == 16


# ---------------------------------------------------------------- bounds
@pytest.fixture
def ref_shift(tiny_cfg):                                            # noqa: F811
    """A stochastic untrained host-mode agent (actions and migrations sampled), T = 40."""
    c = copy.deepcopy(tiny_cfg)
    c["shift"]["T"] = 40
    agent = NGSACM(c, seed=3)
    rows = run_shift(HospitalEnv(c, mode="host"), agent, 200, "MassCasualty")
    return c, pd.DataFrame(rows)


def test_shift_model_replays_env_exactly(ref_shift):
    c, df = ref_shift
    sh = bounds.Shift(df, c)
    assert sh.check() == 0


def test_milp_at_least_rules_and_at_most_quick(ref_shift):
    c, df = ref_shift
    sh = bounds.Shift(df, c)
    urg = sh.cls == "Urgent"
    n_u = lambda a: int(sh.replay(a)[1][urg].sum())                 # noqa: E731
    acts, info = sh.milp(None, 30)
    assert acts is not None and info["U_ub"] >= n_u(acts)
    assert n_u(acts) >= max(n_u(sh.a_ref), n_u(sh.earliest_finish()))
    assert n_u(acts) <= round(sh.quick()["D_U"] * urg.sum())
    budget = 1.10 * df["energy"].sum()
    acts_e, _ = sh.milp(budget, 30)
    assert acts_e is not None and sh.replay(acts_e)[2].sum() <= budget + 1e-6
    assert n_u(acts_e) >= n_u(sh.a_ref)                             # the reference is feasible


def test_earliest_finish_rule_is_diagnostic(tiny_cfg):              # noqa: F811
    assert "earliest_finish" not in BASELINES                       # run_baselines unchanged
    env = HospitalEnv(tiny_cfg, mode="host")
    env.reset(seed=200, options={"scenario": "Normal"})
    a = EarliestFinish().act(None, env)
    m, h = env.msg, env.handler
    lat = [tiny_cfg["latency"]["l_loc"] * m["complexity_local"] / env.devices.cpu[h]] + \
          [env.servers.latency(j, m["complexity"], tiny_cfg["latency"]["l_off"]) for j in range(env.S)]
    assert a == int(np.argmin(lat))
    assert SPLITS["test2"] == TEST2_SEEDS
