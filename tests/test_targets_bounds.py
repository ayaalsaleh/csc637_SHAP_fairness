"""No-inversion targets (experiments.theta --noinv) and the diagnostic bounds (experiments.bounds).
Run:  python -m pytest -q
"""
import copy
import json

import numpy as np
import pandas as pd
import pytest

from agents.ngsac_m import NGSACM
from agents.rules import BASELINES, EarliestFinish
from env import HospitalEnv
from env.config import CLASSES
from experiments import bounds
from experiments import theta as theta_mod
from experiments.runner import EVAL_SEEDS, SCENARIOS, SPLITS, TEST2_SEEDS, VAL_SEEDS, log_name, run_shift
from tests.test_shap_select import tiny_cfg  # noqa: F401  (fixture)


def fake(rates, energy=1.0, latency=0.5, n=10, seeds=EVAL_SEEDS):
    """One scenario log; per run, n messages per class with the on-time share of each class set exactly."""
    rows = []
    for r, es in enumerate(seeds):
        for k in CLASSES:
            for i in range(n):
                rows.append({"run": r, "eval_seed": es, "patient_id": i % 5, "class": k,
                             "host_type": ("smartphone", "tablet", "laptop")[i % 3], "action": 1,
                             "latency": latency, "energy": energy, "delivered": True,
                             "on_time": i < round(rates[k] * n)})
    return pd.DataFrame(rows)


def D(i, a, u):
    return {"Informative": i, "Alert": a, "Urgent": u}


# ---------------------------------------------------------------- no-inversion targets
def ngsac_val_logs(logs, d_i=(0.7, 0.8, 0.9)):
    logs.mkdir(parents=True, exist_ok=True)
    for s, i in zip((0, 1, 2), d_i):
        for sc in SCENARIOS:
            fake(D(i, .5, .3), seeds=VAL_SEEDS).to_parquet(
                logs / log_name(f"ngsac_m_seed{s}", sc, "validation"), index=False)


def test_noinv_is_ngsac_validation_informative_rate(tmp_path):
    """theta_k = NG-SAC-M's validation D_I (mean of the 3 seed means), the same for every class."""
    ngsac_val_logs(tmp_path / "logs")
    res = theta_mod.compute_noinv(tmp_path / "logs")
    for sc in SCENARIOS:
        assert all(res["theta"][sc][k] == pytest.approx(0.8) for k in CLASSES)
    assert res["noinv"]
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
    assert saved["noinv"] and not saved["frozen"]
    assert json.loads((tmp_path / "theta.json").read_text()) == {"keep": 1}
    assert json.loads((tmp_path / "theta_parity.json").read_text()) == {"keep": 2}
    with pytest.raises(SystemExit):                                  # no overwrite without --force
        theta_mod.main(["--noinv"], logdir=tmp_path / "logs", cfg={"setting": "sev"})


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
