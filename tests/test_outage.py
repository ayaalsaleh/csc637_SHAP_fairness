"""Tests for the D21 ServerOutage stress test (env/hospital_env.py outage option, experiments/outage.py).

Main check: with the option off (any scenario not named "<base>+Outage") the env is unchanged, i.e. an existing
evaluation reproduces the saved Parquet logs exactly.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from agents.rules import PriorityRule
from env import HospitalEnv, load_config
from env.hospital_env import split_scenario
from experiments.outage import BaseScenario
from experiments.runner import SPLITS, evaluate, run_shift

ROOT = Path(__file__).resolve().parents[1]
SEV_CFG = ROOT / "configs" / "sev.yaml"
LOGS = ROOT / "results" / "sev" / "logs"


@pytest.fixture(scope="module")
def cfg():
    return load_config(SEV_CFG)


def _frames_equal(new, old):
    """Every column of the saved log, in the saved order, equal (NaN == NaN, lists element-wise)."""
    new = new[old.columns].reset_index(drop=True)
    old = old.reset_index(drop=True)
    for c in old.columns:
        a, b = new[c], old[c]
        if a.dtype == object and len(a) and isinstance(a.iloc[0], (list, np.ndarray)):
            assert all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(a, b)), c
        else:
            pd.testing.assert_series_equal(a, b, check_names=False, check_dtype=False, obj=c)


@pytest.mark.parametrize("scenario", ["Normal", "MassCasualty"])
def test_option_off_reproduces_saved_logs(cfg, scenario):
    """D21 opt-in: the priority rule on the first 2 validation shifts gives exactly the saved validation logs
    (results/sev/logs/priority_rule_seed0_<scenario>_val.parquet), with the outage: section in the config."""
    f = LOGS / f"priority_rule_seed0_{scenario}_val.parquet"
    if not f.exists():
        pytest.skip(f"needs {f.name}")
    assert cfg.get("outage")                                  # the section is present but not used
    old = pd.read_parquet(f)
    old = old[old["run"] < 2]
    new = evaluate(PriorityRule(), scenarios=(scenario,), seeds=SPLITS["validation"][:2], cfg=cfg, train_seed=0)
    _frames_equal(new, old)


def test_option_off_same_as_no_outage_section(cfg):
    """A config without outage: and one with it give identical records for a plain scenario (host mode)."""
    plain = {k: v for k, v in cfg.items() if k != "outage"}

    class Fixed:                                      # deterministic host-mode policy cycling over all actions
        mode, name = "host", "fixed"

        def migrate(self, obs):
            return False

        def act(self, obs, env):
            return env.t % 6

    a = run_shift(HospitalEnv(cfg, mode="host"), Fixed(), 200, "Normal")
    b = run_shift(HospitalEnv(plain, mode="host"), Fixed(), 200, "Normal")
    assert pd.DataFrame(a).equals(pd.DataFrame(b))


def test_outage_behaviour(cfg):
    """Server 1 down for steps 167-333: observed load_s1 = 1.0, sends there are undelivered (reason outage, no
    load added); outside the window it works; arrivals equal the base scenario's (same seed, same actions)."""
    o = cfg["outage"]
    assert (o["server"], o["start"], o["end"]) == (1, 167, 333)

    class ToServer1:
        mode, name = "random", "to_s1"

        def act(self, obs, env):
            return 1

    env = HospitalEnv(cfg, mode="random")
    out = pd.DataFrame(run_shift(env, ToServer1(), 200, "Normal+Outage"))
    base = pd.DataFrame(run_shift(HospitalEnv(cfg, mode="random"), ToServer1(), 200, "Normal"))
    win = out["step"].between(o["start"], o["end"])
    assert (out.loc[win, "s_load_s1"] == 1.0).all()
    assert (out.loc[win, "failure_reason"] == "outage").all() and not out.loc[win, "delivered"].any()
    assert out.loc[win, "latency"].isna().all() and (out.loc[win, "energy"] > 0).all()
    assert not (out.loc[~win, "failure_reason"] == "outage").any()
    # no load is added while down: the true load (logged before each step) decays to 0 within the window
    assert np.asarray(out.loc[out["step"] == o["end"], "server_load"].iloc[0])[0] == 0
    # same arrivals (patients, classes, complexity) as the base scenario: the outage draws no random numbers
    for c in ("patient_id", "class", "hss", "complexity", "host_id"):
        assert out[c].equals(base[c]), c
    # before the outage the two shifts are identical in every column
    pre = out["step"] < o["start"]
    assert out[pre].drop(columns=["server_load"]).equals(base[pre].drop(columns=["server_load"]))


def test_outage_priority_rule_sees_observed_ratio(cfg):
    """least_loaded counts the down server with its observed ratio 1.0 (the rule sees what the agents see)."""
    env = HospitalEnv(cfg, mode="random")
    env.reset(seed=200, options={"scenario": "MassCasualty+Outage"})
    env.t = cfg["outage"]["start"]
    env._update_outage()
    assert env.servers.down == 0 and env.servers.ratios()[0] == 1.0
    assert env.servers.least_loaded() != 0                    # all servers empty: server 1 is not the least loaded
    env.t = cfg["outage"]["end"] + 1
    env._update_outage()
    assert env.servers.down is None


def test_scenario_names(cfg):
    assert split_scenario("Normal+Outage") == ("Normal", True)
    assert split_scenario("MassCasualty") == ("MassCasualty", False)
    plain = {k: v for k, v in cfg.items() if k != "outage"}
    with pytest.raises(ValueError):
        HospitalEnv(plain).reset(seed=0, options={"scenario": "Normal+Outage"})


def test_base_scenario_wrapper():
    """BaseScenario passes the base name to start_shift and forwards everything else."""
    class P:
        mode, name = "host", "p"

        def start_shift(self, sc):
            self.sc = sc

    p = P()
    w = BaseScenario(p)
    w.start_shift("MassCasualty+Outage")
    assert p.sc == "MassCasualty" and w.name == "p" and w.mode == "host"
    assert not hasattr(w, "observe")                          # runner hooks only when the policy has them
