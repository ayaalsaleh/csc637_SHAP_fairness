"""Step 2h: patients.severity_scope (both / offload) and the scope comparison rule.
Run:  python -m pytest -q
"""
import copy
import json
import shutil

import numpy as np
import pytest
import yaml

import env.config as env_config
from agents import NoOffloading, PriorityRule
from env import HospitalEnv, load_config
from env.config import ROOT
from experiments import compare_scope, train
from experiments.runner import evaluate

CONFIGS = ROOT / "configs"


@pytest.fixture(scope="module")
def cfg():
    c = load_config()
    if c["scenario_mix"] is None:
        pytest.skip("run python -m experiments.calibrate_scenarios first")
    return c


def variant(cfg, a, scope):
    c = copy.deepcopy(cfg)
    c["patients"]["severity_a"], c["patients"]["severity_scope"] = a, scope
    return c


def test_scope_values_in_configs():
    """Default and sev_both keep scope both (existing results unchanged); sev uses offload."""
    load = lambda f: yaml.safe_load((CONFIGS / f).read_text())
    assert load("default.yaml")["patients"]["severity_scope"] == "both"
    assert load("sev_both.yaml")["patients"]["severity_scope"] == "both"
    assert load("sev.yaml")["patients"]["severity_scope"] == "offload"
    b, s = load("sev_both.yaml"), load("sev.yaml")
    assert (b.pop("setting"), s.pop("setting")) == ("sev_both", "sev")
    b["patients"].pop("severity_scope"), s["patients"].pop("severity_scope")
    s.pop("sgds")                       # D20 shield settings: main (sev) setting only
    s.pop("outage")                     # D21 stress-test outage: main (sev) setting only
    assert b == s


def test_missing_scope_defaults_to_both(cfg):
    c = copy.deepcopy(cfg)
    c["patients"].pop("severity_scope", None)
    env = HospitalEnv(c)
    env.reset(seed=0, options={"scenario": "Normal"})
    assert env.msg["complexity_local"] == env.msg["complexity"]


def test_bad_scope_raises(cfg):
    env = HospitalEnv(variant(cfg, 0.9, "server"))
    with pytest.raises(ValueError):
        env.reset(seed=0, options={"scenario": "Normal"})


def test_offload_scope_local_uses_base_complexity(cfg):
    """Same messages and observations in both scopes; local latency uses c0 = c / (1 + a HSS)
    only in scope offload; offloaded latency is the same (priority rule, same draws)."""
    a = 0.9
    both = evaluate(PriorityRule(), scenarios=("COVIDWave",), seeds=(3,), cfg=variant(cfg, a, "both"))
    off = evaluate(PriorityRule(), scenarios=("COVIDWave",), seeds=(3,), cfg=variant(cfg, a, "offload"))
    same = ["class", "hss", "complexity", "action", "host_id"] + [c for c in both if c.startswith("s_")]
    assert both[same].equals(off[same])
    np.testing.assert_allclose(both["complexity_local"], both["complexity"])
    np.testing.assert_allclose(off["complexity_local"], off["complexity"] / (1 + a * off["hss"]), rtol=1e-12)
    loc = (off["action"] == 0) & off["delivered"]
    rem = (off["action"] > 0) & off["delivered"]
    assert loc.any() and rem.any()
    np.testing.assert_allclose(off.loc[rem, "latency"], both.loc[rem, "latency"])
    ratio = (off.loc[loc, "latency"] / both.loc[loc, "latency"]).to_numpy()
    np.testing.assert_allclose(ratio, 1 / (1 + a * off.loc[loc, "hss"].to_numpy()), rtol=1e-9)


def test_offload_scope_no_offloading_ignores_a(cfg):
    """Scope offload: No Offloading's latencies do not depend on a (class-blind local processing)."""
    r = [evaluate(NoOffloading(), scenarios=("MassCasualty",), seeds=(1,), cfg=variant(cfg, a, "offload"))
         for a in (0.0, 2.0)]
    np.testing.assert_allclose(r[0]["latency"], r[1]["latency"])


@pytest.fixture
def fake_results(tmp_path, monkeypatch):
    shutil.copy(ROOT / "results" / "scenario_mix.json", tmp_path / "scenario_mix.json")
    monkeypatch.setattr(env_config, "RESULTS", tmp_path)
    return tmp_path


def test_calibration_scope_mismatch_refused(fake_results):
    (fake_results / "sev").mkdir()
    cal = fake_results / "sev" / "latency_calibration.json"
    cal.write_text(json.dumps({"l_loc": 1.1, "l_off": 0.3, "severity_a": 0.9}))   # no scope = both
    with pytest.raises(ValueError):
        load_config(CONFIGS / "sev.yaml")
    cal.write_text(json.dumps({"l_loc": 1.1, "l_off": 0.3, "severity_a": 0.9, "severity_scope": "offload"}))
    assert load_config(CONFIGS / "sev.yaml")["patients"]["severity_scope"] == "offload"


def test_meta_has_scope(cfg):
    assert train.run_info(variant(cfg, 0.9, "offload"), "cpu")["severity_scope"] == "offload"


def test_mare_rule():
    """MARE is 0 at [9]'s numbers and averages |ours - ref| / ref over the 7 numbers."""
    means = {}
    for pol, col, ref, _ in compare_scope.REFERENCE:
        means.setdefault(pol, {})[col] = ref
    assert compare_scope.mare(means)[1] == 0
    means["no_offloading"]["D_U"] = 0.338 * 1.7   # one number 70 % off
    rows, m = compare_scope.mare(means)
    assert len(rows) == 7 and m == pytest.approx(0.7 / 7)
