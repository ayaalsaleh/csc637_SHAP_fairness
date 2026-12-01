"""Severity-dependent complexity c = u (1 + a HSS), its scope (offload / both), config and calibration files.
Run:  python -m pytest -q
"""
import copy
import hashlib
import json
import shutil

import numpy as np
import pandas as pd
import pytest
import yaml

import env.config as env_config
from agents import NoOffloading, PriorityRule
from env import HospitalEnv, load_config
from env.config import ROOT, results_dir
from experiments import evaluate, run_baselines, train
from experiments.runner import SCENARIOS, run_shift
from experiments.runner import evaluate as run_eval

SEV = ROOT / "configs" / "sev.yaml"

# sha256 (first 16 hex) of every observation and message of three shifts with a = 0 (same script as
# fingerprint() below): regression check that the severity factor leaves the a = 0 environment unchanged.
A0_FINGERPRINTS = {("random", "Normal", 0): "f96d66ea77847e92",
                   ("random", "MassCasualty", 5): "96782ca2d9128152",
                   ("host", "COVIDWave", 3): "29d8ee2beb60ff02"}


@pytest.fixture(scope="module")
def cfg():
    c = load_config()
    if c["scenario_mix"] is None:
        pytest.skip("run python -m experiments.calibrate_scenarios first")
    return c


def variant(cfg, a, scope="both"):
    c = copy.deepcopy(cfg)
    c["patients"]["severity_a"], c["patients"]["severity_scope"] = a, scope
    return c


def fingerprint(cfg, mode, scenario, seed):
    env = HospitalEnv(cfg, mode=mode)
    obs, _ = env.reset(seed=seed, options={"scenario": scenario})
    h, done, pol, t = hashlib.sha256(), False, PriorityRule(), 0
    while not done:
        if mode == "host":
            obs = env.pre_step(t % 37 == 0)
        h.update(np.asarray(obs, np.float32).tobytes())
        m = env.msg
        h.update(repr((m["patient_id"], m["condition"], m["class_id"], round(m["hss"], 12),
                       round(m["complexity"], 12))).encode())
        a = pol.act(obs, env) if mode == "random" else t % 6
        obs, _, done, _, _ = env.step(a)
        t += 1
    return h.hexdigest()[:16]


def test_default_config_is_sev(cfg):
    assert cfg["setting"] == "sev" and cfg["patients"]["severity_scope"] == "offload"
    assert cfg["patients"]["severity_a"] > 0 and cfg["latency"]["calibrated"]
    assert results_dir(cfg) == env_config.RESULTS / "sev"
    assert yaml.safe_load(SEV.read_text())["patients"]["severity_scope"] == "offload"


@pytest.mark.parametrize("key", list(A0_FINGERPRINTS))
def test_a_zero_fingerprints(cfg, key):
    """Observations and messages with a = 0 are bit-identical to the recorded fingerprints."""
    assert fingerprint(variant(cfg, 0.0), *key) == A0_FINGERPRINTS[key]


def test_complexity_follows_formula(cfg):
    """c_a = c_0 x (1 + a x HSS) message by message (same uniform draw), c_0 in [0.5, 1.5]."""
    a = 0.88
    r0 = run_shift(HospitalEnv(variant(cfg, 0.0)), PriorityRule(), 11, "COVIDWave")
    ra = run_shift(HospitalEnv(variant(cfg, a)), PriorityRule(), 11, "COVIDWave")
    c0 = np.array([r["complexity"] for r in r0])
    ca = np.array([r["complexity"] for r in ra])
    h = np.array([r["hss"] for r in ra])
    assert [r["patient_id"] for r in r0] == [r["patient_id"] for r in ra]
    assert np.allclose(h, [r["hss"] for r in r0])
    assert c0.min() >= 0.5 and c0.max() <= 1.5
    assert np.allclose(ca, c0 * (1 + a * h), rtol=0, atol=1e-12)
    k = np.array([r["class"] for r in ra])
    assert ca[k == "Urgent"].mean() > ca[k == "Informative"].mean()


@pytest.mark.parametrize("a", [0.88, 3.0])
def test_observations_stay_in_unit_range(cfg, a):
    env = HospitalEnv(variant(cfg, a))
    assert env.complexity_feature(0.5) == pytest.approx(0.0)
    assert env.complexity_feature(1.5 * (1 + a)) == pytest.approx(1.0)   # largest c (HSS = 1)
    for sc in SCENARIOS:
        rows = run_shift(env, PriorityRule(), 3, sc)
        feat = np.array([r["s_msg_complexity"] for r in rows])
        raw = np.array([env.complexity_feature(r["complexity"]) for r in rows])
        assert raw.min() >= 0 and raw.max() <= 1            # in range before the env's clip
        assert np.allclose(feat, raw, atol=1e-6)
        obs = np.array([[r[k] for k in r if k.startswith("s_")] for r in rows])
        assert obs.min() >= 0 and obs.max() <= 1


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
    both = run_eval(PriorityRule(), scenarios=("COVIDWave",), seeds=(3,), cfg=variant(cfg, a, "both"))
    off = run_eval(PriorityRule(), scenarios=("COVIDWave",), seeds=(3,), cfg=variant(cfg, a, "offload"))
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
    r = [run_eval(NoOffloading(), scenarios=("MassCasualty",), seeds=(1,), cfg=variant(cfg, a, "offload"))
         for a in (0.0, 2.0)]
    np.testing.assert_allclose(r[0]["latency"], r[1]["latency"])


def test_meta_has_scope(cfg):
    assert train.run_info(variant(cfg, 0.9, "offload"), "cpu")["severity_scope"] == "offload"


@pytest.fixture
def fake_results(tmp_path, monkeypatch):
    """Point RESULTS at an empty folder holding only scenario_mix.json."""
    shutil.copy(ROOT / "results" / "scenario_mix.json", tmp_path / "scenario_mix.json")
    monkeypatch.setattr(env_config, "RESULTS", tmp_path)
    return tmp_path


def test_calibration_read_from_setting_folder(fake_results):
    (fake_results / "sev").mkdir()
    (fake_results / "sev" / "latency_calibration.json").write_text(
        json.dumps({"l_loc": 1.1, "l_off": 0.3, "severity_a": 0.9, "severity_scope": "offload"}))
    s = load_config(SEV)
    assert results_dir(s) == fake_results / "sev"
    assert (s["latency"]["l_loc"], s["latency"]["l_off"], s["patients"]["severity_a"]) == (1.1, 0.3, 0.9)


def test_calibration_scope_mismatch_refused(fake_results):
    (fake_results / "sev").mkdir()
    cal = fake_results / "sev" / "latency_calibration.json"
    cal.write_text(json.dumps({"l_loc": 1.1, "l_off": 0.3, "severity_a": 0.9}))   # no scope = both
    with pytest.raises(ValueError):
        load_config(SEV)
    cal.write_text(json.dumps({"l_loc": 1.1, "l_off": 0.3, "severity_a": 0.9, "severity_scope": "offload"}))
    assert load_config(SEV)["patients"]["severity_scope"] == "offload"


def tiny(c):
    c = copy.deepcopy(c)
    c["shift"]["T"] = 20
    c["ngsac"].update(warmup=8, batch=8, actor_hidden=[32, 32, 16], critic_hidden=[32, 32],
                      mig_hidden=[16, 8])
    return c


def test_outputs_go_to_the_setting_folder(fake_results):
    """run_baselines, train and evaluate write only under results/sev/."""
    (fake_results / "sev").mkdir()
    shutil.copy(ROOT / "results" / "sev" / "latency_calibration.json", fake_results / "sev")
    cfg = tiny(load_config(SEV))
    run_baselines.main(["--runs", "1"], cfg=cfg)
    run_baselines.main(["--runs", "1", "--split", "validation"], cfg=cfg)
    train.main(["--episodes", "1", "--snapshot-every", "0"], cfg=cfg)
    run = fake_results / "sev" / "runs" / "ngsac_m_seed0"
    meta = json.loads((run / "meta.json").read_text())
    assert meta["setting"] == "sev" and meta["severity_a"] == cfg["patients"]["severity_a"]
    evaluate.main(["--run", str(run), "--runs", "1"], cfg=cfg)
    written = {p.relative_to(fake_results).parts[0] for p in fake_results.rglob("*") if p.is_file()}
    assert written == {"sev", "scenario_mix.json"}
    assert len(list((fake_results / "sev" / "logs").glob("*.parquet"))) == 3 * 4 * 2 + 4
    assert (fake_results / "sev" / "baseline_summary.csv").exists()
    assert (fake_results / "sev" / "baseline_summary_val.csv").exists()
    assert (run / "eval_summary.csv").exists()
    # a model is refused under a config of another setting (meta.json "setting")
    other = tiny(load_config(SEV))
    other["setting"] = "other"
    with pytest.raises(SystemExit):
        evaluate.main(["--run", str(run), "--runs", "1"], cfg=other)


def test_config_flag(fake_results):
    """--config on the command line (no cfg passed) picks the setting's folder."""
    (fake_results / "sev").mkdir()
    shutil.copy(ROOT / "results" / "sev" / "latency_calibration.json", fake_results / "sev")
    run_baselines.main(["--runs", "1", "--config", str(SEV)])
    assert (fake_results / "sev" / "baseline_summary.csv").exists()
    df = pd.read_parquet(fake_results / "sev" / "logs" / "priority_rule_seed0_Normal.parquet")
    assert len(df) == load_config(SEV)["shift"]["T"]
