"""Step 2g: severity-dependent complexity (D10) and the two settings (base / sev).
Run:  python -m pytest -q
"""
import copy
import hashlib
import json
import shutil

import numpy as np
import pandas as pd
import pytest

import env.config as env_config
from agents import PriorityRule
from env import HospitalEnv, load_config
from env.config import ROOT, results_dir
from experiments import evaluate, run_baselines, train
from experiments.runner import SCENARIOS, run_shift

SEV = ROOT / "configs" / "sev.yaml"

# sha256 (first 16 hex) of every observation and message of three shifts, recorded with the
# env code BEFORE Step 2g (same script as fingerprint() below). a = 0 must reproduce them.
BASE_FINGERPRINTS = {("random", "Normal", 0): "f96d66ea77847e92",
                     ("random", "MassCasualty", 5): "96782ca2d9128152",
                     ("host", "COVIDWave", 3): "29d8ee2beb60ff02"}


@pytest.fixture(scope="module")
def cfg():
    c = load_config()
    if c["scenario_mix"] is None:
        pytest.skip("run python -m experiments.calibrate_scenarios first")
    return c


def with_a(cfg, a):
    c = copy.deepcopy(cfg)
    c["patients"]["severity_a"] = a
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


def test_base_config_is_a_zero(cfg):
    assert cfg["setting"] == "base" and cfg["patients"]["severity_a"] == 0.0
    assert results_dir(cfg) == env_config.RESULTS


@pytest.mark.parametrize("key", list(BASE_FINGERPRINTS))
def test_a_zero_reproduces_base_env(cfg, key):
    """Observations and messages with a = 0 are bit-identical to the env before Step 2g."""
    assert fingerprint(with_a(cfg, 0.0), *key) == BASE_FINGERPRINTS[key]


def test_complexity_follows_formula(cfg):
    """c_a = c_0 x (1 + a x HSS) message by message (same uniform draw), c_0 in [0.5, 1.5]."""
    a = 0.88
    r0 = run_shift(HospitalEnv(with_a(cfg, 0.0)), PriorityRule(), 11, "COVIDWave")
    ra = run_shift(HospitalEnv(with_a(cfg, a)), PriorityRule(), 11, "COVIDWave")
    c0 = np.array([r["complexity"] for r in r0])
    ca = np.array([r["complexity"] for r in ra])
    h = np.array([r["hss"] for r in ra])
    assert [r["patient_id"] for r in r0] == [r["patient_id"] for r in ra]
    assert np.allclose(h, [r["hss"] for r in r0])
    assert c0.min() >= 0.5 and c0.max() <= 1.5
    assert np.allclose(ca, c0 * (1 + a * h), rtol=0, atol=1e-12)
    # higher severity -> higher mean complexity
    k = np.array([r["class"] for r in ra])
    assert ca[k == "Urgent"].mean() > ca[k == "Informative"].mean()


@pytest.mark.parametrize("a", [0.88, 3.0])
def test_observations_stay_in_unit_range(cfg, a):
    c = with_a(cfg, a)
    env = HospitalEnv(c)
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


def test_sev_config_matches_default_except_setting_a_and_scope():
    import yaml
    d = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())
    s = yaml.safe_load(SEV.read_text())
    assert s["setting"] == "sev" and d["setting"] == "base"
    assert d["patients"].pop("severity_a") == 0.0 and s["patients"].pop("severity_a") > 0
    # Step 2h: sev also differs in severity_scope (offload; base keeps both)
    assert d["patients"].pop("severity_scope") == "both" and s["patients"].pop("severity_scope") == "offload"
    d.pop("setting"), s.pop("setting")
    s.pop("sgds")                       # D20 shield settings: main (sev) setting only
    s.pop("outage")                     # D21 stress-test outage: main (sev) setting only
    assert d == s


@pytest.fixture
def fake_results(tmp_path, monkeypatch):
    """Point RESULTS at an empty folder holding only scenario_mix.json (shared by settings)."""
    shutil.copy(ROOT / "results" / "scenario_mix.json", tmp_path / "scenario_mix.json")
    monkeypatch.setattr(env_config, "RESULTS", tmp_path)
    return tmp_path


def test_sev_calibration_read_from_sev_folder(fake_results):
    (fake_results / "sev").mkdir()
    (fake_results / "sev" / "latency_calibration.json").write_text(
        json.dumps({"l_loc": 1.1, "l_off": 0.3, "severity_a": 0.9,
                    "severity_scope": "offload"}))   # Step 2h: sev has scope offload
    (fake_results / "latency_calibration.json").write_text(json.dumps({"l_loc": 9.0, "l_off": 9.0}))
    s = load_config(SEV)
    assert results_dir(s) == fake_results / "sev"
    assert (s["latency"]["l_loc"], s["latency"]["l_off"], s["patients"]["severity_a"]) == (1.1, 0.3, 0.9)
    b = load_config()
    assert (b["latency"]["l_loc"], b["patients"]["severity_a"]) == (9.0, 0.0)


def tiny(c):
    c = copy.deepcopy(c)
    c["shift"]["T"] = 20
    c["ngsac"].update(warmup=8, batch=8, actor_hidden=[32, 32, 16], critic_hidden=[32, 32],
                      mig_hidden=[16, 8])
    return c


def test_sev_outputs_never_touch_base_paths(fake_results):
    """run_baselines, train and evaluate with the sev config write only under results/sev/."""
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

    # a sev model is refused under the base config (and vice versa via meta.json)
    with pytest.raises(SystemExit):
        evaluate.main(["--run", str(run), "--runs", "1"], cfg=tiny(load_config()))


def test_config_flag_selects_setting(fake_results):
    """--config on the command line (no cfg passed) picks the sev setting's folder."""
    run_baselines.main(["--runs", "1", "--config", str(SEV)])
    assert (fake_results / "sev" / "baseline_summary.csv").exists()
    assert not (fake_results / "baseline_summary.csv").exists()
    df = pd.read_parquet(fake_results / "sev" / "logs" / "priority_rule_seed0_Normal.parquet")
    assert len(df) == load_config(SEV)["shift"]["T"]


def test_calibrate_latency_refuses_sev(fake_results):
    from experiments import calibrate_latency
    with pytest.raises(SystemExit):
        calibrate_latency.main(["--config", str(SEV)])
