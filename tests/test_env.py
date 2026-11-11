"""Sanity checks. Run:  python -m pytest -q"""
import numpy as np
import pytest

from agents import BASELINES, CALIBRATION, NGSACProxy, NoOffloading, PriorityRule
from env import FEATURES, HospitalEnv, load_config
from env.patients import classify, hss
from experiments.runner import run_shift
from fairness import ctfi, jain


@pytest.fixture(scope="module")
def cfg():
    c = load_config()
    if c["scenario_mix"] is None:
        pytest.skip("run python -m experiments.calibrate_scenarios first")
    return c


def test_hss_and_classes():
    assert hss(75, 98, 120) == pytest.approx(0.0)
    assert hss(200, 70, 250) == pytest.approx(1.0)          # every term capped at 1
    assert list(classify(np.array([0.1, 0.5, 0.9]))) == [0, 1, 2]


def test_ctfi_example_from_paper():
    # paper Sec. IV-A: q = (1, 1, 0.52) -> J = 0.93, CTFI = 0.48
    q = np.array([1, 1, 0.52])
    assert jain(q) == pytest.approx(0.93, abs=0.005)
    d = {"Informative": 1.0, "Alert": 1.0, "Urgent": 0.52}
    th = {"Informative": 1.0, "Alert": 1.0, "Urgent": 1.0}
    assert ctfi(d, th)[0] == pytest.approx(0.48, abs=0.005)


def test_observation_shape_and_range(cfg):
    env = HospitalEnv(cfg, mode="random")
    obs, _ = env.reset(seed=0, options={"scenario": "Normal"})
    assert obs.shape == (16,) and len(FEATURES) == 16
    assert obs.min() >= 0 and obs.max() <= 1


def test_shift_length_and_log_fields(cfg):
    env = HospitalEnv(cfg, mode="random")
    rows = run_shift(env, PriorityRule(), seed=1, scenario="COVIDWave")
    assert len(rows) == cfg["shift"]["T"]
    for key in ("class", "action", "latency", "energy", "delivered", "on_time", "failure_reason"):
        assert key in rows[0]


def test_same_seed_same_result(cfg):
    env = HospitalEnv(cfg, mode="random")
    a = run_shift(env, NoOffloading(), seed=7, scenario="Normal")
    b = run_shift(env, NoOffloading(), seed=7, scenario="Normal")
    assert [r["on_time"] for r in a] == [r["on_time"] for r in b]


def test_host_mode_migrates(cfg):
    env = HospitalEnv(cfg, mode="host")
    obs, _ = env.reset(seed=3, options={"scenario": "Normal"})
    migrations, done = 0, False
    while not done:
        env.pre_step(migrate=False)
        obs, r, done, _, rec = env.step(1)
        migrations += rec["migrated"]
    assert migrations > 0   # the host gets weak during the shift and must migrate


def test_ngsac_proxy_offload_share_and_reproducible(cfg):
    """Step 2e: the calibration proxy offloads ~88.7 % ([9] Table 6), spreads over
    all servers, gives identical logs for a fresh instance, and is not a baseline."""
    env = HospitalEnv(cfg, mode="random")
    a1 = [r["action"] for r in run_shift(env, NGSACProxy(), 3, "Normal")]
    a2 = [r["action"] for r in run_shift(env, NGSACProxy(), 3, "Normal")]
    assert a1 == a2
    a = np.array(a1)
    assert abs((a > 0).mean() - 0.887) < 0.02
    assert set(a[a > 0]) == set(range(1, env.S + 1))
    assert "ngsac_proxy" in CALIBRATION and "ngsac_proxy" not in BASELINES


def test_proxy_leaves_env_stream_unchanged(cfg):
    """The proxy uses its own RNG, so messages match those seen by other policies."""
    env = HospitalEnv(cfg, mode="random")
    p = [(r["patient_id"], r["complexity"]) for r in run_shift(env, NGSACProxy(), 4, "Normal")]
    n = [(r["patient_id"], r["complexity"]) for r in run_shift(env, NoOffloading(), 4, "Normal")]
    assert p == n
