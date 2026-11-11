"""Reward add-on hook and static fairness penalty (Step 2c). Run:  python -m pytest -q

Same tiny config as tests/test_agent.py (20-step shifts, warm-up 8, batch 8,
small networks); these test the mechanics only.
"""
import copy
import json

import numpy as np
import pandas as pd
import pytest
import torch

from env import HospitalEnv, load_config
from experiments import evaluate, train
from reward import make_addon
from reward.static_penalty import StaticPenalty

W = {"Informative": 0.25, "Alert": 0.5, "Urgent": 1.0}    # plan section 13.2


@pytest.fixture(scope="module")
def tiny_cfg():
    c = load_config()
    if c["scenario_mix"] is None:
        pytest.skip("run python -m experiments.calibrate_scenarios first")
    c = copy.deepcopy(c)
    c["shift"]["T"] = 20
    c["ngsac"].update(warmup=8, batch=8, actor_hidden=[32, 32, 16], critic_hidden=[32, 32],
                      mig_hidden=[16, 8])
    return c


@pytest.fixture
def recorded(monkeypatch):
    """Patch train.HospitalEnv so every step record of a training run is kept, in order."""
    recs = []

    class RecordingEnv(HospitalEnv):
        def step(self, action):
            out = super().step(action)
            recs.append(out[4])
            return out

    monkeypatch.setattr(train, "HospitalEnv", RecordingEnv)
    return recs


def buffer_rewards(path):
    return torch.load(path / "ckpt.pt", weights_only=False)["buffer"]["r"]


def ngsac_shaped(rec, c):
    """[9] Eq. 9 with Psi = -Phi: r' = r + w (Phi - gamma Phi')."""
    return rec["reward"] + c["shaping_w"] * (rec["phi"] - c["gamma"] * rec["phi_next"])


def test_config_weights_and_grid():
    sp = load_config()["static_penalty"]
    assert sp["weights"] == W
    assert sp["beta_grid"] == [0.05, 0.1, 0.2, 0.5]


def test_no_addon_reward_is_ngsac_shaped_reward(tiny_cfg, tmp_path, recorded):
    """ngsac_m has no add-on; the stored reward is exactly the NG-SAC-M shaped reward."""
    assert make_addon("ngsac_m", tiny_cfg) is None
    train.main(["--episodes", "1", "--out", str(tmp_path)], cfg=tiny_cfg)
    expect = np.array([ngsac_shaped(x, tiny_cfg["ngsac"]) for x in recorded], np.float32)
    r = buffer_rewards(tmp_path)
    assert len(r) == len(recorded) == tiny_cfg["shift"]["T"]
    assert np.array_equal(r, expect)
    log = pd.read_csv(tmp_path / "train_log.csv")
    assert "addon" not in log.columns
    assert json.loads((tmp_path / "meta.json").read_text())["beta"] is None


@pytest.mark.parametrize("cls", list(W))
def test_static_penalty_values(cls):
    sp = StaticPenalty(0.2, W)
    late_delivered = {"class": cls, "on_time": False, "delivered": True}
    not_delivered = {"class": cls, "on_time": False, "delivered": False}
    on_time = {"class": cls, "on_time": True, "delivered": True}
    assert sp(late_delivered, "Normal") == pytest.approx(-0.2 * W[cls])
    assert sp(not_delivered, "MassCasualty") == pytest.approx(-0.2 * W[cls])
    assert sp(on_time, "Normal") == 0.0


def test_static_penalty_beta_from_config_or_flag(tiny_cfg):
    assert make_addon("static_penalty", tiny_cfg).beta == tiny_cfg["static_penalty"]["beta"]
    assert make_addon("static_penalty", tiny_cfg, 0.5).beta == 0.5


def test_static_penalty_in_training_reward(tiny_cfg, tmp_path, recorded):
    """Stored reward = NG-SAC-M shaped reward - beta_s w_k on late messages, unchanged on on-time ones."""
    beta = 0.5
    train.main(["--method", "static_penalty", "--beta", str(beta), "--episodes", "1",
                "--out", str(tmp_path)], cfg=tiny_cfg)
    c = tiny_cfg["ngsac"]
    pen = np.array([0.0 if x["on_time"] else -beta * W[x["class"]] for x in recorded])
    expect = np.array([ngsac_shaped(x, c) for x in recorded]) + pen
    assert np.array_equal(buffer_rewards(tmp_path), expect.astype(np.float32))
    assert (pen < 0).any()                        # the tiny run has late messages
    log = pd.read_csv(tmp_path / "train_log.csv")
    assert log["addon"].iloc[0] == pytest.approx(pen.sum())
    assert json.loads((tmp_path / "meta.json").read_text())["beta"] == beta


def test_beta_rejected_for_ngsac_m(tiny_cfg, tmp_path):
    with pytest.raises(SystemExit):
        train.main(["--beta", "0.1", "--episodes", "1", "--out", str(tmp_path)], cfg=tiny_cfg)


def test_run_name():
    assert train.run_name("ngsac_m", 0) == "ngsac_m_seed0"
    assert train.run_name("static_penalty", 2, 0.05) == "static_penalty_b0.05_seed2"
    assert train.run_name("static_penalty", 1, 0.1) == "static_penalty_b0.1_seed1"


def test_static_penalty_trains_and_evaluates(tiny_cfg, tmp_path):
    """2-episode tiny run of static_penalty, then a 1-run evaluation over the 4 scenarios."""
    run, logdir = tmp_path / "run", tmp_path / "logs"
    train.main(["--method", "static_penalty", "--beta", "0.2", "--episodes", "2",
                "--out", str(run)], cfg=tiny_cfg)
    log = pd.read_csv(run / "train_log.csv")
    assert list(log["episode"]) == [0, 1] and log["addon"].le(0).all()
    assert (run / "model.pt").exists()
    summary = evaluate.main(["--run", str(run), "--runs", "1", "--logdir", str(logdir)], cfg=tiny_cfg)
    assert len(summary) == 4 and (run / "eval_summary.csv").exists()
    files = sorted(p.name for p in logdir.glob("*.parquet"))
    assert files == sorted(f"static_penalty_b0.2_seed0_{s}.parquet"
                           for s in ("Normal", "FluOutbreak", "COVIDWave", "MassCasualty"))
    df = pd.read_parquet(logdir / files[0])
    assert (df["method"] == "static_penalty").all() and (df["beta"] == 0.2).all()
