"""NG-SAC-M sanity checks (Step 2a). Run:  python -m pytest -q

A tiny config (20-step shifts, warm-up 8, batch 8, 32 hidden units) keeps
these fast; it only tests the mechanics, not learning.
"""
import copy
import json
import math

import numpy as np
import pandas as pd
import pytest
import torch

from agents.ngsac_m import NGSACM
from env import HospitalEnv, load_config
from experiments import train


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


def filled_agent(cfg, seed=0, n=40):
    """Agent whose buffer holds n transitions from random actions."""
    agent = NGSACM(cfg, seed=seed)
    env = HospitalEnv(cfg, mode="host")
    rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed, options={"scenario": "Normal"})
    for _ in range(n):
        obs_mig = obs
        obs = env.pre_step(False)
        a = int(rng.integers(6))
        obs2, r, done, _, rec = env.step(a)
        agent.buffer.push(obs, a, r, obs2, float(done), rec["phi"], rec["phi_next"], obs_mig, 0.0)
        obs = obs2
        if done:
            obs, _ = env.reset(seed=seed + 1, options={"scenario": "Normal"})
    return agent, env


def test_update_step_finite_losses(tiny_cfg):
    agent, _ = filled_agent(tiny_cfg)
    before = [p.clone() for p in agent.actor.parameters()]
    out = agent.update()
    assert set(out) >= {"critic_loss", "actor_loss", "mig_loss", "q_mean", "entropy"}
    assert all(math.isfinite(v) for v in out.values())
    assert agent.updates == 1
    assert any(not torch.equal(b, p) for b, p in zip(before, agent.actor.parameters()))


def test_save_load_same_greedy_actions(tiny_cfg, tmp_path):
    agent, env = filled_agent(tiny_cfg)
    for _ in range(3):
        agent.update()
    agent.save(tmp_path / "m.pt", with_buffer=False)
    other = NGSACM(tiny_cfg, seed=123)            # different init, then overwritten
    other.load(tmp_path / "m.pt")
    agent.greedy = other.greedy = True
    obs = np.random.default_rng(7).uniform(0, 1, size=(50, 16)).astype(np.float32)
    assert [agent.act(o) for o in obs] == [other.act(o) for o in obs]
    assert [agent.migrate(o) for o in obs] == [other.migrate(o) for o in obs]


def test_migration_net_returns_bool(tiny_cfg):
    agent = NGSACM(tiny_cfg, seed=0)
    obs = np.full(16, 0.5, np.float32)
    assert isinstance(agent.migrate(obs), bool)
    agent.use_migration = False
    assert agent.migrate(obs) is False


def test_network_sizes_from_config():
    """D6: actor 16-256-256-128-6, migration net 16-64-32-2 ([9] Sec. 4.4); critics 17-256-256-6."""
    agent = NGSACM(load_config(), seed=0)
    widths = lambda net: [m.out_features for m in net.net if isinstance(m, torch.nn.Linear)]
    assert widths(agent.actor) == [256, 256, 128, 6]
    assert widths(agent.mig) == [64, 32, 2]
    assert widths(agent.q1) == [256, 256, 6] and agent.q1.net[0].in_features == 17


def test_migration_sampled_in_training_argmax_when_greedy(tiny_cfg):
    """[9] Algorithm 1 line 7: m ~ M(s) during training; argmax at evaluation (J2)."""
    agent = NGSACM(tiny_cfg, seed=0)
    obs = np.full(16, 0.5, np.float32)
    with torch.no_grad():                         # make M(s) = (0.5, 0.5)
        last = agent.mig.net[-1]
        last.weight.zero_()
        last.bias.zero_()
    assert len({agent.migrate(obs) for _ in range(100)}) == 2
    agent.greedy = True
    assert len({agent.migrate(obs) for _ in range(20)}) == 1


def test_train_log_columns_with_warmup_only_first_episode(tiny_cfg, tmp_path):
    """Episode 0 has no updates (warm-up > T); the CSV must still parse with loss columns."""
    cfg = copy.deepcopy(tiny_cfg)
    cfg["ngsac"]["warmup"] = cfg["shift"]["T"] + 5
    train.main(["--episodes", "2", "--out", str(tmp_path)], cfg=cfg)
    log = pd.read_csv(tmp_path / "train_log.csv")
    assert len(log) == 2 and set(train.LOSS_KEYS) <= set(log.columns)
    assert log.loc[0, list(train.LOSS_KEYS)].isna().all()
    assert log.loc[1, list(train.LOSS_KEYS)].notna().all()


def test_buffer_stores_pre_migration_obs_and_label(tiny_cfg, tmp_path):
    """J3: s_mig is the obs M decided on; its label follows [9] Eq. 12 from s_mig."""
    train.main(["--episodes", "1", "--out", str(tmp_path)], cfg=tiny_cfg)
    ck = torch.load(tmp_path / "ckpt.pt", weights_only=False)["buffer"]
    c = tiny_cfg["ngsac"]
    expect = (ck["s_mig"][:, 0] * 100 < c["mig_battery_below"]) | (
        ck["s_mig"][:, 2] * 100 < c["mig_conn_below"])
    assert np.array_equal(ck["mig_label"], expect.astype(np.float32))
    assert np.array_equal(ck["s_mig"][1:], ck["s2"][:-1])    # pre-migration obs = previous next-obs


def test_resume_continues_from_right_episode(tiny_cfg, tmp_path):
    """1 episode + --resume to 2 == 2 episodes in one go; no duplicate log rows."""
    full, part = tmp_path / "full", tmp_path / "part"
    train.main(["--episodes", "2", "--out", str(full)], cfg=tiny_cfg)

    train.main(["--episodes", "1", "--ckpt-every", "1", "--out", str(part)], cfg=tiny_cfg)
    assert json.loads((part / "meta.json").read_text())["episodes_done"] == 1
    # simulate a crash after episode 1 had logged but before it was checkpointed
    log = pd.read_csv(part / "train_log.csv")
    pd.concat([log, log.assign(episode=1)]).to_csv(part / "train_log.csv", index=False)

    train.main(["--episodes", "2", "--out", str(part), "--resume"], cfg=tiny_cfg)
    meta = json.loads((part / "meta.json").read_text())
    assert meta["episodes_done"] == 2
    assert meta["total_steps"] == 2 * tiny_cfg["shift"]["T"]

    a = pd.read_csv(full / "train_log.csv").drop(columns="seconds")
    b = pd.read_csv(part / "train_log.csv").drop(columns="seconds")
    assert list(b["episode"]) == [0, 1]
    assert list(b["scenario"]) == ["Normal", "FluOutbreak"]
    pd.testing.assert_frame_equal(a, b)            # resumed run == uninterrupted run


# ------------------------------------------------------------ Step 2d: GPU / Kaggle
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA GPU on this machine")


@needs_cuda
def test_model_saved_on_cuda_loads_on_cpu(tiny_cfg, tmp_path):
    """Train on the GPU, then load model.pt and ckpt.pt on the CPU (as after a Kaggle run):
    same greedy actions and migration decisions, buffer restored, --resume on CPU works."""
    train.main(["--episodes", "1", "--device", "cuda", "--out", str(tmp_path)], cfg=tiny_cfg)
    gpu = NGSACM(tiny_cfg, seed=0, device="cuda")
    gpu.load(tmp_path / "model.pt")                       # cuda -> cuda (RNG states restored)
    cpu = NGSACM(tiny_cfg, seed=5, device="cpu")
    cpu.load(tmp_path / "model.pt")                       # cuda -> cpu via map_location
    assert all(p.device.type == "cpu" for p in cpu.actor.parameters())
    gpu.greedy = cpu.greedy = True
    obs = np.random.default_rng(3).uniform(0, 1, size=(50, 16)).astype(np.float32)
    assert [gpu.act(o) for o in obs] == [cpu.act(o) for o in obs]
    assert [gpu.migrate(o) for o in obs] == [cpu.migrate(o) for o in obs]

    ck = NGSACM(tiny_cfg, seed=5, device="cpu")
    ck.load(tmp_path / "ckpt.pt")
    assert ck.buffer.n == tiny_cfg["shift"]["T"]
    assert math.isfinite(ck.update()["critic_loss"])      # optimizer state moved to CPU too
    train.main(["--episodes", "2", "--device", "cpu", "--out", str(tmp_path), "--resume"], cfg=tiny_cfg)
    assert json.loads((tmp_path / "meta.json").read_text())["episodes_done"] == 2


@pytest.mark.skipif(torch.cuda.is_available(), reason="checks the no-GPU message")
def test_device_cuda_without_gpu_stops_clearly():
    with pytest.raises(SystemExit, match="no GPU"):
        train.pick_device("cuda")
    assert train.pick_device("auto") == "cpu"


def test_max_hours_stops_with_checkpoint_then_resumes(tiny_cfg, tmp_path):
    """--max-hours 0 stops after the first episode with a checkpoint and no model.pt;
    --resume then finishes, and the log equals an uninterrupted run (Kaggle 12 h limit)."""
    full, part = tmp_path / "full", tmp_path / "part"
    train.main(["--episodes", "3", "--out", str(full)], cfg=tiny_cfg)
    train.main(["--episodes", "3", "--out", str(part), "--max-hours", "0"], cfg=tiny_cfg)
    assert json.loads((part / "meta.json").read_text())["episodes_done"] == 1
    assert (part / "ckpt.pt").exists() and not (part / "model.pt").exists()
    train.main(["--episodes", "3", "--out", str(part), "--resume"], cfg=tiny_cfg)
    assert (part / "model.pt").exists()
    a = pd.read_csv(full / "train_log.csv").drop(columns="seconds")
    b = pd.read_csv(part / "train_log.csv").drop(columns="seconds")
    pd.testing.assert_frame_equal(a, b)


def test_meta_has_run_info(tiny_cfg, tmp_path):
    """meta.json records git commit, loaded l_loc / l_off, machine name and device (ours)."""
    train.main(["--episodes", "1", "--device", "cpu", "--out", str(tmp_path)], cfg=tiny_cfg)
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert isinstance(meta["git_commit"], str) and meta["git_commit"]
    assert meta["l_loc"] == tiny_cfg["latency"]["l_loc"]
    assert meta["l_off"] == tiny_cfg["latency"]["l_off"]
    assert isinstance(meta["machine"], str) and meta["machine"]
    assert meta["device"] == "cpu"


def test_git_commit_unknown_when_git_fails(monkeypatch):
    """No git (or not a repository) -> "unknown", never a crash."""
    def boom(*a, **k):
        raise FileNotFoundError("git")
    monkeypatch.setattr(train.subprocess, "run", boom)
    assert train.git_commit() == "unknown"
