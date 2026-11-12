"""Step 2f: model snapshots, --tag / --split naming, theta_k and beta selection.
Run:  python -m pytest -q

Training/evaluation tests use the tiny config of tests/test_agent.py (20-step shifts);
theta and beta tests use small fake logs with known D_k, energy and latency.
"""
import copy
import json

import numpy as np
import pandas as pd
import pytest
import torch

from env import load_config
from experiments import evaluate, run_baselines, select_beta, theta, train
from experiments.runner import SCENARIOS, VAL_SEEDS, log_name, summary_name
from fairness.metrics import CLASSES, ctfi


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


# ---------- naming ----------

def test_log_and_summary_names():
    assert log_name("ngsac_m_seed0", "Normal") == "ngsac_m_seed0_Normal.parquet"   # unchanged
    assert log_name("ngsac_m_seed0", "Normal", tag="ep150") == "ngsac_m_seed0_ep150_Normal.parquet"
    assert log_name("priority_rule_seed0", "Normal", "validation") == "priority_rule_seed0_Normal_val.parquet"
    assert summary_name("eval_summary") == "eval_summary.csv"
    assert summary_name("eval_summary", tag="ep150") == "eval_summary_ep150.csv"
    assert summary_name("eval_summary", "validation", "ep150") == "eval_summary_ep150_val.csv"
    assert VAL_SEEDS == tuple(range(100, 110))
    with pytest.raises(ValueError):
        log_name("x", "Normal", "test")


# ---------- snapshots, --tag, --split ----------

def test_snapshots_and_tagged_validation_eval(tiny_cfg, tmp_path):
    run, logdir = tmp_path / "run", tmp_path / "logs"
    train.main(["--episodes", "4", "--snapshot-every", "2", "--out", str(run)], cfg=tiny_cfg)
    assert sorted(p.name for p in run.glob("model*.pt")) == ["model.pt", "model_ep2.pt", "model_ep4.pt"]
    assert "buffer" not in torch.load(run / "model_ep2.pt", weights_only=False)

    evaluate.main(["--run", str(run), "--model", "model_ep2.pt", "--tag", "ep2", "--runs", "1",
                   "--logdir", str(logdir)], cfg=tiny_cfg)
    evaluate.main(["--run", str(run), "--split", "validation", "--runs", "2",
                   "--logdir", str(logdir)], cfg=tiny_cfg)
    names = sorted(p.name for p in logdir.glob("*.parquet"))
    assert names == sorted([f"ngsac_m_seed0_ep2_{sc}.parquet" for sc in SCENARIOS]
                           + [f"ngsac_m_seed0_{sc}_val.parquet" for sc in SCENARIOS])
    assert (run / "eval_summary_ep2.csv").exists() and (run / "eval_summary_val.csv").exists()
    assert not (run / "eval_summary.csv").exists()
    tagged = pd.read_parquet(logdir / "ngsac_m_seed0_ep2_Normal.parquet")
    assert (tagged["tag"] == "ep2").all() and set(tagged["eval_seed"]) == {42}
    val = pd.read_parquet(logdir / "ngsac_m_seed0_Normal_val.parquet")
    assert set(val["eval_seed"]) == {100, 101}


def test_snapshot_off(tiny_cfg, tmp_path):
    train.main(["--episodes", "2", "--snapshot-every", "0", "--out", str(tmp_path)], cfg=tiny_cfg)
    assert [p.name for p in tmp_path.glob("model*.pt")] == ["model.pt"]


def test_run_baselines_validation_split(tiny_cfg, tmp_path):
    run_baselines.main(["--split", "validation", "--runs", "1"], cfg=tiny_cfg,
                       logdir=tmp_path, outdir=tmp_path)
    df = pd.read_parquet(tmp_path / "priority_rule_seed0_Normal_val.parquet")
    assert set(df["eval_seed"]) == {100}
    assert (tmp_path / "baseline_summary_val.csv").exists()
    assert not list(tmp_path.glob("*_Normal.parquet"))     # nothing written under eval names


# ---------- fake logs ----------

def fake_log(rates, n=20, runs=2, energy=1.0, latency=0.5, method="m", seed=0, scenario="Normal"):
    """One scenario's log: per run, n messages per class, the first round(D_k * n) on time.
    `rates` = {class: D_k} or a list of such dicts, one per run. Columns as the env log."""
    rows = []
    for r in range(runs):
        d = rates[r] if isinstance(rates, list) else rates
        for k in CLASSES:
            for i in range(n):
                rows.append({"method": method, "seed": seed, "scenario": scenario, "run": r,
                             "class": k, "on_time": i < round(d[k] * n), "delivered": True,
                             "latency": latency, "energy": energy, "action": 1})
    return pd.DataFrame(rows)


def write(logdir, run, df_by_scenario, split="eval", tag=None):
    logdir.mkdir(parents=True, exist_ok=True)
    for sc in SCENARIOS:
        df_by_scenario(sc).to_parquet(logdir / log_name(run, sc, split, tag), index=False)


def D(i, a, u):
    return {"Informative": i, "Alert": a, "Urgent": u}


# ---------- theta ----------

def test_theta_max_per_class_and_scenario(tmp_path):
    logs = tmp_path / "logs"
    # ngsac_m seed 0: runs differ (Alert 0.5 / 1.0), so the mean of per-run D_k is 0.75
    write(logs, "ngsac_m_seed0", lambda sc: fake_log([D(.8, .5, .6), D(.8, 1., .6)]))
    write(logs, "ngsac_m_seed1", lambda sc: fake_log(D(.9, .9, .9)))     # excluded by _seed0
    write(logs, "priority_rule_seed0",
          lambda sc: fake_log(D(.4, .7, .95 if sc == "Normal" else .5)))
    # files that must not be picked up: a snapshot and the other split
    write(logs, "ngsac_m_seed0", lambda sc: fake_log(D(1, 1, 1)), tag="ep150")
    write(logs, "ngsac_m_seed0", lambda sc: fake_log(D(1, 1, 1)), split="validation")

    out = tmp_path / "theta.json"
    res = theta.main(["--methods", "ngsac_m_seed0", "priority_rule", "--out", str(out)], logdir=logs)
    saved = json.loads(out.read_text())
    assert saved["theta"] == res["theta"]
    t = saved["theta"]
    assert t["Normal"] == pytest.approx(D(.8, .75, .95))
    assert t["COVIDWave"] == pytest.approx(D(.8, .75, .6))
    assert saved["from_method"]["Normal"]["Urgent"] == "priority_rule"
    assert saved["from_method"]["Normal"]["Alert"] == "ngsac_m_seed0"
    assert saved["training_seeds"] == {"ngsac_m_seed0": [0], "priority_rule": [0]}

    # all seeds of a method; validation split
    both = theta.compute_theta(["ngsac_m"], "eval", logs)
    assert both["training_seeds"]["ngsac_m"] == [0, 1]
    assert both["theta"]["Normal"]["Urgent"] == pytest.approx((.6 * 2 + .9 * 2) / 4)
    val = theta.compute_theta(["ngsac_m_seed0"], "validation", logs)
    assert val["theta"]["Normal"] == pytest.approx(D(1, 1, 1))


def test_theta_missing_logs_stop(tmp_path):
    with pytest.raises(SystemExit):
        theta.compute_theta(["nothing_here"], "eval", tmp_path)
    fake_log(D(.5, .5, .5)).to_parquet(tmp_path / "x_seed0_Normal.parquet")   # 1 of 4 scenarios
    with pytest.raises(SystemExit):
        theta.compute_theta(["x"], "eval", tmp_path)


# ---------- beta selection ----------

THETA = {sc: D(.8, .8, .8) for sc in SCENARIOS}


def setup_beta_logs(logs, theta_file):
    theta_file.write_text(json.dumps({"theta": THETA, "methods": ["fake"]}))
    write(logs, "ngsac_m_seed0", lambda sc: fake_log(D(.8, .6, .6), energy=1.0, latency=0.5),
          split="validation")
    # 0.05: within margin, small gain; 0.1: within (energy +8 %), best feasible;
    # 0.2: highest CTFI but latency +20 % in MassCasualty only; 0.5: not run
    write(logs, "static_penalty_b0.05_seed0",
          lambda sc: fake_log(D(.8, .7, .7), energy=1.05, latency=0.5), split="validation")
    write(logs, "static_penalty_b0.1_seed0",
          lambda sc: fake_log(D(.8, .75, .8), energy=1.08, latency=0.52), split="validation")
    write(logs, "static_penalty_b0.2_seed0",
          lambda sc: fake_log(D(.8, .8, .8), energy=1.0,
                              latency=0.6 if sc == "MassCasualty" else 0.5), split="validation")


def test_select_beta_rule(tmp_path):
    logs, tf, out = tmp_path / "logs", tmp_path / "theta.json", tmp_path / "beta.json"
    setup_beta_logs(logs, tf)
    chosen, res = select_beta.main(["--method", "static_penalty", "--theta", str(tf),
                                    "--out", str(out)], logdir=logs)
    assert chosen == 0.1
    assert res[0.2]["feasible"] is False and res[0.2]["mean_CTFI"] == pytest.approx(1.0)
    assert res[0.05]["feasible"] and res[0.1]["feasible"]
    expect, _ = ctfi(D(.8, .75, .8), THETA["Normal"])
    assert res[0.1]["mean_CTFI"] == pytest.approx(expect)
    saved = json.loads(out.read_text())
    assert saved["chosen_beta"] == 0.1 and saved["missing"] == [0.5]
    assert set(saved["results"]) == {"0.05", "0.1", "0.2"}
    mc = [r for r in saved["results"]["0.2"]["scenarios"] if r["scenario"] == "MassCasualty"][0]
    assert mc["latency_ratio"] == pytest.approx(1.2) and not mc["within"]


def test_select_beta_ties_and_none():
    base = {sc: {"D_I": .8, "D_A": .6, "D_U": .6, "energy": 1., "latency": .5} for sc in SCENARIOS}
    same = {sc: {**base[sc], "D_A": .8, "D_U": .8} for sc in SCENARIOS}
    chosen, _ = select_beta.select({0.2: same, 0.05: same}, base, THETA)
    assert chosen == 0.05                                     # tie -> smaller beta
    costly = {sc: {**same[sc], "energy": 1.2} for sc in SCENARIOS}
    chosen, res = select_beta.select({0.1: costly}, base, THETA)
    assert chosen is None and not res[0.1]["feasible"]


def test_select_beta_needs_baseline(tmp_path):
    tf = tmp_path / "theta.json"
    tf.write_text(json.dumps({"theta": THETA}))
    with pytest.raises(SystemExit):
        select_beta.main(["--method", "static_penalty", "--theta", str(tf),
                          "--out", str(tmp_path / "b.json")], logdir=tmp_path)
