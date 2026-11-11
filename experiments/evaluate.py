"""Evaluate a trained agent: 4 scenarios x 30 runs (seeds 42-71), greedy actions.

Run:  python -m experiments.evaluate --run results/runs/ngsac_m_seed0
      python -m experiments.evaluate --run results/runs/static_penalty_b0.1_seed0
      python -m experiments.evaluate --run results/runs/ngsac_m_seed0 --runs 5   (quick)
Saves logs to results/logs/<run name>_<scenario>.parquet (run name as in
experiments.train.run_name, e.g. static_penalty_b0.1_seed0) and prints the mean
metrics per scenario (also saved as <run>/eval_summary.csv). Methods with a beta
get a `beta` column in the logs.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from agents.ngsac_m import NGSACM
from env import load_config
from env.config import RESULTS
from experiments.runner import EVAL_SEEDS, SCENARIOS, evaluate
from experiments.run_baselines import COLS
from experiments.train import METHODS, run_name
from fairness import summarize


def main(argv=None, cfg=None):
    """argv/cfg can be passed by tests (tiny config); default = command line + configs/default.yaml."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--runs", type=int, default=len(EVAL_SEEDS))
    ap.add_argument("--model", default="model.pt", help="model.pt or ckpt.pt")
    ap.add_argument("--logdir", default=None, help="default: results/logs")
    args = ap.parse_args(argv)

    run = Path(args.run)
    meta = json.loads((run / "meta.json").read_text())
    beta = meta.get("beta")
    cfg = cfg or load_config()
    agent = NGSACM(cfg, seed=meta["seed"], device="cpu", **METHODS[meta["method"]])
    agent.load(run / args.model)
    agent.greedy = True                # the reward add-on is training-only; acting is plain NG-SAC-M
    agent.name = meta["method"]

    logs = evaluate(agent, seeds=EVAL_SEEDS[: args.runs], cfg=cfg, train_seed=meta["seed"])
    if beta is not None:
        logs["beta"] = beta
    logdir = Path(args.logdir) if args.logdir else RESULTS / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    tag = run_name(meta["method"], meta["seed"], beta)
    for sc, g in logs.groupby("scenario"):
        g.to_parquet(logdir / f"{tag}_{sc}.parquet", index=False)
    per_run = summarize(logs)
    cols = COLS + ["migrations"]
    per_run["migrations"] = logs.groupby(["scenario", "run"])["migrated"].sum().values
    summary = per_run.groupby("scenario")[cols].mean().reindex(SCENARIOS)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.float_format", lambda x: f"{x:.3f}")
    print(summary)
    summary.to_csv(run / "eval_summary.csv")
    return summary


if __name__ == "__main__":
    main()
