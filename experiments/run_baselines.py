"""Run No Offloading and the priority rule on all 4 scenarios x 30 runs.

Also runs the calibration-only NG-SAC-M proxy (agents.rules.NGSACProxy) as a
check against [9]'s NG-SAC-M row (method "ngsac_proxy"; not a baseline).

Saves one Parquet log per (method, scenario) in results/logs/ and prints a
summary table (mean over the 30 runs).

Run:  python -m experiments.run_baselines            (all 30 runs)
      python -m experiments.run_baselines --runs 5   (quick check)
"""
import argparse

import pandas as pd

from agents import BASELINES, CALIBRATION
from env.config import RESULTS, load_config
from experiments.runner import EVAL_SEEDS, SCENARIOS, evaluate
from fairness import summarize

COLS = ["MDR", "MDR_urg", "D_I", "D_A", "D_U", "latency", "energy",
        "offload_pct", "dropped_pct", "inversions", "server_jain", "share_U", "share_A"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=len(EVAL_SEEDS))
    args = ap.parse_args()

    cfg = load_config()
    if not cfg["latency"]["calibrated"]:
        print("WARNING: latencies are not calibrated yet "
              "(run python -m experiments.calibrate_latency first).")
    seeds = EVAL_SEEDS[: args.runs]
    logdir = RESULTS / "logs"
    logdir.mkdir(parents=True, exist_ok=True)

    tables = []
    for name, cls in {**BASELINES, **CALIBRATION}.items():
        logs = evaluate(cls(), seeds=seeds, cfg=cfg)
        for sc, g in logs.groupby("scenario"):
            g.to_parquet(logdir / f"{name}_seed0_{sc}.parquet", index=False)
        per_run = summarize(logs)
        tables.append(per_run.groupby(["method", "scenario"])[COLS].mean())

    summary = pd.concat(tables).reindex(SCENARIOS, level="scenario")
    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", lambda x: f"{x:.3f}")
    print(summary)
    summary.to_csv(RESULTS / "baseline_summary.csv")
    print(f"\nLogs in {logdir}\nSummary in {RESULTS / 'baseline_summary.csv'}")


if __name__ == "__main__":
    main()
