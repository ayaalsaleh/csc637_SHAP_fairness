"""Run No Offloading and the priority rule on all 4 scenarios x 30 runs.

Also runs the calibration-only NG-SAC-M proxy (agents.rules.NGSACProxy) as a
check against [9]'s NG-SAC-M row (method "ngsac_proxy"; not a baseline).

Saves one Parquet log per (method, scenario) in results/logs/ and prints a
summary table (mean over the 30 runs).

Run:  python -m experiments.run_baselines            (all 30 runs)
      python -m experiments.run_baselines --runs 5   (quick check)
      python -m experiments.run_baselines --split validation   (seeds 100-109; files get _val)
--split validation (ours, Step 2f) gives the validation logs needed for beta selection
(plan section 13) and writes results/baseline_summary_val.csv.
--config configs/sev.yaml (Step 2g, D10) writes everything to results/sev/ instead.
"""
import argparse
from pathlib import Path

import pandas as pd

from agents import BASELINES, CALIBRATION
from env.config import load_config, results_dir
from experiments.runner import SCENARIOS, SPLITS, evaluate, log_name, summary_name
from fairness import summarize

COLS = ["MDR", "MDR_urg", "D_I", "D_A", "D_U", "latency", "energy",
        "offload_pct", "dropped_pct", "inversions", "server_jain", "share_U", "share_A"]


def main(argv=None, cfg=None, logdir=None, outdir=None):
    """argv/cfg/logdir/outdir can be passed by tests; default = command line, config, results/."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=None, help="default: all seeds of the split")
    ap.add_argument("--split", default="eval", choices=list(SPLITS),
                    help="eval = seeds 42-71; validation = seeds 100-109")
    ap.add_argument("--config", default=None,
                    help="config file, e.g. configs/sev.yaml (default configs/default.yaml = base setting; "
                         "outputs go to that setting's results folder; ours, Step 2g)")
    args = ap.parse_args(argv)

    cfg = cfg or load_config(args.config)
    if not cfg["latency"]["calibrated"]:
        print("WARNING: latencies are not calibrated yet "
              "(run the calibration of this setting first: calibrate_latency / calibrate_severity).")
    seeds = SPLITS[args.split][: args.runs]
    logdir = Path(logdir) if logdir else results_dir(cfg) / "logs"
    logdir.mkdir(parents=True, exist_ok=True)

    tables = []
    for name, cls in {**BASELINES, **CALIBRATION}.items():
        logs = evaluate(cls(), seeds=seeds, cfg=cfg)
        for sc, g in logs.groupby("scenario"):
            g.to_parquet(logdir / log_name(f"{name}_seed0", sc, args.split), index=False)
        per_run = summarize(logs)
        tables.append(per_run.groupby(["method", "scenario"])[COLS].mean())

    summary = pd.concat(tables).reindex(SCENARIOS, level="scenario")
    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", lambda x: f"{x:.3f}")
    print(summary)
    out = (Path(outdir) if outdir else results_dir(cfg)) / summary_name("baseline_summary", args.split)
    summary.to_csv(out)
    print(f"\nLogs in {logdir}\nSummary in {out}")
    return summary


if __name__ == "__main__":
    main()
