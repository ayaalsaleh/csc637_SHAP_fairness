"""Evaluate a trained agent: 4 scenarios x 30 runs (seeds 42-71), greedy actions.

Run:  python -m experiments.evaluate --run results/runs/ngsac_m_seed0
      python -m experiments.evaluate --run results/runs/static_penalty_b0.1_seed0
      python -m experiments.evaluate --run results/runs/ngsac_m_seed0 --runs 5   (quick)
      python -m experiments.evaluate --run results/runs/ngsac_m_seed0 --model model_ep150.pt --tag ep150
      python -m experiments.evaluate --run results/runs/static_penalty_b0.1_seed0 --split validation
      python -m experiments.evaluate --config configs/sev.yaml --run results/sev/runs/ngsac_m_seed0
Saves logs to <results>/logs/ (results/ or results/sev/, by --config; Step 2g) as <run name>[_<tag>]_<scenario>[_val].parquet (run name as in
experiments.train.run_name, e.g. static_penalty_b0.1_seed0) and prints the mean
metrics per scenario (also saved as <run>/eval_summary[_<tag>][_val].csv). Methods with
a beta get a `beta` column in the logs; snapshot evaluations get a `tag` column.
--split validation uses seeds 100-109 (plan section 13, beta selection only).
--split test2 uses seeds 200-229, a fresh test set (D15/D16: final comparison after the
revision that followed the Step 4 results); files get _test2. The eval split is unchanged.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from agents.ngsac_m import NGSACM
from agents.q_obs import QOBS_METHODS, QObsPolicy, ShortfallTracker
from env import load_config
from env.config import results_dir
from experiments.runner import SCENARIOS, SPLITS, evaluate, log_name, summary_name
from experiments.run_baselines import COLS
from experiments.train import METHODS, run_name
from fairness import summarize


def main(argv=None, cfg=None):
    """argv/cfg can be passed by tests (tiny config); default = command line + configs/default.yaml."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--runs", type=int, default=None, help="default: all seeds of the split")
    ap.add_argument("--model", default="model.pt", help="model.pt, ckpt.pt or a snapshot model_ep<N>.pt")
    # ours (Step 2f): keeps snapshot evaluations apart from the final model's files
    ap.add_argument("--tag", default=None, help="name suffix for logs and summary, e.g. ep150")
    ap.add_argument("--split", default="eval", choices=list(SPLITS),
                    help="eval = seeds 42-71; validation = seeds 100-109 (files get _val); "
                         "test2 = seeds 200-229 (files get _test2; D15/D16 final comparison)")
    ap.add_argument("--logdir", default=None, help="default: <results of the setting>/logs")
    ap.add_argument("--config", default=None,
                    help="config file, e.g. configs/sev.yaml (default configs/default.yaml = base setting; "
                         "outputs go to that setting's results folder; ours, Step 2g)")
    args = ap.parse_args(argv)

    run = Path(args.run)
    meta = json.loads((run / "meta.json").read_text())
    beta = meta.get("beta")
    cfg = cfg or load_config(args.config)
    # ours, Step 2g: a model is evaluated only in the setting it was trained in (runs before
    # Step 2g have no "setting" in meta.json and are base runs)
    trained_in, here = meta.get("setting", "base"), cfg.get("setting", "base")
    if trained_in != here:
        raise SystemExit(f"{run} was trained in the {trained_in!r} setting, but the config is "
                         f"{here!r}; pass the matching --config")
    agent = NGSACM(cfg, seed=meta["seed"], device="cpu", **METHODS[meta["method"]])
    agent.load(run / args.model)
    agent.greedy = True                # the reward add-on is training-only; acting is plain NG-SAC-M
    agent.name = meta["method"]
    policy = agent
    if meta["method"] in QOBS_METHODS:
        # D18: same q_k as in training (parity targets, window 200), window starts empty each shift
        policy = QObsPolicy(agent, ShortfallTracker.from_config(cfg))

    if args.tag is None and args.model != "model.pt":
        print(f"Note: --model {args.model} without --tag writes the same file names as model.pt")
    seeds = SPLITS[args.split][: args.runs]
    logs = evaluate(policy, seeds=seeds, cfg=cfg, train_seed=meta["seed"])
    if beta is not None:
        logs["beta"] = beta
    if args.tag:
        logs["tag"] = args.tag
    logdir = Path(args.logdir) if args.logdir else results_dir(cfg) / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    if meta.get("eta") is not None:                     # D16: ours_act_lag
        logs["eta"] = meta["eta"]
    name = run_name(meta["method"], meta["seed"], beta, meta.get("eta"))
    for sc, g in logs.groupby("scenario"):
        g.to_parquet(logdir / log_name(name, sc, args.split, args.tag), index=False)
    per_run = summarize(logs)
    cols = COLS + ["migrations"]
    per_run["migrations"] = logs.groupby(["scenario", "run"])["migrated"].sum().values
    summary = per_run.groupby("scenario")[cols].mean().reindex(SCENARIOS)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.float_format", lambda x: f"{x:.3f}")
    print(summary)
    out = run / summary_name("eval_summary", args.split, args.tag)
    summary.to_csv(out)
    print(f"Summary in {out}")
    return summary


if __name__ == "__main__":
    main()
