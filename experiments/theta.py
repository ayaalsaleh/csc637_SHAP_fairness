"""Per-class on-time targets theta_k per scenario, from the Parquet logs only.

theta_k[scenario] = max over the given methods of the class-k mean D_k
(plan section 13: mean over all seeds x runs of the method; D_k per run as in
fairness.on_time_rates). The final frozen results/theta.json (Step 3a) uses
NG-SAC-M (3 seeds) + the static penalty (chosen beta, 3 seeds) + the priority rule
on the evaluation seeds. Before that, provisional files (ours, Step 2f) are used for
the static-penalty beta screen.

A method is given as a log-name prefix:
  ngsac_m                 every seed found (ngsac_m_seed<s>_<scenario>.parquet)
  ngsac_m_seed0           seed 0 only
  static_penalty_b0.1     static penalty with beta 0.1, every seed found
  priority_rule           (the rules are logged as seed 0)
Snapshot logs (<run>_ep150_<scenario>.parquet) never match.

Run:
  python -m experiments.theta --methods ngsac_m_seed0 priority_rule --out results/theta_provisional.json
  python -m experiments.theta --methods ngsac_m_seed0 priority_rule --split validation \
      --out results/theta_provisional_val.json
  python -m experiments.theta --config configs/sev.yaml --methods ngsac_m priority_rule \n      --out results/sev/theta_provisional.json     (sev setting: logs from results/sev/logs; Step 2g)
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from env.config import RESULTS, load_config, results_dir
from experiments.runner import SCENARIOS, SPLITS, split_suffix
from fairness.metrics import CLASSES, on_time_rates


def find_logs(spec, split="eval", logdir=None):
    """Log files of one method spec, as {(seed, scenario): path}. Strict name match (ours):
    <prefix>_seed<s>_<scenario>[_val].parquet, so snapshot (_ep<N>) and other-split logs are skipped."""
    logdir = Path(logdir) if logdir else RESULTS / "logs"
    m = re.fullmatch(r"(.+)_seed(\d+)", spec)
    prefix, seed = (m.group(1), m.group(2)) if m else (spec, r"\d+")
    pat = re.compile(rf"{re.escape(prefix)}_seed({seed})_({'|'.join(SCENARIOS)})"
                     rf"{re.escape(split_suffix(split))}\.parquet")
    found = {}
    for p in sorted(logdir.glob("*.parquet")):
        hit = pat.fullmatch(p.name)
        if hit:
            found[(int(hit.group(1)), hit.group(2))] = p
    return found


def class_rates(spec, split="eval", logdir=None):
    """Mean D_k per scenario for one method spec: {scenario: {class: D_k}}, plus the seeds used.
    D_k is computed per run (one shift), then averaged over all seeds x runs (plan section 13)."""
    files = find_logs(spec, split, logdir)
    if not files:
        raise SystemExit(f"no {split} logs for {spec!r} in {logdir or RESULTS / 'logs'}")
    seeds = sorted({s for s, _ in files})
    out = {}
    for sc in SCENARIOS:
        missing = [s for s in seeds if (s, sc) not in files]
        if missing:
            raise SystemExit(f"{spec}: no {sc} log for seed(s) {missing} ({split})")
        per_run = []
        for s in seeds:
            df = pd.read_parquet(files[(s, sc)], columns=["run", "class", "on_time"])
            per_run += [on_time_rates(g) for _, g in df.groupby("run")]
        out[sc] = {k: float(np.nanmean([d[k] for d in per_run])) for k in CLASSES}
    return out, seeds


def compute_theta(specs, split="eval", logdir=None):
    """theta per scenario = max over methods of the class-k mean D_k (plan section 13)."""
    rates, seeds = {}, {}
    for spec in specs:
        rates[spec], seeds[spec] = class_rates(spec, split, logdir)
    theta, argmax = {}, {}
    for sc in SCENARIOS:
        theta[sc], argmax[sc] = {}, {}
        for k in CLASSES:
            best = max(specs, key=lambda m: rates[m][sc][k])   # ties: first method given
            theta[sc][k], argmax[sc][k] = rates[best][sc][k], best
    return {"split": split, "split_seeds": list(SPLITS[split]), "methods": list(specs),
            "training_seeds": seeds, "theta": theta, "from_method": argmax, "D_k": rates,
            "rule": "theta_k = max over methods of class-k mean D_k (per run, then mean over "
                    "seeds x runs), per scenario (plan section 13)"}


def main(argv=None, logdir=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", required=True,
                    help="log-name prefixes, e.g. ngsac_m_seed0 priority_rule static_penalty_b0.1")
    ap.add_argument("--split", default="eval", choices=list(SPLITS))
    ap.add_argument("--out", required=True, help="e.g. results/theta_provisional.json")
    ap.add_argument("--config", default=None,
                    help="config file, e.g. configs/sev.yaml (default configs/default.yaml = base setting; "
                         "outputs go to that setting's results folder; ours, Step 2g)")
    args = ap.parse_args(argv)

    logdir = logdir or results_dir(load_config(args.config)) / "logs"   # Step 2g: logs of the setting
    res = compute_theta(args.methods, args.split, logdir)
    res["logdir"] = str(logdir)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(f"theta_k ({args.split} logs in {logdir}; methods {', '.join(args.methods)}):")
    for sc in SCENARIOS:
        cells = "  ".join(f"{k[0]} {res['theta'][sc][k]:.3f} ({res['from_method'][sc][k]})"
                          for k in CLASSES)
        print(f"  {sc:<13s} {cells}")
    print(f"Saved {args.out}")
    return res


if __name__ == "__main__":
    main()
