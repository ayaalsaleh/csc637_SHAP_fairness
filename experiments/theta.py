"""Per-class on-time targets theta_k per scenario, from the Parquet logs only.

D11 (Step 3a, agreed by Aya and Nakhoul, Nov 13): theta_k[scenario] = max over the target
methods {NG-SAC-M (3 seeds), priority rule} of the class-k mean D_k. A method's mean D_k is
the mean over its seeds of the seed means (each seed: D_k per run, then mean over runs;
plan section 13), never a max over seeds. The static penalty is a competitor, scored like
our method, and never sets targets.

Frozen targets (--freeze): <results>/theta.json from the VALIDATION logs (seeds 100-109;
used for q_k, kappa and beta selection), plus <results>/theta_eval.json from the evaluation
logs (seeds 42-71; reporting only). Both carry provenance (methods, seeds, split, date, git
commit). An existing theta.json is never overwritten without --force.

A method is given as a log-name prefix:
  ngsac_m                 every seed found (ngsac_m_seed<s>_<scenario>.parquet)
  ngsac_m_seed0           seed 0 only
  static_penalty_b0.1     static penalty with beta 0.1, every seed found (not for --freeze, D11)
  priority_rule           (the rules are logged as seed 0)
Snapshot logs (<run>_ep150_<scenario>.parquet) never match.

Parity targets (--parity; D14, Aya, Nov 16; sensitivity analysis only, the frozen theta stays
primary): theta_k[scenario] = NG-SAC-M's overall MDR on the validation split (mean over seeds 0-2 of
the seed means of the per-run MDR), the same value for all three classes. Saved to
<results>/theta_parity.json (never theta.json); an existing file is kept unless --force.

No-inversion targets (--noinv; D17, Aya, Nov 16; PRIMARY CTFI for the test2 comparison, frozen and
parity are then sensitivity sets): theta_k[scenario] = NG-SAC-M's Informative on-time rate D_I on the
validation split (D_I per run, mean over runs per seed, then mean over seeds 0-2), the same value for
all three classes ("no class served worse than the benchmark's best-served class"). Saved to
<results>/theta_noinv.json (never theta.json or theta_parity.json); kept unless --force.

Run:
  python -m experiments.theta --config configs/sev.yaml --parity      (D14: theta_parity.json)
  python -m experiments.theta --config configs/sev.yaml --noinv       (D17: theta_noinv.json)
  python -m experiments.theta --config configs/sev.yaml --freeze
      (D11: writes results/sev/theta.json and results/sev/theta_eval.json)
  python -m experiments.theta --config configs/sev.yaml --methods ngsac_m priority_rule
      --split validation --out results/sev/theta_check.json      (any other set; not frozen)
"""
import argparse
import datetime
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from env.config import RESULTS, load_config, results_dir
from experiments.runner import SCENARIOS, SPLITS, split_suffix
from fairness.metrics import CLASSES, on_time_rates

# D11: the methods that set the targets, and the training seeds each must have
TARGET_METHODS = ("ngsac_m", "priority_rule")
TARGET_SEEDS = {"ngsac_m": [0, 1, 2], "priority_rule": [0]}   # the rules are logged as seed 0


def find_logs(spec, split="eval", logdir=None, tag=None):
    """Log files of one method spec, as {(seed, scenario): path}. Strict name match (ours):
    <prefix>_seed<s>[_<tag>]_<scenario>[_val].parquet, so snapshot (_ep<N>) and other-split logs
    are skipped unless that tag is asked for (tag: Step 3a, for select_beta --baseline-tag)."""
    logdir = Path(logdir) if logdir else RESULTS / "logs"
    m = re.fullmatch(r"(.+)_seed(\d+)", spec)
    prefix, seed = (m.group(1), m.group(2)) if m else (spec, r"\d+")
    t = re.escape("_" + tag) if tag else ""
    pat = re.compile(rf"{re.escape(prefix)}_seed({seed}){t}_({'|'.join(SCENARIOS)})"
                     rf"{re.escape(split_suffix(split))}\.parquet")
    found = {}
    for p in sorted(logdir.glob("*.parquet")):
        hit = pat.fullmatch(p.name)
        if hit:
            found[(int(hit.group(1)), hit.group(2))] = p
    return found


def class_rates(spec, split="eval", logdir=None):
    """Mean D_k per scenario for one method spec: ({scenario: {class: D_k}}, seeds, per-seed D_k).
    D_k is computed per run (one shift) and averaged over the runs of each seed; the method's
    value is the mean of the seed means (D11; equal to the pooled mean when every seed has the
    same number of runs, which is the case here)."""
    files = find_logs(spec, split, logdir)
    if not files:
        raise SystemExit(f"no {split} logs for {spec!r} in {logdir or RESULTS / 'logs'}")
    seeds = sorted({s for s, _ in files})
    out, per_seed = {}, {}
    for sc in SCENARIOS:
        missing = [s for s in seeds if (s, sc) not in files]
        if missing:
            raise SystemExit(f"{spec}: no {sc} log for seed(s) {missing} ({split})")
        seed_means = {}
        for s in seeds:
            df = pd.read_parquet(files[(s, sc)], columns=["run", "class", "on_time"])
            per_run = [on_time_rates(g) for _, g in df.groupby("run")]
            seed_means[s] = {k: float(np.nanmean([d[k] for d in per_run])) for k in CLASSES}
        out[sc] = {k: float(np.mean([seed_means[s][k] for s in seeds])) for k in CLASSES}
        per_seed[sc] = {str(s): v for s, v in seed_means.items()}
    return out, seeds, per_seed


def compute_theta(specs, split="eval", logdir=None):
    """theta per scenario = max over methods of the class-k mean D_k (D11, plan section 13)."""
    rates, seeds, per_seed = {}, {}, {}
    for spec in specs:
        rates[spec], seeds[spec], per_seed[spec] = class_rates(spec, split, logdir)
    theta, argmax = {}, {}
    for sc in SCENARIOS:
        theta[sc], argmax[sc] = {}, {}
        for k in CLASSES:
            best = max(specs, key=lambda m: rates[m][sc][k])   # ties: first method given
            theta[sc][k], argmax[sc][k] = rates[best][sc][k], best
    return {"split": split, "split_seeds": list(SPLITS[split]), "methods": list(specs),
            "training_seeds": seeds, "theta": theta, "from_method": argmax, "D_k": rates,
            "D_k_per_seed": per_seed,
            "rule": "D11: theta_k = max over methods of the class-k mean D_k (D_k per run, mean over "
                    "runs per seed, then mean over seeds), per scenario (plan section 13)"}


def check_target_set(res):
    """--freeze only (D11): targets come from NG-SAC-M seeds 0-2 and the priority rule, nothing else."""
    if sorted(res["methods"]) != sorted(TARGET_METHODS):
        raise SystemExit(f"--freeze: D11 targets use exactly {list(TARGET_METHODS)}, got {res['methods']}")
    for m, want in TARGET_SEEDS.items():
        if res["training_seeds"][m] != want:
            raise SystemExit(f"--freeze: {m} has {res['split']} logs for seeds "
                             f"{res['training_seeds'][m]}, D11 needs {want} (evaluate the missing seed first)")


def compute_parity(logdir, spec="ngsac_m", seeds=(0, 1, 2), split="validation"):
    """D14 parity targets: per scenario, NG-SAC-M overall MDR (per run, mean over runs per seed, then
    mean over seeds), the same theta for every class. Stops if a seed or scenario log is missing."""
    files = find_logs(spec, split, logdir)
    theta, per_seed = {}, {}
    for sc in SCENARIOS:
        missing = [s for s in seeds if (s, sc) not in files]
        if missing:
            raise SystemExit(f"--parity: no {split} {sc} log for {spec} seed(s) {missing}")
        per_seed[sc] = {}
        for s in seeds:
            df = pd.read_parquet(files[(s, sc)], columns=["run", "on_time"])
            per_seed[sc][str(s)] = float(df.groupby("run")["on_time"].mean().mean())
        mdr = float(np.mean(list(per_seed[sc].values())))
        theta[sc] = {k: mdr for k in CLASSES}
    return {"split": split, "split_seeds": list(SPLITS[split]), "methods": [spec],
            "training_seeds": {spec: list(seeds)}, "theta": theta, "MDR_per_seed": per_seed,
            "from_method": {sc: {k: spec for k in CLASSES} for sc in SCENARIOS},
            "parity": True, "decision": "D14",
            "rule": "D14: theta_k = NG-SAC-M overall MDR per scenario (per run, mean over runs per seed, "
                    "then mean over seeds 0-2), validation split, the same for all three classes; "
                    "sensitivity analysis only, the frozen theta.json stays primary"}


def compute_noinv(logdir, spec="ngsac_m", seeds=(0, 1, 2), split="validation"):
    """D17 no-inversion targets: per scenario, NG-SAC-M's Informative D_I (class_rates: per run, mean
    over runs per seed, then mean over seeds 0-2), the same theta for every class. Stops unless the
    logs found are exactly seeds 0-2 (D11 seed rule)."""
    rates, found, per_seed = class_rates(spec, split, logdir)
    if found != list(seeds):
        raise SystemExit(f"--noinv: {spec} has {split} logs for seeds {found}, D17 needs {list(seeds)}")
    theta = {sc: {k: rates[sc]["Informative"] for k in CLASSES} for sc in SCENARIOS}
    return {"split": split, "split_seeds": list(SPLITS[split]), "methods": [spec],
            "training_seeds": {spec: list(seeds)}, "theta": theta, "D_k": rates, "D_k_per_seed": per_seed,
            "from_method": {sc: {k: spec for k in CLASSES} for sc in SCENARIOS},
            "noinv": True, "decision": "D17",
            "rule": "D17: theta_k = NG-SAC-M Informative on-time rate D_I per scenario (per run, mean over "
                    "runs per seed, then mean over seeds 0-2), validation split, the same for all three "
                    "classes (no class served worse than the benchmark's best-served class); primary "
                    "CTFI for the test2 comparison"}


def provenance(cfg, logdir):
    """Fields that record how a frozen theta was made (ours, Step 3a)."""
    from experiments.train import git_commit           # local import: train imports torch
    return {"frozen": True, "decision": "D11", "setting": cfg.get("setting", "base"),
            "date": datetime.date.today().isoformat(), "git_commit": git_commit(),
            "logdir": str(logdir)}


def print_theta(res, label):
    print(f"theta_k ({label}; methods {', '.join(res['methods'])}):")
    for sc in SCENARIOS:
        cells = "  ".join(f"{k[0]} {res['theta'][sc][k]:.3f} ({res['from_method'][sc][k]})"
                          for k in CLASSES)
        print(f"  {sc:<13s} {cells}")


def main(argv=None, logdir=None, cfg=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=None,
                    help="log-name prefixes, e.g. ngsac_m priority_rule (--freeze default: the D11 set)")
    ap.add_argument("--split", default="eval", choices=list(SPLITS))
    ap.add_argument("--out", default=None, help="output JSON (not with --freeze)")
    ap.add_argument("--freeze", action="store_true",
                    help="D11: write <results>/theta.json (validation) and theta_eval.json (eval, reporting)")
    ap.add_argument("--force", action="store_true",
                    help="with --freeze / --parity: overwrite an existing theta.json / theta_parity.json")
    ap.add_argument("--parity", action="store_true",
                    help="D14: write <results>/theta_parity.json (NG-SAC-M validation MDR, all classes)")
    ap.add_argument("--noinv", action="store_true",
                    help="D17: write <results>/theta_noinv.json (NG-SAC-M validation D_I, all classes)")
    ap.add_argument("--config", default=None,
                    help="config file, e.g. configs/sev.yaml (default configs/default.yaml = base setting; "
                         "outputs go to that setting's results folder; ours, Step 2g)")
    args = ap.parse_args(argv)

    cfg = cfg or load_config(args.config)
    res_dir = results_dir(cfg)
    logdir = Path(logdir) if logdir else res_dir / "logs"   # Step 2g: logs of the setting

    if args.noinv:
        path = res_dir / "theta_noinv.json"                 # D17: never theta.json / theta_parity.json
        if path.exists() and not args.force:
            raise SystemExit(f"{path} exists; use --force to rewrite it")
        res = compute_noinv(logdir)
        res.update(provenance(cfg, logdir))
        res["frozen"] = False
        res["decision"] = "D17"
        res["use"] = ("primary CTFI for the test2 comparison (experiments.analyze --split test2); "
                      "frozen theta.json and theta_parity.json are sensitivity sets there")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(res, indent=2))
        print_theta(res, f"D17 no-inversion, validation logs in {logdir}")
        print(f"Saved {path}")
        return res

    if args.parity:
        path = res_dir / "theta_parity.json"
        if path.exists() and not args.force:
            raise SystemExit(f"{path} exists; use --force to rewrite it")
        res = compute_parity(logdir)
        res.update(provenance(cfg, logdir))
        res["frozen"] = False                     # D14: not the frozen D11 targets
        res["decision"] = "D14"
        res["use"] = "sensitivity analysis only (experiments.analyze); frozen theta.json stays primary"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(res, indent=2))
        print_theta(res, f"D14 parity, validation logs in {logdir}")
        print(f"Saved {path}")
        return res

    if args.freeze:
        if args.out:
            ap.error("--freeze writes <results>/theta.json and theta_eval.json; drop --out")
        methods = args.methods or list(TARGET_METHODS)
        frozen = res_dir / "theta.json"
        if frozen.exists() and not args.force:
            raise SystemExit(f"{frozen} exists (frozen targets); use --force only if Aya agreed to refreeze")
        out = {}
        for split, path in (("validation", frozen), ("eval", res_dir / "theta_eval.json")):
            res = compute_theta(methods, split, logdir)
            check_target_set(res)
            res.update(provenance(cfg, logdir))
            res["use"] = ("q_k, kappa and beta selection" if split == "validation"
                          else "reporting only; never used for a choice")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(res, indent=2))
            print_theta(res, f"{split} logs in {logdir}")
            print(f"Saved {path}")
            out[split] = res
        return out

    if not args.methods or not args.out:
        ap.error("--methods and --out are required without --freeze")
    res = compute_theta(args.methods, args.split, logdir)
    res["logdir"] = str(logdir)
    res["frozen"] = False
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print_theta(res, f"{args.split} logs in {logdir}")
    print(f"Saved {args.out}")
    return res


if __name__ == "__main__":
    main()
