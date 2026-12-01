"""Per-class on-time targets theta_k per scenario, from the Parquet logs only (paper Section IV-A).

Three target sets, all from the validation logs (seeds 100-109) and fixed before any correction was
trained. A method's mean D_k is the mean over its seeds of the seed means (each seed: D_k per run,
then mean over runs), never a max over seeds.

  No-inversion (--noinv, primary): theta_k = NG-SAC-M's Informative on-time rate D_I (seeds 0-2), the
      same for all three classes, so that no class is served worse than the best-served one.
      Saved to results/sev/theta_noinv.json.
  Best baseline (--freeze, check): theta_k = max over {NG-SAC-M (seeds 0-2), priority rule} of the
      class-k mean D_k. The static penalty is a competitor and never sets targets. Saved to
      results/sev/theta.json.
  Parity (--parity, check): theta_k = NG-SAC-M's overall MDR (seeds 0-2), the same for all three
      classes; also the target of the SHAP-guided reward during training. Saved to
      results/sev/theta_parity.json.
Every file carries provenance (methods, seeds, split, date, git commit); an existing file is kept
unless --force.

A method is given as a log-name prefix:
  ngsac_m                 every seed found (ngsac_m_seed<s>_<scenario>.parquet)
  ngsac_m_seed0           seed 0 only
  static_penalty_b0.2     static penalty with beta 0.2, every seed found
  priority_rule           (the rules are logged as seed 0)
Snapshot logs (<run>_ep150_<scenario>.parquet) never match.

Run:
  python -m experiments.theta --noinv
  python -m experiments.theta --freeze
  python -m experiments.theta --parity
  python -m experiments.theta --methods ngsac_m priority_rule --split validation --out <file>   (a check)
"""
import argparse
import datetime
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from env.config import RESULTS, load_config, rel_path, results_dir
from experiments.runner import SCENARIOS, SPLITS, split_suffix
from fairness.metrics import CLASSES, on_time_rates

# best-baseline targets: the methods that set them, and the training seeds each must have
TARGET_METHODS = ("ngsac_m", "priority_rule")
TARGET_SEEDS = {"ngsac_m": [0, 1, 2], "priority_rule": [0]}   # the rules are logged as seed 0


def find_logs(spec, split="eval", logdir=None, tag=None):
    """Log files of one method spec, as {(seed, scenario): path}. Strict name match:
    <prefix>_seed<s>[_<tag>]_<scenario>[_val].parquet, so snapshot (_ep<N>) and other-split logs
    are skipped unless that tag is asked for (select_beta --baseline-tag)."""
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
    value is the mean of the seed means (equal to the pooled mean when every seed has the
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
    """theta per scenario = max over methods of the class-k mean D_k (best-baseline targets)."""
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
            "rule": "theta_k = max over methods of the class-k mean D_k (D_k per run, mean over "
                    "runs per seed, then mean over seeds), per scenario"}


def check_target_set(res):
    """--freeze only: targets come from NG-SAC-M seeds 0-2 and the priority rule, nothing else."""
    if sorted(res["methods"]) != sorted(TARGET_METHODS):
        raise SystemExit(f"--freeze: the targets use exactly {list(TARGET_METHODS)}, got {res['methods']}")
    for m, want in TARGET_SEEDS.items():
        if res["training_seeds"][m] != want:
            raise SystemExit(f"--freeze: {m} has {res['split']} logs for seeds "
                             f"{res['training_seeds'][m]}, the targets need {want} (evaluate the missing seed first)")


def compute_parity(logdir, spec="ngsac_m", seeds=(0, 1, 2), split="validation"):
    """Parity targets: per scenario, NG-SAC-M overall MDR (per run, mean over runs per seed, then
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
            "parity": True,
            "rule": "theta_k = NG-SAC-M overall MDR per scenario (per run, mean over runs per seed, "
                    "then mean over seeds 0-2), validation split, the same for all three classes"}


def compute_noinv(logdir, spec="ngsac_m", seeds=(0, 1, 2), split="validation"):
    """No-inversion targets: per scenario, NG-SAC-M's Informative D_I (class_rates: per run, mean
    over runs per seed, then mean over seeds 0-2), the same theta for every class. Stops unless the
    logs found are exactly seeds 0-2."""
    rates, found, per_seed = class_rates(spec, split, logdir)
    if found != list(seeds):
        raise SystemExit(f"--noinv: {spec} has {split} logs for seeds {found}, the targets need {list(seeds)}")
    theta = {sc: {k: rates[sc]["Informative"] for k in CLASSES} for sc in SCENARIOS}
    return {"split": split, "split_seeds": list(SPLITS[split]), "methods": [spec],
            "training_seeds": {spec: list(seeds)}, "theta": theta, "D_k": rates, "D_k_per_seed": per_seed,
            "from_method": {sc: {k: spec for k in CLASSES} for sc in SCENARIOS},
            "noinv": True,
            "rule": "theta_k = NG-SAC-M Informative on-time rate D_I per scenario (per run, mean over "
                    "runs per seed, then mean over seeds 0-2), validation split, the same for all three "
                    "classes (no class served worse than the best-served class)"}


def provenance(cfg, logdir):
    """Fields that record how a target file was made."""
    from experiments.train import git_commit           # local import: train imports torch
    return {"frozen": True, "setting": cfg.get("setting", "base"),
            "date": datetime.date.today().isoformat(), "git_commit": git_commit(),
            "logdir": rel_path(logdir)}


def print_theta(res, label):
    print(f"theta_k ({label}; methods {', '.join(res['methods'])}):")
    for sc in SCENARIOS:
        cells = "  ".join(f"{k[0]} {res['theta'][sc][k]:.3f} ({res['from_method'][sc][k]})"
                          for k in CLASSES)
        print(f"  {sc:<13s} {cells}")


def main(argv=None, logdir=None, cfg=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=None,
                    help="log-name prefixes, e.g. ngsac_m priority_rule (--freeze default: these two)")
    ap.add_argument("--split", default="eval", choices=list(SPLITS))
    ap.add_argument("--out", default=None, help="output JSON (not with --freeze)")
    ap.add_argument("--freeze", action="store_true",
                    help="write theta.json (best-baseline targets, validation)")
    ap.add_argument("--force", action="store_true",
                    help="with --freeze / --parity: overwrite an existing theta.json / theta_parity.json")
    ap.add_argument("--parity", action="store_true",
                    help="write theta_parity.json (NG-SAC-M validation MDR, all classes)")
    ap.add_argument("--noinv", action="store_true",
                    help="write theta_noinv.json (NG-SAC-M validation D_I, all classes)")
    ap.add_argument("--config", default=None,
                    help="config file (default configs/sev.yaml)")
    args = ap.parse_args(argv)

    cfg = cfg or load_config(args.config)
    res_dir = results_dir(cfg)
    logdir = Path(logdir) if logdir else res_dir / "logs"

    if args.noinv:
        path = res_dir / "theta_noinv.json"
        if path.exists() and not args.force:
            raise SystemExit(f"{path} exists; use --force to rewrite it")
        res = compute_noinv(logdir)
        res.update(provenance(cfg, logdir))
        res["frozen"] = False
        res["use"] = "primary targets for CTFI and for the SGDS shield"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(res, indent=2))
        print_theta(res, f"no-inversion, validation logs in {logdir}")
        print(f"Saved {path}")
        return res

    if args.parity:
        path = res_dir / "theta_parity.json"
        if path.exists() and not args.force:
            raise SystemExit(f"{path} exists; use --force to rewrite it")
        res = compute_parity(logdir)
        res.update(provenance(cfg, logdir))
        res["frozen"] = False
        res["use"] = "check on CTFI; q_k target of the SHAP-guided reward during training"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(res, indent=2))
        print_theta(res, f"parity, validation logs in {logdir}")
        print(f"Saved {path}")
        return res

    if args.freeze:
        if args.out:
            ap.error("--freeze writes <results>/theta.json; drop --out")
        methods = args.methods or list(TARGET_METHODS)
        path = res_dir / "theta.json"
        if path.exists() and not args.force:
            raise SystemExit(f"{path} exists (frozen targets); use --force only to refreeze on purpose")
        res = compute_theta(methods, "validation", logdir)
        check_target_set(res)
        res.update(provenance(cfg, logdir))
        res["use"] = "check on CTFI; q_k target of the earlier SHAP-guided terms"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(res, indent=2))
        print_theta(res, f"validation logs in {logdir}")
        print(f"Saved {path}")
        return res

    if not args.methods or not args.out:
        ap.error("--methods and --out are required without --freeze")
    res = compute_theta(args.methods, args.split, logdir)
    res["logdir"] = rel_path(logdir)
    res["frozen"] = False
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print_theta(res, f"{args.split} logs in {logdir}")
    print(f"Saved {args.out}")
    return res


if __name__ == "__main__":
    main()
