"""Choose beta for a reward add-on method on the validation seeds.

Rule (fixed in advance, the same for every reward method): among the beta grid, pick the beta with the
highest CTFI (mean over the 4 scenarios) whose energy and latency are within +10 % of NG-SAC-M in every
scenario, all on validation seeds 100-109. Ties go to the smaller beta (the weaker intervention).

Everything is read from the validation Parquet logs (*_val.parquet):
  candidates  <method>_b<beta>_seed<seed>_<scenario>_val.parquet  (experiments.evaluate --split validation)
  NG-SAC-M    <baseline>_seed<s>[_<tag>]_<scenario>_val.parquet    (default ngsac_m = all its seeds)
Per scenario: D_k, energy and latency are per-run values (fairness.summarize) averaged over the runs, as
in eval_summary_val.csv; CTFI is computed from the mean D_k against the theta file. The NG-SAC-M
energy/latency reference is the mean over its seeds of the seed means. --seeds averages each grid point
over several training seeds (mean of the seed means). Default targets: theta_parity.json (NG-SAC-M's
MDR) for ours_act, the best-baseline targets theta.json otherwise; the mean CTFI against theta.json is
reported as well.

Run:
  python -m experiments.select_beta --method static_penalty --betas 0.05 0.1 0.2 0.3 0.4 0.5 --seeds 0 1       --prefer-tag screen100 --theta results/sev/theta_noinv.json
  python -m experiments.select_beta --method ours_act --betas 0.2 0.5 1.0 --seeds 0 1       --prefer-tag screen100 --theta results/sev/theta_noinv.json
  python -m experiments.select_beta --method ours        (earlier term, best-baseline targets)
  python -m experiments.select_beta --method ours_ctrl
--prefer-tag uses <run>_<tag>_<scenario>_val.parquet where it exists (e.g. screen100, the evaluation of
the 100-episode snapshot), else the untagged log. Saves results/sev/beta_<method>.json and prints a table.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from env import load_config
from env.config import rel_path, results_dir
from experiments.runner import SCENARIOS, log_name
from experiments.theta import find_logs
from experiments.train import run_name
from fairness.metrics import CLASSES, ctfi, summarize

KEYS = ("D_I", "D_A", "D_U", "energy", "latency")
PARITY_METHODS = ("ours_act",)          # selected on the parity targets (NG-SAC-M's MDR)


def fmt(v):
    return f"{v:g}"


def theta_choice(method, theta_arg, res_dir):
    """(theta path, kind): --theta if given; else theta_parity.json for ours_act, else theta.json."""
    if theta_arg:
        return Path(theta_arg), "given"
    if method in PARITY_METHODS:
        return res_dir / "theta_parity.json", "parity"
    return res_dir / "theta.json", "frozen"


def default_out(method, tfile, res_dir):
    """beta_<method>.json; for another method scored on parity targets, beta_<method>_parity.json,
    so its selection on theta.json is kept."""
    if tfile.get("parity") and method not in PARITY_METHODS:
        return res_dir / f"beta_{method}_parity.json"
    return res_dir / f"beta_{method}.json"


def scenario_means(run, logdir, tag=None):
    """{scenario: {D_I, D_A, D_U, energy, latency}} from one run's validation logs, or None if
    any scenario log is missing (that grid point has not been run yet)."""
    out = {}
    for sc in SCENARIOS:
        p = Path(logdir) / log_name(run, sc, "validation", tag)
        if not p.exists():
            return None
        per_run = summarize(pd.read_parquet(p))
        out[sc] = {k: float(per_run[k].mean()) for k in KEYS}
    return out


def baseline_means(spec, logdir, tag=None):
    """NG-SAC-M reference: scenario_means averaged over the seeds of `spec`
    (ngsac_m = every seed with validation logs; ngsac_m_seed0 = one seed). Returns (means, seeds)
    or (None, []) if no seed has logs. A seed with some scenarios missing stops the script."""
    files = find_logs(spec, "validation", logdir, tag)
    seeds = sorted({s for s, _ in files})
    if not seeds:
        return None, []
    prefix = spec.rsplit("_seed", 1)[0] if "_seed" in spec else spec
    per_seed = [scenario_means(f"{prefix}_seed{s}", logdir, tag) for s in seeds]
    if any(m is None for m in per_seed):
        raise SystemExit(f"{spec}: some seeds lack validation logs for all 4 scenarios ({seeds})")
    return {sc: {k: float(np.mean([m[sc][k] for m in per_seed])) for k in KEYS}
            for sc in SCENARIOS}, seeds


def grid_point_means(method, value, seeds, logdir, prefer_tag=None):
    """One beta averaged over the training seeds that have all 4 validation logs (mean of the seed
    means). Returns (means or None, seeds used, tag used per seed)."""
    per_seed, used, tags = [], [], {}
    for s in seeds:
        name = run_name(method, s, value)
        m, t = None, None
        if prefer_tag:
            m, t = scenario_means(name, logdir, prefer_tag), prefer_tag
        if m is None:
            m, t = scenario_means(name, logdir), None
        if m is not None:
            per_seed.append(m)
            used.append(s)
            tags[str(s)] = t
    if not per_seed:
        return None, [], {}
    return ({sc: {k: float(np.mean([m[sc][k] for m in per_seed])) for k in KEYS} for sc in SCENARIOS},
            used, tags)


def evaluate_candidate(m, base, theta, tol):
    """Per-scenario CTFI, q_k and energy/latency ratios vs NG-SAC-M, and the feasibility flag."""
    rows = []
    for sc in SCENARIOS:
        d = {k: m[sc][f"D_{k[0]}"] for k in CLASSES}
        c, q = ctfi(d, theta[sc])
        e_ratio = m[sc]["energy"] / base[sc]["energy"]
        l_ratio = m[sc]["latency"] / base[sc]["latency"]
        rows.append({"scenario": sc, "CTFI": c, **{f"q_{k[0]}": q[k] for k in CLASSES},
                     **m[sc], "energy_ratio": e_ratio, "latency_ratio": l_ratio,
                     "within": bool(e_ratio <= 1 + tol and l_ratio <= 1 + tol)})
    return rows


def select(candidates, base, theta, tol=0.10):
    """candidates: {beta: scenario_means}. Returns (chosen beta or None, per-beta results)."""
    results = {}
    for beta, m in sorted(candidates.items()):
        rows = evaluate_candidate(m, base, theta, tol)
        results[beta] = {"mean_CTFI": float(np.mean([r["CTFI"] for r in rows])),
                         "feasible": all(r["within"] for r in rows), "scenarios": rows}
    feasible = [b for b, r in results.items() if r["feasible"]]
    # highest mean CTFI; ties -> smaller beta (sorted ascending, max keeps the first)
    chosen = max(feasible, key=lambda b: results[b]["mean_CTFI"]) if feasible else None
    return chosen, results


def main(argv=None, logdir=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, help="static_penalty, ours_act, ours or ours_ctrl")
    ap.add_argument("--theta", default=None,
                    help="theta JSON (default: theta_parity.json for ours_act, else theta.json)")
    ap.add_argument("--seed", type=int, default=0, help="training seed of the beta runs")
    ap.add_argument("--seeds", type=int, nargs="+", default=None,
                    help="several training seeds, averaged per grid point; overrides --seed")
    ap.add_argument("--prefer-tag", default=None,
                    help="use <run>_<tag>_<scenario>_val.parquet where it exists (e.g. screen100)")
    ap.add_argument("--betas", type=float, nargs="+", default=None,
                    help="default: config static_penalty.beta_grid (0.05 0.1 0.2 0.5)")
    ap.add_argument("--baseline", default="ngsac_m",
                    help="NG-SAC-M log prefix: ngsac_m = mean over all its seeds, ngsac_m_seed0 = one")
    ap.add_argument("--baseline-tag", default=None,
                    help="snapshot tag of the NG-SAC-M logs, e.g. ep100 (same training length)")
    ap.add_argument("--tol", type=float, default=0.10, help="energy/latency margin (+10 %%)")
    ap.add_argument("--out", default=None, help="default: <results>/beta_<method>.json")
    ap.add_argument("--config", default=None,
                    help="config file (default configs/sev.yaml)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    res_dir = results_dir(cfg)
    logdir = Path(logdir) if logdir else res_dir / "logs"
    betas = args.betas or cfg["static_penalty"]["beta_grid"]
    theta_path, theta_kind = theta_choice(args.method, args.theta, res_dir)
    if not theta_path.exists():
        raise SystemExit(f"no theta file {theta_path}; create it first (experiments.theta --freeze / --parity)")
    tfile = json.loads(theta_path.read_text())
    theta = tfile["theta"]
    print(f"Targets for CTFI: {theta_path} ({'parity' if tfile.get('parity') else theta_kind})")
    if not tfile.get("frozen") and not tfile.get("parity"):
        print(f"Note: {theta_path} is not a frozen theta file")
    # when selecting on other targets, the CTFI against theta.json is still reported
    frozen_path = res_dir / "theta.json"
    frozen = (json.loads(frozen_path.read_text())["theta"]
              if frozen_path.exists() and frozen_path.resolve() != theta_path.resolve() else None)
    if tfile.get("split", "validation") != "validation":
        print(f"Note: {theta_path} was computed on the {tfile['split']} split, not validation")
    base, base_seeds = baseline_means(args.baseline, logdir, args.baseline_tag)
    if base is None:
        raise SystemExit(f"missing validation logs for NG-SAC-M ({args.baseline}"
                         f"{'_' + args.baseline_tag if args.baseline_tag else ''}) in {logdir}")
    seeds = args.seeds or [args.seed]
    by = "beta"
    candidates, missing, used = {}, [], {}
    for b in betas:
        m, s_used, tags = grid_point_means(args.method, b, seeds, logdir, args.prefer_tag)
        if m is None:
            missing.append(b)
        else:
            candidates[b] = m
            used[fmt(b)] = {"seeds": s_used, "tag": tags}
            if len(s_used) < len(seeds):
                print(f"Note: {by} {fmt(b)} has validation logs for seeds {s_used} only (asked {seeds})")
    if missing:
        print(f"Not run yet (no validation logs), left out: {by} {[fmt(b) for b in missing]}")
    if not candidates:
        raise SystemExit(f"no {by} run has validation logs yet")
    chosen, results = select(candidates, base, theta, args.tol)
    base_frozen = None
    if frozen is not None:                                   # secondary: CTFI vs frozen targets
        _, res_f = select(candidates, base, frozen, args.tol)
        for b in results:
            results[b]["mean_CTFI_frozen"] = res_f[b]["mean_CTFI"]
        base_frozen = float(np.mean([r["CTFI"] for r in evaluate_candidate(base, base, frozen, args.tol)]))

    # table: NG-SAC-M reference, then each beta
    base_rows = evaluate_candidate(base, base, theta, args.tol)
    table = [{by: "ngsac_m", **r} for r in base_rows]
    for b, r in results.items():
        table += [{by: fmt(b), **x} for x in r["scenarios"]]
    df = pd.DataFrame(table)[[by, "scenario", "CTFI", "q_I", "q_A", "q_U", "D_U",
                              "energy_ratio", "latency_ratio", "within"]]
    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", lambda x: f"{x:.3f}")
    print(df.to_string(index=False))
    fz = lambda v: f"  (theta.json: {v:.3f})" if v is not None else ""
    print(f"\nNG-SAC-M mean CTFI {np.mean([r['CTFI'] for r in base_rows]):.3f}{fz(base_frozen)}")
    for b, r in results.items():
        print(f"{by} {fmt(b)}: mean CTFI {r['mean_CTFI']:.3f}{fz(r.get('mean_CTFI_frozen'))}  "
              f"{'within +' + format(args.tol, '.0%') if r['feasible'] else 'outside the margin'}")
    print(f"Chosen {by} for {args.method}: {fmt(chosen) if chosen is not None else 'none (no beta within the margin)'}")

    out = Path(args.out) if args.out else default_out(args.method, tfile, res_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "method": args.method, "setting": cfg.get("setting", "base"), "chosen_beta": chosen,
        "grid_param": by, "seed": seeds[0] if len(seeds) == 1 else None, "seeds": seeds, "seeds_used": used,
        "prefer_tag": args.prefer_tag, "grid": list(betas), "missing": missing, "split": "validation",
        "theta_file": rel_path(theta_path), "theta_kind": "parity" if tfile.get("parity") else theta_kind,
        "baseline_mean_CTFI_frozen": base_frozen,
        "theta_methods": tfile.get("methods"), "theta_frozen": bool(tfile.get("frozen")),
        "baseline": args.baseline, "baseline_seeds": base_seeds,
        "baseline_tag": args.baseline_tag, "tol": args.tol,
        "rule": "highest mean CTFI over scenarios with energy and latency <= (1 + tol) x NG-SAC-M "
                "in every scenario, validation seeds 100-109; ties -> smaller beta",
        "baseline_scenarios": base_rows,
        "results": {fmt(b): r for b, r in results.items()}}, indent=2))
    print(f"Saved {out}")
    return chosen, results


if __name__ == "__main__":
    main()
