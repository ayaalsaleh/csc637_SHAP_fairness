"""Choose beta for a reward add-on method on the validation seeds (plan section 13).

Rule (plan section 13, Step C; same rule for beta_s, our beta and V1-V3): among the beta
grid, pick the beta with the highest CTFI (mean over the 4 scenarios) whose energy
and latency are within +10 % of NG-SAC-M in every scenario, all on validation seeds
100-109. Ties go to the smaller beta (ours: the weaker intervention).

Everything is read from the validation Parquet logs (*_val.parquet):
  candidates  <method>_b<beta>_seed<seed>_<scenario>_val.parquet  (experiments.evaluate --split validation)
  NG-SAC-M    <baseline>_seed<s>[_<tag>]_<scenario>_val.parquet    (default ngsac_m = all its seeds)
Per scenario: D_k, energy and latency are per-run values (fairness.summarize) averaged
over the runs, as in eval_summary_val.csv; CTFI is computed from the mean D_k against
the theta file (ours: same class-level means as theta itself). Step 3a: the NG-SAC-M
energy/latency reference (and its CTFI row) is the mean over its seeds of the seed means,
and theta defaults to the frozen <results>/theta.json (D11). The same grid and rule serve
static_penalty, ours and V1-V3 (D12).

Run:
  python -m experiments.select_beta --config configs/sev.yaml --method static_penalty
  python -m experiments.select_beta --config configs/sev.yaml --method ours
  python -m experiments.select_beta --config configs/sev.yaml --method ours_ctrl   (D13)
Saves <results>/beta_<method>.json (results/ or results/sev/) and prints a table.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from env import load_config
from env.config import results_dir
from experiments.runner import SCENARIOS, log_name
from experiments.theta import find_logs
from experiments.train import run_name
from fairness.metrics import CLASSES, ctfi, summarize

KEYS = ("D_I", "D_A", "D_U", "energy", "latency")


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
    """NG-SAC-M reference (Step 3a): scenario_means averaged over the seeds of `spec`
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
    ap.add_argument("--method", required=True, help="e.g. static_penalty (later our method, V1-V3)")
    ap.add_argument("--theta", default=None,
                    help="theta JSON (default: the frozen <results>/theta.json, D11)")
    ap.add_argument("--seed", type=int, default=0, help="training seed of the beta runs")
    ap.add_argument("--betas", type=float, nargs="+", default=None,
                    help="default: config static_penalty.beta_grid (0.05 0.1 0.2 0.5)")
    ap.add_argument("--baseline", default="ngsac_m",
                    help="NG-SAC-M log prefix: ngsac_m = mean over all its seeds (Step 3a), ngsac_m_seed0 = one")
    ap.add_argument("--baseline-tag", default=None,
                    help="snapshot tag of the NG-SAC-M logs, e.g. ep100 (same training length)")
    ap.add_argument("--tol", type=float, default=0.10, help="energy/latency margin (plan: +10 %%)")
    ap.add_argument("--out", default=None, help="default: <results>/beta_<method>.json")
    ap.add_argument("--config", default=None,
                    help="config file, e.g. configs/sev.yaml (default configs/default.yaml = base setting; "
                         "outputs go to that setting's results folder; ours, Step 2g)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    res_dir = results_dir(cfg)          # Step 2g: logs and output of the config's setting
    logdir = Path(logdir) if logdir else res_dir / "logs"
    betas = args.betas or cfg["static_penalty"]["beta_grid"]
    theta_path = Path(args.theta) if args.theta else res_dir / "theta.json"
    if not theta_path.exists():
        raise SystemExit(f"no theta file {theta_path}; freeze it first (experiments.theta --freeze)")
    tfile = json.loads(theta_path.read_text())
    theta = tfile["theta"]
    if not tfile.get("frozen"):
        print(f"Note: {theta_path} is not a frozen D11 theta file")
    if tfile.get("split", "validation") != "validation":
        print(f"Note: {theta_path} was computed on the {tfile['split']} split, not validation")
    base, base_seeds = baseline_means(args.baseline, logdir, args.baseline_tag)
    if base is None:
        raise SystemExit(f"missing validation logs for NG-SAC-M ({args.baseline}"
                         f"{'_' + args.baseline_tag if args.baseline_tag else ''}) in {logdir}")
    candidates, missing = {}, []
    for b in betas:
        m = scenario_means(run_name(args.method, args.seed, b), logdir)
        if m is None:
            missing.append(b)
        else:
            candidates[b] = m
    if missing:
        print(f"Not run yet (no validation logs), left out: beta {missing}")
    if not candidates:
        raise SystemExit("no beta run has validation logs yet")
    chosen, results = select(candidates, base, theta, args.tol)

    # table: NG-SAC-M reference, then each beta
    base_rows = evaluate_candidate(base, base, theta, args.tol)
    table = [{"beta": "ngsac_m", **r} for r in base_rows]
    for b, r in results.items():
        table += [{"beta": b, **x} for x in r["scenarios"]]
    df = pd.DataFrame(table)[["beta", "scenario", "CTFI", "q_I", "q_A", "q_U", "D_U",
                              "energy_ratio", "latency_ratio", "within"]]
    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", lambda x: f"{x:.3f}")
    print(df.to_string(index=False))
    print(f"\nNG-SAC-M mean CTFI {np.mean([r['CTFI'] for r in base_rows]):.3f}")
    for b, r in results.items():
        print(f"beta {b:g}: mean CTFI {r['mean_CTFI']:.3f}  "
              f"{'within +' + format(args.tol, '.0%') if r['feasible'] else 'outside the margin'}")
    print(f"Chosen beta for {args.method}: {chosen if chosen is not None else 'none (no beta within the margin)'}")

    out = Path(args.out) if args.out else res_dir / f"beta_{args.method}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "method": args.method, "setting": cfg.get("setting", "base"), "chosen_beta": chosen, "seed": args.seed, "grid": list(betas),
        "missing": missing, "split": "validation", "theta_file": str(theta_path),
        "theta_methods": tfile.get("methods"), "theta_frozen": bool(tfile.get("frozen")),
        "baseline": args.baseline, "baseline_seeds": base_seeds,
        "baseline_tag": args.baseline_tag, "tol": args.tol,
        "rule": "highest mean CTFI over scenarios with energy and latency <= (1 + tol) x NG-SAC-M "
                "in every scenario, validation seeds 100-109; ties -> smaller beta (plan section 13)",
        "baseline_scenarios": base_rows,
        "results": {f"{b:g}": r for b, r in results.items()}}, indent=2))
    print(f"Saved {out}")
    return chosen, results


if __name__ == "__main__":
    main()
