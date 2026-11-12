"""Step 2h: choose patients.severity_scope (both / offload) by a fixed rule (D10).

Rule (fixed by Aya before running, Step 2h): for each variant, the mean absolute relative
error (MARE) against [9]'s 7 reported Normal-scenario numbers; the smaller MARE wins.
  No Offloading  MDR 31.9 %, Urgent 33.8 %                  [9] Table 13
  priority rule  MDR 42.4 %, Urgent 76.5 %, latency 0.768 s  [9] Tables 6, 13
  NG-SAC-M proxy Urgent 39.7 %, latency 0.62 s               [9] Tables 6, 13
MARE = mean over the 7 of |ours - [9]| / [9].

Our numbers come from the Parquet logs of run_baselines only (Normal scenario, per-run
metrics then the mean over runs, as in baseline_summary.csv). The decision uses the
validation split (seeds 100-109; ours: like the beta choice, a modelling choice should not
use the evaluation seeds); the eval split (seeds 42-71) is reported next to it as a check.
The proxy's Urgent rate and latency are fit targets on the calibration seeds 1000-1009,
so on these splits they are out-of-sample.

Run:  python -m experiments.compare_scope --configs configs/sev_both.yaml configs/sev.yaml
(Step 2h ran it as configs/sev.yaml [then scope both] vs configs/sev_offload.yaml; offload won,
so sev.yaml now has scope offload and the old sev setting is configs/sev_both.yaml.)
Output: results/scope_comparison.json
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from env.config import RESULTS, load_config, results_dir
from experiments.runner import log_name
from fairness import summarize

# (policy log prefix, metric column, [9] value, label)
REFERENCE = [
    ("no_offloading", "MDR", 0.319, "No Offloading MDR"),
    ("no_offloading", "D_U", 0.338, "No Offloading Urgent"),
    ("priority_rule", "MDR", 0.424, "Priority rule MDR"),
    ("priority_rule", "D_U", 0.765, "Priority rule Urgent"),
    ("priority_rule", "latency", 0.768, "Priority rule latency (s)"),
    ("ngsac_proxy", "D_U", 0.397, "Proxy Urgent"),
    ("ngsac_proxy", "latency", 0.62, "Proxy latency (s)"),
]


def normal_means(logdir, split):
    """Mean over runs of the per-run metrics of each policy's Normal log (ours, from Parquet)."""
    out = {}
    for pol in sorted({r[0] for r in REFERENCE}):
        path = Path(logdir) / log_name(f"{pol}_seed0", "Normal", split)
        if not path.exists():
            raise SystemExit(f"missing {path}: run experiments.run_baselines for this setting and split")
        out[pol] = summarize(pd.read_parquet(path)).mean(numeric_only=True).to_dict()
    return out


def mare(means):
    """Per-number relative errors and their mean (the Step 2h rule)."""
    rows = []
    for pol, col, ref, label in REFERENCE:
        ours = float(means[pol][col])
        rows.append({"label": label, "ref_9": ref, "ours": ours, "rel_err": abs(ours - ref) / ref})
    return rows, sum(r["rel_err"] for r in rows) / len(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["configs/sev_both.yaml", "configs/sev.yaml"])
    ap.add_argument("--decide-on", default="validation", choices=["validation", "eval"])
    ap.add_argument("--out", default=None, help="default results/scope_comparison.json")
    args = ap.parse_args(argv)

    result = {"rule": "smallest MARE over [9]'s 7 Normal numbers", "decided_on": args.decide_on,
              "variants": {}}
    for path in args.configs:
        cfg = load_config(path)
        name = f"{cfg['setting']} (scope {cfg['patients']['severity_scope']})"
        v = {"config": path, "setting": cfg["setting"], "severity_scope": cfg["patients"]["severity_scope"],
             "severity_a": cfg["patients"]["severity_a"], "l_loc": cfg["latency"]["l_loc"],
             "l_off": cfg["latency"]["l_off"]}
        for split in ("validation", "eval"):
            rows, m = mare(normal_means(results_dir(cfg) / "logs", split))
            v[split] = {"rows": rows, "MARE": m}
        result["variants"][name] = v

    names = list(result["variants"])
    print(f"{'[9] Normal number':<28s}{'[9]':>8s}" + "".join(f"{n:>34s}" for n in names))
    for i, (_, _, ref, label) in enumerate(REFERENCE):
        cells = "".join(f"{result['variants'][n][args.decide_on]['rows'][i]['ours']:>20.3f}"
                        f"  (err {result['variants'][n][args.decide_on]['rows'][i]['rel_err']:5.1%})"
                        for n in names)
        print(f"{label:<28s}{ref:>8.3f}{cells}")
    for split in ("validation", "eval"):
        print(f"MARE ({split:<10s})" + " " * 25 + "".join(
            f"{result['variants'][n][split]['MARE']:>34.1%}" for n in names))
    winner = min(names, key=lambda n: result["variants"][n][args.decide_on]["MARE"])
    result["winner"] = winner
    result["winner_scope"] = result["variants"][winner]["severity_scope"]
    print(f"\nWinner (MARE on {args.decide_on}): {winner}")

    out = Path(args.out) if args.out else RESULTS / "scope_comparison.json"
    out.write_text(json.dumps(result, indent=2))
    print(f"Saved {out}")
    return result


if __name__ == "__main__":
    main()
