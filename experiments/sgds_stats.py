"""Final statistics for SGDS on the test2 split (plan section 3 statistics, D5; criteria fixed before running).

Moved from shap_shield/stats.py (refactor, Nov 18); same tests and criteria, new folder (results/sev/sgds/).
Reads one or more per_run_<tag>.csv files written by experiments.sgds_run (same split), and writes
final_summary.csv (mean +- std over seed means), final_tests.csv and final_criteria.csv.

Tests (two-sided, alpha 0.05, Holm-Bonferroni within each family x metric over the 4 scenarios + overall):
  primary   Welch t-test on seed means (D5, as experiments/analyze.py).
  secondary paired Wilcoxon signed-rank on runs, for pairs that see the SAME shifts: SGDS vs its own base
            policy and vs its ablations (same base seed and eval seed). Other methods: Welch on runs.
Families: (a) SGDS vs NG-SAC-M; (b) SGDS vs the other methods (static penalty, ours_act, ours_act_q,
priority rule, v1_act, v2_act; all trained seeds); (c) SGDS vs its ablations (rescue, minimal, uniform, random,
speed); (v) screen variants (100-episode runs, label "(<n>ep)", e.g. ours_act_q_con): reported, own family.
Criteria (README "Success criteria", plan section 5; fixed before running): D_U and CTFI (noinv, D17 primary for test2) significantly
higher than NG-SAC-M; energy and latency within +10 %; device and patient guardrails no more than 5 %
below NG-SAC-M; checked per scenario.

  python -m experiments.sgds_stats --tags test2_r30_final test2_r30_base
"""
import argparse
import json

import numpy as np
import pandas as pd
from scipy import stats

from env import load_config
from experiments.analyze import holm, welch
from experiments.sgds_run import CONFIG, TARGETS, paths, seed_level
from fairness.metrics import CLASSES, ctfi

METRICS = ["D_U", "D_A", "D_I", "MDR", "CTFI_noinv", "CTFI_frozen", "energy", "latency",
           "guard_device", "guard_patient"]
FINAL, BASE = "SGDS-final", "NG-SAC-M"
ABLATIONS = ("SGDS-rescue", "SGDS-minimal", "SGDS-uniform", "SGDS-random", "SGDS-speed")


def add_run_ctfi(pr, thetas):
    """Run-level CTFI under every target set (secondary tests, D5)."""
    for name, th in thetas.items():
        pr[f"CTFI_{name}"] = [ctfi({k: r[f"D_{k[0]}"] for k in CLASSES}, th[r["scenario"]])[0]
                              for _, r in pr.iterrows()]
    return pr


def with_overall(df, keys):
    """Append scenario 'all' = mean over the 4 scenarios per keys (seed or seed+run)."""
    allrow = df.groupby(keys).mean(numeric_only=True).reset_index()
    allrow["scenario"] = "all"
    return pd.concat([df, allrow], ignore_index=True)


def paired(a, b):
    """Paired Wilcoxon signed-rank p-value (same base seed and eval seed); nan when all differences are 0."""
    d = np.asarray(a, float) - np.asarray(b, float)
    if len(d) < 2 or np.allclose(d, 0):
        return float("nan")
    return float(stats.wilcoxon(a, b).pvalue)


def family_of(m):
    """a = NG-SAC-M, c = SGDS ablations, v = unfinished screen variants ("(100ep)"), b = other methods."""
    if m == BASE:
        return "a"
    if m in ABLATIONS or m.startswith("SGDS-"):
        return "c"
    return "v" if m.endswith("ep)") else "b"


def main(argv=None):
    """Summary, tests and criteria from per_run_<tag>.csv files (module docstring)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--tags", nargs="+", required=True, help="e.g. test2_r30_final test2_r30_base")
    ap.add_argument("--final", default=FINAL)
    args = ap.parse_args(argv)
    SEV, OUT = paths(load_config(args.config))
    thetas = {n: json.loads((SEV / f).read_text())["theta"] for n, f in TARGETS.items()}
    pr = pd.concat([pd.read_csv(OUT / f"per_run_{t}.csv") for t in args.tags], ignore_index=True)
    pr = pr.drop_duplicates(["method", "seed", "scenario", "run"])
    pr = add_run_ctfi(pr, thetas)
    sm = seed_level(pr.drop(columns=[c for c in pr if c.startswith("CTFI_")]), thetas)
    sm_all = with_overall(sm, ["method", "seed"])
    pr_all = with_overall(pr, ["method", "seed", "run"])

    summ = sm_all.groupby(["method", "scenario"])[METRICS + ["inversions"]].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.reset_index()
    summ.insert(2, "n_seeds", summ.apply(lambda r: sm_all[(sm_all["method"] == r["method"])
                                                         & (sm_all["scenario"] == r["scenario"])]["seed"].nunique(), axis=1))
    base = sm_all[sm_all["method"] == BASE].groupby("scenario")[["energy", "latency", "guard_device",
                                                                  "guard_patient"]].mean()
    for c in ("energy", "latency", "guard_device", "guard_patient"):
        summ[f"{c}_ratio"] = summ[f"{c}_mean"] / summ["scenario"].map(base[c])
    summ.to_csv(OUT / "final_summary.csv", index=False)

    rows = []
    for other in sorted(set(sm["method"]) - {args.final}):
        for metric in METRICS:
            for sc in ["Normal", "FluOutbreak", "COVIDWave", "MassCasualty", "all"]:
                a = sm_all[(sm_all["method"] == args.final) & (sm_all["scenario"] == sc)].set_index("seed")[metric]
                b = sm_all[(sm_all["method"] == other) & (sm_all["scenario"] == sc)].set_index("seed")[metric]
                _, p_seed = welch(a.values, b.values)
                ra = pr_all[(pr_all["method"] == args.final) & (pr_all["scenario"] == sc)]
                rb = pr_all[(pr_all["method"] == other) & (pr_all["scenario"] == sc)]
                same = (set(ra["seed"]) == set(rb["seed"])
                        and (other == BASE or (other.startswith("SGDS-") and "@" not in other)))
                if same:
                    j = ra.merge(rb, on=["seed", "run"], suffixes=("_a", "_b"))
                    p_run, run_test = paired(j[f"{metric}_a"], j[f"{metric}_b"]), "wilcoxon paired"
                else:
                    p_run, run_test = welch(ra[metric].values, rb[metric].values)[1], "welch runs"
                rows.append({"family": family_of(other), "vs": other, "metric": metric, "scenario": sc,
                             "final_mean": a.mean(), "other_mean": b.mean(), "diff": a.mean() - b.mean(),
                             "n_seeds": (len(a), len(b)), "p_seed": p_seed, "p_run": p_run,
                             "run_test": run_test})
    tests = pd.DataFrame(rows)
    for col in ("p_seed", "p_run"):
        tests[f"{col}_holm"] = np.nan
        for _, idx in tests.groupby(["family", "vs", "metric"]).groups.items():
            tests.loc[idx, f"{col}_holm"] = holm(tests.loc[idx, col].values)
    tests.to_csv(OUT / "final_tests.csv", index=False)

    crit = []
    t = tests[tests["vs"] == BASE].set_index(["metric", "scenario"])
    s = summ[summ["method"] == args.final].set_index("scenario")
    for sc in ["Normal", "FluOutbreak", "COVIDWave", "MassCasualty", "all"]:
        def up(metric):
            r = t.loc[(metric, sc)]
            return bool(r["diff"] > 0 and r["p_seed_holm"] < 0.05), bool(r["diff"] > 0 and r["p_run_holm"] < 0.05)
        du, ct = up("D_U"), up("CTFI_noinv")
        crit.append({"scenario": sc, "D_U_up_seed": du[0], "D_U_up_run": du[1], "CTFI_up_seed": ct[0],
                     "CTFI_up_run": ct[1], "energy_ratio": s.loc[sc, "energy_ratio"],
                     "latency_ratio": s.loc[sc, "latency_ratio"],
                     "guard_device_ratio": s.loc[sc, "guard_device_ratio"],
                     "guard_patient_ratio": s.loc[sc, "guard_patient_ratio"],
                     "energy_ok": bool(s.loc[sc, "energy_ratio"] <= 1.10),
                     "latency_ok": bool(s.loc[sc, "latency_ratio"] <= 1.10),
                     "guards_ok": bool(min(s.loc[sc, "guard_device_ratio"], s.loc[sc, "guard_patient_ratio"]) >= 0.95)})
    crit = pd.DataFrame(crit)
    crit.to_csv(OUT / "final_criteria.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    print(crit.round(3).to_string(index=False))
    key = tests[(tests["scenario"] == "all") & tests["metric"].isin(["D_U", "CTFI_noinv", "energy", "latency"])]
    print(key[["family", "vs", "metric", "final_mean", "other_mean", "p_seed_holm", "p_run_holm"]]
          .round(4).to_string(index=False))
    print(f"\nSaved final_summary.csv, final_tests.csv, final_criteria.csv in {OUT}")


if __name__ == "__main__":
    main()
