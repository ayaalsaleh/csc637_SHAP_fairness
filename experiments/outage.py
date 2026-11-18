"""D21 ServerOutage: pre-registered, unseen stress test of existing models (ours, Nov 18). No training, no tuning.

D21 (fixed before any result): "unseen stress test: server 1 down for steps 167-333 of the shift; tasks sent to
it while down are undelivered; its observed load ratio is 1.0 while down; class mixes of Normal and MassCasualty;
evaluated on test2 seeds 200-229 with trained models and validation-chosen settings, no retraining or retuning".

Scenarios "Normal+Outage" and "MassCasualty+Outage" = the class mix and arrivals of Normal / MassCasualty plus
the outage of configs/sev.yaml `outage:` (env/hospital_env.py split_scenario; opt-in, every other scenario is
unchanged). Methods (all trained seeds): NG-SAC-M (0-4), static_penalty_b0.2 (0-4), ours_act_b0.2 (0-4), the
priority rule, SGDS-final / SGDS-random / SGDS-speed over NG-SAC-M (0-4). SGDS keeps its completion-time model
(results/sev/sgds/latency_model.json, NOT refitted), refs and settings (configs/sev.yaml sgds:); its targets and
E_ref/L_ref are those of the matching base scenario (BaseScenario wrapper; the policies are not changed).

Without-outage numbers: the saved test2 per-run files (sgds/per_run_test2_r30_final.csv, _compare.csv). The
sgds group also re-runs SGDS on Normal and MassCasualty, for the per-scenario override rate without the outage
and as a reproduction check of those saved files (reported by --analyze).

  python -m experiments.outage --group ngsac                 (NG-SAC-M seeds 0-4)
  python -m experiments.outage --group sgds --seeds 0 1      (SGDS variants; split by seeds to run in parallel)
  python -m experiments.outage --group compare               (static penalty, ours_act, priority rule)
  python -m experiments.outage --analyze                     (summary, tests, figure input; seconds)
Outputs in results/sev/outage/: parts/ (per-run rows and shield counters of each group run), per_run.csv,
seed_level.csv, summary.csv, tests.csv, shield_stats.csv, config.json.

Tests (two-sided, alpha 0.05; Holm-Bonferroni within comparison x method x metric over the 2 scenarios, as
experiments/sgds_stats.py): Welch t-test on seed means (D5); paired Wilcoxon signed-rank on shifts.
  vs_ngsac     method vs NG-SAC-M in the same outage scenario. Pairs = (training seed, eval seed) when both
               have the same seeds (SGDS on NG-SAC-M seed s sees exactly NG-SAC-M's shifts; static penalty and
               ours_act seed s use the same eval seeds), else eval seed with the method's mean over its seeds.
  vs_no_outage method with vs without the outage (same model, same eval seed, same arrivals; pairs (seed, run)).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from agents.rules import PriorityRule
from env import load_config
from env.hospital_env import split_scenario
from experiments.analyze import holm, welch
from experiments.runner import SPLITS, evaluate
from experiments.sgds_run import CONFIG, load_agent, load_inputs, make_policy, paths, per_run, shield_settings
from experiments.sgds_stats import paired
from fairness.metrics import CLASSES, ctfi, inversions

OUT_SCEN = ("Normal+Outage", "MassCasualty+Outage")          # D21
BASE_SCEN = tuple(split_scenario(s)[0] for s in OUT_SCEN)    # Normal, MassCasualty
SEEDS = (0, 1, 2, 3, 4)                                      # all trained seeds (D20 test2 protocol)
COMPARE = ("static_penalty_b0.2", "ours_act_b0.2")           # D20 test2 competitors (validation-chosen beta)
SGDS_VARIANTS = ("final", "random", "speed")                 # SGDS + its two SHAP ablations (D20)
METHODS = ["NG-SAC-M", "priority_rule", "static_penalty_b0.2", "ours_act_b0.2",
           "SGDS-final", "SGDS-random", "SGDS-speed"]
SAVED = ("per_run_test2_r30_final.csv", "per_run_test2_r30_compare.csv")   # without-outage test2 runs
METRICS = ["D_I", "D_A", "D_U", "MDR", "CTFI_noinv", "energy", "latency", "guard_device", "guard_patient"]


class BaseScenario:
    """Policy wrapper (ours, D21): gives the policy the BASE scenario name at start_shift ("Normal+Outage" ->
    "Normal"), so SGDS uses its Normal targets and E_ref/L_ref unchanged; everything else is the policy's own."""

    def __init__(self, policy):
        self.policy = policy

    def __getattr__(self, name):
        return getattr(self.policy, name)

    def start_shift(self, scenario):
        if hasattr(self.policy, "start_shift"):
            self.policy.start_shift(split_scenario(scenario)[0])


def outage_cols(logs, cfg):
    """Per shift (ours, D21 diagnostics): outage_drop_pct = % of messages lost at the down server; srv1_pct_down
    = % of messages in the outage window sent to that server."""
    o = cfg["outage"]
    rows = []
    for (m, s, sc, r), g in logs.groupby(["method", "seed", "scenario", "run"]):
        win = g[(g["step"] >= o["start"]) & (g["step"] <= o["end"])]
        rows.append({"method": m, "seed": s, "scenario": sc, "run": r,
                     "outage_drop_pct": 100 * (g["failure_reason"] == "outage").mean(),
                     "srv1_pct_down": 100 * (win["action"] == o["server"]).mean()})
    return pd.DataFrame(rows)


def run_group(args, cfg):
    """Evaluate one group on the outage scenarios (test2 seeds); write parts/per_run_<part>.csv (+ shield)."""
    sev, sg = paths(cfg)
    out = sev / "outage" / "parts"
    out.mkdir(parents=True, exist_ok=True)
    seeds = SPLITS["test2"][: args.runs]
    inp = load_inputs(cfg) if args.group == "sgds" else None     # existing model and refs, never refitted
    st = shield_settings(argparse.Namespace(), cfg) if args.group == "sgds" else None
    rows, stats, t0 = [], [], time.time()

    def one(pol, scen, train_seed):
        logs = evaluate(BaseScenario(pol), scenarios=scen, seeds=seeds, cfg=cfg, train_seed=train_seed)
        pr = per_run(logs).merge(outage_cols(logs, cfg), on=["method", "seed", "scenario", "run"])
        rows.append(pr)
        print(f"  {pol.name} seed {train_seed} {'/'.join(scen)} done ({time.time() - t0:.0f}s)", flush=True)

    if args.group == "compare":
        one(PriorityRule(), OUT_SCEN, 0)
    for s in args.seeds:
        if args.group == "ngsac":
            agent, _ = load_agent(cfg, sev / "runs" / f"ngsac_m_seed{s}")
            agent.name = "NG-SAC-M"
            one(agent, OUT_SCEN, s)
        elif args.group == "compare":
            for prefix in COMPARE:
                rd = sev / "runs" / f"{prefix}_seed{s}"
                if not (rd / "model.pt").exists():
                    print(f"  skip {rd.name}: no model.pt")
                    continue
                agent, _ = load_agent(cfg, rd)
                agent.name = prefix
                one(agent, OUT_SCEN, s)
        else:
            base, _ = load_agent(cfg, sev / "runs" / f"ngsac_m_seed{s}")
            for v in SGDS_VARIANTS:
                for sc in OUT_SCEN + BASE_SCEN:         # one policy per scenario -> per-scenario counters
                    pol = make_policy(base, inp, cfg, v, None, noise=0.0, noise_seed=s, **st)
                    pol.name = f"SGDS-{v}"
                    one(pol, (sc,), s)
                    stats.append({"method": pol.name, "seed": s, "scenario": sc, **pol.stats})
    part = f"{args.group}_s{''.join(map(str, args.seeds))}"
    pd.concat(rows, ignore_index=True).to_csv(out / f"per_run_{part}.csv", index=False)
    if stats:
        pd.DataFrame(stats).to_csv(out / f"shield_{part}.csv", index=False)
    print(f"Saved {out / f'per_run_{part}.csv'} ({time.time() - t0:.0f}s)")


def seed_table(pr, theta):
    """Seed means per (method, seed, scenario); CTFI_noinv from the mean D_k with the BASE scenario's targets."""
    sm = pr.groupby(["method", "seed", "scenario"]).mean(numeric_only=True).drop(columns="run").reset_index()
    dk = lambda r: {k: r[f"D_{k[0]}"] for k in CLASSES}
    sm["CTFI_noinv"] = [ctfi(dk(r), theta[split_scenario(r["scenario"])[0]])[0] for _, r in sm.iterrows()]
    sm["inversions"] = [inversions(dk(r)) for _, r in sm.iterrows()]
    return sm


def analyze(cfg):
    """Combine the parts with the saved without-outage runs; write summary, tests, seed_level, per_run."""
    sev, sg = paths(cfg)
    od = sev / "outage"
    theta = json.loads((sev / "theta_noinv.json").read_text())["theta"]          # D17
    parts = sorted((od / "parts").glob("per_run_*.csv"))
    new = pd.concat([pd.read_csv(f) for f in parts], ignore_index=True)
    new = new.drop_duplicates(["method", "seed", "scenario", "run"])
    saved = pd.concat([pd.read_csv(sg / f) for f in SAVED], ignore_index=True)
    saved = saved[saved["method"].isin(METHODS) & saved["scenario"].isin(BASE_SCEN)]
    saved = saved.drop_duplicates(["method", "seed", "scenario", "run"])

    # reproduction check: SGDS re-run without the outage vs the saved test2 file (same code path, outage off)
    rerun = new[new["scenario"].isin(BASE_SCEN)]
    j = rerun.merge(saved, on=["method", "seed", "scenario", "run"], suffixes=("_new", "_saved"))
    cols = ["D_I", "D_A", "D_U", "MDR", "energy", "latency", "local_pct", "guard_device", "guard_patient"]
    repro = {"rows_compared": int(len(j)), "rows_rerun": int(len(rerun)),
             "max_abs_diff": float(max(np.nanmax(np.abs(j[f"{c}_new"] - j[f"{c}_saved"])) for c in cols))
             if len(j) else None}

    pr = pd.concat([new[new["scenario"].isin(OUT_SCEN)], saved], ignore_index=True)
    pr["base_scenario"] = [split_scenario(s)[0] for s in pr["scenario"]]
    pr["outage"] = pr["scenario"].isin(OUT_SCEN)
    pr["CTFI_noinv"] = [ctfi({k: r[f"D_{k[0]}"] for k in CLASSES}, theta[r["base_scenario"]])[0]
                        for _, r in pr.iterrows()]           # per-shift CTFI, for the run-level tests only
    pr.to_csv(od / "per_run.csv", index=False)
    sm = seed_table(pr.drop(columns=["CTFI_noinv", "base_scenario", "outage"]), theta)
    sm["base_scenario"] = [split_scenario(s)[0] for s in sm["scenario"]]
    sm["outage"] = sm["scenario"].isin(OUT_SCEN)
    sm.to_csv(od / "seed_level.csv", index=False)

    sh = pd.concat([pd.read_csv(f) for f in sorted((od / "parts").glob("shield_*.csv"))], ignore_index=True)
    sh = sh.drop_duplicates(["method", "seed", "scenario"])
    sh.to_csv(od / "shield_stats.csv", index=False)
    sh["override_pct"] = 100 * sh["overrides"] / sh["messages"]
    ovr = sh.groupby(["method", "scenario"])["override_pct"].mean()

    # summary: means over seeds; ratios vs NG-SAC-M (mean over its seeds) in the SAME scenario
    ref = sm[sm["method"] == "NG-SAC-M"].groupby("scenario")[["energy", "latency", "guard_device",
                                                              "guard_patient"]].mean()
    for c in ref:
        sm[f"{c}_ratio"] = sm[c] / sm["scenario"].map(ref[c])
    keep = ["D_I", "D_A", "D_U", "MDR", "CTFI_noinv", "inversions", "energy_ratio", "latency_ratio",
            "guard_device", "guard_patient", "guard_device_ratio", "guard_patient_ratio", "energy", "latency",
            "local_pct", "outage_drop_pct", "srv1_pct_down"]
    g = sm.groupby(["method", "scenario"])
    summ = g[keep].mean()
    for c in ("D_U", "MDR", "CTFI_noinv"):
        summ[f"{c}_std"] = g[c].std()
    summ["n_seeds"] = g["seed"].nunique()
    summ["override_pct"] = ovr.reindex(summ.index)
    summ = summ.reset_index()
    summ["base_scenario"] = [split_scenario(s)[0] for s in summ["scenario"]]
    summ["outage"] = summ["scenario"].isin(OUT_SCEN)
    # change vs the same method without the outage (outage rows; energy/latency as relative change)
    nb = summ[~summ["outage"]].set_index(["method", "base_scenario"])
    key = list(zip(summ["method"], summ["base_scenario"]))
    for c in ("D_I", "D_A", "D_U", "MDR", "CTFI_noinv", "inversions", "guard_device", "guard_patient",
              "override_pct"):
        summ[f"d_{c}"] = np.where(summ["outage"], summ[c].values - nb[c].reindex(key).values, np.nan)
    for c in ("energy", "latency"):
        summ[f"d_{c}_rel"] = np.where(summ["outage"], summ[c].values / nb[c].reindex(key).values - 1, np.nan)
    summ["method"] = pd.Categorical(summ["method"], METHODS, ordered=True)
    summ = summ.sort_values(["outage", "base_scenario", "method"], ascending=[False, False, True])
    summ.to_csv(od / "summary.csv", index=False)

    tests = []
    for m in METHODS:
        for metric in METRICS:
            for sc in OUT_SCEN:
                b = split_scenario(sc)[0]
                comps = [] if m == "NG-SAC-M" else [("vs_ngsac", sc, "NG-SAC-M", sc)]
                comps.append(("vs_no_outage", sc, m, b))
                for comp, sa, mb, sb in comps:
                    xa = sm[(sm.method == m) & (sm.scenario == sa)].set_index("seed")[metric]
                    xb = sm[(sm.method == mb) & (sm.scenario == sb)].set_index("seed")[metric]
                    _, p_seed = welch(xa.values, xb.values) if min(len(xa), len(xb)) > 1 else (np.nan, np.nan)
                    ra = pr[(pr.method == m) & (pr.scenario == sa)]
                    rb = pr[(pr.method == mb) & (pr.scenario == sb)]
                    if set(ra["seed"]) == set(rb["seed"]):
                        jj, pairing = ra.merge(rb, on=["seed", "run"], suffixes=("_a", "_b")), "seed+run"
                    else:
                        ma, mb_ = (x.groupby("run")[metric].mean().rename(metric).reset_index() for x in (ra, rb))
                        jj, pairing = ma.merge(mb_, on="run", suffixes=("_a", "_b")), "run (seed mean)"
                    tests.append({"comparison": comp, "method": m, "vs": f"{mb} @ {sb}", "metric": metric,
                                  "scenario": sc, "mean": xa.mean(), "other_mean": xb.mean(),
                                  "diff": xa.mean() - xb.mean(), "n_seeds": f"{len(xa)}/{len(xb)}",
                                  "p_seed": p_seed, "n_pairs": len(jj), "pairing": pairing,
                                  "p_run": paired(jj[f"{metric}_a"], jj[f"{metric}_b"])})
    tests = pd.DataFrame(tests)
    for col in ("p_seed", "p_run"):
        tests[f"{col}_holm"] = np.nan
        for _, idx in tests.groupby(["comparison", "method", "metric"]).groups.items():
            p = tests.loc[idx, col].values
            ok = ~np.isnan(p)
            if ok.any():
                h = np.full(len(p), np.nan)
                h[ok] = holm(p[ok])
                tests.loc[idx, f"{col}_holm"] = h
    tests.to_csv(od / "tests.csv", index=False)
    (od / "config.json").write_text(json.dumps({
        "decision": "D21", "outage": cfg["outage"], "scenarios": list(OUT_SCEN), "split": "test2",
        "eval_seeds": list(SPLITS["test2"]), "theta": "theta_noinv.json (base scenario)",
        "sgds_settings": shield_settings(argparse.Namespace(), cfg), "parts": [f.name for f in parts],
        "without_outage_from": list(SAVED), "reproduction_check": repro}, indent=2))
    return summ, tests, repro


def print_summary(summ, tests, repro):
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    cols = ["method", "n_seeds", "D_I", "D_A", "D_U", "MDR", "CTFI_noinv", "inversions", "energy_ratio",
            "latency_ratio", "guard_device_ratio", "guard_patient_ratio", "override_pct", "outage_drop_pct"]
    dcols = ["method", "d_D_I", "d_D_A", "d_D_U", "d_MDR", "d_CTFI_noinv", "d_energy_rel", "d_latency_rel",
             "d_override_pct"]
    for sc in OUT_SCEN:
        s = summ[summ["scenario"] == sc]
        print(f"\n=== {sc} (test2, 30 shifts per seed; ratios vs NG-SAC-M in {sc}) ===")
        print(s[cols].round(3).to_string(index=False))
        print(f"--- change vs the same method in {split_scenario(sc)[0]} (no outage) ---")
        print(s[dcols].round(3).to_string(index=False))
    t = tests[tests["metric"].isin(["D_U", "CTFI_noinv"])]
    print("\n=== Tests (Holm within comparison x method x metric over the 2 scenarios) ===")
    print(t[["comparison", "method", "metric", "scenario", "diff", "p_seed_holm", "p_run_holm", "pairing"]]
          .round(4).to_string(index=False))
    print(f"\nReproduction check (SGDS re-run without outage vs saved test2 files): {repro}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--group", choices=["ngsac", "sgds", "compare"])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--runs", type=int, default=30, help="test2 shifts (default all 30)")
    ap.add_argument("--analyze", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if not cfg.get("outage"):
        raise SystemExit("the config has no outage: section (D21)")
    if args.group:
        run_group(args, cfg)
    if args.analyze:
        print_summary(*analyze(cfg))


if __name__ == "__main__":
    main()
