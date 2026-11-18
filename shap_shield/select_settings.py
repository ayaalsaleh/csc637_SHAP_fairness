"""Choose SGDS's two settings on the VALIDATION split only (seeds 100-109), with the plan's beta rule.

Rule (plan section 13, as experiments/select_beta.py, fixed before the test2 run): among the grid, keep
the points whose energy and latency are within +10 % of NG-SAC-M and whose device and patient guardrails
are no more than 5 % below NG-SAC-M, in EVERY scenario (mean over NG-SAC-M seeds 0-2, 10 runs each); pick
the highest mean CTFI under the noinv targets (D17, primary for test2); ties -> the weaker intervention
(larger rho_min, then smaller budget). The window (200), trigger targets (noinv), margin (0.02 s) and
min_count (10) are fixed, not tuned.

Grid: rho_min in {0.3, 0.5, 0.7} (which servers SHAP marks as critical), budget in {1.05, 1.08, 1.10}
(e_budget = l_budget, x NG-SAC-M's validation energy / latency). 9 points x 3 seeds x 40 shifts.

  python -m shap_shield.select_settings                  # ~10-15 min on CPU
Writes shap_shield/results/chosen.json (used by shap_shield.run unless overridden) and select_grid.csv.
"""
import argparse
import itertools
import json
import time

import numpy as np
import pandas as pd

from env import load_config
from experiments.runner import SPLITS, evaluate
from shap_shield.model import CompletionModel, fit, refs
from shap_shield.run import CHOSEN, OUT, ROOT, SEV, TARGETS, load_agent, per_run, seed_level, summarize
from shap_shield.shield import SGDSPolicy

RHO_GRID = (0.3, 0.5, 0.7)
BUDGET_GRID = (1.05, 1.08, 1.10)
TOL, GUARD_TOL = 0.10, 0.05


def feasible(by_sc_row):
    return bool((by_sc_row["energy_ratio"] <= 1 + TOL).all() and (by_sc_row["latency_ratio"] <= 1 + TOL).all()
                and (by_sc_row["guard_device_ratio"] >= 1 - GUARD_TOL).all()
                and (by_sc_row["guard_patient_ratio"] >= 1 - GUARD_TOL).all())


def choose(overall, by_sc, points):
    """points: {name: (rho_min, budget)}. Returns (chosen name or None, table)."""
    rows = []
    for name, (rho, bud) in points.items():
        sc = by_sc[by_sc["method"] == name]
        rows.append({"point": name, "rho_min": rho, "budget": bud, "feasible": feasible(sc),
                     "CTFI_noinv": overall.loc[name, "CTFI_noinv"], "D_U": overall.loc[name, "D_U"],
                     "energy_ratio_max_sc": sc["energy_ratio"].max(),
                     "latency_ratio_max_sc": sc["latency_ratio"].max(),
                     "guard_min_sc": min(sc["guard_device_ratio"].min(), sc["guard_patient_ratio"].min())})
    tab = pd.DataFrame(rows)
    ok = tab[tab["feasible"]].sort_values(["CTFI_noinv", "rho_min", "budget"], ascending=[False, False, True])
    return (None if ok.empty else ok.iloc[0]["point"]), tab


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args(argv)
    cfg = load_config(ROOT / "configs" / "sev.yaml")
    OUT.mkdir(parents=True, exist_ok=True)
    mpath, rpath = OUT / "latency_model.json", OUT / "refs.json"
    model = json.loads(mpath.read_text()) if mpath.exists() else fit(cfg, SEV / "logs", mpath)
    ref = json.loads(rpath.read_text()) if rpath.exists() else refs(SEV / "logs", rpath)
    cm = CompletionModel(model, cfg)
    thetas = {n: json.loads((SEV / f).read_text())["theta"] for n, f in TARGETS.items()}
    shap_sel = json.loads((SEV / "shap_selection.json").read_text())
    act_sel = json.loads((SEV / "shap_selection_act.json").read_text())
    seeds = SPLITS["validation"][: args.runs]
    points = {f"rho{r}_b{b}": (r, b) for r, b in itertools.product(RHO_GRID, BUDGET_GRID)}
    logs, t0 = [], time.time()
    for s in args.seeds:
        agent = load_agent(cfg, SEV / "runs" / f"ngsac_m_seed{s}")[0]
        base = SGDSPolicy(agent, cm, shap_sel, act_sel, ref, thetas["noinv"], cfg, variant="off")
        base.name = "NG-SAC-M"
        logs.append(evaluate(base, seeds=seeds, cfg=cfg, train_seed=s))
        for name, (r, b) in points.items():
            pol = SGDSPolicy(agent, cm, shap_sel, act_sel, ref, thetas["noinv"], cfg, variant="final",
                             rho_min=r, e_budget=b, l_budget=b)
            pol.name = name
            logs.append(evaluate(pol, seeds=seeds, cfg=cfg, train_seed=s))
            print(f"  seed {s} {name} done ({time.time() - t0:.0f}s)", flush=True)
    sm = seed_level(per_run(pd.concat(logs, ignore_index=True)), thetas)
    overall, by_sc = summarize(sm)
    chosen, tab = choose(overall, by_sc, points)
    tab.to_csv(OUT / "select_grid.csv", index=False)
    print(tab.round(3).to_string(index=False))
    if chosen is None:
        raise SystemExit("no feasible grid point; nothing written")
    rho, bud = points[chosen]
    CHOSEN.write_text(json.dumps({
        "rule": __doc__.split("\n\n")[1], "split": "validation", "eval_seeds": list(seeds),
        "ngsac_seeds": args.seeds, "chosen": {"rho_min": rho, "e_budget": bud, "l_budget": bud},
        "point": chosen, "grid": json.loads(tab.to_json(orient="records"))}, indent=2))
    print(f"\nChosen: {chosen} (rho_min {rho}, budget {bud}) -> {CHOSEN}")


if __name__ == "__main__":
    main()
