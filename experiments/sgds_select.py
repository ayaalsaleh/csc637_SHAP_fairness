"""Choose SGDS's two settings on the VALIDATION split only (seeds 100-109), with the plan's beta rule (D20).

Rule (plan section 13, as experiments/select_beta.py, fixed before the test2 run): among the grid, keep
the points whose energy and latency are within +10 % of NG-SAC-M and whose device and patient guardrails
are no more than 5 % below NG-SAC-M, in EVERY scenario (mean over NG-SAC-M seeds 0-2, 10 runs each); pick
the highest mean CTFI under the noinv targets (D17, primary for test2); ties -> the weaker intervention
(larger rho_min, then smaller budget). The window (200), trigger targets (noinv), margin (0.02 s) and
min_count (10) are fixed, not tuned.

Moved from shap_shield/select_settings.py (refactor, Nov 18); same grid and rule. Grid from configs/sev.yaml
sgds.rho_grid {0.3, 0.5, 0.7} x sgds.budget_grid {1.05, 1.08, 1.10} (e_budget = l_budget). 9 points x 3 seeds
x 40 shifts.

  python -m experiments.sgds_select                     # ~10-15 min on CPU
Writes results/sev/sgds/chosen.json and select_grid.csv. The chosen values are then set by hand in
configs/sev.yaml (sgds.rho_min, sgds.e_budget, sgds.l_budget); sgds_run warns if the two differ.
Selected Nov 18: rho_min 0.5, budget 1.10 (already in configs/sev.yaml).
"""
import argparse
import itertools
import json
import time

import pandas as pd

from env import load_config
from experiments.runner import SPLITS, evaluate
from experiments.sgds_run import CONFIG, load_agent, load_inputs, make_policy, paths, per_run, seed_level, summarize

TOL, GUARD_TOL = 0.10, 0.05             # plan section 3 success criteria (+10 % energy/latency, -5 % guardrails)


def feasible(by_sc_row):
    """True when every scenario meets the energy/latency (+10 %) and guardrail (-5 %) rules vs NG-SAC-M."""
    return bool((by_sc_row["energy_ratio"] <= 1 + TOL).all() and (by_sc_row["latency_ratio"] <= 1 + TOL).all()
                and (by_sc_row["guard_device_ratio"] >= 1 - GUARD_TOL).all()
                and (by_sc_row["guard_patient_ratio"] >= 1 - GUARD_TOL).all())


def choose(overall, by_sc, points):
    """points: {name: (rho_min, budget)}. Returns (chosen name or None, table) by the module's rule."""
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
    """Run the validation grid and write chosen.json / select_grid.csv."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    sev, out = paths(cfg)
    inp = load_inputs(cfg)
    sg = cfg.get("sgds", {})
    rho_grid, budget_grid = sg.get("rho_grid", (0.3, 0.5, 0.7)), sg.get("budget_grid", (1.05, 1.08, 1.10))
    seeds = SPLITS["validation"][: args.runs]
    points = {f"rho{r}_b{b}": (r, b) for r, b in itertools.product(rho_grid, budget_grid)}
    logs, t0 = [], time.time()
    for s in args.seeds:
        agent = load_agent(cfg, sev / "runs" / f"ngsac_m_seed{s}")[0]
        base = make_policy(agent, inp, cfg, "off", "noinv")
        base.name = "NG-SAC-M"
        logs.append(evaluate(base, seeds=seeds, cfg=cfg, train_seed=s))
        for name, (r, b) in points.items():
            pol = make_policy(agent, inp, cfg, "final", "noinv", rho_min=r, e_budget=b, l_budget=b)
            pol.name = name
            logs.append(evaluate(pol, seeds=seeds, cfg=cfg, train_seed=s))
            print(f"  seed {s} {name} done ({time.time() - t0:.0f}s)", flush=True)
    sm = seed_level(per_run(pd.concat(logs, ignore_index=True)), inp["thetas"])
    overall, by_sc = summarize(sm)
    chosen, tab = choose(overall, by_sc, points)
    tab.to_csv(out / "select_grid.csv", index=False)
    print(tab.round(3).to_string(index=False))
    if chosen is None:
        raise SystemExit("no feasible grid point; nothing written")
    rho, bud = points[chosen]
    (out / "chosen.json").write_text(json.dumps({
        "rule": __doc__.split("\n\n")[1], "split": "validation", "eval_seeds": list(seeds),
        "ngsac_seeds": args.seeds, "chosen": {"rho_min": rho, "e_budget": bud, "l_budget": bud},
        "point": chosen, "grid": json.loads(tab.to_json(orient="records"))}, indent=2))
    print(f"\nChosen: {chosen} (rho_min {rho}, budget {bud}) -> {out / 'chosen.json'}; "
          "set the same values in configs/sev.yaml (sgds:)")


if __name__ == "__main__":
    main()
