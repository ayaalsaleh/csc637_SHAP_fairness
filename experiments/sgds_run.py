"""SGDS evaluation (D20): fit the completion-time model (validation logs), then evaluate SGDS and its ablations
on top of frozen base policies, plus existing runs as-is, on the SAME evaluation seeds (paired).

Moved from shap_shield/run.py (refactor, Nov 18); same evaluation, same outputs, new output folder.

  python -m experiments.sgds_run --split validation --runs 10 --refit --variants off final rescue minimal uniform random speed --tag abl
  python -m experiments.sgds_run --split test2 --runs 30 --seeds 0 1 2 3 4 --variants off final ... --tag final
  python -m experiments.sgds_run --split test2 --runs 30 --base priority --variants off final --tag base

Reads only existing files (configs/sev.yaml incl. its sgds: section, results/sev/{logs,runs,theta*.json,
shap_selection*.json}); writes only to results/sev/sgds/. No training.
Outputs (<tag> = <split>_r<runs>[_<tag>]): per_run_<tag>.csv (one row per shift), seed_level_<tag>.csv,
summary_<tag>.csv, summary_by_scenario_<tag>.csv, shield_stats_<tag>.csv, config_<tag>.json, model_check_<tag>.json.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from agents.ngsac_m import NGSACM
from agents.q_obs import QOBS_METHODS, QObsPolicy, ShortfallTracker
from agents.rules import PriorityRule
from agents.sgds import DEFAULTS, LOCAL_RULES, VARIANTS, PriorityBase, SGDSPolicy
from agents.sgds_model import CompletionModel, check, fit, refs
from env import load_config
from env.config import results_dir
from experiments.analyze import guardrails
from experiments.runner import SPLITS, evaluate
from experiments.train import METHODS
from fairness.metrics import CLASSES, ctfi, inversions

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "sev.yaml"          # main setting (README "Folder structure")
TARGETS = {"frozen": "theta.json", "parity": "theta_parity.json", "noinv": "theta_noinv.json"}   # D11, D14, D17
# Fair test2 comparison (ours, Nov 18): every competitor with ALL its trained seeds (prefix -> <prefix>_seed<s>
# for s in --compare-seeds that have model.pt), not one seed. ours_act_q_con = 100-episode screen, variant only
# (labelled "(100ep)", own family in sgds_stats.py); neither screen point passed the +10 % energy rule on validation.
DEFAULT_COMPARE = ["static_penalty_b0.2", "ours_act_b0.2", "v1_act_b0.2", "v2_act_b0.2",
                   "ours_act_q_con_b0.2_eta0.1", "ours_act_q_con_b0.5_eta0.1", "priority_rule"]
COMPARE_SEEDS = [0, 1, 2, 3, 4]
SETTING_KEYS = ("rho_min", "e_budget", "l_budget", "local_rule", "hard_budget")   # reported in config_<tag>.json


def paths(cfg):
    """(results/sev, results/sev/sgds) for the config's setting (ours: SGDS outputs next to the other results)."""
    sev = results_dir(cfg)
    return sev, sev / "sgds"


def load_agent(cfg, run_dir):
    """Frozen greedy NG-SAC-M-family agent from a run folder (meta.json + model.pt)."""
    meta = json.loads((run_dir / "meta.json").read_text())
    agent = NGSACM(cfg, seed=meta["seed"], device="cpu", **METHODS[meta["method"]])
    agent.load(run_dir / "model.pt")
    agent.greedy = True
    agent.name = run_dir.name
    return agent, meta


def load_inputs(cfg, refit=False):
    """Completion-time model, refs, targets and SHAP files used by every SGDS script (D20). The model and refs
    are fitted from NG-SAC-M validation logs (sgds.fit_seeds) when missing or with refit=True."""
    sev, out = paths(cfg)
    out.mkdir(parents=True, exist_ok=True)
    seeds = tuple(cfg.get("sgds", {}).get("fit_seeds", (0, 1, 2)))
    mpath, rpath = out / "latency_model.json", out / "refs.json"
    model = fit(cfg, sev / "logs", mpath, seeds) if refit or not mpath.exists() else json.loads(mpath.read_text())
    ref = refs(sev / "logs", rpath, seeds) if refit or not rpath.exists() else json.loads(rpath.read_text())
    return {"cm": CompletionModel(model, cfg), "refs": ref,
            "thetas": {n: json.loads((sev / f).read_text())["theta"] for n, f in TARGETS.items()},
            "shap_sel": json.loads((sev / "shap_selection.json").read_text()),
            "act_sel": json.loads((sev / "shap_selection_act.json").read_text())}


def make_policy(base, inp, cfg, variant, trigger=None, **override):
    """SGDSPolicy over `base` with cfg["sgds"] settings (D20); override = command-line values (None = config)."""
    trigger = trigger or cfg.get("sgds", {}).get("trigger", "noinv")
    return SGDSPolicy.from_config(base, inp["cm"], inp["shap_sel"], inp["act_sel"], inp["refs"],
                                  inp["thetas"][trigger], cfg, variant=variant, **override)


def per_run(logs):
    """One row per shift: D_k, MDR, energy, latency (delivered), local share, guardrails (analyze.guardrails)."""
    rows = []
    for (m, s, sc, r), g in logs.groupby(["method", "seed", "scenario", "run"]):
        d = {k: g.loc[g["class"] == k, "on_time"].mean() for k in CLASSES}
        rows.append({"method": m, "seed": s, "scenario": sc, "run": r,
                     **{f"D_{k[0]}": d[k] for k in CLASSES}, "MDR": g["on_time"].mean(),
                     "energy": g["energy"].mean(), "latency": g.loc[g["delivered"], "latency"].mean(),
                     "local_pct": 100 * (g["action"] == 0).mean(), **guardrails(g)})
    return pd.DataFrame(rows)


def seed_level(pr, thetas):
    """Mean over runs per (method, seed, scenario); q_k and CTFI from the mean D_k (analyze's primary form)."""
    sm = pr.groupby(["method", "seed", "scenario"]).mean(numeric_only=True).drop(columns="run").reset_index()
    for name, th in thetas.items():
        sm[f"CTFI_{name}"] = [ctfi({k: r[f"D_{k[0]}"] for k in CLASSES}, th[r["scenario"]])[0]
                              for _, r in sm.iterrows()]
    sm["inversions"] = [inversions({k: r[f"D_{k[0]}"] for k in CLASSES}) for _, r in sm.iterrows()]
    return sm


def compare_runs(runs_dir, name, seeds):
    """Run folders for one --compare entry (ours, fair comparison): an exact folder name -> that folder;
    otherwise a prefix -> every <prefix>_seed<s> for s in seeds that has model.pt."""
    rd = Path(runs_dir) / name
    if (rd / "model.pt").exists():
        return [rd]
    return [Path(runs_dir) / f"{name}_seed{s}" for s in seeds
            if (Path(runs_dir) / f"{name}_seed{s}" / "model.pt").exists()]


def summarize(sm, base_name="NG-SAC-M"):
    """Ratios vs the base (scenario-level mean over its seeds), then mean over seeds and scenarios."""
    base = sm[sm["method"] == base_name]
    sm_r = sm.copy()
    for col in ("energy", "latency", "guard_device", "guard_patient"):
        ref = base.groupby("scenario")[col].mean()
        sm_r[f"{col}_ratio"] = sm_r[col] / sm_r["scenario"].map(ref)
    cols = ["D_I", "D_A", "D_U", "MDR", "CTFI_frozen", "CTFI_parity", "CTFI_noinv", "inversions",
            "energy_ratio", "latency_ratio", "guard_device_ratio", "guard_patient_ratio", "local_pct"]
    by_sc = sm_r.groupby(["method", "scenario"])[cols].mean().reset_index()
    overall = sm_r.groupby("method")[cols + ["energy"]].mean()
    overall["n_seeds"] = sm_r.groupby("method")["seed"].nunique()
    for col in ("energy_ratio", "latency_ratio"):
        overall[f"{col}_max_sc"] = by_sc.groupby("method")[col].max()
    for col in ("guard_device_ratio", "guard_patient_ratio"):
        overall[f"{col}_min_sc"] = by_sc.groupby("method")[col].min()
    return overall, by_sc


def shield_settings(args, cfg):
    """rho_min, budgets, local rule, hard_budget: command line > cfg["sgds"] (configs/sev.yaml) > D20 DEFAULTS.
    Warns when the config differs from the validation selection in chosen.json (experiments/sgds_select.py)."""
    sc = {**DEFAULTS, **cfg.get("sgds", {})}
    st = {k: (getattr(args, k) if getattr(args, k, None) is not None else sc[k]) for k in SETTING_KEYS}
    chosen = paths(cfg)[1] / "chosen.json"
    if chosen.exists():
        ch = json.loads(chosen.read_text())["chosen"]
        diff = {k: (sc[k], v) for k, v in ch.items() if sc.get(k) != v}
        if diff:
            print(f"WARNING: configs sgds settings differ from {chosen.name} (config, chosen): {diff}")
    return st


def build_parser():
    """Command-line options (same as shap_shield/run.py, plus --config and --hard-budget)."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default=str(CONFIG), help="default: configs/sev.yaml (main setting)")
    ap.add_argument("--split", default="validation", choices=list(SPLITS))
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="training seeds of the base policy")
    ap.add_argument("--base", default="ngsac",
                    help="frozen base policy under the shield: ngsac (NG-SAC-M, default), priority (training-free "
                         "rule, base-policy ablation) or a run prefix in results/sev/runs/, e.g. ours_act_b0.2 "
                         "(loads <prefix>_seed<s>)")
    ap.add_argument("--variants", nargs="+", default=["off", "final"], choices=list(VARIANTS))
    ap.add_argument("--compare", nargs="*", default=None,
                    help="existing run folders (results/sev/runs/) evaluated as-is on the same seeds; "
                         "'priority_rule' = the training-free rule; a run prefix (e.g. static_penalty_b0.2) "
                         "= all its seeds in --compare-seeds; no value = the default list (all competitors)")
    ap.add_argument("--compare-seeds", dest="compare_seeds", type=int, nargs="+", default=COMPARE_SEEDS,
                    help="training seeds loaded for each --compare prefix (those with model.pt)")
    ap.add_argument("--trigger", default=None, choices=list(TARGETS),
                    help="targets used by the shield's q_k (default: sgds.trigger = noinv, D17)")
    ap.add_argument("--rho-min", dest="rho_min", type=float, default=None)
    ap.add_argument("--e-budget", dest="e_budget", type=float, default=None, help="x E_ref")
    ap.add_argument("--l-budget", dest="l_budget", type=float, default=None, help="x L_ref")
    ap.add_argument("--local-rule", dest="local_rule", default=None, choices=list(LOCAL_RULES))
    ap.add_argument("--hard-budget", dest="hard_budget", action="store_const", const=True, default=None,
                    help="also check the base action against the budget (default: sgds.hard_budget = false, D20)")
    ap.add_argument("--noise", type=float, default=0.0, help="robustness: sd (s) of latency prediction error")
    ap.add_argument("--tag", default="")
    ap.add_argument("--refit", action="store_true")
    return ap


def main(argv=None):
    """Evaluate the shield variants (and --compare runs) and write the outputs listed in the module docstring."""
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    sev, out = paths(cfg)
    inp = load_inputs(cfg, refit=args.refit)
    cm, thetas = inp["cm"], inp["thetas"]
    trigger = args.trigger or cfg.get("sgds", {}).get("trigger", "noinv")
    seeds = SPLITS[args.split][: args.runs]
    st = shield_settings(args, cfg)
    tag = f"{args.split}_r{args.runs}" + (f"_{args.tag}" if args.tag else "")
    print(f"Shield settings {st}, base {args.base}, trigger {trigger}, noise {args.noise}")

    logs, stats = [], []
    t0 = time.time()
    base_label = {"ngsac": "NG-SAC-M", "priority": "PriorityRule(host)"}.get(args.base, args.base)
    suffix = {"ngsac": "", "priority": "@priority"}.get(args.base, f"@{args.base}")
    for s in args.seeds:
        if args.base == "priority":
            base = PriorityBase()
        else:
            rd = sev / "runs" / f"{'ngsac_m' if args.base == 'ngsac' else args.base}_seed{s}"
            if not (rd / "model.pt").exists():
                print(f"  skip base {rd.name}: no model.pt")
                continue
            base, meta = load_agent(cfg, rd)
            if meta["method"] in QOBS_METHODS:
                base = QObsPolicy(base, ShortfallTracker.from_config(cfg))
        for v in args.variants:
            pol = make_policy(base, inp, cfg, v, trigger, noise=args.noise, noise_seed=s, **st)
            pol.name = base_label if v == "off" else f"SGDS-{v}{suffix}" + (f"~noise{args.noise:g}" if args.noise else "")
            logs.append(evaluate(pol, seeds=seeds, cfg=cfg, train_seed=s))
            stats.append({"method": pol.name, "seed": s, **pol.stats})
            print(f"  seed {s} {pol.name:<22s} done ({time.time() - t0:.0f}s); overrides "
                  f"{pol.stats['overrides'] / max(pol.stats['messages'], 1):.1%}", flush=True)
        if args.base == "priority":
            break                                           # training-free base: one seed is enough
    compare = DEFAULT_COMPARE if args.compare == [] else (args.compare or [])
    for name in compare:
        if name == "priority_rule":
            pol = PriorityRule()
            logs.append(evaluate(pol, seeds=seeds, cfg=cfg, train_seed=0))
            print(f"  {pol.name} done ({time.time() - t0:.0f}s)", flush=True)
            continue
        dirs = compare_runs(sev / "runs", name, args.compare_seeds)
        if not dirs:
            print(f"  skip {name}: no model.pt")
            continue
        exact = len(dirs) == 1 and dirs[0].name == name
        for rd in dirs:
            agent, meta = load_agent(cfg, rd)
            pol = QObsPolicy(agent, ShortfallTracker.from_config(cfg)) if meta["method"] in QOBS_METHODS else agent
            label = name                     # prefix -> one method label, seeds kept in the seed column
            ep = meta.get("episodes_done", 300)
            pol.name = label if ep >= 300 else f"{label}({ep}ep)"
            logs.append(evaluate(pol, seeds=seeds, cfg=cfg, train_seed=meta["seed"]))
            print(f"  {pol.name} seed {meta['seed']} done ({time.time() - t0:.0f}s)", flush=True)
        if not exact:
            print(f"  {name}: seeds {[int(d.name.rsplit('_seed', 1)[1]) for d in dirs]}", flush=True)

    logs = pd.concat(logs, ignore_index=True)
    off = logs[logs["method"] == base_label]
    if len(off):                       # out-of-sample check of the completion-time model on all 6 actions
        mc = {sc: check(cm, g, cfg) for sc, g in off[off["seed"] == off["seed"].min()].groupby("scenario")}
        (out / f"model_check_{tag}.json").write_text(json.dumps(mc, indent=2))
        print("Model check (base logs, first seed): accuracy all actions "
              f"{np.mean([v['accuracy_all_actions'] for v in mc.values()]):.3f}, unsafe share "
              f"{np.mean([v['unsafe_share_of_predicted_ok'] for v in mc.values()]):.4f}")
    pr = per_run(logs)
    pr.to_csv(out / f"per_run_{tag}.csv", index=False)
    sm = seed_level(pr, thetas)
    sm.to_csv(out / f"seed_level_{tag}.csv", index=False)
    pd.DataFrame(stats).to_csv(out / f"shield_stats_{tag}.csv", index=False)
    (out / f"config_{tag}.json").write_text(json.dumps({**vars(args), "trigger": trigger, **st,
                                                        "eval_seeds": list(seeds)}, indent=2))
    overall, by_sc = summarize(sm, base_label if base_label in set(sm["method"]) else "NG-SAC-M")
    by_sc.to_csv(out / f"summary_by_scenario_{tag}.csv", index=False)
    overall.to_csv(out / f"summary_{tag}.csv")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    print(f"\n=== {args.split}, {args.runs} runs x 4 scenarios; mean over scenarios and seeds ===")
    print(overall[["n_seeds", "D_I", "D_A", "D_U", "MDR", "CTFI_noinv", "CTFI_frozen", "CTFI_parity", "inversions",
                   "energy_ratio", "energy_ratio_max_sc", "latency_ratio", "latency_ratio_max_sc",
                   "guard_device_ratio_min_sc", "guard_patient_ratio_min_sc"]].round(3).to_string())
    print(f"\nSaved in {out} as *_{tag}.* ({time.time() - t0:.0f}s total)")


if __name__ == "__main__":
    main()
