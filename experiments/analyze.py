"""Step 4: evaluation tables, statistics and figures, from the Parquet logs only (plan sections 3-5, 7).

Methods (Step 4, Aya, Nov 16): No Offloading, priority rule, NG-SAC-M, static_penalty_b0.2,
ours_b0.1, ours_ctrl_b0.5 (D13), v1_b0.5, v2_b0.5, v3_b0.5. Trained methods: seeds 0, 1, 2; the
rules are training-free and logged as seed 0. Test split = evaluation seeds 42-71 (30 runs).

1. Input check: every run folder (meta.json, 300 episodes done) and every eval log (4 scenarios,
   30 runs, eval seeds 42-71). If anything is missing the script lists it and stops (no output).
2. Per run (one shift; plan section 14: "computed per run, then averaged per seed"):
   D_I, D_A, D_U, inversions, MDR, MDR_urg, latency, energy (fairness.metrics.run_summary), and the two
   guardrails (plan section 4): Jain of the on-time share across the 3 device types (host_type of
   the device that handled the message) and across the patients (patient_id).
   Seed mean = mean over the 30 runs. Method value = mean +- std (ddof 1) over the seed means.
   q_k and CTFI (primary; Aya, Nov 16): from the seed's mean D_k (D_k averaged over its 30 runs)
   with the FROZEN validation theta (results/sev/theta.json, D11), then mean +- std over seeds;
   the same form as theta and beta selection. q_k_run / CTFI_run (secondary): per run, then
   averaged per seed (plan section 14).
   Ratios vs NG-SAC-M = method mean / NG-SAC-M mean (energy, latency, both guardrails).
3. Tests (plan section 5, D5): Welch t-tests (two-sided) on seed means (primary) and on runs
   (secondary, 90 vs 90 runs; 30 for the rules). Families: (a) every method vs NG-SAC-M,
   (b) ours_ctrl vs static penalty and vs ours, (c) ours_ctrl vs V1, V2, V3.
   p_holm: Holm-Bonferroni within (level, family, metric, scenario), i.e. over the comparisons of
   the family (ours: one correction per reported number). p_holm_family (stricter, extra): Holm over
   every test of the family at that level. A 1-seed method (the rules) has no seed-level test.
   Run-level CTFI tests use CTFI_run (the per-run form; column "column" in tests.csv).
4. Success criteria (README "Success criteria", plan section 5), per method of family (a) and scenario:
   D_U and CTFI significantly higher than NG-SAC-M (mean higher and p_holm < 0.05; seed level,
   run level for the 1-seed rules, marked in test_level); energy and latency ratio <= 1.10; device
   and patient guardrail ratio >= 0.95.
6. Target sets (D14, Aya, Nov 16): q_k, CTFI and the CTFI tests are reported under two target sets,
   tagged in the "theta" column of summary.csv, tests.csv and criteria.csv: theta=frozen (D11,
   results/sev/theta.json, PRIMARY) and theta=parity (sensitivity analysis: results/sev/theta_parity.json,
   NG-SAC-M overall validation MDR per scenario, the same for all classes; made by
   `python -m experiments.theta --config configs/sev.yaml --parity`). Metrics that do not depend on
   theta appear in both summary rows with equal values and are tested once (theta=frozen rows).
   Holm groups include the theta set, so the parity tests never change the primary p-values.
7. D17 (Aya, Nov 16): a third target set, theta=noinv (results/sev/theta_noinv.json, NG-SAC-M's
   validation Informative D_I per scenario, the same for all classes; made by
   `python -m experiments.theta --config configs/sev.yaml --noinv`). It is the PRIMARY CTFI for the
   test2 comparison (--split test2); frozen and parity are sensitivity sets there. On the eval split
   the frozen set stays primary and noinv is added when the file exists. Column "primary" in
   summary.csv and criteria.csv marks the primary set of the split.
   --split test2 (D15-D18 final comparison, seeds 200-229): --methods gives the log prefixes
   (e.g. ngsac_m static_penalty_b0.2 ours_act_q_b0.5); rules (no_offloading, priority_rule,
   earliest_finish) are 1-seed, the others need seeds 0-2 with 300-episode run folders; one test
   family (every method vs NG-SAC-M); no screen points or SHAP figure; outputs in analysis_test2/.
5. Figures: per-class bars per scenario (with theta_k), CTFI bars, CTFI under both target sets, Urgent on-time vs energy
   scatter (+ the beta-screen runs: validation logs, seed 0, 100 episodes; a screen log is used only
   if it matches the beta_<method>.json screen record; the screen100-tagged logs are tried first,
   since two untagged _val logs were later overwritten by evaluations of the 300-episode model:
   static_penalty_b0.2 = the 100-episode logs restored from git commit e1bf1c9, ours_b0.1 =
   ours_b0.1_seed0_screen100 re-evaluated with --tag screen100, Nov 16), SHAP |Delta| bars from
   results/sev/shap/phi_seed<s>.parquet with the server-load features marked.

Run:
  python -m experiments.analyze --config configs/sev.yaml
  python -m experiments.analyze --config configs/sev.yaml --split test2 --methods priority_rule ngsac_m ...
Outputs: results/sev/analysis/{summary,tests,criteria,screen_points}.csv and figures/*.png.
Needs results/sev/theta.json (frozen) and results/sev/theta_parity.json (D14).
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from env import FEATURES, load_config
from env.config import results_dir
from experiments.runner import SCENARIOS, SPLITS, log_name
from fairness.metrics import CLASSES, ctfi, jain, run_summary

TRAIN_SEEDS = (0, 1, 2)
EPISODES = 300
# (log/run prefix, label, training seeds, has a run folder); Step 4 method list (Aya, Nov 16)
METHODS = [
    ("no_offloading", "No Offloading", (0,), False),
    ("priority_rule", "Priority rule", (0,), False),
    ("ngsac_m", "NG-SAC-M", TRAIN_SEEDS, True),
    ("static_penalty_b0.2", "Static penalty b0.2", TRAIN_SEEDS, True),
    ("ours_b0.1", "Ours b0.1", TRAIN_SEEDS, True),
    ("ours_ctrl_b0.5", "Ours-ctrl b0.5", TRAIN_SEEDS, True),
    ("v1_b0.5", "V1 b0.5", TRAIN_SEEDS, True),
    ("v2_b0.5", "V2 b0.5", TRAIN_SEEDS, True),
    ("v3_b0.5", "V3 b0.5", TRAIN_SEEDS, True),
]
BASE = "ngsac_m"
FAMILIES = {   # Step 4 (Aya, Nov 16)
    "a": [(m, BASE) for m, *_ in METHODS if m != BASE],
    "b": [("ours_ctrl_b0.5", "static_penalty_b0.2"), ("ours_ctrl_b0.5", "ours_b0.1")],
    "c": [("ours_ctrl_b0.5", v) for v in ("v1_b0.5", "v2_b0.5", "v3_b0.5")],
}
BASE_METRICS = ["D_I", "D_A", "D_U", "inversions", "MDR", "MDR_urg", "latency", "energy",
                "guard_device", "guard_patient"]       # do not depend on theta
QC = ["q_I", "q_A", "q_U", "CTFI"]                     # primary: from the seed's mean D_k (Aya, Nov 16)
QC_RUN = [f"{c}_run" for c in QC]                      # secondary: per run, then averaged
THETA_SETS = ("frozen", "parity", "noinv")            # D14, D17 (noinv when its file exists)
PRIMARY = {"eval": "frozen", "test2": "noinv"}           # D17: noinv primary for test2, frozen for eval
RULES = ("no_offloading", "priority_rule", "earliest_finish")   # training-free, logged as seed 0
OUT_DIR = {"eval": "analysis", "test2": "analysis_test2"}


def sfx(th):
    """Internal column suffix of a target set (ours): "" for the primary frozen set."""
    return "" if th == "frozen" else f"@{th}"


def theta_cols(cols, sets=THETA_SETS):
    return [c + sfx(th) for th in sets for c in cols]


RUN_COL = {"CTFI": "CTFI_run"}                         # run-level test column of a seed-level metric
TEST_METRICS = ["D_I", "D_A", "D_U", "CTFI", "inversions", "MDR", "latency", "energy",
                "guard_device", "guard_patient"]
RATIOS = ["energy", "latency", "guard_device", "guard_patient"]
ALPHA, COST_TOL, GUARD_TOL = 0.05, 0.10, 0.05          # plan section 5 (fixed before running)
LOG_COLS = ["run", "eval_seed", "patient_id", "class", "host_type", "action", "latency", "energy",
            "delivered", "on_time"]
# beta-screen runs (Step 3c): seed 0, 100 episodes, validation logs
SCREEN = {"static_penalty": (0.05, 0.1, 0.2, 0.5), "ours": (0.05, 0.1, 0.2, 0.5),
          "ours_ctrl": (0.05, 0.1, 0.2, 0.5)}
LABEL = {m: lab for m, lab, *_ in METHODS}


def methods_from(prefixes):
    """--methods (test2, D17/D18; ours): (prefix, label, seeds, has run folder); label = prefix."""
    return [(m, m, (0,), False) if m in RULES else (m, m, TRAIN_SEEDS, True) for m in prefixes]


def families_vs_base(methods):
    """test2: one family, every method vs NG-SAC-M (ours: the revision families are not fixed yet)."""
    return {"a": [(m, BASE) for m, *_ in methods if m != BASE]}


# ---------------------------------------------------------------- 1. inputs
def check_inputs(logdir, rundir, methods=METHODS, episodes=EPISODES, split="eval"):
    """List every missing or incomplete input (ours: stop before any number is computed)."""
    want = set(SPLITS[split])
    problems = []
    for prefix, _, seeds, has_run in methods:
        for s in seeds:
            run = f"{prefix}_seed{s}"
            if has_run:
                meta = Path(rundir) / run / "meta.json"
                if not meta.exists():
                    problems.append(f"run folder/meta.json missing: {Path(rundir) / run}")
                else:
                    done = json.loads(meta.read_text()).get("episodes_done")
                    if done != episodes:
                        problems.append(f"{run}: {done} episodes done, need {episodes}")
            for sc in SCENARIOS:
                p = Path(logdir) / log_name(run, sc, split)
                if not p.exists():
                    problems.append(f"{split} log missing: {p}")
                    continue
                es = set(pd.read_parquet(p, columns=["eval_seed"])["eval_seed"].unique())
                if es != want:
                    problems.append(f"{p.name}: eval seeds {sorted(es)[:3]}... ({len(es)}), need "
                                    f"{min(want)}-{max(want)}")
    return problems


# ---------------------------------------------------------------- 2. per-run metrics
def guardrails(g):
    """Plan section 4: Jain's index of the on-time share across device types and across patients."""
    return {"guard_device": jain(g.groupby("host_type")["on_time"].mean().values),
            "guard_patient": jain(g.groupby("patient_id")["on_time"].mean().values)}


def run_metrics(df, thetas_sc):
    """One row per run (shift): run_summary (D_k, MDR, ...) + guardrails + per-run q_k / CTFI
    (secondary) for each target set. thetas_sc = {set: {class: theta_k}} of one scenario."""
    rows = []
    for r, g in df.groupby("run"):
        s = run_summary(g)
        for th, theta_sc in thetas_sc.items():
            c, q = ctfi({k: s[f"D_{k[0]}"] for k in CLASSES}, theta_sc)
            s.update({f"q_{k[0]}_run{sfx(th)}": q[k] for k in CLASSES})
            s[f"CTFI_run{sfx(th)}"] = c
        rows.append({"run": int(r), **s, **guardrails(g)})
    return rows


def load_runs(logdir, thetas, methods=METHODS, split="eval"):
    """Per-run metrics of every method, seed and scenario (from the Parquet logs only).
    thetas = {set: {scenario: {class: theta_k}}}."""
    rows = []
    for prefix, _, seeds, _ in methods:
        for s in seeds:
            for sc in SCENARIOS:
                df = pd.read_parquet(Path(logdir) / log_name(f"{prefix}_seed{s}", sc, split),
                                     columns=LOG_COLS)
                for row in run_metrics(df, {th: v[sc] for th, v in thetas.items()}):
                    rows.append({"method": prefix, "seed": s, "scenario": sc, **row})
    return pd.DataFrame(rows)


def seed_means(runs, thetas):
    """Mean over runs per (method, seed, scenario); q_k and CTFI from the seed's mean D_k (primary),
    for each target set in thetas = {set: {scenario: {class: theta_k}}}."""
    cols = BASE_METRICS + [c for c in runs.columns if c.split("@")[0] in QC_RUN]
    sm = runs.groupby(["method", "seed", "scenario"], sort=False)[cols].mean().reset_index()
    qc = []
    for _, r in sm.iterrows():
        row = {}
        for th, theta in thetas.items():
            c, q = ctfi({k: r[f"D_{k[0]}"] for k in CLASSES}, theta[r["scenario"]])
            row.update({f"q_{k[0]}{sfx(th)}": q[k] for k in CLASSES})
            row[f"CTFI{sfx(th)}"] = c
        qc.append(row)
    return pd.concat([sm, pd.DataFrame(qc, index=sm.index)], axis=1)


def summarize_methods(sm, methods=METHODS, sets=THETA_SETS):
    """mean +- std over seed means per (method, scenario, theta set), and ratios vs NG-SAC-M.
    One row per target set (column "theta"); theta-independent metrics are equal in both rows."""
    rows = []
    for th in sets:
        for prefix, label, seeds, _ in methods:
            for sc in SCENARIOS:
                g = sm[(sm.method == prefix) & (sm.scenario == sc)]
                b = sm[(sm.method == BASE) & (sm.scenario == sc)]
                row = {"theta": th, "method": prefix, "label": label, "scenario": sc,
                       "n_seeds": len(g)}
                for c in BASE_METRICS + QC + QC_RUN:
                    col = c if c in BASE_METRICS else c + sfx(th)
                    row[f"{c}_mean"] = float(g[col].mean())
                    row[f"{c}_std"] = float(g[col].std(ddof=1)) if len(g) > 1 else float("nan")
                for c in RATIOS:
                    row[f"{c}_ratio"] = float(g[c].mean() / b[c].mean())
                rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 3. tests
def welch(a, b):
    """Two-sided Welch t-test; NaN when a side has < 2 values or both have zero variance."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2 or (a.std() == 0 and b.std() == 0):
        return float("nan"), float("nan")
    t, p = stats.ttest_ind(a, b, equal_var=False)
    return float(t), float(p)


def holm(p):
    """Holm-Bonferroni adjusted p-values; NaN entries are left out of the correction."""
    p = np.asarray(p, float)
    out = np.full(p.shape, np.nan)
    idx = np.where(~np.isnan(p))[0]
    m = len(idx)
    if m == 0:
        return out
    order = idx[np.argsort(p[idx], kind="stable")]
    running = 0.0
    for i, j in enumerate(order):
        running = max(running, min(1.0, (m - i) * p[j]))
        out[j] = running
    return out


def run_tests(runs, sm, families=FAMILIES, metrics=TEST_METRICS, sets=THETA_SETS):
    """Welch tests; theta-dependent metrics (CTFI) once per target set, the others once (frozen)."""
    jobs = [(met, "frozen") for met in metrics] + \
           [(met, th) for th in sets if th != "frozen" for met in metrics if met in QC]
    rows = []
    for fam, pairs in families.items():
        for a, b in pairs:
            for sc in SCENARIOS:
                for level, data in (("seed", sm), ("run", runs)):
                    da, db = (data[(data.method == x) & (data.scenario == sc)] for x in (a, b))
                    for met, th in jobs:
                        col = RUN_COL.get(met, met) if level == "run" else met
                        col = col + (sfx(th) if met in QC else "")
                        t, p = welch(da[col], db[col])
                        rows.append({"theta": th, "family": fam, "level": level, "method": a, "vs": b,
                                     "scenario": sc, "metric": met, "column": col,
                                     "n_a": len(da), "n_b": len(db),
                                     "mean_a": float(da[col].mean()), "mean_b": float(db[col].mean()),
                                     "diff": float(da[col].mean() - db[col].mean()), "t": t, "p": p})
    df = pd.DataFrame(rows)
    df["p_holm"] = np.nan
    df["p_holm_family"] = np.nan
    for _, idx in df.groupby(["theta", "level", "family", "metric", "scenario"]).groups.items():
        df.loc[idx, "p_holm"] = holm(df.loc[idx, "p"])
    for _, idx in df.groupby(["theta", "level", "family"]).groups.items():
        df.loc[idx, "p_holm_family"] = holm(df.loc[idx, "p"])
    df["significant"] = df["p_holm"] < ALPHA
    return df


# ---------------------------------------------------------------- 4. criteria
def criteria(summary, tests, sets=THETA_SETS, families=FAMILIES):
    """Success criteria (plan section 5) per target set, method of family (a) and scenario. Only the
    CTFI criterion depends on the target set; D_U, cost and guardrail criteria are the same."""
    ta = tests[tests.family == "a"]
    rows = []
    for th, (m, _), sc in itertools.product(sets, families["a"], SCENARIOS):
        s = summary[(summary.theta == th) & (summary.method == m) & (summary.scenario == sc)].iloc[0]
        level = "seed" if s["n_seeds"] >= 2 else "run"

        def higher(metric, lvl, tset="frozen"):
            r = ta[(ta.theta == tset) & (ta.method == m) & (ta.scenario == sc) &
                   (ta.metric == metric) & (ta.level == lvl)]
            r = r.iloc[0]
            return bool(r["diff"] > 0 and r["p_holm"] < ALPHA), float(r["p_holm"])

        u, pu = higher("D_U", level)
        c, pc = higher("CTFI", level, th)
        u_run, _ = higher("D_U", "run")
        c_run, _ = higher("CTFI", "run", th)
        row = {"theta": th, "method": m, "scenario": sc, "test_level": level if level == "seed" else "run (1 seed)",
               "urgent_higher": u, "p_holm_D_U": pu, "ctfi_higher": c, "p_holm_CTFI": pc,
               "energy_ratio": s["energy_ratio"], "energy_ok": bool(s["energy_ratio"] <= 1 + COST_TOL),
               "latency_ratio": s["latency_ratio"], "latency_ok": bool(s["latency_ratio"] <= 1 + COST_TOL),
               "device_ratio": s["guard_device_ratio"],
               "device_ok": bool(s["guard_device_ratio"] >= 1 - GUARD_TOL),
               "patient_ratio": s["guard_patient_ratio"],
               "patient_ok": bool(s["guard_patient_ratio"] >= 1 - GUARD_TOL),
               "urgent_higher_run": u_run, "ctfi_higher_run": c_run}
        row["pass"] = all(row[k] for k in ("urgent_higher", "ctfi_higher", "energy_ok",
                                           "latency_ok", "device_ok", "patient_ok"))
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 5. screen points + figures
SCREEN_TAGS = ("screen100", None)      # tagged 100-episode logs first (Nov 16), then the untagged ones


def screen_points(logdir, res_dir, tol=1e-9, tags=SCREEN_TAGS):
    """Beta-screen points (validation logs, seed 0, 100 episodes): D_U and energy per scenario.
    A log is kept only if it matches the beta_<method>.json screen record (D_U and energy); else it
    was overwritten later (e.g. by the 300-episode model) and the point is dropped with a note."""
    rows, notes = [], []
    for method, betas in SCREEN.items():
        rec_path = Path(res_dir) / f"beta_{method}.json"
        rec = json.loads(rec_path.read_text())["results"] if rec_path.exists() else {}
        for b in betas:
            run = f"{method}_b{b:g}_seed0"
            if str(b) not in rec:
                notes.append(f"{run}: no screen record in beta_{method}.json, left out")
                continue
            found = False
            for tag in tags:
                paths = [Path(logdir) / log_name(run, sc, "validation", tag) for sc in SCENARIOS]
                if not all(p.exists() for p in paths):
                    continue
                pts, ok = [], True
                for sc, p in zip(SCENARIOS, paths):
                    per_run = pd.DataFrame([run_summary(g) for _, g in
                                            pd.read_parquet(p, columns=LOG_COLS).groupby("run")])
                    du, en = float(per_run["D_U"].mean()), float(per_run["energy"].mean())
                    r = next(x for x in rec[str(b)]["scenarios"] if x["scenario"] == sc)
                    ok &= abs(du - r["D_U"]) < tol and abs(en - r["energy"]) < tol
                    pts.append({"method": method, "beta": b, "scenario": sc, "D_U": du,
                                "energy": en, "log": p.name})
                if ok:
                    rows += pts
                    found = True
                    break
                notes.append(f"{paths[0].name} etc.: no longer match beta_{method}.json "
                             f"(overwritten after the screen), not used")
            if not found:
                notes.append(f"{run}: no validation log matching the screen record, left out")
    return pd.DataFrame(rows, columns=["method", "beta", "scenario", "D_U", "energy", "log"]), notes


BLUE, ORANGE, AQUA, YELLOW, GREY, INK, INK2, GRID = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100",
                                                     "#c3c2b7", "#0b0b0b", "#52514e", "#e5e4df")
CLASS_COLORS = dict(zip(CLASSES, (BLUE, ORANGE, AQUA)))      # dataviz categorical slots 1-3


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _style(ax, axis="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=axis, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, labelsize=7)


def _method_color(m):
    return BLUE if m.startswith("ours_ctrl") else ORANGE if m.startswith("ours") else \
        INK if m == BASE else GREY


def plot_class_bars(summary, theta, path, methods=METHODS, th_set="frozen", split="eval"):
    plt = _plt()
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.5), sharey=True)
    ms = [m for m, *_ in methods]
    label = {m: lab for m, lab, *_ in methods}
    x = np.arange(len(ms))
    w = 0.26
    for ax, sc in zip(axes.flat, SCENARIOS):
        s = summary[(summary.theta == th_set) & (summary.scenario == sc)].set_index("method").loc[ms]
        for i, k in enumerate(CLASSES):
            c = f"D_{k[0]}"
            ax.bar(x + (i - 1) * w, s[f"{c}_mean"], w * 0.92, yerr=s[f"{c}_std"].fillna(0),
                   color=CLASS_COLORS[k], label=k, error_kw=dict(ecolor=INK2, lw=0.7))
            ax.axhline(theta[sc][k], color=CLASS_COLORS[k], ls="--", lw=1)
        ax.set_xticks(x, [label[m] for m in ms], rotation=35, ha="right")
        ax.set_title(sc, fontsize=9, color=INK)
        ax.set_ylim(0, 1)
        _style(ax)
    axes[0, 0].set_ylabel("on-time share D_k", fontsize=8, color=INK2)
    axes[1, 0].set_ylabel("on-time share D_k", fontsize=8, color=INK2)
    axes[0, 0].legend(fontsize=7, frameon=False, ncol=3, loc="upper left")
    seeds = SPLITS[split]
    fig.suptitle(f"On-time delivery per class ({split} seeds {seeds[0]}-{seeds[-1]}; bars: mean over "
                 f"training seeds, whiskers: std; dashed: {th_set} theta_k)", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_ctfi(summary, path, methods=METHODS, th_set="frozen", split="eval"):
    plt = _plt()
    fig, axes = plt.subplots(1, 4, figsize=(14, 4), sharex=True)
    ms = [m for m, *_ in methods][::-1]
    label = {m: lab for m, lab, *_ in methods}
    y = np.arange(len(ms))
    for ax, sc in zip(axes, SCENARIOS):
        s = summary[(summary.theta == th_set) & (summary.scenario == sc)].set_index("method").loc[ms]
        ax.barh(y, s["CTFI_mean"], 0.7, xerr=s["CTFI_std"].fillna(0),
                color=[_method_color(m) for m in ms], error_kw=dict(ecolor=INK2, lw=0.7))
        for yi, v in zip(y, s["CTFI_mean"]):
            ax.text(v + 0.01, yi, f"{v:.3f}", va="center", fontsize=6.5, color=INK2)
        ax.set_yticks(y, [label[m] for m in ms])
        ax.set_xlim(0, 1.12)
        ax.set_title(sc, fontsize=9, color=INK)
        ax.set_xlabel("CTFI", fontsize=8, color=INK2)
        _style(ax, "x")
    seeds = SPLITS[split]
    fig.suptitle(f"CTFI from each seed's mean D_k ({split} seeds {seeds[0]}-{seeds[-1]}), mean over "
                 f"training seeds (whiskers: std), {th_set} validation theta",
                 fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_ctfi_both(summary, thetas, path, methods=METHODS, primary="frozen", split="eval"):
    """D14/D17: CTFI under every target set in thetas (frozen, parity, noinv), side by side."""
    plt = _plt()
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.4), sharex=True)
    ms = [m for m, *_ in methods][::-1]
    label = {m: lab for m, lab, *_ in methods}
    y = np.arange(len(ms))
    sets = [th for th in THETA_SETS if th in thetas]
    h = 0.8 / len(sets)
    colors = {"frozen": BLUE, "parity": YELLOW, "noinv": AQUA}
    for ax, sc in zip(axes, SCENARIOS):
        for i, th in enumerate(sets):
            s = summary[(summary.theta == th) & (summary.scenario == sc)].set_index("method").loc[ms]
            ax.barh(y + ((len(sets) - 1) / 2 - i) * h, s["CTFI_mean"], h * 0.9,
                    xerr=s["CTFI_std"].fillna(0), color=colors[th], error_kw=dict(ecolor=INK2, lw=0.6),
                    label=f"theta={th}" + (" (primary)" if th == primary else " (sensitivity)"))
        ax.set_yticks(y, [label[m] for m in ms])
        ax.set_xlim(0, 1.05)
        par = thetas["parity"][sc]["Urgent"]
        ax.set_title(f"{sc} (parity theta = {par:.3f})", fontsize=9, color=INK)
        ax.set_xlabel("CTFI", fontsize=8, color=INK2)
        _style(ax, "x")
    axes[0].legend(fontsize=7, frameon=False, loc="lower left")
    seeds = SPLITS[split]
    fig.suptitle("CTFI under the target sets (frozen D11, parity D14 = NG-SAC-M validation MDR, noinv "
                 f"D17 = NG-SAC-M validation D_I); {split} seeds {seeds[0]}-{seeds[-1]}, mean over "
                 "training seeds, whiskers: std",
                 fontsize=9.5, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_scatter(summary, screen, val_base, path, th_set="frozen"):
    plt = _plt()
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    markers = {"static_penalty": "s", "ours": "^", "ours_ctrl": "D"}
    for ax, sc in zip(axes.flat, SCENARIOS):
        s = summary[(summary.theta == th_set) & (summary.scenario == sc)]
        for _, r in s.iterrows():
            ax.errorbar(r["energy_mean"], r["D_U_mean"], xerr=np.nan_to_num(r["energy_std"]),
                        yerr=np.nan_to_num(r["D_U_std"]), fmt="o", ms=7, color=_method_color(r["method"]),
                        ecolor=GRID, mec="white", mew=1)
            ax.annotate(r["label"], (r["energy_mean"], r["D_U_mean"]), xytext=(5, 4),
                        textcoords="offset points", fontsize=6.5, color=INK2)
        g = screen[screen.scenario == sc]
        for m, gm in g.groupby("method"):
            ax.scatter(gm["energy"], gm["D_U"], marker=markers[m], s=40, facecolors="none",
                       edgecolors=_method_color(m), lw=1.2,
                       label=f"screen: {m} (val, 1 seed, 100 ep)")
            for _, r in gm.iterrows():
                ax.annotate(f"{r['beta']:g}", (r["energy"], r["D_U"]), xytext=(4, -9),
                            textcoords="offset points", fontsize=6, color=INK2)
        if val_base is not None:
            vb = val_base[val_base.scenario == sc]
            ax.scatter(vb["energy"], vb["D_U"], marker="o", s=55, facecolors="none", edgecolors=INK,
                       lw=1.2, label="NG-SAC-M (val, 3 seeds): screen reference")
        ax.set_title(sc, fontsize=9, color=INK)
        ax.set_xlabel("energy per message", fontsize=8, color=INK2)
        ax.set_ylabel("Urgent on-time D_U", fontsize=8, color=INK2)
        _style(ax, "both")
    if axes[0, 0].get_legend_handles_labels()[0]:
        axes[0, 0].legend(fontsize=6.5, frameon=False, loc="lower right")
    fig.suptitle("Urgent on-time vs energy. Filled: eval seeds 42-71, 300 episodes, mean +- std over "
                 "training seeds. Hollow: beta screen (validation seeds 100-109, seed 0, 100 episodes)",
                 fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def shap_deltas(shap_dir, seeds=TRAIN_SEEDS):
    """|Delta_kf| per seed from the saved phi Parquet files (Step B; same rule as shap_select)."""
    out = {}
    for s in seeds:
        phi = pd.read_parquet(Path(shap_dir) / f"phi_seed{s}.parquet")
        for k in CLASSES:
            g = phi[phi["class"] == k]
            cols = ["phi_" + f for f in FEATURES]
            d = g[g["late"]][cols].mean() - g[~g["late"]][cols].mean()
            out.setdefault(k, []).append(np.abs(d.values))
    return {k: np.array(v) for k, v in out.items()}


def plot_shap(deltas, sel_all, sel_ctrl, path):
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8))
    for ax, k in zip(axes, CLASSES):
        per_seed = deltas[k]
        m = per_seed.mean(0)
        order = np.argsort(-m)[::-1]
        y = np.arange(len(FEATURES))
        mo = m[order]
        ax.barh(y, mo, 0.7, xerr=[mo - per_seed.min(0)[order], per_seed.max(0)[order] - mo],
                color=[ORANGE if FEATURES[i].startswith("load_s") else GREY for i in order],
                error_kw=dict(ecolor=INK2, lw=0.7))
        labels = []
        for i in order:
            f = FEATURES[i]
            tags = (["ours"] if f in sel_all[k] else []) + (["ctrl"] if f in sel_ctrl[k] else [])
            labels.append(f + (f"  [{', '.join(tags)}]" if tags else ""))
        ax.set_yticks(y, labels, fontsize=7)
        ax.set_title(k, fontsize=9, color=INK)
        ax.set_xlabel("|Delta| = |mean phi(late) - mean phi(on-time)|", fontsize=7.5, color=INK2)
        _style(ax, "x")
    from matplotlib.patches import Patch
    axes[2].legend(handles=[Patch(color=ORANGE, label="server load load_s1-s5"),
                            Patch(color=GREY, label="other features")], fontsize=7, frameon=False,
                   loc="lower right")
    fig.suptitle("SHAP late vs on-time, NG-SAC-M validation (mean over seeds 0-2, whiskers min-max); "
                 "[ours] / [ctrl] = selected F*_k", fontsize=9.5, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def val_baseline(logdir):
    """NG-SAC-M on the validation split (3 seeds, mean of seed means): the screen reference point."""
    rows = []
    for sc in SCENARIOS:
        vals = []
        for s in TRAIN_SEEDS:
            p = Path(logdir) / log_name(f"{BASE}_seed{s}", sc, "validation")
            if not p.exists():
                return None
            pr = pd.DataFrame([run_summary(g) for _, g in
                               pd.read_parquet(p, columns=LOG_COLS).groupby("run")])
            vals.append((pr["D_U"].mean(), pr["energy"].mean()))
        rows.append({"scenario": sc, "D_U": float(np.mean([v[0] for v in vals])),
                     "energy": float(np.mean([v[1] for v in vals]))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- main
def print_summary(summary, crit, primary="frozen"):
    cols = ["D_I_mean", "D_A_mean", "D_U_mean", "CTFI_mean", "MDR_mean", "energy_ratio",
            "latency_ratio", "guard_device_ratio", "guard_patient_ratio"]
    pd.set_option("display.width", 220)
    pd.set_option("display.float_format", lambda v: f"{v:.3f}")
    for sc in SCENARIOS:
        s = summary[(summary.theta == primary) & (summary.scenario == sc)].set_index("label")[cols]
        s.columns = [c.replace("_mean", "").replace("guard_", "g_") for c in cols]
        others = [th for th in THETA_SETS if th != primary and th in set(summary.theta)]
        for th in others:
            s[f"CTFI_{th}"] = summary[(summary.theta == th) &
                                      (summary.scenario == sc)].set_index("label")["CTFI_mean"]
        print(f"\n{sc} (mean over seed means; CTFI = {primary} theta (primary), "
              f"{', '.join('CTFI_' + t for t in others)} = sensitivity)")
        print(s.to_string())
    for th in [t for t in THETA_SETS if t in set(crit.theta)]:
        print(f"\nSuccess criteria, theta={th} (pass per scenario):")
        c = crit[crit.theta == th]
        print(c.pivot(index="method", columns="scenario", values="pass")[list(SCENARIOS)].to_string())


def main(argv=None, res_dir=None, cfg=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/sev.yaml", help="default: the main (sev) setting")
    ap.add_argument("--split", default="eval", choices=list(PRIMARY),
                    help="eval = Step 4 methods, seeds 42-71 (frozen theta primary); test2 = seeds "
                         "200-229, needs --methods (noinv theta primary, D17)")
    ap.add_argument("--methods", nargs="+", default=None,
                    help="log prefixes, e.g. priority_rule ngsac_m static_penalty_b0.2 ours_act_q_b0.5 "
                         "(must include ngsac_m); eval default = the Step 4 list")
    args = ap.parse_args(argv)
    cfg = cfg or load_config(args.config)
    res_dir = Path(res_dir) if res_dir else results_dir(cfg)
    split, primary = args.split, PRIMARY[args.split]
    logdir, rundir, out = res_dir / "logs", res_dir / "runs", res_dir / OUT_DIR[split]
    if args.methods:
        if BASE not in args.methods:
            ap.error(f"--methods must include {BASE} (the comparison base)")
        methods = methods_from(args.methods)
        families = families_vs_base(methods)
    elif split == "test2":
        ap.error("--split test2 needs --methods (the revision methods and their betas)")
    else:
        methods, families = METHODS, FAMILIES

    problems = check_inputs(logdir, rundir, methods, split=split)
    if problems:
        print("Missing or incomplete inputs (nothing computed):")
        for p in problems:
            print("  " + p)
        raise SystemExit(1)

    tfile = json.loads((res_dir / "theta.json").read_text())
    if not tfile.get("frozen") or tfile.get("split") != "validation":
        raise SystemExit(f"{res_dir / 'theta.json'} is not the frozen validation theta (D11)")
    theta = tfile["theta"]
    ppath = res_dir / "theta_parity.json"
    if not ppath.exists():
        raise SystemExit(f"no {ppath}; make it with python -m experiments.theta --config configs/sev.yaml --parity")
    pfile = json.loads(ppath.read_text())
    if not pfile.get("parity") or pfile.get("split") != "validation":
        raise SystemExit(f"{ppath} is not a D14 parity theta on the validation split")
    thetas = {"frozen": theta, "parity": pfile["theta"]}
    npath = res_dir / "theta_noinv.json"                       # D17
    if npath.exists():
        nfile = json.loads(npath.read_text())
        if not nfile.get("noinv") or nfile.get("split") != "validation":
            raise SystemExit(f"{npath} is not a D17 no-inversion theta on the validation split")
        thetas["noinv"] = nfile["theta"]
    elif primary == "noinv":
        raise SystemExit(f"no {npath}; make it with python -m experiments.theta --config configs/sev.yaml --noinv")
    sets = tuple(th for th in THETA_SETS if th in thetas)

    runs = load_runs(logdir, thetas, methods, split)
    sm = seed_means(runs, thetas)
    summary = summarize_methods(sm, methods, sets)
    tests = run_tests(runs, sm, families, sets=sets)
    crit = criteria(summary, tests, sets, families)
    summary["primary"] = summary["theta"] == primary
    crit["primary"] = crit["theta"] == primary
    if split == "eval":
        screen, notes = screen_points(logdir, res_dir)
    else:                                                       # test2: no screen points (ours)
        screen, notes = pd.DataFrame(columns=["method", "beta", "scenario", "D_U", "energy", "log"]), []

    (out / "figures").mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "summary.csv", index=False)
    tests.to_csv(out / "tests.csv", index=False)
    crit.to_csv(out / "criteria.csv", index=False)
    screen.to_csv(out / "screen_points.csv", index=False)

    plot_class_bars(summary, thetas[primary], out / "figures" / "class_bars.png", methods, primary, split)
    plot_ctfi(summary, out / "figures" / "ctfi_bars.png", methods, primary, split)
    plot_ctfi_both(summary, thetas, out / "figures" / "ctfi_frozen_vs_parity.png", methods, primary, split)
    plot_scatter(summary, screen, val_baseline(logdir) if split == "eval" else None,
                 out / "figures" / "urgent_vs_energy.png", primary)
    shap_dir = res_dir / "shap"
    if split != "eval":
        pass                                                    # test2: the SHAP figure is the eval one
    elif (shap_dir / "phi_seed0.parquet").exists():
        sel = {n: json.loads((res_dir / n).read_text())["classes"]
               for n in ("shap_selection.json", "shap_selection_ctrl.json")}
        plot_shap(shap_deltas(shap_dir),
                  {k: sel["shap_selection.json"][k]["features"] for k in CLASSES},
                  {k: sel["shap_selection_ctrl.json"][k]["features"] for k in CLASSES},
                  out / "figures" / "shap_bars.png")
    else:
        notes.append(f"no phi files in {shap_dir}: SHAP figure skipped")

    print_summary(summary, crit, primary)
    for n in notes:
        print("Note: " + n)
    print(f"\nSaved {out}/summary.csv, tests.csv, criteria.csv, screen_points.csv, figures/")
    return summary, tests, crit


if __name__ == "__main__":
    main()
