"""Paper and poster figures (Step 4/5; ours: one place that draws every figure from the saved result files).

No training, no simulation: every figure reads only saved files
  results/sev/sgds/*.csv|json      SGDS test2 runs (experiments.sgds_run / sgds_stats; D20)
  results/sev/bounds/              diagnostic bounds, test2 (experiments.bounds)
  results/sev/diagnose_gap/        gap diagnostic, validation (experiments.diagnose_gap)
  results/sev/beta_*.json          validation screens (experiments.select_beta)
  results/sev/runs/*/train_log.csv training curves (experiments.train)
  results/sev/shap_selection.json  Step B SHAP selection (experiments.shap_select)
  results/sev/theta_*.json         targets (D11, D14, D17)
  results/sev/outage/              D21 ServerOutage stress test, test2 (experiments.outage)
Final-comparison figures use the test2 split (seeds 200-229); a figure that uses validation data says so in
its title or caption. Error bars = std over training seeds (seed means, D5); methods with one seed (rules)
have no error bar. A figure whose data is missing is skipped and listed in figures_index.md.

  python -m experiments.figures --all
  python -m experiments.figures --fig main_classes ctfi
Outputs: results/sev/figures/paper/<name>.pdf and .png (300 dpi) + figures_index.md.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
SCEN = ["Normal", "FluOutbreak", "COVIDWave", "MassCasualty"]
SC_LABEL = {"Normal": "Normal", "FluOutbreak": "Flu", "COVIDWave": "COVID", "MassCasualty": "Mass\nCas.",
            "all": "All"}
CLASSES = ["Informative", "Alert", "Urgent"]          # fixed class order (CLAUDE.md)
TAGS_MAIN = ("final", "compare", "act", "base")       # sgds_stats order: first occurrence of a method wins
COL_W, DBL_W = 3.5, 7.16                              # IEEE column / double-column width (in)

# ---------------------------------------------------------------- style (dataviz reference palette, ours)
# Categorical slots 1-3 (blue, orange, aqua) pass the colorblind all-pairs check; NG-SAC-M and the
# priority rule are neutrals told apart by lightness + hatch (secondary encoding). Variants are tints
# of their family hue plus a hatch, so a method keeps one color in every figure.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8983", "#e5e4df"
CLASS_RAMP = dict(zip(CLASSES, ("#b9b0f0", "#8577e0", "#4a3aa7")))  # ordinal violet ramp (urgency)
STYLE = {  # method -> (label, face color, hatch)
    "NG-SAC-M": ("NG-SAC-M", INK2, ""),
    "priority_rule": ("Priority rule", "#c3c2b7", "////"),
    "PriorityRule(host)": ("Priority rule (host)", "#c3c2b7", "////"),
    "static_penalty_b0.2": ("Static penalty", AQUA, ""),
    "ours_act_b0.2": ("ours_act", ORANGE, ""),
    "v1_act_b0.2": ("v1_act", "#f3a07c", "...."),
    "v2_act_b0.2": ("v2_act", "#f8c8b0", "xxxx"),
    "ours_act_q_con_b0.2_eta0.1(100ep)": ("ours_act_q_con b0.2 (100 ep)", "#b04a1f", "\\\\\\\\"),
    "ours_act_q_con_b0.5_eta0.1(100ep)": ("ours_act_q_con b0.5 (100 ep)", "#b04a1f", "...."),
    "SGDS-final": ("SGDS", BLUE, ""),
    "SGDS-final@ours_act_b0.2": ("SGDS on ours_act", BLUE, "...."),
    "SGDS-final@priority": ("SGDS on priority rule", BLUE, "////"),
    "SGDS-random": ("random (shuffled SHAP)", "#86b6ef", "////"),
    "SGDS-speed": ("speed", "#86b6ef", "...."),
    "SGDS-minimal": ("minimal", "#b7d3f6", ""),
    "SGDS-rescue": ("rescue", "#b7d3f6", "xxxx"),
    "SGDS-uniform": ("uniform", "#86b6ef", "\\\\\\\\"),
    "SGDS-final~noise0.05": ("SGDS, noise 0.05", BLUE, "...."),
    "SGDS-final~noise0.1": ("SGDS, noise 0.10", BLUE, "xxxx"),
}
MARKERS = {"NG-SAC-M": "o", "priority_rule": "s", "PriorityRule(host)": "D", "static_penalty_b0.2": "v",
           "ours_act_b0.2": "^", "v1_act_b0.2": "<", "v2_act_b0.2": ">",
           "ours_act_q_con_b0.2_eta0.1(100ep)": "p", "ours_act_q_con_b0.5_eta0.1(100ep)": "P",
           "SGDS-final": "o", "SGDS-final@ours_act_b0.2": "X", "SGDS-final@priority": "*", "SGDS-random": "s",
           "SGDS-speed": "D", "SGDS-minimal": "h", "SGDS-rescue": "d", "SGDS-uniform": "v"}
MAIN = ["NG-SAC-M", "priority_rule", "static_penalty_b0.2", "ours_act_b0.2", "SGDS-final"]
ABL = ["SGDS-final", "SGDS-random", "SGDS-speed", "SGDS-minimal", "SGDS-rescue", "SGDS-uniform"]


class Missing(Exception):
    """Raised by a figure function when its input files are missing; the figure is skipped."""


class Paths:
    """Input folder (results/sev by default) and output folder (results/sev/figures/paper)."""

    def __init__(self, sev=None, out=None):
        self.sev = Path(sev) if sev else ROOT / "results" / "sev"
        self.sg = self.sev / "sgds"
        self.out = Path(out) if out else self.sev / "figures" / "paper"

    def need(self, *files):
        """Path(s) under results/sev; Missing if any file does not exist."""
        ps = [self.sev / f for f in files]
        miss = [str(p.relative_to(self.sev)) for p in ps if not p.exists()]
        if miss:
            raise Missing("missing " + ", ".join(miss))
        return ps[0] if len(ps) == 1 else ps


def label(m):
    return STYLE.get(m, (m, MUTED, ""))[0]


def color(m):
    return STYLE.get(m, (m, MUTED, ""))[1]


def hatch(m):
    return STYLE.get(m, (m, MUTED, ""))[2]


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "hatch.linewidth": 0.5,
        "hatch.color": INK2, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white",
        "figure.facecolor": "white", "axes.facecolor": "white", "lines.linewidth": 1.2})
    return plt


def _style(ax, axis="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if axis:
        ax.grid(axis=axis, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def _bar(ax, x, h, w, m, err=None, **kw):
    """One method's bars: its color + hatch, a thin surface edge, std error bars."""
    err = None if err is None or np.all(np.isnan(np.asarray(err, float))) else np.nan_to_num(err)
    return ax.bar(x, h, w, color=color(m), hatch=hatch(m), edgecolor="white", lw=0.4, label=label(m),
                  yerr=err, error_kw={"elinewidth": 0.6, "capsize": 1.2, "ecolor": INK}, **kw)


def _legend(fig, handles=None, labels=None, ncol=6, y=0.9):
    if handles is None:
        handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, y), ncol=ncol, frameon=False,
               handlelength=1.6, columnspacing=1.0)


# ---------------------------------------------------------------- data
def seed_table(p, tags=TAGS_MAIN):
    """Seed-level test2 metrics of every method (one row per method, seed, scenario), from
    sgds/seed_level_test2_r30_<tag>.csv; duplicates keep the first tag (as sgds_stats). Adds scenario
    'all' = mean over the 4 scenarios per method and seed (as sgds_stats.with_overall) and gap = D_I - D_U."""
    fs = [p.sg / f"seed_level_test2_r30_{t}.csv" for t in tags]
    fs = [f for f in fs if f.exists()]
    if not fs:
        raise Missing("missing sgds/seed_level_test2_r30_*.csv")
    sm = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    sm = sm.drop_duplicates(["method", "seed", "scenario"])
    allrow = sm.groupby(["method", "seed"]).mean(numeric_only=True).reset_index()
    allrow["scenario"] = "all"
    sm = pd.concat([sm, allrow], ignore_index=True)
    sm["gap"] = sm["D_I"] - sm["D_U"]
    base = sm[sm["method"] == "NG-SAC-M"].groupby("scenario")[["energy", "latency", "guard_device",
                                                               "guard_patient"]].mean()
    for c in ("energy", "latency", "guard_device", "guard_patient"):
        sm[f"{c}_ratio"] = sm[c] / sm["scenario"].map(base[c]) if len(base) else np.nan
    return sm


def agg(sm, m, metric, sc="all"):
    """(mean, std over seeds, n seeds) of one method, metric and scenario; NaN if absent."""
    v = sm[(sm["method"] == m) & (sm["scenario"] == sc)][metric].dropna()
    return (v.mean() if len(v) else np.nan, v.std(ddof=1) if len(v) > 1 else np.nan, len(v))


def present(sm, methods, need=1):
    ms = [m for m in methods if m in set(sm["method"])]
    if len(ms) < need:
        raise Missing(f"fewer than {need} of {methods} in the seed-level files")
    return ms


def nseeds(sm, m):
    return sm[sm["method"] == m]["seed"].nunique()


def _grouped(ax, sm, methods, metric, groups, width=0.82):
    """Grouped bars: one group per scenario (or 'all'), one bar per method, std error bars."""
    w = width / len(methods)
    for i, m in enumerate(methods):
        r = [agg(sm, m, metric, g) for g in groups]
        x = np.arange(len(groups)) - width / 2 + (i + 0.5) * w
        _bar(ax, x, [a[0] for a in r], w, m, err=[a[1] for a in r])
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([SC_LABEL.get(g, g) for g in groups])


def _dots(ax, sm, methods, metric, groups, width=0.7, ylim=None):
    """Dot + std error bar per method and group (ratios, which do not start at zero). With ylim, a value
    above the top is drawn as an up-triangle at the top edge with its value (ours: keeps small ratios legible)."""
    w = width / max(len(methods) - 1, 1)
    for i, m in enumerate(methods):
        r = [agg(sm, m, metric, g) for g in groups]
        x = np.arange(len(groups)) - width / 2 + i * w
        y = np.array([a[0] for a in r], float)
        e = np.nan_to_num([a[1] for a in r])
        over = np.zeros(len(y), bool) if ylim is None else y > ylim[1]
        ax.errorbar(x[~over], y[~over], yerr=e[~over], fmt="o", ms=3.6, mfc=color(m),
                    mec="white" if not hatch(m) else INK, mew=0.5, ecolor=INK, elinewidth=0.6, capsize=1.2,
                    label=label(m))
        for xi, yi in zip(x[over], y[over]):
            ax.plot(xi, ylim[1], "^", ms=4, mfc=color(m), mec=INK, mew=0.5, clip_on=False)
            ax.annotate(f"{yi:.2f}", (xi, ylim[1]), xytext=(0, -9), textcoords="offset points", ha="center",
                        fontsize=5, color=INK2)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([SC_LABEL.get(g, g) for g in groups])


def theta_file(p, name):
    return json.loads(p.need(f"theta_{name}.json" if name != "frozen" else "theta.json").read_text())["theta"]


# ---------------------------------------------------------------- figures
def fig_main_classes(p, plt):
    """1. On-time rate per class and scenario, main methods (test2)."""
    sm = seed_table(p)
    ms = present(sm, MAIN, 2)
    th = theta_file(p, "noinv")
    fig, axs = plt.subplots(1, 4, figsize=(DBL_W, 2.1), sharey=True)
    w = 0.82 / len(ms)
    for ax, sc in zip(axs, SCEN):
        for i, m in enumerate(ms):
            r = [agg(sm, m, f"D_{k[0]}", sc) for k in CLASSES]
            _bar(ax, np.arange(3) - 0.41 + (i + 0.5) * w, [a[0] for a in r], w, m, err=[a[1] for a in r])
        ax.axhline(th[sc]["Urgent"], color=INK, lw=0.7, ls="--", label="noinv target (D17)")
        ax.set_xticks(range(3))
        ax.set_xticklabels(CLASSES)
        ax.set_title(SC_LABEL[sc] if sc != "MassCasualty" else "Mass Casualty")
        ax.set_ylim(0, 1)
        _style(ax)
    axs[0].set_ylabel("On-time rate $D_k$ (test2)")
    _legend(fig, ncol=len(ms) + 1)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    return fig, ["sgds/seed_level_test2_r30_{final,compare}.csv", "theta_noinv.json"], (
        "On-time delivery rate per urgency class and scenario on test2 (seeds 200-229, 30 runs per seed); bars = "
        "mean over training seeds, error bars = std over training seeds (priority rule: 1 seed, none); dashed = "
        "noinv target (D17, frozen from validation logs).")


def fig_ctfi(p, plt):
    """2. CTFI under noinv (primary) and frozen / parity targets (sensitivity), test2."""
    sm = seed_table(p)
    ms = present(sm, MAIN, 2)
    groups = SCEN + ["all"]
    fig, axs = plt.subplots(1, 3, figsize=(DBL_W, 2.1), sharey=True,
                            gridspec_kw={"width_ratios": [1.25, 1, 1]})
    for ax, th, t in zip(axs, ("noinv", "frozen", "parity"),
                         ("(a) noinv targets (primary, D17)", "(b) frozen targets (D11)", "(c) parity targets (D14)")):
        _grouped(ax, sm, ms, f"CTFI_{th}", groups)
        ax.set_title(t)
        ax.set_ylim(0, 1.05)
        ax.axhline(1, color=INK, lw=0.5, ls=":")
        _style(ax)
        ax.tick_params(axis="x", labelsize=6)
    axs[0].set_ylabel("CTFI (test2)")
    _legend(fig, ncol=len(ms))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    return fig, ["sgds/seed_level_test2_r30_{final,compare}.csv"], (
        "Class-target fairness index (CTFI) per scenario on test2 under the primary noinv targets (a) and, as "
        "sensitivity, the frozen (b) and parity (c) targets (all frozen from validation logs); error bars = std "
        "over training seeds.")


def _screen_points(p):
    """Validation screen points: (family, label, energy ratio max over scenarios, mean D_U over scenarios)."""
    pts = []
    fam = {"static_penalty": "static_penalty_b0.2", "ours_act": "ours_act_b0.2", "ours_act_lag": "ours_act_b0.2",
           "ours_act_q": "ours_act_b0.2", "ours_act_q_con": "ours_act_q_con_b0.2_eta0.1(100ep)"}
    mk = {"static_penalty": "o", "ours_act": "o", "ours_act_lag": "^", "ours_act_q": "s", "ours_act_q_con": "D"}
    for meth in fam:
        f = p.sev / f"beta_{meth}.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        for key, r in d.get("results", {}).items():
            sc = [s for s in r["scenarios"] if s["scenario"] in SCEN]
            if not sc:
                continue
            pts.append({"method": meth, "key": key, "fam": fam[meth], "marker": mk[meth],
                        "x": max(s["energy_ratio"] for s in sc), "y": np.mean([s["D_U"] for s in sc]),
                        "chosen": str(key) in (str(d.get("chosen_beta")),
                                               f"b{d.get('chosen_beta')}_eta{d.get('chosen_eta')}")})
        if d.get("baseline_scenarios") and not any(q["method"] == "NG-SAC-M" for q in pts):
            sc = d["baseline_scenarios"]
            pts.append({"method": "NG-SAC-M", "key": "", "fam": "NG-SAC-M", "marker": "o", "chosen": False,
                        "x": max(s["energy_ratio"] for s in sc), "y": np.mean([s["D_U"] for s in sc])})
    g = p.sg / "select_grid.csv"
    if g.exists():
        sel = json.loads((p.sg / "chosen.json").read_text())["point"] if (p.sg / "chosen.json").exists() else ""
        for _, r in pd.read_csv(g).iterrows():
            pts.append({"method": "SGDS", "key": r["point"].replace("rho", "").replace("_b", "/"), "fam": "SGDS-final",
                        "marker": "o", "x": r["energy_ratio_max_sc"], "y": r["D_U"], "chosen": r["point"] == sel})
    return pts


def fig_tradeoff(p, plt):
    """3. Urgent on-time vs energy ratio: test2 methods per scenario + MILP bound; validation screen panel."""
    sm = seed_table(p)
    ms = [m for m in STYLE if m in set(sm["method"]) and "noise" not in m]
    if len(ms) < 2:
        raise Missing("fewer than 2 methods in the seed-level files")
    bs = p.sev / "bounds" / "bounds_shifts.csv"
    milp = None
    if bs.exists():
        b = pd.read_csv(bs)
        b = b[b["part"] == "milp_e110"].copy()
        if len(b):
            b["ratio"] = b["energy"] / (b["energy_budget"] / 1.10)   # budget = 1.10 x reference energy
            milp = b.groupby("scenario")[["ratio", "D_U"]].mean()
    marks = {m: MARKERS.get(m, "o") for m in ms}
    xmax = 1.32
    fig = plt.figure(figsize=(DBL_W, 5.0))
    gs = fig.add_gridspec(2, 3, hspace=0.5, wspace=0.32, bottom=0.25, top=0.95, left=0.07, right=0.99)
    axs = [fig.add_subplot(gs[i // 3, i % 3]) for i in range(4)] + [fig.add_subplot(gs[1, 1:])]
    for ax, sc in zip(axs[:4], SCEN):
        off = []
        for m in ms:
            ex, ey = agg(sm, m, "energy_ratio", sc), agg(sm, m, "D_U", sc)
            if ex[0] > xmax:      # far-right points (rules): listed as text in the panel, not drawn
                off.append(f"{label(m)}: E {ex[0]:.2f}, $D_U$ {ey[0]:.2f}")
                ax.plot([], [], marks[m], ms=4, mfc=color(m), mec=INK if hatch(m) else "white", mew=0.5,
                        label=label(m))
                continue
            ax.errorbar(ex[0], ey[0], xerr=np.nan_to_num(ex[1]), yerr=np.nan_to_num(ey[1]), fmt=marks[m],
                        ms=4, mfc=color(m), mec=INK if hatch(m) else "white", mew=0.5, ecolor=MUTED,
                        elinewidth=0.5, label=label(m))
        if milp is not None and sc in milp.index:
            ax.plot(milp.loc[sc, "ratio"], milp.loc[sc, "D_U"], "*", ms=8, mfc="white", mec=INK, mew=0.8,
                    label="MILP bound, energy $\\leq$ 1.10 (10 shifts)")
        ax.axvline(1.10, color=INK, lw=0.7, ls="--", label="+10 % energy budget")
        if off:
            ax.text(0.98, 0.02, "off axis:\n" + "\n".join(off), transform=ax.transAxes, ha="right", va="bottom",
                    fontsize=4.8, color=INK2, bbox={"fc": "white", "ec": GRID, "lw": 0.4, "pad": 1.5})
        ax.set_title(f"({'abcd'[SCEN.index(sc)]}) {SC_LABEL[sc] if sc != 'MassCasualty' else 'Mass Casualty'}, test2")
        ax.set_ylim(0.3, 1.0)
        ax.set_xlim(0.9, xmax)
        _style(ax, "both")
    for ax in (axs[0], axs[3]):
        ax.set_ylabel("Urgent on-time $D_U$")
    for ax in axs[:4]:
        ax.set_xlabel("Energy ratio vs NG-SAC-M")
    ax = axs[4]
    pts = _screen_points(p)
    if pts:
        for q in pts:
            ax.plot(q["x"], q["y"], q["marker"], ms=4.5 if q["chosen"] else 3.5, mfc=color(q["fam"]),
                    mec=INK if q["chosen"] else "white", mew=0.8 if q["chosen"] else 0.4)
        for meth, mk in (("static_penalty", "o"), ("ours_act", "o"), ("ours_act_lag", "^"), ("ours_act_q", "s"),
                         ("ours_act_q_con", "D"), ("SGDS", "o")):
            q = [r for r in pts if r["method"] == meth]
            if q:
                ax.plot([], [], mk, ms=3.5, mfc=color(q[0]["fam"]), mec="white", label=meth.replace("SGDS", "SGDS grid"))
        ax.plot([], [], "o", ms=4.5, mfc="white", mec=INK, label="chosen setting")
        ax.axvline(1.10, color=INK, lw=0.7, ls="--")
        ax.legend(loc="lower right", frameon=False, fontsize=5.5, handlelength=1, borderaxespad=0.2)
    ax.set_title("(e) VALIDATION screen (100 ep; SGDS grid)")
    ax.set_xlabel("Energy ratio, max over scenarios")
    ax.set_ylabel("Mean $D_U$ over scenarios")
    _style(ax, "both")
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", bbox_to_anchor=(0.5, 0.15), ncol=5, frameon=False, fontsize=5.6,
               handlelength=1.2, columnspacing=0.9, title="Panels (a)-(d), test2", title_fontsize=6)
    return fig, ["sgds/seed_level_test2_r30_*.csv", "bounds/bounds_shifts.csv (milp_e110)", "beta_*.json",
                 "sgds/select_grid.csv"], (
        "Urgent on-time rate vs energy ratio (method energy / NG-SAC-M energy, same scenario) for every method and "
        "variant on test2 (a-d; error bars = std over training seeds; points with ratio > 1.32 are listed as text "
        "in the panel); star = MILP within-budget bound on 10 fixed "
        "test2 shifts of NG-SAC-M seed 0 (diagnostic); (e) validation screen (100-episode runs, seeds 0-1, and "
        "the SGDS validation grid; no error bars).")


def fig_sgds_ablation(p, plt):
    """4. SGDS ablation: CTFI (noinv) and D_U, all scenarios, energy-ratio annotations (test2)."""
    sm = seed_table(p)
    ms = present(sm, ABL, 2)
    fig, axs = plt.subplots(1, 2, figsize=(DBL_W * 0.62, 2.2), sharey=False)
    for ax, metric, t in zip(axs, ("CTFI_noinv", "D_U"), ("(a) CTFI (noinv)", "(b) Urgent on-time $D_U$")):
        for i, m in enumerate(ms):
            mu, sd, _ = agg(sm, m, metric)
            _bar(ax, i, mu, 0.7, m, err=[sd])
            if metric == "D_U":
                er = agg(sm, m, "energy_ratio")[0]
                ax.text(i, mu + (0 if np.isnan(sd) else sd) + 0.015, f"E {er:.2f}", ha="center", va="bottom",
                        fontsize=5.5, color=INK2)
        if "NG-SAC-M" in set(sm["method"]):
            ref = ax.axhline(agg(sm, "NG-SAC-M", metric)[0], color=INK, ls="--", lw=0.7, label="NG-SAC-M")
        ax.set_xticks(range(len(ms)))
        ax.set_xticklabels([label(m).replace(" (shuffled SHAP)", "\n(shuffled)").replace("SGDS", "final")
                            for m in ms], rotation=35, ha="right", fontsize=5.8)
        ax.set_ylim(0, 1.08)
        ax.set_title(t)
        if "NG-SAC-M" in set(sm["method"]):
            ax.text(len(ms) - 0.6, ref.get_ydata()[0] + 0.012, "NG-SAC-M", ha="right", va="bottom", fontsize=5.5,
                    color=INK, bbox={"fc": "white", "ec": "none", "pad": 0.5})
        _style(ax)
    fig.tight_layout()
    return fig, ["sgds/seed_level_test2_r30_final.csv"], (
        "SGDS ablation on test2 (mean over the 4 scenarios; NG-SAC-M seeds 0-4 as base): CTFI (noinv) and Urgent "
        "on-time rate; error bars = std over the 5 base seeds; 'E' = energy ratio vs NG-SAC-M (mean over "
        "scenarios); dashed = NG-SAC-M.")


def fig_noise(p, plt):
    """5. Noise robustness: CTFI and D_U with Gaussian noise (std 0, 0.05, 0.10 s) on SGDS's predicted latency (test2)."""
    levels = [(0.0, "final", "SGDS-final"), (0.05, "noise05", "SGDS-final~noise0.05"),
              (0.10, "noise10", "SGDS-final~noise0.1")]
    rows = []
    for lv, tag, m in levels:
        f = p.sg / f"seed_level_test2_r30_{tag}.csv"
        if f.exists():
            st = seed_table(p, (tag,))
            for name, mm in (("SGDS", m), ("NG-SAC-M", "NG-SAC-M")):
                for metric in ("CTFI_noinv", "D_U"):
                    mu, sd, n = agg(st, mm, metric)
                    rows.append({"level": lv, "who": name, "metric": metric, "mu": mu, "sd": sd, "n": n})
    d = pd.DataFrame(rows)
    if d.empty or d["level"].nunique() < 2:
        raise Missing("fewer than 2 noise levels in sgds/seed_level_test2_r30_{final,noise05,noise10}.csv")
    fig, axs = plt.subplots(1, 2, figsize=(COL_W, 1.8))
    for ax, metric, t in zip(axs, ("CTFI_noinv", "D_U"), ("(a) CTFI (noinv)", "(b) $D_U$")):
        for who, c, mk in (("NG-SAC-M", INK2, "s"), ("SGDS", BLUE, "o")):
            q = d[(d["who"] == who) & (d["metric"] == metric)].sort_values("level")
            ax.errorbar(q["level"], q["mu"], yerr=np.nan_to_num(q["sd"]), fmt=f"-{mk}", color=c, ms=3.5,
                        mec="white", mew=0.5, elinewidth=0.6, capsize=1.5, label=who)
        ax.set_xticks([0, 0.05, 0.10])
        ax.set_xlabel("Prediction noise std (s)")
        ax.set_ylim(0.3, 1.02)
        ax.set_title(t)
        _style(ax)
    axs[0].legend(frameon=False, loc="lower left")
    fig.tight_layout()
    return fig, ["sgds/seed_level_test2_r30_{final,noise05,noise10}.csv"], (
        "Robustness of SGDS to errors in its completion-time model on test2 (mean over scenarios): Gaussian noise "
        "(std 0, 0.05, 0.10 s) added to the predicted latencies; NG-SAC-M does not use the predictions and is shown "
        "as reference; error bars = std over the 5 NG-SAC-M base seeds.")


def fig_base_policies(p, plt):
    """6. SGDS on different base policies: base alone vs base + SGDS (test2)."""
    sm = seed_table(p)
    pairs = [("NG-SAC-M", "NG-SAC-M", "SGDS-final"), ("ours_act", "ours_act_b0.2", "SGDS-final@ours_act_b0.2"),
             ("Priority rule\n(host)", "PriorityRule(host)", "SGDS-final@priority")]
    have = set(sm["method"])
    pairs = [q for q in pairs if q[1] in have and q[2] in have]
    if not pairs:
        raise Missing("no base / SGDS pair in the seed-level files")
    fig, axs = plt.subplots(1, 2, figsize=(COL_W, 1.95))
    for ax, metric, t in zip(axs, ("D_U", "CTFI_noinv"), ("(a) $D_U$", "(b) CTFI (noinv)")):
        for i, (lab, off, on) in enumerate(pairs):
            for j, (m, c, h, l) in enumerate(((off, "#c3c2b7", "", "base alone"), (on, BLUE, "", "base + SGDS"))):
                mu, sd, _ = agg(sm, m, metric)
                ax.bar(i - 0.18 + j * 0.36, mu, 0.34, color=c, hatch=h, edgecolor="white", lw=0.4,
                       label=l if i == 0 else None, yerr=None if np.isnan(sd) else [sd],
                       error_kw={"elinewidth": 0.6, "capsize": 1.2, "ecolor": INK})
        ax.set_xticks(range(len(pairs)))
        ax.set_xticklabels([f"{q[0]}\n(n={nseeds(sm, q[1])})" for q in pairs], fontsize=5.6)
        ax.set_ylim(0, 1.05)
        ax.set_title(t)
        _style(ax)
    axs[0].legend(frameon=False, loc="upper left", fontsize=5.6)
    fig.tight_layout()
    return fig, ["sgds/seed_level_test2_r30_{final,act,base}.csv"], (
        "SGDS over three base policies on test2 (mean over scenarios): the base policy alone vs with the SGDS "
        "shield; n = training seeds of the base (priority rule in host mode, 1 seed, no error bar); error bars = "
        "std over training seeds.")


def fig_reward_ablation(p, plt):
    """7. Reward ablation ours_act vs v1_act vs v2_act (D15), test2, seed counts in labels."""
    sm = seed_table(p)
    ms = present(sm, ["ours_act_b0.2", "v1_act_b0.2", "v2_act_b0.2"], 2)
    ms = (["NG-SAC-M"] if "NG-SAC-M" in set(sm["method"]) else []) + ms
    fig, axs = plt.subplots(1, 2, figsize=(DBL_W * 0.75, 2.0), sharey=True)
    groups = SCEN + ["all"]
    for ax, metric, t in zip(axs, ("D_U", "CTFI_noinv"), ("(a) Urgent on-time $D_U$", "(b) CTFI (noinv)")):
        _grouped(ax, sm, ms, metric, groups)
        ax.set_ylim(0, 1)
        ax.set_title(t)
        _style(ax)
    h, lab = axs[0].get_legend_handles_labels()
    _legend(fig, h, [f"{l} (n={nseeds(sm, m)})" for l, m in zip(lab, ms)], ncol=len(ms))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    return fig, ["sgds/seed_level_test2_r30_compare.csv"], (
        "Reward-term ablation (D15) on test2: action-aware SHAP term (ours_act) vs constant factor (v1_act) and one "
        "random non-server feature (v2_act), all beta 0.2, 300 episodes; n = training seeds; error bars = std over "
        "training seeds.")


def fig_class_gap(p, plt):
    """8. Class gap D_I - D_U per scenario and priority inversions per method (test2)."""
    sm = seed_table(p)
    ms = present(sm, MAIN, 2)
    fig, axs = plt.subplots(1, 2, figsize=(DBL_W * 0.75, 2.0), gridspec_kw={"width_ratios": [2.2, 1]})
    _grouped(axs[0], sm, ms, "gap", SCEN + ["all"])
    axs[0].axhline(0, color=INK, lw=0.6)
    axs[0].set_ylabel("$D_I - D_U$")
    axs[0].set_title("(a) Informative-Urgent gap")
    _style(axs[0])
    for i, m in enumerate(ms):
        mu, sd, _ = agg(sm, m, "inversions")
        _bar(axs[1], i, mu, 0.7, m, err=[sd])
    axs[1].set_xticks(range(len(ms)))
    axs[1].set_xticklabels([label(m) for m in ms], rotation=35, ha="right", fontsize=5.8)
    axs[1].set_ylim(0, 2.1)
    axs[1].set_yticks([0, 1, 2])
    axs[1].set_title("(b) Priority inversions (0-2)")
    _style(axs[1])
    _legend(fig, ncol=len(ms))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    return fig, ["sgds/seed_level_test2_r30_{final,compare}.csv"], (
        "Gap between Informative and Urgent on-time rate per scenario (a) and number of priority inversions "
        "(D_U < D_A, D_A < D_I; mean over scenarios) (b) on test2; error bars = std over training seeds.")


def fig_cost_ratios(p, plt):
    """9. Energy and latency ratio vs NG-SAC-M per scenario, with the 1.10 limit (test2)."""
    sm = seed_table(p)
    ms = present(sm, [m for m in MAIN if m != "NG-SAC-M"], 1)
    fig, axs = plt.subplots(1, 2, figsize=(DBL_W * 0.75, 2.0), sharey=False)
    for ax, metric, t in zip(axs, ("energy_ratio", "latency_ratio"), ("(a) Energy ratio", "(b) Latency ratio")):
        _dots(ax, sm, ms, metric, SCEN + ["all"], ylim=(0.9, 1.3))
        ax.axhline(1.10, color=INK, ls="--", lw=0.7, label="+10 % limit")
        ax.axhline(1.0, color=MUTED, ls=":", lw=0.6, label="NG-SAC-M")
        ax.set_title(t)
        _style(ax)
    axs[0].set_ylabel("Ratio vs NG-SAC-M")
    _legend(fig, ncol=len(ms) + 2)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    return fig, ["sgds/seed_level_test2_r30_{final,compare}.csv"], (
        "Mean energy and latency per message relative to NG-SAC-M (same scenario) on test2; dashed = +10 % limit "
        "of the success criteria; triangles at the top edge = values above 1.3 (printed); error bars = std over "
        "training seeds.")


def fig_guardrails(p, plt):
    """10. Device and patient guardrails (Jain of on-time delivery) relative to NG-SAC-M, 0.95 line (test2)."""
    sm = seed_table(p)
    ms = present(sm, [m for m in MAIN if m != "NG-SAC-M"], 1)
    fig, axs = plt.subplots(1, 2, figsize=(DBL_W * 0.75, 2.0), sharey=True)
    for ax, metric, t in zip(axs, ("guard_device_ratio", "guard_patient_ratio"),
                             ("(a) Device types", "(b) Patients")):
        _dots(ax, sm, ms, metric, SCEN + ["all"])
        ax.axhline(0.95, color=INK, ls="--", lw=0.7, label="0.95 limit")
        ax.axhline(1.0, color=MUTED, ls=":", lw=0.6, label="NG-SAC-M")
        ax.set_title(t)
        _style(ax)
    axs[0].set_ylabel("Jain ratio vs NG-SAC-M")
    _legend(fig, ncol=len(ms) + 2)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    return fig, ["sgds/seed_level_test2_r30_{final,compare}.csv"], (
        "Guardrails on test2: Jain index of on-time delivery across device types (a) and across the 50 patients "
        "(b), relative to NG-SAC-M; dashed = 0.95 limit of the success criteria; error bars = std over training seeds.")


def fig_shap(p, plt):
    """11. Step B SHAP diagnosis (validation): mean |Delta| per feature and class; SGDS server weights rho."""
    sel = json.loads(p.need("shap_selection.json").read_text())
    feats = sel["features"]
    loads = [f for f in feats if f.startswith("load_s")]
    fig, axs = plt.subplots(1, 2, figsize=(DBL_W, 2.6), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axs[0]
    y = np.arange(len(feats))
    for i, k in enumerate(CLASSES):
        md = sel["classes"][k]["mean_abs_delta"]
        ax.barh(y - 0.3 + i * 0.27, [md[f] for f in feats], 0.26, color=CLASS_RAMP[k], edgecolor="white", lw=0.3,
                label=k)
    for f in loads:
        ax.axhspan(feats.index(f) - 0.45, feats.index(f) + 0.45, color="#f0efec", zorder=0)
    ax.set_yticks(y)
    ax.set_yticklabels(feats, fontsize=5.8)
    for t in ax.get_yticklabels():
        if t.get_text() in loads:
            t.set_fontweight("bold")
    ax.invert_yaxis()
    ax.set_xlabel("mean $|\\Delta|$ (late - on-time SHAP), 3 seeds")
    ax.set_title("(a) SHAP late vs on-time, VALIDATION (server loads shaded)")
    ax.legend(frameon=False, loc="center right")
    _style(ax, "x")
    ax = axs[1]
    from agents.sgds import shap_rho        # same weights as the shield uses (D20)
    rho = shap_rho(sel, "final")
    rmin = None
    if (p.sg / "chosen.json").exists():
        rmin = json.loads((p.sg / "chosen.json").read_text())["chosen"]["rho_min"]
    for i, k in enumerate(CLASSES):
        ax.bar(np.arange(5) - 0.27 + i * 0.27, rho[k], 0.26, color=CLASS_RAMP[k], edgecolor="white", lw=0.3,
               label=k)
    if rmin is not None:
        ax.axhline(rmin, color=INK, ls="--", lw=0.7, label=f"$\\rho_{{min}}$ = {rmin}")
    ax.set_xticks(range(5))
    ax.set_xticklabels([f"s{j + 1}" for j in range(5)])
    ax.set_ylabel("$\\rho_{kj}$ (max-normalised)")
    ax.set_title("(b) SGDS server weights $\\rho$")
    ax.legend(frameon=False, fontsize=5.6, loc="upper right")
    _style(ax)
    fig.tight_layout()
    return fig, ["shap_selection.json", "sgds/chosen.json"], (
        "SHAP diagnosis of NG-SAC-M (Step B, validation logs, 3 seeds): (a) mean |Delta| between late and on-time "
        "messages per feature and class, server-load features shaded; (b) SGDS per-class server weights rho "
        "(load_s1-s5 |Delta|, max-normalised) and the validation-selected reservation threshold rho_min.")


def fig_gap_diagnostic(p, plt):
    """12. Gap diagnostic (validation): action shares and energy share per class, policies vs MILP; saveable late Urgent."""
    d = pd.read_csv(p.need("diagnose_gap/diagnose_gap.csv"))
    pol = [q for q in ("ngsac_m", "static_penalty_b0.2", "ours_act_b0.2", "ours_act_q_b0.2", "milp_e110")
           if q in set(d["method"])]
    plab = {"ngsac_m": "NG-SAC-M", "static_penalty_b0.2": "Static", "ours_act_b0.2": "ours_act\n(100 ep)",
            "ours_act_q_b0.2": "ours_act_q\n(100 ep)", "milp_e110": "MILP\n$\\leq$1.10 E"}
    pcol = {"ngsac_m": INK2, "static_penalty_b0.2": AQUA, "ours_act_b0.2": ORANGE, "ours_act_q_b0.2": "#f3a07c",
            "milp_e110": "white"}
    acts = ["local"] + [f"s{j}" for j in range(1, 6)]
    acol = ["#52514e", "#cde2fb", "#9ec5f4", "#6da7ec", "#2a78d6", "#184f95"]   # local + blue ramp (s1 fastest)

    def wmean(g, c, w="n_msgs"):
        return np.average(g[c], weights=g[w]) if g[w].sum() > 0 else np.nan

    fig = plt.figure(figsize=(DBL_W, 2.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[2.4, 1.3, 0.9], wspace=0.35)
    ax = fig.add_subplot(gs[0])
    xt, xl = [], []
    for ci, k in enumerate(CLASSES):
        for pi, q in enumerate(pol):
            g = d[(d["method"] == q) & (d["class"] == k)]
            x = ci * (len(pol) + 1) + pi
            bot = 0.0
            for a, c in zip(acts, acol):
                v = wmean(g, f"share_{a}")
                ax.bar(x, v, 0.8, bottom=bot, color=c, edgecolor="white", lw=0.3,
                       label=a if (ci, pi) == (0, 0) else None)
                bot += v
            xt.append(x)
            xl.append(plab[q].split("\n")[0])
        ax.text(ci * (len(pol) + 1) + (len(pol) - 1) / 2, 1.04, k, ha="center", fontsize=6.5)
    ax.set_xticks(xt)
    ax.set_xticklabels(xl, rotation=60, ha="right", fontsize=5.2)
    ax.set_ylim(0, 1.1)
    ax.set_yticks([0, 0.5, 1])
    ax.set_ylabel("Action share")
    ax.set_title("(a) Actions per class, VALIDATION", pad=10)
    ax.legend(frameon=False, ncol=6, fontsize=5.4, loc="upper center", bbox_to_anchor=(0.5, -0.42),
              handlelength=1)
    _style(ax)
    ax = fig.add_subplot(gs[1])
    w = 0.82 / len(pol)
    for pi, q in enumerate(pol):
        v = [d[(d["method"] == q) & (d["class"] == k)]["energy_share"].mean() for k in CLASSES]
        ax.bar(np.arange(3) - 0.41 + (pi + 0.5) * w, v, w, color=pcol[q], edgecolor=INK if q == "milp_e110" else "white",
               hatch="////" if q == "milp_e110" else "", lw=0.4, label=plab[q].replace("\n", " "))
    ms = [d[(d["method"] == pol[0]) & (d["class"] == k)]["msg_share"].mean() for k in CLASSES]
    ax.plot(np.arange(3), ms, "_", ms=14, mew=1.2, color=INK, label="message share")
    ax.set_xticks(range(3))
    ax.set_xticklabels(CLASSES, fontsize=6)
    ax.set_ylabel("Share of total energy")
    ax.set_title("(b) Energy share per class")
    ax.legend(frameon=False, fontsize=5.2, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.16),
              handlelength=1.2, columnspacing=0.8)
    _style(ax)
    ax = fig.add_subplot(gs[2])
    pu = [q for q in pol if q != "milp_e110"]
    for i, q in enumerate(pu):
        g = d[(d["method"] == q) & (d["class"] == "Urgent")]
        ax.bar(i, wmean(g, "late_saveable_now", "n_late"), 0.7, color=pcol[q], edgecolor="white", lw=0.4)
    ax.set_xticks(range(len(pu)))
    ax.set_xticklabels([plab[q].split("\n")[0] for q in pu], rotation=45, ha="right", fontsize=5.6)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Share of late Urgent")
    ax.set_title("(c) Late Urgent saveable")
    _style(ax)
    fig.subplots_adjust(bottom=0.3, top=0.86, left=0.07, right=0.99)
    return fig, ["diagnose_gap/diagnose_gap.csv"], (
        "Gap diagnostic on validation logs (pooled over scenarios): (a) action shares per class (local, servers "
        "s1-s5, s1 fastest) for the policies and the within-budget MILP solution; (b) share of total energy spent "
        "per class (tick = share of messages); (c) share of late Urgent messages that some action could have "
        "delivered on time at the same state ('saveable'). 100 ep = 100-episode screen runs (seeds 0-1).")


def fig_bounds(p, plt):
    """13. Bounds on Urgent on-time per scenario: NG-SAC-M, earliest-finish, SGDS, MILP within budget / unconstrained."""
    b = pd.read_csv(p.need("bounds/bounds_summary.csv")).set_index(["part", "scenario"])
    try:
        sm = seed_table(p)
    except Missing:
        sm = None
    series = []
    for key, lab, c, h in (("NG-SAC-M", "NG-SAC-M (5 seeds)", INK2, ""),
                           ("efenv", "Earliest finish (env)", "#c3c2b7", "...."),
                           ("SGDS-final", "SGDS (5 seeds)", BLUE, ""),
                           ("milp_e110", "MILP, energy $\\leq$ 1.10 x ref", "white", "////"),
                           ("milp", "MILP, unconstrained", "white", "xxxx")):
        if key in ("NG-SAC-M", "SGDS-final"):
            if sm is None or key not in set(sm["method"]):
                continue
            vals = [agg(sm, key, "D_U", sc) for sc in SCEN]
            series.append((lab, c, h, [v[0] for v in vals], [v[1] for v in vals]))
        elif any((key, sc) in b.index for sc in SCEN):
            series.append((lab, c, h, [b.loc[(key, sc), "D_U"] if (key, sc) in b.index else np.nan for sc in SCEN],
                           None))
    if len(series) < 2:
        raise Missing("bounds_summary.csv has too few parts")
    fig, ax = plt.subplots(figsize=(COL_W, 2.2))
    w = 0.84 / len(series)
    for i, (lab, c, h, v, e) in enumerate(series):
        ax.bar(np.arange(4) - 0.42 + (i + 0.5) * w, v, w, color=c, hatch=h, label=lab, lw=0.4,
               edgecolor=INK if c == "white" else "white",
               yerr=None if e is None else np.nan_to_num(e), error_kw={"elinewidth": 0.6, "capsize": 1, "ecolor": INK})
    ax.set_xticks(range(4))
    ax.set_xticklabels([SC_LABEL[s] for s in SCEN])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Urgent on-time $D_U$ (test2)")
    ax.legend(frameon=False, fontsize=5.4, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    _style(ax)
    fig.tight_layout()
    return fig, ["bounds/bounds_summary.csv", "sgds/seed_level_test2_r30_final.csv"], (
        "Urgent on-time rate on test2 for NG-SAC-M and SGDS (mean over 5 seeds, error bars = std over seeds) and "
        "diagnostic bounds: earliest-finish rule in the environment (30 shifts) and MILP optimum on 10 fixed shifts "
        "of NG-SAC-M seed 0, with total energy <= 1.10 x that run (some shifts use the best heuristic when the "
        "time limit ended) and unconstrained.")


def fig_training(p, plt, window=20):
    """14. Training curves: per-episode D_U and MDR (rolling mean), seeds thin, mean bold."""
    fams = [("NG-SAC-M", "ngsac_m"), ("static_penalty_b0.2", "static_penalty_b0.2"), ("ours_act_b0.2", "ours_act_b0.2")]
    logs = {}
    for m, pre in fams:
        fs = sorted((p.sev / "runs").glob(f"{pre}_seed[0-9]/train_log.csv"))
        if fs:
            logs[m] = [pd.read_csv(f) for f in fs]
    if not logs:
        raise Missing("no runs/<method>_seed<s>/train_log.csv")
    fig, axs = plt.subplots(1, 2, figsize=(DBL_W * 0.75, 2.0), sharex=True)
    for ax, metric, t in zip(axs, ("D_U", "MDR"), ("(a) Urgent on-time $D_U$", "(b) Overall MDR")):
        for m, ls in logs.items():
            curves = [l.set_index("episode")[metric].rolling(window, min_periods=window).mean() for l in ls]
            for c in curves:
                ax.plot(c.index, c.values, color=color(m), lw=0.4, alpha=0.5)
            mean = pd.concat(curves, axis=1).mean(axis=1)
            ax.plot(mean.index, mean.values, color=color(m), lw=1.4, label=f"{label(m)} (n={len(ls)})")
        ax.set_xlabel("Training episode")
        ax.set_title(t)
        _style(ax)
    _legend(fig, ncol=3)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    return fig, ["runs/{ngsac_m,static_penalty_b0.2,ours_act_b0.2}_seed<s>/train_log.csv"], (
        f"Training curves: per-episode Urgent on-time rate and MDR, rolling mean over {window} episodes (5 cycles "
        "of the 4 scenarios, D3); thin lines = training seeds, bold = mean over seeds; n = seeds.")


def fig_overrides(p, plt):
    """15. SGDS override, local-rescue and budget-block rates per variant (shield counters, test2).
    The per-scenario and per-class split needs SGDS message logs, which sgds_run does not save (listed as
    skipped in the index)."""
    fs = sorted(p.sg.glob("shield_stats_test2_r30_*.csv"))
    if not fs:
        raise Missing("missing sgds/shield_stats_test2_r30_*.csv")
    s = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True).drop_duplicates(["method", "seed"])
    s = s[s["method"].str.startswith("SGDS-")]
    if s.empty:
        raise Missing("no SGDS rows in shield_stats")
    for c in ("overrides", "local_rescues", "budget_blocks"):
        s[c + "_rate"] = s[c] / s["messages"]
    order = [m for m in STYLE if m in set(s["method"])]
    fig, ax = plt.subplots(figsize=(COL_W, 2.2))
    cols = (("overrides_rate", "override", BLUE, ""), ("local_rescues_rate", "local rescue", "#86b6ef", "...."),
            ("budget_blocks_rate", "budget block", "#c3c2b7", "////"))
    for j, (c, lab, col, h) in enumerate(cols):
        g = s.groupby("method")[c]
        mu, sd = g.mean().reindex(order), g.std().reindex(order)
        ax.bar(np.arange(len(order)) - 0.27 + j * 0.27, mu, 0.26, color=col, hatch=h, edgecolor="white", lw=0.4,
               yerr=np.nan_to_num(sd), error_kw={"elinewidth": 0.6, "capsize": 1, "ecolor": INK}, label=lab)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([label(m).replace(" (shuffled SHAP)", "") for m in order], rotation=40, ha="right",
                       fontsize=5.6)
    ax.set_ylabel("Share of messages")
    ax.legend(frameon=False, fontsize=5.6, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    _style(ax)
    fig.tight_layout()
    return fig, ["sgds/shield_stats_test2_r30_*.csv"], (
        "SGDS intervention rates on test2 (all scenarios pooled): share of messages where the shield overrode the "
        "base action, rescued a local action, or had an override blocked by the energy/latency budget; error bars "
        "= std over base seeds. Per-scenario and per-class rates are not available (no SGDS message logs saved).")


def welch_ci(a, b, level=0.95):
    """Mean difference a - b and its Welch confidence interval; NaN CI if a side has < 2 values (ours)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a.mean() - b.mean()
    if len(a) < 2 or len(b) < 2:
        return d, np.nan
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    if se == 0:
        return d, 0.0
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    return d, stats.t.ppf(0.5 + level / 2, df) * se


def fig_urgent_delta(p, plt):
    """16. Urgent on-time improvement over NG-SAC-M per scenario, 95 % Welch CI on seed means (test2)."""
    sm = seed_table(p)
    if "NG-SAC-M" not in set(sm["method"]):
        raise Missing("NG-SAC-M not in the seed-level files")
    ms = [m for m in STYLE if m in set(sm["method"]) and m != "NG-SAC-M" and "noise" not in m
          and "(host)" not in m]
    groups = SCEN + ["all"]
    fig, axs = plt.subplots(1, 5, figsize=(DBL_W, 0.3 + 0.17 * len(ms)), sharey=True)
    for ax, sc in zip(axs, groups):
        base = sm[(sm["method"] == "NG-SAC-M") & (sm["scenario"] == sc)]["D_U"]
        for i, m in enumerate(ms):
            a = sm[(sm["method"] == m) & (sm["scenario"] == sc)]["D_U"]
            if a.empty:
                continue
            dlt, ci = welch_ci(a, base)
            ax.errorbar(dlt, i, xerr=None if np.isnan(ci) else ci, fmt="o", ms=3.2, mfc=color(m),
                        mec=INK if hatch(m) else "white", mew=0.5, ecolor=INK, elinewidth=0.6, capsize=1)
        ax.axvline(0, color=INK, lw=0.6)
        ax.set_title(SC_LABEL[sc].replace("\n", " "))
        ax.set_xlabel("$\\Delta D_U$")
        _style(ax, "x")
    axs[0].set_yticks(range(len(ms)))
    axs[0].set_yticklabels([f"{label(m)} (n={nseeds(sm, m)})" for m in ms], fontsize=5.6)
    axs[0].invert_yaxis()
    fig.tight_layout(w_pad=0.4)
    return fig, ["sgds/seed_level_test2_r30_*.csv"], (
        "Change in Urgent on-time rate vs NG-SAC-M on test2 per scenario: difference of seed means with a 95 % "
        "Welch confidence interval (no interval for methods with one seed); n = training seeds.")


OUTAGE_METHODS = ["NG-SAC-M", "priority_rule", "static_penalty_b0.2", "ours_act_b0.2", "SGDS-final",
                  "SGDS-random", "SGDS-speed"]


def fig_outage(p, plt):
    """D21 ServerOutage stress test (ours): on-time rate per class with and without the outage, per method.
    Data: outage/seed_level.csv (experiments.outage --analyze; test2, outage-free rows = saved test2 runs)."""
    sm = pd.read_csv(p.need("outage/seed_level.csv"))
    ms = [m for m in OUTAGE_METHODS if m in set(sm["method"])]
    fig, axs = plt.subplots(2, 1, figsize=(DBL_W, 4.3), sharey=True)
    w = 0.13
    for ax, base in zip(axs, ("Normal", "MassCasualty")):
        for i, m in enumerate(ms):
            for c, k in enumerate(CLASSES):
                for o, sc in enumerate((base, f"{base}+Outage")):
                    v = sm[(sm["method"] == m) & (sm["scenario"] == sc)][f"D_{k[0]}"]
                    if v.empty:
                        continue
                    x = i + (2 * c + o - 2.5) * w
                    col = CLASS_RAMP[k]
                    err = v.std() if len(v) > 1 else None
                    ax.bar(x, v.mean(), w, color=col if o else "white", edgecolor=col, lw=0.6,
                           hatch="" if o else "//////", yerr=err,
                           error_kw={"elinewidth": 0.5, "capsize": 1.0, "ecolor": INK})
        ax.set_xticks(range(len(ms)))
        ax.set_xticklabels([f"SGDS-{label(m)}" if m in ABL[1:] else label(m) for m in ms], fontsize=6)
        ax.set_ylim(0, 1)
        ax.set_ylabel("On-time share $D_k$")
        ax.set_title(f"{base}: without vs with server 1 down (steps 167-333)")
        _style(ax)
    from matplotlib.patches import Patch
    h = [Patch(facecolor=CLASS_RAMP[k], edgecolor=CLASS_RAMP[k], label=f"{k}, outage") for k in CLASSES]
    h += [Patch(facecolor="white", edgecolor=CLASS_RAMP[k], hatch="//////", label=f"{k}, no outage")
          for k in CLASSES]
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    _legend(fig, h, [x.get_label() for x in h], ncol=6, y=0.93)
    return fig, ["outage/seed_level.csv"], (
        "ServerOutage stress test (D21, unseen, test2, no retraining or retuning): on-time share per class without "
        "(hatched) and with (solid) server 1 down for steps 167-333, Normal and MassCasualty mixes; error bars = "
        "std over training seeds (the priority rule has one seed).")


FIGS = {
    "main_classes": fig_main_classes, "ctfi": fig_ctfi, "tradeoff": fig_tradeoff,
    "sgds_ablation": fig_sgds_ablation, "noise": fig_noise, "base_policies": fig_base_policies,
    "reward_ablation": fig_reward_ablation, "class_gap": fig_class_gap, "cost_ratios": fig_cost_ratios,
    "guardrails": fig_guardrails, "shap": fig_shap, "gap_diagnostic": fig_gap_diagnostic, "bounds": fig_bounds,
    "training": fig_training, "overrides": fig_overrides, "urgent_delta": fig_urgent_delta,
    "outage": fig_outage,
}
NOT_POSSIBLE = {   # parts of the requested figures that the saved files cannot support (listed in the index)
    "overrides": "per-scenario and per-class override rates: sgds_run saves only per-seed shield counters "
                 "(shield_stats_*.csv), no SGDS message logs",
}


def main(argv=None):
    """Draw the chosen figures; write figures_index.md (file, data source, caption, skipped)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--fig", nargs="+", choices=list(FIGS))
    ap.add_argument("--sev", help="results folder (default results/sev)")
    ap.add_argument("--out", help="output folder (default <sev>/figures/paper)")
    args = ap.parse_args(argv)
    names = list(FIGS) if args.all or not args.fig else args.fig
    p = Paths(args.sev, args.out)
    p.out.mkdir(parents=True, exist_ok=True)
    plt = _plt()
    done, skipped = [], []
    for i, n in enumerate(FIGS, 1):
        if n not in names:
            continue
        try:
            fig, src, cap = FIGS[n](p, plt)
        except Missing as e:
            skipped.append((i, n, str(e)))
            print(f"skip {i:2d} {n}: {e}")
            continue
        stem = f"fig{i:02d}_{n}"
        fig.savefig(p.out / f"{stem}.pdf", bbox_inches="tight")
        fig.savefig(p.out / f"{stem}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
        done.append((stem, src, cap))
        print(f"saved {stem}.pdf/.png")
    reg = p.out / "figures_index.json"     # merged with earlier runs, so --fig keeps the other entries
    old = json.loads(reg.read_text()) if reg.exists() else {"done": {}, "skipped": {}}
    for s, src, c in done:
        old["done"][s] = [src, c]
        old["skipped"].pop(s.split("_", 1)[1], None)
    for i, n, why in skipped:
        old["skipped"][n] = [i, why]
        old["done"] = {k: v for k, v in old["done"].items() if k.split("_", 1)[1] != n}
    reg.write_text(json.dumps(old, indent=1), encoding="utf-8")
    done = [(s, *old["done"][s]) for s in sorted(old["done"])]
    skipped = sorted((i, n, why) for n, (i, why) in old["skipped"].items())
    lines = ["# Paper figures", "",
             "Made by `python -m experiments.figures --all` from saved result files only (paths relative to "
             "`results/sev/`). Error bars = std over training seeds unless the caption says otherwise.", "",
             "| File | Data source | Caption |", "| --- | --- | --- |"]
    lines += [f"| {s}.pdf / {s}.png | {', '.join(f'`{x}`' for x in src)} | {c} |" for s, src, c in done]
    lines += ["", "## Skipped", ""]
    lines += [f"- fig{i:02d}_{n}: {why}" for i, n, why in skipped] or ["- none"]
    lines += [f"- {n} (partly): {why}" for n, why in NOT_POSSIBLE.items()]
    (p.out / "figures_index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(done)} figures in {p.out}; skipped {len(skipped)}")
    return done, skipped


if __name__ == "__main__":
    main()
