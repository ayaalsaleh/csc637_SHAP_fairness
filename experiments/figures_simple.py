"""Second, simpler set of paper figures in classic IEEE style (ours: S1-S9; experiments/figures.py is unchanged).

Style: white background, full black box, light grey dotted grid, serif font (Times / STIX) at 8 pt, single
column 3.5 x 2.4 in unless stated, no title inside the plot (captions go in LaTeX), boxed legend inside the
plot, lines with markers, plain colours, one colour per method in every figure:
  NG-SAC-M blue o, Priority rule red s, Static penalty black ^, ours_act magenta x, SGDS green d.
Error bars = std over training seeds (seed means, D5), drawn only where visible (std >= 1 % of the axis
range); rules have one seed and no error bar.

Reads only saved files under results/sev/ (the loaders of experiments/figures.py are reused):
  S1 sgds/seed_level_test2_r30_*.csv   on-time rate per class (mean over scenarios), 5 methods
  S2 same                              Urgent on-time D_U per scenario
  S3 same                              CTFI (noinv, D17) per scenario
  S4 same                              energy ratio vs NG-SAC-M per scenario, +10 % limit (broken axis)
  S5 sgds/seed_level_test2_r30_final.csv  SGDS ablation (6 variants), CTFI and D_U
  S6 sgds/seed_level_test2_r30_{final,noise05,noise10}.csv  SGDS vs prediction noise std
  S7 bounds/bounds_summary.csv + S1 files  D_U per scenario: NG-SAC-M, SGDS, earliest finish, MILP
  S8 outage/seed_level.csv             D21 outage test, D_U and CTFI
  S9 runs/<method>_seed<s>/train_log.csv  training curves (Urgent on-time, rolling mean 20)

  python -m experiments.figures_simple --all
Outputs: results/sev/figures/simple/<name>.pdf + .png (300 dpi) and index.md (shared with experiments.shap_plots).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.figures import ABL, CLASSES, SCEN, Missing, Paths, agg, present, seed_table

W1, H1 = 3.5, 2.4                       # IEEE single column (in)
COL = {"blue": "#0000ff", "red": "#ff0000", "black": "#000000", "magenta": "#ff00ff", "green": "#008000"}
GRID = "#b0b0b0"
METHODS = ["NG-SAC-M", "priority_rule", "static_penalty_b0.2", "ours_act_b0.2", "SGDS-final"]
M = {  # method -> (label, colour, marker); the same in every figure
    "NG-SAC-M": ("NG-SAC-M", COL["blue"], "o"),
    "priority_rule": ("Priority rule", COL["red"], "s"),
    "static_penalty_b0.2": ("Static penalty", COL["black"], "^"),
    "ours_act_b0.2": ("ours_act", COL["magenta"], "x"),
    "SGDS-final": ("SGDS", COL["green"], "d"),
}
SC_LABEL = {"Normal": "Normal", "FluOutbreak": "Flu", "COVIDWave": "COVID", "MassCasualty": "Mass Casualty"}
ABL_LABEL = {"SGDS-final": "final", "SGDS-random": "random", "SGDS-speed": "speed", "SGDS-minimal": "minimal",
             "SGDS-rescue": "rescue", "SGDS-uniform": "uniform"}
ABL_HATCH = {"SGDS-final": "", "SGDS-random": "////", "SGDS-speed": "\\\\\\\\", "SGDS-minimal": "xxxx",
             "SGDS-rescue": "....", "SGDS-uniform": "----"}
ERR_MIN = 0.01                           # draw an error bar only if std >= 1 % of the axis range


# ---------------------------------------------------------------- style
def style():
    """matplotlib with the classic IEEE rcParams (ours)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcdefaults()
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8,
        "ytick.labelsize": 8, "legend.fontsize": 7, "axes.edgecolor": "black", "axes.linewidth": 0.6,
        "axes.facecolor": "white", "figure.facecolor": "white", "savefig.facecolor": "white",
        "axes.grid": True, "grid.color": GRID, "grid.linestyle": ":", "grid.linewidth": 0.5,
        "axes.axisbelow": True, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
        "ytick.right": True, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.0,
        "lines.markersize": 4, "legend.frameon": True, "legend.fancybox": False, "legend.framealpha": 1.0,
        "legend.edgecolor": "black", "legend.facecolor": "white", "patch.linewidth": 0.5,
        "hatch.linewidth": 0.5, "pdf.fonttype": 42, "ps.fonttype": 42, "errorbar.capsize": 2})
    return plt


def finish(ax):
    """Full black box on all four sides and the dotted grid (in case a library turned them off)."""
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color("black")
        s.set_linewidth(0.6)
    ax.grid(False)
    ax.grid(True, axis=getattr(ax, "_grid_axis", "both"), color=GRID, ls=":", lw=0.5)
    ax.set_axisbelow(True)


def legend(ax, **kw):
    kw.setdefault("loc", "best")
    return ax.legend(frameon=True, fancybox=False, edgecolor="black", facecolor="white", framealpha=1.0,
                     borderpad=0.3, handlelength=1.8, labelspacing=0.25, **kw)


def save(fig, out, stem):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.02)


def err(sd, span):
    """Error bar value or None (NaN or not visible on an axis of height `span`)."""
    return sd if sd is not None and np.isfinite(sd) and sd >= ERR_MIN * span else None


def lab(m):
    return M[m][0]


def _line(ax, x, y, e, m, dx=0.0, **kw):
    """One method as a line with markers and (visible) std error bars; x shifted by dx so bars do not overlap."""
    _, c, mk = M[m]
    x = np.asarray(x, float) + dx
    ax.plot(x, y, color=c, marker=mk, ms=4 if mk != "x" else 4.5, mfc=c if mk != "d" else c, mew=1.0,
            label=lab(m), **kw)
    e = np.array([np.nan if v is None else v for v in e], float)
    ok = np.isfinite(e)
    if ok.any():
        ax.errorbar(x[ok], np.asarray(y)[ok], yerr=e[ok], fmt="none", ecolor=c, elinewidth=0.6, capsize=1.8)


def _scen_axis(ax):
    ax.set_xticks(range(len(SCEN)))
    ax.set_xticklabels([SC_LABEL[s] for s in SCEN])
    ax.set_xlim(-0.3, len(SCEN) - 0.7)
    ax.set_xlabel("Scenario")


def _bars(ax, groups, series, width=0.8, span=1.0):
    """Grouped bars. series = [(label, face, hatch, means, stds or None)]."""
    w = width / len(series)
    for i, (lb, face, h, mu, sd) in enumerate(series):
        x = np.arange(len(groups)) - width / 2 + (i + 0.5) * w
        e = None if sd is None else [err(v, span) for v in sd]
        e = None if e is None or all(v is None for v in e) else [0 if v is None else v for v in e]
        ax.bar(x, mu, w, color=face, hatch=h, edgecolor="black", lw=0.5, label=lb, yerr=e,
               error_kw={"elinewidth": 0.6, "capsize": 1.5, "ecolor": "black" if face != COL["black"] else "#808080"})
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups)
    ax._grid_axis = "y"                                               # bar charts: horizontal grid only


def _method_series(sm, ms, metric, groups, span):
    out = []
    for m in ms:
        r = [agg(sm, m, metric, g) for g in groups]
        out.append((lab(m), M[m][1], "", [a[0] for a in r], [a[1] for a in r]))
    return out


SRC_MAIN = ["sgds/seed_level_test2_r30_{final,compare,act,base}.csv"]


# ---------------------------------------------------------------- figures
def s1_classes(p, plt):
    sm = seed_table(p)
    ms = present(sm, METHODS, 2)
    fig, ax = plt.subplots(figsize=(W1, H1))
    _bars(ax, CLASSES, [(lab(m), M[m][1], "", *zip(*[agg(sm, m, f"D_{k[0]}")[:2] for k in CLASSES])) for m in ms],
          span=1.3)
    ax.set_ylim(0, 1.3)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_xlabel("Urgency class")
    ax.set_ylabel("On-time rate $D_k$")
    legend(ax, loc="upper center", ncol=3, columnspacing=0.8)
    return fig, SRC_MAIN, (
        "On-time rate per urgency class on test2 (seeds 200-229), mean over the 4 scenarios; bars = mean over "
        "training seeds (5; priority rule 1), error bars = std over seeds where visible.")


def _per_scenario_lines(p, plt, metric, ylabel, ylim, loc):
    sm = seed_table(p)
    ms = present(sm, METHODS, 2)
    fig, ax = plt.subplots(figsize=(W1, H1))
    span = ylim[1] - ylim[0]
    for i, m in enumerate(ms):
        r = [agg(sm, m, metric, s) for s in SCEN]
        _line(ax, range(len(SCEN)), [a[0] for a in r], [err(a[1], span) for a in r], m, dx=(i - 2) * 0.04)
    _scen_axis(ax)
    ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel)
    legend(ax, loc=loc, ncol=3, columnspacing=0.8)
    return fig, sm


def s2_urgent(p, plt):
    fig, _ = _per_scenario_lines(p, plt, "D_U", "Urgent on-time rate $D_U$", (0.0, 1.0), "lower center")
    return fig, SRC_MAIN, (
        "Urgent on-time rate per scenario on test2; mean over training seeds, error bars = std over seeds where "
        "visible (points shifted slightly left/right for legibility).")


def s3_ctfi(p, plt):
    fig, _ = _per_scenario_lines(p, plt, "CTFI_noinv", "CTFI (no-inversion targets)", (0.0, 1.1), "lower center")
    return fig, SRC_MAIN + ["theta_noinv.json (targets, via sgds_stats)"], (
        "Class-target fairness index CTFI per scenario on test2 under the no-inversion targets (D17, frozen from "
        "validation logs); mean over training seeds, error bars = std where visible.")


def s4_energy(p, plt):
    sm = seed_table(p)
    ms = present(sm, METHODS, 2)
    vals = {m: [agg(sm, m, "energy_ratio", s) for s in SCEN] for m in ms}
    lo_lim, hi_lim = (0.94, 1.14), (1.2, 3.6)
    broken = any(v[0] > lo_lim[1] for m in ms for v in vals[m])
    if broken:
        fig, (top, ax) = plt.subplots(2, 1, figsize=(W1, H1 + 0.3), sharex=True,
                                      gridspec_kw={"height_ratios": [1, 1.6], "hspace": 0.08})
        axes = (top, ax)
    else:
        fig, ax = plt.subplots(figsize=(W1, H1))
        axes = (ax,)
    for a in axes:
        for i, m in enumerate(ms):
            span = (lo_lim[1] - lo_lim[0]) if a is ax else (hi_lim[1] - hi_lim[0])
            _line(a, range(len(SCEN)), [v[0] for v in vals[m]], [err(v[1], span) for v in vals[m]], m,
                  dx=(i - 2) * 0.04)
        a.axhline(1.10, color="black", ls="--", lw=0.8, label="+10 % limit")
    ax.set_ylim(*lo_lim)
    _scen_axis(ax)
    ax.set_ylabel("Energy ratio vs NG-SAC-M" if not broken else "")
    if broken:
        top.set_ylim(*hi_lim)
        top.tick_params(axis="x", labelbottom=False)
        top.spines["bottom"].set_linestyle((0, (2, 2)))
        ax.spines["top"].set_linestyle((0, (2, 2)))
        d = 0.012                                                     # break marks on the y axes
        for a, y in ((top, 0), (ax, 1)):
            kw = dict(transform=a.transAxes, color="black", clip_on=False, lw=0.6)
            for x0 in (0, 1):
                a.plot((x0 - d, x0 + d), (y - 2.5 * d, y + 2.5 * d), **kw)
        fig.supylabel("Energy ratio vs NG-SAC-M", fontsize=8, x=0.02)
        h, lb = ax.get_legend_handles_labels()
        top.set_yticks([1.5, 2.0, 2.5, 3.0])
        top.legend(h, lb, loc="upper center", ncol=3, frameon=True, fancybox=False, edgecolor="black",
                   facecolor="white", framealpha=1.0, borderpad=0.3, labelspacing=0.25, columnspacing=0.8)
        finish(top)
    else:
        legend(ax, loc="upper left", ncol=2)
    return fig, SRC_MAIN, (
        "Energy per shift relative to NG-SAC-M (same scenario) on test2; dashed = +10 % limit of the success "
        "criteria; the y axis is broken, the upper part shows the priority rule (offloads more); mean over "
        "training seeds, error bars = std where visible.")


def s5_ablation(p, plt):
    sm = seed_table(p)
    ms = present(sm, ABL, 2)
    fig, ax = plt.subplots(figsize=(W1, H1))
    groups = ["CTFI (no-inversion)", "Urgent on-time $D_U$"]
    metrics = ("CTFI_noinv", "D_U")
    series = []
    for m in ms:
        r = [agg(sm, m, x) for x in metrics]
        series.append((ABL_LABEL[m], COL["green"] if m == "SGDS-final" else "white", ABL_HATCH[m],
                       [a[0] for a in r], [a[1] for a in r]))
    _bars(ax, groups, series, width=0.84, span=1.25)
    if "NG-SAC-M" in set(sm["method"]):
        for g, x in enumerate(metrics):
            ref = agg(sm, "NG-SAC-M", x)[0]
            ax.plot([g - 0.46, g + 0.46], [ref, ref], color=M["NG-SAC-M"][1], ls="--", lw=1.0,
                    label="NG-SAC-M" if g == 0 else None)
    ax.set_ylim(0, 1.25)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_ylabel("Value (test2)")
    legend(ax, loc="upper center", ncol=4, columnspacing=0.8)
    return fig, ["sgds/seed_level_test2_r30_final.csv"], (
        "SGDS ablation on test2 (mean over the 4 scenarios, 5 NG-SAC-M base seeds): CTFI (no-inversion targets) "
        "and Urgent on-time rate of the final shield and its variants (random = shuffled SHAP prices, speed, "
        "minimal, rescue, uniform); dashed = NG-SAC-M; error bars = std where visible.")


def s6_noise(p, plt):
    levels = [(0.0, "final", "SGDS-final"), (0.05, "noise05", "SGDS-final~noise0.05"),
              (0.10, "noise10", "SGDS-final~noise0.1")]
    rows = []
    for lv, tag, m in levels:
        if (p.sg / f"seed_level_test2_r30_{tag}.csv").exists():
            st = seed_table(p, (tag,))
            rows.append((lv, [agg(st, m, x) for x in ("D_U", "CTFI_noinv")],
                         [agg(st, "NG-SAC-M", x)[0] for x in ("D_U", "CTFI_noinv")]))
    if len(rows) < 2:
        raise Missing("fewer than 2 noise levels in sgds/seed_level_test2_r30_{final,noise05,noise10}.csv")
    fig, ax = plt.subplots(figsize=(W1, H1))
    x = [r[0] for r in rows]
    c = M["SGDS-final"][1]
    span = 1.0
    for j, (name, mfc) in enumerate((("$D_U$", c), ("CTFI", "white"))):
        y = [r[1][j][0] for r in rows]
        e = [err(r[1][j][1], span) for r in rows]
        ax.plot(x, y, color=c, marker="d", mfc=mfc, mec=c, ls="-" if j == 0 else "-.", label=f"SGDS, {name}")
        e = np.array([np.nan if v is None else v for v in e], float)
        if np.isfinite(e).any():
            ax.errorbar(np.array(x)[np.isfinite(e)], np.array(y)[np.isfinite(e)], yerr=e[np.isfinite(e)],
                        fmt="none", ecolor=c, elinewidth=0.6)
        ref = np.mean([r[2][j] for r in rows])
        ax.axhline(ref, color=M["NG-SAC-M"][1], ls="--" if j == 0 else ":", lw=1.0, label=f"NG-SAC-M, {name}")
    ax.set_xticks([0, 0.05, 0.10])
    ax.set_xticklabels(["0", "0.05", "0.10"])
    ax.set_xlim(-0.008, 0.108)
    ax.set_ylim(0, 1.1)
    ax.set_xlabel("Prediction noise std (s)")
    ax.set_ylabel("Value (test2)")
    legend(ax, loc="lower left", ncol=2, columnspacing=0.8)
    return fig, ["sgds/seed_level_test2_r30_{final,noise05,noise10}.csv"], (
        "SGDS under Gaussian noise (std 0, 0.05, 0.10 s) on its predicted completion times, test2, mean over "
        "scenarios and the 5 NG-SAC-M base seeds; NG-SAC-M does not use the predictions (dashed / dotted).")


def s7_bounds(p, plt):
    b = pd.read_csv(p.need("bounds/bounds_summary.csv")).set_index(["part", "scenario"])
    try:
        sm = seed_table(p)
    except Missing:
        sm = None
    series = []
    for key, lb, face, h in (("NG-SAC-M", "NG-SAC-M", M["NG-SAC-M"][1], ""),
                             ("SGDS-final", "SGDS", M["SGDS-final"][1], ""),
                             ("efenv", "Earliest finish", "white", "...."),
                             ("milp_e110", "MILP, energy $\\leq$ 1.10", "white", "////"),
                             ("milp", "MILP, unconstrained", "white", "xxxx")):
        if key in M:
            if sm is None or key not in set(sm["method"]):
                continue
            r = [agg(sm, key, "D_U", s) for s in SCEN]
            series.append((lb, face, h, [a[0] for a in r], [a[1] for a in r]))
        elif any((key, s) in b.index for s in SCEN):
            series.append((lb, face, h, [b.loc[(key, s), "D_U"] if (key, s) in b.index else np.nan for s in SCEN],
                           None))
    if len(series) < 2:
        raise Missing("bounds_summary.csv has too few parts")
    fig, ax = plt.subplots(figsize=(W1, H1))
    _bars(ax, [SC_LABEL[s].replace("Mass Casualty", "Mass Cas.") for s in SCEN], series, width=0.84, span=1.3)
    ax.set_ylim(0, 1.3)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_xlabel("Scenario")
    ax.set_ylabel("Urgent on-time rate $D_U$")
    legend(ax, loc="upper center", ncol=3, columnspacing=0.6)
    return fig, ["bounds/bounds_summary.csv"] + SRC_MAIN, (
        "Urgent on-time rate per scenario on test2: NG-SAC-M and SGDS (mean over 5 seeds) and diagnostic bounds: "
        "earliest-finish rule in the environment (30 shifts), MILP optimum on 10 fixed shifts of NG-SAC-M seed 0 "
        "with total energy <= 1.10 x that run, and unconstrained.")


def s8_outage(p, plt):
    sm = pd.read_csv(p.need("outage/seed_level.csv"))
    ms = [m for m in METHODS if m in set(sm["method"])]
    if len(ms) < 2:
        raise Missing("fewer than 2 methods in outage/seed_level.csv")
    scs = ["Normal+Outage", "MassCasualty+Outage"]
    fig, axs = plt.subplots(1, 2, figsize=(W1, H1), sharey=True)
    for ax, metric, xl in zip(axs, ("D_U", "CTFI_noinv"), ("Urgent on-time $D_U$", "CTFI (no-inversion)")):
        series = []
        for m in ms:
            v = [sm[(sm["method"] == m) & (sm["scenario"] == s)][metric] for s in scs]
            series.append((lab(m), M[m][1], "", [x.mean() for x in v],
                           [x.std(ddof=1) if len(x) > 1 else np.nan for x in v]))
        _bars(ax, ["Normal", "Mass Cas."], series, width=0.84, span=1.35)
        ax.set_xlabel(xl)
        ax.set_ylim(0, 1.35)
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        finish(ax)
    axs[0].set_ylabel("Value, server 1 down")
    fig.subplots_adjust(wspace=0.06)
    axs[0].set_zorder(2)                    # legend spans both panels, inside the empty top of the axes
    axs[0].legend(loc="upper center", bbox_to_anchor=(1.03, 0.985), ncol=3, frameon=True, fancybox=False,
                  edgecolor="black", facecolor="white", framealpha=1.0, borderpad=0.3, columnspacing=0.6,
                  handlelength=1.4, labelspacing=0.25)
    return fig, ["outage/seed_level.csv"], (
        "ServerOutage stress test (D21, unseen, test2, no retraining or retuning): Urgent on-time rate and CTFI "
        "(no-inversion targets) with server 1 down for steps 167-333, Normal and MassCasualty class mixes; mean "
        "over training seeds, error bars = std where visible.")


def s9_training(p, plt, window=20):
    fams = [("NG-SAC-M", "ngsac_m"), ("static_penalty_b0.2", "static_penalty_b0.2"), ("ours_act_b0.2", "ours_act_b0.2")]
    logs = {}
    for m, pre in fams:
        fs = sorted((p.sev / "runs").glob(f"{pre}_seed[0-9]/train_log.csv"))
        if fs:
            logs[m] = [pd.read_csv(f) for f in fs]
    if not logs:
        raise Missing("no runs/<method>_seed<s>/train_log.csv")
    fig, ax = plt.subplots(figsize=(W1, H1))
    for m, ls in logs.items():
        curves = pd.concat([l.set_index("episode")["D_U"].rolling(window, min_periods=window).mean() for l in ls],
                           axis=1)
        mu, sd = curves.mean(axis=1), curves.std(axis=1, ddof=1) if len(ls) > 1 else 0 * curves.mean(axis=1)
        _, c, mk = M[m]
        ax.fill_between(mu.index, mu - sd, mu + sd, color=c, alpha=0.15, lw=0)
        ax.plot(mu.index, mu.values, color=c, marker=mk, markevery=25, ms=3.5, label=f"{lab(m)} ({len(ls)} seeds)")
    ax.set_xlabel("Training episode")
    ax.set_ylabel(f"Urgent on-time $D_U$ (rolling mean {window})")
    ax.set_xlim(0, max(len(l) for ls in logs.values() for l in ls))
    ax.set_ylim(0.3, 0.6)
    legend(ax, loc="lower right")
    return fig, ["runs/{ngsac_m,static_penalty_b0.2,ours_act_b0.2}_seed<s>/train_log.csv"], (
        f"Training curves: per-episode Urgent on-time rate, rolling mean over {window} episodes (scenarios cycle, "
        "D3); line = mean over training seeds, band = +-1 std over seeds.")


FIGS = {"S1_class_ontime": s1_classes, "S2_urgent_by_scenario": s2_urgent, "S3_ctfi_by_scenario": s3_ctfi,
        "S4_energy_ratio": s4_energy, "S5_sgds_ablation": s5_ablation, "S6_sgds_noise": s6_noise,
        "S7_bounds": s7_bounds, "S8_outage": s8_outage, "S9_training": s9_training}


# ---------------------------------------------------------------- index
def write_index(out, done, skipped, notes=()):
    """Merge entries into <out>/index.json and rewrite <out>/index.md (shared with experiments.shap_plots).
    done = [(stem, sources, caption)], skipped = [(stem, reason)]."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    reg = out / "index.json"
    old = json.loads(reg.read_text(encoding="utf-8")) if reg.exists() else {"done": {}, "skipped": {}, "notes": {}}
    for s, src, c in done:
        old["done"][s] = [list(src), c]
        old["skipped"].pop(s, None)
    for s, why in skipped:
        old["skipped"][s] = why
        old["done"].pop(s, None)
    for n in notes:
        old.setdefault("notes", {})[n.split(":")[0]] = n
    reg.write_text(json.dumps(old, indent=1), encoding="utf-8")
    lines = ["# Simple paper figures (classic IEEE style)", "",
             "Made by `python -m experiments.figures_simple --all` (S1-S9) and "
             "`python -m experiments.shap_plots --check --plots` (H1-H5) from saved files only; data paths are "
             "relative to `results/sev/`. Each figure is a PDF and a 300 dpi PNG. Colours / markers: NG-SAC-M "
             "blue o, Priority rule red s, Static penalty black ^, ours_act magenta x, SGDS green d. Final "
             "comparisons use test2 (seeds 200-229); SHAP figures use the validation logs (seeds 100-109).", "",
             "| File | Data source | Caption |", "| --- | --- | --- |"]
    for s in sorted(old["done"]):
        src, c = old["done"][s]
        lines.append(f"| {s}.pdf / {s}.png | {', '.join(f'`{x}`' for x in src)} | {c} |")
    lines += ["", "## Skipped", ""]
    lines += [f"- {s}: {why}" for s, why in sorted(old["skipped"].items())] or ["- none"]
    if old.get("notes"):
        lines += ["", "## Checks", ""] + [f"- {n}" for n in old["notes"].values()]
    (out / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--fig", nargs="+", choices=list(FIGS))
    ap.add_argument("--sev", help="results folder (default results/sev)")
    ap.add_argument("--out", help="output folder (default <sev>/figures/simple)")
    args = ap.parse_args(argv)
    names = list(FIGS) if args.all or not args.fig else args.fig
    p = Paths(args.sev)
    out = Path(args.out) if args.out else p.sev / "figures" / "simple"
    plt = style()
    done, skipped = [], []
    for n in names:
        try:
            fig, src, cap = FIGS[n](p, plt)
        except Missing as e:
            skipped.append((n, str(e)))
            print(f"skip {n}: {e}")
            continue
        for ax in fig.axes:
            finish(ax)
        save(fig, out, n)
        plt.close(fig)
        done.append((n, src, cap))
        print(f"saved {n}.pdf/.png")
    write_index(out, done, skipped)
    print(f"{len(done)} figures in {out}; skipped {len(skipped)}")
    return done, skipped


if __name__ == "__main__":
    main()
