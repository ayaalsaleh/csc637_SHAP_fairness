"""Paper figures in an alternative classic IEEE style (ours: S1-S12; the main style is experiments/plot_main_figures.py).

Style: white background, full black box, light grey dotted grid, serif font (Times / STIX) at 8 pt, single
column 3.5 x 2.4 in unless stated, no title inside the plot (captions go in LaTeX), boxed legend inside the
plot, lines with markers, plain colours, one colour per method in every figure:
  NG-SAC-M blue o, Priority rule red s, Static penalty black ^, ours_act magenta x, SGDS green d.
Error bars = std over training seeds (seed means, D5), drawn only where visible (std >= 1 % of the axis
range); rules have one seed and no error bar.

Reads only saved files under results/sev/ (the loaders of experiments/plot_supplementary_figures.py are reused):
  S1 sgds/seed_level_test2_r30_*.csv   on-time rate per class (mean over scenarios), 5 methods
  S2 same                              Urgent on-time D_U per scenario
  S3 same                              CTFI (noinv, D17) per scenario
  S4 same                              energy ratio vs NG-SAC-M per scenario, +10 % limit (broken axis)
  S5 sgds/seed_level_test2_r30_final.csv  SGDS ablation (6 variants), CTFI and D_U
  S6 sgds/seed_level_test2_r30_{final,noise05,noise10}.csv  SGDS vs prediction noise std
  S7 bounds/bounds_summary.csv + S1 files  D_U per scenario: NG-SAC-M, SGDS, earliest finish, MILP
  S8 outage/seed_level.csv             D21 outage test, D_U and CTFI
  S9 runs/<method>_seed<s>/train_log.csv  training curves (Urgent on-time, rolling mean 20)

  python -m experiments.plot_alternative_style --all
Outputs: results/sev/figures/alternative_style/<name>.pdf + .png (300 dpi) and index.json (shared with
experiments.shap_plots); the human-readable index of all figure folders is results/sev/figures/README.md.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.plot_supplementary_figures import ABL, CLASSES, SCEN, Missing, Paths, agg, present, seed_table

W1, H1 = 3.5, 2.4                       # IEEE single column (in)
COL = {"blue": "#0000ff", "red": "#ff0000", "black": "#000000", "magenta": "#ff00ff", "green": "#008000"}
GRID = "#b0b0b0"
METHODS = ["NG-SAC-M", "priority_rule", "static_penalty_b0.2", "ours_act_b0.2", "SGDS-final"]
M = {  # method -> (label, colour, marker); the same in every figure
    "NG-SAC-M": ("NG-SAC-M [9]", COL["blue"], "o"),
    "priority_rule": ("Priority rule", COL["red"], "s"),
    "static_penalty_b0.2": ("Static penalty", COL["black"], "^"),
    "ours_act_b0.2": ("SHAP reward", COL["magenta"], "x"),
    "SGDS-final": ("SGDS (ours)", COL["green"], "d"),
}
SC_LABEL = {"Normal": "Normal", "FluOutbreak": "Flu", "COVIDWave": "COVID", "MassCasualty": "Mass Casualty"}
ABL_LABEL = {"SGDS-final": "SGDS (ours)", "SGDS-random": "random", "SGDS-speed": "speed", "SGDS-minimal": "minimal",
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
    g = getattr(ax, "_grid_axis", "both")
    if g:
        ax.grid(True, axis=g, color=GRID, ls=":", lw=0.5)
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
    """Energy ratio per scenario on one axis (0.95-1.12); values above the axis (priority rule) are written as
    text at the top of the plot instead of a broken axis (ours)."""
    sm = seed_table(p)
    ms = present(sm, METHODS, 2)
    lim = (0.95, 1.12)
    span = lim[1] - lim[0]
    fig, ax = plt.subplots(figsize=(W1, H1))
    for i, m in enumerate(ms):
        r = [agg(sm, m, "energy_ratio", s) for s in SCEN]
        y = np.array([a[0] for a in r], float)
        dx = (i - 2) * 0.04
        if np.all(y <= lim[1]):
            _line(ax, range(len(SCEN)), y, [err(a[1], span) for a in r], m, dx=dx)
            continue
        _, c, mk = M[m]                                               # off-scale method: markers + text only
        x = np.arange(len(SCEN)) + dx
        on = y <= lim[1]
        ax.plot(x[on], y[on], ls="none", marker=mk, color=c, label=f"{lab(m)} (value at top if above)")
        for xi, yi in zip(x[~on], y[~on]):
            ax.text(xi, lim[1] - 0.003, f"{yi:.2f}$\\uparrow$", color=c, ha="center", va="top", fontsize=7)
    ax.axhline(1.10, color="black", ls="--", lw=0.8, label="+10 % limit")
    ax.set_ylim(*lim)
    _scen_axis(ax)
    ax.set_ylabel(f"Energy ratio vs {lab('NG-SAC-M')}")
    legend(ax, loc="upper left", bbox_to_anchor=(0.0, (1.096 - lim[0]) / span), ncol=2, columnspacing=0.8,
           fontsize=6.3)
    return fig, SRC_MAIN, (
        "Energy per shift relative to NG-SAC-M (same scenario) on test2; dashed = +10 % limit of the success "
        "criteria; the priority rule's ratios above the axis are written at the top (it offloads more); mean over "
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
                    label=lab("NG-SAC-M") if g == 0 else None)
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
        ax.plot(x, y, color=c, marker="d", mfc=mfc, mec=c, ls="-" if j == 0 else "-.", label=f"{lab('SGDS-final')}, {name}")
        e = np.array([np.nan if v is None else v for v in e], float)
        if np.isfinite(e).any():
            ax.errorbar(np.array(x)[np.isfinite(e)], np.array(y)[np.isfinite(e)], yerr=e[np.isfinite(e)],
                        fmt="none", ecolor=c, elinewidth=0.6)
        ref = np.mean([r[2][j] for r in rows])
        ax.axhline(ref, color=M["NG-SAC-M"][1], ls="--" if j == 0 else ":", lw=1.0, label=f"{lab('NG-SAC-M')}, {name}")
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
    for key, lb, face, h in (("NG-SAC-M", lab("NG-SAC-M"), M["NG-SAC-M"][1], ""),
                             ("SGDS-final", lab("SGDS-final"), M["SGDS-final"][1], ""),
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


def s10_shap_gap(p, plt):
    """|Delta| heatmap of figures/main/fig2_shap_gap in this style (ours): Step B mean |Delta_kf| over
    seeds 0-2, classes as columns, selected F*_k bold; Message class left out (constant within a class)."""
    from experiments.plot_main_figures import FEAT_LABEL
    sel = json.loads(p.need("shap_selection.json").read_text())
    feats = [f for f in FEAT_LABEL if f != "msg_class"]
    D = np.array([[sel["classes"][k]["mean_abs_delta"][f] for k in CLASSES] for f in feats])
    fig, ax = plt.subplots(figsize=(W1, 3.3))
    im = ax.imshow(D, cmap="Blues", vmin=0, vmax=D.max(), aspect="auto")
    for i, f in enumerate(feats):
        for j, k in enumerate(CLASSES):
            top = f in sel["classes"][k]["features"]
            ax.text(j, i, f"{D[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if D[i, j] > 0.55 * D.max() else "black", fontweight="bold" if top else "normal")
    ax.set_xticks(range(3))
    ax.set_xticklabels(CLASSES)
    ax.set_yticks(range(len(feats)))
    ax.set_yticklabels([FEAT_LABEL[f] for f in feats])
    ax.set_xlabel("Urgency class")
    ax.tick_params(top=False, right=False, length=0)
    ax._grid_axis = None
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.ax._grid_axis = None
    cb.set_label(r"Mean |$\Delta$| (late $-$ on-time SHAP)")
    return fig, ["shap_selection.json"], (
        "Where late and on-time messages differ in the SHAP explanation of NG-SAC-M: mean over training seeds 0-2 "
        "of |Delta_kf| = |mean SHAP(late) - mean SHAP(on time)|, 1,000 late and 1,000 on-time messages per class "
        "(validation). Bold = the three features selected per class (F*_k, top 3 in at least 2 of 3 seeds); "
        "Message class is constant within a class and left out.")


def s11_ablation_h(p, plt):
    """Horizontal SGDS ablation bars of figures/main/fig6 in this style (ours): CTFI per variant with
    fig6's labels and energy ratios (ratio of overall means, as sgds_stats)."""
    from experiments.plot_main_figures import ABL as ABL6, per_seed_overall
    ps = per_seed_overall(pd.read_csv(p.need("sgds/seed_level_test2_r30_final.csv")))
    rows = [(m, t) for m, t in ABL6 if m in set(ps["method"])]
    if len(rows) < 2:
        raise Missing("fewer than 2 ablation variants in sgds/seed_level_test2_r30_final.csv")
    names = {"SGDS-final": f"{lab('SGDS-final')}: reservation + pricing",
             "NG-SAC-M": f"{lab('NG-SAC-M')}, no shield"}
    fig, ax = plt.subplots(figsize=(W1, H1))
    y = np.arange(len(rows))[::-1]
    labels = []
    for yi, (m, t) in zip(y, rows):
        d = ps[ps["method"] == m]
        v, sd = d["CTFI_noinv"].mean(), d["CTFI_noinv"].std(ddof=1)
        face = M[m][1] if m in ("SGDS-final", "NG-SAC-M") else "white"
        e = err(sd, 1.35)
        ax.barh(yi, v, 0.62, color=face, hatch=ABL_HATCH.get(m, ""), edgecolor="black", lw=0.5,
                xerr=e, error_kw={"elinewidth": 0.6, "capsize": 1.5, "ecolor": "black"})
        ax.text(v + (e or 0) + 0.015, yi, f"{v:.3f}", va="center", ha="left", fontsize=6.5)
        labels.append(f"{names.get(m, t)} (E $\\times${d['energy_ratio'].mean():.2f})")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7)
    fig.subplots_adjust(left=0.6, right=0.97)                         # long labels: keep the total 3.5 in wide
    ax.set_xlim(0, 1.35)
    ax.set_xticks([0, 0.5, 1.0])
    ax.tick_params(axis="y", right=False)
    ax.set_xlabel("CTFI (no-inversion)")
    ax._grid_axis = "x"
    return fig, ["sgds/seed_level_test2_r30_final.csv"], (
        "SGDS ablation on test2 over the same frozen NG-SAC-M policies (seeds 0-4) and the same shifts (mean over "
        "the four scenarios): mean CTFI (no-inversion targets) per variant, error bars = std over the 5 base seeds "
        "where visible; E = energy relative to NG-SAC-M.")


def s12_trace(p, plt):
    """Urgent on-time rate per 30-min interval of the Mass-casualty shift (figures/main/fig7) in this
    style; reads the saved trace of experiments.figtrace_run (not re-run here)."""
    f = p.sev / "figures" / "main" / "data" / "trace_seed0_test2.parquet"
    if not f.exists():
        raise Missing("missing figures/main/data/trace_seed0_test2.parquet (made by `python -m "
                      "experiments.figtrace_run`; not re-run here)")
    t = pd.read_parquet(f)
    t = t[(t["scenario"] == "MassCasualty") & (t["class"] == "Urgent")].copy()
    n_steps, n_bins = 500, 16                                         # as fig7: 500 messages per 8-h shift
    t["bin"] = np.minimum((t["step"].clip(lower=0) * n_bins // n_steps).astype(int), n_bins - 1)
    hrs = (np.arange(n_bins) + 0.5) * 8 / n_bins
    th = json.loads(p.need("theta_noinv.json").read_text())["theta"]["MassCasualty"]["Urgent"]
    fig, ax = plt.subplots(figsize=(W1, H1))
    for m in ("NG-SAC-M", "SGDS-final"):
        mu = t[t["method"] == m].groupby(["run", "bin"])["on_time"].mean().unstack().mean()
        _, c, mk = M[m]
        ax.plot(hrs, mu.reindex(range(n_bins)).to_numpy(), color=c, marker=mk, ms=3.5, label=lab(m))
    ax.axhline(th, color="black", ls="--", lw=0.8, label=f"Urgent target ({th:.2f})")
    ax.set_xlim(0, 8)
    ax.set_xticks(range(0, 9))
    ax.set_ylim(0.3, 1.0)
    ax.set_xlabel("Time in shift (h)")
    ax.set_ylabel("Urgent on-time rate")
    legend(ax, loc="upper right", ncol=3, columnspacing=0.8, fontsize=6.3)
    chk = p.sev / "figures" / "main" / "data" / "trace_check.json"
    note = ""
    if chk.exists():
        c = json.loads(chk.read_text())
        note = (f" Their per-shift D_k equal the saved test2 results (max |diff| = {c['max_abs_diff_D_k']:.1g} "
                f"over {c['n_shifts_compared']} shifts).")
    return fig, ["figures/main/data/trace_seed0_test2.parquet", "theta_noinv.json"], (
        "Urgent on-time rate per 30-min interval of the 8-h Mass-casualty shift, mean over 30 test2 shifts, "
        "NG-SAC-M training seed 0 alone and with SGDS; dashed = Urgent no-inversion target (D17). Message logs "
        "re-created with experiments.figtrace_run." + note)


FIGS = {"S1_class_ontime": s1_classes, "S2_urgent_by_scenario": s2_urgent, "S3_ctfi_by_scenario": s3_ctfi,
        "S4_energy_ratio": s4_energy, "S5_sgds_ablation": s5_ablation, "S6_sgds_noise": s6_noise,
        "S7_bounds": s7_bounds, "S8_outage": s8_outage, "S9_training": s9_training,
        "S10_shap_gap": s10_shap_gap, "S11_sgds_ablation_h": s11_ablation_h, "S12_shift_trace": s12_trace}


# ---------------------------------------------------------------- index
NAME_RULES = [(r"(?<![\w-])NG-SAC-M(?! \[9\])", "NG-SAC-M [9]"), (r"(?<!\w)ours_act(?!_)", "SHAP reward"),
              (r"(?<![\w-])SGDS(?! \(ours\))(?![\w-])", "SGDS (ours)")]


def method_names(text):
    """Display names used in every figure of this folder and in its index (Aya, Nov 21): NG-SAC-M -> NG-SAC-M [9],
    ours_act -> SHAP reward, SGDS -> SGDS (ours)."""
    import re
    for pat, rep in NAME_RULES:
        text = re.sub(pat, rep, text)
    return text


def _fig_key(stem):
    """Natural order: H1..H6 before S1..S12, S10 after S9."""
    import re
    m = re.match(r"([A-Z]+)(\d+)", stem)
    return (m.group(1), int(m.group(2))) if m else (stem, 0)


def write_index(out, done, skipped, notes=()):
    """Merge entries into <out>/index.json (shared with experiments.shap_plots); captions get the display names.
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
    for s in old["done"]:
        old["done"][s][1] = method_names(old["done"][s][1])
    old["skipped"] = {s: method_names(w) for s, w in old["skipped"].items()}
    old["notes"] = {k: method_names(n) for k, n in old.get("notes", {}).items()}
    reg.write_text(json.dumps(old, indent=1), encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--fig", nargs="+", choices=list(FIGS))
    ap.add_argument("--sev", help="results folder (default results/sev)")
    ap.add_argument("--out", help="output folder (default <sev>/figures/alternative_style)")
    args = ap.parse_args(argv)
    names = list(FIGS) if args.all or not args.fig else args.fig
    p = Paths(args.sev)
    out = Path(args.out) if args.out else p.sev / "figures" / "alternative_style"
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
