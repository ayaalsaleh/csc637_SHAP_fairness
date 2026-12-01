"""Main paper figures (ours, Nov 21): single-panel figures for the 6-page paper and the poster, one plain style.

Every figure reads saved result files only (no training, no tuning):
  fig1_shap_beeswarm   results/sev/shap/phi_seed0.parquet            Step B SHAP values (validation, seed 0)
  fig2_shap_gap        results/sev/shap_selection.json               Step B late-vs-on-time Delta (3 seeds)
  fig2_shap_gap_compact  shap_selection.json                        Fig 2, selected features + server loads only
  fig3_class_delivery  results/sev/sgds/seed_level_test2_r30_{final,compare}.csv, theta_noinv.json (D17)
  fig4_ctfi            seed_level_test2_r30_{final,compare}.csv
  fig5_tradeoff        seed_level_test2_r30_{final,compare}.csv, results/sev/bounds/bounds_summary.csv
  fig6_sgds_ablation   seed_level_test2_r30_final.csv
  fig7_shift_trace     results/sev/figures/main/data/trace_seed0_test2.parquet (experiments.figtrace_run)
  fig8_outage          results/sev/outage/seed_level.csv (D21)
  fig9_urgent_scenario seed_level_test2_r30_{final,compare}.csv     (figs 9-14 added Nov 21)
  fig10_noise          seed_level_test2_r30_{final,noise05,noise10}.csv
  fig11_bounds         bounds/bounds_summary.csv + seed_level_test2_r30_final.csv
  fig12_training       runs/{ngsac_m,static_penalty_b0.2,ours_act_b0.2}_seed<s>/train_log.csv
  fig13/14_waterfall   shap/waterfall_seed0.npz (experiments.shap_plots: same rule, samples raised until
                       |base + sum phi - logit| < 0.02)
Method labels: NG-SAC-M [9], Priority rule, Static penalty, SHAP reward (run name ours_act),
SGDS (ours).
Test split = test2 (seeds 200-229, 30 shifts per training seed and scenario) unless a caption says validation.
Error bars = std over training seeds (D5 seed means); the priority rule is deterministic (1 seed, no bar).
Means and energy ratios equal results/sev/sgds/final_summary.csv (tests/test_plot_main_figures.py).

  python -m experiments.plot_main_figures            # all figures
  python -m experiments.plot_main_figures --fig fig1_shap_beeswarm fig5_tradeoff
Outputs: results/sev/figures/main/<name>.pdf (vector) and .png (600 dpi) + figures_index.json (captions,
sources); the human-readable index of all figure folders is results/sev/figures/README.md.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SEV = ROOT / "results" / "sev"
SG = SEV / "sgds"
OUT = SEV / "figures" / "main"
SCEN = ["Normal", "FluOutbreak", "COVIDWave", "MassCasualty"]
SC_LABEL = {"Normal": "Normal", "FluOutbreak": "Flu outbreak", "COVIDWave": "COVID wave",
            "MassCasualty": "Mass casualty"}
CLASSES = ["Informative", "Alert", "Urgent"]           # fixed order, capitalized (README "Key terms")
W, H = 3.5, 2.3                                        # IEEE single-column width (in)

# ------------------------------------------------------------------------------------------------ style (ours)
# Muted categorical trio (indigo, terracotta, teal) validated with the dataviz palette checker: all pairs pass
# lightness, chroma, colour-blind (worst deutan dE 11.3) and contrast checks. References are neutrals.
INDIGO, TERRA, TEAL = "#3b5ba5", "#c8693f", "#2a9d8f"
SLATE, SAND = "#5f6670", "#c2bbae"
INK, INK2, GRID = "#1f1f1f", "#55595f", "#e6e6e3"
METHODS = ["NG-SAC-M", "priority_rule", "static_penalty_b0.2", "ours_act_b0.2", "SGDS-final"]
STYLE = {   # method -> (legend label, color)
    "NG-SAC-M": ("NG-SAC-M [9]", SLATE),
    "priority_rule": ("Priority rule", SAND),
    "static_penalty_b0.2": ("Static penalty", TEAL),
    "ours_act_b0.2": ("SHAP reward", TERRA),
    "SGDS-final": ("SGDS (ours)", INDIGO),
}
FEAT_LABEL = {
    "host_battery": "Host battery", "host_storage": "Host storage", "host_connectivity": "Host connectivity",
    "host_cpu": "Host CPU", "host_type": "Host device type", "msg_class": "Message class",
    "msg_complexity": "Message complexity", "msg_hss": "Patient severity (HSS)",
    "load_s1": "Server 1 load", "load_s2": "Server 2 load", "load_s3": "Server 3 load",
    "load_s4": "Server 4 load", "load_s5": "Server 5 load",
    "net_avg_battery": "Network mean battery", "net_weak_share": "Weak-device share",
    "net_avg_utilization": "Network utilization",
}
FEATURES = list(FEAT_LABEL)


def setup_style():
    """Plain paper style (ours): Arial 7.5 pt, hairline grid on the value axis, no top/right spines,
    TrueType fonts embedded in the PDF."""
    plt.rcParams.update({
        "font.family": "Arial", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.8, "legend.frameon": False,
        "axes.edgecolor": INK2, "axes.linewidth": 0.6, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False,
        "axes.spines.right": False, "grid.color": GRID, "grid.linewidth": 0.5, "grid.linestyle": "-",
        "axes.axisbelow": True, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600,
        "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold", "errorbar.capsize": 0,
    })


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=600)
    plt.close(fig)
    print(f"  saved {name}")


def legend_top(ax, methods=METHODS, extra=(), ncol=3):
    """Shared method legend above the axes, same order and colors in every figure (ours)."""
    h = [Patch(facecolor=STYLE[m][1], lw=0) for m in methods] + [e[0] for e in extra]
    lab = [STYLE[m][0] for m in methods] + [e[1] for e in extra]
    ax.legend(h, lab, loc="lower left", bbox_to_anchor=(0, 1.01), ncol=ncol, handlelength=1.1,
              handleheight=0.8, columnspacing=1.0, handletextpad=0.4, borderaxespad=0)


def grouped_bars(ax, groups, values, errors, methods=METHODS):
    """Plain grouped bars: values[m][g], errors[m][g] (None = no bar)."""
    n = len(methods)
    w = 0.8 / n
    for i, m in enumerate(methods):
        x = np.arange(len(groups)) + (i - (n - 1) / 2) * w
        ax.bar(x, values[m], w * 0.9, color=STYLE[m][1], lw=0)
        e = np.array([np.nan if v is None else v for v in errors[m]], float)
        ok = np.isfinite(e) & (e > 0)
        if ok.any():
            ax.errorbar(x[ok], np.array(values[m])[ok], yerr=e[ok], fmt="none", ecolor=INK, elinewidth=0.6)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups)
    ax.tick_params(axis="x", length=0)
    ax.yaxis.grid(True)


# ------------------------------------------------------------------------------------------------ data
def seed_table(tags=("final", "compare")):
    """test2 seed-level rows (method, seed, scenario); first tag wins for duplicated methods (sgds_stats rule)."""
    frames, seen = [], set()
    for t in tags:
        d = pd.read_csv(SG / f"seed_level_test2_r30_{t}.csv")
        d = d[~d["method"].isin(seen)]
        seen |= set(d["method"])
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def per_seed_overall(sl, base="NG-SAC-M"):
    """Mean over the four scenarios for each (method, seed). Overall energy/latency ratios use the same
    definition as experiments.sgds_stats (final_summary.csv, scenario 'all'): the seed's overall mean divided by
    the base's overall mean over its seeds (ratio of means)."""
    ps = sl.groupby(["method", "seed"]).mean(numeric_only=True).reset_index()
    ref = ps[ps["method"] == base][["energy", "latency"]].mean()
    for c in ("energy", "latency"):
        ps[f"{c}_ratio"] = ps[c] / ref[c]
    return ps


def mean_std(d, col):
    v = d[col].dropna()
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else None)


def theta_noinv():
    return json.loads((SEV / "theta_noinv.json").read_text())["theta"]


# ------------------------------------------------------------------------------------------------ figures
def fig1_shap_beeswarm():
    """SHAP beeswarm (summary plot) of NG-SAC-M's actor for Urgent messages."""
    import shap
    p = pd.read_parquet(SEV / "shap" / "phi_seed0.parquet")
    p = p[p["class"] == "Urgent"]
    feats = [f for f in FEATURES if f != "msg_class"]          # constant within a class (Step B exclusion rule)
    ex = shap.Explanation(values=p[[f"phi_{f}" for f in feats]].to_numpy(),
                          data=p[[f"s_{f}" for f in feats]].to_numpy(),
                          feature_names=[FEAT_LABEL[f] for f in feats])
    fig, ax = plt.subplots(figsize=(W, 2.9))
    shap.plots.beeswarm(ex, max_display=9, ax=ax, show=False, plot_size=None, s=4, alpha=1.0,
                        axis_color=INK2, color_bar_label="Feature value")
    ax.set_xlabel("SHAP value (effect on the logit of the chosen action)", fontsize=7.5, color=INK)
    ax.tick_params(axis="x", labelsize=7, colors=INK2)
    ax.tick_params(axis="y", labelsize=7.2, colors=INK, length=0)
    cb = fig.axes[-1]                                          # shap's colorbar
    cb.tick_params(labelsize=6.8, length=0)
    cb.set_ylabel("Feature value", fontsize=7, labelpad=-2)
    save(fig, "fig1_shap_beeswarm")
    return {"caption": f"SHAP summary (beeswarm) of NG-SAC-M's actor for {len(p):,} Urgent messages (1,000 late, "
                       "1,000 on time; validation seeds 100-109, training seed 0). GradientExplainer, output = logit "
                       "of the chosen action, 256 class-stratified background states. Each dot is one message; "
                       "color = feature value. Message class omitted (constant within the class)." + additivity_sentence(),
            "source": "shap/phi_seed0.parquet; additivity: shap/shap_values_seed{0,1,2}.npz"}


def fig2_shap_gap():
    """Mean |Delta| (late minus on-time mean SHAP) per feature and class; selected F*_k in bold."""
    sel = json.loads((SEV / "shap_selection.json").read_text())
    feats = [f for f in FEATURES if f != "msg_class"]
    M = np.array([[sel["classes"][k]["mean_abs_delta"][f] for k in CLASSES] for f in feats])
    cmap = LinearSegmentedColormap.from_list("ind", ["#ffffff", "#d9dff0", "#8d9fcf", INDIGO, "#22346a"])
    fig, ax = plt.subplots(figsize=(W, 3.3))
    im = ax.imshow(M, cmap=cmap, vmin=0, vmax=M.max(), aspect="auto")
    for i, f in enumerate(feats):
        for j, k in enumerate(CLASSES):
            top = f in sel["classes"][k]["features"]
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6.6,
                    color="white" if M[i, j] > 0.5 * M.max() else INK, fontweight="bold" if top else "normal")
    ax.set_xticks(range(3))
    ax.set_xticklabels(CLASSES)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(feats)))
    ax.set_yticklabels([FEAT_LABEL[f] for f in feats])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=6.5, length=0)
    cb.set_label("Mean |Δ| (late − on-time SHAP)", fontsize=7)
    save(fig, "fig2_shap_gap")
    return {"caption": "Where late and on-time messages differ in NG-SAC-M's SHAP explanation: mean over training "
                       "seeds 0-2 of |Delta_kf| = |mean SHAP(late) - mean SHAP(on time)| for 1,000 late and 1,000 "
                       "on-time messages per class (validation). Bold = the three features selected per class "
                       "(F*_k, top 3 in at least 2 of 3 seeds). The server-load rows give the SGDS server weights.",
            "source": "shap_selection.json"}


GAP_COMPACT_ROWS = ["host_battery", "net_weak_share", "msg_hss",
                    "load_s1", "load_s2", "load_s3", "load_s4", "load_s5"]


def _pdf_size_pt(path):
    """Page size (width, height) in pt from the MediaBox of a saved PDF."""
    import re
    m = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]", Path(path).read_bytes())
    return float(m.group(1)), float(m.group(2))


def fig2_shap_gap_compact():
    """Compact Fig 2 for the paper: the selected features and the five server loads only; selected F*_k in bold."""
    sel = json.loads((SEV / "shap_selection.json").read_text())
    gap = {k: sel["classes"][k]["mean_abs_delta"] for k in CLASSES}
    feats = GAP_COMPACT_ROWS
    M = np.array([[gap[k][f] for k in CLASSES] for f in feats])
    hidden = [(gap[k][f], f, k) for f in FEATURES if f not in feats and f != "msg_class" for k in CLASSES]
    hmax = max(hidden)
    print(f"  largest hidden gap: {hmax[0]:.4f} ({hmax[1]}, {hmax[2]})")
    cmap = LinearSegmentedColormap.from_list("ind", ["#ffffff", "#d9dff0", "#8d9fcf", INDIGO, "#22346a"])
    fig, ax = plt.subplots(figsize=(2.48, 1.88))
    im = ax.imshow(M, cmap=cmap, vmin=0, vmax=M.max(), aspect="auto")
    for i, f in enumerate(feats):
        for j, k in enumerate(CLASSES):
            top = f in sel["classes"][k]["features"]
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8.5,
                    color="white" if M[i, j] > 0.5 * M.max() else INK, fontweight="bold" if top else "normal")
    ax.axhline(feats.index("msg_hss") + 0.5, color=INK, lw=0.6)
    ax.set_xticks(range(3))
    ax.set_xticklabels(CLASSES, fontsize=8.5)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(feats)))
    ax.set_yticklabels([FEAT_LABEL[f] for f in feats], fontsize=8.5)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7.5, length=0)
    cb.set_label("Mean |Δ| (late − on-time SHAP)", fontsize=7.5)
    save(fig, "fig2_shap_gap_compact")
    w, h = _pdf_size_pt(OUT / "fig2_shap_gap_compact.pdf")
    print(f"  PDF page size: {w:.1f} x {h:.1f} pt")
    return {"caption": "Compact version of Fig 2: mean over training seeds 0-2 of |Delta_kf| = |mean SHAP(late) - "
                       "mean SHAP(on time)| (validation) for the selected features and the five server loads. "
                       "Bold = selected per class (F*_k). Every row not shown (except message class) has a gap "
                       f"below {hmax[0]:.2f}.",
            "source": "shap_selection.json"}


def fig3_class_delivery():
    """On-time delivery per class (mean over the four scenarios), test2."""
    ps = per_seed_overall(seed_table())
    th = np.mean([theta_noinv()[s]["Urgent"] for s in SCEN])
    vals, errs = {}, {}
    for m in METHODS:
        d = ps[ps["method"] == m]
        vals[m], errs[m] = zip(*[mean_std(d, f"D_{k[0]}") for k in CLASSES])
    fig, ax = plt.subplots(figsize=(W, H))
    grouped_bars(ax, CLASSES, vals, errs)
    ax.axhline(th, color=INK, lw=0.7, ls=(0, (3, 2)))
    ax.set_ylim(0, 1)
    ax.set_ylabel("On-time delivery rate (≤ 0.7 s)")
    legend_top(ax, extra=[(Line2D([], [], color=INK, lw=0.7, ls=(0, (3, 2))), f"Class target ({th:.2f})")])
    save(fig, "fig3_class_delivery")
    return {"caption": "On-time delivery rate per urgency class on test2 (mean over the four scenarios; seeds "
                       "200-229, 30 shifts per training seed). Bars = mean over training seeds (5 per learned "
                       "method; priority rule deterministic), error bars = std over seeds. Dashed = class target "
                       f"(no-inversion targets, D17; mean over scenarios = {th:.3f}, range 0.806-0.838).",
            "source": "sgds/seed_level_test2_r30_{final,compare}.csv, theta_noinv.json"}


def fig4_ctfi():
    """CTFI (noinv) per scenario, test2."""
    sl = seed_table()
    vals, errs = {}, {}
    for m in METHODS:
        vals[m], errs[m] = zip(*[mean_std(sl[(sl["method"] == m) & (sl["scenario"] == s)], "CTFI_noinv")
                                 for s in SCEN])
    fig, ax = plt.subplots(figsize=(W, H))
    grouped_bars(ax, [SC_LABEL[s].replace(" ", "\n") for s in SCEN], vals, errs)
    ax.set_ylim(0, 1)
    ax.set_ylabel("CTFI (1 = every class meets its target)")
    legend_top(ax)
    save(fig, "fig4_ctfi")
    return {"caption": "Class-target fairness index CTFI = Jain(q_I, q_A, q_U) x min_k q_k per scenario on test2 "
                       "(no-inversion targets, D17). Bars = mean over training seeds, error bars = std over seeds.",
            "source": "sgds/seed_level_test2_r30_{final,compare}.csv"}


def fig5_tradeoff():
    """Urgent on-time vs energy ratio (method means), +10 % limit, MILP bound."""
    ps = per_seed_overall(seed_table())
    b = pd.read_csv(SEV / "bounds" / "bounds_summary.csv")
    milp = b[b["part"] == "milp_e110"]
    milp_e = float((milp["energy"] / (milp["energy_budget"] / 1.10)).mean())
    milp_u = float(milp["D_U"].mean())
    fig, ax = plt.subplots(figsize=(W, H))
    ax.axvline(1.10, color=INK2, lw=0.7, ls=(0, (3, 2)))
    ax.text(1.103, 0.37, "+10 % energy limit", rotation=90, ha="left", va="bottom", fontsize=6.5, color=INK2)
    pr = None
    for m in METHODS:
        d = ps[ps["method"] == m]
        x, y = d["energy_ratio"].mean(), d["D_U"].mean()
        if x > 1.2:
            pr = (x, y)
            continue
        ax.plot([x], [y], "o", ms=6, color=STYLE[m][1], mew=0)
    ax.plot([milp_e], [milp_u], "*", ms=8, color=INK, mew=0)
    ax.text(milp_e + 0.007, milp_u, "MILP bound", ha="left", va="center", fontsize=6.5, color=INK2)
    if pr is not None:
        ax.text(1.185, 0.885, f"Priority rule:\nenergy ×{pr[0]:.2f},\n$D_U$ = {pr[1]:.2f}\n(off scale)",
                ha="right", va="top", fontsize=6.3, color=INK2, linespacing=1.15)
    ax.set_xlim(0.95, 1.19)
    ax.set_ylim(0.35, 0.9)
    ax.yaxis.grid(True)
    ax.set_xlabel("Energy per message relative to NG-SAC-M")
    ax.set_ylabel("Urgent on-time rate $D_U$")
    legend_top(ax, methods=[m for m in METHODS if m != "priority_rule"], ncol=2)
    save(fig, "fig5_tradeoff")
    return {"caption": "Urgent on-time rate vs energy per message relative to NG-SAC-M on test2 (means over training "
                       "seeds and scenarios). Dashed = +10 % limit of the success criteria. Star = best "
                       "energy-capped (<= 1.10 x NG-SAC-M seed 0) MILP solution found on 10 fixed test2 shifts "
                       "(diagnostic, 60 s limit per solve). Latency ratios: SGDS (ours) 0.992, static penalty 0.966, "
                       "SHAP reward 0.962, priority rule 1.214.",
            "source": "sgds/seed_level_test2_r30_{final,compare}.csv, bounds/bounds_summary.csv (milp_e110)"}


ABL = [  # (method, label)
    ("SGDS-final", "SGDS (ours): reservation + pricing"),
    ("SGDS-random", "SHAP weights shuffled"),
    ("SGDS-speed", "Server speed instead of SHAP"),
    ("SGDS-minimal", "SHAP reservation only"),
    ("SGDS-rescue", "No SHAP (local rescue only)"),
    ("SGDS-uniform", "All servers weighted equally"),
    ("NG-SAC-M", "NG-SAC-M [9], no shield"),
]


def fig6_sgds_ablation():
    """SGDS ablation: CTFI per variant (plain horizontal bars), energy ratio in the label."""
    ps = per_seed_overall(pd.read_csv(SG / "seed_level_test2_r30_final.csv"))
    fig, ax = plt.subplots(figsize=(W, 2.2))
    y = np.arange(len(ABL))[::-1]
    for yi, (m, _) in zip(y, ABL):
        d = ps[ps["method"] == m]
        v, s = d["CTFI_noinv"].mean(), d["CTFI_noinv"].std(ddof=1)
        c = INDIGO if m == "SGDS-final" else (SLATE if m == "NG-SAC-M" else "#a7b4d8")
        ax.barh(yi, v, height=0.62, color=c, lw=0)
        ax.errorbar(v, yi, xerr=s, fmt="none", ecolor=INK, elinewidth=0.6)
        ax.text(v + s + 0.012, yi, f"{v:.3f}", va="center", ha="left", fontsize=6.6, color=INK)
    labels = []
    for m, lab in ABL:
        e = ps.loc[ps["method"] == m, "energy_ratio"].mean()
        labels.append(f"{lab}  (E ×{e:.2f})")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 1.08)
    ax.set_xticks(np.arange(0, 1.01, 0.2))
    ax.xaxis.grid(True)
    ax.set_xlabel("CTFI (no-inversion targets)")
    save(fig, "fig6_sgds_ablation")
    return {"caption": "SGDS ablation on test2 over the same frozen NG-SAC-M policies (seeds 0-4) and the same "
                       "shifts (mean over the four scenarios). Bars = mean CTFI, error bars = std over the 5 base "
                       "seeds; E = energy per message relative to NG-SAC-M.",
            "source": "sgds/seed_level_test2_r30_final.csv"}


def fig7_shift_trace():
    """Urgent on-time rate per 30-min interval of the Mass-casualty shift, NG-SAC-M vs SGDS (seed 0)."""
    f = OUT / "data" / "trace_seed0_test2.parquet"
    if not f.exists():
        print(f"  skip fig7_shift_trace: run `python -m experiments.figtrace_run` first ({f.name} missing)")
        return None
    t = pd.read_parquet(f)
    t = t[(t["scenario"] == "MassCasualty") & (t["class"] == "Urgent")].copy()
    n_steps, n_bins = 500, 16                                 # 500 messages per 8-h shift -> 30-min bins
    t["bin"] = np.minimum((t["step"].clip(lower=0) * n_bins // n_steps).astype(int), n_bins - 1)
    hrs = (np.arange(n_bins) + 0.5) * 8 / n_bins
    th = theta_noinv()["MassCasualty"]["Urgent"]
    fig, ax = plt.subplots(figsize=(W, H))
    ends = {}
    for m in ("NG-SAC-M", "SGDS-final"):
        mu = t[t["method"] == m].groupby(["run", "bin"])["on_time"].mean().unstack().mean()
        ax.plot(hrs, mu.to_numpy(), color=STYLE[m][1], lw=1.4)
        ends[m] = mu.iloc[-1]
    ax.axhline(th, color=INK, lw=0.7, ls=(0, (3, 2)))
    ax.text(0.1, th + 0.012, f"Urgent target ({th:.2f})", fontsize=6.5, va="bottom", ha="left", color=INK2)
    ax.text(8.1, ends["SGDS-final"], STYLE["SGDS-final"][0], color=INDIGO, fontsize=7, va="center", ha="left")
    ax.text(8.1, ends["NG-SAC-M"], STYLE["NG-SAC-M"][0], color=SLATE, fontsize=7, va="center", ha="left")
    ax.set_xlim(0, 8)
    ax.set_xticks(range(0, 9))
    ax.set_ylim(0.3, 0.9)
    ax.yaxis.grid(True)
    ax.set_xlabel("Time in shift (h)")
    ax.set_ylabel("Urgent on-time rate")
    save(fig, "fig7_shift_trace")
    chk = json.loads((OUT / "data" / "trace_check.json").read_text())
    return {"caption": "Urgent on-time rate per 30-min interval of the 8-h Mass-casualty shift, mean over 30 test2 "
                       "shifts, NG-SAC-M training seed 0 alone and with SGDS. Message logs re-created with "
                       "experiments.figtrace_run; their per-shift D_k equal the saved test2 results "
                       f"(max |diff| = {chk['max_abs_diff_D_k']:.1g} over {chk['n_shifts_compared']} shifts).",
            "source": "figures/main/data/trace_seed0_test2.parquet (experiments.figtrace_run)"}


def fig8_outage():
    """D21 ServerOutage: Urgent on-time without and with server 1 down, every method."""
    o = pd.read_csv(SEV / "outage" / "seed_level.csv")
    groups = ["Normal", "Normal+Outage", "MassCasualty", "MassCasualty+Outage"]
    glab = ["Normal", "Normal\n+ outage", "Mass\ncasualty", "Mass\ncasualty\n+ outage"]
    vals, errs = {}, {}
    for m in METHODS:
        vals[m], errs[m] = zip(*[mean_std(o[(o["method"] == m) & (o["scenario"] == g)], "D_U") for g in groups])
    fig, ax = plt.subplots(figsize=(W, H))
    grouped_bars(ax, glab, vals, errs)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Urgent on-time rate $D_U$")
    legend_top(ax)
    save(fig, "fig8_outage")
    return {"caption": "Pre-registered ServerOutage stress test (D21) on test2 without retraining or retuning: Urgent "
                       "on-time rate with all servers up and with server 1 down for the middle third of the shift "
                       "(steps 167-333). Bars = mean over training seeds, error bars = std over seeds.",
            "source": "outage/seed_level.csv"}


# ------------------------------------------------------------------------------------------------ figs 9-14 (Nov 21)
MARK = {"NG-SAC-M": "o", "priority_rule": "s", "static_penalty_b0.2": "^", "ours_act_b0.2": "v", "SGDS-final": "D"}


def additivity_stats():
    """|base + sum phi - logit| of the saved Step B SHAP values (shap_values_seed<s>.npz, 200 expected-gradient
    samples), via experiments.shap_plots.additivity; cached in <OUT>/data/shap_additivity.json (ours)."""
    f = OUT / "data" / "shap_additivity.json"
    if f.exists():
        return json.loads(f.read_text())
    if not all((SEV / "shap" / f"shap_values_seed{s}.npz").exists() for s in (0, 1, 2)):
        return None
    from env import load_config
    from experiments.shap_plots import additivity
    a = additivity(load_config(str(ROOT / "configs" / "sev.yaml")), SEV, (0, 1, 2))
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(a, indent=1))
    return a


def additivity_sentence():
    a = additivity_stats()
    if not a:
        return ""
    a = a["pooled"]
    return (f" With 200 expected-gradient samples per message the SHAP values are only approximately additive: "
            f"|base + sum of SHAP - logit| has mean {a['mean']:.2f} and 95th percentile {a['p95']:.2f} over the "
            f"{a['n']:,} explained messages (seeds 0-2).")


def fig9_urgent_scenario():
    """Urgent on-time D_U per scenario, one line per method (test2)."""
    sl = seed_table()
    fig, ax = plt.subplots(figsize=(W, H))
    x = np.arange(len(SCEN))
    for i, m in enumerate(METHODS):
        r = [mean_std(sl[(sl["method"] == m) & (sl["scenario"] == s)], "D_U") for s in SCEN]
        mu = np.array([a[0] for a in r])
        e = np.array([np.nan if a[1] is None else a[1] for a in r], float)
        xs = x + (i - 2) * 0.03
        ax.plot(xs, mu, color=STYLE[m][1], marker=MARK[m], ms=4, lw=1.3, mew=0)
        if np.isfinite(e).any():
            ax.errorbar(xs, mu, yerr=np.nan_to_num(e), fmt="none", ecolor=STYLE[m][1], elinewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([SC_LABEL[s].replace(" ", "\n") for s in SCEN])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.3, len(SCEN) - 0.7)
    ax.set_ylim(0.3, 0.9)
    ax.yaxis.grid(True)
    ax.set_ylabel("Urgent on-time rate $D_U$")
    h = [Line2D([], [], color=STYLE[m][1], marker=MARK[m], ms=4, lw=1.3, mew=0) for m in METHODS]
    ax.legend(h, [STYLE[m][0] for m in METHODS], loc="lower left", bbox_to_anchor=(0, 1.01), ncol=3,
              handlelength=1.6, columnspacing=1.0, handletextpad=0.4, borderaxespad=0)
    save(fig, "fig9_urgent_scenario")
    return {"caption": "Urgent on-time rate per scenario on test2 (seeds 200-229, 30 shifts per training seed). "
                       "Points = mean over training seeds (5 per learned method; priority rule deterministic), "
                       "error bars = std over seeds; points shifted slightly for legibility.",
            "source": "sgds/seed_level_test2_r30_{final,compare}.csv"}


def fig10_noise():
    """SGDS under Gaussian noise on its predicted completion times: D_U and CTFI; NG-SAC-M dashed."""
    levels = [(0.0, "final", "SGDS-final"), (0.05, "noise05", "SGDS-final~noise0.05"),
              (0.10, "noise10", "SGDS-final~noise0.1")]
    rows = []
    for lv, tag, m in levels:
        ps = per_seed_overall(pd.read_csv(SG / f"seed_level_test2_r30_{tag}.csv"))
        rows.append((lv, {c: mean_std(ps[ps["method"] == m], c) for c in ("D_U", "CTFI_noinv")},
                     {c: ps[ps["method"] == "NG-SAC-M"][c].mean() for c in ("D_U", "CTFI_noinv")}))
    x = [r[0] for r in rows]
    fig, ax = plt.subplots(figsize=(W, H))
    spec = (("D_U", "o", "-", "$D_U$"), ("CTFI_noinv", "s", "-", "CTFI"))
    for c, mk, ls, name in spec:
        mu = [r[1][c][0] for r in rows]
        e = [r[1][c][1] or 0 for r in rows]
        ax.errorbar(x, mu, yerr=e, color=INDIGO, marker=mk, ms=4, lw=1.3, mew=0 if c == "D_U" else 1.0,
                    elinewidth=0.6, mfc=INDIGO if c == "D_U" else "white", mec=INDIGO, zorder=3)
        ax.axhline(np.mean([r[2][c] for r in rows]), color=SLATE, lw=1.0,
                   ls=(0, (4, 2)) if c == "D_U" else (0, (1, 1.5)))
    ax.set_xticks([0, 0.05, 0.10])
    ax.set_xticklabels(["0", "0.05", "0.10"])
    ax.set_xlim(-0.008, 0.108)
    ax.set_ylim(0.4, 1.0)
    ax.yaxis.grid(True)
    ax.set_xlabel("Noise std on predicted completion time (s)")
    ax.set_ylabel("Value (test2)")
    h = [Line2D([], [], color=INDIGO, marker="o", ms=4, lw=1.3, mew=0),
         Line2D([], [], color=INDIGO, marker="s", ms=4, lw=1.3, mfc="white", mec=INDIGO, mew=1.0),
         Line2D([], [], color=SLATE, lw=1.0, ls=(0, (4, 2))), Line2D([], [], color=SLATE, lw=1.0, ls=(0, (1, 1.5)))]
    lab = [f"{STYLE['SGDS-final'][0]}, $D_U$", f"{STYLE['SGDS-final'][0]}, CTFI", f"{STYLE['NG-SAC-M'][0]}, $D_U$",
           f"{STYLE['NG-SAC-M'][0]}, CTFI"]
    ax.legend(h, lab, loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2, handlelength=1.8, columnspacing=1.0,
              handletextpad=0.4, borderaxespad=0)
    save(fig, "fig10_noise")
    return {"caption": "SGDS under Gaussian noise (std 0, 0.05, 0.10 s) added to its predicted completion times, "
                       "test2, mean over the four scenarios; error bars = std over the 5 NG-SAC-M base seeds. "
                       "NG-SAC-M does not use the predictions (dashed: D_U, dotted: CTFI).",
            "source": "sgds/seed_level_test2_r30_{final,noise05,noise10}.csv"}


def fig11_bounds():
    """Urgent on-time per scenario: NG-SAC-M, SGDS and diagnostic bounds (earliest finish, MILP)."""
    b = pd.read_csv(SEV / "bounds" / "bounds_summary.csv").set_index(["part", "scenario"])
    sl = seed_table()
    series = []                                                       # (label, face, hatch, means, stds)
    for m in ("NG-SAC-M", "SGDS-final"):
        r = [mean_std(sl[(sl["method"] == m) & (sl["scenario"] == s)], "D_U") for s in SCEN]
        series.append((STYLE[m][0], STYLE[m][1], "", [a[0] for a in r], [a[1] for a in r]))
    for key, lab, h in (("efenv", "Earliest-finish rule", "...."), ("milp_e110", "MILP, energy ≤ 1.10×", "////"),
                        ("milp", "MILP, unconstrained", "xxxx")):
        series.append((lab, "white", h, [b.loc[(key, s), "D_U"] for s in SCEN], [None] * len(SCEN)))
    fig, ax = plt.subplots(figsize=(W, H))
    n, w = len(series), 0.84 / len(series)
    plt.rcParams["hatch.linewidth"] = 0.5
    for i, (lab, face, h, mu, sd) in enumerate(series):
        xs = np.arange(len(SCEN)) + (i - (n - 1) / 2) * w
        ax.bar(xs, mu, w * 0.9, color=face, hatch=h, edgecolor=INK2 if h else face, lw=0.5 if h else 0)
        e = np.array([np.nan if v is None else v for v in sd], float)
        ok = np.isfinite(e) & (e > 0)
        if ok.any():
            ax.errorbar(xs[ok], np.array(mu)[ok], yerr=e[ok], fmt="none", ecolor=INK, elinewidth=0.6)
    ax.set_xticks(range(len(SCEN)))
    ax.set_xticklabels([SC_LABEL[s].replace(" ", "\n") for s in SCEN])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 1)
    ax.yaxis.grid(True)
    ax.set_ylabel("Urgent on-time rate $D_U$")
    hs = [Patch(facecolor=f, hatch=h, edgecolor=INK2 if h else f, lw=0.5 if h else 0) for _, f, h, _, _ in series]
    ax.legend(hs, [x[0] for x in series], loc="lower left", bbox_to_anchor=(0, 1.01), ncol=3, handlelength=1.1,
              handleheight=0.8, columnspacing=1.0, handletextpad=0.4, borderaxespad=0)
    save(fig, "fig11_bounds")
    return {"caption": "Urgent on-time rate per scenario on test2: NG-SAC-M and SGDS (mean over 5 training seeds, "
                       "error bars = std) and diagnostic bounds: earliest-finish rule in the environment (30 "
                       "shifts), MILP optimum on 10 fixed test2 shifts of NG-SAC-M seed 0 with total energy <= 1.10 "
                       "x that run, and without the energy cap.",
            "source": "bounds/bounds_summary.csv, sgds/seed_level_test2_r30_{final,compare}.csv"}


def fig12_training(window=20):
    """Training curves: Urgent on-time per episode (rolling mean), mean over seeds with a +-1 std band."""
    fams = [("NG-SAC-M", "ngsac_m"), ("static_penalty_b0.2", "static_penalty_b0.2"), ("ours_act_b0.2", "ours_act_b0.2")]
    fig, ax = plt.subplots(figsize=(W, H))
    used, nseed = [], {}
    for m, pre in fams:
        fs = sorted((SEV / "runs").glob(f"{pre}_seed[0-9]/train_log.csv"))
        if not fs:
            continue
        cur = pd.concat([pd.read_csv(f).set_index("episode")["D_U"].rolling(window, min_periods=window).mean()
                         for f in fs], axis=1)
        mu, sd = cur.mean(axis=1), cur.std(axis=1, ddof=1)
        ax.fill_between(mu.index, mu - sd, mu + sd, color=STYLE[m][1], alpha=0.18, lw=0)
        ax.plot(mu.index, mu.to_numpy(), color=STYLE[m][1], lw=1.3)
        used.append(m)
        nseed[m] = len(fs)
    ax.set_xlim(0, 300)
    ax.set_ylim(0.3, 0.65)
    ax.yaxis.grid(True)
    ax.set_xlabel("Training episode")
    ax.set_ylabel(f"Urgent on-time rate (rolling mean {window})")
    h = [Line2D([], [], color=STYLE[m][1], lw=1.3) for m in used]
    ax.legend(h, [STYLE[m][0] for m in used], loc="lower left", bbox_to_anchor=(0, 1.01), ncol=3,
              handlelength=1.6, columnspacing=1.0, handletextpad=0.4, borderaxespad=0)
    save(fig, "fig12_training")
    return {"caption": f"Training curves: Urgent on-time rate per training episode, rolling mean over {window} "
                       "episodes (the four scenarios cycle, D3); line = mean over training seeds ("
                       + ", ".join(f"{STYLE[m][0]} {nseed[m]}" for m in used) + "), band = +-1 std over seeds.",
            "source": "runs/{ngsac_m,static_penalty_b0.2,ours_act_b0.2}_seed<s>/train_log.csv"}


WATERFALL_TOL = 0.02


def _waterfall(kind, name):
    """SHAP waterfall of one Urgent message from shap/waterfall_seed0.npz (experiments.shap_plots; rule and
    sample count inside). f(x) is labelled with the model logit; the gap to base + sum phi must be < 0.02."""
    import shap
    z = np.load(SEV / "shap" / "waterfall_seed0.npz", allow_pickle=False)
    phi, x, base, fx = z[f"{kind}_phi"], z[f"{kind}_x"], float(z[f"{kind}_base"]), float(z[f"{kind}_fx"])
    gap = abs(base + phi.sum() - fx)
    if gap >= WATERFALL_TOL:
        raise SystemExit(f"{name}: |base + sum phi - logit| = {gap:.3f} >= {WATERFALL_TOL}; rerun "
                         "`python -m experiments.shap_plots --config configs/sev.yaml --plots`")
    feats = [str(f) for f in z["features"]]
    e = shap.Explanation(values=phi, base_values=base, data=np.round(x, 2), feature_names=[FEAT_LABEL[f] for f in feats])
    shap.plots.waterfall(e, max_display=8, show=False)
    fig = plt.gcf()
    fig.set_size_inches(W, 2.6)
    for t in fig.findobj(lambda o: hasattr(o, "set_fontsize") and hasattr(o, "get_text")):
        t.set_fontsize(7)
    top = fig.axes[-1]
    lbl = [t.get_text() for t in top.get_xticklabels()]
    if len(lbl) == 2 and "f(x)" in lbl[0]:
        top.set_xticklabels([lbl[0], f"$ = {fx:.3f}$"], ha="left")
    fig.axes[0].set_xlabel("Logit of the chosen action", labelpad=12, fontsize=7.5)
    save(fig, name)
    step, a, lat, ns = int(z[f"{kind}_step"]), int(z[f"{kind}_action"]), float(z[f"{kind}_latency"]), int(z[f"{kind}_nsamples"])
    state = "late" if kind == "late" else "on-time"
    return {"caption": f"SHAP waterfall of one {state} Urgent message (step {step}, sent to server {a}, latency "
                       f"{lat:.3f} s). Selection rule: {str(z['rule'])}. E[f(X)] = mean logit over the 256 background "
                       f"states ({base:.3f}); f(x) = the model logit ({fx:.3f}). Expected gradients with {ns:,} "
                       f"samples (raised until |base + sum of SHAP - logit| < {WATERFALL_TOL}; final gap {gap:.3f}); "
                       "the smallest features are grouped.",
            "source": "shap/waterfall_seed0.npz (experiments.shap_plots), logs/ngsac_m_seed0_Normal_val.parquet"}


def fig13_waterfall_late():
    return _waterfall("late", "fig13_waterfall_late")


def fig14_waterfall_ontime():
    return _waterfall("on_time", "fig14_waterfall_ontime")


FIGS = {f.__name__: f for f in (fig1_shap_beeswarm, fig2_shap_gap, fig2_shap_gap_compact, fig3_class_delivery,
                                fig4_ctfi,
                                fig5_tradeoff, fig6_sgds_ablation, fig7_shift_trace, fig8_outage,
                                fig9_urgent_scenario, fig10_noise, fig11_bounds, fig12_training,
                                fig13_waterfall_late, fig14_waterfall_ontime)}


def main(argv=None):
    global OUT
    ap = argparse.ArgumentParser(description="Main paper figures")
    ap.add_argument("--fig", nargs="+", choices=list(FIGS), default=list(FIGS))
    ap.add_argument("--out", type=Path, default=None, help="output folder (default results/sev/figures/main)")
    args = ap.parse_args(argv)
    if args.out is not None:
        OUT = args.out
    setup_style()
    OUT.mkdir(parents=True, exist_ok=True)
    idx = OUT / "figures_index.json"
    info = json.loads(idx.read_text()) if idx.exists() else {}
    for name in args.fig:
        d = FIGS[name]()
        if d is not None or name not in info:               # skipped figure: keep its earlier entry (ours)
            info[name] = d
    info = {k: info[k] for k in FIGS if k in info}
    idx.write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
