"""Figures of the paper, drawn from saved result files only (no training, no tuning).

  fig2_shap_gap_compact  paper Fig. 3   results/sev/shap_selection.json (late-vs-on-time SHAP gap, 3 seeds)
  fig3_class_delivery    paper Fig. 4   results/sev/sgds/seed_level_test2_r30_{final,compare}.csv, theta_noinv.json
  fig9_urgent_scenario   paper Fig. 5   results/sev/sgds/seed_level_test2_r30_{final,compare}.csv
Test split = test2 (seeds 200-229, 30 shifts per training seed and scenario). Error bars = std over training
seeds (seed means); the priority rule is deterministic (1 seed, no bar). Means equal
results/sev/sgds/final_summary.csv (tests/test_plot_main_figures.py).

  python -m experiments.plot_main_figures            # all figures
  python -m experiments.plot_main_figures --fig fig3_class_delivery
Outputs: results/sev/figures/main/<name>.pdf (vector) and .png (600 dpi) + figures_index.json (captions, sources).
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
CLASSES = ["Informative", "Alert", "Urgent"]
W, H = 3.5, 2.3                                        # IEEE single-column width (in)

# ------------------------------------------------------------------------------------------------ style
# Muted categorical trio (indigo, terracotta, teal), distinguishable for colour-blind readers; the
# references are neutrals.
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
    """Plain paper style: Arial 7.5 pt, hairline grid on the value axis, no top/right spines,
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
    """Shared method legend above the axes, same order and colors in every figure."""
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
GAP_COMPACT_ROWS = ["host_battery", "net_weak_share", "msg_hss",
                    "load_s1", "load_s2", "load_s3", "load_s4", "load_s5"]


def _pdf_size_pt(path):
    """Page size (width, height) in pt from the MediaBox of a saved PDF."""
    import re
    m = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]", Path(path).read_bytes())
    return float(m.group(1)), float(m.group(2))


def fig2_shap_gap_compact():
    """Paper Fig. 3: mean |Delta| (late minus on-time mean SHAP) for the selected features and the five server
    loads; selected F*_k in bold."""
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
    return {"caption": "Mean over training seeds 0-2 of |Delta_kf| = |mean SHAP(late) - mean SHAP(on time)| of "
                       "NG-SAC-M (1,000 late and 1,000 on-time messages per class, validation) for the selected "
                       "features and the five server loads. "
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
                       f"(no-inversion targets; mean over scenarios = {th:.3f}, range 0.806-0.838).",
            "source": "sgds/seed_level_test2_r30_{final,compare}.csv, theta_noinv.json"}


MARK = {"NG-SAC-M": "o", "priority_rule": "s", "static_penalty_b0.2": "^", "ours_act_b0.2": "v", "SGDS-final": "D"}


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


FIGS = {f.__name__: f for f in (fig2_shap_gap_compact, fig3_class_delivery, fig9_urgent_scenario)}


def main(argv=None):
    global OUT
    ap = argparse.ArgumentParser(description="Paper figures")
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
        if d is not None or name not in info:               # skipped figure: keep its earlier entry
            info[name] = d
    info = {k: info[k] for k in FIGS if k in info}
    idx.write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
