"""Standard SHAP plots of NG-SAC-M (pi_0) in classic IEEE style (ours: paper figures H1-H6, no new method).

1. --recompute: recomputes the Step B SHAP values (experiments/shap_select.py, plan section 12) for NG-SAC-M
   seeds 0-2 with exactly Step B's procedure: the same functions (policy_logs, stratified_background,
   sample_groups, explain), GradientExplainer, 256 class-stratified background states, the logit of the action
   taken, validation logs (seeds 100-109), up to 1,000 late + 1,000 on-time messages per class, RNG
   default_rng([sample_seed, s]) and rseed = sample_seed + s. Saves per message: SHAP values, feature values,
   class, on-time flag, action, scenario, run, step -> <results>/shap/shap_values_seed<s>.npz.
   The background states are saved too (base values of the waterfall plots).
2. --check: Delta_kf = mean phi(late) - mean phi(on-time) recomputed from the .npz files vs
   shap_selection.json (delta_per_seed), and phi vs the Step B phi_seed<s>.parquet; prints the largest
   absolute differences (they are also written into index.md).
3. --plots: H1-H5 (and H6 if possible) into <results>/figures/simple/ (PDF + 300 dpi PNG), index.md updated.
   H1 beeswarm (shap.plots.beeswarm), Urgent messages, 16 features, colour = feature value.
   H2 beeswarm, one panel per class, same feature order in every panel.
   H3 mean |SHAP| per feature, late vs on-time, Urgent (horizontal bars).
   H4 / H5 waterfall (shap.plots.waterfall) of one late and one on-time Urgent message. Fixed rule: in the
   validation logs of NG-SAC-M seed 0, eval seed 100 (run 0), scenario Normal (first scenario of the cycle),
   the first late and the first on-time Urgent message in time order (smallest step). Explained with the
   same explainer and the seed-0 background; values saved to shap/waterfall_seed0.npz.
   H6 (diagnostic only): needs message-level states of NG-SAC-M seed 0 in MassCasualty+Outage under
   <results>/outage/; experiments.outage saves only per-run CSVs, so H6 is skipped (reason in index.md).

Run (main setting):
  python -m experiments.shap_plots --config configs/sev.yaml --recompute --seeds 0     (one seed, ~4-5 min CPU)
  python -m experiments.shap_plots --config configs/sev.yaml --check --plots
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from env import FEATURES, load_config
from env.config import CLASSES, results_dir
from experiments import shap_select as sb
from experiments.runner import log_name

S_COLS = sb.S_COLS
OUT_SIMPLE = Path("figures") / "simple"
WATERFALL_RULE = ("validation logs of NG-SAC-M seed 0, eval seed 100 (run 0), scenario Normal: the first late "
                  "and the first on-time Urgent message in time order (smallest step)")


# ---------------------------------------------------------------- 1. recompute (Step B procedure)
def recompute_seed(cfg, s, res_dir, logdir=None, runs_dir=None, out_dir=None, per_group=1000, background=256,
                   nsamples=200, sample_seed=0, policy="ngsac_m"):
    """Step B for one seed (same calls and RNG order as shap_select.main); saves shap_values_seed<s>.npz."""
    from agents.ngsac_m import NGSACM
    logdir = Path(logdir) if logdir else res_dir / "logs"
    runs_dir = Path(runs_dir) if runs_dir else res_dir / "runs"
    out_dir = Path(out_dir) if out_dir else res_dir / "shap"
    out_dir.mkdir(parents=True, exist_ok=True)
    run = f"{policy}_seed{s}"
    df = sb.policy_logs(logdir, run)
    agent = NGSACM(cfg, seed=s, device="cpu")
    agent.load(runs_dir / run / "model.pt")
    net = agent.actor.net.eval()
    rng = np.random.default_rng([sample_seed, s])
    bg = sb.stratified_background(df, background, rng)
    msgs = sb.sample_groups(df, per_group, rng)
    phi = sb.explain(net, bg[S_COLS].values, msgs[S_COLS].values, msgs["action"].values, "gradient", "logit",
                     nsamples, rseed=sample_seed + s)
    path = out_dir / f"shap_values_seed{s}.npz"
    np.savez_compressed(
        path, phi=phi, x=msgs[S_COLS].values.astype(np.float64), features=np.array(FEATURES),
        cls=np.asarray(msgs["class"].values, dtype=str), on_time=~msgs["late"].values.astype(bool),
        action=msgs["action"].values.astype(int), scenario=np.asarray(msgs["scenario"].values, dtype=str),
        run=msgs["run"].values.astype(int), step=msgs["step"].values.astype(int),
        background=bg[S_COLS].values.astype(np.float64), seed=s, nsamples=nsamples, sample_seed=sample_seed,
        explainer="shap.GradientExplainer", output="logit of the action taken", split="validation")
    return path


def load_npz(path):
    """One saved seed as a DataFrame (class, late, on_time, action, scenario, run, step, s_<f>, phi_<f>)."""
    z = np.load(path, allow_pickle=False)
    feats = list(z["features"])
    d = pd.DataFrame({"class": z["cls"], "on_time": z["on_time"], "action": z["action"],
                      "scenario": z["scenario"], "run": z["run"], "step": z["step"]})
    d["late"] = ~d["on_time"]
    d[["s_" + f for f in feats]] = z["x"]
    d[["phi_" + f for f in feats]] = z["phi"]
    d["seed"] = int(z["seed"])
    return d


# ---------------------------------------------------------------- 2. check vs Step B
def check(res_dir, seeds=(0, 1, 2), shap_dir=None):
    """Largest |Delta(recomputed) - Delta(shap_selection.json)| over classes, features, seeds, and largest
    |phi(recomputed) - phi(phi_seed<s>.parquet)| on the same messages. Returns a dict."""
    shap_dir = Path(shap_dir) if shap_dir else res_dir / "shap"
    sel = json.loads((res_dir / "shap_selection.json").read_text())
    out = {"max_abs_delta_diff": 0.0, "where": None, "max_abs_phi_diff": np.nan, "max_abs_delta": 0.0,
           "same_messages": True}
    phi_diffs = []
    for s in seeds:
        d = load_npz(shap_dir / f"shap_values_seed{s}.npz")
        for k, v in sb.seed_deltas(d).items():
            ref = sel["classes"][k]["delta_per_seed"][str(s)]
            for f in FEATURES:
                diff = abs(v["delta"][f] - ref[f])
                out["max_abs_delta"] = max(out["max_abs_delta"], abs(ref[f]))
                if diff >= out["max_abs_delta_diff"]:
                    out["max_abs_delta_diff"], out["where"] = float(diff), f"seed {s}, {k}, {f}"
        pq = shap_dir / f"phi_seed{s}.parquet"
        if pq.exists():
            old = pd.read_parquet(pq)
            key = ["scenario", "run", "step"]
            same = len(old) == len(d) and (old[key].values == d[key].values).all()
            out["same_messages"] &= bool(same)
            if same:
                cols = ["phi_" + f for f in FEATURES]
                phi_diffs.append(float(np.abs(old[cols].values - d[cols].values).max()))
    if phi_diffs:
        out["max_abs_phi_diff"] = max(phi_diffs)
    return out


# ---------------------------------------------------------------- 3. plots
def _explanation(d, feats):
    import shap
    return shap.Explanation(values=d[["phi_" + f for f in feats]].values, data=d[["s_" + f for f in feats]].values,
                            feature_names=feats)


def _fix_fonts(fig, size=8):
    """shap sets its own font sizes; bring every text in the figure to the IEEE size (ours)."""
    for t in fig.findobj(lambda o: hasattr(o, "set_fontsize") and hasattr(o, "get_text")):
        t.set_fontsize(size)


def _box(ax):
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color("black")
        s.set_linewidth(0.6)


def h1_urgent(pool, plt):
    import shap
    d = pool[pool["class"] == "Urgent"]
    fig, ax = plt.subplots(figsize=(3.5, 3.6))
    shap.plots.beeswarm(_explanation(d, FEATURES), max_display=16, ax=ax, show=False, plot_size=None,
                        group_remaining_features=False, s=4)
    ax.set_xlabel("SHAP value (logit of the action taken)")
    _box(ax)
    _fix_fonts(fig)
    n_late = int(d["late"].sum())
    return fig, ["shap/shap_values_seed{0,1,2}.npz"], (
        f"SHAP summary of NG-SAC-M (seeds 0-2 pooled) for Urgent messages, validation logs: {n_late} late and "
        f"{len(d) - n_late} on-time messages (balanced sample of Step B); colour = feature value; SHAP of the logit "
        "of the action taken (GradientExplainer, 256 class-stratified background states); msg_class is constant "
        "within a class, so its colour carries no information.")


def h2_classes(pool, plt):
    import shap
    order = np.argsort(-np.abs(pool[["phi_" + f for f in FEATURES]].values).mean(0))
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 3.4), sharey=True)
    for i, (ax, k) in enumerate(zip(axs, CLASSES)):
        d = pool[pool["class"] == k]
        shap.plots.beeswarm(_explanation(d, FEATURES), max_display=16, order=order, ax=ax, show=False,
                            plot_size=None, group_remaining_features=False, s=3, color_bar=(i == 2))
        ax.set_xlabel(f"SHAP value, {k}")
        if i:
            ax.tick_params(axis="y", labelleft=False)
        _box(ax)
    _fix_fonts(fig)
    fig.tight_layout()
    return fig, ["shap/shap_values_seed{0,1,2}.npz"], (
        "SHAP summary of NG-SAC-M (seeds 0-2 pooled, validation) per class (Informative, Alert, Urgent), features in "
        "the same order in each panel (mean |SHAP| over all classes); colour = feature value; balanced late / "
        "on-time sample of Step B; msg_class is constant within a class (colour not informative).")


def h3_late_ontime(pool, plt, style):
    d = pool[pool["class"] == "Urgent"]
    cols = ["phi_" + f for f in FEATURES]
    late = np.abs(d.loc[d["late"], cols].values).mean(0)
    ont = np.abs(d.loc[~d["late"], cols].values).mean(0)
    order = np.argsort(late + ont)                                   # largest at the top
    fig, ax = plt.subplots(figsize=(3.5, 3.4))
    y = np.arange(len(FEATURES))
    ax.barh(y + 0.2, late[order], 0.4, color=style.COL["red"], edgecolor="black", lw=0.4, label="Late")
    ax.barh(y - 0.2, ont[order], 0.4, color="white", edgecolor="black", lw=0.4, hatch="////", label="On time")
    ax.set_yticks(y)
    ax.set_yticklabels([FEATURES[i] for i in order])
    ax.set_ylim(-0.6, len(FEATURES) - 0.4)
    ax.set_xlabel("Mean |SHAP value| (logit)")
    ax.legend(loc="lower right")
    return fig, ["shap/shap_values_seed{0,1,2}.npz"], (
        f"Mean absolute SHAP value per feature for late ({int(d['late'].sum())}) and on-time "
        f"({int((~d['late']).sum())}) Urgent messages, NG-SAC-M seeds 0-2 pooled, validation logs.")


def waterfall_messages(cfg, res_dir, logdir=None, runs_dir=None, sample_seed=0, nsamples=200):
    """H4/H5: the two messages chosen by WATERFALL_RULE, explained with Step B's explainer and seed-0
    background (recomputed with the same RNG). Returns dict late/on_time -> (phi, x, base, f(x), step)."""
    import torch
    from agents.ngsac_m import NGSACM
    logdir = Path(logdir) if logdir else res_dir / "logs"
    runs_dir = Path(runs_dir) if runs_dir else res_dir / "runs"
    df = sb.policy_logs(logdir, "ngsac_m_seed0")
    rng = np.random.default_rng([sample_seed, 0])
    bg = sb.stratified_background(df, 256, rng)                      # the same draw as Step B seed 0
    log = pd.read_parquet(Path(logdir) / log_name("ngsac_m_seed0", "Normal", "validation"))
    log = log[(log["eval_seed"] == 100) & (log["class"] == "Urgent")].sort_values("step")
    agent = NGSACM(cfg, seed=0, device="cpu")
    agent.load(runs_dir / "ngsac_m_seed0" / "model.pt")
    net = agent.actor.net.eval()
    out = {}
    for kind, mask in (("late", ~log["on_time"].astype(bool)), ("on_time", log["on_time"].astype(bool))):
        r = log[mask].iloc[:1]
        a = int(r["action"].iloc[0])
        x = r[S_COLS].values
        phi = sb.explain(net, bg[S_COLS].values, x, np.array([a]), "gradient", "logit", nsamples,
                         rseed=sample_seed)[0]
        with torch.no_grad():
            base = float(net(torch.tensor(bg[S_COLS].values, dtype=torch.float32))[:, a].mean())
            fx = float(net(torch.tensor(x, dtype=torch.float32))[0, a])
        out[kind] = {"phi": phi, "x": x[0], "base": base, "fx": fx, "step": int(r["step"].iloc[0]), "action": a,
                     "latency": float(r["latency"].iloc[0])}
    np.savez_compressed(res_dir / "shap" / "waterfall_seed0.npz", features=np.array(FEATURES),
                        rule=WATERFALL_RULE, **{f"{k}_{f}": np.asarray(v[f]) for k, v in out.items() for f in v})
    return out


def h_waterfall(w, kind, plt):
    import shap
    v = w[kind]
    e = shap.Explanation(values=v["phi"], base_values=v["base"], data=np.round(v["x"], 3), feature_names=FEATURES)
    shap.plots.waterfall(e, max_display=10, show=False)
    fig = plt.gcf()
    fig.set_size_inches(3.5, 3.0)
    for ax in fig.axes[:1]:
        ax.set_xlabel("Logit of the action taken", labelpad=16)
    _fix_fonts(fig)
    act = "local" if v["action"] == 0 else f"server {v['action']}"
    lat = "not delivered" if np.isnan(v["latency"]) else f"latency {v['latency']:.3f} s"
    state = "late" if kind == "late" else "on-time"
    return fig, ["shap/waterfall_seed0.npz", "logs/ngsac_m_seed0_Normal_val.parquet"], (
        f"SHAP waterfall of one {state} Urgent message (step {v['step']}, action {act}, {lat}). Rule: "
        f"{WATERFALL_RULE}. Base = mean logit over the 256 background states ({v['base']:.3f}); model logit "
        f"{v['fx']:.3f} (expected gradients are approximately additive); 6 smallest features grouped.")


H6_SKIP = ("H6 skipped: results/sev/outage/ holds only per-run and per-seed CSVs (experiments.outage saves no "
           "message-level states), so the MassCasualty+Outage states of NG-SAC-M seed 0 are not available; "
           "nothing was re-run.")


def h6_possible(res_dir):
    """True only if message-level outage logs (Parquet with state columns) exist under <results>/outage/."""
    for f in (res_dir / "outage").rglob("*.parquet") if (res_dir / "outage").exists() else []:
        if "MassCasualty+Outage" in f.name and "ngsac_m_seed0" in f.name:
            return True
    return False


def make_plots(cfg, res_dir, seeds=(0, 1, 2), out=None, chk=None):
    from experiments import figures_simple as fs
    out = Path(out) if out else res_dir / OUT_SIMPLE
    plt = fs.style()
    pool = pd.concat([load_npz(res_dir / "shap" / f"shap_values_seed{s}.npz") for s in seeds], ignore_index=True)
    w = waterfall_messages(cfg, res_dir)
    jobs = [("H1_shap_summary_urgent", lambda: h1_urgent(pool, plt)),
            ("H2_shap_summary_classes", lambda: h2_classes(pool, plt)),
            ("H3_shap_late_vs_ontime_urgent", lambda: h3_late_ontime(pool, plt, fs)),
            ("H4_shap_waterfall_late", lambda: h_waterfall(w, "late", plt)),
            ("H5_shap_waterfall_ontime", lambda: h_waterfall(w, "on_time", plt))]
    done = []
    for stem, fn in jobs:
        fig, src, cap = fn()
        if stem.startswith("H3"):
            fs.finish(fig.axes[0])
        fs.save(fig, out, stem)
        plt.close("all")
        done.append((stem, src, cap))
        print(f"saved {stem}.pdf/.png")
    skipped = [] if h6_possible(res_dir) else [("H6_shap_summary_outage", H6_SKIP)]
    notes = []
    if chk:
        notes.append(f"SHAP recompute check (`experiments.shap_plots --check`): largest |Delta(recomputed) - "
                     f"Delta(shap_selection.json)| = {chk['max_abs_delta_diff']:.3g} ({chk['where']}; largest "
                     f"|Delta| = {chk['max_abs_delta']:.3g}); largest |phi - phi_seed<s>.parquet| = "
                     f"{chk['max_abs_phi_diff']:.3g}; same messages: {chk['same_messages']}.")
    fs.write_index(out, done, skipped, notes)
    return done, skipped


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/sev.yaml")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--plots", action="store_true")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    ap.add_argument("--out", default=None, help="figure folder (default <results>/figures/simple)")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    res_dir = results_dir(cfg)
    if args.threads:
        import torch
        torch.set_num_threads(args.threads)
    if args.recompute:
        import time
        for s in args.seeds:
            t0 = time.time()
            print(f"saved {recompute_seed(cfg, s, res_dir)} in {time.time() - t0:.0f} s", flush=True)
    chk = None
    if args.check or args.plots:
        chk = check(res_dir, args.seeds)
        print(f"max |Delta diff| = {chk['max_abs_delta_diff']:.3g} at {chk['where']} (max |Delta| "
              f"{chk['max_abs_delta']:.3g}); max |phi diff| = {chk['max_abs_phi_diff']:.3g}; "
              f"same messages: {chk['same_messages']}")
    if args.plots:
        make_plots(cfg, res_dir, args.seeds, args.out, chk)
    return chk


if __name__ == "__main__":
    main()
