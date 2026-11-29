"""Step B: SHAP feature selection on NG-SAC-M (pi_0) and the D12 strength constant kappa.

Plan section 12 / README "Method details". For each NG-SAC-M seed (validation logs, seeds 100-109,
all 4 scenarios pooled):
  1. load <results>/runs/ngsac_m_seed<s>/model.pt (the actor);
  2. background = 256 states from the seed's validation logs, stratified by class (ours: equal
     numbers per class, 86/85/85, so each class's states shape the baseline equally);
  3. explain the actor's output for the action actually taken (the column of the chosen
     action; default the logit, --output prob for the softmax probability);
  4. per class k: up to 1,000 late and 1,000 on-time messages (random, fixed seed);
     Delta_kf = mean phi(late) - mean phi(on-time).
Features constant within a class (CONSTANT_IN_CLASS: msg_class) are excluded before ranking,
since |x - xbar| = 0 for every class-k message and their term would always be 0 (ours; recorded
as "excluded" per class in the JSON; V2 uses the same pool).
Across seeds: F*_k = the features in a seed's top 3 by |Delta_kf| in at least 2 of the 3 seeds
(if more than 3 qualify: the 3 with the largest mean |Delta|; if fewer, filled with the next by
mean |Delta| over seeds, listed under "filled"); omega_kf = mean |Delta_kf| over seeds,
normalised to sum 1 over F*_k; xbar_kf = mean value of feature f over ALL on-time class-k
messages of the validation logs (mean of the seed means), saved for all 16 features (V2, V3).
V2's random feature per class is drawn here once (shap_reward.v2_seed; from the 15 features
other than msg_class, which is constant within a class so its term would always be 0; ours).

Explainer. shap's DeepExplainer has no rule for nn.LayerNorm (our actor: Linear -> ReLU ->
LayerNorm, [9] Sec. 5.2): it warns "unrecognized nn.Module: LayerNorm" and its values miss
the logit difference (additivity error 0.18 vs a logit range of 1.45 on seed 0, Step 3a
check). So the default is GradientExplainer (expected gradients: SHAP values of a smooth
model, approximately additive; mean error about 5 % of |f(x) - E f| at nsamples 200).
--explainer deep is kept for the record.

kappa (D12, revised Nov 13): over the late messages of pi_0 (validation logs, 3 seeds) in the
(scenario, class) pairs where our term is active, i.e. q_k < 1 under the frozen theta:
  kappa_v = mean_i w_k(i) / mean_i (1 - q_k(i)) g_v(x_i)      (both at beta = 1, same messages i)
with w = static penalty weights, q_k = min(D_k / theta_k, 1) from pi_0's mean validation D_k
and the frozen theta (<results>/theta.json), g_v the feature part of reward/shap_reward.py.
Pairs with q_k = 1 (NG-SAC-M sets the target; our term is 0 there) are left out, so kappa
matches the static penalty's strength where our term acts. Computed for ours and V1-V3.

Outputs (setting folder, e.g. results/sev/):
  shap_selection.json        selection, omega, xbar, kappa, theta copy, provenance
  shap/phi_seed<s>.parquet   per explained message: class, late, action, scenario, features, phi
  figures/diagnostics/shap_delta_bar.png       |Delta_kf| per class (mean over seeds, range over seeds)
  figures/diagnostics/shap_late_vs_ontime.png  late vs on-time distributions of the selected features

--candidates ctrl (D13, Nov 14; ours): F*_k restricted to the server-load features load_s1-load_s5
(reward.shap_reward.CTRL_FEATURES, the part of the state the offloading action can change), same
top-3 / min-2-seeds / omega / xbar rules and constant-in-class exclusion. No new SHAP run: Delta
is computed from the saved shap/phi_seed<s>.parquet; xbar and kappa (D12 rule, variant
ours_ctrl) from the same validation logs. Saves shap_selection_ctrl.json and
figures/shap_*_ctrl.png; shap_selection.json and the phi files are not touched.

Run (about 30-35 min on a laptop CPU for 3 seeds x 6,000 messages):
  python -m experiments.shap_select --config configs/sev.yaml
  python -m experiments.shap_select --config configs/sev.yaml --per-group 50 --out-dir <tmp>   (quick check)
  python -m experiments.shap_select --config configs/sev.yaml --plots-only   (redraw from shap/*.parquet)
  python -m experiments.shap_select --config configs/sev.yaml --candidates ctrl   (D13, seconds)
"""
import argparse
import datetime
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from agents.ngsac_m import NGSACM
from env import FEATURES, load_config
from env.config import CLASSES, results_dir
from experiments.runner import SCENARIOS, log_name
from reward.shap_reward import CTRL_FEATURES, VARIANTS, feature_part

S_COLS = ["s_" + f for f in FEATURES]
CONSTANT_IN_CLASS = ["msg_class"]            # = class_id / 2, identical for every class-k message


# ---------------------------------------------------------------- data
def policy_logs(logdir, run):
    """One run's validation logs, 4 scenarios concatenated (plan section 12: validation seeds)."""
    parts = []
    for sc in SCENARIOS:
        p = Path(logdir) / log_name(run, sc, "validation")
        if not p.exists():
            raise SystemExit(f"missing {p}; run experiments.evaluate --split validation first")
        parts.append(pd.read_parquet(p))
    df = pd.concat(parts, ignore_index=True)
    df["late"] = ~df["on_time"].astype(bool)
    return df


def stratified_background(df, n, rng):
    """n states, n // 3 per class (remainder to the first classes), sampled without replacement."""
    quota = [n // len(CLASSES) + (i < n % len(CLASSES)) for i in range(len(CLASSES))]
    idx = []
    for k, m in zip(CLASSES, quota):
        pool = np.flatnonzero(df["class"].values == k)
        idx += list(rng.choice(pool, size=min(m, len(pool)), replace=False))
    return df.iloc[np.sort(idx)]


def sample_groups(df, n, rng):
    """Up to n late and n on-time messages per class; returns the sampled rows (index kept)."""
    picks = []
    for k in CLASSES:
        for late in (True, False):
            pool = np.flatnonzero((df["class"].values == k) & (df["late"].values == late))
            picks += list(rng.choice(pool, size=min(n, len(pool)), replace=False))
    return df.iloc[np.sort(picks)]


# ---------------------------------------------------------------- SHAP
class ChosenOutput(torch.nn.Module):
    """Actor output for one action as a 1-column model (logit, or probability with prob=True)."""

    def __init__(self, net, action, prob=False):
        super().__init__()
        self.net, self.action, self.prob = net, int(action), prob

    def forward(self, s):
        z = self.net(s)
        z = torch.softmax(z, -1) if self.prob else z
        return z[:, self.action:self.action + 1]


def explain(net, background, X, actions, explainer="gradient", output="logit", nsamples=200,
            batch_size=200, rseed=0):
    """phi (n x 16): SHAP values of the chosen action's output for each row of X.
    One explainer per action (only the chosen column is computed, 6x faster than all outputs)."""
    import shap
    bg = torch.tensor(np.array(background), dtype=torch.float32)
    phi = np.zeros((len(X), X.shape[1]), np.float64)
    for a in np.unique(actions):
        rows = np.flatnonzero(actions == a)
        model = ChosenOutput(net, a, output == "prob").eval()
        x = torch.tensor(np.array(X[rows]), dtype=torch.float32)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")            # shap's numpy deprecation notices
            if explainer == "deep":
                sv = shap.DeepExplainer(model, bg).shap_values(x, check_additivity=False)
            else:
                sv = shap.GradientExplainer(model, bg, batch_size=batch_size).shap_values(
                    x, nsamples=nsamples, rseed=rseed)
        phi[rows] = np.asarray(sv).reshape(len(rows), X.shape[1])
    return phi


def seed_deltas(phi_df):
    """Per class: Delta_f = mean phi(late) - mean phi(on-time), and the group sizes."""
    out = {}
    for k in CLASSES:
        g = phi_df[phi_df["class"] == k]
        late, ont = g[g["late"]], g[~g["late"]]
        cols = ["phi_" + f for f in FEATURES]
        d = (late[cols].mean() - ont[cols].mean()).values if len(late) and len(ont) \
            else np.full(len(FEATURES), np.nan)
        out[k] = {"delta": dict(zip(FEATURES, map(float, d))), "n_late": int(len(late)),
                  "n_on_time": int(len(ont))}
    return out


# ---------------------------------------------------------------- selection
def select_features(deltas, top=3, min_seeds=2, exclude=CONSTANT_IN_CLASS, candidates=None):
    """deltas: {seed: {feature: Delta}} for one class. Returns the selection dict (plan section 12):
    features in the top `top` by |Delta| of at least `min_seeds` seeds; capped / filled to `top`
    by mean |Delta| over seeds; omega = mean |Delta| normalised over the selection.
    `exclude` (default msg_class) is removed before ranking: constant within a class, so
    |x - xbar| = 0 and its term would always be 0 (ours). mean_abs_delta keeps all 16 features.
    `candidates` (default all 16) limits the pool, e.g. CTRL_FEATURES for --candidates ctrl (D13)."""
    seeds = sorted(deltas)
    pool = FEATURES if candidates is None else [f for f in FEATURES if f in candidates]
    cand = [f for f in pool if f not in exclude]
    absd = {s: {f: abs(deltas[s][f]) for f in FEATURES} for s in seeds}
    mean_abs = {f: float(np.nanmean([absd[s][f] for s in seeds])) for f in FEATURES}
    tops = {s: sorted(cand, key=lambda f: -np.nan_to_num(absd[s][f], nan=-1))[:top] for s in seeds}
    counts = {f: sum(f in tops[s] for s in seeds) for f in cand}
    by_mean = sorted(cand, key=lambda f: -mean_abs[f])                # stable: FEATURES order on ties
    qualified = [f for f in by_mean if counts[f] >= min_seeds]
    chosen = qualified[:top]
    filled = [f for f in by_mean if f not in chosen][: top - len(chosen)]
    chosen += filled
    total = sum(mean_abs[f] for f in chosen)
    omega = {f: (mean_abs[f] / total if total > 0 else 1.0 / len(chosen)) for f in chosen}
    return {"features": chosen, "omega": omega, "filled": filled,
            "excluded": [f for f in pool if f in exclude], "candidates": list(pool),
            "dropped_over_top": qualified[top:], "counts": counts,
            "top_per_seed": {str(s): tops[s] for s in seeds}, "mean_abs_delta": mean_abs,
            "delta_per_seed": {str(s): deltas[s] for s in seeds}}


def on_time_means(dfs):
    """xbar[k][f] = mean over seeds of the mean of feature f over on-time class-k messages."""
    out = {}
    for k in CLASSES:
        per_seed = [df.loc[(df["class"] == k) & ~df["late"], S_COLS].mean().values for df in dfs]
        out[k] = dict(zip(FEATURES, map(float, np.mean(per_seed, 0))))
    return out


def draw_v2(seed):
    """V2's one random feature per class (fixed seed; msg_class excluded, see module doc)."""
    rng = np.random.default_rng(seed)
    pool = [f for f in FEATURES if f not in CONSTANT_IN_CLASS]
    return {k: str(rng.choice(pool)) for k in CLASSES}


def compute_kappa(late, classes, theta, d_pi0, weights, variants=VARIANTS):
    """D12 (revised Nov 13). late: DataFrame of pi_0's late messages (columns class, scenario,
    s_<features>). q_k per (scenario, class) = min(D_k(pi_0) / theta_k, 1); only messages of pairs
    with q_k < 1 (our term active) enter both means. Returns {variant: detail dict}."""
    q_pair = {(s, k): (min(d_pi0[s][k] / theta[s][k], 1.0) if theta[s][k] > 0 else 1.0)
              for s in theta for k in CLASSES}
    q_all = np.array([q_pair[(s, k)] for s, k in zip(late["scenario"], late["class"])])
    active = q_all < 1.0
    late, q = late[active], q_all[active]
    pairs = sorted({f"{s}|{k}" for s, k in zip(late["scenario"], late["class"])})
    if not len(late):
        raise SystemExit("D12: no late message of pi_0 in a (scenario, class) pair with q_k < 1")
    static = late["class"].map(weights).values.astype(float)
    out = {}
    for v in variants:
        g = np.zeros(len(late))
        for k in CLASSES:
            m = (late["class"] == k).values
            g[m] = np.broadcast_to(feature_part(v, classes[k], late[m]), (m.sum(),))
        unscaled = (1.0 - q) * g
        out[v] = {"kappa": float(static.mean() / unscaled.mean()) if unscaled.mean() > 0 else float("nan"),
                  "mean_static": float(static.mean()), "mean_unscaled": float(unscaled.mean()),
                  "n_late": int(len(late)), "n_late_all": int(len(q_all)), "active_pairs": pairs}
    return out


# ---------------------------------------------------------------- plots
BLUE, ORANGE, GREY, INK, INK2 = "#2a78d6", "#eb6834", "#c3c2b7", "#0b0b0b", "#52514e"   # dataviz palette


def plot_delta_bars(sel, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), sharex=False)
    for ax, k in zip(axes, CLASSES):
        c = sel[k]
        per_seed = np.array([[abs(c["delta_per_seed"][s][f]) for f in FEATURES] for s in c["delta_per_seed"]])
        order = np.argsort(-per_seed.mean(0))[::-1]                    # largest at the top
        y = np.arange(len(FEATURES))
        m = per_seed.mean(0)[order]
        lo, hi = m - per_seed.min(0)[order], per_seed.max(0)[order] - m
        colors = [BLUE if FEATURES[i] in c["features"] else GREY for i in order]
        ax.barh(y, m, color=colors, height=0.7, xerr=[lo, hi], error_kw=dict(ecolor=INK2, lw=0.8))
        ax.set_yticks(y, [FEATURES[i] for i in order], fontsize=8, color=INK2)
        ax.set_title(k + "\nF* = " + ", ".join(c["features"]), fontsize=9, color=INK)
        ax.set_xlabel("|Delta| = |mean phi(late) - mean phi(on-time)|", fontsize=8, color=INK2)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(axis="x", color="#e5e4df", lw=0.6)
        ax.set_axisbelow(True)
    fig.suptitle("SHAP difference late vs on-time per feature, NG-SAC-M (bars: mean over seeds, "
                 "whiskers: min-max; blue = selected)", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_distributions(phi_all, sel, xbar, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 3, figsize=(11, 8.5))
    bins = np.linspace(0, 1, 26)
    for r, k in enumerate(CLASSES):
        g = phi_all[phi_all["class"] == k]
        for c, f in enumerate(sel[k]["features"][:3]):
            ax = axes[r, c]
            for late, col, lab in ((False, BLUE, "on time"), (True, ORANGE, "late")):
                v = g.loc[g["late"] == late, "s_" + f]
                ax.hist(v, bins=bins, density=True, histtype="step", lw=2, color=col,
                        label=f"{lab} (n={len(v)})")
            ax.axvline(xbar[k][f], color=INK2, ls="--", lw=1, label="xbar (on-time mean)")
            ax.set_title(f"{k}: {f} (omega {sel[k]['omega'][f]:.2f})", fontsize=9, color=INK)
            ax.tick_params(labelsize=7, colors=INK2)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.legend(fontsize=7, frameon=False)
    fig.suptitle("Feature values of late vs on-time messages, selected features (NG-SAC-M, "
                 "validation, seeds pooled)", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- main
def load_theta(args, res_dir):
    """The frozen D11 theta file (default <results>/theta.json)."""
    theta_path = Path(args.theta) if args.theta else res_dir / "theta.json"
    if not theta_path.exists():
        raise SystemExit(f"no {theta_path}; freeze theta first (experiments.theta --freeze)")
    tfile = json.loads(theta_path.read_text())
    if not tfile.get("frozen"):
        print(f"Note: {theta_path} is not a frozen D11 theta file")
    return theta_path, tfile


def pi0_D(tfile, policy, theta_path):
    """pi_0's mean validation D_k per scenario, as stored in the theta file (D11)."""
    if policy not in tfile.get("D_k", {}):
        raise SystemExit(f"{theta_path} has no D_k for {policy}")
    return tfile["D_k"][policy]


def main_ctrl(args, cfg, res_dir, logdir, out_dir):
    """--candidates ctrl (D13): F*_k from CTRL_FEATURES, reusing the saved phi files (no SHAP run).
    Same selection rule, xbar and D12 kappa as the full selection; variant name ours_ctrl."""
    theta_path, tfile = load_theta(args, res_dir)
    theta = tfile["theta"]
    phi_dir = Path(args.phi_dir) if args.phi_dir else res_dir / "shap"
    deltas, dfs, phis = {k: {} for k in CLASSES}, [], []
    for s in args.seeds:
        p = phi_dir / f"phi_seed{s}.parquet"
        if not p.exists():
            raise SystemExit(f"missing {p}; run experiments.shap_select (full) first")
        phi = pd.read_parquet(p)
        phis.append(phi)
        for k, v in seed_deltas(phi).items():
            deltas[k][s] = v
        dfs.append(policy_logs(logdir, f"{args.policy}_seed{s}"))
    xbar = on_time_means(dfs)
    classes = {}
    for k in CLASSES:
        sel = select_features({s: deltas[k][s]["delta"] for s in args.seeds}, args.top, args.min_seeds,
                              candidates=CTRL_FEATURES)
        sel.update(xbar=xbar[k], n_late={str(s): deltas[k][s]["n_late"] for s in args.seeds},
                   n_on_time={str(s): deltas[k][s]["n_on_time"] for s in args.seeds})
        classes[k] = sel
    late = pd.concat(dfs, ignore_index=True)
    late = late[late["late"]]
    d_pi0 = pi0_D(tfile, args.policy, theta_path)
    kap = compute_kappa(late, classes, theta, d_pi0, cfg["static_penalty"]["weights"],
                        variants=("ours_ctrl",))

    from experiments.train import git_commit
    res = {"step": "B (D13: --candidates ctrl)",
           "plan": "plan section 12; D11 (theta), D12 (kappa), D13 (ctrl candidates)",
           "setting": cfg.get("setting", "base"), "date": datetime.date.today().isoformat(),
           "git_commit": git_commit(), "policy": args.policy, "seeds": args.seeds, "split": "validation",
           "candidates": "ctrl", "candidate_features": CTRL_FEATURES,
           "candidates_rule": "D13 (Nov 14): F*_k only among the server-load features, the part of the "
                              "state the offloading action can change",
           "phi_source": [str(phi_dir / f"phi_seed{s}.parquet") for s in args.seeds],
           "phi_note": "SHAP values reused from the full Step B run (no new SHAP run)",
           "top": args.top, "min_seeds": args.min_seeds,
           "excluded_constant_in_class": CONSTANT_IN_CLASS, "features": FEATURES,
           "theta_file": str(theta_path), "theta": theta, "D_k_pi0": d_pi0,
           "static_weights": cfg["static_penalty"]["weights"],
           "kappa": {"ours_ctrl": kap["ours_ctrl"]["kappa"]}, "kappa_detail": kap,
           "kappa_rule": "D12 (revised Nov 13), same as shap_selection.json, with the ctrl selection",
           "classes": classes}
    out_json = out_dir / "shap_selection_ctrl.json"
    out_json.write_text(json.dumps(res, indent=2))
    phi_all = pd.concat(phis, ignore_index=True)
    plot_delta_bars(classes, out_dir / "figures" / "diagnostics" / "shap_delta_bar_ctrl.png")
    plot_distributions(phi_all, classes, xbar, out_dir / "figures" / "diagnostics" / "shap_late_vs_ontime_ctrl.png")
    for k in CLASSES:
        c = classes[k]
        w = ", ".join(f"{f} {c['omega'][f]:.3f}" for f in c["features"])
        note = f"  (filled: {c['filled']})" if c["filled"] else ""
        cnt = ", ".join(f"{f} {c['counts'][f]}" for f in c["candidates"])
        print(f"{k:<12s} F* = {w}{note}   [seeds in top 3: {cnt}]")
    d = kap["ours_ctrl"]
    print(f"kappa ours_ctrl {d['kappa']:.3f}  (mean static {d['mean_static']:.4f} / mean unscaled "
          f"{d['mean_unscaled']:.5f}; {d['n_late']} of {d['n_late_all']} late messages, "
          f"pairs {d['active_pairs']})")
    print(f"Saved {out_json}, {out_dir / 'figures' / 'diagnostics'}/shap_*_ctrl.png")
    return res


def main(argv=None, cfg=None, logdir=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="e.g. configs/sev.yaml (main setting)")
    ap.add_argument("--policy", default="ngsac_m", help="pi_0 run prefix (runs/<policy>_seed<s>)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--theta", default=None, help="default: the frozen <results>/theta.json (D11)")
    ap.add_argument("--background", type=int, default=256, help="plan section 12: 256")
    ap.add_argument("--per-group", type=int, default=1000, help="late / on-time messages per class (1,000)")
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--min-seeds", type=int, default=2, help="in the top 3 of at least 2 of 3 seeds")
    ap.add_argument("--explainer", default="gradient", choices=["gradient", "deep"])
    ap.add_argument("--output", default="logit", choices=["logit", "prob"])
    ap.add_argument("--nsamples", type=int, default=200, help="GradientExplainer samples per message")
    ap.add_argument("--sample-seed", type=int, default=0, help="RNG for background and message samples")
    ap.add_argument("--runs-dir", default=None, help="default: <results>/runs")
    ap.add_argument("--out-dir", default=None, help="default: <results> (json, shap/, figures/)")
    ap.add_argument("--plots-only", action="store_true", help="redraw figures from the saved json + parquet")
    ap.add_argument("--candidates", default="all", choices=["all", "ctrl"],
                    help="ctrl: F*_k from load_s1-load_s5 only, from the saved phi files (D13)")
    ap.add_argument("--phi-dir", default=None, help="--candidates ctrl: saved phi files (default <results>/shap)")
    args = ap.parse_args(argv)

    cfg = cfg or load_config(args.config)
    res_dir = results_dir(cfg)
    logdir = Path(logdir) if logdir else res_dir / "logs"
    runs_dir = Path(args.runs_dir) if args.runs_dir else res_dir / "runs"
    out_dir = Path(args.out_dir) if args.out_dir else res_dir
    (out_dir / "shap").mkdir(parents=True, exist_ok=True)
    (out_dir / "figures" / "diagnostics").mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "shap_selection.json"
    if args.candidates == "ctrl":
        return main_ctrl(args, cfg, res_dir, logdir, out_dir)

    if args.plots_only:
        res = json.loads(out_json.read_text())
        phi_all = pd.concat([pd.read_parquet(out_dir / "shap" / f"phi_seed{s}.parquet") for s in res["seeds"]])
        plot_delta_bars(res["classes"], out_dir / "figures" / "diagnostics" / "shap_delta_bar.png")
        plot_distributions(phi_all, res["classes"], {k: res["classes"][k]["xbar"] for k in CLASSES},
                           out_dir / "figures" / "diagnostics" / "shap_late_vs_ontime.png")
        print(f"Figures redrawn in {out_dir / 'figures' / 'diagnostics'}")
        return res

    theta_path, tfile = load_theta(args, res_dir)
    theta = tfile["theta"]

    deltas, dfs, phis, timing = {k: {} for k in CLASSES}, [], [], {}
    for s in args.seeds:
        t0 = time.time()
        run = f"{args.policy}_seed{s}"
        df = policy_logs(logdir, run)
        dfs.append(df)
        agent = NGSACM(cfg, seed=s, device="cpu")
        agent.load(runs_dir / run / "model.pt")
        net = agent.actor.net.eval()
        rng = np.random.default_rng([args.sample_seed, s])
        bg = stratified_background(df, args.background, rng)
        msgs = sample_groups(df, args.per_group, rng)
        print(f"seed {s}: {len(df)} validation messages, background {len(bg)}, explaining {len(msgs)} "
              f"({args.explainer}, {args.output})", flush=True)
        phi = explain(net, bg[S_COLS].values, msgs[S_COLS].values, msgs["action"].values,
                      args.explainer, args.output, args.nsamples, rseed=args.sample_seed + s)
        p = msgs[["scenario", "run", "step", "class", "late", "action"] + S_COLS].copy()
        p[["phi_" + f for f in FEATURES]] = phi
        p["seed"] = s
        p.to_parquet(out_dir / "shap" / f"phi_seed{s}.parquet", index=False)
        phis.append(p)
        for k, v in seed_deltas(p).items():
            deltas[k][s] = v
        timing[str(s)] = round(time.time() - t0, 1)
        print(f"seed {s}: done in {timing[str(s)]:.0f} s", flush=True)

    xbar = on_time_means(dfs)
    v2 = draw_v2((cfg.get("shap_reward") or {}).get("v2_seed", 0))
    classes = {}
    for k in CLASSES:
        sel = select_features({s: deltas[k][s]["delta"] for s in args.seeds}, args.top, args.min_seeds)
        sel.update(xbar=xbar[k], v2_feature=v2[k],
                   n_late={str(s): deltas[k][s]["n_late"] for s in args.seeds},
                   n_on_time={str(s): deltas[k][s]["n_on_time"] for s in args.seeds})
        classes[k] = sel

    # D12: kappa over all late messages of pi_0 (validation, all seeds and scenarios)
    late = pd.concat(dfs, ignore_index=True)
    late = late[late["late"]]
    d_pi0 = pi0_D(tfile, args.policy, theta_path)
    kap = compute_kappa(late, classes, theta, d_pi0, cfg["static_penalty"]["weights"])

    from experiments.train import git_commit
    res = {"step": "B", "plan": "plan section 12; D11 (theta), D12 (kappa)",
           "setting": cfg.get("setting", "base"), "date": datetime.date.today().isoformat(),
           "git_commit": git_commit(), "policy": args.policy, "seeds": args.seeds, "split": "validation",
           "explainer": {"gradient": "shap.GradientExplainer", "deep": "shap.DeepExplainer"}[args.explainer],
           "explainer_note": "DeepExplainer has no rule for nn.LayerNorm (additivity fails), so "
                             "GradientExplainer (expected gradients) is used; see module docstring",
           "output": f"{args.output} of the action taken", "nsamples": args.nsamples,
           "n_background": args.background, "background": "stratified by class, equal numbers",
           "per_group": args.per_group, "top": args.top, "min_seeds": args.min_seeds,
           "excluded_constant_in_class": CONSTANT_IN_CLASS,
           "exclusion_rule": "features constant within a class are excluded from F*_k and V2 "
                             "before ranking, since |x - xbar| = 0",
           "sample_seed": args.sample_seed, "seconds_per_seed": timing, "features": FEATURES,
           "theta_file": str(theta_path), "theta": theta, "D_k_pi0": d_pi0,
           "static_weights": cfg["static_penalty"]["weights"],
           "kappa": {v: kap[v]["kappa"] for v in VARIANTS}, "kappa_detail": kap,
           "kappa_rule": "D12 (revised Nov 13): mean static penalty per late message / mean unscaled "
                         "term per late message, both at beta = 1, over the late messages of pi_0 "
                         "(validation, 3 seeds) in (scenario, class) pairs with q_k < 1 under the frozen theta",
           "classes": classes}
    out_json.write_text(json.dumps(res, indent=2))

    phi_all = pd.concat(phis, ignore_index=True)
    plot_delta_bars(classes, out_dir / "figures" / "diagnostics" / "shap_delta_bar.png")
    plot_distributions(phi_all, classes, xbar, out_dir / "figures" / "diagnostics" / "shap_late_vs_ontime.png")

    for k in CLASSES:
        c = classes[k]
        w = ", ".join(f"{f} {c['omega'][f]:.2f}" for f in c["features"])
        note = f"  (filled: {c['filled']})" if c["filled"] else ""
        print(f"{k:<12s} F* = {w}{note}  V2: {c['v2_feature']}")
    print("kappa: " + ", ".join(f"{v} {kap[v]['kappa']:.3f}" for v in VARIANTS))
    print(f"Saved {out_json}, {out_dir / 'shap'}/phi_seed*.parquet, {out_dir / 'figures' / 'diagnostics'}/shap_*.png")
    return res


if __name__ == "__main__":
    main()
