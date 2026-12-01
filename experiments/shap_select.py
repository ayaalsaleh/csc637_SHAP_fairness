"""SHAP-based shortfall analysis of NG-SAC-M (pi_0), paper Section IV-B.

For each NG-SAC-M seed (validation logs, seeds 100-109, all 4 scenarios pooled):
  1. load results/sev/runs/ngsac_m_seed<s>/model.pt (the actor);
  2. background = 256 states from the seed's validation logs, stratified by class (equal numbers
     per class, 86/85/85);
  3. explain the actor's logit of the action actually taken (--output prob for the probability);
  4. per class k: up to 1,000 late and 1,000 on-time messages (random, fixed seed);
     Delta_kf = mean phi(late) - mean phi(on-time)  (paper Eq. 9).
Features constant within a class (msg_class) are excluded before ranking. Across seeds:
F*_k = the features in a seed's top 3 by |Delta_kf| in at least 2 of the 3 seeds (if more than 3
qualify: the 3 with the largest mean |Delta|; if fewer, filled with the next by mean |Delta|, listed
under "filled"); omega_kf = mean |Delta_kf| over seeds, normalised to sum 1 over F*_k; xbar_kf = mean
value of feature f over all on-time class-k messages (mean of the seed means). The mean |Delta_kf| of
the server loads give the SGDS server weights rho_kj and the load share gamma_k of the SHAP-guided reward.

Explainer. shap's DeepExplainer has no rule for nn.LayerNorm (the actor is Linear -> ReLU ->
LayerNorm, [9] Sec. 5.2), so the default is GradientExplainer (expected gradients [26]).

kappa of the earlier term `ours` (reward/shap_reward.py): over the late messages of pi_0 in the
(scenario, class) pairs with q_k < 1 under the best-baseline targets (theta.json),
  kappa = mean_i w_k(i) / mean_i (1 - q_k(i)) g(x_i)      (both at beta = 1, same messages i)
with w = static penalty weights and q_k = min(D_k / theta_k, 1) from pi_0's mean validation D_k.

Outputs (results/sev/):
  shap_selection.json        selection, mean |Delta| per feature and seed, omega, xbar, kappa, provenance
  shap/phi_seed<s>.parquet   per explained message: class, late, action, scenario, features, phi

--candidates ctrl: F*_k restricted to the server loads load_s1-load_s5 (the earlier term ours_ctrl),
same rules, computed from the saved shap/phi_seed<s>.parquet without a new SHAP run. Saves
shap_selection_ctrl.json.

Run (about 30-35 min on a laptop CPU for 3 seeds x 6,000 messages):
  python -m experiments.shap_select --out-dir <folder>
  python -m experiments.shap_select --per-group 50 --out-dir <folder>       (quick check)
  python -m experiments.shap_select --candidates ctrl --out-dir <folder>    (seconds, needs the phi files)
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
from env.config import CLASSES, rel_path, results_dir
from experiments.runner import SCENARIOS, log_name
from reward.shap_reward import CTRL_FEATURES, feature_part

S_COLS = ["s_" + f for f in FEATURES]
CONSTANT_IN_CLASS = ["msg_class"]            # = class_id / 2, identical for every class-k message


# ---------------------------------------------------------------- data
def policy_logs(logdir, run):
    """One run's validation logs, 4 scenarios concatenated."""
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
    """deltas: {seed: {feature: Delta}} for one class. Returns the selection dict: features in the
    top `top` by |Delta| of at least `min_seeds` seeds; capped / filled to `top` by mean |Delta| over
    seeds; omega = mean |Delta| normalised over the selection. `exclude` (default msg_class) is
    removed before ranking: it is constant within a class. mean_abs_delta keeps all 16 features.
    `candidates` (default all 16) limits the pool, e.g. CTRL_FEATURES for --candidates ctrl."""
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


def compute_kappa(late, classes, theta, d_pi0, weights, variant="ours"):
    """kappa of the earlier term (module doc). late: DataFrame of pi_0's late messages (columns class,
    scenario, s_<features>). q_k per (scenario, class) = min(D_k(pi_0) / theta_k, 1); only messages of
    pairs with q_k < 1 (term active) enter both means. Returns {variant: detail dict}."""
    q_pair = {(s, k): (min(d_pi0[s][k] / theta[s][k], 1.0) if theta[s][k] > 0 else 1.0)
              for s in theta for k in CLASSES}
    q_all = np.array([q_pair[(s, k)] for s, k in zip(late["scenario"], late["class"])])
    active = q_all < 1.0
    late, q = late[active], q_all[active]
    pairs = sorted({f"{s}|{k}" for s, k in zip(late["scenario"], late["class"])})
    if not len(late):
        raise SystemExit("no late message of pi_0 in a (scenario, class) pair with q_k < 1")
    static = late["class"].map(weights).values.astype(float)
    g = np.zeros(len(late))
    for k in CLASSES:
        m = (late["class"] == k).values
        g[m] = np.broadcast_to(feature_part(classes[k], late[m]), (m.sum(),))
    unscaled = (1.0 - q) * g
    return {variant: {"kappa": float(static.mean() / unscaled.mean()) if unscaled.mean() > 0 else float("nan"),
                      "mean_static": float(static.mean()), "mean_unscaled": float(unscaled.mean()),
                      "n_late": int(len(late)), "n_late_all": int(len(q_all)), "active_pairs": pairs}}


# ---------------------------------------------------------------- main
def load_theta(args, res_dir):
    """The best-baseline theta file (default <results>/theta.json)."""
    theta_path = Path(args.theta) if args.theta else res_dir / "theta.json"
    if not theta_path.exists():
        raise SystemExit(f"no {theta_path}; freeze theta first (experiments.theta --freeze)")
    tfile = json.loads(theta_path.read_text())
    if not tfile.get("frozen"):
        print(f"Note: {theta_path} is not a frozen theta file")
    return theta_path, tfile


def pi0_D(tfile, policy, theta_path):
    """pi_0's mean validation D_k per scenario, as stored in the theta file."""
    if policy not in tfile.get("D_k", {}):
        raise SystemExit(f"{theta_path} has no D_k for {policy}")
    return tfile["D_k"][policy]


def main_ctrl(args, cfg, res_dir, logdir, out_dir):
    """--candidates ctrl: F*_k from CTRL_FEATURES, reusing the saved phi files (no SHAP run).
    Same selection rule, xbar and kappa as the full selection; variant name ours_ctrl."""
    theta_path, tfile = load_theta(args, res_dir)
    theta = tfile["theta"]
    phi_dir = Path(args.phi_dir) if args.phi_dir else res_dir / "shap"
    deltas, dfs = {k: {} for k in CLASSES}, []
    for s in args.seeds:
        p = phi_dir / f"phi_seed{s}.parquet"
        if not p.exists():
            raise SystemExit(f"missing {p}; run experiments.shap_select (full) first")
        phi = pd.read_parquet(p)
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
    kap = compute_kappa(late, classes, theta, d_pi0, cfg["static_penalty"]["weights"], variant="ours_ctrl")

    from experiments.train import git_commit
    res = {"setting": cfg.get("setting", "base"), "date": datetime.date.today().isoformat(),
           "git_commit": git_commit(), "policy": args.policy, "seeds": args.seeds, "split": "validation",
           "candidates": "ctrl", "candidate_features": CTRL_FEATURES,
           "candidates_rule": "F*_k only among the server-load features, the part of the state the "
                              "offloading action can change",
           "phi_source": [rel_path(phi_dir / f"phi_seed{s}.parquet") for s in args.seeds],
           "phi_note": "SHAP values reused from the full SHAP run (no new SHAP run)",
           "top": args.top, "min_seeds": args.min_seeds,
           "excluded_constant_in_class": CONSTANT_IN_CLASS, "features": FEATURES,
           "theta_file": rel_path(theta_path), "theta": theta, "D_k_pi0": d_pi0,
           "static_weights": cfg["static_penalty"]["weights"],
           "kappa": {"ours_ctrl": kap["ours_ctrl"]["kappa"]}, "kappa_detail": kap,
           "kappa_rule": "same as shap_selection.json, with the ctrl selection",
           "classes": classes}
    out_json = out_dir / "shap_selection_ctrl.json"
    out_json.write_text(json.dumps(res, indent=2))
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
    print(f"Saved {out_json}")
    return res


def main(argv=None, cfg=None, logdir=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="config file (default configs/sev.yaml)")
    ap.add_argument("--policy", default="ngsac_m", help="pi_0 run prefix (runs/<policy>_seed<s>)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--theta", default=None, help="default: <results>/theta.json (best-baseline targets)")
    ap.add_argument("--background", type=int, default=256, help="background states (256)")
    ap.add_argument("--per-group", type=int, default=1000, help="late / on-time messages per class (1,000)")
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--min-seeds", type=int, default=2, help="in the top 3 of at least 2 of 3 seeds")
    ap.add_argument("--explainer", default="gradient", choices=["gradient", "deep"])
    ap.add_argument("--output", default="logit", choices=["logit", "prob"])
    ap.add_argument("--nsamples", type=int, default=200, help="GradientExplainer samples per message")
    ap.add_argument("--sample-seed", type=int, default=0, help="RNG for background and message samples")
    ap.add_argument("--runs-dir", default=None, help="default: <results>/runs")
    ap.add_argument("--out-dir", default=None, help="default: <results> (json, shap/)")
    ap.add_argument("--candidates", default="all", choices=["all", "ctrl"],
                    help="ctrl: F*_k from load_s1-load_s5 only, from the saved phi files")
    ap.add_argument("--phi-dir", default=None, help="--candidates ctrl: saved phi files (default <results>/shap)")
    args = ap.parse_args(argv)

    cfg = cfg or load_config(args.config)
    res_dir = results_dir(cfg)
    logdir = Path(logdir) if logdir else res_dir / "logs"
    runs_dir = Path(args.runs_dir) if args.runs_dir else res_dir / "runs"
    out_dir = Path(args.out_dir) if args.out_dir else res_dir
    (out_dir / "shap").mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "shap_selection.json"
    if args.candidates == "ctrl":
        return main_ctrl(args, cfg, res_dir, logdir, out_dir)

    theta_path, tfile = load_theta(args, res_dir)
    theta = tfile["theta"]

    deltas, dfs, timing = {k: {} for k in CLASSES}, [], {}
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
        for k, v in seed_deltas(p).items():
            deltas[k][s] = v
        timing[str(s)] = round(time.time() - t0, 1)
        print(f"seed {s}: done in {timing[str(s)]:.0f} s", flush=True)

    xbar = on_time_means(dfs)
    classes = {}
    for k in CLASSES:
        sel = select_features({s: deltas[k][s]["delta"] for s in args.seeds}, args.top, args.min_seeds)
        sel.update(xbar=xbar[k],
                   n_late={str(s): deltas[k][s]["n_late"] for s in args.seeds},
                   n_on_time={str(s): deltas[k][s]["n_on_time"] for s in args.seeds})
        classes[k] = sel

    # kappa over the late messages of pi_0 (validation, all seeds and scenarios)
    late = pd.concat(dfs, ignore_index=True)
    late = late[late["late"]]
    d_pi0 = pi0_D(tfile, args.policy, theta_path)
    kap = compute_kappa(late, classes, theta, d_pi0, cfg["static_penalty"]["weights"])

    from experiments.train import git_commit
    res = {"setting": cfg.get("setting", "base"), "date": datetime.date.today().isoformat(),
           "git_commit": git_commit(), "policy": args.policy, "seeds": args.seeds, "split": "validation",
           "explainer": {"gradient": "shap.GradientExplainer", "deep": "shap.DeepExplainer"}[args.explainer],
           "explainer_note": "DeepExplainer has no rule for nn.LayerNorm (additivity fails), so "
                             "GradientExplainer (expected gradients) is used; see module docstring",
           "output": f"{args.output} of the action taken", "nsamples": args.nsamples,
           "n_background": args.background, "background": "stratified by class, equal numbers",
           "per_group": args.per_group, "top": args.top, "min_seeds": args.min_seeds,
           "excluded_constant_in_class": CONSTANT_IN_CLASS,
           "exclusion_rule": "features constant within a class are excluded from F*_k before ranking",
           "sample_seed": args.sample_seed, "seconds_per_seed": timing, "features": FEATURES,
           "theta_file": rel_path(theta_path), "theta": theta, "D_k_pi0": d_pi0,
           "static_weights": cfg["static_penalty"]["weights"],
           "kappa": {"ours": kap["ours"]["kappa"]}, "kappa_detail": kap,
           "kappa_rule": "mean static penalty per late message / mean unscaled "
                         "term per late message, both at beta = 1, over the late messages of pi_0 "
                         "(validation, 3 seeds) in (scenario, class) pairs with q_k < 1 under the frozen theta",
           "classes": classes}
    out_json.write_text(json.dumps(res, indent=2))

    for k in CLASSES:
        c = classes[k]
        w = ", ".join(f"{f} {c['omega'][f]:.2f}" for f in c["features"])
        note = f"  (filled: {c['filled']})" if c["filled"] else ""
        print(f"{k:<12s} F* = {w}{note}")
    print(f"kappa ours {kap['ours']['kappa']:.3f}")
    print(f"Saved {out_json}, {out_dir / 'shap'}/phi_seed*.parquet")
    return res


if __name__ == "__main__":
    main()
