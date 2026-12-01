"""Inputs of the SHAP-guided reward ours_act (paper Eq. 10): load statistics, gamma_k and kappa.

No SHAP run and no training: everything comes from files that already exist.
  gamma_k                   shap_selection.json (mean |Delta| of the SHAP analysis): sum over
                            load_s1-s5 / max over all 16 features
  xbar_jk, sd_jk            load_s<j> over pi_0's on-time class-k messages sent to server j
                            (validation, seeds 0-2 pooled, std with ddof 1)
  theta (q_k)               theta_parity.json (NG-SAC-M's MDR per scenario)
  pi_0 D_k (active pairs)   theta.json "D_k" of ngsac_m (validation, mean of the 3 seed means)
  late messages             pi_0's validation logs (ngsac_m_seed0-2, seeds 100-109)

kappa (strength match with the static penalty): over pi_0's late validation messages in the
(scenario, class) pairs with q_k = min(D_k(pi_0) / theta_k, 1) < 1,
    kappa = mean w_k / mean w_k (1 - q_k) (1 + gamma_k g)       (beta = 1, same messages).
Also reported: mean and max of the factor (1 + gamma_k g) over all of pi_0's late messages per class.
The same xbar_jk are the reservation thresholds of SGDS.

Run (seconds):  python -m experiments.act_select
Saves results/sev/shap_selection_act.json and prints kappa.
"""
import argparse
import datetime
import json
from pathlib import Path

import numpy as np
import pandas as pd

from env import FEATURES, load_config
from env.config import CLASSES, rel_path, results_dir
from experiments.shap_select import pi0_D, policy_logs
from reward.act_reward import Z_CAP, act_part, server_of
from reward.shap_reward import CTRL_FEATURES


def compute_kappa_act(late, classes, theta, d_pi0, weights):
    """kappa of ours_act (module doc). late: pi_0's late messages (class, scenario, action,
    s_<features>). Returns a detail dict."""
    q_pair = {(s, k): (min(d_pi0[s][k] / theta[s][k], 1.0) if theta[s][k] > 0 else 1.0)
              for s in theta for k in CLASSES}
    q_all = np.array([q_pair[(s, k)] for s, k in zip(late["scenario"], late["class"])])
    active = q_all < 1.0
    late, q = late[active], q_all[active]
    if not len(late):
        raise SystemExit("no late message of pi_0 in a (scenario, class) pair below the target")
    pairs = sorted({f"{s}|{k}" for s, k in zip(late["scenario"], late["class"])})
    w = late["class"].map(weights).values.astype(float)
    s = np.zeros(len(late))
    for k in CLASSES:
        m = (late["class"] == k).values
        if m.any():
            s[m] = np.broadcast_to(act_part(classes[k], late[m]), (m.sum(),))
    unscaled = w * (1.0 - q) * (1.0 + s)
    return {"kappa": float(w.mean() / unscaled.mean()), "mean_static": float(w.mean()),
            "mean_unscaled": float(unscaled.mean()), "mean_S": float(s.mean()),
            "share_S_positive": float((s > 0).mean()), "n_late": int(len(late)),
            "n_late_all": int(len(q_all)), "active_pairs": pairs}


def gamma_of(mean_abs_delta):
    """gamma_k: sum of mean|Delta| over the 5 server loads / max over all 16 features."""
    load = sum(mean_abs_delta[f] for f in CTRL_FEATURES)
    top = max(mean_abs_delta[f] for f in FEATURES)
    return float(load / top) if top > 0 else 0.0


def stats_of(x):
    """{"mean", "sd", "n"} of a 1-D sample; sd = 0 when n < 2 (then g = 0)."""
    x = np.asarray(x, dtype=float)
    sd = float(x.std(ddof=1)) if len(x) >= 2 else 0.0
    return {"mean": float(x.mean()) if len(x) else 0.0, "sd": sd if np.isfinite(sd) else 0.0, "n": int(len(x))}


def class_stats(on_time, k):
    """Per class k: per-server stats of load_s<j> over on-time class-k messages sent to server j."""
    g = on_time[on_time["class"] == k]
    return {f: stats_of(g.loc[g["action"] == server_of(f), "s_" + f]) for f in CTRL_FEATURES}


def factor_stats(late, classes):
    """Mean and max of (1 + gamma_k g) over all late pi_0 messages per class (for the report)."""
    out = {}
    for k in CLASSES:
        g = late[late["class"] == k]
        f = 1.0 + np.broadcast_to(act_part(classes[k], g), (len(g),))
        out[k] = {"mean": float(f.mean()), "max": float(f.max()),
                  "share_above_1": float((f > 1).mean()), "n_late": int(len(g))}
    return out


def main(argv=None, cfg=None, logdir=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="config file (default configs/sev.yaml)")
    ap.add_argument("--policy", default="ngsac_m")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--shap", default=None, help="default <results>/shap_selection.json (gamma_k)")
    ap.add_argument("--parity", default=None, help="default <results>/theta_parity.json")
    ap.add_argument("--theta", default=None, help="default <results>/theta.json (pi_0 D_k)")
    ap.add_argument("--out", default=None, help="default <results>/shap_selection_act.json")
    args = ap.parse_args(argv)

    cfg = cfg or load_config(args.config)
    res = results_dir(cfg)
    logdir = Path(logdir) if logdir else res / "logs"
    paths = {"shap": Path(args.shap) if args.shap else res / "shap_selection.json",
             "parity": Path(args.parity) if args.parity else res / "theta_parity.json",
             "theta": Path(args.theta) if args.theta else res / "theta.json"}
    for name, p in paths.items():
        if not p.exists():
            raise SystemExit(f"missing {p} ({name})")
    shap_sel = json.loads(paths["shap"].read_text())
    parity = json.loads(paths["parity"].read_text())
    tfile = json.loads(paths["theta"].read_text())
    theta = parity["theta"]
    d_pi0 = pi0_D(tfile, args.policy, paths["theta"])
    weights = cfg["static_penalty"]["weights"]
    dfs = [policy_logs(logdir, f"{args.policy}_seed{s}") for s in args.seeds]
    pooled = pd.concat(dfs, ignore_index=True)
    on_time, late = pooled[~pooled["late"]], pooled[pooled["late"]]
    classes = {}
    for k in CLASSES:
        mad = shap_sel["classes"][k]["mean_abs_delta"]
        classes[k] = {"gamma": gamma_of(mad), "gamma_load_sum": float(sum(mad[f] for f in CTRL_FEATURES)),
                      "gamma_max_feature": max(FEATURES, key=lambda f: mad[f]),
                      "gamma_max": float(max(mad[f] for f in FEATURES)),
                      "server_stats": class_stats(on_time, k)}
    kap = compute_kappa_act(late, classes, theta, d_pi0, weights)
    fstats = factor_stats(late, classes)

    from experiments.train import git_commit
    out = {"setting": cfg.get("setting", "base"), "date": datetime.date.today().isoformat(),
           "git_commit": git_commit(), "policy": args.policy, "seeds": args.seeds, "split": "validation",
           "sources": {k: rel_path(p) for k, p in paths.items()},
           "theta_kind": "parity", "theta": theta, "D_k_pi0": d_pi0, "static_weights": weights,
           "g_rule": "g = min(3, max(0, (load_s<j> - xbar_jk) / sd_jk)) for a message sent to server j, "
                     "xbar_jk, sd_jk over pi_0's on-time class-k validation messages sent to server j "
                     "(seeds pooled, ddof 1); local (action 0) -> 0. Factor 1 + gamma_k g",
           "z_cap": Z_CAP,
           "gamma_rule": "gamma_k = sum of mean|Delta_kf| over load_s1-load_s5 / max mean|Delta_kf| over "
                         "all 16 features (shap_selection.json)",
           "kappa": {"ours_act": kap["kappa"]}, "kappa_detail": {"ours_act": kap},
           "factor_stats_late": {"ours_act": fstats},
           "kappa_rule": "mean w_k / mean w_k (1 - q_k)(1 + gamma_k g) over pi_0's late validation "
                         "messages in (scenario, class) pairs with q_k < 1",
           "classes": classes}
    out_path = Path(args.out) if args.out else res / "shap_selection_act.json"
    out_path.write_text(json.dumps(out, indent=2))
    for k in CLASSES:
        c = classes[k]
        print(f"{k:<12s} gamma {c['gamma']:.3f} (load sum {c['gamma_load_sum']:.4f} / max "
              f"{c['gamma_max']:.4f} {c['gamma_max_feature']})")
    print("factor (1 + gamma_k g) over pi_0's late messages, mean / max (share > 1):  "
          + "   ".join(f"{k} {fstats[k]['mean']:.3f} / {fstats[k]['max']:.3f} ({fstats[k]['share_above_1']:.0%})"
                       for k in CLASSES))
    print(f"kappa ours_act {kap['kappa']:.3f}  (mean w_k {kap['mean_static']:.4f} / mean unscaled "
          f"{kap['mean_unscaled']:.5f}; mean S {kap['mean_S']:.4f}, S > 0 in {kap['share_S_positive']:.1%}; "
          f"{kap['n_late']} of {kap['n_late_all']} late messages); active pairs {kap['active_pairs']}")
    print(f"Saved {out_path}")
    return out


if __name__ == "__main__":
    main()
