"""D15/D16 set-up: selection file and kappa for ours_act, ours_act_lag, v1_act, v2_act.

Revision after the Step 4 results (Aya, Nov 16); final comparison on the test2 split. No SHAP
run and no training: everything comes from files that already exist.
  gamma_k                   shap_selection.json (Step B mean|Delta|): sum over load_s1-s5 /
                            max over all 16 features (revised Nov 16)
  xbar_jk, sd_jk            load_s<j> over pi_0's on-time class-k messages SENT TO server j
  xbar_kf, sd_kf (v2_act)   feature f over pi_0's on-time class-k messages
                            (validation, seeds 0-2 pooled, std with ddof 1)
  theta (q_k switch)        theta_parity.json (D14 parity targets)
  pi_0 D_k (active pairs)   theta.json "D_k" of ngsac_m (validation, mean of the 3 seed means)
  late messages, E_ref      pi_0's validation logs (ngsac_m_seed0-2, seeds 100-109)
v2_act's random non-server feature per class is drawn here (act_reward.v2_seed, default 0).

kappa (D12 rule with the parity targets): over pi_0's late validation messages in the
(scenario, class) pairs with q_k = min(D_k(pi_0) / theta_k^parity, 1) < 1,
    kappa_v = mean w_k / mean w_k (1 - q_k) (1 + S_v(x, a))       (beta = 1, same messages)
for v in ours_act, v1_act, v2_act; ours_act_lag uses the ours_act kappa (same term).
Also reported: mean and max of the factor (1 + S_v) over all of pi_0's late messages per class.
E_ref[s] (D16) = NG-SAC-M mean energy per message in s: per run, mean over runs per seed, then
mean over the seeds (as select_beta's reference).

Run (seconds):  python -m experiments.act_select --config configs/sev.yaml
Saves <results>/shap_selection_act.json and prints kappa.
"""
import argparse
import datetime
import json
from pathlib import Path

import numpy as np
import pandas as pd

from env import load_config
from env.config import CLASSES, results_dir
from experiments.runner import SCENARIOS
from experiments.shap_select import pi0_D, policy_logs
from fairness.metrics import summarize
from env import FEATURES
from reward.act_reward import KAPPA_VARIANTS, V2_ACT_POOL, Z_CAP, act_part, draw_v2_act, server_of
from reward.shap_reward import CTRL_FEATURES


def compute_kappa_act(late, classes, theta, d_pi0, weights, variants=KAPPA_VARIANTS):
    """D15 kappa (module doc). late: pi_0's late messages (class, scenario, action, s_<features>).
    Returns {variant: detail dict}."""
    q_pair = {(s, k): (min(d_pi0[s][k] / theta[s][k], 1.0) if theta[s][k] > 0 else 1.0)
              for s in theta for k in CLASSES}
    q_all = np.array([q_pair[(s, k)] for s, k in zip(late["scenario"], late["class"])])
    active = q_all < 1.0
    late, q = late[active], q_all[active]
    if not len(late):
        raise SystemExit("D15: no late message of pi_0 in a (scenario, class) pair below the parity target")
    pairs = sorted({f"{s}|{k}" for s, k in zip(late["scenario"], late["class"])})
    w = late["class"].map(weights).values.astype(float)
    out = {}
    for v in variants:
        s = np.zeros(len(late))
        for k in CLASSES:
            m = (late["class"] == k).values
            if m.any():
                s[m] = np.broadcast_to(act_part(v, classes[k], late[m]), (m.sum(),))
        unscaled = w * (1.0 - q) * (1.0 + s)
        out[v] = {"kappa": float(w.mean() / unscaled.mean()), "mean_static": float(w.mean()),
                  "mean_unscaled": float(unscaled.mean()), "mean_S": float(s.mean()),
                  "share_S_positive": float((s > 0).mean()), "n_late": int(len(late)),
                  "n_late_all": int(len(q_all)), "active_pairs": pairs}
    return out


def gamma_of(mean_abs_delta):
    """gamma_k (revised D15): sum of mean|Delta| over the 5 server loads / max over all 16 features."""
    load = sum(mean_abs_delta[f] for f in CTRL_FEATURES)
    top = max(mean_abs_delta[f] for f in FEATURES)
    return float(load / top) if top > 0 else 0.0


def stats_of(x):
    """{"mean", "sd", "n"} of a 1-D sample; sd = 0 when n < 2 (then g = 0, ours)."""
    x = np.asarray(x, dtype=float)
    sd = float(x.std(ddof=1)) if len(x) >= 2 else 0.0
    return {"mean": float(x.mean()) if len(x) else 0.0, "sd": sd if np.isfinite(sd) else 0.0, "n": int(len(x))}


def class_stats(on_time, k, v2_feature):
    """Per class k: per-server stats over on-time class-k messages sent to that server, and
    v2_act's feature stats over all on-time class-k messages (revised D15)."""
    g = on_time[on_time["class"] == k]
    servers = {f: stats_of(g.loc[g["action"] == server_of(f), "s_" + f]) for f in CTRL_FEATURES}
    return servers, stats_of(g["s_" + v2_feature])


def factor_stats(late, classes, variants=("ours_act", "v1_act", "v2_act")):
    """Mean and max of (1 + S_v) over ALL late pi_0 messages per class (for the report)."""
    out = {}
    for v in variants:
        out[v] = {}
        for k in CLASSES:
            g = late[late["class"] == k]
            f = 1.0 + np.broadcast_to(act_part(v, classes[k], g), (len(g),))
            out[v][k] = {"mean": float(f.mean()), "max": float(f.max()),
                         "share_above_1": float((f > 1).mean()), "n_late": int(len(g))}
    return out


def energy_ref(dfs):
    """E_ref per scenario (D16): per-run mean energy, mean over runs per seed, mean over seeds."""
    per_seed = [summarize(df).groupby("scenario")["energy"].mean() for df in dfs]
    return {sc: float(np.mean([p[sc] for p in per_seed])) for sc in SCENARIOS}


def main(argv=None, cfg=None, logdir=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="e.g. configs/sev.yaml (main setting)")
    ap.add_argument("--policy", default="ngsac_m")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--shap", default=None, help="default <results>/shap_selection.json (Step B, gamma_k)")
    ap.add_argument("--parity", default=None, help="default <results>/theta_parity.json (D14)")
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
    v2_seed = (cfg.get("act_reward") or {}).get("v2_seed", 0)
    v2 = draw_v2_act(v2_seed)
    dfs = [policy_logs(logdir, f"{args.policy}_seed{s}") for s in args.seeds]
    pooled = pd.concat(dfs, ignore_index=True)
    on_time, late = pooled[~pooled["late"]], pooled[pooled["late"]]
    classes = {}
    for k in CLASSES:
        servers, v2_stats = class_stats(on_time, k, v2[k])
        mad = shap_sel["classes"][k]["mean_abs_delta"]
        classes[k] = {"gamma": gamma_of(mad), "gamma_load_sum": float(sum(mad[f] for f in CTRL_FEATURES)),
                      "gamma_max_feature": max(FEATURES, key=lambda f: mad[f]),
                      "gamma_max": float(max(mad[f] for f in FEATURES)),
                      "server_stats": servers, "v2_act_feature": v2[k], "v2_act_stats": v2_stats}
    kap = compute_kappa_act(late, classes, theta, d_pi0, weights)
    fstats = factor_stats(late, classes)
    e_ref = energy_ref(dfs)

    from experiments.train import git_commit
    out = {"decision": "D15 (ours_act, v1_act, v2_act), D16 (ours_act_lag)",
           "note": "revision after the Step 4 results; final comparison on the test2 split",
           "setting": cfg.get("setting", "base"), "date": datetime.date.today().isoformat(),
           "git_commit": git_commit(), "policy": args.policy, "seeds": args.seeds, "split": "validation",
           "sources": {k: str(p) for k, p in paths.items()},
           "theta_kind": "parity (D14)", "theta": theta, "D_k_pi0": d_pi0, "static_weights": weights,
           "revision": "Nov 16 (Aya, before training): z-scored action-aware g over all 5 servers, "
                       "factor 1 + gamma_k g with gamma_k from Step B's SHAP |Delta|",
           "g_rule": "ours_act: g = max(0, (load_s<j> - xbar_jk) / sd_jk) for a message sent to server j, "
                     "xbar_jk, sd_jk over pi_0's on-time class-k validation messages sent to server j "
                     "(seeds pooled, ddof 1); local (action 0) -> 0; 3-sigma outlier cap g <= 3. Factor 1 + gamma_k g",
           "z_cap": Z_CAP,
           "gamma_rule": "gamma_k = sum of mean|Delta_kf| over load_s1-load_s5 / max mean|Delta_kf| over "
                         "all 16 features (shap_selection.json)",
           "v2_act_rule": "factor 1 + gamma_k min(3, |x_f - xbar_kf| / sd_kf), f = random non-server feature, "
                          "xbar_kf, sd_kf over pi_0's on-time class-k validation messages",
           "v2_act_seed": v2_seed, "v2_act_pool": V2_ACT_POOL,
           "kappa": {**{v: kap[v]["kappa"] for v in KAPPA_VARIANTS}, "ours_act_lag": kap["ours_act"]["kappa"]},
           "kappa_detail": kap, "factor_stats_late": fstats,
           "kappa_rule": "D12 with the parity targets: mean w_k / mean w_k (1 - q_k)(1 + S_v) over "
                         "pi_0's late validation messages in pairs with q_k < 1 (D15)",
           "E_ref": e_ref, "E_ref_rule": "NG-SAC-M mean energy per message per scenario, "
                                         "validation, mean of the seed means (D16)",
           "classes": classes}
    out_path = Path(args.out) if args.out else res / "shap_selection_act.json"
    out_path.write_text(json.dumps(out, indent=2))
    for k in CLASSES:
        c = classes[k]
        print(f"{k:<12s} gamma {c['gamma']:.3f} (load sum {c['gamma_load_sum']:.4f} / max "
              f"{c['gamma_max']:.4f} {c['gamma_max_feature']})   v2_act feature: {c['v2_act_feature']}")
    print("factor (1 + S) over pi_0's late messages, mean / max (share > 1):")
    for v in ("ours_act", "v2_act"):
        print(f"  {v:<8s} " + "   ".join(f"{k} {fstats[v][k]['mean']:.3f} / {fstats[v][k]['max']:.3f} "
                                       f"({fstats[v][k]['share_above_1']:.0%})" for k in CLASSES))
    for v in KAPPA_VARIANTS:
        d = kap[v]
        print(f"kappa {v:<8s} {d['kappa']:.3f}  (mean w_k {d['mean_static']:.4f} / mean unscaled "
              f"{d['mean_unscaled']:.5f}; mean S {d['mean_S']:.4f}, S > 0 in {d['share_S_positive']:.1%}; "
              f"{d['n_late']} of {d['n_late_all']} late messages)")
    print(f"kappa ours_act_lag = kappa ours_act; active pairs {kap['ours_act']['active_pairs']}")
    print("E_ref: " + ", ".join(f"{sc} {e:.4f}" for sc, e in e_ref.items()))
    print(f"Saved {out_path}")
    return out


if __name__ == "__main__":
    main()
