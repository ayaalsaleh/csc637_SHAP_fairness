"""Completion-time and energy model learned from pi_0's (NG-SAC-M) validation logs (side method SGDS).

Why (ours): the shield needs L_hat(s, a) = predicted latency of every action a for the CURRENT message,
from the 16 observed features only (no access to the simulator). It is fitted by least squares on the
logged (state, action, latency) tuples of NG-SAC-M seeds 0-2, validation split (seeds 100-109), the same
data Step B used. The regressors follow the functional form of [9] Eq. 5 (latency proportional to
complexity x (1 + 0.2 n_j)) so the fit is small and interpretable:

  server j : L = b0 + b1 f_c + b2 n_j + b3 f_c n_j + b4 clip_j + b5 clip_j f_c + b6 mig
             f_c = msg_complexity feature, n_j = load_s<j> x capacity_j ([9] Table 5), clip_j = 1 when
             load_s<j> = 1 (n_j >= capacity: the observation is saturated, queueing adds an unknown delay)
  local    : L = sum_p (b_p f_c h^p + d_p h^p) / cpu, p = 0..2, + b6 mig
             (h = msg_hss, cpu = host_cpu; local latency ~ base complexity / cpu, [9] Eq. 5 local term)
  energy   : server j E = e0 + e1 n_j + e2 mig ; local E = mean logged local energy (+ mig)

Saturated (clip) states get an extra safety margin = 1 residual std of the clipped rows.
Output: shap_shield/results/latency_model.json (coefficients, R^2, on-time classification accuracy).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from env import FEATURES

IDX = {f: i for i, f in enumerate(FEATURES)}
SCENARIOS = ("Normal", "FluOutbreak", "COVIDWave", "MassCasualty")


def server_X(fc, n, clip, mig):
    return np.column_stack([np.ones_like(fc), fc, n, fc * n, clip, clip * fc, mig])


def local_X(fc, h, cpu, mig):
    cols = []
    for p in range(3):
        cols += [fc * h ** p / cpu, h ** p / cpu]
    return np.column_stack(cols + [mig])


def _lstsq(X, y):
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ b
    r2 = 1 - np.sum((y - pred) ** 2) / max(np.sum((y - y.mean()) ** 2), 1e-12)
    return b, pred, float(r2)


def load_pi0_logs(logdir, seeds=(0, 1, 2)):
    dfs = []
    for s in seeds:
        for sc in SCENARIOS:
            p = Path(logdir) / f"ngsac_m_seed{s}_{sc}_val.parquet"
            if not p.exists():
                raise SystemExit(f"missing {p} (NG-SAC-M validation logs are needed to fit the model)")
            dfs.append(pd.read_parquet(p))
    df = pd.concat(dfs, ignore_index=True)
    return df[df["delivered"]]          # latency of undelivered messages is not observed


def fit(cfg, logdir, out_path, seeds=(0, 1, 2)):
    cap = np.array(cfg["servers"]["capacity"], float)
    df = load_pi0_logs(logdir, seeds)
    fc, h = df["s_msg_complexity"].values, df["s_msg_hss"].values
    cpu = np.maximum(df["s_host_cpu"].values, 1e-3)
    mig = df["migrated"].values.astype(float)
    a, L, E = df["action"].values, df["latency"].values, df["energy"].values
    model = {"source": f"NG-SAC-M seeds {list(seeds)}, validation logs", "servers": [], "tau": cfg["shift"]["tau_max"]}
    acc_hits, acc_n = 0, 0
    tau = cfg["shift"]["tau_max"]
    for j in range(5):
        m = a == j + 1
        load = df[f"s_load_s{j + 1}"].values[m]
        n = load * cap[j]
        clip = (load >= 1 - 1e-6).astype(float)
        X = server_X(fc[m], n, clip, mig[m])
        b, pred, r2 = _lstsq(X, L[m])
        res = L[m] - pred
        clip_sd = float(res[clip == 1].std()) if (clip == 1).sum() > 5 else 0.1
        be, _, r2e = _lstsq(np.column_stack([np.ones(m.sum()), n, mig[m]]), E[m])
        acc_hits += int(((pred < tau) == (L[m] < tau)).sum()); acc_n += int(m.sum())
        model["servers"].append({"server": j + 1, "n": int(m.sum()), "coef": b.tolist(), "r2": r2,
                                 "clip_margin": clip_sd, "clip_share": float(clip.mean()),
                                 "energy_coef": be.tolist(), "energy_r2": r2e})
    m = a == 0
    X = local_X(fc[m], h[m], cpu[m], mig[m])
    b, pred, r2 = _lstsq(X, L[m])
    acc_hits += int(((pred < tau) == (L[m] < tau)).sum()); acc_n += int(m.sum())
    model["local"] = {"n": int(m.sum()), "coef": b.tolist(), "r2": r2,
                      "resid_sd": float((L[m] - pred).std()),
                      "energy": float(E[m & (mig == 0)].mean()) if (m & (mig == 0)).any() else 5.0,
                      "energy_mig": float(cfg["migration"]["e_mig"])}
    model["ontime_accuracy"] = acc_hits / max(acc_n, 1)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(model, indent=2))
    return model


def refs(logdir, out_path, seeds=(0, 1, 2)):
    """E_ref, L_ref per scenario for the hard budgets (shield step 4): NG-SAC-M validation logs, mean over
    seeds of each seed's mean energy per message / mean latency of delivered messages (the E_ref rule of
    shap_selection_act.json, D16; L_ref the same rule for latency)."""
    out = {"source": f"NG-SAC-M seeds {list(seeds)}, validation logs", "E_ref": {}, "L_ref": {}}
    for sc in SCENARIOS:
        e, l = [], []
        for s in seeds:
            df = pd.read_parquet(Path(logdir) / f"ngsac_m_seed{s}_{sc}_val.parquet",
                                 columns=["energy", "latency", "delivered"])
            e.append(df["energy"].mean())
            l.append(df.loc[df["delivered"], "latency"].mean())
        out["E_ref"][sc], out["L_ref"][sc] = float(np.mean(e)), float(np.mean(l))
    Path(out_path).write_text(json.dumps(out, indent=2))
    return out


def true_latency(df, cfg):
    """Counterfactual check (ours): the env's latency of ALL 6 actions for logged messages, from the logged
    state with the env's own formulas (env/servers.py latency, env/hospital_env.py local term), plus the
    logged migration delay (logged latency - formula latency of the logged action). [n_msgs, 6]."""
    lam = np.array(cfg["servers"]["latency_factor"], float)
    cap = np.array(cfg["servers"]["capacity"], float)
    k, l_off, l_loc = cfg["servers"]["congestion"], cfg["latency"]["l_off"], cfg["latency"]["l_loc"]
    n = np.stack(df["server_load"].values).astype(float)                       # n_j before the step
    c = df["complexity"].values[:, None]
    srv = l_off * c * lam * (1 + k * n) + np.where(n >= cap, (n - cap + 1) * l_off * lam, 0.0)
    cpu = df["s_host_cpu"].values * 2.5                                         # host_cpu = cpu / 2.5
    loc = l_loc * df["complexity_local"].values / np.maximum(cpu, 1e-9)
    lat = np.column_stack([loc, srv])
    a = df["action"].values
    delay = df["latency"].values - lat[np.arange(len(df)), a]
    delay = np.where(df["migrated"].values & np.isfinite(delay), delay, 0.0)
    return lat + delay[:, None]


def check(cm, df, cfg, margin=0.02):
    """Out-of-sample accuracy of the completion-time model on ALL 6 actions (not only the logged one):
    on-time vs late agreement, and the share of predicted-ok actions that are really late (unsafe)."""
    df = df[df["delivered"]]
    obs = df[[f"s_{f}" for f in FEATURES]].values
    true = true_latency(df, cfg)
    p = [cm.predict(o, m) for o, m in zip(obs, df["migrated"].values)]
    pred, extra = np.array([x[0] for x in p]), np.array([x[2] for x in p])
    tau = cfg["shift"]["tau_max"]
    ok_t, ok_p = true < tau, pred + margin + extra < tau
    return {"messages": int(len(df)), "accuracy_all_actions": float((ok_t == ok_p).mean()),
            "accuracy_logged_action": float((ok_t == ok_p)[np.arange(len(df)), df["action"].values].mean()),
            "unsafe_share_of_predicted_ok": float((ok_p & ~ok_t).sum() / max(ok_p.sum(), 1)),
            "missed_share_of_true_ok": float((ok_t & ~ok_p).sum() / max(ok_t.sum(), 1)),
            "mae_s": float(np.abs(pred - true).mean())}


class CompletionModel:
    """Predicts latency and energy of all 6 actions from one observation (16 features)."""

    def __init__(self, model, cfg):
        self.m = model
        self.cap = np.array(cfg["servers"]["capacity"], float)
        self.coef = np.array([s["coef"] for s in model["servers"]])
        self.ecoef = np.array([s["energy_coef"] for s in model["servers"]])
        self.clip_margin = np.array([s["clip_margin"] for s in model["servers"]])
        self.lcoef = np.array(model["local"]["coef"])

    def loads(self, obs):
        load = np.asarray(obs[IDX["load_s1"]:IDX["load_s5"] + 1], float)
        return load * self.cap, (load >= 1 - 1e-6).astype(float)

    def predict(self, obs, migrated):
        """(latency[6], energy[6], extra_margin[6]); action 0 = local, 1-5 = servers."""
        fc, h = float(obs[IDX["msg_complexity"]]), float(obs[IDX["msg_hss"]])
        cpu = max(float(obs[IDX["host_cpu"]]), 1e-3)
        mig = float(migrated)
        n, clip = self.loads(obs)
        Xs = server_X(np.full(5, fc), n, clip, np.full(5, mig))
        Ls = np.sum(Xs * self.coef, axis=1)
        Es = self.ecoef[:, 0] + self.ecoef[:, 1] * n + self.ecoef[:, 2] * mig
        Ll = float((local_X(np.array([fc]), np.array([h]), np.array([cpu]), np.array([mig])) @ self.lcoef)[0])
        El = self.m["local"]["energy"] + self.m["local"]["energy_mig"] * mig
        lat = np.concatenate([[Ll], Ls])
        en = np.concatenate([[El], Es])
        extra = np.concatenate([[self.m["local"]["resid_sd"]], clip * self.clip_margin])
        return lat, en, extra
