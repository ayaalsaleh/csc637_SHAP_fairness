"""Fairness and QoE metrics, computed from the per-message logs only.

D_k   : on-time delivery rate of class k           (paper Eq. 5)
q_k   : min(D_k / theta_k, 1)                      (paper Eq. 6)
CTFI  : Jain(q) * min_k q_k                        (paper Eq. 7)
Also: overall MDR, Urgent MDR (as in [9] Table 13), mean latency of
delivered messages, mean energy, offload share, priority inversions,
and Jain's index of server load (NG-SAC-M's own fairness, [9] Eq. 15).
"""
import numpy as np
import pandas as pd

CLASSES = ("Informative", "Alert", "Urgent")


def jain(x):
    x = np.asarray(x, float)
    if x.size == 0 or np.all(x == 0):
        return 0.0
    return float(x.sum() ** 2 / (x.size * np.sum(x ** 2)))


def on_time_rates(df):
    """D_k for each class (share of class-k messages delivered within tau_max)."""
    return {k: float(df.loc[df["class"] == k, "on_time"].mean()) if (df["class"] == k).any()
            else float("nan") for k in CLASSES}


def ctfi(d, theta):
    """Returns (CTFI, q dict). d and theta are dicts keyed by class."""
    q = {k: min(d[k] / theta[k], 1.0) if theta[k] > 0 else 1.0 for k in CLASSES}
    qs = np.array([q[k] for k in CLASSES])
    return jain(qs) * float(qs.min()), q


def inversions(d):
    """Priority inversions: D_U < D_A and/or D_A < D_I (count 0-2)."""
    return int(d["Urgent"] < d["Alert"]) + int(d["Alert"] < d["Informative"])


def server_load_jain(df, S=5):
    counts = np.bincount(df.loc[df["action"] > 0, "action"] - 1, minlength=S)
    return jain(counts)


def run_summary(df, theta=None):
    """One row of metrics for one run (one shift)."""
    d = on_time_rates(df)
    out = {
        "MDR": float(df["on_time"].mean()),
        "MDR_urg": d["Urgent"],
        "D_I": d["Informative"], "D_A": d["Alert"], "D_U": d["Urgent"],
        "latency": float(df.loc[df["delivered"], "latency"].mean()),
        "energy": float(df["energy"].mean()),
        "offload_pct": float((df["action"] > 0).mean() * 100),
        "dropped_pct": float((~df["delivered"]).mean() * 100),
        "inversions": inversions(d),
        "server_jain": server_load_jain(df),
        "share_U": float((df["class"] == "Urgent").mean()),
        "share_A": float((df["class"] == "Alert").mean()),
    }
    if theta is not None:
        out["CTFI"], q = ctfi(d, theta)
        out.update({f"q_{k[0]}": v for k, v in q.items()})
    return out


def summarize(logs, theta=None):
    """Per-run metrics for a log DataFrame holding many runs."""
    keys = [c for c in ("method", "seed", "scenario", "run") if c in logs.columns]
    rows = []
    for key, g in logs.groupby(keys):
        row = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
        th = theta.get(row.get("scenario")) if isinstance(theta, dict) and row.get(
            "scenario") in (theta or {}) else theta
        row.update(run_summary(g, th))
        rows.append(row)
    return pd.DataFrame(rows)
