"""SHAP-guided reward adjustment (ours_act), Eq. (10) of the paper.

For a late message i of class k in scenario s, sent with action a_i (on-time messages get 0):

    F = -beta * kappa * w_k * (1 - q_k) * (1 + gamma_k * g)

  w_k     = the static-penalty class weights (Informative 0.25, Alert 0.5, Urgent 1.0),
            config static_penalty.weights.
  q_k     = min(share_k / theta_k[s], 1), share_k = on-time share of the last `window` (200)
            class-k messages of scenario s (one window per scenario and class, as in ShapReward);
            theta = NG-SAC-M's overall MDR per scenario (theta_parity.json), copied into
            shap_selection_act.json.
  g       = min(3, max(0, z)), z = (load_s<j> - xbar_jk) / sd_jk for a message sent to server j
            (actions 1-5); xbar_jk and sd_jk are the mean and std of load_s<j> over NG-SAC-M's
            on-time class-k validation messages sent to server j. Local processing gives g = 0, and
            so does a (class, server) pair with sd = 0 or fewer than 2 messages.
  gamma_k = load share of class k: the sum of the late-vs-on-time SHAP gaps |Delta_kf| over
            load_s1-load_s5 divided by the largest gap over all features (shap_selection.json).
  kappa   = strength match: mean static penalty w_k per late message / mean unscaled term
            w_k (1 - q_k)(1 + gamma_k g) per late message, both at beta = 1, over NG-SAC-M's late
            validation messages in the (scenario, class) pairs below target
            (computed by experiments.act_select).
"""
import json
from collections import deque
from pathlib import Path

import numpy as np

from env.config import results_dir
from reward.shap_reward import CTRL_FEATURES, ShapReward

Z_CAP = 3.0             # 3-sigma cap on g


def server_of(feature):
    """Action index of a server-load feature: load_s<j> -> j (actions 1-5 = servers)."""
    return int(feature[len("load_s"):])


def zscore(x, stats):
    """(x - mean) / sd with stats = {"mean", "sd"}; 0 where sd is 0 or missing."""
    sd = stats.get("sd") or 0.0
    x = np.asarray(x, dtype=float)
    return (x - stats["mean"]) / sd if sd > 0 else np.zeros(x.shape)


def act_part(sel, rec):
    """gamma_k * g for one class. sel = shap_selection_act.json["classes"][k] (gamma, server_stats);
    rec maps "action" and "s_<feature>" to scalars (a step record) or arrays (a log DataFrame), so
    experiments.act_select uses the same code."""
    a = np.asarray(rec["action"])
    g = np.zeros(a.shape)
    for f in CTRL_FEATURES:
        g = np.where(a == server_of(f),
                     np.clip(zscore(rec["s_" + f], sel["server_stats"][f]), 0.0, Z_CAP), g)
    return sel["gamma"] * g


def selection_path_act(cfg):
    """<results>/shap_selection_act.json, or act_reward.selection_file (tests)."""
    p = (cfg.get("act_reward") or {}).get("selection_file")
    return Path(p) if p else results_dir(cfg) / "shap_selection_act.json"


def load_selection(cfg):
    path = selection_path_act(cfg)
    if not path.exists():
        raise SystemExit(f"no {path}; run python -m experiments.act_select first")
    return json.loads(path.read_text())


class ActReward(ShapReward):
    """ours_act. Reuses ShapReward's per-(scenario, class) windows, q_k and checkpoint state."""

    def __init__(self, beta, kappa, classes, theta, weights, window=200):
        self.beta, self.kappa, self.variant = float(beta), float(kappa), "ours_act"
        self.classes, self.theta, self.window = classes, theta, int(window)
        self.weights = dict(weights)
        self.windows = {}

    @classmethod
    def from_config(cls, cfg, beta=None):
        c = cfg.get("act_reward") or {}
        sel = load_selection(cfg)
        return cls(c.get("beta", 0.2) if beta is None else beta, sel["kappa"]["ours_act"],
                   sel["classes"], sel["theta"], sel["static_weights"], c.get("window", 200))

    def __call__(self, rec, scenario):
        k = rec["class"]
        self.windows.setdefault((scenario, k), deque(maxlen=self.window)).append(int(rec["on_time"]))
        if rec["on_time"]:
            return 0.0
        s = float(act_part(self.classes[k], rec))
        return -self.beta * self.kappa * self.weights[k] * (1.0 - self.q(scenario, k)) * (1.0 + s)

    def info(self):
        return {"variant": self.variant, "kappa": self.kappa, "window": self.window,
                "theta": "NG-SAC-M overall MDR per scenario"}
