"""SHAP-guided fairness term F_SHAP and ablations V1-V3 (plan section 12-13, Step C; D12).

For a LATE message i of class k (not delivered within tau_max) in scenario s:

    F = -beta * kappa_v * (1 - q_k) * g_v(x_i)

  q_k   = min(share_k / theta_k[s], 1), share_k = on-time share of the last `window` (200)
          class-k messages seen in training (plan section 3 / README "Method details");
          theta = the frozen D11 targets (copied into shap_selection.json by Step B).
          Ours: one window per (scenario, class), because theta_k is per scenario and the
          scenario changes every episode (D3); the window includes the current message.
  g_v   = the feature part (the ONLY thing that differs between the variants):
          ours  sum over f in F*_k of omega_kf |x_if - xbar_kf|      (Step B selection)
          v1    1                                  (constant feature factor: adaptive penalty alone)
          v2    |x_if - xbar_kf| for one random feature f per class (fixed seed, drawn in Step B)
          v3    (1/16) sum over all 16 features of |x_if - xbar_kf|   (all features, equal weights)
  kappa_v = D12 strength match, fixed once in Step B from pi_0's validation logs:
          mean static penalty per late message / mean unscaled term of variant v per late
          message, both at beta = 1, over the same late messages: those of (scenario, class)
          pairs where the term is active (q_k < 1 under the frozen theta; D12, revised Nov 13).
          So every variant has the static penalty's mean strength per late message where it
          acts on pi_0, and the same beta grid is used for all (D12).
On-time messages get 0. x_if are the env's state features (rec["s_<feature>"]), in [0, 1].

ours_ctrl (D13, revision after the Nov 14 validation screen; ours): the same term and feature part
as ours, but F*_k is chosen only among the server-load features load_s1-load_s5 (CTRL_FEATURES),
the part of the state the offloading action can change; features outside the agent's choice
(battery, network) cannot steer it. Selection and its own kappa (D12 rule) are in
shap_selection_ctrl.json (experiments.shap_select --candidates ctrl).
"""
import json
from collections import deque
from pathlib import Path

import numpy as np

from env import FEATURES
from env.config import results_dir

VARIANTS = ("ours", "v1", "v2", "v3")                 # computed together from shap_selection.json
CTRL_VARIANTS = ("ours_ctrl",)                       # D13: from shap_selection_ctrl.json
ALL_VARIANTS = VARIANTS + CTRL_VARIANTS
CTRL_FEATURES = ["load_s1", "load_s2", "load_s3", "load_s4", "load_s5"]   # D13 candidate pool


def feature_part(variant, sel, rec):
    """g_v for one class. sel = shap_selection.json["classes"][k]; rec maps "s_<feature>" to a
    value (a step record) or to an array (a log DataFrame), so Step B can use the same code."""
    xbar = sel["xbar"]
    if variant in ("ours", "ours_ctrl"):              # ours_ctrl: same formula, ctrl selection (D13)
        return sum(sel["omega"][f] * np.abs(rec["s_" + f] - xbar[f]) for f in sel["features"])
    if variant == "v1":
        return 1.0
    if variant == "v2":
        f = sel["v2_feature"]
        return np.abs(rec["s_" + f] - xbar[f])
    if variant == "v3":
        return sum(np.abs(rec["s_" + f] - xbar[f]) for f in FEATURES) / len(FEATURES)
    raise ValueError(f"unknown variant {variant!r}; use one of {ALL_VARIANTS}")


def selection_path(cfg, variant="ours"):
    """shap_selection.json of the config's setting (shap_selection_ctrl.json for ours_ctrl, D13),
    or shap_reward.selection_file / selection_file_ctrl (tests)."""
    ctrl = variant in CTRL_VARIANTS
    p = (cfg.get("shap_reward") or {}).get("selection_file_ctrl" if ctrl else "selection_file")
    name = "shap_selection_ctrl.json" if ctrl else "shap_selection.json"
    return Path(p) if p else results_dir(cfg) / name


class ShapReward:
    def __init__(self, beta, kappa, classes, theta, window=200, variant="ours"):
        if variant not in ALL_VARIANTS:
            raise ValueError(f"unknown variant {variant!r}; use one of {ALL_VARIANTS}")
        self.beta, self.kappa, self.variant = float(beta), float(kappa), variant
        self.classes, self.theta, self.window = classes, theta, int(window)
        self.windows = {}                      # (scenario, class) -> deque of 0/1 on-time flags

    @classmethod
    def from_config(cls, cfg, beta=None, variant="ours"):
        """beta from --beta, else config shap_reward.beta; selection and kappa from Step B."""
        c = cfg.get("shap_reward") or {}
        path = selection_path(cfg, variant)
        if not path.exists():
            extra = " --candidates ctrl" if variant in CTRL_VARIANTS else ""
            raise SystemExit(f"no {path}; run experiments.shap_select{extra} first (Step B)")
        sel = json.loads(path.read_text())
        return cls(c.get("beta", 0.1) if beta is None else beta, sel["kappa"][variant],
                   sel["classes"], sel["theta"], c.get("window", 200), variant)

    def q(self, scenario, k):
        """q_k from the running window of (scenario, class k)."""
        w = self.windows.get((scenario, k))
        share = float(np.mean(w)) if w else 1.0
        th = self.theta[scenario][k]
        return min(share / th, 1.0) if th > 0 else 1.0

    def __call__(self, rec, scenario):
        k = rec["class"]
        self.windows.setdefault((scenario, k), deque(maxlen=self.window)).append(int(rec["on_time"]))
        if rec["on_time"]:
            return 0.0
        g = float(feature_part(self.variant, self.classes[k], rec))
        return -self.beta * self.kappa * (1.0 - self.q(scenario, k)) * g

    # running windows go into the checkpoint (meta.json), so --resume continues them
    def state_dict(self):
        return {"windows": {f"{s}|{k}": list(w) for (s, k), w in self.windows.items()}}

    def load_state_dict(self, d):
        self.windows = {}
        for key, vals in d.get("windows", {}).items():
            s, k = key.split("|")
            self.windows[(s, k)] = deque(vals, maxlen=self.window)

    def info(self):
        return {"variant": self.variant, "kappa": self.kappa, "window": self.window}


def factory(variant):
    return lambda cfg, beta=None: ShapReward.from_config(cfg, beta, variant)

