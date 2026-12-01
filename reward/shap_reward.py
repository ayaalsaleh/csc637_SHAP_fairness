"""First SHAP-guided reward term (feature-deviation form) and its server-load variant.

These are the two reward terms tried before the final SHAP-guided reward (reward/act_reward.py).
For a late message i of class k in scenario s:

    F = -beta * kappa * (1 - q_k) * sum over f in F*_k of omega_kf |x_if - xbar_kf|

  q_k     = min(share_k / theta_k[s], 1), share_k = on-time share of the last `window` (200)
            class-k messages of scenario s seen in training (one window per scenario and class).
  F*_k    = the features selected from the SHAP analysis (experiments/shap_select.py), with weights
            omega_kf and their mean value xbar_kf over on-time class-k messages.
  kappa   = strength match: mean static penalty per late message / mean unscaled term per late
            message, both at beta = 1, over the late validation messages of NG-SAC-M in the
            (scenario, class) pairs below target.
On-time messages get 0. x_if are the env's state features (rec["s_<feature>"]), in [0, 1].

ours      F*_k chosen among all state features (shap_selection.json).
ours_ctrl F*_k chosen only among the server loads load_s1-load_s5, the part of the state the
          offloading action can change (shap_selection_ctrl.json).
"""
import json
from collections import deque
from pathlib import Path

import numpy as np

from env.config import results_dir

VARIANTS = ("ours", "ours_ctrl")
CTRL_FEATURES = ["load_s1", "load_s2", "load_s3", "load_s4", "load_s5"]


def feature_part(sel, rec):
    """sum over f in F*_k of omega_kf |x_f - xbar_kf| for one class. sel = the class entry of the
    selection file; rec maps "s_<feature>" to a value (step record) or an array (log DataFrame)."""
    xbar = sel["xbar"]
    return sum(sel["omega"][f] * np.abs(rec["s_" + f] - xbar[f]) for f in sel["features"])


def selection_path(cfg, variant="ours"):
    """shap_selection.json (ours) or shap_selection_ctrl.json (ours_ctrl) of the config's results
    folder, or shap_reward.selection_file / selection_file_ctrl (tests)."""
    ctrl = variant == "ours_ctrl"
    p = (cfg.get("shap_reward") or {}).get("selection_file_ctrl" if ctrl else "selection_file")
    name = "shap_selection_ctrl.json" if ctrl else "shap_selection.json"
    return Path(p) if p else results_dir(cfg) / name


class ShapReward:
    def __init__(self, beta, kappa, classes, theta, window=200, variant="ours"):
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant!r}; use one of {VARIANTS}")
        self.beta, self.kappa, self.variant = float(beta), float(kappa), variant
        self.classes, self.theta, self.window = classes, theta, int(window)
        self.windows = {}                      # (scenario, class) -> deque of 0/1 on-time flags

    @classmethod
    def from_config(cls, cfg, beta=None, variant="ours"):
        """beta from --beta, else config shap_reward.beta; selection and kappa from the SHAP analysis."""
        c = cfg.get("shap_reward") or {}
        path = selection_path(cfg, variant)
        if not path.exists():
            extra = " --candidates ctrl" if variant == "ours_ctrl" else ""
            raise SystemExit(f"no {path}; run python -m experiments.shap_select{extra} first")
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
        g = float(feature_part(self.classes[k], rec))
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
