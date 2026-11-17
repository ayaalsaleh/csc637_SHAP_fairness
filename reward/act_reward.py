"""Action-aware SHAP correction ours_act (D15), its Lagrangian form ours_act_lag (D16) and the
ablations v1_act, v2_act (D15). Revision after the Step 4 results (Aya, Nov 16); final
comparison on the test2 split (eval seeds 200-229).

For a LATE message i of class k in scenario s (on-time messages get 0):

    F = -beta * kappa_v * w_k * (1 - q_k) * (1 + S_v(x_i, a_i))

  w_k   = the fixed D4 class weights (Informative 0.25, Alert 0.5, Urgent 1.0), config
          static_penalty.weights.
  q_k   = min(share_k / theta_k^parity[s], 1), share_k = on-time share of the last `window` (200)
          class-k messages of scenario s (one window per (scenario, class), as in ShapReward);
          theta^parity = results/sev/theta_parity.json (D14), copied into shap_selection_act.json.
  S_v   = the feature part (the only thing that differs between ours_act, v1_act and v2_act);
          revised Nov 16 (Aya, before any training) so that the SHAP part is substantive and
          covers all 5 servers:
          ours_act  gamma_k * g, ACTION-AWARE: for a message sent to server j (action j = 1-5),
                    g = max(0, (load_s<j> - xbar_jk) / sd_jk), xbar_jk and sd_jk = mean and std of
                    load_s<j> over pi_0's on-time class-k validation messages that were SENT TO
                    server j (3 seeds pooled); local processing (action 0) gives g = 0.
          gamma_k   SHAP weight of the server loads for class k = (sum of mean|Delta_kf| over
                    load_s1-load_s5) / (max mean|Delta_kf| over all 16 features), from Step B's
                    shap_selection.json; so SHAP decides how strongly load counts per class.
          v1_act    0 (factor 1: class weight and parity switch alone; isolates the SHAP term)
          v2_act    gamma_k * |x_f - xbar_kf| / sd_kf for ONE random non-server feature f per class
                    (not load_s*, not msg_class; fixed seed act_reward.v2_seed, recorded), xbar_kf
                    and sd_kf over pi_0's on-time class-k validation messages; same gamma_k. Tests
                    whether SHAP's feature selection matters (absolute z: a random feature has no
                    known "bad" direction; ours).
          3-sigma outlier cap (D15, Aya Nov 16): g = min(3, max(0, z)) for ours_act / ours_act_lag,
          min(3, |z|) for v2_act (Z_CAP), so a few messages on rarely used servers with a small
          sd cannot get a very large penalty.
          v2_act's draw is kept as drawn (fixed seed; redrawing would be selection). Note:
          v2_act's Urgent feature (msg_complexity) is linked to lateness but not actionable.
          A (class, server) or feature with sd = 0 or fewer than 2 messages gives g = 0 (ours).
  kappa_v = D12 rule with the parity targets: mean static penalty w_k per late message / mean
          unscaled term w_k (1 - q_k)(1 + S_v) per late message, both at beta = 1, over pi_0's
          late validation messages in the (scenario, class) pairs below the parity target
          (q_k < 1, q_k from pi_0's mean validation D_k). Computed by experiments.act_select.

ours_act_lag (D16): the ours_act term with the strength adapted per scenario after each episode
(Lagrangian / constrained RL):
    beta_s <- clip(beta_s + eta (theta_U - D_U_window) - eta max(0, E_ep / E_ref - 1.10), 0, 2)
theta_U = parity target of Urgent in s, D_U_window = on-time share of the last 200 Urgent
messages of s (the q_k window), E_ep = mean energy per message of the episode, E_ref = NG-SAC-M
mean energy per message in s (validation, mean of the 3 seed means; shap_selection_act.json).
beta_s starts at 0.2 (--beta). It uses the ours_act kappa (same term).

ours_act_q (D18, Aya, Nov 16): exactly the ours_act term and kappa; only the agent's observation
differs (16 + q_I, q_A, q_U; agents/q_obs.py).

ours_act_q_con (D19, Aya, Nov 17): ours_act_q (same 19 inputs, same action-aware term, class weights,
parity switch and kappa, fixed beta) plus a class-weighted energy cost on EVERY message (on time
or late; revised Nov 17 before any D19 training):
    r_extra_E = -lambda_s * c_k * (e_msg / E_ref_s),   c_k = 1.25 - w_k
c_k with the D4 weights w_k: Informative 1.0, Alert 0.75, Urgent 0.25 (CON_C0 = 1.25). Reason (gap
diagnostic, Aya, Nov 17): within-budget routing saves energy on Informative / Alert and spends it on
Urgent; a uniform energy cost would also suppress Urgent.
E_ref_s = NG-SAC-M mean energy per message in s (validation, mean of the 3 seed means; E_ref in
shap_selection_act.json, as D16). lambda_s is a per-scenario Lagrange multiplier updated after each
episode of s by dual ascent (constrained RL):
    lambda_s <- clip(lambda_s + eta (E_ep_s / E_ref_s - 1.10), 0, 5),   lambda_s starts at 0
so it rises while the episode's energy is above the +10 % budget and falls back to 0 when under it.
The update uses the total (unweighted) energy per message; only the per-message cost is weighted.
Motivation (D19): the diagnostic bounds (experiments/bounds.py) show within-budget optimal routing
reaching 74-91 % Urgent by spending energy on Urgent and saving it on the other classes; the cost
lets the agent trade energy between classes instead of only being penalised for lateness.
"""
import json
from collections import deque
from pathlib import Path

import numpy as np

from env import FEATURES
from env.config import CLASSES, results_dir
from reward.shap_reward import CTRL_FEATURES, ShapReward

# D18 ours_act_q: the ours_act term and kappa; the agent also observes q_I, q_A, q_U (agents/q_obs.py)
# D19 ours_act_q_con: ours_act_q + energy cost with a per-scenario dual-ascent lambda_s
ACT_VARIANTS = ("ours_act", "ours_act_lag", "v1_act", "v2_act", "ours_act_q", "ours_act_q_con")
SAME_AS_OURS_ACT = ("ours_act_lag", "ours_act_q", "ours_act_q_con")   # same S_v and kappa as ours_act (D16, D18, D19)
KAPPA_VARIANTS = ("ours_act", "v1_act", "v2_act")        # ours_act_lag reuses the ours_act kappa
CONSTANT_IN_CLASS = ["msg_class"]
Z_CAP = 3.0             # D15 (Aya, Nov 16): 3-sigma outlier cap on g (ours_act) and |z| (v2_act)
# D15: v2_act draws from the features that are neither a server load nor msg_class (10 features)
V2_ACT_POOL = [f for f in FEATURES if f not in CTRL_FEATURES and f not in CONSTANT_IN_CLASS]


def kappa_variant(variant):
    """The variant whose kappa a method uses (ours_act_lag, ours_act_q, ours_act_q_con -> ours_act;
    D16, D18, D19)."""
    return "ours_act" if variant in SAME_AS_OURS_ACT else variant


def draw_v2_act(seed):
    """v2_act's one random non-server feature per class (D15; fixed seed, recorded)."""
    rng = np.random.default_rng(seed)
    return {k: str(rng.choice(V2_ACT_POOL)) for k in CLASSES}


def server_of(feature):
    """Action index of a server-load feature: load_s<j> -> j (actions 1-5 = servers, env)."""
    return int(feature[len("load_s"):])


def zscore(x, stats):
    """(x - mean) / sd with stats = {"mean", "sd"}; 0 where sd is 0 or missing (ours)."""
    sd = stats.get("sd") or 0.0
    x = np.asarray(x, dtype=float)
    return (x - stats["mean"]) / sd if sd > 0 else np.zeros(x.shape)


def act_part(variant, sel, rec):
    """S_v for one class (module doc). sel = shap_selection_act.json["classes"][k] (gamma,
    server_stats, v2_act_feature, v2_act_stats); rec maps "action" and "s_<feature>" to scalars
    (a step record) or arrays (a log DataFrame), so experiments.act_select uses the same code."""
    if variant in ("ours_act",) + SAME_AS_OURS_ACT:
        a = np.asarray(rec["action"])
        g = np.zeros(a.shape)
        for f in CTRL_FEATURES:                              # all 5 servers
            g = np.where(a == server_of(f),
                         np.clip(zscore(rec["s_" + f], sel["server_stats"][f]), 0.0, Z_CAP), g)
        return sel["gamma"] * g
    if variant == "v1_act":
        return 0.0
    if variant == "v2_act":
        f = sel["v2_act_feature"]
        return sel["gamma"] * np.minimum(np.abs(zscore(rec["s_" + f], sel["v2_act_stats"])), Z_CAP)
    raise ValueError(f"unknown variant {variant!r}; use one of {ACT_VARIANTS}")


def selection_path_act(cfg):
    """<results>/shap_selection_act.json, or act_reward.selection_file (tests)."""
    p = (cfg.get("act_reward") or {}).get("selection_file")
    return Path(p) if p else results_dir(cfg) / "shap_selection_act.json"


def load_selection(cfg):
    path = selection_path_act(cfg)
    if not path.exists():
        raise SystemExit(f"no {path}; run python -m experiments.act_select first (D15)")
    return json.loads(path.read_text())


class ActReward(ShapReward):
    """ours_act, v1_act, v2_act (D15). Reuses ShapReward's per-(scenario, class) windows, q_k and
    checkpoint state; theta = the parity targets."""

    def __init__(self, beta, kappa, classes, theta, weights, window=200, variant="ours_act"):
        if variant not in ACT_VARIANTS:
            raise ValueError(f"unknown variant {variant!r}; use one of {ACT_VARIANTS}")
        self.beta, self.kappa, self.variant = float(beta), float(kappa), variant
        self.classes, self.theta, self.window = classes, theta, int(window)
        self.weights = dict(weights)
        self.windows = {}

    @classmethod
    def from_config(cls, cfg, beta=None, variant="ours_act"):
        c = cfg.get("act_reward") or {}
        sel = load_selection(cfg)
        return cls(c.get("beta", 0.2) if beta is None else beta, sel["kappa"][kappa_variant(variant)],
                   sel["classes"], sel["theta"], sel["static_weights"],
                   c.get("window", (cfg.get("shap_reward") or {}).get("window", 200)), variant)

    def beta_for(self, scenario):
        return self.beta

    def __call__(self, rec, scenario):
        k = rec["class"]
        self.windows.setdefault((scenario, k), deque(maxlen=self.window)).append(int(rec["on_time"]))
        if rec["on_time"]:
            return 0.0
        s = float(act_part(self.variant, self.classes[k], rec))
        return (-self.beta_for(scenario) * self.kappa * self.weights[k]
                * (1.0 - self.q(scenario, k)) * (1.0 + s))

    def info(self):
        return {"variant": self.variant, "kappa": self.kappa, "window": self.window,
                "theta": "parity (D14 targets, D15)"}


class LagActReward(ActReward):
    """ours_act_lag (D16): ours_act with a per-scenario beta_s updated after each episode."""

    def __init__(self, beta, kappa, classes, theta, weights, e_ref, eta, window=200,
                 beta_max=2.0, energy_tol=0.10):
        super().__init__(beta, kappa, classes, theta, weights, window, "ours_act_lag")
        self.e_ref, self.eta = dict(e_ref), float(eta)
        self.beta_max, self.energy_tol = float(beta_max), float(energy_tol)
        self.beta_s = {}                                   # scenario -> current beta_s

    @classmethod
    def from_config(cls, cfg, beta=None, eta=None):
        c = cfg.get("act_reward") or {}
        sel = load_selection(cfg)
        return cls(c.get("lag_beta0", 0.2) if beta is None else beta, sel["kappa"]["ours_act"],
                   sel["classes"], sel["theta"], sel["static_weights"], sel["E_ref"],
                   c.get("eta", 0.05) if eta is None else eta,
                   c.get("window", (cfg.get("shap_reward") or {}).get("window", 200)),
                   c.get("lag_beta_max", 2.0), c.get("lag_energy_tol", 0.10))

    def beta_for(self, scenario):
        return self.beta_s.get(scenario, self.beta)

    def d_u_window(self, scenario):
        w = self.windows.get((scenario, "Urgent"))
        return float(np.mean(w)) if w else None

    def end_episode(self, scenario, energy_ep):
        """D16 update after an episode of `scenario`; returns the train_log fields."""
        b = self.beta_for(scenario)
        th_u = self.theta[scenario]["Urgent"]
        d_u = self.d_u_window(scenario)
        gap = th_u - d_u if d_u is not None else 0.0
        e_ratio = energy_ep / self.e_ref[scenario]
        new = float(np.clip(b + self.eta * gap - self.eta * max(0.0, e_ratio - (1.0 + self.energy_tol)),
                            0.0, self.beta_max))
        self.beta_s[scenario] = new
        return {"beta_s": b, "beta_s_next": new, "D_U_window": np.nan if d_u is None else d_u,
                "energy_ratio_ref": e_ratio}

    def state_dict(self):
        return {**super().state_dict(), "beta_s": dict(self.beta_s)}

    def load_state_dict(self, d):
        super().load_state_dict(d)
        self.beta_s = {k: float(v) for k, v in d.get("beta_s", {}).items()}

    def info(self):
        return {**super().info(), "eta": self.eta, "beta0": self.beta, "beta_max": self.beta_max,
                "energy_tol": self.energy_tol, "E_ref": self.e_ref}


CON_C0 = 1.25     # D19 (Aya, Nov 17): energy-cost class factor c_k = CON_C0 - w_k (gap diagnostic)


class ConActReward(ActReward):
    """ours_act_q_con (D19): the ours_act term at a fixed beta plus -lambda_s * c_k * e_msg / E_ref_s
    on every message (c_k = 1.25 - w_k); lambda_s per scenario, dual ascent after each episode
    (module doc)."""

    def __init__(self, beta, kappa, classes, theta, weights, e_ref, eta, window=200,
                 lambda0=0.0, lambda_max=5.0, energy_tol=0.10):
        super().__init__(beta, kappa, classes, theta, weights, window, "ours_act_q_con")
        self.e_ref, self.eta = dict(e_ref), float(eta)
        self.lambda0, self.lambda_max = float(lambda0), float(lambda_max)
        self.energy_tol = float(energy_tol)
        self.lambda_s = {}                                 # scenario -> current lambda_s
        # D19 class factor c_k = 1.25 - w_k (Informative 1.0, Alert 0.75, Urgent 0.25)
        self.energy_c = {k: CON_C0 - float(w) for k, w in self.weights.items()}
        self.ep_energy_term = 0.0                          # sum of r_extra_E this episode (train_log)

    @classmethod
    def from_config(cls, cfg, beta=None, eta=None):
        c = cfg.get("act_reward") or {}
        sel = load_selection(cfg)
        return cls(c.get("beta", 0.2) if beta is None else beta, sel["kappa"]["ours_act"],
                   sel["classes"], sel["theta"], sel["static_weights"], sel["E_ref"],
                   c.get("con_eta", 0.1) if eta is None else eta,
                   c.get("window", (cfg.get("shap_reward") or {}).get("window", 200)),
                   c.get("con_lambda0", 0.0), c.get("con_lambda_max", 5.0),
                   c.get("con_energy_tol", 0.10))

    def lambda_for(self, scenario):
        return self.lambda_s.get(scenario, self.lambda0)

    def __call__(self, rec, scenario):
        f_late = super().__call__(rec, scenario)            # ours_act term (late messages only)
        f_e = (-self.lambda_for(scenario) * self.energy_c[rec["class"]]
               * float(rec["energy"]) / self.e_ref[scenario])
        self.ep_energy_term += f_e
        return f_late + f_e

    def end_episode(self, scenario, energy_ep):
        """D19 dual-ascent update after an episode of `scenario` (energy_ep = mean energy per
        message of the episode); returns the train_log fields."""
        lam = self.lambda_for(scenario)
        e_ratio = energy_ep / self.e_ref[scenario]
        new = float(np.clip(lam + self.eta * (e_ratio - (1.0 + self.energy_tol)), 0.0, self.lambda_max))
        self.lambda_s[scenario] = new
        out = {"lambda_s": lam, "lambda_s_next": new, "energy_ratio_ref": e_ratio,
               "addon_energy": self.ep_energy_term}
        self.ep_energy_term = 0.0
        return out

    def state_dict(self):
        return {**super().state_dict(), "lambda_s": dict(self.lambda_s)}

    def load_state_dict(self, d):
        super().load_state_dict(d)
        self.lambda_s = {k: float(v) for k, v in d.get("lambda_s", {}).items()}

    def info(self):
        return {**super().info(), "eta": self.eta, "lambda0": self.lambda0,
                "lambda_max": self.lambda_max, "energy_tol": self.energy_tol, "E_ref": self.e_ref,
                "energy_c": self.energy_c}


def factory_act(variant):
    if variant == "ours_act_q_con":
        return lambda cfg, beta=None, eta=None: ConActReward.from_config(cfg, beta, eta)
    if variant == "ours_act_lag":
        return lambda cfg, beta=None, eta=None: LagActReward.from_config(cfg, beta, eta)
    return lambda cfg, beta=None: ActReward.from_config(cfg, beta, variant)
