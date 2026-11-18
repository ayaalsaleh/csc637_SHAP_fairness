"""SGDS: SHAP-Guided Deadline Shield over a frozen offloading policy (D20, our main method).

Moved from shap_shield/shield.py (refactor, Nov 18); the decision rule, the variants and every setting are
unchanged. Settings live in configs/sev.yaml, section `sgds:` (SGDSPolicy.from_config).

Idea: a decision-time shield (shielded RL, Alshiekh et al., "Safe Reinforcement Learning via Shielding",
AAAI 2018; safety layer, Dalal et al., 2018) placed in front of the action of a frozen base policy. The base
policy (NG-SAC-M, [9]) is not retrained: reward, critics, actor and migration net are unchanged; it keeps
the migration decision and its action a0 is the default. The shield overrides a0 only when a class is below
its target, using SHAP (Step B) to decide WHICH servers to protect, within hard energy/latency budgets.

Motivation (from the repo's own results): every reward-shaping variant (static penalty, ours, ours_ctrl,
V1-V3, ours_act (D15), ours_act_lag (D16), ours_act_q (D18)) moves along ONE D_U-vs-energy line set by the
penalty size. A late Urgent message is late partly because EARLIER messages filled the fast servers (credit
assignment over the 10-step load window), which a decision-time layer sees and acts on directly.

Per message of class k (base proposes a0 = pi_0(s)):
  1. Completion-time model (agents/sgds_model.py, [9] Eq. 5 form): predicted latency L(s, a) and energy
     E(s, a) of all 6 actions from the 16 observed features. ok(a) = L(s, a) + margin + extra(a) < tau_max.
  2. SHAP reservation. For every class k' ranked above k (Urgent > Alert > Informative) that is BELOW
     target (q_k' < 1) while k is better served (q_k > q_k'), server j is closed to class k when
         rho_k'j >= rho_min   and   (n_j + 1) / cap_j > xbar_k'j
     rho_k'j  = Step B SHAP weight of load_s<j> for class k' (mean |Delta| late vs on time of pi_0's
                actor, results/sev/shap_selection.json), divided by its largest server value,
     xbar_k'j = mean load_s<j> of pi_0's ON-TIME class-k' messages sent to j (shap_selection_act.json, D15).
  3. SHAP-priced choice (variant final). Among servers that are ok, not reserved and within budget, take
     the lowest SHAP cost  c_j = sum_k' (1 - q_k') rho_k'j  (how much the classes below target need j),
     then the lowest energy; a0 is kept when it is one of the cheapest. Local processing is never in this
     candidate set, so in the priced variants a LOCAL a0 is replaced whenever some server is predicted on
     time (and allowed): local processing is slow ([9] Eq. 5 local term) and costs 5 mJ vs 0.8 mJ
     ([9] Table 5). If no server is ok: local processing (Alert/Urgent below target only), else the
     non-reserved within-budget server with the lowest predicted latency.
  4. Hard budgets (guardrails by construction). An override is allowed only if the shift's running mean
     energy and running mean latency (delivered messages), including this message's prediction, stay
     <= e_budget x E_ref and <= l_budget x L_ref (E_ref, L_ref = NG-SAC-M validation means per scenario).
     By default (hard_budget = False, the D20 setting used for every reported result) the base action a0
     itself is never budget-blocked: the budget limits only the shield's overrides. With hard_budget = True
     a0 is checked too; if no action at all is within budget, a0 is kept (counted in budget_blocks).
q_k uses a per-shift window (last 200 class-k messages; fewer than min_count = below target), the same
window rule as agents/q_obs.ShortfallTracker (D18), against the chosen target set (default noinv, D17).

Variants (ablations mirroring V1-V3):
  off      base policy alone
  rescue   steps 1, 3 (local rescue, lowest energy), 4; no reservation, no SHAP cost       ~ V1
  minimal  steps 1, 2, 4 with minimal intervention (keep a0 when ok and not reserved)
  final    full method (SHAP rho)                                                         ~ ours
  uniform  final with rho = 1 for every class and server (all features equal)            ~ V3
  random   final with rho = a random permutation of each class's SHAP weights (seed 0)   ~ V2
  speed    final with rho = server speed 1/lambda_j (physics only, no SHAP)
"""
from collections import deque

import numpy as np

from agents.sgds_model import IDX, LOADS

CLASSES = ("Informative", "Alert", "Urgent")
RANK = {"Informative": 0, "Alert": 1, "Urgent": 2}
VARIANTS = ("off", "rescue", "minimal", "final", "uniform", "random", "speed")
PRICED = ("final", "uniform", "random", "speed")            # variants with the SHAP-priced choice (step 3)
RESERVING = ("minimal",) + PRICED                            # variants with the reservation (step 2)
LOCAL_RULES = ("AU", "below", "bottleneck")
# D20 settings (validation-selected rho_min / budgets, fixed margin, window, min_count); configs/sev.yaml sgds:
DEFAULTS = {"rho_min": 0.5, "e_budget": 1.10, "l_budget": 1.10, "margin": 0.02, "window": 200,
            "min_count": 10, "local_rule": "AU", "rho_seed": 0, "hard_budget": False}


def msg_class(obs):
    """Class name of the current message from the msg_class feature (= class_id / 2, env/hospital_env.py)."""
    return CLASSES[int(round(float(obs[IDX["msg_class"]]) * 2))]


def shap_rho(shap_sel, variant, seed=0, lam=None):
    """rho[k] (5 servers): reservation and pricing weight of server j+1 for class k (steps 2, 3; D20).
    final/minimal: SHAP weights (max-normalised per class; Step B shap_selection.json); random: the same
    values randomly permuted over servers per class (same distribution, SHAP-to-server link broken; fixed
    seed); uniform: 1; speed: 1/lambda_j ([9] Sec. 3.4) normalised, the same for every class (non-SHAP
    control); others: 0."""
    rho = {}
    rng = np.random.default_rng(seed)
    for k in CLASSES:
        md = shap_sel["classes"][k]["mean_abs_delta"]
        v = np.array([md[f] for f in LOADS], float)
        v = v / v.max()
        if variant in ("final", "minimal"):
            rho[k] = v
        elif variant == "random":
            rho[k] = rng.permutation(v)
        elif variant == "uniform":
            rho[k] = np.ones(5)
        elif variant == "speed":
            s = 1.0 / np.asarray(lam, float)
            rho[k] = s / s.max()
        else:
            rho[k] = np.zeros(5)
    return rho


class PriorityBase:
    """Training-free base policy for the base-policy ablation (ours, D20): the priority rule of agents/rules.py
    (Alert and Urgent to the least-loaded server by n_j / c_j, Informative local), read from the
    observation, run in host mode with the env's forced migration only (no learned migration)."""
    mode = "host"
    name = "priority_rule"

    def migrate(self, obs):
        """No learned migration (the env still forces it on a dead device, D9)."""
        return False

    def act(self, obs, env=None):
        """Alert/Urgent -> server with the lowest load_s<j> (= min(n_j / c_j, 1)); Informative -> local."""
        if RANK[msg_class(obs)] >= 1:
            return int(np.argmin(np.asarray(obs)[[IDX[f] for f in LOADS]])) + 1
        return 0


class SGDSPolicy:
    """Policy wrapper: frozen base policy + SGDS shield (module docstring; D20). Runner hooks: start_shift,
    migrate, act, observe (experiments/runner.run_shift)."""
    mode = "host"

    def __init__(self, base, cmodel, shap_sel, act_sel, refs, theta, cfg, variant="final",
                 rho_min=DEFAULTS["rho_min"], margin=DEFAULTS["margin"], e_budget=DEFAULTS["e_budget"],
                 l_budget=DEFAULTS["l_budget"], window=DEFAULTS["window"], min_count=DEFAULTS["min_count"],
                 noise=0.0, noise_seed=0, rho_seed=DEFAULTS["rho_seed"], local_rule=DEFAULTS["local_rule"],
                 hard_budget=DEFAULTS["hard_budget"]):
        assert variant in VARIANTS, variant
        assert local_rule in LOCAL_RULES, local_rule
        self.base, self.cm, self.variant = base, cmodel, variant
        self.name = f"sgds_{variant}"
        self.theta, self.tau = theta, cfg["shift"]["tau_max"]
        self.cap = np.array(cfg["servers"]["capacity"], float)
        self.rho = shap_rho(shap_sel, variant, seed=rho_seed, lam=cfg["servers"]["latency_factor"])
        self.rho_min, self.margin = rho_min, margin
        self.e_budget, self.l_budget = e_budget, l_budget
        self.hard_budget = bool(hard_budget)
        self.xbar = {k: np.array([act_sel["classes"][k]["server_stats"][f]["mean"] for f in LOADS])
                     for k in CLASSES}
        self.E_ref, self.L_ref = refs["E_ref"], refs["L_ref"]
        self.window, self.min_count = window, min_count
        self.local_rule = local_rule
        # robustness check (ours): Gaussian error (sd in seconds) added to every latency prediction,
        # i.e. a less accurate completion-time model than the fitted one
        self.noise, self.noise_rng = float(noise), np.random.default_rng(noise_seed)
        self.stats = {"overrides": 0, "reserved_blocks": 0, "local_rescues": 0, "budget_blocks": 0,
                      "messages": 0}

    @classmethod
    def from_config(cls, base, cmodel, shap_sel, act_sel, refs, theta, cfg, variant="final", **override):
        """Build with the settings of cfg["sgds"] (configs/sev.yaml, D20); keyword arguments override them."""
        sc = {**DEFAULTS, **{k: v for k, v in cfg.get("sgds", {}).items() if k in DEFAULTS}}
        sc.update({k: v for k, v in override.items() if v is not None})
        return cls(base, cmodel, shap_sel, act_sel, refs, theta, cfg, variant=variant, **sc)

    # runner hooks (experiments/runner.run_shift)
    def start_shift(self, scenario):
        """Reset the per-shift q_k windows and budget sums; forward to the base (e.g. D18 shortfall inputs)."""
        if hasattr(self.base, "start_shift"):
            self.base.start_shift(scenario)
        self.sc = scenario
        self.flags = {k: deque(maxlen=self.window) for k in CLASSES}
        self.E_sum, self.n, self.L_sum, self.n_del = 0.0, 0, 0.0, 0

    def migrate(self, obs):
        """The base policy keeps its migration decision (D20)."""
        return self.base.migrate(obs)

    def observe(self, rec):
        """Update the class window (q_k) and the running energy/latency sums (step 4) after each message."""
        if hasattr(self.base, "observe"):
            self.base.observe(rec)
        self.flags[rec["class"]].append(int(rec["on_time"]))
        self.E_sum += rec["energy"]
        self.n += 1
        if rec["delivered"]:
            self.L_sum += rec["latency"]
            self.n_del += 1

    def q(self, k):
        """q_k = min(on-time share of the window / theta_k, 1) (plan section 3; D17 targets by default)."""
        w = self.flags[k]
        if len(w) < self.min_count:
            return 0.0                      # no evidence yet: treat as below target
        return min(float(np.mean(w)) / self.theta[self.sc][k], 1.0)

    def reserved(self, k, obs):
        """Boolean[6]: actions reserved against class k (step 2)."""
        res = np.zeros(6, bool)
        if self.variant not in RESERVING:
            return res
        n, _ = self.cm.loads(obs)
        qk = self.q(k)
        for k2 in CLASSES:
            if RANK[k2] <= RANK[k]:
                continue
            q2 = self.q(k2)
            if q2 >= 1.0 or qk <= q2:
                continue
            res[1:] |= (self.rho[k2] >= self.rho_min) & ((n + 1) / self.cap > self.xbar[k2])
        return res

    def shap_cost(self):
        """[6]: SHAP cost of each action for the classes below target (step 3); local = inf."""
        c = np.zeros(5)
        for k in CLASSES:
            c += (1.0 - self.q(k)) * self.rho[k]
        return np.concatenate([[np.inf], c])

    def local_ok(self, k):
        """Local rescue (step 3) for class k: AU = Alert/Urgent below target; below = any class below
        target; bottleneck = class below target that is the worst-served class (min q, CTFI's min term)."""
        qk = self.q(k)
        if qk >= 1.0:
            return False
        if self.local_rule == "AU":
            return k != "Informative"
        if self.local_rule == "below":
            return True
        return qk <= min(self.q(c) for c in CLASSES) + 1e-9

    def within_budget(self, lat, en):
        """Boolean[6]: running mean energy and latency incl. this message stay within budget (step 4)."""
        e_ok = (self.E_sum + en) / (self.n + 1) <= self.e_budget * self.E_ref[self.sc]
        l_ok = (self.L_sum + lat) / (self.n_del + 1) <= self.l_budget * self.L_ref[self.sc]
        return e_ok & l_ok

    def act(self, obs, env=None):
        """Base action a0, then the shield's decision (unchanged a0 for variant off)."""
        a0 = int(self.base.act(obs, env))
        self.stats["messages"] += 1
        if self.variant == "off":
            return a0
        a = self._decide(obs, env, a0)
        if a != a0:
            self.stats["overrides"] += 1
            if a == 0:
                self.stats["local_rescues"] += 1
        return a

    def _decide(self, obs, env, a0):
        """Steps 1-4 of the module docstring for one message."""
        k = msg_class(obs)
        migrated = bool(getattr(env, "migrated", False))  # the device knows it just took over
        lat, en, extra = self.cm.predict(obs, migrated)
        if self.noise > 0:
            lat = lat + self.noise_rng.normal(0.0, self.noise, lat.shape)
        ok = lat + self.margin + extra < self.tau
        res = self.reserved(k, obs)
        if res[a0]:
            self.stats["reserved_blocks"] += 1
        bud = self.within_budget(lat, en)
        if not self.hard_budget:
            bud[a0] = True                                # D20 default: the base action is never blocked
        allow = ok & ~res & bud
        allow[0] &= self.local_ok(k)

        srv = allow.copy()
        srv[0] = False                                    # local is never a priced candidate (step 3)
        if self.variant in PRICED and srv.any():
            cost = self.shap_cost()
            cand = np.flatnonzero(srv)
            best = int(cand[np.lexsort((en[cand], cost[cand]))[0]])
            return a0 if srv[a0] and cost[a0] <= cost[best] + 1e-9 else best
        if ok[a0] and not res[a0] and bud[a0]:            # bud[a0] is always True unless hard_budget
            return a0                                     # minimal intervention
        if allow.any():
            cand = np.flatnonzero(allow)
            return int(cand[np.lexsort((lat[cand], en[cand]))[0]])     # lowest energy, then latency
        # nothing on time: the non-reserved, within-budget server with the lowest predicted latency
        # (a message that will be late should not take a reserved server), else a0
        cand = np.flatnonzero(~res[1:] & bud[1:]) + 1
        if not cand.size:
            self.stats["budget_blocks"] += 1
            return a0
        return int(cand[np.argmin(lat[cand])])
