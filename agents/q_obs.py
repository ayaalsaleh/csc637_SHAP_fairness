"""D18 ours_act_q (Aya, Nov 16): the agent observes the class shortfall.

Reason (D18): "agent observes class shortfall; lets it prioritise Urgent only when it is behind".
ours_act_q = ours_act (same reward term, same kappa, reward/act_reward.py) plus 3 observation inputs
q_I, q_A, q_U appended to the 16 env features, so its actor, critics and migration net have
19 inputs (NG-SAC-M and every other method keep 16). ours_act is its ablation (identical except
for the 3 inputs).

q_k = min(share_k / theta_k^parity[scenario], 1), the same formula, window (200) and parity targets
(theta_parity.json, copied into shap_selection_act.json) as the reward's q_k (ShapReward.q); an empty
window gives q_k = 1. share_k = on-time share of the last 200 class-k messages.

Window scope (ours, D18 implementation): the OBSERVATION window starts empty at the start of every
shift, in training and in evaluation alike, so the agent sees in training exactly what it can know
at deployment (evaluation runs independent shifts). The REWARD's window is unchanged (ours_act:
one window per (scenario, class) that runs across training episodes), so the reward of ours_act_q
equals that of ours_act. q for message t uses the messages before t (its own outcome is not known
when the action is chosen); after the step the tracker adds message t.
"""
import numpy as np

from env.config import CLASSES

N_Q = len(CLASSES)                 # 3 extra inputs: q_I, q_A, q_U (D18)
QOBS_METHODS = ("ours_act_q", "ours_act_q_con")   # methods whose observation is 16 + 3 (D18, D19)


class ShortfallTracker:
    """Running per-class on-time windows of the current shift and q_k vs the parity targets."""

    def __init__(self, theta, window=200):
        self.theta, self.window = theta, int(window)
        self.scenario, self.flags = None, {}

    @classmethod
    def from_config(cls, cfg):
        """theta = parity targets from shap_selection_act.json (as ActReward), window = act_reward.window."""
        from reward.act_reward import load_selection      # local import: reward imports env only
        c = cfg.get("act_reward") or {}
        return cls(load_selection(cfg)["theta"],
                   c.get("window", (cfg.get("shap_reward") or {}).get("window", 200)))

    def reset(self, scenario):
        """New shift: empty windows (D18 window scope, module doc)."""
        self.scenario = scenario
        self.flags = {k: [] for k in CLASSES}

    def update(self, rec):
        """Add the handled message (step record: class, on_time)."""
        w = self.flags[rec["class"]]
        w.append(int(rec["on_time"]))
        if len(w) > self.window:
            del w[0]

    def q(self):
        """[q_I, q_A, q_U] as float32; same rule as ShapReward.q (empty window -> 1, theta 0 -> 1)."""
        out = []
        for k in CLASSES:
            w = self.flags[k]
            share = float(np.mean(w)) if w else 1.0
            th = self.theta[self.scenario][k]
            out.append(min(share / th, 1.0) if th > 0 else 1.0)
        return np.array(out, np.float32)

    def augment(self, obs):
        """16 env features + [q_I, q_A, q_U] -> 19 inputs (D18)."""
        return np.concatenate([np.asarray(obs, np.float32), self.q()])


class QObsPolicy:
    """Evaluation wrapper (D18): gives a 19-input agent the augmented observation in
    experiments.runner.run_shift, with the per-shift window. Logs the q the agent saw for each
    message as obs_q_I, obs_q_A, obs_q_U (diagnostic columns, ours_act_q logs only)."""
    mode = "host"

    def __init__(self, agent, tracker):
        self.agent, self.tracker = agent, tracker
        self.name = getattr(agent, "name", "ours_act_q")
        self.seen = None

    def start_shift(self, scenario):
        self.tracker.reset(scenario)

    def migrate(self, obs):
        return self.agent.migrate(self.tracker.augment(obs))

    def act(self, obs, env=None):
        self.seen = self.tracker.q()
        return self.agent.act(self.tracker.augment(obs))

    def observe(self, rec):
        for k, v in zip(CLASSES, self.seen):
            rec[f"obs_q_{k[0]}"] = float(v)
        self.tracker.update(rec)
