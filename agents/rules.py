"""Training-free baselines ([9] Sec. 5.3), plus a calibration-only proxy.

All run in "random" handling mode (no migration).
"""
import numpy as np


class NoOffloading:
    """Every message is processed locally on the handling device."""
    name = "no_offloading"
    mode = "random"

    def act(self, obs, env):
        return 0


class PriorityRule:
    """Urgent and Alert messages go to the least-loaded server (lowest n_j / c_j);
    Informative messages are processed locally."""
    name = "priority_rule"
    mode = "random"

    def act(self, obs, env):
        if env.msg["class"] in ("Urgent", "Alert"):
            return env.servers.least_loaded() + 1
        return 0


class NGSACProxy:
    """CALIBRATION ONLY: a training-free stand-in for NG-SAC-M's offloading pattern.

    Used by experiments/calibrate_latency.py to fit l_off (decision D2, revised
    in Step 2e) and reported next to [9]'s NG-SAC-M row as a check. It is NOT
    a baseline and is never used for theta_k or any comparison.
      - local with probability 0.113, else offload: [9] Table 6 offload share
        (88.7 %);
      - the server is drawn uniformly from the 5 servers (ours: matches the
        near-even server spread of our 30-episode NG-SAC-M, server Jain 0.96).
    It ignores the message class. Its own RNG (seed fixed in the constructor)
    keeps the env's random stream untouched, so messages are the same as for
    the other methods; a new instance per evaluation gives identical draws.
    """
    name = "ngsac_proxy"
    mode = "random"
    P_LOCAL = 0.113  # [9] Table 6: NG-SAC-M offloads 88.7 %

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def act(self, obs, env):
        if self.rng.random() < self.P_LOCAL:
            return 0
        return int(self.rng.integers(env.S)) + 1


class EarliestFinish:
    """DIAGNOSTIC ONLY (ours, Nov 16; experiments/bounds.py): each message goes to the option with
    the smallest latency given the current state, computed with the env's own latency formulas:
    local l_loc * c_local / cpu_h ([9] Eq. 3 form, Step 2h scope) or server j's latency(j, c, l_off)
    ([9] Eq. 5 with the queueing rule, plan 12.5). Class-blind and energy-blind; ties -> lowest
    action. Host mode (one host, migration only when the env forces it for a weak host), so it
    handles messages like NG-SAC-M. Not a baseline; never used for theta, beta or a test."""
    name = "earliest_finish"
    mode = "host"

    def act(self, obs, env):
        m, h = env.msg, env.handler
        # a dead host drops local tasks (D9), so local is not an option there
        lat = [env.cfg["latency"]["l_loc"] * m["complexity_local"] / env.devices.cpu[h]
               if h is not None and env.devices.alive[h] else np.inf]
        lat += [env.servers.latency(j, m["complexity"], env.cfg["latency"]["l_off"])
                for j in range(env.S)]
        return int(np.argmin(lat))


BASELINES = {p.name: p for p in (NoOffloading, PriorityRule)}
DIAGNOSTIC = {p.name: p for p in (EarliestFinish,)}     # bounds.py only (not run by run_baselines)
# Calibration-only policies: run by run_baselines as a check, never a baseline.
CALIBRATION = {p.name: p for p in (NGSACProxy,)}
