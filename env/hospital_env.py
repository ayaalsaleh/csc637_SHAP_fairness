"""Hospital healthcare-IoT offloading environment (Gymnasium).

One shift = T steps. Each step one patient sends one vital-sign message.
The message is classified (Informative / Alert / Urgent) and handled by a
staff device, which either processes it locally (action 0) or offloads it
to server j (action j = 1..S).

Two handling modes:
  * "host"   : one agent on one host device for the whole shift, with
               migration (NG-SAC-M and its variants) [9] Sec. 3.3.
  * "random" : each message is handled by a random staff device, and a
               dead device drops it (methods without migration) plan 12.4.

Usage with migration (host mode):
    obs, info = env.reset(seed=0, options={"scenario": "Normal"})
    obs = env.pre_step(migrate=False)   # optional; migration net decides here
    obs, r, terminated, truncated, info = env.step(action)

Every value used here comes from configs/default.yaml.
"""
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .config import CLASSES, load_config
from .devices import Devices
from .patients import VitalsGenerator, assign_conditions
from .servers import Servers

FEATURES = [
    "host_battery", "host_storage", "host_connectivity", "host_cpu", "host_type",
    "msg_class", "msg_complexity", "msg_hss",
    "load_s1", "load_s2", "load_s3", "load_s4", "load_s5",
    "net_avg_battery", "net_weak_share", "net_avg_utilization",
]


SEVERITY_SCOPES = ("both", "offload")

# D21 (ours, pre-registered stress test, Nov 18): a scenario named "<base>+Outage" uses the class mix and
# arrivals of <base> and switches on the outage of cfg["outage"] (configs/sev.yaml: server 1 down for steps
# 167-333). Any other scenario name leaves the env exactly as before (opt-in, default off).
OUTAGE_SUFFIX = "+Outage"


def split_scenario(name):
    """(base scenario, outage on?) of a scenario name (D21): "Normal+Outage" -> ("Normal", True)."""
    if name.endswith(OUTAGE_SUFFIX):
        return name[: -len(OUTAGE_SUFFIX)], True
    return name, False


def severity_scope(cfg):
    """patients.severity_scope (ours, Step 2h, D10): where the severity factor (1 + a HSS)
    applies. "both" (default, Step 2g): local and offloaded complexity. "offload": offloaded
    complexity only; local latency uses the base complexity U(0.5, 1.5), because [9]'s No
    Offloading Urgent MDR (33.8 %) is close to its overall MDR (31.9 %, Table 13), i.e. local
    processing looks class-blind in [9]. The observed msg_complexity is the offloaded c."""
    scope = cfg["patients"].get("severity_scope", "both")
    if scope not in SEVERITY_SCOPES:
        raise ValueError(f"patients.severity_scope must be one of {SEVERITY_SCOPES}, got {scope!r}")
    return scope


class HospitalEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, cfg=None, mode="random", scenario="Normal"):
        super().__init__()
        self.cfg = cfg or load_config()
        assert mode in ("random", "host")
        self.mode = mode
        self.scenario = scenario
        self.devices = Devices(self.cfg)
        self.servers = Servers(self.cfg)
        self.vitals = VitalsGenerator(self.cfg)
        self.T = self.cfg["shift"]["T"]
        self.tau = self.cfg["shift"]["tau_max"]
        self.S = self.servers.S
        self.action_space = spaces.Discrete(self.S + 1)
        self.observation_space = spaces.Box(0.0, 1.0, shape=(16,), dtype=np.float32)

    # ------------------------------------------------------------------ setup
    def _mix(self, scenario):
        mix = self.cfg.get("scenario_mix")
        if mix is None:
            raise RuntimeError(
                "results/scenario_mix.json is missing. "
                "Run: python -m experiments.calibrate_scenarios")
        return mix[scenario]["mix"]

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.rng = np.random.default_rng(seed)
        if options and "scenario" in options:
            self.scenario = options["scenario"]
        base, outage_on = split_scenario(self.scenario)
        self.outage = None                                  # D21: off unless the scenario is "<base>+Outage"
        if outage_on:
            spec = (options or {}).get("outage") or self.cfg.get("outage")
            if not spec:
                raise ValueError(f"scenario {self.scenario!r} needs an outage: section in the config (D21)")
            self.outage = {"j": int(spec["server"]) - 1, "start": int(spec["start"]), "end": int(spec["end"])}
        self.t = 0
        self.devices.reset(self.rng)
        self.servers.reset()
        self._update_outage()
        self.conditions = assign_conditions(self.rng, self._mix(base),
                                            self.cfg["patients"]["P"])
        self.host = None
        if self.mode == "host":
            self.host = self.devices.pick_migration_target(self.rng)
        self._new_message()
        return self._obs(), {}

    def _new_message(self):
        """Generate the message of the current step."""
        p = int(self.rng.integers(len(self.conditions)))
        cond = self.conditions[p]
        v = self.vitals.sample(self.rng, cond)
        score = float(self.vitals.score(v)[0])
        k = int(self.vitals.classify(np.array([score]))[0])
        lo, hi = self.cfg["patients"]["complexity"]
        # D10 (ours, Step 2g): c = U(0.5, 1.5) x (1 + a x HSS). Same single uniform draw
        # as before, so a = 0 gives exactly the base env's messages and random stream.
        a = self.cfg["patients"].get("severity_a", 0.0)
        c0 = float(self.rng.uniform(lo, hi))
        c = c0 * (1.0 + a * score)
        # Step 2h (ours): severity_scope "both" = the factor applies to local and offloaded
        # processing (Step 2g); "offload" = only offloaded processing, local latency uses c0.
        scope = severity_scope(self.cfg)
        self.msg = {
            "patient_id": p, "condition": cond, "hr": float(v[0]), "spo2": float(v[1]),
            "sbp": float(v[2]), "hss": score, "class_id": k, "class": CLASSES[k],
            "complexity": c, "complexity_local": c if scope == "both" else c0,
        }
        if self.mode == "random":
            self.handler = int(self.rng.integers(self.devices.N))
        else:
            self.handler = self.host
        self.migrated = False

    def _update_outage(self):
        """D21: mark the outage server as down for steps start..end (inclusive) of the shift. No random draws."""
        o = self.outage
        self.servers.down = o["j"] if o is not None and o["start"] <= self.t <= o["end"] else None

    # ------------------------------------------------------------------ state
    def _obs(self):
        d = self.devices
        h = self.handler
        host = d.features(h) if h is not None else [0.0, 0.0, 0.0, 0.0, 0.0]
        msg = [self.msg["class_id"] / 2.0, self.complexity_feature(self.msg["complexity"]),
               min(self.msg["hss"], 1.0)]
        ratios = list(self.servers.ratios())
        net = d.network_features() + [float(np.mean(ratios))]
        return np.clip(np.array(host + msg + ratios + net, np.float32), 0.0, 1.0)

    def complexity_feature(self, c):
        """msg_complexity in [0, 1] (ours, Step 2g, D10): (c - lo) / (c_max - lo) with
        c_max = hi x (1 + a), the largest complexity (HSS <= 1). For a = 0 this is the
        base scaling (c - lo) / (hi - lo), so observations are unchanged; for a > 0 the
        old scaling would exceed 1 and be clipped."""
        lo, hi = self.cfg["patients"]["complexity"]
        c_max = hi * (1.0 + self.cfg["patients"].get("severity_a", 0.0))
        return (c - lo) / (c_max - lo)

    def potential(self):
        return self.servers.potential()

    # ------------------------------------------------------------ migration
    def pre_step(self, migrate=False):
        """Host mode only: migrate if asked to or if the host is weak.

        Returns the (possibly updated) observation for the offloading decision.
        """
        if self.mode != "host" or self.migrated:
            return self._obs()
        if self.host is None or migrate or self.devices.weak(self.host):
            target = self.devices.pick_migration_target(self.rng, exclude=self.host)
            if target is not None:
                self.host = target
                self.handler = target
                self.migrated = True
        return self._obs()

    # ----------------------------------------------------------------- step
    def step(self, action):
        action = int(action)
        cfg = self.cfg
        if self.mode == "host" and not self.migrated:
            self.pre_step(False)
        state = self._obs()
        phi = self.potential()
        load_before = self.servers.load.copy()
        d, h, m = self.devices, self.handler, self.msg

        latency, energy = np.nan, 0.0
        delivered, reason, sent_to = False, "", None
        dead = h is None or not d.alive[h]
        bypass = action > 0 and not cfg["devices"].get("dead_device_drops_offloaded", True)
        if dead and not bypass:
            reason = "dead"
        else:
            lat_cfg = cfg["latency"]
            if action == 0:
                latency = lat_cfg["l_loc"] * m["complexity_local"] / d.cpu[h]   # Step 2h scope
                energy = cfg["energy"]["e_loc"]
                d.storage[h] = min(100.0, d.storage[h] + cfg["devices"]["storage_per_local_task"])
            else:
                j = action - 1
                latency = self.servers.latency(j, m["complexity"], lat_cfg["l_off"])
                energy = self.servers.energy(j)
                sent_to = j
            if self.migrated:
                latency += self.rng.uniform(*cfg["migration"]["t_mig"])
                energy += cfg["migration"]["e_mig"]
            if action > 0 and self.servers.down == action - 1:
                # D21 (ours): sent to the down server -> undelivered; the send energy is spent (as for a
                # connectivity failure), the server does not process it (no load added), no latency
                reason, latency, sent_to = "outage", np.nan, None
            elif h is not None and d.conn[h] < cfg["devices"]["weak"]["conn_below"]:
                reason = "connectivity"
            else:
                delivered = True
                reason = "" if latency < self.tau else "timeout"
        on_time = bool(delivered and latency < self.tau)

        reward = self._reward(m["class"], latency, energy, delivered, h)
        self.servers.end_step(sent_to)
        phi_next = self.potential()

        record = {
            "step": self.t, "patient_id": m["patient_id"], "condition": m["condition"],
            "class": m["class"], "hss": m["hss"], "complexity": m["complexity"],
            "complexity_local": m["complexity_local"],
            "host_id": -1 if h is None else int(h),
            "host_type": "none" if h is None else d.type_names[d.type[h]],
            "migrated": self.migrated, "action": action,
            "server_load": load_before.tolist(),
            "latency": float(latency), "energy": float(energy),
            "delivered": delivered, "on_time": on_time, "failure_reason": reason,
            "reward": reward, "phi": phi, "phi_next": phi_next,
        }
        for name, val in zip(FEATURES, state):
            record["s_" + name] = float(val)

        self.t += 1
        d.advance(self.t)
        self._update_outage()
        terminated = self.t >= self.T
        if not terminated:
            self._new_message()
        obs = self._obs() if not terminated else state
        return obs, reward, terminated, False, record

    def _reward(self, cls, latency, energy, delivered, h):
        """Base reward r, [9] Eqs. 10-11.

        For an undelivered message the energy, latency and priority terms are
        0 and only the battery term remains (our choice: a drop earns nothing).
        """
        rc = self.cfg["reward"]
        batt = 0.0 if h is None else self.devices.battery[h]
        r_batt = rc["w_battery"] * batt / 100
        if not delivered:
            return float(r_batt)
        r_e = rc["w_energy"] * max(0.0, 1 - energy / rc["e_ref"])
        r_l = rc["w_latency"] * max(0.0, 1 - latency / rc["l_ref"])
        return float(r_e + r_l + rc["priority_bonus"][cls] + r_batt)
