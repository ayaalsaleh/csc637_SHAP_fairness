"""Staff devices: battery, storage, connectivity, and the migration utility.

Source: NG-SAC-M [9] Sec. 3.3 (types, weak-device rule), Eq. 4 (utility),
Eq. 14 (connectivity profile), Sec. 5.4 (20 %/h drain). Type shares,
initial ranges and capacity scaling of the drain are our choices (plan 12.3).
"""
import numpy as np


class Devices:
    def __init__(self, cfg):
        self.cfg = cfg
        dc = cfg["devices"]
        self.N = dc["N"]
        self.type_names = list(dc["types"].keys())
        self.minutes = cfg["shift"]["step_minutes"]
        self.T = cfg["shift"]["T"]

    def reset(self, rng):
        dc = self.cfg["devices"]
        shares = np.array([dc["types"][t]["share"] for t in self.type_names])
        counts = np.floor(shares / shares.sum() * self.N).astype(int)
        counts[: self.N - counts.sum()] += 1
        types = np.repeat(np.arange(len(self.type_names)), counts)
        rng.shuffle(types)
        self.type = types
        tinfo = [dc["types"][t] for t in self.type_names]
        self.capacity = np.array([tinfo[i]["capacity_mah"] for i in types], float)
        self.cpu = np.array([tinfo[i]["cpu"] for i in types], float)
        self.type_code = np.array([tinfo[i]["code"] for i in types], float)
        # % per step: 20 %/h for a 3000 mAh device, scaled by 3000 / capacity
        self.drain = dc["drain_pct_per_hour"] * (3000.0 / self.capacity) * self.minutes / 60.0
        self.battery = rng.uniform(*dc["battery_init"], size=self.N)
        self.storage = rng.uniform(*dc["storage_init"], size=self.N)
        self.c0 = rng.uniform(*dc["conn_init"], size=self.N)
        self.cmin = rng.uniform(*dc["conn_min"], size=self.N)
        self.conn = self.c0.copy()
        self.alive = np.ones(self.N, bool)

    def advance(self, t):
        """Move device states to step t (battery drain, connectivity profile)."""
        dc = self.cfg["devices"]
        self.battery = np.maximum(0.0, self.battery - self.drain * self.alive)
        self.alive &= self.battery > 0.0
        frac = t / self.T
        start = dc["conn_decay_start"]
        if frac <= start:
            self.conn = self.c0.copy()
        else:
            delta = (frac - start) / (1.0 - start)
            w = dc["conn_decay_weight"] * delta
            self.conn = self.c0 * (1.0 - w) + self.cmin * w

    def weak(self, idx=None):
        wk = self.cfg["devices"]["weak"]
        m = (self.battery < wk["battery_below"]) | (self.storage > wk["storage_above"]) | (
            self.conn < wk["conn_below"]) | (~self.alive)
        return m if idx is None else bool(m[idx])

    def utility(self):
        """[9] Eq. 4: U = 0.5 B/100 + 0.3 (1 - S/100) + 0.2 C/100 (dead devices = -inf)."""
        wb, ws, wc = self.cfg["migration"]["utility_weights"]
        u = wb * self.battery / 100 + ws * (1 - self.storage / 100) + wc * self.conn / 100
        return np.where(self.alive, u, -np.inf)

    def pick_migration_target(self, rng, exclude=None):
        """Random device among the top-k by utility; None if no device is alive."""
        u = self.utility().copy()
        if exclude is not None:
            u[exclude] = -np.inf
        alive = np.flatnonzero(np.isfinite(u))
        if alive.size == 0:
            return None
        k = min(self.cfg["migration"]["top_k"], alive.size)
        top = alive[np.argsort(-u[alive])[:k]]
        return int(rng.choice(top))

    def features(self, i):
        """Five host features scaled to [0, 1] (plan 12.7)."""
        return [self.battery[i] / 100, self.storage[i] / 100, self.conn[i] / 100,
                self.cpu[i] / 2.5, self.type_code[i]]

    def network_features(self):
        alive = self.alive
        avg_batt = self.battery[alive].mean() / 100 if alive.any() else 0.0
        return [avg_batt, float(self.weak().mean())]
