"""Edge servers: sliding-window load, latency, energy and the Nash potential.

Source: NG-SAC-M [9] Sec. 3.4 and Table 5 (lambda_j, c_j, E_j), Eq. 5
(congestion cost), Eq. 6 (potential). The 10-step load window and the
queueing rule for full servers are our choices (plan 12.5).
"""
from collections import deque

import numpy as np


class Servers:
    def __init__(self, cfg):
        sc = cfg["servers"]
        self.lam = np.array(sc["latency_factor"], float)
        self.cap = np.array(sc["capacity"], float)
        self.S = len(self.lam)
        self.window = sc["load_window"]
        self.k = sc["congestion"]
        self.e_server = cfg["energy"]["e_server"]

    def reset(self):
        self.history = deque(maxlen=self.window)  # one vector of counts per step
        self.load = np.zeros(self.S)
        self.down = None   # D21 (ours, stress test): index of a server that is down now, set by the env; None = all up

    def end_step(self, sent_to=None):
        """Record this step's assignment and refresh n_j over the last `window` steps."""
        v = np.zeros(self.S)
        if sent_to is not None:
            v[sent_to] = 1
        self.history.append(v)
        self.load = np.sum(self.history, axis=0)

    def latency(self, j, complexity, l_off):
        """Offload latency for server j (0-indexed), plus queueing if full."""
        n = self.load[j]
        lat = l_off * complexity * self.lam[j] * (1 + self.k * n)
        if n >= self.cap[j]:
            lat += (n - self.cap[j] + 1) * l_off * self.lam[j]
        return lat

    def energy(self, j):
        return self.e_server * (1 + self.k * self.load[j])

    def potential(self, load=None):
        """Nash potential Phi = sum_j sum_{k=1..n_j} E_j (1 + 0.2 k), [9] Eq. 6."""
        load = self.load if load is None else load
        total = 0.0
        for n in load.astype(int):
            ks = np.arange(1, n + 1)
            total += np.sum(self.e_server * (1 + self.k * ks))
        return float(total)

    def ratios(self):
        """Observed load ratios min(n_j / c_j, 1). D21 (ours): a down server is observed as full (1.0)."""
        r = np.minimum(self.load / self.cap, 1.0)
        if self.down is not None:
            r[self.down] = 1.0
        return r

    def least_loaded(self):
        """Lowest n_j / c_j. D21 (ours): a down server counts with its observed ratio 1.0."""
        r = self.load / self.cap
        if self.down is not None:
            r[self.down] = 1.0
        return int(np.argmin(r))
