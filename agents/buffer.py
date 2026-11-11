"""Replay buffer ([9] Table 5: 2 x 10^5 transitions).

Besides the SAC transition, each row stores s_mig, the PRE-migration
observation the migration net decided on, and its label mig_label
([9] Eq. 12). s is the observation after migration (the one the actor saw).
Storing s_mig separately is ours (J3): M is trained on the states it acts on.
"""
import numpy as np
import torch


class ReplayBuffer:
    FIELDS = ("s", "a", "r", "s2", "done", "phi", "phi2", "s_mig", "mig_label")

    def __init__(self, capacity, n_state=16):
        self.cap = int(capacity)
        self.n = 0
        self.i = 0
        self.s = np.zeros((self.cap, n_state), np.float32)
        self.s2 = np.zeros((self.cap, n_state), np.float32)
        self.s_mig = np.zeros((self.cap, n_state), np.float32)
        self.a = np.zeros(self.cap, np.int64)
        self.r = np.zeros(self.cap, np.float32)
        self.done = np.zeros(self.cap, np.float32)
        self.phi = np.zeros(self.cap, np.float32)
        self.phi2 = np.zeros(self.cap, np.float32)
        self.mig_label = np.zeros(self.cap, np.float32)

    def push(self, s, a, r, s2, done, phi, phi2, s_mig, mig_label):
        i = self.i
        self.s[i], self.a[i], self.r[i], self.s2[i] = s, a, r, s2
        self.done[i], self.phi[i], self.phi2[i] = done, phi, phi2
        self.s_mig[i], self.mig_label[i] = s_mig, mig_label
        self.i = (i + 1) % self.cap
        self.n = min(self.n + 1, self.cap)

    def sample(self, batch, rng, device):
        idx = rng.integers(0, self.n, size=batch)
        return {f: torch.as_tensor(getattr(self, f)[idx], device=device) for f in self.FIELDS}

    def state_dict(self):
        return {f: getattr(self, f)[: self.n].copy() for f in self.FIELDS} | {"i": self.i, "n": self.n}

    def load_state_dict(self, d):
        self.n, self.i = d["n"], d["i"]
        for f in self.FIELDS:
            getattr(self, f)[: self.n] = d[f]
