"""Small MLPs for NG-SAC-M. Hidden sizes come from configs/default.yaml (D6):
actor 16-256-256-128-6 and migration net 16-64-32-2 ([9] Sec. 4.4),
critics 17-256-256-6 (ours; [9] does not give the critic size).

Each hidden layer is Linear -> ReLU -> LayerNorm: "All hidden layers use ReLU
activation followed by layer normalization" ([9] Sec. 5.2).
"""
import torch
from torch import nn


def mlp(n_in, n_out, hidden=(256, 256)):
    """hidden = list of hidden layer widths."""
    mods, d = [], n_in
    for h in hidden:
        mods += [nn.Linear(d, h), nn.ReLU(), nn.LayerNorm(h)]   # order: [9] Sec. 5.2
        d = h
    mods.append(nn.Linear(d, n_out))
    return nn.Sequential(*mods)


class Actor(nn.Module):
    """pi(a | s): softmax over the 6 offloading actions."""

    def __init__(self, n_state=16, n_action=6, hidden=(256, 256, 128)):
        super().__init__()
        self.net = mlp(n_state, n_action, hidden)

    def forward(self, s):
        logits = self.net(s)
        return torch.softmax(logits, -1), torch.log_softmax(logits, -1)


class Critic(nn.Module):
    """Q(s, ., Phi): one Q-value per action; Phi is the 17th input ([9] Sec. 4.3)."""

    def __init__(self, n_state=16, n_action=6, hidden=(256, 256)):
        super().__init__()
        self.net = mlp(n_state + 1, n_action, hidden)

    def forward(self, s, phi):
        return self.net(torch.cat([s, phi.unsqueeze(-1)], -1))


class MigrationNet(nn.Module):
    """M(s): 2 outputs (stay, migrate), trained with BCE ([9] Eq. 12)."""

    def __init__(self, n_state=16, hidden=(64, 32)):
        super().__init__()
        self.net = mlp(n_state, 2, hidden)

    def forward(self, s):
        return torch.log_softmax(self.net(s), -1)
