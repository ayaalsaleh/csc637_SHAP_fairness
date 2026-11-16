"""NG-SAC-M: Nash-guided discrete SAC with learned migration ([9] Sec. 4, Algorithm 1).

  * Actor pi(a|s) over 6 actions (local, servers 1-5).
  * Twin critics Q_i(s, a, Phi), with the Nash potential Phi as 17th input,
    and loss  1/2 sum_i E[(Q_i - y)^2] + lambda E[Phi^2]          ([9] Eq. 8)
  * Shaped reward  r' = r + w (gamma Psi(s') - Psi(s)),  Psi = -Phi  ([9] Eq. 9)
    (computed by the trainer, so reward add-ons can be combined with it)
  * Migration net M(s) trained jointly with BCE, label 1 when the host's
    battery < 30 % or connectivity < 50 %                          ([9] Eq. 12),
    on the pre-migration observation; sampled in training, argmax at evaluation

Note on Eq. 8: Phi(s) comes from the environment and does not depend on any
network weight, so lambda E[Phi^2] adds a constant to the loss and has no
gradient. We keep it, as written in [9], and log it.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .buffer import ReplayBuffer
from .networks import Actor, Critic, MigrationNet


class NGSACM:
    name = "ngsac_m"
    mode = "host"

    def __init__(self, cfg, seed=0, device="cpu", use_migration=True, n_state=16):
        """n_state = observation size: 16 env features ([9] Sec. 4.4) for every method except
        ours_act_q (D18: 19 = 16 + q_I, q_A, q_U); actor, critics, migration net and buffer use it."""
        a = cfg["ngsac"]
        self.n_state = int(n_state)
        self.cfg = a
        self.device = torch.device(device)
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        ha, hc, hm = a["actor_hidden"], a["critic_hidden"], a["mig_hidden"]   # D6
        n = self.n_state
        self.actor = Actor(n, 6, ha).to(self.device)
        self.q1, self.q2 = Critic(n, 6, hc).to(self.device), Critic(n, 6, hc).to(self.device)
        self.q1_t, self.q2_t = Critic(n, 6, hc).to(self.device), Critic(n, 6, hc).to(self.device)
        self.q1_t.load_state_dict(self.q1.state_dict())
        self.q2_t.load_state_dict(self.q2.state_dict())
        self.mig = MigrationNet(n, hm).to(self.device)
        self.use_migration = use_migration
        lr = a["lr"]
        # foreach=True: same Adam math, batched over parameters (ours: faster; Adam was ~20 % of update time)
        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=lr, foreach=True)
        self.opt_critic = torch.optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=lr, foreach=True)
        self.opt_mig = torch.optim.Adam(self.mig.parameters(), lr=lr, foreach=True)
        self.buffer = ReplayBuffer(a["buffer"], n)
        self.greedy = False          # True at evaluation time
        self.updates = 0

    # ------------------------------------------------------------- acting
    def _t(self, x):
        return torch.as_tensor(np.asarray(x, np.float32), device=self.device).unsqueeze(0)

    @torch.no_grad()
    def migrate(self, obs):
        """Migration net decision for this step (the env also migrates if the host is weak).

        Training: sample m ~ M(s) ([9] Algorithm 1 line 7). Evaluation (greedy): argmax.
        """
        if not self.use_migration:
            return False
        logp = self.mig(self._t(obs))
        if self.greedy:
            return bool(logp.argmax(-1).item() == 1)
        return bool(torch.multinomial(logp.exp(), 1).item() == 1)

    @torch.no_grad()
    def act(self, obs, env=None):
        probs, _ = self.actor(self._t(obs))
        if self.greedy:
            return int(probs.argmax(-1).item())
        return int(torch.multinomial(probs, 1).item())

    # ----------------------------------------------------------- learning
    def phi_in(self, phi):
        return phi * self.cfg["phi_scale"]

    def update(self):
        c = self.cfg
        b = self.buffer.sample(c["batch"], self.rng, self.device)
        s, a, r, s2, d = b["s"], b["a"], b["r"], b["s2"], b["done"]
        phi, phi2 = self.phi_in(b["phi"]), self.phi_in(b["phi2"])
        gamma, alpha = c["gamma"], c["alpha"]

        with torch.no_grad():
            p2, logp2 = self.actor(s2)
            q_t = torch.min(self.q1_t(s2, phi2), self.q2_t(s2, phi2))
            v2 = (p2 * (q_t - alpha * logp2)).sum(-1)
            y = r + gamma * (1 - d) * v2

        q1 = self.q1(s, phi).gather(1, a[:, None]).squeeze(1)
        q2 = self.q2(s, phi).gather(1, a[:, None]).squeeze(1)
        nash_reg = c["nash_lambda"] * (b["phi"] ** 2).mean()   # constant; see module note
        critic_loss = 0.5 * (F.mse_loss(q1, y) + F.mse_loss(q2, y)) + nash_reg
        self.opt_critic.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(list(self.q1.parameters()) + list(self.q2.parameters()),
                                       c["clip_critic"])
        self.opt_critic.step()

        p, logp = self.actor(s)
        with torch.no_grad():
            q_min = torch.min(self.q1(s, phi), self.q2(s, phi))
        actor_loss = (p * (alpha * logp - q_min)).sum(-1).mean()
        self.opt_actor.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), c["clip_actor"])
        self.opt_actor.step()

        mig_loss = torch.tensor(0.0)
        if self.use_migration:
            # [9] Eq. 12 on the pre-migration observation M decided on (J3)
            mig_loss = F.nll_loss(self.mig(b["s_mig"]), b["mig_label"].long())
            self.opt_mig.zero_grad()
            mig_loss.backward()
            self.opt_mig.step()

        tau = c["tau"]
        with torch.no_grad():
            for net, tgt in ((self.q1, self.q1_t), (self.q2, self.q2_t)):
                for p_, pt in zip(net.parameters(), tgt.parameters()):
                    pt.mul_(1 - tau).add_(tau * p_)
        self.updates += 1
        return {"critic_loss": critic_loss.item(), "actor_loss": actor_loss.item(),
                "mig_loss": mig_loss.item(), "q_mean": q1.mean().item(),
                "entropy": (-(p * logp).sum(-1).mean()).item()}

    # ------------------------------------------------------------- saving
    def state_dict(self, with_buffer=True):
        d = {k: getattr(self, k).state_dict() for k in
             ("actor", "q1", "q2", "q1_t", "q2_t", "mig", "opt_actor", "opt_critic", "opt_mig")}
        d["updates"] = self.updates
        d["rng"] = self.rng.bit_generator.state
        # torch RNG drives action sampling (multinomial); saved so --resume
        # continues the same random stream as an uninterrupted run (ours, rule 4)
        d["torch_rng"] = torch.get_rng_state()
        if self.device.type == "cuda":
            # only the GPU this agent runs on (ours, Step 2d): a checkpoint from a 2-GPU
            # machine (Kaggle T4 x2) must also resume on a 1-GPU machine (P100) or a CPU
            d["cuda_rng"] = torch.cuda.get_rng_state(self.device)
        if with_buffer:
            d["buffer"] = self.buffer.state_dict()
        return d

    def load_state_dict(self, d):
        for k in ("actor", "q1", "q2", "q1_t", "q2_t", "mig", "opt_actor", "opt_critic", "opt_mig"):
            getattr(self, k).load_state_dict(d[k])
        for opt in (self.opt_actor, self.opt_critic, self.opt_mig):
            for g in opt.param_groups:      # checkpoints from before Step 2c saved foreach=None
                g["foreach"] = True
        self.updates = d["updates"]
        self.rng.bit_generator.state = d["rng"]
        if "torch_rng" in d:
            torch.set_rng_state(d["torch_rng"].cpu())
        # map_location moves the saved RNG states to self.device, but torch needs them as
        # CPU byte tensors (ours, Step 2d). On a CPU machine the CUDA state is ignored.
        if "cuda_rng" in d and self.device.type == "cuda":
            state = d["cuda_rng"]
            state = state[0] if isinstance(state, (list, tuple)) else state   # old format: all GPUs
            torch.cuda.set_rng_state(state.cpu(), self.device)
        if "buffer" in d:
            self.buffer.load_state_dict(d["buffer"])

    def save(self, path, with_buffer=True):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(with_buffer), path)

    def load(self, path):
        """Loads a model.pt or ckpt.pt saved on any device (GPU -> CPU works via map_location)."""
        self.load_state_dict(torch.load(path, map_location=self.device, weights_only=False))
