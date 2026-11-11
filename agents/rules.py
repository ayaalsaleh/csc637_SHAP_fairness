"""Training-free baselines ([9] Sec. 5.3).

Both run in "random" handling mode (no migration).
"""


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


BASELINES = {p.name: p for p in (NoOffloading, PriorityRule)}
