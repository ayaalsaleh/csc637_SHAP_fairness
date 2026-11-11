"""Reward add-ons: optional terms added to NG-SAC-M's shaped reward r' (plan section 16, reward/).

An add-on is any callable  addon(rec, scenario) -> float  that experiments/train.py
calls once per step, at the step the message is handled. `rec` is the env's step
record (class, on_time, delivered, latency, s_<feature> state features, ...) and
`scenario` is the episode's scenario name. Add-ons may keep internal state (e.g. a
running on-time share per class for Step C). No add-on (None) = plain NG-SAC-M.

Registered so far: static_penalty (plan section 13.2, D4). Step C (F_SHAP) and the
ablations V1-V3 will be registered here too.
"""
from reward.static_penalty import StaticPenalty

# method name -> factory(cfg, beta) returning the add-on; methods not listed have none
ADDONS = {"static_penalty": StaticPenalty.from_config}


def make_addon(method, cfg, beta=None):
    """Add-on for `method`, or None (NG-SAC-M: reward unchanged)."""
    factory = ADDONS.get(method)
    return None if factory is None else factory(cfg, beta)
