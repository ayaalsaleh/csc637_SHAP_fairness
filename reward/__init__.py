"""Reward add-ons: optional terms added to NG-SAC-M's shaped reward r' (plan section 16, reward/).

An add-on is any callable  addon(rec, scenario) -> float  that experiments/train.py
calls once per step, at the step the message is handled. `rec` is the env's step
record (class, on_time, delivered, latency, s_<feature> state features, ...) and
`scenario` is the episode's scenario name. Add-ons may keep internal state (e.g. a
running on-time share per class for Step C). No add-on (None) = plain NG-SAC-M.

Registered: static_penalty (plan section 13.2, D4); ours = F_SHAP and the ablations
v1 (constant feature factor), v2 (one random feature), v3 (all 16 features equally
weighted) (plan section 12-13, Step C, D12; reward/shap_reward.py); ours_ctrl = ours with F*_k
from the server-load features only (D13); ours_act, ours_act_lag, v1_act, v2_act = the
action-aware correction and its ablations (D15, D16; reward/act_reward.py); ours_act_q (D18) and
ours_act_q_con (D19: + energy cost with a dual-ascent lambda_s). Add-ons with state
have state_dict()/load_state_dict(), saved in meta.json with each checkpoint.
"""
from reward.act_reward import ACT_VARIANTS, factory_act
from reward.shap_reward import ALL_VARIANTS, factory
from reward.static_penalty import StaticPenalty

# method name -> factory(cfg, beta) returning the add-on; methods not listed have none
ADDONS = {"static_penalty": StaticPenalty.from_config, **{v: factory(v) for v in ALL_VARIANTS},
          **{v: factory_act(v) for v in ACT_VARIANTS}}                     # D15, D16
TAKES_ETA = ("ours_act_lag", "ours_act_q_con")                             # D16, D19: --eta


def make_addon(method, cfg, beta=None, eta=None):
    """Add-on for `method`, or None (NG-SAC-M: reward unchanged). eta only for ours_act_lag (D16)
    and ours_act_q_con (D19)."""
    factory = ADDONS.get(method)
    if factory is None:
        return None
    return factory(cfg, beta, eta) if method in TAKES_ETA else factory(cfg, beta)
