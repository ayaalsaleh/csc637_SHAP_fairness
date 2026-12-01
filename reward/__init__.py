"""Reward add-ons: optional terms added to NG-SAC-M's shaped reward r'.

An add-on is a callable  addon(rec, scenario) -> float  that experiments/train.py calls once per
step, when the message is handled. `rec` is the env's step record (class, on_time, action,
s_<feature> state features, ...) and `scenario` is the episode's scenario. Add-ons with state
have state_dict()/load_state_dict(), saved in meta.json with each checkpoint.

  static_penalty  fixed penalty per late message (reward/static_penalty.py)
  ours_act        SHAP-guided reward adjustment, Eq. (10) (reward/act_reward.py)
  ours, ours_ctrl earlier SHAP-guided terms (reward/shap_reward.py)
No add-on (None) = plain NG-SAC-M.
"""
from reward.act_reward import ActReward
from reward.shap_reward import VARIANTS, factory
from reward.static_penalty import StaticPenalty

# method name -> factory(cfg, beta) returning the add-on; methods not listed have none
ADDONS = {"static_penalty": StaticPenalty.from_config, "ours_act": ActReward.from_config,
          **{v: factory(v) for v in VARIANTS}}


def make_addon(method, cfg, beta=None):
    """Add-on for `method`, or None (NG-SAC-M: reward unchanged)."""
    factory_ = ADDONS.get(method)
    return None if factory_ is None else factory_(cfg, beta)
