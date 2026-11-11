"""Run a policy for full shifts and collect one log row per message."""
import pandas as pd

from env import HospitalEnv, load_config

SCENARIOS = ("Normal", "FluOutbreak", "COVIDWave", "MassCasualty")
EVAL_SEEDS = tuple(range(42, 72))  # 30 evaluation runs ([9] Sec. 5.2)


def run_shift(env, policy, seed, scenario):
    obs, _ = env.reset(seed=seed, options={"scenario": scenario})
    rows, done = [], False
    while not done:
        if env.mode == "host" and hasattr(policy, "migrate"):
            obs = env.pre_step(policy.migrate(obs))
        a = policy.act(obs, env)
        obs, _, done, _, rec = env.step(a)
        rows.append(rec)
    return rows


def evaluate(policy, scenarios=SCENARIOS, seeds=EVAL_SEEDS, cfg=None, train_seed=0):
    """Logs for `policy` over scenarios x seeds, as one DataFrame."""
    cfg = cfg or load_config()
    env = HospitalEnv(cfg, mode=policy.mode)
    rows = []
    for sc in scenarios:
        for run, s in enumerate(seeds):
            for r in run_shift(env, policy, s, sc):
                r.update(method=policy.name, seed=train_seed, scenario=sc, run=run, eval_seed=s)
                rows.append(r)
    return pd.DataFrame(rows)
