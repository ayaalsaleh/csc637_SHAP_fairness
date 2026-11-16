"""Run a policy for full shifts and collect one log row per message."""
import pandas as pd

from env import HospitalEnv, load_config

SCENARIOS = ("Normal", "FluOutbreak", "COVIDWave", "MassCasualty")
EVAL_SEEDS = tuple(range(42, 72))  # 30 evaluation runs ([9] Sec. 5.2)
VAL_SEEDS = tuple(range(100, 110))  # 10 validation runs, for beta selection only (plan section 13)
# D15/D16 (Nov 16): fresh test set for the final comparison after the revision that followed the
# Step 4 results on the eval split (42-71, unchanged)
TEST2_SEEDS = tuple(range(200, 230))
SPLITS = {"eval": EVAL_SEEDS, "validation": VAL_SEEDS, "test2": TEST2_SEEDS}
SUFFIX = {"eval": "", "validation": "_val", "test2": "_test2"}


def split_suffix(split):
    """File-name suffix of a split (ours, Step 2f): "" for eval (unchanged names), "_val" for
    validation, "_test2" for test2 (D15/D16)."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; use one of {list(SPLITS)}")
    return SUFFIX[split]


def log_name(run, scenario, split="eval", tag=None):
    """Parquet log name (ours, Step 2f): <run>[_<tag>]_<scenario>[_val].parquet, e.g.
    ngsac_m_seed0_Normal.parquet, ngsac_m_seed0_ep150_Normal.parquet, priority_rule_seed0_Normal_val.parquet.
    Snapshot tags sit between run and scenario so experiments.theta's strict name match skips them."""
    return f"{run}{'_' + tag if tag else ''}_{scenario}{split_suffix(split)}.parquet"


def summary_name(stem, split="eval", tag=None):
    """Summary CSV name (ours, Step 2f): eval_summary.csv, eval_summary_ep150.csv, eval_summary_val.csv, ..."""
    return f"{stem}{'_' + tag if tag else ''}{split_suffix(split)}.csv"


def run_shift(env, policy, seed, scenario):
    """One shift. Optional policy hooks (D18, ours_act_q; agents/q_obs.QObsPolicy): start_shift(scenario)
    before the first message, observe(rec) after each step. Policies without them run as before."""
    obs, _ = env.reset(seed=seed, options={"scenario": scenario})
    if hasattr(policy, "start_shift"):
        policy.start_shift(scenario)
    rows, done = [], False
    while not done:
        if env.mode == "host" and hasattr(policy, "migrate"):
            obs = env.pre_step(policy.migrate(obs))
        a = policy.act(obs, env)
        obs, _, done, _, rec = env.step(a)
        if hasattr(policy, "observe"):
            policy.observe(rec)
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
