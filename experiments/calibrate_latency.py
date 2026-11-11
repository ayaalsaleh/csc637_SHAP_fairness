"""Step 0b: fit the base latencies l_loc and l_off (plan 12.6, decision D2).

[9] gives latency factors but no latency formula, so the two base latencies
are fitted on the two training-free baselines in the Normal scenario
([9] Table 6):
  1. l_loc so that No Offloading has a mean latency of 0.834 s;
  2. l_off so that the priority rule has a mean latency of 0.768 s.
Mean latency is over delivered messages. NG-SAC-M's 0.62 s is kept as a
check after training, not used for fitting.
Output: results/latency_calibration.json (load_config() picks it up).

Run:  python -m experiments.calibrate_latency
"""
import json

from scipy.optimize import brentq

from agents import NoOffloading, PriorityRule
from env.config import RESULTS, load_config
from experiments.runner import evaluate

TARGET_NO_OFFLOAD = 0.834
TARGET_PRIORITY = 0.768
CAL_SEEDS = tuple(range(1000, 1010))  # separate from evaluation seeds


def mean_latency(policy, cfg):
    df = evaluate(policy, scenarios=("Normal",), seeds=CAL_SEEDS, cfg=cfg)
    return df.loc[df["delivered"], "latency"].mean()


def main():
    cfg = load_config()

    def f_loc(x):
        cfg["latency"]["l_loc"] = x
        return mean_latency(NoOffloading(), cfg) - TARGET_NO_OFFLOAD

    l_loc = brentq(f_loc, 0.1, 5.0, xtol=1e-4)
    cfg["latency"]["l_loc"] = l_loc
    print(f"l_loc = {l_loc:.4f} s  ->  No Offloading latency "
          f"{mean_latency(NoOffloading(), cfg):.3f} s (target {TARGET_NO_OFFLOAD})")

    def f_off(x):
        cfg["latency"]["l_off"] = x
        return mean_latency(PriorityRule(), cfg) - TARGET_PRIORITY

    l_off = brentq(f_off, 0.01, 5.0, xtol=1e-4)
    cfg["latency"]["l_off"] = l_off
    print(f"l_off = {l_off:.4f} s  ->  Priority rule latency "
          f"{mean_latency(PriorityRule(), cfg):.3f} s (target {TARGET_PRIORITY})")

    RESULTS.mkdir(exist_ok=True)
    out = {"l_loc": l_loc, "l_off": l_off,
           "targets": {"no_offloading": TARGET_NO_OFFLOAD, "priority_rule": TARGET_PRIORITY},
           "seeds": list(CAL_SEEDS), "scenario": "Normal"}
    (RESULTS / "latency_calibration.json").write_text(json.dumps(out, indent=2))
    print(f"Saved {RESULTS / 'latency_calibration.json'}")


if __name__ == "__main__":
    main()
