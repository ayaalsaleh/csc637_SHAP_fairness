"""Step 0b / 2e: fit the base latencies l_loc and l_off (plan 12.6, decision D2).

[9] gives latency factors but no latency formula, so the two base latencies
are fitted in the Normal scenario ([9] Table 6):
  1. l_loc so that No Offloading has a mean latency of 0.834 s;
  2. l_off so that a training-free NG-SAC-M proxy (agents.rules.NGSACProxy:
     11.3 % local, 88.7 % offloaded to a uniformly drawn server) has a mean
     latency of 0.62 s.
D2 revised in Step 2e (approved by Aya, Nov 11): l_off was first fitted on
the priority rule's 0.768 s. The priority rule offloads only ~20 %, so that
fit made heavy offloading slow (30-episode NG-SAC-M: 0.89 s, MDR 0.35), while
[9]'s NG-SAC-M offloads 88.7 % at 0.62 s. The priority rule's latency is now
a reported check, not a target.
Mean latency is over delivered messages.
Output: results/latency_calibration.json (load_config() picks it up).
Base setting only (Step 2g): the sev setting fits l_loc, l_off and severity_a jointly with
experiments/calibrate_severity.py; this script refuses a config with severity_a != 0.

Run:  python -m experiments.calibrate_latency [--config configs/default.yaml]
"""
import argparse
import json

from scipy.optimize import brentq

from agents import NGSACProxy, NoOffloading, PriorityRule
from env.config import load_config, results_dir
from experiments.runner import evaluate

TARGET_NO_OFFLOAD = 0.834   # [9] Table 6, No Offloading
TARGET_NGSAC = 0.62         # [9] Table 6, NG-SAC-M (fit target since Step 2e)
CHECK_PRIORITY = 0.768      # [9] Table 6, priority rule (check only)
CAL_SEEDS = tuple(range(1000, 1010))  # separate from evaluation seeds


def mean_latency(policy, cfg):
    df = evaluate(policy, scenarios=("Normal",), seeds=CAL_SEEDS, cfg=cfg)
    return df.loc[df["delivered"], "latency"].mean()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="default configs/default.yaml (base setting; ours, Step 2g)")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if cfg["patients"].get("severity_a", 0.0) != 0:
        raise SystemExit("severity_a != 0: use python -m experiments.calibrate_severity --config "
                         f"{args.config} (joint fit of l_loc, l_off and a, D10)")
    res = results_dir(cfg)

    def f_loc(x):
        cfg["latency"]["l_loc"] = x
        return mean_latency(NoOffloading(), cfg) - TARGET_NO_OFFLOAD

    l_loc = brentq(f_loc, 0.1, 5.0, xtol=1e-4)
    cfg["latency"]["l_loc"] = l_loc
    lat_no = mean_latency(NoOffloading(), cfg)
    print(f"l_loc = {l_loc:.4f} s  ->  No Offloading latency {lat_no:.3f} s "
          f"(target {TARGET_NO_OFFLOAD})")

    def f_off(x):
        cfg["latency"]["l_off"] = x
        # fresh proxy each call: identical draws, so f_off is deterministic in x
        return mean_latency(NGSACProxy(), cfg) - TARGET_NGSAC

    l_off = brentq(f_off, 0.01, 5.0, xtol=1e-4)
    cfg["latency"]["l_off"] = l_off
    lat_proxy = mean_latency(NGSACProxy(), cfg)
    lat_prio = mean_latency(PriorityRule(), cfg)
    print(f"l_off = {l_off:.4f} s  ->  NG-SAC-M proxy latency {lat_proxy:.3f} s "
          f"(target {TARGET_NGSAC})")
    print(f"Check: priority rule latency {lat_prio:.3f} s ([9]: {CHECK_PRIORITY})")

    res.mkdir(parents=True, exist_ok=True)
    out = {"l_loc": l_loc, "l_off": l_off,
           "targets": {"no_offloading": TARGET_NO_OFFLOAD, "ngsac_proxy": TARGET_NGSAC},
           "checks": {"priority_rule": {"ours": lat_prio, "ref_9": CHECK_PRIORITY}},
           "fitted": {"no_offloading": lat_no, "ngsac_proxy": lat_proxy},
           "proxy": {"p_local": NGSACProxy.P_LOCAL, "servers": "uniform", "seed": 0},
           "decision": "D2 revised in Step 2e (2026-11-11)",
           "seeds": list(CAL_SEEDS), "scenario": "Normal"}
    (res / "latency_calibration.json").write_text(json.dumps(out, indent=2))
    print(f"Saved {res / 'latency_calibration.json'}")


if __name__ == "__main__":
    main()
