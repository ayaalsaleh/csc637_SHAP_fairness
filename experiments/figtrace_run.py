"""Message-level logs of NG-SAC-M and SGDS-final for the "inside a shift" figure (ours, Nov 21: sgds_run saves
only per-shift summaries, so the per-message routing and per-step override flags needed for that figure are
re-created here with the SAME code path as experiments.sgds_run; D20).

No training, no tuning: NG-SAC-M seed 0 (frozen) with the shield off and with SGDS-final (configs/sev.yaml
sgds: settings, chosen on validation), test2 seeds 200-229 x 4 scenarios. Consistency check: the per-shift
D_k recomputed from these logs are compared with results/sev/sgds/per_run_test2_r30_final.csv (seed 0).

  python -m experiments.figtrace_run            # ~4-5 min on a laptop CPU
Output: results/sev/figures/final/data/trace_seed0_test2.parquet (one row per message) + trace_check.json
"""
import argparse
import json
import time

import numpy as np
import pandas as pd

from env import load_config
from env.hospital_env import HospitalEnv
from experiments.runner import SPLITS, SCENARIOS, run_shift
from experiments.sgds_run import CONFIG, load_agent, load_inputs, make_policy, paths, shield_settings
from fairness.metrics import CLASSES

KEEP = ["step", "class", "action", "latency", "energy", "delivered", "on_time"]


class OverrideFlag:
    """Thin wrapper (ours): forwards every runner hook to an SGDSPolicy and records, per message, whether
    the shield changed the base action (stats['overrides'] counter before/after act)."""

    def __init__(self, pol):
        self.pol, self.mode, self.name, self.flags = pol, pol.mode, pol.name, []

    def __getattr__(self, k):
        return getattr(self.pol, k)

    def act(self, obs, env=None):
        before = self.pol.stats["overrides"]
        a = self.pol.act(obs, env)
        self.flags.append(self.pol.stats["overrides"] > before)
        return a


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=0, help="NG-SAC-M training seed (base policy)")
    ap.add_argument("--runs", type=int, default=30, help="test2 shifts per scenario (seeds 200-229)")
    args = ap.parse_args(argv)
    cfg = load_config(CONFIG)
    sev, sgds_dir = paths(cfg)
    out = sev / "figures" / "final" / "data"
    out.mkdir(parents=True, exist_ok=True)
    inp = load_inputs(cfg)
    st = shield_settings(argparse.Namespace(), cfg)
    base, _ = load_agent(cfg, sev / "runs" / f"ngsac_m_seed{args.seed}")
    env = HospitalEnv(cfg, mode="host")
    seeds = SPLITS["test2"][: args.runs]
    rows, t0 = [], time.time()
    for variant, label in (("off", "NG-SAC-M"), ("final", "SGDS-final")):
        pol = OverrideFlag(make_policy(base, inp, cfg, variant, **st))
        for sc in SCENARIOS:
            for run, s in enumerate(seeds):
                pol.flags = []
                recs = run_shift(env, pol, s, sc)
                for r, f in zip(recs, pol.flags):
                    rows.append({"method": label, "scenario": sc, "run": run, "eval_seed": s,
                                 **{k: r[k] for k in KEEP}, "override": bool(f)})
            print(f"  {label} {sc} done ({time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(out / f"trace_seed{args.seed}_test2.parquet", index=False)

    # consistency with the saved test2 per-run file (same base seed, same shifts)
    pr = pd.read_csv(sgds_dir / "per_run_test2_r30_final.csv")
    pr = pr[(pr["seed"] == args.seed) & pr["method"].isin(["NG-SAC-M", "SGDS-final"]) & (pr["run"] < args.runs)]
    mine = (df.groupby(["method", "scenario", "run"])
              .apply(lambda g: pd.Series({f"D_{k[0]}": g.loc[g["class"] == k, "on_time"].mean() for k in CLASSES}))
              .reset_index())
    m = mine.merge(pr, on=["method", "scenario", "run"], suffixes=("", "_saved"))
    diff = max(float(np.abs(m[f"D_{k[0]}"] - m[f"D_{k[0]}_saved"]).max()) for k in CLASSES)
    check = {"n_shifts_compared": int(len(m)), "max_abs_diff_D_k": diff, "seconds": round(time.time() - t0, 1)}
    (out / "trace_check.json").write_text(json.dumps(check, indent=2))
    print(check)


if __name__ == "__main__":
    main()
