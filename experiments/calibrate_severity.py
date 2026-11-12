"""Step 2g: joint calibration of severity_a, l_loc and l_off for the sev setting (D10, D2).

Why (ours, approved by Aya and Nakhoul, Nov 12): in the base env, NG-SAC-M is class-blind
(D_I = D_A = D_U, about 0.80), while [9] reports MDR 72.8 % but Urgent MDR 39.7 %
(Table 13). [9] does not say why. As for latency (D2), we calibrate to the published
result: message complexity grows with severity, c = U(0.5, 1.5) x (1 + a x HSS) (D10).

Three numbers fitted to three [9] targets (Normal scenario, calibration seeds 1000-1009):
  l_loc : No Offloading mean latency = 0.834 s                      [9] Table 6
  l_off : NG-SAC-M proxy (11.3 % local, uniform servers) = 0.62 s   [9] Table 6
  a     : proxy Urgent on-time rate = 39.7 %                         [9] Table 13
[9] reports only overall MDR and Urgent MDR, so Alert and Informative are outputs of
our model, never fit targets. Everything else below is a reported check.

Method (ours). In the "random" handling mode (no migration) latency is exactly linear in
l_loc (local: l_loc c / cpu) and in l_off (offloaded: l_off c lambda_j (1 + 0.2 n_j) plus
queueing, also proportional to l_off), and server loads and delivery do not depend on
latency. So for a given a, one run of each policy with l_loc = l_off = 1 gives every
message's latency for any (l_loc, l_off). For each a we then solve l_loc and l_off
exactly (the two latency targets) and compute the proxy's Urgent on-time rate; a is
found by root-finding (brentq) on that rate. This is the alternating fit of the step
prompt with the two inner fits solved in closed form. The result is then checked with
ordinary runs at the fitted values; if any of the three targets is off by more than
0.005 the script says which and stops without saving.
Rates here are pooled over the messages of the 10 calibration shifts (ours: smoother than
per-run means for a root-finder; the summaries of run_baselines use per-run means).

Output: results/sev/latency_calibration.json (load_config(configs/sev.yaml) applies a,
l_loc and l_off from it). Never writes the base results/latency_calibration.json.

Step 2h: the same fit is run for configs/sev_offload.yaml (patients.severity_scope = offload:
the factor scales offloaded complexity only, so No Offloading's latency and l_loc no longer
depend on a). The scope is saved in the JSON; load_config refuses a mismatch.

Run:  python -m experiments.calibrate_severity --config configs/sev.yaml      (about 1-2 min)
"""
import argparse
import copy
import json

import numpy as np
from scipy.optimize import brentq

from agents import NGSACProxy, NoOffloading, PriorityRule
from env.config import load_config, results_dir
from experiments.runner import SCENARIOS, evaluate

TARGET_NO_OFFLOAD = 0.834   # [9] Table 6, No Offloading latency (s)
TARGET_NGSAC = 0.62         # [9] Table 6, NG-SAC-M latency (s)
TARGET_URGENT = 0.397       # [9] Table 13, NG-SAC-M Urgent MDR, 8-hour shift
TOL = 0.005                 # step prompt: all three within about 0.005
CAL_SEEDS = tuple(range(1000, 1010))   # same calibration seeds as calibrate_latency
A_MAX = 50.0                # search limit for a (ours)
# reported checks, never fitted ([9] Tables 6, 13, 15)
REF = {"ngsac_mdr": 0.728, "ngsac_urgent_other": (0.386, 0.404),
       "priority": {"latency": 0.768, "MDR": 0.424, "Urgent": 0.765},
       "no_offloading": {"MDR": 0.319, "Urgent": 0.338}}


def unit_runs(cfg, a, scenario="Normal"):
    """Logs of No Offloading and the proxy at severity a with l_loc = l_off = 1 (unit latencies)."""
    c = copy.deepcopy(cfg)
    c["patients"]["severity_a"] = a
    c["latency"]["l_loc"] = c["latency"]["l_off"] = 1.0
    no = evaluate(NoOffloading(), scenarios=(scenario,), seeds=CAL_SEEDS, cfg=c)
    px = evaluate(NGSACProxy(), scenarios=(scenario,), seeds=CAL_SEEDS, cfg=c)  # fresh proxy: same draws
    return no, px


def solve(no, px, tau):
    """Exact l_loc, l_off for the two latency targets from unit-latency logs, and the proxy's
    Urgent on-time rate at those values (latency is linear in l_loc / l_off; see docstring)."""
    l_loc = TARGET_NO_OFFLOAD / no.loc[no["delivered"], "latency"].mean()
    d = px[px["delivered"]]
    loc = d["action"] == 0
    # mean latency = (l_loc * sum_local + l_off * sum_offloaded) / n_delivered = target
    l_off = (TARGET_NGSAC * len(d) - l_loc * d.loc[loc, "latency"].sum()) / d.loc[~loc, "latency"].sum()
    lat = np.where(px["action"] == 0, l_loc, l_off) * px["latency"]
    on_time = px["delivered"] & (lat < tau)
    urg = px["class"] == "Urgent"
    return l_loc, l_off, float(on_time[urg].mean())


def fit_at(cfg, a):
    """(l_loc, l_off, proxy Urgent on-time rate) at severity a."""
    return solve(*unit_runs(cfg, a), cfg["shift"]["tau_max"])


def rates(df):
    """Pooled MDR, D_I, D_A, D_U and mean latency (delivered) of one log."""
    out = {"MDR": float(df["on_time"].mean()),
           "latency": float(df.loc[df["delivered"], "latency"].mean())}
    for k in ("Informative", "Alert", "Urgent"):
        out[f"D_{k[0]}"] = float(df.loc[df["class"] == k, "on_time"].mean())
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/sev.yaml", help="a non-base setting (default configs/sev.yaml)")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if cfg.get("setting", "base") == "base":
        raise SystemExit("calibrate_severity is for a non-base setting (e.g. --config configs/sev.yaml); "
                         "the base calibration is experiments.calibrate_latency")
    out_dir = results_dir(cfg)

    # coarse scan, printed so the shape of Urgent(a) is visible (ours)
    print("a       l_loc    l_off    proxy Urgent on-time (Normal)")
    scan = {}
    for a in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0):
        scan[a] = fit_at(cfg, a)
        print(f"{a:<7g} {scan[a][0]:.4f}   {scan[a][1]:.4f}   {scan[a][2]:.3f}")
    if scan[0.0][2] < TARGET_URGENT:
        raise SystemExit(f"Urgent on-time is already {scan[0.0][2]:.3f} < {TARGET_URGENT} at a = 0; "
                         "a >= 0 cannot raise it. Not saved.")
    hi = 8.0
    while fit_at(cfg, hi)[2] > TARGET_URGENT:
        if hi >= A_MAX:
            raise SystemExit(f"Urgent on-time stays above {TARGET_URGENT} up to a = {A_MAX} "
                             "(l_off shrinks as a grows). Not saved.")
        hi = min(2 * hi, A_MAX)
    lo = max(a for a, v in scan.items() if v[2] > TARGET_URGENT and a < hi)
    a = brentq(lambda x: fit_at(cfg, x)[2] - TARGET_URGENT, lo, hi, xtol=1e-4)
    l_loc, l_off, _ = fit_at(cfg, a)

    # verification with ordinary runs at the fitted values (no linearity shortcut)
    cfg["patients"]["severity_a"], cfg["latency"]["l_loc"], cfg["latency"]["l_off"] = a, l_loc, l_off
    run = lambda pol, sc="Normal": rates(evaluate(pol, scenarios=(sc,), seeds=CAL_SEEDS, cfg=cfg))
    no, px, prio = run(NoOffloading()), run(NGSACProxy()), run(PriorityRule())
    fitted = {"no_offloading_latency": no["latency"], "proxy_latency": px["latency"],
              "proxy_urgent": px["D_U"]}
    targets = {"no_offloading_latency": TARGET_NO_OFFLOAD, "proxy_latency": TARGET_NGSAC,
               "proxy_urgent": TARGET_URGENT}
    print(f"\nFitted: a = {a:.4f}, l_loc = {l_loc:.4f} s, l_off = {l_off:.4f} s")
    bad = []
    for k, t in targets.items():
        ok = abs(fitted[k] - t) <= TOL
        bad += [] if ok else [k]
        print(f"  {k:<24s} {fitted[k]:.4f}  (target {t}, {'ok' if ok else 'OFF BY MORE THAN 0.005'})")
    if bad:
        raise SystemExit(f"Targets not met within {TOL}: {bad}. The proxy Urgent rate moves in steps of "
                         "1 / (number of Urgent calibration messages). Not saved.")

    other = {sc: run(NGSACProxy(), sc) for sc in SCENARIOS if sc != "Normal"}
    checks = {
        "proxy_normal": {"ours": px, "ref_9": {"MDR": REF["ngsac_mdr"], "Urgent": TARGET_URGENT},
                         "note": "Alert and Informative are ours, not reported in [9]"},
        "proxy_other_scenarios_urgent": {"ours": {sc: v["D_U"] for sc, v in other.items()},
                                         "ours_full": other, "ref_9_range": list(REF["ngsac_urgent_other"])},
        "priority_rule_normal": {"ours": prio, "ref_9": REF["priority"]},
        "no_offloading_normal": {"ours": no, "ref_9": REF["no_offloading"]},
    }
    print("\nChecks (not fitted; calibration seeds 1000-1009, pooled rates):")
    print(f"  proxy Normal: MDR {px['MDR']:.3f} ([9] {REF['ngsac_mdr']}); D_I {px['D_I']:.3f}, "
          f"D_A {px['D_A']:.3f} (ours, not in [9]); D_U {px['D_U']:.3f}")
    for sc, v in other.items():
        print(f"  proxy {sc}: D_U {v['D_U']:.3f} ([9] Table 15: 0.386-0.404); MDR {v['MDR']:.3f}; "
              f"D_I {v['D_I']:.3f}; D_A {v['D_A']:.3f}; latency {v['latency']:.3f} s")
    print(f"  priority rule Normal: latency {prio['latency']:.3f} s / MDR {prio['MDR']:.3f} / "
          f"Urgent {prio['D_U']:.3f} ([9] 0.768 / 0.424 / 0.765)")
    print(f"  No Offloading Normal: MDR {no['MDR']:.3f} / Urgent {no['D_U']:.3f} ([9] 0.319 / 0.338); "
          f"latency {no['latency']:.3f} s")

    out_dir.mkdir(parents=True, exist_ok=True)
    out = {"setting": cfg["setting"], "severity_scope": cfg["patients"]["severity_scope"],  # Step 2h
           "severity_a": a, "l_loc": l_loc, "l_off": l_off,
           "targets": targets, "fitted": fitted, "tol": TOL, "checks": checks,
           "scan": {f"{k:g}": {"l_loc": v[0], "l_off": v[1], "proxy_urgent": v[2]} for k, v in scan.items()},
           "proxy": {"p_local": NGSACProxy.P_LOCAL, "servers": "uniform", "seed": 0},
           "formula": "c = U(0.5, 1.5) x (1 + a x HSS)",
           "decision": "D10 (Step 2g, 2026-11-12); D2 targets unchanged",
           "seeds": list(CAL_SEEDS), "scenario": "Normal", "rates": "pooled over messages"}
    path = out_dir / "latency_calibration.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"Saved {path}")
    return out


if __name__ == "__main__":
    main()
