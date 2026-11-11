"""Step 0a: find the condition mix of each scenario (plan 12.1).

[9] Table 4 gives, per scenario, the share of Urgent and Alert messages and
the share of Normal-condition patients, but not the mix of the 7 abnormal
conditions. We pick that mix so the generated class shares match the
targets:
  1. estimate P(class | condition) from 100,000 simulated messages each;
  2. solve for the condition weights that match the class shares, staying
     close to a uniform abnormal mix and to the Normal-patient share of
     Table 4 (raised only when the class shares are otherwise unreachable);
  3. round to whole patients (P = 50) and fine-tune by moving one patient
     at a time while the error drops.
Output: results/scenario_mix.json (frozen; commit it to the repo).

Run:  python -m experiments.calibrate_scenarios
"""
import json

import numpy as np
from scipy.optimize import minimize

from env.config import CLASSES, RESULTS, load_config
from env.patients import VitalsGenerator

N_SAMPLES = 100_000


def class_probs(cfg, rng):
    gen = VitalsGenerator(cfg)
    probs = {}
    for c in gen.names:
        v = gen.sample(rng, c, N_SAMPLES)
        k = gen.classify(gen.score(v))
        probs[c] = np.bincount(k, minlength=3) / N_SAMPLES
    return probs


def shares(counts, names, probs):
    w = np.array([counts[n] for n in names], float)
    w = w / w.sum()
    pk = np.array([probs[n] for n in names])
    return w @ pk  # (I, A, U)


def solve(target_u, target_a, normal_share, probs, P):
    """Patients per condition for one scenario.

    Class shares are matched first (within 1 point where possible). The
    Normal-patient share of [9] Table 4 is kept when that is feasible and
    raised only as much as needed otherwise: with our HSS, 60 % Normal
    patients cannot give 80 % Informative messages (see README, D8).
    """
    names = list(probs.keys())
    abn = [n for n in names if n != "Normal"]
    pk = np.array([probs[n] for n in names])
    iN = names.index("Normal")
    uni = np.full(len(names), (1 - normal_share) / len(abn))
    uni[iN] = normal_share

    def class_err(w):
        s = w @ pk
        return np.array([s[2] - target_u, s[1] - target_a])

    def loss(w):
        dev = w - uni
        return np.sum(dev ** 2) + 20 * (w[iN] - normal_share) ** 2

    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1.0},
            {"type": "ineq", "fun": lambda w: 0.01 - np.abs(class_err(w))}]
    bounds = [(0, 1)] * len(names)
    bounds[iN] = (normal_share, 0.95)
    res = minimize(loss, uni, method="SLSQP", bounds=bounds, constraints=cons,
                   options={"maxiter": 500})
    w = np.maximum(res.x, 0)
    w = w / w.sum()

    # whole patients, then one-patient moves while the class error drops
    raw = w * P
    counts = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - counts))[: P - counts.sum()]:
        counts[i] += 1

    def score(c):
        e = class_err(c / P)
        return float(np.sum(e ** 2)) + 1e-6 * float(np.abs(c - raw).sum())

    improved = True
    while improved:
        improved = False
        best = score(counts)
        for a in range(len(names)):
            if counts[a] == 0:
                continue
            for b in range(len(names)):
                if a == b:
                    continue
                trial = counts.copy()
                trial[a] -= 1
                trial[b] += 1
                sc = score(trial)
                if sc < best - 1e-12:
                    counts, best, improved = trial, sc, True
    return {n: int(c) for n, c in zip(names, counts)}


def main():
    cfg = load_config()
    rng = np.random.default_rng(12345)
    probs = class_probs(cfg, rng)
    P = cfg["patients"]["P"]
    print("P(class | condition):  I     A     U")
    for c, p in probs.items():
        print(f"  {c:<14s} {p[0]:.3f} {p[1]:.3f} {p[2]:.3f}")

    out = {}
    print("\nScenario        target U/A    achieved U/A    patients per condition")
    for sc, t in cfg["scenarios"].items():
        counts = solve(t["urgent"] / 100, t["alert"] / 100, t["normal_patients"] / 100, probs, P)
        s = shares(counts, list(probs.keys()), probs)
        out[sc] = {"mix": {n: counts[n] / P for n in probs},
                   "patients": counts,
                   "expected_shares": dict(zip(CLASSES, map(float, s))),
                   "target": t}
        print(f"  {sc:<13s} {t['urgent']:>3d}/{t['alert']:<3d}       "
              f"{s[2]*100:5.1f}/{s[1]*100:<5.1f}     Normal {counts['Normal']*100//P}% "
              f"(Table 4: {t['normal_patients']}%)  {counts}")
        ok = abs(s[2] * 100 - t["urgent"]) <= 2 and abs(s[1] * 100 - t["alert"]) <= 2
        if not ok:
            print(f"    WARNING: {sc} is more than 2 points off target")

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "scenario_mix.json").write_text(json.dumps(out, indent=2))
    print(f"\nSaved {RESULTS / 'scenario_mix.json'}")


if __name__ == "__main__":
    main()
