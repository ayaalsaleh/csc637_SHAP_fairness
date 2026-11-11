"""Patients, vital signs, health severity score (HSS) and urgency class.

Source: NG-SAC-M [9], Table 3 (conditions), Sec. 5.1 (correlations),
Eqs. 2-3 (HSS and class thresholds).
"""
import numpy as np

from .config import CLASSES


def covariance(sd, corr):
    """Covariance matrix of (HR, SpO2, SBP) from std devs and the 3 correlations."""
    r = np.array([
        [1.0, corr["hr_spo2"], corr["hr_sbp"]],
        [corr["hr_spo2"], 1.0, corr["spo2_sbp"]],
        [corr["hr_sbp"], corr["spo2_sbp"], 1.0],
    ])
    sd = np.asarray(sd, dtype=float)
    return r * np.outer(sd, sd)


def hss(hr, spo2, sbp, weights=(0.4, 0.35, 0.25)):
    """Health severity score, [9] Eq. 2. Works on scalars or arrays."""
    d_hr = np.minimum(1.0, np.abs(hr - 75.0) / 40.0)
    d_spo2 = np.minimum(1.0, np.maximum(0.0, 97.0 - spo2) / 10.0)
    d_bp = np.minimum(1.0, np.abs(sbp - 120.0) / 50.0)
    w1, w2, w3 = weights
    return w1 * d_hr + w2 * d_spo2 + w3 * d_bp


def classify(score, thresholds=(0.3, 0.7)):
    """Urgency class index: 0 Informative, 1 Alert, 2 Urgent ([9] Eq. 3)."""
    lo, hi = thresholds
    return np.where(score < lo, 0, np.where(score < hi, 1, 2))


class VitalsGenerator:
    """Draws (HR, SpO2, SBP) for a given condition."""

    def __init__(self, cfg):
        pc = cfg["patients"]
        self.names = list(pc["conditions"].keys())
        self.mu = {c: np.array(v["mu"], float) for c, v in pc["conditions"].items()}
        self.cov = {c: covariance(v["sd"], pc["corr"]) for c, v in pc["conditions"].items()}
        self.w = cfg["hss"]["weights"]
        self.th = cfg["hss"]["thresholds"]

    def sample(self, rng, condition, n=None):
        x = rng.multivariate_normal(self.mu[condition], self.cov[condition], size=n)
        x = np.atleast_2d(x)
        x[:, 1] = np.minimum(x[:, 1], 100.0)  # SpO2 cannot exceed 100 %
        return x if n is not None else x[0]

    def score(self, vitals):
        v = np.atleast_2d(vitals)
        return hss(v[:, 0], v[:, 1], v[:, 2], self.w)

    def classify(self, scores):
        return classify(scores, self.th)


def assign_conditions(rng, mix, P):
    """Give each of the P patients one condition for the whole shift.

    The counts follow the scenario's condition mix (largest-remainder
    rounding), then patients are shuffled. Returns a list of P names.
    """
    names = list(mix.keys())
    w = np.array([mix[n] for n in names], float)
    w = w / w.sum()
    raw = w * P
    counts = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - counts))[: P - counts.sum()]:
        counts[i] += 1
    out = [n for n, k in zip(names, counts) for _ in range(k)]
    rng.shuffle(out)
    return out


__all__ = ["VitalsGenerator", "assign_conditions", "hss", "classify", "CLASSES"]
