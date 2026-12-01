"""Statistics helpers shared by the evaluation scripts: Welch t-test, Holm-Bonferroni, guardrails."""
import numpy as np
from scipy import stats

from fairness.metrics import jain


def welch(a, b):
    """Two-sided Welch t-test; NaN when a side has < 2 values or both have zero variance."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2 or (a.std() == 0 and b.std() == 0):
        return float("nan"), float("nan")
    t, p = stats.ttest_ind(a, b, equal_var=False)
    return float(t), float(p)


def holm(p):
    """Holm-Bonferroni adjusted p-values; NaN entries are left out of the correction."""
    p = np.asarray(p, float)
    out = np.full(p.shape, np.nan)
    idx = np.where(~np.isnan(p))[0]
    m = len(idx)
    if m == 0:
        return out
    order = idx[np.argsort(p[idx], kind="stable")]
    running = 0.0
    for i, j in enumerate(order):
        running = max(running, min(1.0, (m - i) * p[j]))
        out[j] = running
    return out


def guardrails(g):
    """Jain's index of the on-time share across device types and across patients (one shift's log)."""
    return {"guard_device": jain(g.groupby("host_type")["on_time"].mean().values),
            "guard_patient": jain(g.groupby("patient_id")["on_time"].mean().values)}
