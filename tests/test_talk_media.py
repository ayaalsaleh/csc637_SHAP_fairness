"""Checks for experiments/make_talk_media.py: the clock, the cumulative curve and the example rule
(synthetic data; no replay), plus the final values against the saved test2 files when the trace is present."""
import numpy as np
import pandas as pd
import pytest

from experiments import make_talk_media as tm


def test_clock():
    assert tm.clock(0) == "00:00"
    assert tm.clock(250) == "04:00"
    assert tm.clock(500) == "08:00"


def _trace():
    """Two shifts of one method pair; Urgent at steps 0, 2, 4 (run 0) and 1, 3 (run 1)."""
    rows = []
    for m in tm.METHODS:
        for run, steps, ok in ((0, (0, 2, 4), (1, 0, 1)), (1, (1, 3), (0, 1))):
            for s, o in zip(steps, ok):
                rows.append({"method": m, "scenario": "MassCasualty", "run": run, "step": s, "class": "Urgent",
                             "on_time": bool(o)})
            rows.append({"method": m, "scenario": "MassCasualty", "run": run, "step": 6, "class": "Alert",
                         "on_time": False})
    return pd.DataFrame(rows)


def test_cumulative_ends_at_mean_of_shift_rates():
    cur = tm.cumulative(_trace())
    for m in tm.METHODS:
        M = cur[m]["per_shift"]
        assert np.isnan(M[0, 1]) and M[0, 0] == 1.0          # run 1 has no Urgent message at step 0
        assert np.isclose(M[2, 0], 0.5) and np.isclose(M[-1, 0], 2 / 3)
        assert np.isclose(cur[m]["mean"][-1], (2 / 3 + 1 / 2) / 2)
        assert cur[m]["start"] == 1


def _replay_pair(ng, sg):
    base = {"run": 0, "step": 10, "patient_id": 3, "hss": 0.9, "class": "Urgent"}
    return pd.DataFrame([{**base, "method": "NG-SAC-M", **ng}, {**base, "method": "SGDS-final", **sg}])


def test_pick_example_rule():
    ng = {"failure_reason": "timeout", "action": 2, "on_time": False, "latency": 1.0, "a0": 2}
    sg = {"failure_reason": "", "action": 1, "on_time": True, "latency": 0.5, "a0": 2}
    best, counts = tm.pick_example(_replay_pair(ng, sg))
    assert best is not None and best.name == (0, 10) and counts["same_proposal_and_sgds_on_a_server"] == 1
    for bad in ({"action": 0}, {"a0": 3}, {"on_time": False}):     # local fallback, other proposal, late
        assert tm.pick_example(_replay_pair(ng, {**sg, **bad}))[0] is None


@pytest.mark.skipif(not tm.TRACE.exists() or not (tm.SG / "per_run_test2_r30_final.csv").exists(),
                    reason="no trace or no test2 files")
def test_final_values_match_saved():
    trace = pd.read_parquet(tm.TRACE)
    chk = tm.check_values(trace, tm.cumulative(trace), "MassCasualty")
    assert chk["max_abs_diff_per_shift_D_U_trace_vs_saved"] == 0.0
    for d in chk["methods"].values():
        assert abs(d["diff_animation_vs_saved"]) < 1e-12
