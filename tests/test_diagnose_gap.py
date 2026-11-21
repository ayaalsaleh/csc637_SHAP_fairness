"""Diagnostic gap script (experiments/diagnose_gap.py, Nov 17). Run:  python -m pytest -q"""
import copy

import numpy as np
import pandas as pd
import pytest

from agents.ngsac_m import NGSACM
from env.config import CLASSES
from experiments import bounds, diagnose_gap as dg
from experiments.runner import SCENARIOS, VAL_SEEDS, evaluate, log_name
from tests.test_step3a import tiny_cfg  # noqa: F401  (fixture)


@pytest.fixture
def val_logs(tiny_cfg, tmp_path):                                   # noqa: F811
    """NG-SAC-M (untrained, host mode) validation logs, 2 shifts x 4 scenarios, T = 30."""
    c = copy.deepcopy(tiny_cfg)
    c["shift"]["T"] = 30
    logs = evaluate(NGSACM(c, seed=3), scenarios=SCENARIOS, seeds=VAL_SEEDS[:2], cfg=c)
    d = tmp_path / "logs"
    d.mkdir()
    for sc, g in logs.groupby("scenario"):
        g.to_parquet(d / log_name("ngsac_m_seed0", sc, "validation"), index=False)
    return c, logs, tmp_path


def test_saveable_limits_are_consistent(val_logs):
    c, logs, _ = val_logs
    g = logs[(logs["scenario"] == "MassCasualty") & (logs["run"] == 0)].sort_values("step").reset_index(drop=True)
    sh = bounds.Shift(g, c)
    assert sh.check() == 0
    loads = np.array(g["server_load"].tolist(), float)
    now, empty = dg.saveable(sh, loads)
    assert np.all(empty >= now)                                     # load 0 is never worse
    assert np.all(now[g["on_time"].to_numpy(bool)])                 # the chosen action itself was on time
    np.testing.assert_allclose(dg.replay_loads(sh, sh.a_ref), loads)


def test_main_tables_and_milp_cache(val_logs):
    c, _, res = val_logs
    tab = dg.main(["--methods", "ngsac_m", "--milp-shifts", "1", "--time-limit", "10"], cfg=c, res_dir=res)
    assert set(tab["method"]) == {"ngsac_m", dg.MILP}
    assert set(tab["split"]) == {"validation"}
    for (m, sc), g in tab.groupby(["method", "scenario"]):
        k = g[g["class"].isin(CLASSES)]
        assert k["energy_share"].sum() == pytest.approx(1.0)
        assert k["msg_share"].sum() == pytest.approx(1.0)
        shares = g[[f"share_{a}" for a in dg.ACTIONS]].sum(axis=1)
        assert np.allclose(shares, 1.0)
    assert (tab.loc[tab["method"] == "ngsac_m", "replay_mismatch_msgs"] == 0).all()
    milp_all = tab[(tab["method"] == dg.MILP) & (tab["class"] == "All")]
    assert (milp_all["n_msgs"] == 30).all()                         # 1 shift per scenario
    cache = res / "diagnose_gap" / "milp_e110_actions_validation.parquet"
    assert len(pd.read_parquet(cache)) == 4 * 30
    assert (res / "figures" / "diagnostics" / "diagnose_gap_actions.png").exists()
    assert (res / "figures" / "diagnostics" / "diagnose_gap_energy.png").exists()
    # MILP solution (shift 0): within 1.10 x the reference energy, Urgent on time >= the reference
    logs = val_logs[1]
    for sc in SCENARIOS:
        g = logs[(logs["scenario"] == sc) & (logs["run"] == 0)]
        m = tab[(tab["method"] == dg.MILP) & (tab["scenario"] == sc) & (tab["class"] == "All")].iloc[0]
        assert m["energy_mean"] * len(g) <= 1.10 * g["energy"].sum() + 1e-6
        u = tab[(tab["method"] == dg.MILP) & (tab["scenario"] == sc) & (tab["class"] == "Urgent")]
        if len(u):
            assert u["on_time"].iloc[0] >= g.loc[g["class"] == "Urgent", "on_time"].mean() - 1e-9
