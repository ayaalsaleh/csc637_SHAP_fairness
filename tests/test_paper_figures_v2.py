"""Checks for experiments/paper_figures_v2.py (ours): figures are drawn from saved files only, and the numbers
the figures show agree with the saved test2 summary (results/sev/sgds/final_summary.csv)."""
import json

import numpy as np
import pandas as pd
import pytest

from experiments import paper_figures_v2 as pf

SAVED_ONLY = ["fig1_shap_beeswarm", "fig2_shap_gap", "fig3_class_delivery", "fig4_ctfi",
              "fig5_tradeoff", "fig6_sgds_ablation", "fig8_outage"]


@pytest.mark.skipif(not (pf.SG / "seed_level_test2_r30_final.csv").exists(), reason="no test2 files")
def test_figures_written(tmp_path):
    pf.main(["--fig", *SAVED_ONLY, "--out", str(tmp_path)])
    for name in SAVED_ONLY:
        assert (tmp_path / f"{name}.pdf").stat().st_size > 0
        assert (tmp_path / f"{name}.png").stat().st_size > 0
    idx = json.loads((tmp_path / "figures_index.json").read_text())
    assert set(SAVED_ONLY) <= set(idx)
    pf.OUT = pf.SEV / "figures" / "final"


@pytest.mark.skipif(not (pf.SG / "final_summary.csv").exists(), reason="no test2 summary")
def test_numbers_match_saved_summary():
    """Seed means over scenarios and energy ratios used in Figs 3-6 = final_summary.csv (scenario = all)."""
    fs = pd.read_csv(pf.SG / "final_summary.csv")
    fs = fs[fs["scenario"] == "all"].set_index("method")
    ps = pf.per_seed_overall(pf.seed_table())
    for m in pf.METHODS:
        d = ps[ps["method"] == m]
        for col in ("D_U", "CTFI_noinv"):
            assert np.isclose(d[col].mean(), fs.loc[m, f"{col}_mean"], atol=1e-9), (m, col)
        assert np.isclose(d["energy_ratio"].mean(), fs.loc[m, "energy_ratio"], atol=1e-9), m
