"""Checks for experiments/plot_main_figures.py (ours): figures are drawn from saved files only, and the numbers
the figures show agree with the saved test2 summary (results/sev/sgds/final_summary.csv)."""
import json

import numpy as np
import pandas as pd
import pytest

from experiments import plot_main_figures as pf

SAVED_ONLY = ["fig1_shap_beeswarm", "fig2_shap_gap", "fig3_class_delivery", "fig4_ctfi",
              "fig5_tradeoff", "fig6_sgds_ablation", "fig8_outage", "fig9_urgent_scenario", "fig10_noise",
              "fig11_bounds", "fig12_training", "fig13_waterfall_late", "fig14_waterfall_ontime"]


@pytest.mark.skipif(not (pf.SG / "seed_level_test2_r30_final.csv").exists(), reason="no test2 files")
def test_figures_written(tmp_path):
    pf.main(["--fig", *SAVED_ONLY, "--out", str(tmp_path)])
    for name in SAVED_ONLY:
        assert (tmp_path / f"{name}.pdf").stat().st_size > 0
        assert (tmp_path / f"{name}.png").stat().st_size > 0
    idx = json.loads((tmp_path / "figures_index.json").read_text())
    assert set(SAVED_ONLY) <= set(idx)
    pf.OUT = pf.SEV / "figures" / "main"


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


def test_method_labels():
    """Display names (Aya, Nov 21) used in every final figure."""
    assert [pf.STYLE[m][0] for m in pf.METHODS] == ["NG-SAC-M [9]", "Priority rule", "Static penalty",
                                                    "SHAP reward", "SGDS (ours)"]


@pytest.mark.skipif(not (pf.SEV / "shap" / "waterfall_seed0.npz").exists(), reason="no waterfall file")
def test_waterfall_values_additive():
    """Figs 13/14: base + sum(phi) is within 0.02 of the model logit for both saved messages."""
    z = np.load(pf.SEV / "shap" / "waterfall_seed0.npz")
    for k in ("late", "on_time"):
        assert abs(float(z[f"{k}_base"]) + z[f"{k}_phi"].sum() - float(z[f"{k}_fx"])) < pf.WATERFALL_TOL


def test_skipped_figure_keeps_index_entry(tmp_path, monkeypatch):
    """A figure that returns None (fig7 without its trace file) keeps its earlier index entry."""
    (tmp_path / "figures_index.json").write_text(json.dumps({"fig7_shift_trace": {"caption": "c", "source": "s"}}))
    monkeypatch.setitem(pf.FIGS, "fig7_shift_trace", lambda: None)
    pf.main(["--fig", "fig7_shift_trace", "--out", str(tmp_path)])
    assert json.loads((tmp_path / "figures_index.json").read_text())["fig7_shift_trace"]["caption"] == "c"
    pf.OUT = pf.SEV / "figures" / "main"
