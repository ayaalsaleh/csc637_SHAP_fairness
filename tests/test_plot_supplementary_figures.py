"""Smoke tests for experiments/plot_supplementary_figures.py and experiments/make_tables.py (paper figures and tables; ours).

They run on whatever result files exist (no training, no simulation) and on an empty results folder
(every figure / table must be skipped, not fail)."""
import json

import numpy as np
import pandas as pd
import pytest

from experiments import make_tables as tables, plot_supplementary_figures as figures

SEV = figures.ROOT / "results" / "sev"


def test_figures_all_runs_on_existing_data(tmp_path):
    """--all finishes without errors; every figure is either saved (pdf + png) or listed as skipped."""
    done, skipped = figures.main(["--all", "--out", str(tmp_path)])
    stems = {d[0] for d in done}
    assert len(stems) + len(skipped) == len(figures.FIGS)
    for s in stems:
        assert (tmp_path / f"{s}.pdf").stat().st_size > 0
        assert (tmp_path / f"{s}.png").stat().st_size > 0
    idx = json.loads((tmp_path / "figures_index.json").read_text(encoding="utf-8"))
    assert set(stems) <= set(idx["done"])
    assert not (tmp_path / "figures_index.md").exists()


def test_figures_and_tables_skip_on_empty_results(tmp_path):
    """With no result files nothing fails: all figures and data tables are skipped."""
    empty = tmp_path / "sev"
    empty.mkdir()
    done, skipped = figures.main(["--all", "--sev", str(empty), "--out", str(tmp_path / "f")])
    assert done == [] and len(skipped) == len(figures.FIGS)
    done, skipped = tables.main(["--sev", str(empty), "--out", str(tmp_path / "t")])
    assert {n for n, _, _ in done} <= {"settings.tex"}
    assert (tmp_path / "t" / "tables_index.json").exists()


def test_tables_run_on_existing_data(tmp_path):
    done, _ = tables.main(["--out", str(tmp_path)])
    for name, _, _ in done:
        s = (tmp_path / name).read_text(encoding="utf-8")
        assert "\\toprule" in s and "\\bottomrule" in s and s.count("\\begin{table") == 1


@pytest.mark.skipif(not (SEV / "sgds" / "final_summary.csv").exists(), reason="no SGDS test2 results")
def test_seed_table_matches_sgds_stats():
    """Means/std recomputed from the seed-level files equal sgds_stats' final_summary.csv."""
    sm = figures.seed_table(figures.Paths(), figures.TAGS_MAIN + ("noise05", "noise10"))   # sgds_stats tag order
    fs = pd.read_csv(SEV / "sgds" / "final_summary.csv")
    for _, r in fs.iterrows():
        for c in ("D_U", "CTFI_noinv", "energy"):
            mu, sd, n = figures.agg(sm, r["method"], c, r["scenario"])
            assert n == r["n_seeds"]
            assert np.isclose(mu, r[f"{c}_mean"])
            assert np.isclose(sd, r[f"{c}_std"], equal_nan=True)
        assert np.isclose(figures.agg(sm, r["method"], "energy_ratio", r["scenario"])[0], r["energy_ratio"])


@pytest.mark.skipif(not (SEV / "sgds" / "final_tests.csv").exists(), reason="no SGDS test2 tests")
def test_table_tests_match_sgds_stats():
    """The Welch + Holm p-values of SGDS vs NG-SAC-M equal final_tests.csv (family a, p_seed_holm)."""
    sm = figures.seed_table(figures.Paths())
    d = tables.test_rows(sm, ["SGDS-final"], ["NG-SAC-M"])
    ft = pd.read_csv(SEV / "sgds" / "final_tests.csv")
    for _, r in d.iterrows():
        for sc, p in zip(figures.SCEN + ["all"], r["p_holm"]):
            ref = ft[(ft["vs"] == "NG-SAC-M") & (ft["metric"] == r["metric"]) & (ft["scenario"] == sc)]
            assert np.isclose(p, ref["p_seed_holm"].iloc[0], equal_nan=True)


def test_welch_ci():
    d, ci = figures.welch_ci([1.0, 2.0, 3.0], [0.0, 1.0, 2.0])
    assert d == pytest.approx(1.0) and ci > 0
    assert np.isnan(figures.welch_ci([1.0], [0.0, 1.0])[1])
