"""Tests for experiments/figures_simple.py and experiments/shap_plots.py (simple IEEE-style figures; ours).

Figures run on whatever result files exist and must be skipped (not fail) on an empty results folder.
The SHAP tests use a small synthetic .npz; the recompute check against shap_selection.json runs only if the
recomputed files exist."""
import json

import numpy as np
import pytest

from env import FEATURES
from env.config import CLASSES
from experiments import figures, figures_simple as fs, shap_plots as sp

SEV = figures.ROOT / "results" / "sev"


def test_figures_simple_all(tmp_path):
    done, skipped = fs.main(["--all", "--out", str(tmp_path)])
    assert len(done) + len(skipped) == len(fs.FIGS)
    for stem, _, cap in done:
        assert (tmp_path / f"{stem}.pdf").stat().st_size > 0
        assert (tmp_path / f"{stem}.png").stat().st_size > 0
        assert cap
    idx = (tmp_path / "index.md").read_text(encoding="utf-8")
    assert all(s in idx for s, _, _ in done)


def test_figures_simple_skip_on_empty(tmp_path):
    empty = tmp_path / "sev"
    empty.mkdir()
    done, skipped = fs.main(["--all", "--sev", str(empty), "--out", str(tmp_path / "f")])
    assert done == [] and len(skipped) == len(fs.FIGS)


def test_style_and_method_colours():
    plt = fs.style()
    assert plt.rcParams["font.family"] == ["serif"] and plt.rcParams["font.size"] == 8
    assert plt.rcParams["grid.linestyle"] == ":"
    assert set(fs.METHODS) == set(fs.M) and len({c for _, c, _ in fs.M.values()}) == 5
    fig, ax = plt.subplots()
    fs.finish(ax)
    assert all(s.get_visible() for s in ax.spines.values())
    plt.close(fig)


def test_err_visibility():
    assert fs.err(0.001, 1.0) is None and fs.err(np.nan, 1.0) is None and fs.err(0.05, 1.0) == 0.05


def test_write_index_merges(tmp_path):
    fs.write_index(tmp_path, [("A", ["a.csv"], "cap A")], [])
    fs.write_index(tmp_path, [("B", ["b.csv"], "cap B")], [("C", "no data")], ["Check: ok"])
    idx = (tmp_path / "index.md").read_text(encoding="utf-8")
    assert "cap A" in idx and "cap B" in idx and "C: no data" in idx and "Check: ok" in idx


def _fake_npz(path, seed=0, n=60):
    rng = np.random.default_rng(seed)
    cls = np.array([CLASSES[i % 3] for i in range(n)])
    on_time = np.arange(n) % 2 == 0
    np.savez_compressed(path, phi=rng.normal(size=(n, 16)), x=rng.random((n, 16)), features=np.array(FEATURES),
                        cls=cls, on_time=on_time, action=np.zeros(n, int), scenario=np.array(["Normal"] * n),
                        run=np.zeros(n, int), step=np.arange(n), background=rng.random((4, 16)), seed=seed)


def test_npz_roundtrip_and_check(tmp_path):
    """load_npz gives Step B's layout; check() finds 0 difference against a selection built from the same file."""
    from experiments import shap_select as sb
    (tmp_path / "shap").mkdir()
    _fake_npz(tmp_path / "shap" / "shap_values_seed0.npz")
    d = sp.load_npz(tmp_path / "shap" / "shap_values_seed0.npz")
    assert {"class", "late", "phi_load_s1", "s_msg_hss"} <= set(d.columns) and (d["late"] == ~d["on_time"]).all()
    deltas = sb.seed_deltas(d)
    sel = {"classes": {k: {"delta_per_seed": {"0": deltas[k]["delta"]}} for k in CLASSES}}
    (tmp_path / "shap_selection.json").write_text(json.dumps(sel))
    chk = sp.check(tmp_path, seeds=(0,))
    assert chk["max_abs_delta_diff"] == 0.0
    sel["classes"]["Urgent"]["delta_per_seed"]["0"]["msg_hss"] += 0.5
    (tmp_path / "shap_selection.json").write_text(json.dumps(sel))
    chk = sp.check(tmp_path, seeds=(0,))
    assert chk["max_abs_delta_diff"] == pytest.approx(0.5) and "Urgent, msg_hss" in chk["where"]


def test_h3_and_h1_draw_on_fake_data(tmp_path):
    pytest.importorskip("shap")
    _fake_npz(tmp_path / "f.npz")
    pool = sp.load_npz(tmp_path / "f.npz")
    plt = fs.style()
    for fn in (lambda: sp.h1_urgent(pool, plt), lambda: sp.h3_late_ontime(pool, plt, fs)):
        fig, src, cap = fn()
        fs.save(fig, tmp_path, "x")
        assert (tmp_path / "x.png").stat().st_size > 0 and cap
        plt.close("all")


def test_h6_not_possible_without_outage_states(tmp_path):
    (tmp_path / "outage").mkdir()
    (tmp_path / "outage" / "per_run.csv").write_text("a\n1\n")
    assert not sp.h6_possible(tmp_path)


@pytest.mark.skipif(not all((SEV / "shap" / f"shap_values_seed{s}.npz").exists() for s in (0, 1, 2)),
                    reason="recomputed SHAP values not present")
def test_recomputed_delta_matches_step_b():
    chk = sp.check(SEV, (0, 1, 2))
    assert chk["same_messages"]
    assert chk["max_abs_delta_diff"] < 1e-3
