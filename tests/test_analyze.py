"""Step 4: experiments/analyze.py (input check, guardrails, Welch + Holm, criteria, end to end).
Run:  python -m pytest -q
Fake logs: per run, n messages per class; on-time share per class set exactly; 30 runs (seeds 42-71).
"""
import json
import zlib

import numpy as np
import pandas as pd
import pytest

from experiments import analyze
from experiments.runner import EVAL_SEEDS, SCENARIOS, VAL_SEEDS, log_name
from fairness.metrics import CLASSES

THETA = {sc: {"Informative": 0.8, "Alert": 0.7, "Urgent": 0.6} for sc in SCENARIOS}
PARITY = {sc: {k: 0.75 for k in CLASSES} for sc in SCENARIOS}     # D14: same theta for every class


def fake(rates, energy=1.0, latency=0.5, n=10, seeds=EVAL_SEEDS, jitter=0.0, rng=None):
    """One scenario log with the env's columns used by analyze (LOG_COLS)."""
    rows = []
    for r, es in enumerate(seeds):
        for k in CLASSES:
            d = min(1.0, max(0.0, rates[k] + (rng.uniform(-jitter, jitter) if rng else 0)))
            for i in range(n):
                rows.append({"run": r, "eval_seed": es, "patient_id": i % 5, "class": k,
                             "host_type": ("smartphone", "tablet", "laptop")[i % 3], "action": 1,
                             "latency": latency, "energy": energy, "delivered": True,
                             "on_time": i < round(d * n)})
    return pd.DataFrame(rows)


def D(i, a, u):
    return {"Informative": i, "Alert": a, "Urgent": u}


def build(tmp_path, skip=(), better="ours_ctrl_b0.5"):
    """Fake results folder with every Step 4 method; `better` gets a higher Urgent share."""
    logs, runs = tmp_path / "logs", tmp_path / "runs"
    logs.mkdir(parents=True)
    for prefix, _, seeds, has_run in analyze.METHODS:
        for s in seeds:
            run = f"{prefix}_seed{s}"
            if run in skip:
                continue
            if has_run:
                (runs / run).mkdir(parents=True)
                (runs / run / "meta.json").write_text(json.dumps({"episodes_done": 300}))
            rng = np.random.default_rng(zlib.crc32(f"{prefix}{s}".encode()))
            u = 0.9 if prefix == better else 0.5
            for sc in SCENARIOS:
                fake(D(.8, .7, u), n=20, rng=rng, jitter=0.1).to_parquet(logs / log_name(run, sc), index=False)
    (tmp_path / "theta.json").write_text(json.dumps({"frozen": True, "split": "validation",
                                                     "theta": THETA}))
    (tmp_path / "theta_parity.json").write_text(json.dumps({"parity": True, "split": "validation",
                                                            "theta": PARITY}))
    return tmp_path


def test_holm_matches_hand_computation():
    p = [0.01, 0.04, 0.03, np.nan]
    # sorted 0.01, 0.03, 0.04 -> 3*0.01, 2*0.03, max(0.06, 1*0.04)
    assert np.allclose(analyze.holm(p)[:3], [0.03, 0.06, 0.06])
    assert np.isnan(analyze.holm(p)[3])


def test_welch_nan_for_one_value_or_no_variance():
    assert np.isnan(analyze.welch([1.0], [1.0, 2.0])[1])
    assert np.isnan(analyze.welch([1.0, 1.0], [1.0, 1.0])[1])
    assert analyze.welch([1.0, 1.1, 0.9], [2.0, 2.1, 1.9])[1] < 0.01


def test_guardrails_equal_and_unequal():
    df = fake(D(1, 1, 1))
    assert analyze.guardrails(df)["guard_device"] == pytest.approx(1.0)
    assert analyze.guardrails(df)["guard_patient"] == pytest.approx(1.0)
    df.loc[df.host_type == "laptop", "on_time"] = False     # one of 3 types never on time
    assert analyze.guardrails(df)["guard_device"] == pytest.approx(2 / 3)


def test_check_inputs_lists_missing(tmp_path):
    build(tmp_path, skip=("v2_b0.5_seed2",))
    bad = tmp_path / "logs" / log_name("v1_b0.5_seed1", "Normal")
    fake(D(.5, .5, .5), seeds=EVAL_SEEDS[:5]).to_parquet(bad, index=False)
    p = analyze.check_inputs(tmp_path / "logs", tmp_path / "runs")
    assert any("v2_b0.5_seed2" in x and "meta.json" in x for x in p)
    assert sum("v2_b0.5_seed2" in x for x in p) == 5          # run folder + 4 logs
    assert any("v1_b0.5_seed1_Normal" in x and "eval seeds" in x for x in p)


def test_main_stops_when_missing(tmp_path):
    build(tmp_path, skip=("ngsac_m_seed1",))
    with pytest.raises(SystemExit):
        analyze.main([], res_dir=tmp_path, cfg={})
    assert not (tmp_path / "analysis").exists()


def test_end_to_end(tmp_path):
    build(tmp_path)
    summary, tests, crit = analyze.main([], res_dir=tmp_path, cfg={})
    out = tmp_path / "analysis"
    for f in ("summary.csv", "tests.csv", "criteria.csv", "screen_points.csv",
              "figures/class_bars.png", "figures/ctfi_bars.png", "figures/ctfi_frozen_vs_parity.png",
              "figures/urgent_vs_energy.png"):
        assert (out / f).exists(), f
    s = summary[summary.theta == "frozen"].set_index(["method", "scenario"])
    assert s.loc[("ngsac_m", "Normal"), "energy_ratio"] == pytest.approx(1.0)
    assert s.loc[("ngsac_m", "Normal"), "n_seeds"] == 3
    assert np.isnan(s.loc[("priority_rule", "Normal"), "D_U_std"])       # one seed
    # q and CTFI against the frozen theta: D_U about 0.9 > 0.6, so q_U = 1 for ours_ctrl
    assert s.loc[("ours_ctrl_b0.5", "Normal"), "q_U_mean"] == pytest.approx(1.0)
    assert set(tests.family) == {"a", "b", "c"}
    assert tests[(tests.level == "seed") & (tests.method == "priority_rule")]["p"].isna().all()
    c = crit[crit.theta == "frozen"].set_index(["method", "scenario"])
    assert c.loc[("ours_ctrl_b0.5", "Normal"), "urgent_higher"]
    assert c.loc[("ours_ctrl_b0.5", "Normal"), "pass"]
    assert not c.loc[("v1_b0.5", "Normal"), "urgent_higher"]
    assert c.loc[("priority_rule", "Normal"), "test_level"] == "run (1 seed)"


def test_screen_points_drop_overwritten_logs(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    rec = {"results": {"0.1": {"scenarios": [{"scenario": sc, "D_U": 0.5, "energy": 1.0}
                                             for sc in SCENARIOS]},
                       "0.2": {"scenarios": [{"scenario": sc, "D_U": 0.5, "energy": 1.0}
                                             for sc in SCENARIOS]}}}
    (tmp_path / "beta_ours.json").write_text(json.dumps(rec))
    for b, u in ((0.1, 0.5), (0.2, 0.9)):                # 0.2: log differs from the record
        for sc in SCENARIOS:
            fake(D(.8, .7, u), seeds=VAL_SEEDS).to_parquet(
                logs / log_name(f"ours_b{b:g}_seed0", sc, "validation"), index=False)
    pts, notes = analyze.screen_points(logs, tmp_path)
    assert set(pts.beta) == {0.1}
    assert any("ours_b0.2_seed0" in n and "no longer match" in n for n in notes)


def test_ctfi_primary_from_seed_mean_D():
    """Aya, Nov 16: CTFI = CTFI of the seed's mean D_k; CTFI_run = mean of per-run CTFI (secondary)."""
    th = {sc: {"Informative": 0.5, "Alert": 0.5, "Urgent": 0.5} for sc in SCENARIOS}
    # two runs, Urgent 0.2 and 0.8: mean D_U = 0.5 -> q_U = 1, CTFI = 1; per run: q_U 0.4 and 1
    runs = pd.DataFrame([{"method": "m", "seed": 0, "scenario": "Normal", "run": r,
                          **analyze.run_metrics(fake(D(.6, .6, u), seeds=[42]),
                                                {"frozen": th["Normal"]})[0]}
                         for r, u in enumerate((0.2, 0.8))])
    sm = analyze.seed_means(runs, {"frozen": th})
    assert sm["CTFI"].iloc[0] == pytest.approx(1.0)
    assert sm["q_U"].iloc[0] == pytest.approx(1.0)
    assert sm["CTFI_run"].iloc[0] < 0.75


def test_run_level_ctfi_uses_per_run_column(tmp_path):
    build(tmp_path)
    _, tests, _ = analyze.main([], res_dir=tmp_path, cfg={})
    c = tests[(tests.metric == "CTFI") & (tests.theta == "frozen")]
    assert set(c[c.level == "seed"]["column"]) == {"CTFI"}
    assert set(c[c.level == "run"]["column"]) == {"CTFI_run"}
    c = tests[(tests.metric == "CTFI") & (tests.theta == "parity")]
    assert set(c[c.level == "seed"]["column"]) == {"CTFI@parity"}
    assert set(c[c.level == "run"]["column"]) == {"CTFI_run@parity"}


def test_screen_points_prefer_tagged_screen_logs(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    rec = {"results": {"0.2": {"scenarios": [{"scenario": sc, "D_U": 0.5, "energy": 1.0}
                                             for sc in SCENARIOS]}}}
    (tmp_path / "beta_static_penalty.json").write_text(json.dumps(rec))
    for tag, u in (("screen100", 0.5), (None, 0.9)):     # untagged = overwritten by 300 episodes
        for sc in SCENARIOS:
            fake(D(.8, .7, u), seeds=VAL_SEEDS).to_parquet(
                logs / log_name("static_penalty_b0.2_seed0", sc, "validation", tag), index=False)
    pts, _ = analyze.screen_points(logs, tmp_path)
    assert len(pts) == 4 and pts["D_U"].eq(0.5).all()
    assert pts["log"].str.contains("screen100").all()


# ---------------------------------------------------------------- D14 parity targets

def test_compute_parity_is_ngsac_validation_mdr(tmp_path):
    """D14: theta_k = NG-SAC-M overall MDR (mean of seed means), the same for all classes."""
    from experiments import theta as theta_mod
    logs = tmp_path / "logs"
    logs.mkdir()
    for s, u in ((0, 0.2), (1, 0.5), (2, 0.8)):
        for sc in SCENARIOS:
            fake(D(.6, .6, u), seeds=VAL_SEEDS).to_parquet(
                logs / log_name(f"ngsac_m_seed{s}", sc, "validation"), index=False)
    res = theta_mod.compute_parity(logs)
    # MDR per seed = (0.6 + 0.6 + u) / 3 (equal class counts); mean over u = 0.5 -> 1.7 / 3
    for sc in SCENARIOS:
        assert set(res["theta"][sc]) == set(CLASSES)
        assert all(v == pytest.approx(1.7 / 3) for v in res["theta"][sc].values())
    (logs / log_name("ngsac_m_seed2", "Normal", "validation")).unlink()
    with pytest.raises(SystemExit):
        theta_mod.compute_parity(logs)


def test_parity_rows_and_primary_unchanged(tmp_path):
    build(tmp_path)
    summary, tests, crit = analyze.main([], res_dir=tmp_path, cfg={})
    assert set(summary.theta) == set(tests.theta) == set(crit.theta) == {"frozen", "parity"}
    # parity tests: CTFI only; theta-independent metrics are tested once (frozen rows)
    assert set(tests[tests.theta == "parity"].metric) == {"CTFI"}
    # q_U under parity: D_U ~0.5 vs theta 0.75 for NG-SAC-M
    s = summary.set_index(["theta", "method", "scenario"])
    assert s.loc[("parity", "ngsac_m", "Normal"), "q_U_mean"] == pytest.approx(0.5 / 0.75, abs=0.05)
    assert s.loc[("frozen", "ngsac_m", "Normal"), "D_U_mean"] == s.loc[("parity", "ngsac_m", "Normal"), "D_U_mean"]
    # Holm groups include the theta set: the frozen p_holm equals a run without the parity set
    runs = analyze.load_runs(tmp_path / "logs", {"frozen": THETA})
    only = analyze.run_tests(runs, analyze.seed_means(runs, {"frozen": THETA}), sets=("frozen",))
    keys = ["family", "level", "method", "vs", "scenario", "metric"]
    both = tests[tests.theta == "frozen"].set_index(keys)["p_holm_family"]
    pd.testing.assert_series_equal(both.sort_index(), only.set_index(keys)["p_holm_family"].sort_index())


def test_main_needs_parity_file(tmp_path):
    build(tmp_path)
    (tmp_path / "theta_parity.json").unlink()
    with pytest.raises(SystemExit):
        analyze.main([], res_dir=tmp_path, cfg={})


def test_theta_parity_cli_writes_file_and_keeps_theta(tmp_path, monkeypatch):
    """--parity writes theta_parity.json only, refuses to overwrite without --force."""
    from experiments import theta as theta_mod
    logs = tmp_path / "logs"
    logs.mkdir()
    for s in (0, 1, 2):
        for sc in SCENARIOS:
            fake(D(.6, .6, .3), seeds=VAL_SEEDS).to_parquet(
                logs / log_name(f"ngsac_m_seed{s}", sc, "validation"), index=False)
    monkeypatch.setattr(theta_mod, "results_dir", lambda cfg: tmp_path)
    monkeypatch.setattr(theta_mod, "provenance", lambda cfg, logdir: {"date": "test"})
    res = theta_mod.main(["--parity"], logdir=logs, cfg={"setting": "sev"})
    saved = json.loads((tmp_path / "theta_parity.json").read_text())
    assert saved["parity"] and not saved["frozen"] and saved["decision"] == "D14"
    assert saved["theta"]["Normal"]["Urgent"] == pytest.approx(0.5) == res["theta"]["Normal"]["Informative"]
    assert not (tmp_path / "theta.json").exists()
    with pytest.raises(SystemExit):
        theta_mod.main(["--parity"], logdir=logs, cfg={"setting": "sev"})
