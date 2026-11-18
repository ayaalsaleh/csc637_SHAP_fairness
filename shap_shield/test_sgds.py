"""Sanity checks for the SGDS side method (python -m pytest -q shap_shield)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from env import HospitalEnv, load_config
from experiments.runner import run_shift
from shap_shield.model import CompletionModel, check, true_latency
from shap_shield.shield import CLASSES, PriorityBase, SGDSPolicy, shap_rho

ROOT = Path(__file__).resolve().parents[1]
SEV = ROOT / "results" / "sev"
RES = Path(__file__).resolve().parent / "results"
need = pytest.mark.skipif(not ((RES / "latency_model.json").exists() and (RES / "refs.json").exists()
                               and (SEV / "shap_selection_act.json").exists()),
                          reason="needs shap_shield/results/latency_model.json, refs.json (python -m shap_shield.run)")


@pytest.fixture(scope="module")
def parts():
    cfg = load_config(ROOT / "configs" / "sev.yaml")
    cm = CompletionModel(json.loads((RES / "latency_model.json").read_text()), cfg)
    sel = json.loads((SEV / "shap_selection.json").read_text())
    act = json.loads((SEV / "shap_selection_act.json").read_text())
    ref = json.loads((RES / "refs.json").read_text())
    theta = json.loads((SEV / "theta_noinv.json").read_text())["theta"]
    return cfg, cm, sel, act, ref, theta


def make(parts, variant, **kw):
    cfg, cm, sel, act, ref, theta = parts
    return SGDSPolicy(PriorityBase(), cm, sel, act, ref, theta, cfg, variant=variant, **kw)


def shift(parts, pol, seed=200, sc="MassCasualty"):
    env = HospitalEnv(parts[0], mode="host")
    return pd.DataFrame(run_shift(env, pol, seed, sc))


@need
def test_rho_variants(parts):
    sel, lam = parts[2], parts[0]["servers"]["latency_factor"]
    fin, rnd = shap_rho(sel, "final"), shap_rho(sel, "random")
    for k in CLASSES:
        assert fin[k].max() == pytest.approx(1.0)
        assert sorted(rnd[k]) == pytest.approx(sorted(fin[k]))          # same values, permuted
        assert np.all(shap_rho(sel, "uniform")[k] == 1)
        assert np.all(shap_rho(sel, "off")[k] == 0)
    assert shap_rho(sel, "speed", lam=lam)["Urgent"][0] == pytest.approx(1.0)


@need
def test_off_equals_base(parts):
    a = shift(parts, make(parts, "off"))
    b = shift(parts, PriorityBase())
    assert (a["action"].values == b["action"].values).all()


@need
def test_reservation_only_when_higher_class_behind(parts):
    pol = make(parts, "final", rho_min=0.5)
    pol.start_shift("Normal")
    obs = np.zeros(16, np.float32)
    obs[8:13] = 1.0                                                     # every server full
    for _ in range(50):
        pol.flags["Informative"].append(1)                              # Informative at target
        pol.flags["Alert"].append(1)                                    # Alert at target
        pol.flags["Urgent"].append(0)                                  # Urgent far behind
    res = pol.reserved("Informative", obs)
    assert res[1] and not res[0]                                        # server 1 (rho 1) closed, local never
    pol.flags["Urgent"].extend([1] * 200)                               # Urgent back at target
    assert not pol.reserved("Informative", obs).any()
    assert not pol.reserved("Urgent", obs).any()                        # the top class is never blocked


@need
def test_budget_blocks_expensive_overrides(parts):
    pol = make(parts, "final", e_budget=1.0, l_budget=1.0)
    pol.start_shift("Normal")
    pol.E_sum, pol.n, pol.L_sum, pol.n_del = 1.1 * 100, 100, 0.5 * 100, 100   # E_ref 1.119, L_ref 0.537
    ok = pol.within_budget(np.array([0.3, 0.3, 0.3, 0.3, 0.3, 5.0]), np.array([5.0, 1.0, 1.0, 1.0, 1.0, 1.0]))
    assert not ok[0] and ok[1] and not ok[5]                           # local over energy, s5 over latency


@need
def test_shield_runs_and_respects_energy_budget(parts):
    pol = make(parts, "final", e_budget=1.05, l_budget=1.05)
    df = shift(parts, pol)
    assert pol.stats["overrides"] > 0
    ref = parts[4]["E_ref"]["MassCasualty"]
    base = shift(parts, PriorityBase())
    # overrides only within budget: energy cannot exceed max(budget x E_ref, the base's own energy) by much
    assert df["energy"].mean() <= max(1.05 * ref, base["energy"].mean()) + 0.05


@need
def test_counterfactual_latency_and_model_check(parts):
    cfg, cm = parts[0], parts[1]
    df = shift(parts, PriorityBase(), sc="COVIDWave")
    t = true_latency(df, cfg)
    d = df["delivered"].values
    assert np.allclose(t[np.arange(len(df)), df["action"].values][d], df["latency"].values[d])
    out = check(cm, df, cfg)
    assert out["accuracy_all_actions"] > 0.9
    assert out["unsafe_share_of_predicted_ok"] < 0.02


def test_compare_all_seeds_and_families(tmp_path, monkeypatch):
    """Fair comparison (Nov 18): a --compare prefix collects every <prefix>_seed<s> with model.pt (no screen
    folders), an exact folder name still works, and 100-episode screens get their own stats family."""
    import shap_shield.run as run
    from shap_shield.stats import family_of
    runs = tmp_path / "runs"
    for name in ("m_b0.2_seed0", "m_b0.2_seed1", "m_b0.2_seed3", "m_b0.2_seed0_screen100", "m_b0.2_seed4"):
        (runs / name).mkdir(parents=True)
        if name != "m_b0.2_seed4":                        # seed 4 has no model.pt -> skipped
            (runs / name / "model.pt").write_bytes(b"")
    monkeypatch.setattr(run, "SEV", tmp_path)
    assert [d.name for d in run.compare_runs("m_b0.2", [0, 1, 2, 3, 4])] == ["m_b0.2_seed0", "m_b0.2_seed1",
                                                                            "m_b0.2_seed3"]
    assert [d.name for d in run.compare_runs("m_b0.2_seed1", [0, 1, 2])] == ["m_b0.2_seed1"]
    assert run.compare_runs("absent", [0, 1]) == []
    assert "static_penalty_b0.2" in run.DEFAULT_COMPARE and "ours_act_b0.2" in run.DEFAULT_COMPARE
    assert run.COMPARE_SEEDS == [0, 1, 2, 3, 4]
    assert family_of("NG-SAC-M") == "a" and family_of("SGDS-random") == "c"
    assert family_of("ours_act_b0.2") == "b" and family_of("ours_act_q_con_b0.2_eta0.1(100ep)") == "v"
