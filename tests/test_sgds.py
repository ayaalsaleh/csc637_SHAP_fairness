"""Tests for SGDS: agents/sgds.py, agents/sgds_model.py, experiments/sgds_run.py, sgds_stats.py.

Includes a regression check against saved actions (tests/data/sgds_golden.json), hard_budget, the
local-replacement rule, and the config section.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from agents.sgds import CLASSES, DEFAULTS, RANK, SGDSPolicy, msg_class, shap_rho
from agents.sgds_model import IDX, LOADS, CompletionModel, check, true_latency
from env import FEATURES, HospitalEnv, load_config
from experiments.runner import evaluate, run_shift

ROOT = Path(__file__).resolve().parents[1]
SEV = ROOT / "results" / "sev"
RES = SEV / "sgds"
GOLDEN = Path(__file__).resolve().parent / "data" / "sgds_golden.json"
need = pytest.mark.skipif(not ((RES / "latency_model.json").exists() and (RES / "refs.json").exists()
                               and (SEV / "shap_selection_act.json").exists()),
                          reason="needs results/sev/sgds/latency_model.json, refs.json (python -m experiments.sgds_run)")


class PriorityBase:
    """Training-free base policy for the tests: the priority rule (Alert and Urgent to the least-loaded server
    by n_j / c_j, Informative local), read from the observation, host mode without learned migration."""
    mode = "host"
    name = "priority_rule"

    def migrate(self, obs):
        return False

    def act(self, obs, env=None):
        if RANK[msg_class(obs)] >= 1:
            return int(np.argmin(np.asarray(obs)[[IDX[f] for f in LOADS]])) + 1
        return 0


@pytest.fixture(scope="module")
def parts():
    cfg = load_config(ROOT / "configs" / "sev.yaml")
    cm = CompletionModel(json.loads((RES / "latency_model.json").read_text()), cfg)
    sel = json.loads((SEV / "shap_selection.json").read_text())
    act = json.loads((SEV / "shap_selection_act.json").read_text())
    ref = json.loads((RES / "refs.json").read_text())
    theta = json.loads((SEV / "theta_noinv.json").read_text())["theta"]
    return cfg, cm, sel, act, ref, theta


def make(parts, variant, base=None, **kw):
    cfg, cm, sel, act, ref, theta = parts
    return SGDSPolicy(base or PriorityBase(), cm, sel, act, ref, theta, cfg, variant=variant, **kw)


def shift(parts, pol, seed=200, sc="MassCasualty"):
    env = HospitalEnv(parts[0], mode="host")
    return pd.DataFrame(run_shift(env, pol, seed, sc))


def test_feature_lookups_match_env_order():
    """Feature-name lookups match the environment's observation order."""
    assert IDX["msg_class"] == 5 and [IDX[f] for f in LOADS] == [8, 9, 10, 11, 12]
    assert IDX["msg_complexity"] == 6 and IDX["msg_hss"] == 7 and IDX["host_cpu"] == 3
    assert len(FEATURES) == 16
    obs = np.zeros(16, np.float32)
    for cid, k in enumerate(CLASSES):
        obs[IDX["msg_class"]] = cid / 2
        assert msg_class(obs) == k


def test_config_section_matches_selection():
    """configs/sev.yaml sgds: holds the validation-selected settings and the default behaviour."""
    sg = load_config(ROOT / "configs" / "sev.yaml")["sgds"]
    assert (sg["rho_min"], sg["e_budget"], sg["l_budget"]) == (0.5, 1.10, 1.10)
    assert sg["hard_budget"] is False and sg["trigger"] == "noinv" and sg["local_rule"] == "AU"
    assert (sg["margin"], sg["window"], sg["min_count"]) == (0.02, 200, 10)
    assert all(sg[k] == DEFAULTS[k] for k in DEFAULTS)
    chosen = RES / "chosen.json"
    if chosen.exists():
        ch = json.loads(chosen.read_text())["chosen"]
        assert all(sg[k] == v for k, v in ch.items())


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
    obs[[IDX[f] for f in LOADS]] = 1.0                                  # every server full
    for _ in range(50):
        pol.flags["Informative"].append(1)                              # Informative at target
        pol.flags["Alert"].append(1)                                    # Alert at target
        pol.flags["Urgent"].append(0)                                   # Urgent far behind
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


class _Fixed:
    """Base policy that always proposes one action (test helper)."""
    mode = "host"

    def __init__(self, a):
        self.a = a

    def migrate(self, obs):
        return False

    def act(self, obs, env=None):
        return self.a


def _state(pol, sc="Normal"):
    """Informative message, empty servers, all classes at target; budget sums at the reference means."""
    pol.start_shift(sc)
    for k in CLASSES:
        pol.flags[k].extend([1] * 200)
    obs = np.zeros(16, np.float32)
    obs[IDX["msg_complexity"]], obs[IDX["msg_hss"]], obs[IDX["host_cpu"]] = 0.5, 0.2, 0.4
    return obs


@need
def test_local_base_action_replaced_when_server_on_time(parts):
    """In the priced variants a local a0 is replaced when a server is predicted on time."""
    pol = make(parts, "final", base=_Fixed(0))
    obs = _state(pol)
    lat, _, extra = pol.cm.predict(obs, False)
    assert (lat[1:] + pol.margin + extra[1:] < pol.tau).any()           # some server predicted on time
    assert pol.act(obs) != 0
    pol_min = make(parts, "minimal", base=_Fixed(0))                     # minimal: keep a0 when ok
    obs = _state(pol_min)
    ok0 = pol_min.cm.predict(obs, False)[0][0] + pol_min.margin + pol_min.cm.predict(obs, False)[2][0] < pol_min.tau
    assert (pol_min.act(obs) == 0) == bool(ok0)


@need
def test_hard_budget_option(parts):
    """hard_budget False (default): a0 is never budget-blocked; True: a0 is checked like any action."""
    assert make(parts, "final").hard_budget is False
    for hard, expect_local in ((False, True), (True, False)):
        pol = make(parts, "minimal", base=_Fixed(0), hard_budget=hard)
        obs = _state(pol)
        # running mean energy already at the budget: local (5 mJ) is over budget, a server (~0.8 mJ) is not
        pol.E_sum, pol.n = pol.e_budget * pol.E_ref["Normal"] * 100, 100
        pol.L_sum, pol.n_del = 0.0, 100
        pol.local_ok = lambda k: True
        pol.cm = _OkModel(pol.cm)                                        # every action predicted on time
        assert (pol.act(obs) == 0) == expect_local


class _OkModel:
    """Wraps a CompletionModel so that every action is predicted on time (test helper)."""

    def __init__(self, cm):
        self.cm = cm

    def loads(self, obs):
        return self.cm.loads(obs)

    def predict(self, obs, migrated):
        lat, en, extra = self.cm.predict(obs, migrated)
        return np.full(6, 0.1), en, np.zeros(6)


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


@need
@pytest.mark.skipif(not (GOLDEN.exists() and (SEV / "runs" / "ngsac_m_seed0" / "model.pt").exists()),
                    reason="needs tests/data/sgds_golden.json and results/sev/runs/ngsac_m_seed0/model.pt")
def test_regression_golden_actions(parts):
    """The shield gives exactly the saved actions, on-time count, energy and shield counters on a few validation
    shifts (every variant, NG-SAC-M seed 0; priority base; noise 0.05)."""
    from experiments.sgds_run import load_agent
    g = json.loads(GOLDEN.read_text())
    cfg = parts[0]
    st = {k: g["settings"][k] for k in ("rho_min", "e_budget", "l_budget", "local_rule")}
    assert all(load_config(ROOT / "configs" / "sev.yaml")["sgds"][k] == v for k, v in st.items())
    agent = load_agent(cfg, SEV / "runs" / "ngsac_m_seed0")[0]
    bad = []
    for c in g["cases"]:
        base = agent if c["base"] == "ngsac0" else PriorityBase()
        pol = make(parts, c["variant"], base=base, noise=c["noise"], noise_seed=0, **st)
        df = evaluate(pol, scenarios=(c["scenario"],), seeds=(g["eval_seed"],), cfg=cfg, train_seed=0)
        a = df["action"].values.astype(np.int8)
        got = (hashlib.sha256(a.tobytes()).hexdigest(), int(df["on_time"].sum()), pol.stats)
        if got != (c["actions_sha256"], c["on_time"], c["stats"]) or df["energy"].sum() != pytest.approx(c["energy_sum"], abs=1e-9):
            bad.append((c["base"], c["variant"], c["scenario"], c["noise"]))
    assert not bad, f"mismatch vs saved actions: {bad}"


def test_compare_all_seeds_and_families(tmp_path):
    """A --compare prefix collects every <prefix>_seed<s> with model.pt (no screen folders), an exact folder
    name still works, and runs shorter than 300 episodes get their own stats family."""
    import experiments.sgds_run as run
    from experiments.sgds_stats import family_of
    runs = tmp_path / "runs"
    for name in ("m_b0.2_seed0", "m_b0.2_seed1", "m_b0.2_seed3", "m_b0.2_seed0_screen100", "m_b0.2_seed4"):
        (runs / name).mkdir(parents=True)
        if name != "m_b0.2_seed4":                        # seed 4 has no model.pt -> skipped
            (runs / name / "model.pt").write_bytes(b"")
    assert [d.name for d in run.compare_runs(runs, "m_b0.2", [0, 1, 2, 3, 4])] == ["m_b0.2_seed0", "m_b0.2_seed1",
                                                                                  "m_b0.2_seed3"]
    assert [d.name for d in run.compare_runs(runs, "m_b0.2_seed1", [0, 1, 2])] == ["m_b0.2_seed1"]
    assert run.compare_runs(runs, "absent", [0, 1]) == []
    assert "static_penalty_b0.2" in run.DEFAULT_COMPARE and "ours_act_b0.2" in run.DEFAULT_COMPARE
    assert run.COMPARE_SEEDS == [0, 1, 2, 3, 4]
    assert family_of("NG-SAC-M") == "a" and family_of("SGDS-random") == "c"
    assert family_of("ours_act_b0.2") == "b" and family_of("ours_act_b0.2(100ep)") == "v"


def test_cli_settings_precedence():
    """Command line > configs/sev.yaml sgds:; --hard-budget only when given."""
    import experiments.sgds_run as run
    cfg = load_config(ROOT / "configs" / "sev.yaml")
    st = run.shield_settings(run.build_parser().parse_args([]), cfg)
    assert st == {"rho_min": 0.5, "e_budget": 1.10, "l_budget": 1.10, "local_rule": "AU", "hard_budget": False}
    st = run.shield_settings(run.build_parser().parse_args(["--rho-min", "0.3", "--hard-budget"]), cfg)
    assert st["rho_min"] == 0.3 and st["hard_budget"] is True and st["e_budget"] == 1.10
