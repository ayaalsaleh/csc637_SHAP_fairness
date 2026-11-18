# SHAP-Guided Fairness Correction for Healthcare IoT Offloading

Code for the CSC637 project (Aya Al Saleh, Nakhoul Nehra; instructor Dr. Nadine Abbas, LAU).
We build our own simulation of the hospital network of NG-SAC-M [9]
(Bouchemal et al., *Computer Networks* 287, 2026), implement NG-SAC-M in it,
and compare it with baselines and our SHAP-guided fairness correction.

**Status (Nov 18, 2026): SGDS (D20) integrated as the main method (refactor only: agents/sgds.py,
agents/sgds_model.py, experiments/sgds_*.py, configs/sev.yaml `sgds:`, outputs in results/sev/sgds/;
equivalent to the former shap_shield/ code, 0 action mismatches on the full validation split).
Settings chosen on validation (rho_min 0.5, budget 1.10). Next: the SGDS test2 runs (section 0.3).**

Step 2h (Nov 12): severity scope chosen; calibration + baselines redone.
Main setting "sev" (configs/sev.yaml, outputs in results/sev/): message complexity grows with
severity (D10) for **offloaded processing only** (`patients.severity_scope: offload`); local
processing is class-blind, as [9]'s No Offloading row suggests. Chosen over scope "both" by a
fixed rule (mean absolute relative error vs [9]'s 7 Normal numbers: 4.8 % vs 12.7 %, validation
seeds; results/scope_comparison.json). Fitted: a = 0.911, l_loc = 1.355 s, l_off = 0.339 s.
The Step 2g sev setting is kept as "sev_both" (results/sev_both/), the base setting (results/,
a = 0) as the sensitivity check. Next: NG-SAC-M in sev, seeds 0-2, 300 episodes.
---

## 0. Methods and how to reproduce every result

### 0.1 Main method: SGDS, SHAP-Guided Deadline Shield (D20)
NG-SAC-M ([9]) is trained once and then **frozen**. SGDS is a decision-time layer in front of its offloading
action (a shield in the safe-RL sense: Alshiekh et al., "Safe Reinforcement Learning via Shielding", AAAI 2018).
For every message of class k (NG-SAC-M proposes a0):
1. **Completion-time model** (`agents/sgds_model.py`): least squares on NG-SAC-M's validation logs (seeds 0-2,
   validation seeds 100-109), regressors in the form of [9] Eq. 5 (complexity x (1 + 0.2 n_j) plus a saturation
   term). It predicts latency and energy of all 6 actions from the 16 observed features (no simulator access).
   ok(a) = predicted latency + 0.02 s + margin(a) < tau_max (0.7 s).
2. **SHAP reservation**: rho_kj = Step B mean |Delta| of `load_s<j>` for class k (`results/sev/shap_selection.json`),
   normalised by the class maximum. If a higher class k' is below target while k is better served, server j is
   closed to k when rho_k'j >= rho_min and (n_j + 1) / c_j > xbar_k'j (xbar from `shap_selection_act.json`, D15).
3. **SHAP-priced choice**: among on-time, non-reserved, within-budget servers take the lowest SHAP cost
   c_j = sum_k' (1 - q_k') rho_k'j, then the lowest energy; a0 is kept when it is one of the cheapest.
   **Local actions are replaced when a server is predicted on time** (local processing is never a priced
   candidate; it is slower and costs 5 mJ vs 0.8 mJ, [9] Table 5). If no server is on time: local processing
   for Alert/Urgent below target, else the non-reserved server with the lowest predicted latency.
4. **Hard budgets**: an override is allowed only if the shift's running mean energy / latency stay
   <= 1.10 x NG-SAC-M's validation means per scenario (`results/sev/sgds/refs.json`). **NG-SAC-M's own action
   is never budget-blocked** (default `sgds.hard_budget: false`, used for every reported result); the option
   `sgds.hard_budget: true` (or `--hard-budget`) also checks the base action against the budget.

q_k = min(on-time share of the last 200 class-k messages of the shift / theta_k, 1), noinv targets (D17).
Settings: `configs/sev.yaml`, section `sgds:` (each with its source). rho_min 0.5 and budget 1.10 were chosen on
the validation split only (`experiments/sgds_select.py`: grid rho_min {0.3, 0.5, 0.7} x budget
{1.05, 1.08, 1.10}, plan section 13 rule with the noinv CTFI; `results/sev/sgds/chosen.json`, `select_grid.csv`).
Ablations (`--variants`): off (NG-SAC-M alone), rescue (no SHAP), minimal (reservation only), uniform (rho = 1,
~V3), random (SHAP values permuted over servers, ~V2), speed (rho = 1/lambda_j, physics instead of SHAP).
Code: `agents/sgds.py` (SGDSPolicy, a wrapper around any frozen base policy; PriorityBase),
`agents/sgds_model.py`, `experiments/sgds_run.py`, `sgds_select.py`, `sgds_stats.py`; tests in `tests/test_sgds.py`.
`shap_shield/` only holds compatibility aliases of these modules.

### 0.2 Training-time variant: ours_act (D15)
The same SHAP information used as a reward term during training: NG-SAC-M retrained with
r_extra = -beta kappa w_k (1 - q_k)(1 + gamma_k g) for late messages (`reward/act_reward.py`,
`experiments/act_select.py`), beta 0.2, seeds 0-4. Its ablations v1_act / v2_act and the other revision
variants (ours_act_lag D16, ours_act_q D18, ours_act_q_con D19) are in section 5. SGDS can also run over
ours_act (`--base ours_act_b0.2`).

### 0.3 Reproduce (main setting, from the project root; every number comes from the Parquet logs)
| # | What | Command | Where / time |
|---|---|---|---|
| 1 | Calibration (frozen files are included) | `python -m experiments.calibrate_scenarios`; `python -m experiments.calibrate_severity --config configs/sev.yaml` | laptop, ~2 min |
| 2 | Rule baselines | `python -m experiments.run_baselines --config configs/sev.yaml` | laptop, ~1 min |
| 3 | Train NG-SAC-M, static penalty, ours_act (300 episodes, seeds 0-4) | `python -m experiments.train --config configs/sev.yaml --method <method> [--beta 0.2] --seed <s> --episodes 300 --device cuda` | GPU, hours each |
| 4 | Evaluate a run (eval / validation / test2 split) | `python -m experiments.evaluate --config configs/sev.yaml --run results/sev/runs/<run> --split <split>` | laptop, minutes |
| 5 | Targets (D11, D14, D17) | `python -m experiments.theta --config configs/sev.yaml --freeze`; same with `--parity`; with `--noinv` | seconds |
| 6 | Step B SHAP, D15 statistics | `python -m experiments.shap_select --config configs/sev.yaml`; `python -m experiments.act_select --config configs/sev.yaml` | ~30 min / seconds |
| 7 | beta selection (validation) | `python -m experiments.select_beta --config configs/sev.yaml --method <method> ...` | seconds |
| 8 | Step 4 tables (training-time methods) | `python -m experiments.analyze --config configs/sev.yaml [--split test2 --methods ...]` | minutes |
| 9 | SGDS model fit + validation ablations | `python -m experiments.sgds_run --refit --split validation --runs 10 --variants off final rescue minimal uniform random speed --tag abl` | laptop, ~15 min |
| 10 | SGDS settings (validation) | `python -m experiments.sgds_select` | laptop, ~10-15 min |
| 11 | SGDS test2 runs + statistics | final, compare, act, base, noise05, noise10, then `python -m experiments.sgds_stats --tags ...` (exact commands: docs/PROGRESS.md, Nov 18 refactor entry) | laptop CPU, ~1 s per shift |

SGDS outputs (`results/sev/sgds/`, tag = `<split>_r<runs>_<tag>`): `per_run_*.csv` (one row per shift),
`seed_level_*.csv`, `summary_*.csv`, `summary_by_scenario_*.csv`, `shield_stats_*.csv` (override counts),
`model_check_*.json` (completion-model accuracy on all 6 actions), `config_*.json`. `sgds_stats` writes
`final_summary.csv`, `final_tests.csv` (Welch on seed means + paired Wilcoxon / Welch on runs, Holm) and
`final_criteria.csv` (CLAUDE.md success criteria per scenario).

## 1. Setup (once per computer)

You need **Python 3.10 or newer** and **VS Code** (with the Python extension).

1. Unzip the folder somewhere simple, e.g. `Documents/csc637_fairness`.
2. Open VS Code → **File → Open Folder…** → choose `csc637_fairness`.
3. Open a terminal inside VS Code: **Terminal → New Terminal**.
4. Create a virtual environment (a private Python for this project):

   | Windows (PowerShell) | macOS / Linux |
   |---|---|
   | `python -m venv .venv` | `python3 -m venv .venv` |
   | `.venv\Scripts\Activate.ps1` | `source .venv/bin/activate` |

   Your prompt now starts with `(.venv)`. Do this "activate" line every time
   you open a new terminal. On Windows, if PowerShell refuses to run the
   script, run once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
5. Install the packages:
   ```
   pip install -r requirements.txt
   ```
6. In VS Code, press `Ctrl+Shift+P` → **Python: Select Interpreter** → pick the
   one inside `.venv`.

## 2. Run (in this order)

All commands are run from the project folder, with `(.venv)` active.

| # | Command | What it does | Time |
|---|---|---|---|
| 1 | `python -m pytest -q` | 6 sanity checks; must say `6 passed` | seconds |
| 2 | `python -m experiments.calibrate_scenarios` | Patient-condition mix per scenario → `results/scenario_mix.json` | ~1 s |
| 3 | `python -m experiments.calibrate_latency` | Fits ℓ_loc, ℓ_off → `results/latency_calibration.json` | ~15 s |
| 4 | `python -m experiments.run_baselines` | No Offloading + priority rule, 4 scenarios × 30 runs → logs + summary | ~30 s |

Steps 2 and 3 are already done and their JSON files are included, so you can
go straight to step 4. Re-run 2 and 3 only if you change `configs/default.yaml`
(then re-run 4 as well). Quick check with fewer runs: `python -m experiments.run_baselines --runs 5`.

**Outputs** (all in `results/`):
- `scenario_mix.json`, `latency_calibration.json`: frozen calibration (commit these).
- `logs/<method>_seed0_<scenario>.parquet`: one row per message (not committed; regenerated).
- `baseline_summary.csv`: mean metrics per method and scenario.

To read a log in Python:
```python
import pandas as pd
df = pd.read_parquet("results/logs/priority_rule_seed0_Normal.parquet")
df.groupby("class")["on_time"].mean()      # D_k per class
```

## 2b. Settings: sev (main), sev_both and base (sensitivity checks)

From Step 2g on, every script takes `--config`:

| Setting | Config | Complexity | Outputs | Role |
|---|---|---|---|---|
| sev | `configs/sev.yaml` | offloaded: c = U(0.5, 1.5) × (1 + a·HSS); local: U(0.5, 1.5) | `results/sev/` | **main** (Step 2h) |
| sev_both | `configs/sev_both.yaml` | c = U(0.5, 1.5) × (1 + a·HSS), local and offloaded | `results/sev_both/` | check (the Step 2g sev) |
| base | `configs/default.yaml` (default) | c = U(0.5, 1.5) (a = 0) | `results/` | sensitivity check |

The configs differ only in `setting`, `patients.severity_a` and `patients.severity_scope`
(`both` by default, so the base and Step 2g results are unchanged). Calibration files, logs,
runs and summaries never mix: `env.config.results_dir(cfg)` gives the folder, load_config
refuses a calibration file fitted with another scope, and evaluate.py refuses a model trained
in another setting (meta.json stores `setting`, `severity_a`, `severity_scope`).
`results/scenario_mix.json` is shared (the condition mix does not depend on complexity).
With a = 0 the env is bit-identical to the base env (tests/test_step2g.py; base logs rerun
identically after Step 2h too). Logs have a `complexity_local` column (the complexity used if
processed locally; equal to `complexity` in scope both).

```powershell
python -m experiments.calibrate_severity --config configs/sev.yaml   # ~1 min -> results/sev/latency_calibration.json
python -m experiments.run_baselines --config configs/sev.yaml        # + --split validation
python -m experiments.compare_scope                                  # sev_both vs sev -> results/scope_comparison.json
python -m experiments.train --config configs/sev.yaml --seed 0 --episodes 300
python -m experiments.evaluate --config configs/sev.yaml --run results/sev/runs/ngsac_m_seed0
```

**Why (D10).** In the base env, NG-SAC-M is class-blind (D_I ≈ D_A ≈ D_U ≈ 0.80), while [9]
reports MDR 72.8 % but Urgent MDR 39.7 % (Table 13) and 38.6-40.4 % Urgent in all scenarios
(Table 15), without saying why. As for latency (D2), we calibrate to the published result.
[9] reports only overall and Urgent MDR; Alert and Informative are outputs of our model.

**Why offload scope (Step 2h).** With severity scaling local complexity too (sev_both), No
Offloading's Urgent rate is 11 % (eval) vs [9]'s 33.8 %; in [9] it is close to No Offloading's
overall MDR (31.9 %), so [9]'s local processing looks class-blind. Rule fixed before running:
the smaller mean absolute relative error (MARE) against [9]'s 7 Normal numbers wins
(`experiments/compare_scope.py`, per-run means from the Parquet logs, Normal; decided on the
validation seeds 100-109, eval seeds 42-71 as a check):

| [9] Normal number | [9] | sev_both, val | sev (offload), val | sev_both, eval | sev (offload), eval |
|---|---|---|---|---|---|
| No Offloading MDR | 31.9 % | 31.4 % | 30.0 % | 31.6 % | 30.4 % |
| No Offloading Urgent | 33.8 % | 10.9 % | 29.1 % | 11.1 % | 31.1 % |
| Priority rule MDR | 42.4 % | 44.4 % | 41.0 % | 45.5 % | 42.1 % |
| Priority rule Urgent | 76.5 % | 80.2 % | 79.3 % | 79.2 % | 78.6 % |
| Priority rule latency | 0.768 s | 0.712 s | 0.748 s | 0.705 s | 0.740 s |
| Proxy Urgent | 39.7 % | 38.8 % | 41.2 % | 35.8 % | 36.4 % |
| Proxy latency | 0.62 s | 0.619 s | 0.619 s | 0.623 s | 0.622 s |
| **MARE** | | 12.7 % | **4.8 %** | 14.0 % | **4.0 %** |

**Joint calibration of sev** (`experiments/calibrate_severity.py`, Normal, seeds 1000-1009,
pooled rates; results/sev/latency_calibration.json). In scope offload l_loc does not depend on
a, so it equals the base value.

| Fitted | Target ([9]) | Ours |
|---|---|---|
| l_loc = 1.3554 s | No Offloading latency 0.834 s (Table 6) | 0.834 s |
| l_off = 0.3395 s | NG-SAC-M proxy latency 0.62 s (Table 6) | 0.620 s |
| a = 0.9110 | proxy Urgent on-time 39.7 % (Table 13) | 39.8 % |

| Check (not fitted) | Ours (calibration seeds) | [9] |
|---|---|---|
| Proxy overall MDR, Normal | 64.7 % | 72.8 % |
| Proxy Alert / Informative, Normal | 58.2 % / 67.6 % | not reported |
| Proxy Urgent, Flu / COVID / Mass Casualty | 37.1 / 38.5 / 38.7 % | 38.6-40.4 % (Table 15) |
| Priority rule latency / MDR / Urgent, Normal | 0.733 s / 42.5 % / 73.0 % | 0.768 s / 42.4 % / 76.5 % |
| No Offloading MDR / Urgent, Normal | 30.5 % / 30.5 % | 31.9 % / 33.8 % |

**Baselines in sev, Normal, evaluation seeds 42-71** (`results/sev/baseline_summary.csv`, per-run means):

| Method | MDR | D_I | D_A | D_U | Latency | [9] MDR / Urgent / latency |
|---|---|---|---|---|---|---|
| No Offloading | 0.304 | 0.302 | 0.315 | 0.311 | 0.840 s | 31.9 % / 33.8 % / 0.834 s |
| Priority rule | 0.421 | 0.302 | 0.916 | 0.786 | 0.740 s | 42.4 % / 76.5 % / 0.768 s |
| NG-SAC-M proxy* | 0.646 | 0.682 | 0.548 | 0.364 | 0.622 s | 72.8 % / 39.7 % / 0.62 s |

\* calibration only, class-blind; not a baseline. Only about 25 Urgent messages per Normal
shift, so the proxy's Urgent rate is noisy (36.4 % eval, 41.2 % validation, 39.8 % calibration).
The Step 2g numbers of sev_both are in docs/PROGRESS.md (Step 2g entry) and results/sev_both/.

## 3. Base-setting results (30 runs per scenario; sensitivity check since Step 2g)

Latency calibration revised in Step 2e (D2, Nov 11): ℓ_loc = 1.355 s (No Offloading → 0.834 s),
ℓ_off = 0.407 s (NG-SAC-M proxy → 0.620 s). Before, ℓ_off = 0.640 s (fitted on the priority rule).

| Method | Scenario | MDR | Urgent MDR | D_I | D_A | D_U | Latency (s) | Offload % |
|---|---|---|---|---|---|---|---|---|
| No Offloading | Normal | 0.304 | 0.311 | 0.302 | 0.315 | 0.311 | 0.840 | 0 |
| Priority rule | Normal | 0.436 | 0.947 | 0.302 | 0.957 | 0.947 | 0.715 | 20.5 |
| Priority rule | Flu Outbreak | 0.539 | 0.850 | 0.305 | 0.851 | 0.850 | 0.644 | 43.0 |
| Priority rule | COVID Wave | 0.620 | 0.749 | 0.314 | 0.751 | 0.749 | 0.610 | 70.1 |
| Priority rule | Mass Casualty | 0.664 | 0.692 | 0.327 | 0.707 | 0.692 | 0.604 | 90.3 |
| NG-SAC-M proxy* | Normal | 0.647 | 0.649 | 0.645 | 0.655 | 0.649 | 0.623 | 88.6 |

\* Calibration only (`agents.rules.NGSACProxy`): 11.3 % local, 88.7 % to a uniformly drawn
server, class-blind. Not a baseline; it stands in for NG-SAC-M only in this check.

**Check against NG-SAC-M (Normal, 8-hour shift, [9] Tables 6 and 13):**

| | Ours | [9] |
|---|---|---|
| No Offloading latency / MDR / Urgent MDR | 0.840 s / 30.4 % / 31.1 % | 0.834 s / 31.9 % / 33.8 % |
| Priority rule latency / MDR / Urgent MDR | 0.715 s / 43.6 % / 94.7 % | 0.768 s / 42.4 % / 76.5 % |
| Priority rule offload share | 20.5 % | 21.3 % |
| NG-SAC-M (proxy) latency / MDR / Urgent MDR | 0.623 s / 64.7 % / 64.9 % | 0.62 s / 72.8 % / 39.7 % |

No Offloading and the proxy hit their fit targets (0.834 s and 0.62 s on calibration seeds
1000-1009; 0.840 s and 0.623 s on evaluation seeds 42-71). The priority rule is now a check:
its latency (0.715 s) is close to [9]'s, but its Urgent MDR (94.7 %) is well above [9]'s 76.5 %,
because offloads are faster now. The proxy is class-blind, so its Urgent MDR says nothing about
the trained NG-SAC-M's Urgent gap. The priority rule's Urgent MDR falls in heavier scenarios
as the servers fill up.

## 3b. Step 2: NG-SAC-M

NG-SAC-M ([9] Sec. 4, Algorithm 1) is in `agents/ngsac_m.py` (+ `networks.py`, `buffer.py`);
all hyperparameters are in the `ngsac:` section of `configs/default.yaml` ([9] Table 5).

```powershell
python -m experiments.train --seed 0 --episodes 30     # short learning check
python -m experiments.train --seed 0                   # full run, 300 episodes (GPU machine)
python -m experiments.train --seed 0 --resume          # continue a stopped run from ckpt.pt
python -m experiments.evaluate --run results/runs/ngsac_m_seed0            # 4 scenarios x 30 runs
python -m experiments.evaluate --run results/runs/ngsac_m_seed0 --runs 2   # quick check
```

Options: `--device auto|cpu|cuda`, `--ckpt-every 10` (episodes between checkpoints),
`--out <folder>`. Without `--resume`, an existing `train_log.csv` in the run folder is deleted.

**Outputs** in `results/runs/ngsac_m_seed<s>/`:
- `train_log.csv`: one row per episode (scenario, return, MDR, D_I/D_A/D_U, latency, energy,
  offload %, migrations, mean losses, seconds).
- `ckpt.pt`: latest checkpoint with the replay buffer (for `--resume`); `model.pt`: final weights.
- `meta.json`: method, seed, episodes done, total steps, RNG state.
- `eval_summary.csv`: per-scenario means from `evaluate`; the per-message logs go to
  `results/logs/ngsac_m_seed<s>_<scenario>.parquet`.

**Training details:** the scenario cycles Normal → FluOutbreak → COVIDWave → MassCasualty every
episode (D3). The first 512 steps use random actions and no migration (warm-up). During training
the migration decision is sampled from M(s); at evaluation it is the argmax. The migration net
is trained on the pre-migration observation.

**Time per episode (Aya's laptop, CPU, 12 cores, torch 10 threads, Nov 11):** episode 0 is
all warm-up (0.1 s). In the 30-episode run (`python -m experiments.train --seed 0 --episodes 30`,
31 min in total), learning episodes (2,000 gradient updates each) took 47-99 s, mean 64 s;
episodes 16-29, with nothing else running, took 47-56 s. An earlier 3-episode test under heavier
load took 185-202 s per episode. Estimate for 300 episodes on this laptop: about 4-5.5 h.
Full runs still go to a GPU machine (section 6) unless Aya decides otherwise.

## 3c. Static fairness penalty (reward add-ons)

`experiments/train.py` has a reward add-on hook: an optional term added to NG-SAC-M's shaped
reward r' at the step the message is handled. An add-on is a callable `addon(rec, scenario)`
that receives the env's step record (class, on_time, delivered, latency, `s_<feature>` state
features, ...). Add-ons live in `reward/` and are registered in `reward.ADDONS`. `ngsac_m` has
none, so its reward is unchanged. Step C (F_SHAP) and the ablations V1-V3 will use the same hook.

The static penalty (`reward/static_penalty.py`, plan section 13.2, D4) is
F_static = -beta_s * w_k for every late message (delivered late or not delivered), with fixed
w = (Informative 0.25, Alert 0.5, Urgent 1.0). beta_s comes from `static_penalty.beta` in the
config or from `--beta`. The grid is {0.05, 0.1, 0.2, 0.5}.

```powershell
python -m experiments.train --method static_penalty --beta 0.1 --seed 0
python -m experiments.evaluate --run results/runs/static_penalty_b0.1_seed0
```

Runs go to `results/runs/static_penalty_b<beta>_seed<s>/`, and logs go to
`results/logs/static_penalty_b<beta>_seed<s>_<scenario>.parquet` (with a `beta` column).
`train_log.csv` gets an extra `addon` column (the episode's sum of penalty terms, included in
`return`). `ckpt.pt` is git-ignored; `model.pt`, `train_log.csv`, `eval_summary.csv` and
`meta.json` are kept.

## 4. Code layout

```
configs/default.yaml        every setting, with its source ([9] or "plan"); base setting
configs/sev.yaml            main setting: same, plus severity_a and severity_scope offload (D10, Step 2h); results/sev/
configs/sev_both.yaml       the Step 2g sev setting (severity_scope both), kept as a check; results/sev_both/
env/
  config.py                 loads the YAML + calibration files
  patients.py               vitals (Table 3), HSS and classes (Eqs. 2-3)
  devices.py                batteries, storage, connectivity, migration utility (Eq. 4, Eq. 14)
  servers.py                10-step load window, latency, energy, Nash potential (Eqs. 5-6)
  hospital_env.py           the Gymnasium environment (16-feature state, actions 0..5, reward Eqs. 10-11)
agents/rules.py             No Offloading, priority rule (+ EarliestFinish, diagnostic only)
agents/ngsac_m.py           NG-SAC-M (+ networks.py, buffer.py); n_state 16 (19 for ours_act_q, ours_act_q_con; D18, D19)
agents/q_obs.py             D18: shortfall observation q_I, q_A, q_U (tracker + evaluation wrapper)
reward/                     reward add-ons: static_penalty.py (D4), shap_reward.py (F_SHAP = ours, V1-V3; D12)
fairness/metrics.py         D_k, q_k, CTFI, inversions, MDR, server-load Jain
experiments/
  calibrate_scenarios.py    step 2
  calibrate_latency.py      step 3 (base setting)
  calibrate_severity.py     sev settings: joint fit of a, l_loc, l_off (D10)
  compare_scope.py          Step 2h: severity_scope choice by MARE vs [9]'s 7 Normal numbers
  run_baselines.py          step 4
  theta.py                  theta_k (D11); --freeze writes <results>/theta.json + theta_eval.json;
                            --parity (D14) theta_parity.json; --noinv (D17) theta_noinv.json
  analyze.py                Step 4 tables, tests, figures; --split test2 --methods ... (D17 primary)
  bounds.py                 diagnostic upper bounds on test2 (MILP, empty-server share, earliest finish)
  select_beta.py            beta rule (validation; NG-SAC-M reference = mean over its seeds)
  shap_select.py            Step B: SHAP selection (GradientExplainer), omega, xbar, kappa (D12), figures
                            (--candidates ctrl: load_s1-s5 only, shap_selection_ctrl.json, D13)
  runner.py                 runs a policy for full shifts and collects logs
agents/sgds.py              D20 SGDS shield (main method): SGDSPolicy wrapper over a frozen base policy, variants, PriorityBase
agents/sgds_model.py        D20 completion-time / energy model ([9] Eq. 5 form), refs E_ref / L_ref, model check
experiments/sgds_run.py     SGDS evaluation (+ --compare: competitors with all seeds); outputs in results/sev/sgds/
experiments/sgds_select.py  SGDS rho_min / budget on validation -> results/sev/sgds/chosen.json
experiments/sgds_stats.py   SGDS test2 statistics and criteria (final_summary / final_tests / final_criteria.csv)
experiments/outage.py       D21 ServerOutage stress test (existing models, test2); outputs in results/sev/outage/
shap_shield/                compatibility aliases of the SGDS modules above (old commands still work)
tests/                      sanity checks (env, agent, reward add-ons, SGDS incl. equivalence; data/sgds_golden.json)
results/                    outputs
```

**Two handling modes** in `HospitalEnv(mode=...)`:
- `"random"`: each message goes to a random staff device (methods without migration).
- `"host"`: one agent on one host device, with migration (NG-SAC-M). Call
  `env.pre_step(migrate=...)` before `env.step(action)`; the migration network decides there.

Each log row also stores `reward`, `phi` and `phi_next` (the Nash potential before and after
the step), which NG-SAC-M's critic and shaping term need.

## 5. Decisions

Agreed in the plan (section 17): D1 complexity scales latency; D2 ℓ_off fitted so a heavy-offloading
NG-SAC-M proxy (88.7 % offloaded, uniform servers) gives [9]'s 0.62 s, with the priority rule's
0.768 s as a check (revised in Step 2e; was: fit on the priority rule); D3 cycle scenarios across training episodes; D4 static penalty with fixed
weights; D5 run-level tests as a secondary check; D6 network sizes: actor 16-256-256-128-6
and migration net 16-64-32-2 as in [9] Sec. 4.4, critics 17-256-256-6 (ours; [9] does not
give them). Changed Nov 11 after the Step 2a review (was 2 × 256 for all three).

**New**
- **D7 — connectivity decay** (`devices.conn_decay_weight`). [9] Eq. 14 blends with weight
  0.05·δ, so connectivity never falls below ~76 % and the "connectivity < 50 %" failure never
  happens. We keep the literal 0.05 for now. Setting 1.0 gives a full linear decay to C_min.
- **D8 — Normal-patient share.** With [9]'s HSS, 60 % Normal patients cannot give 80 %
  Informative messages. We match the Urgent/Alert shares of Table 4 exactly and raise the Normal
  share only as needed (Normal 84 %, Flu 50 %, COVID 18 %, Mass Casualty 6 %).
- **D9 — offloaded messages on a dead device** (`devices.dead_device_drops_offloaded`).
  `false` (default): only local processing needs a live device. This reproduces [9] Table 13
  (priority rule 39.2 % / 74.1 % Urgent vs 42.4 % / 76.5 %). With `true` it drops to about
  35 % / 52 %.
- **D10 — severity-dependent complexity** (Step 2g, approved by Aya and Nakhoul, Nov 12;
  `patients.severity_a`, `patients.severity_scope`). Offloaded complexity c = U(0.5, 1.5) × (1 + a·HSS);
  since Step 2h (scope offload) local latency uses the base U(0.5, 1.5) draw. a fitted jointly with
  l_loc and l_off so the NG-SAC-M proxy's Urgent on-time rate is [9]'s 39.7 % (a = 0.911). Scope
  chosen by the smaller MARE vs [9]'s 7 Normal numbers (4.8 % vs 12.7 % for scope both). The
  msg_complexity feature is the offloaded c scaled by (c − 0.5) / (1.5(1 + a) − 0.5), the old
  scaling for a = 0. Main setting: sev (results/sev/); sev_both (Step 2g, results/sev_both/) and
  base (a = 0, results/) are sensitivity checks.
- **D11 — targets** (Step 3a, agreed by Aya and Nakhoul, Nov 13). theta_k per scenario = the
  largest class-k mean D_k (mean over a method's seeds, never a max over seeds) over
  {NG-SAC-M (3 seeds), priority rule} only. The static penalty is a competitor, scored like our
  method, and never sets targets. Frozen from the validation logs (`results/sev/theta.json`, with
  provenance); `results/sev/theta_eval.json` (evaluation logs) is for reporting only.
  `python -m experiments.theta --config configs/sev.yaml --freeze`.
- **D12 — equal penalty strength** (Step 3a, agreed by Aya and Nakhoul, Nov 13). Our term is much
  smaller per late message than the static −β·w_k, so it is scaled by a constant
  κ = mean static penalty per late message / mean unscaled SHAP penalty per late message (both at
  β = 1, Step B selection), both over the same messages: NG-SAC-M's late messages on the validation
  seeds (3 seeds) in the (scenario, class) pairs where our term is active, q_k < 1 under the frozen
  theta (revised Nov 13; pairs where NG-SAC-M sets the target, q_k = 1, are left out). κ is fixed once before training and saved in `results/sev/shap_selection.json`;
  V1-V3 get their own κ by the same rule. Static penalty and ours then use the same β grid
  {0.05, 0.1, 0.2, 0.5} and the same selection rule.
  Features constant within a class (msg_class) are excluded from F*_k and from V2's draw before
  ranking, since |x − x̄| = 0 (Nov 13).
- **D13 — controllable features variant `ours_ctrl`** (Aya, Nov 14, a change made after the Nov 14
  validation screen). The same term as ours (same formula, window, θ, D12 rule for κ), but F*_k is
  chosen only from the server-load features load_s1–load_s5. These are the part of the state the
  offloading action can change; features outside the agent's choice (battery, network) can't
  steer it. Same top-3 / at-least-2-of-3-seeds / ω / x̄ rules and the same constant-in-class
  exclusion. It reuses the saved SHAP values (`results/sev/shap/phi_seed<s>.parquet`), so there is
  no new SHAP run. It is saved in `results/sev/shap_selection_ctrl.json` with its own κ;
  `shap_selection.json` and `ours` are unchanged. Command:
  `python -m experiments.shap_select --config configs/sev.yaml --candidates ctrl`. Runs go in
  `runs/ours_ctrl_b<β>_seed<s>`, and β uses the same grid and rule (`select_beta --method ours_ctrl`).
- **D14 — parity targets as a sensitivity analysis** (Aya, Nov 16): parity targets added as a
  sensitivity analysis; frozen targets remain primary. θ_k^parity = NG-SAC-M's overall MDR per
  scenario on the validation split (per run, mean over runs per seed, mean over seeds 0-2), the same
  for all three classes, saved in `results/sev/theta_parity.json`
  (`python -m experiments.theta --config configs/sev.yaml --parity`). `experiments.analyze` reports
  q_k, CTFI, the CTFI tests and the criteria under both sets (`theta` = frozen / parity). The frozen
  D11 `theta.json` is unchanged and is the only target set used for κ, β and the primary results.
- **D15 — action-aware SHAP correction `ours_act`** (Aya, Nov 16; revision after the Step 4
  results; final comparison on the test2 split; g revised the same day before any training).
  For late messages only: r_extra = −β κ w_k (1 − q_k)(1 + γ_k g), with the D4 class weights w_k and
  q_k from the last 200 class-k messages per scenario against the **parity** targets
  (`theta_parity.json`). g is action-aware and covers all 5 servers: for a message sent to server j,
  g = max(0, (load_j − x̄_jk) / sd_jk), x̄_jk and sd_jk = mean and std of server j's load over π_0's
  on-time class-k validation messages that were sent to server j; local processing gives g = 0.
  γ_k = (sum of mean|Δ| over load_s1–s5) / (max mean|Δ| over all 16 features), from Step B's
  `shap_selection.json`, so SHAP decides how strongly load counts per class. Own κ (D12 rule; active
  pairs = pairs below the parity target). Ablations: `v1_act` (factor 1; isolates the SHAP term) and
  `v2_act` (same structure, with γ_k |z| of one random non-server feature per class, not load_s* nor
  msg_class, seed `act_reward.v2_seed` = 0; tests the SHAP selection), each with its own κ.
  3-sigma outlier cap (Aya, Nov 16): g = min(3, max(0, z)) for ours_act / ours_act_lag and
  min(3, |z|) for v2_act. v2_act's draw is kept as drawn (fixed seed; redrawing would be selection);
  note: v2_act's Urgent feature (msg_complexity) is linked to lateness but not actionable.
  Set-up: `python -m experiments.act_select --config configs/sev.yaml` → `results/sev/shap_selection_act.json`.
- **D16 — `ours_act_lag`, Lagrangian strength** (Aya, Nov 16; revision after the Step 4 results; final
  comparison on the test2 split). `ours_act` with a per-scenario β_s updated after each episode:
  β_s ← clip(β_s + η(θ_U − D_U,window) − η max(0, E_ep/E_ref − 1.10), 0, 2), θ_U from the parity
  targets, E_ref = NG-SAC-M mean energy per message per scenario (validation), β_s starts at 0.2,
  κ = the `ours_act` κ. `--eta` sets η; `train_log.csv` gets beta_s, beta_s_next, D_U_window,
  energy_ratio_ref per episode. Runs: `runs/ours_act_lag_eta<η>_seed<s>`. Note: the revision selects
  on parity targets; frozen targets still reported (`select_beta` defaults to `theta_parity.json`
  for ours_act, ours_act_lag, v1_act, v2_act; `--theta results/sev/theta_parity.json` for the static
  penalty writes `beta_static_penalty_parity.json`; the frozen-target CTFI is printed and saved too).
- **D17 — no-inversion targets, primary CTFI for the test2 comparison** (Aya, Nov 16). θ_k^noinv =
  NG-SAC-M's Informative on-time rate D_I per scenario (validation, per run, mean over runs per seed,
  mean over seeds 0-2), the same for all three classes ("no class served worse than the benchmark's
  best-served class"). `python -m experiments.theta --config configs/sev.yaml --noinv` →
  `results/sev/theta_noinv.json` (never overwrites theta.json or theta_parity.json). Values: Normal
  0.838, FluOutbreak 0.832, COVIDWave 0.821, MassCasualty 0.806. `experiments.analyze --split test2
  --methods ...` reports CTFI under noinv (primary) and frozen, parity (sensitivity); column
  `primary` in summary.csv / criteria.csv; outputs in `results/sev/analysis_test2/`.
- **D18 — `ours_act_q`, the agent observes the class shortfall** (Aya, Nov 16; reason: lets it
  prioritise Urgent only when it is behind). `ours_act` plus 3 observation inputs q_I, q_A, q_U
  (q_k = min(share_k / θ_k^parity, 1), window 200, the reward's rule), so actor, critics and
  migration net have 19 inputs (critics 20 with Φ) for this method only; NG-SAC-M and every other
  method keep 16. Same reward term and κ as `ours_act`, which is its ablation. The observation
  window starts empty at every shift, in training and evaluation alike (the agent sees in training
  what it can know at deployment); the reward's window is unchanged (runs across episodes, as in
  ours_act). Evaluation logs of ours_act_q also store obs_q_I/A/U (the q the agent saw).
  Code: `agents/q_obs.py`; runs `runs/ours_act_q_b<β>_seed<s>`.
- **D19 — `ours_act_q_con`, fairness-aware agent with a direct energy constraint** (Aya, Nov 17;
  motivated by the diagnostic bounds: within-budget optimal routing reaches 74-91 % Urgent by
  spending energy on Urgent and saving it on the other classes). Same as `ours_act_q` (19 inputs,
  action-aware SHAP term, class weights, parity switch, same κ as ours_act) at a fixed β, plus a
  class-weighted energy cost (reason: gap diagnostic; within-budget routing saves energy on
  Informative/Alert and spends it on Urgent, so a uniform cost would also suppress Urgent; revised
  Nov 17 before any D19 run): r_extra_E = −λ_s · c_k · e_msg / E_ref_s on every message, c_k = 1.25 − w_k
  (Informative 1.0, Alert 0.75, Urgent 0.25; w_k = D4 weights), E_ref_s = NG-SAC-M mean energy
  per message in scenario s (validation, as in D16). λ_s adapts per scenario after each episode by
  dual ascent on the total (unweighted) energy: λ_s ← clip(λ_s + η (E_ep_s / E_ref_s − 1.10), 0, 5), start 0; logged per episode in
  train_log.csv (lambda_s, lambda_s_next, energy_ratio_ref, addon_energy). Code:
  `reward/act_reward.ConActReward`; runs `runs/ours_act_q_con_b<β>_eta<η>_seed<s>`;
  `select_beta --betas ... --etas ...` searches the β × η grid (parity targets, same rule).
- **D20 — SGDS, SHAP-Guided Deadline Shield** (Nakhoul, Nov 18; branch sgds-shield, merged on
  merge-sgds; second form of the correction, at decision time instead of training time):
  model-based decision-time layer over frozen NG-SAC-M; selected on validation with the noinv CTFI and the +10% energy/latency rule; tuning grid and design iterations disclosed; NG-SAC-M's own action is never budget-blocked; local actions replaced when a server is predicted on time.
  Details: a completion-time model (least squares on NG-SAC-M's validation logs, regressors in the form of
  [9] Eq. 5) predicts latency and energy of all 6 actions from the 16 observed features; SHAP (Step B
  mean |Delta| of load_s1-s5 per class, `shap_selection.json`) sets server reservations for classes below
  target and a SHAP price c_j for the choice; running-mean energy and latency of the shift are capped at
  budget x E_ref / L_ref (NG-SAC-M validation means). q_k vs the noinv targets (D17), window 200, as D18.
  Grid (validation only): rho_min in {0.3, 0.5, 0.7} x budget in {1.05, 1.08, 1.10}; chosen rho_min 0.5,
  budget 1.10 (`results/sev/sgds/chosen.json`, `select_grid.csv`; also `sgds:` in configs/sev.yaml). Design
  iterations disclosed: a first prototype (`results/sev/sgds/old_prototype/`) and the ablations rescue, minimal,
  uniform, random, speed. test2 comparison: SGDS over NG-SAC-M seeds 0-4; every competitor with all its trained
  seeds (`experiments.sgds_run --compare`, default list; ours_act_q_con screen = variant only). Option
  `sgds.hard_budget` (default false = D20) also budget-checks the base action. Code: agents/sgds.py,
  agents/sgds_model.py, experiments/sgds_*.py; description in section 0.1 (moved from shap_shield/ on Nov 18,
  equivalence-tested).
- **D21 — ServerOutage stress test** (Aya, Nov 18; pre-registered before any result): unseen stress test: server 1 down for steps 167-333 of the shift; tasks sent to it while down are undelivered; its observed load ratio is 1.0 while down; class mixes of Normal and MassCasualty; evaluated on test2 seeds 200-229 with trained models and validation-chosen settings, no retraining or retuning.
  Implementation: opt-in env option, used only by scenarios named `<base>+Outage` (`Normal+Outage`,
  `MassCasualty+Outage`; configs/sev.yaml `outage: {server: 1, start: 167, end: 333}`, steps inclusive,
  0-indexed); a send to the down server is undelivered (failure_reason `outage`, send energy spent, no load
  added); the priority rule's least-loaded choice uses the same observed ratio 1.0. Every other scenario is
  byte-identical (tests/test_outage.py). SGDS keeps its completion-time model (not refitted), settings, and
  the base scenario's targets and E_ref/L_ref. Code: experiments/outage.py; outputs in `results/sev/outage/`;
  figure `experiments.figures --fig outage`.
- **Diagnostic bounds** (ours, Nov 16; diagnostic only, never used for a choice): `experiments/bounds.py`
  fixes the message stream and host trajectory of a reference test2 run (default NG-SAC-M seed 0)
  and reports (a) the MILP optimum of on-time Urgent (HiGHS, 60 s per shift; unconstrained and with
  energy ≤ 1.10 × the reference shift's energy; gap reported), (b) the share on time on an empty
  server or locally, (c) the earliest-finish rule (on the fixed shift and in the real env,
  `agents.rules.EarliestFinish`, not a baseline). Outputs in `results/sev/bounds/`.
- **test2 split** (D15/D16): `evaluate --split test2` uses fresh evaluation seeds 200-229 (logs
  `*_test2.parquet`, `eval_summary_test2.csv`) for the final comparison; the eval split (42-71) is unchanged.
- **SHAP explainer** (Step 3a, ours). shap's DeepExplainer has no rule for `nn.LayerNorm` (our actor,
  [9] Sec. 5.2), and its values fail the additivity check. We use GradientExplainer (expected
  gradients) on the logit of the action taken; its values sum to the logit change within about
  5 % on average (nsamples 200).
- **Undelivered messages' reward** (our choice): only the battery term remains, so a drop earns nothing.

## 6. Where to run

- **Now (environment, baselines, short tests):** your laptop, in VS Code.
- **Full training (NG-SAC-M, our method, ablations):** GPU machine, Kaggle or Colab.
  The same code runs there: `git clone`, `pip install -r requirements.txt`, run the command.
