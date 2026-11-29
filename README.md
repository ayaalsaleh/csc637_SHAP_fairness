# A SHAP-Guided Fairness Correction for Energy- and QoE-Aware Task Offloading in Healthcare IoT

NG-SAC-M [9], a reinforcement-learning offloader for hospital IoT, delivers fewer than half of Urgent messages on time.
We add SGDS, a SHAP-guided shield that overrides the frozen NG-SAC-M only when an urgency class falls below its target.
On the final test split, Urgent on-time delivery rises from 0.479 to 0.800 at the same energy (x1.003).

![Urgent on-time delivery per scenario, test2](results/sev/figures/main/fig9_urgent_scenario.png)

| Method | D_U (Urgent on time) | CTFI (noinv) | Energy ratio E/E_0 |
|---|---|---|---|
| NG-SAC-M [9] | 0.479 +- 0.006 | 0.555 +- 0.008 | 1.000 |
| Priority rule | 0.579 | 0.331 | 1.787 |
| Static penalty | 0.561 +- 0.019 | 0.664 +- 0.025 | 0.997 |
| SHAP-guided reward (ours_act) | 0.562 +- 0.018 | 0.666 +- 0.024 | 0.985 |
| **SGDS (ours)** | **0.800 +- 0.001** | **0.970 +- 0.001** | 1.003 |

test2 split (seeds 200-229), mean over the four scenarios, mean +- std over training seeds (5; the priority rule is
deterministic). Source: `results/sev/sgds/final_summary.csv` (rows `scenario = all`); full table in
[Main results](#main-results-test2-mean-over-the-four-scenarios).

**Authors:** Aya Al Saleh, Nakhoul Nehra
**Course:** CSC637 Pervasive Computing and Wireless Networking, Lebanese American University (LAU)
**Instructor:** Dr. Nadine Abbas
**Paper and poster:** paper: `<link to paper>` · poster: `<link to poster>`

**Status: Complete. Final results on test2 (seeds 200-229).**

## Quick start

Python 3.10 or newer (the final runs used Python 3.14.2 on Windows 11). A GPU is needed only for retraining.
From the project root:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1          # macOS / Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q                 # optional check, about 5 min on a laptop
```

Regenerate the main figures and the paper tables from the saved result files (no trained models, no training):

```powershell
python -m experiments.plot_main_figures   # ~1 min -> results/sev/figures/main/
python -m experiments.make_tables         # ~2 s   -> results/sev/figures/supplementary/tables/
```

fig7 (shift trace) is skipped unless its trace file exists; `python -m experiments.figtrace_run` (~4-5 min, loads
the saved NG-SAC-M seed 0 model) creates it. All commands run from the project root with the virtual environment
active. `results/sev/figures/README.md` lists every figure and table with its data source.

## How the method works

1. **Diagnose NG-SAC-M with SHAP** (Step B): on its validation logs, compare the SHAP values of late and on-time
   messages of each urgency class, to find the state features associated with lateness.
2. **Server weights:** the late-vs-on-time SHAP gap of each server's load (load_s1-s5) becomes a per-class weight
   that marks which servers each class depends on.
3. **The shield checks** every message: the predicted completion time of all 6 actions against the 0.7 s deadline,
   each class's shortfall against its target (last 200 messages), and the shift's energy and latency budget (+10 %).
4. **It overrides only when needed:** NG-SAC-M's action stands unless a class is below target; then SGDS reserves
   the servers that class needs and picks the cheapest on-time server by SHAP cost, within the budget.

Full description: `docs/SGDS.md`.

## Key terms

- **Urgency classes:** Informative, Alert, Urgent (always capitalized). **Fairness** here means each class reaches
  its own on-time target. It is not fairness over servers or devices.
- **D_k:** share of class-k messages delivered within tau_max = 0.7 s ("on time").
- **theta_k, q_k, shortfall:** theta_k is the on-time target of class k; q_k = min(D_k / theta_k, 1); the shortfall
  of class k is 1 - q_k.
- **CTFI** (class-target fairness index) = Jain(q_I, q_A, q_U) x min_k q_k. It equals 1 only when every class
  meets its target.
- **Target sets:** *frozen* (D11): per scenario, the best class-k mean D_k of NG-SAC-M and the priority rule
  (`theta.json`); *parity* (D14): NG-SAC-M's overall MDR for all three classes (`theta_parity.json`);
  *no-inversion* (noinv, D17, primary for test2): NG-SAC-M's Informative D_I for all three classes
  (`theta_noinv.json`). All are computed from validation logs.
- **Priority inversions:** count of D_U < D_A and D_A < D_I (0-2).
- **Guardrails:** Jain's index of on-time delivery across device types and across the 50 patients.
- **Splits:** validation = seeds 100-109 (every choice), eval = 42-71 (used during development),
  **test2** = 200-229 (final comparison, used once).
- **Step A / B / C:** A = train NG-SAC-M (pi_0) and the baselines and fix the targets; B = SHAP analysis of
  pi_0's actor; C = the SHAP-guided correction (reward term or shield). Details in
  [Method details](#method-details-steps-a-c).
- **D-numbers (D1-D21):** design decisions, fixed before the runs they affect; see [Decisions](#decisions-d1-d21).

## Overview

NG-SAC-M [9] is a Nash-guided discrete soft actor-critic agent that offloads patient vital-sign messages in a
hospital network. In its 8-hour shift, it delivers 72.8 % of messages on time overall but only 39.7 % of Urgent ones.
Its fairness measure is Jain's index over server loads, and it has no explainability. We rebuild [9]'s setup as a
simulation (`env/`), re-implement NG-SAC-M in it, and define fairness per urgency class: each class (Informative,
Alert, Urgent) should reach its own on-time target, measured by the class-target fairness index
CTFI = Jain(q_I, q_A, q_U) x min_k q_k. We test two SHAP-guided corrections. The first, **ours_act**, retrains
NG-SAC-M with one extra reward term shaped by SHAP attributions (training time). The second, **SGDS** (SHAP-Guided
Deadline Shield, the main method), keeps NG-SAC-M frozen and overrides its action only when a class is below
target, using SHAP to decide which servers to protect, within hard energy and latency budgets (decision time).
On the final test2 split, SGDS raises Urgent on-time delivery from 0.479 to 0.800 and CTFI from 0.555 to 0.970
compared with NG-SAC-M, with energy x1.003 and latency x0.992. The device and patient guardrails stay within
0.3 % of NG-SAC-M's level or above it ([Main results](#main-results-test2-mean-over-the-four-scenarios)).

## Main results (test2, mean over the four scenarios)

Seeds 200-229, 30 shifts per training seed and scenario. Values are means over the four scenarios, as mean
+- std over training seeds. Energy and latency are ratios to NG-SAC-M (E/E_0, L/L_0). CTFI uses the noinv
targets (D17, primary).

| Method (training seeds) | D_I | D_A | D_U | CTFI (noinv) | E/E_0 | L/L_0 |
|---|---|---|---|---|---|---|
| NG-SAC-M [9] (5) | 0.829 +- 0.008 | 0.658 +- 0.008 | 0.479 +- 0.006 | 0.555 +- 0.008 | 1.000 | 1.000 |
| Priority rule (1, deterministic) | 0.299 | 0.712 | 0.579 | 0.331 | 1.787 | 1.214 |
| Static penalty, beta 0.2 (5) | 0.846 +- 0.007 | 0.708 +- 0.011 | 0.561 +- 0.019 | 0.664 +- 0.025 | 0.997 | 0.966 |
| SHAP-guided reward (ours_act), beta 0.2 (5) | 0.838 +- 0.026 | 0.708 +- 0.005 | 0.562 +- 0.018 | 0.666 +- 0.024 | 0.985 | 0.962 |
| **SGDS (ours)** over NG-SAC-M (5) | 0.842 +- 0.002 | **0.820 +- 0.002** | **0.800 +- 0.001** | **0.970 +- 0.001** | 1.003 | 0.992 |

**Source:** every number comes from `results/sev/sgds/final_summary.csv` (rows `scenario = all`; methods
`NG-SAC-M`, `priority_rule`, `static_penalty_b0.2`, `ours_act_b0.2`, `SGDS-final`; columns `<metric>_mean`,
`<metric>_std`, `energy_ratio`, `latency_ratio`). That file is written by `experiments.sgds_stats` from
`results/sev/sgds/seed_level_test2_r30_*.csv`. The same values appear in
`results/sev/figures/supplementary/tables/main_results.tex`, which also gives MDR, inversions and the v1_act / v2_act
ablations. The priority-rule row is `priority_rule`, the rule as in the baselines; `PriorityRule(host)` in the same
file is the base of the SGDS-over-priority ablation.

Further result files: `results/sev/sgds/final_tests.csv` (Welch t-tests on seed means with Holm-Bonferroni, plus
paired Wilcoxon on runs) and `final_criteria.csv` (success criteria per scenario). In the criteria file, SGDS
meets every criterion in all four scenarios: energy ratio 0.968-1.061, latency ratio 0.940-1.047, device
guardrail 0.998-1.005 and patient guardrail 1.022-1.055 x NG-SAC-M (limit: no more than 5 % below). Every method, SGDS included, still has 2 priority
inversions on average (D_U < D_A < D_I). The stress test is in `results/sev/outage/summary.csv` and `tests.csv`.

## Folder structure

```
configs/        default.yaml (base setting), sev.yaml (MAIN setting, incl. sgds: and outage:), sev_both.yaml (check)
env/            HospitalEnv (Gymnasium): patients, devices, servers, reward ([9] Eqs. 2-6, 10-11, 14)
agents/         ngsac_m.py (+ networks, buffer), rules.py (No Offloading, priority rule), q_obs.py (D18),
                sgds.py (SGDS shield, D20), sgds_model.py (completion-time model)
reward/         static_penalty.py (D4), shap_reward.py (D12), act_reward.py (ours_act, D15-D19)
fairness/       metrics.py: D_k, q_k, CTFI, inversions, MDR, Jain
experiments/    every script (calibration, train, evaluate, theta, shap_select, act_select, select_beta,
                sgds_run / sgds_select / sgds_stats, bounds, outage, plot_main_figures,
                plot_supplementary_figures, plot_alternative_style, shap_plots, make_tables, ...)
tests/          pytest checks
results/sev/    MAIN setting: calibration, theta*.json, shap_selection*.json, runs/ (trained models), logs/,
                sgds/ (final test2 results), bounds/, outage/, figures/ (main/, supplementary/ + tables/,
                alternative_style/, diagnostics/; index of every figure in figures/README.md)
results/, results/sev_both/   sensitivity settings (base a = 0; severity scope "both")
results/archive/base_setting/  early base-setting runs (NG-SAC-M seeds 0-2, static-penalty screen; not used in the paper)
docs/           PROJECT_PLAN.html (full spec), CHANGELOG.md (project log, newest entry first), SGDS.md
references/     README.md: every paper cited in the code and docs
kaggle/         notebook and notes for GPU training on Kaggle
shap_shield/    compatibility aliases of the SGDS modules (old commands still work)
```

`results/sev/` (configs/sev.yaml, D10, severity scope "offload") is the MAIN setting. `results/sev_both/` (scope
"both", the Step 2g setting) and `results/` (base, configs/default.yaml, a = 0) are sensitivity checks; logs of the
settings are never mixed. Every metric, target, SHAP result, figure and table is computed from saved files
(Parquet message logs or the CSV/JSON files derived from them). Pass `--config configs/sev.yaml` for the main
setting. The SGDS, bounds, outage and analysis scripts default to it. `train`, `evaluate`, `theta`, `shap_select`,
`act_select`, `select_beta` and `run_baselines` default to the base config (`configs/default.yaml`), so always pass
it there.

## Full reproduction

### Method details (Steps A-C)

Plan sections 2, 3 and 14 (`docs/PROJECT_PLAN.html`) give the full specification.

**Research question.** Can a SHAP-guided correction (a training-time reward adjustment, or a decision-time shield
over the frozen policy) help NG-SAC-M meet each urgency class's on-time delivery target more fairly than NG-SAC-M,
a static fairness penalty and a priority rule, without unacceptable losses in energy, latency, overall delivery,
or fairness across devices and patients?

**The benchmark.** NG-SAC-M [9]: a discrete soft actor-critic agent on a staff device offloads patient vital-sign
messages: action 0 = process locally, 1-5 = one of 5 edge servers. Twin critics take the Nash potential Phi as a
17th input; the reward is shaped with Psi = -Phi; a migration network moves the agent to a better device. In [9]'s
8-hour shift ([9] Table 13), MDR is 72.8 % overall but only 39.7 % for Urgent messages, while a simple priority
rule reaches 76.5 % Urgent; [9] measures fairness only as Jain's index over server loads (about 0.42) and has no
explainability. We re-implement NG-SAC-M in our own simulation (built from [9]'s reported setup) and compare
every method there; [9]'s tables are used only as a trend check.

**Correction, two forms.** (a) Training-time reward correction (ours_act, D15): retraining NG-SAC-M with one added
reward term that penalizes late messages of classes below target; its reward, Nash critic and migration stay
unchanged. (b) Decision-time SHAP-guided shield (SGDS, D20): NG-SAC-M stays frozen, and a layer in front of its
action overrides it only when SHAP-identified servers must be protected for a class below target, within hard
energy and latency budgets.

- **Step A:** train NG-SAC-M (pi_0), the static penalty and the priority rule. Compute theta_k (D11), CTFI,
  inversions and guardrails. Save `results/sev/theta.json` (validation, frozen) and `theta_eval.json` (reporting).
- **Step B:** SHAP on pi_0's actor (GradientExplainer; DeepExplainer has no rule for the LayerNorm layers, Step 3a),
  on the column of the chosen action, with 256 background states stratified by class. For each class, compare up
  to 1,000 late vs 1,000 on-time messages: Delta_kf = mean phi(late) - mean phi(on-time). F*_k = top 3 features by
  |Delta| in at least 2 of 3 seeds. omega = normalized |Delta|, x-bar = mean value over on-time messages. Then
  kappa (D12). Saves `results/sev/shap_selection.json`, `results/sev/shap/`, plots in `results/sev/figures/`
  (`experiments/shap_select.py`).
- **Step C (first reward form, ours):** F_SHAP = -beta kappa (1 - q_k) * sum over f in F*_k of
  omega_kf |x_if - x-bar_kf|, for late messages only. During training, q_k = min(share / theta_k, 1), share =
  on-time share of the last 200 class-k messages (one window per scenario and class; `reward/shap_reward.py`,
  methods ours, v1, v2, v3). beta is chosen from {0.05, 0.1, 0.2, 0.5} on validation seeds 100-109: the highest
  CTFI with energy and latency within +10 % of NG-SAC-M. Retrain from scratch with 3 seeds. The final
  training-time form is ours_act (D15) and the main method is SGDS (D20); see [Decisions](#decisions-d1-d21).
- **Ablations (same beta grid):** V1 = constant feature factor (adaptive penalty alone), V2 = one random feature,
  V3 = all 16 features equally weighted, V4 = ours.
- **Static penalty:** -beta_s * w_k for every late message, with fixed w = (Informative 0.25, Alert 0.5,
  Urgent 1.0). Same beta grid and rule.
- **Scenarios:** Normal, FluOutbreak, COVIDWave, MassCasualty ([9] Table 4). Training cycles through them
  episode by episode (D3).

### Success criteria and statistics

Fixed before running (plan section 5):

- Urgent delivery (D_U) and CTFI significantly higher than NG-SAC-M;
- energy and latency within 10 % of NG-SAC-M;
- device and patient guardrails (Jain of on-time delivery across device types and across the 50 patients) no
  more than 5 % below NG-SAC-M.

**Statistics (D5):** training seeds x 30 evaluation runs per scenario (planned: 3 training seeds 0-2 and eval seeds
42-71; final: training seeds 0-4 on test2, see [Seeds](#seeds)); mean +- std. Welch t-tests with Holm-Bonferroni
on seed means (primary), plus run-level tests as a secondary check. Validation seeds are 100-109.

### Code conventions

- Every function and setting names its source in a docstring or comment: a [9] equation or table, "plan section X",
  or "ours" with a one-line reason.
- Runs are reproducible: fixed seeds, a config file, outputs under `results/`. Long runs save checkpoints and
  continue with `--resume`.
- Frozen inputs (targets, calibration, SHAP selection, kappa) are fixed before the runs that use them; the
  target script refuses to overwrite `theta.json` and needs `--force` for the parity / noinv files.
- Wording: "associated with", not "causes".

### Reproduce the paper without retraining

The trained models (`results/sev/runs/<run>/model.pt`) and the NG-SAC-M / rule validation logs are in the
repository. Run the steps in this order. "Models" = the step loads trained models from `results/sev/runs/`.
Run times were measured on a laptop CPU (Windows, 12 cores) and are approximate.

| # | Step | Command | Needs models | Time |
|---|---|---|---|---|
| 1 | Targets theta (D11 frozen, D14 parity, D17 noinv) | see note (a) | no (validation logs) | seconds |
| 2 | Step B SHAP selection + kappa (D12) | `python -m experiments.shap_select --config configs/sev.yaml --out-dir <folder>` (note b) | yes (NG-SAC-M seeds 0-2) | ~30-35 min |
| 3 | ours_act statistics (D15) | `python -m experiments.act_select --config configs/sev.yaml --out <file>` (note b) | no | seconds |
| 4 | SGDS model fit + validation ablations | `python -m experiments.sgds_run --refit --split validation --runs 10 --variants off final rescue minimal uniform random speed --tag abl` | yes | ~15 min |
| 5 | SGDS settings (validation grid) | `python -m experiments.sgds_select` | yes | ~10-15 min |
| 6a | SGDS test2, main | `python -m experiments.sgds_run --split test2 --runs 30 --seeds 0 1 2 3 4 --variants off final rescue minimal uniform random speed --tag final` | yes | ~75 min |
| 6b | test2 competitors | `python -m experiments.sgds_run --split test2 --runs 30 --seeds 0 1 2 3 4 --variants off --compare --tag compare` | yes | ~45 min |
| 6c | SGDS over ours_act | `python -m experiments.sgds_run --split test2 --runs 30 --seeds 0 1 2 3 4 --base ours_act_b0.2 --variants off final --tag act` | yes | ~20 min |
| 6d | SGDS over the priority rule | `python -m experiments.sgds_run --split test2 --runs 30 --base priority --variants off final --tag base` | no | ~4 min |
| 6e | Model-noise checks | `python -m experiments.sgds_run --split test2 --runs 30 --seeds 0 1 2 3 4 --variants off final --noise 0.05 --tag noise05` (and `--noise 0.1 --tag noise10`) | yes | ~20 min each |
| 7 | test2 statistics and criteria | `python -m experiments.sgds_stats --tags test2_r30_final test2_r30_compare test2_r30_act test2_r30_base test2_r30_noise05 test2_r30_noise10` | no | seconds |
| 8 | Diagnostic bounds (not used for any choice) | `python -m experiments.evaluate --config configs/sev.yaml --run results/sev/runs/ngsac_m_seed0 --split test2`, then `python -m experiments.bounds --parts quick ref efr efenv`, then `python -m experiments.bounds --parts milp --shifts 10` | yes (NG-SAC-M seed 0) | ~2 min + a few min + ~55 min (MILP solver time recorded in `bounds_shifts.csv`; 60 s limit per solve) |
| 9 | ServerOutage stress test (D21) | `python -m experiments.outage --group sgds --seeds <s>` for s = 0..4, `--group ngsac`, `--group compare` (independent, can run in parallel), then `python -m experiments.outage --analyze` | yes | ~13 min with 7 processes in parallel |
| 10 | All figures | Main: `python -m experiments.plot_main_figures` (fig7 needs `python -m experiments.figtrace_run` first, ~4-5 min). Supplementary: `python -m experiments.plot_supplementary_figures --all`. Alternative style: `python -m experiments.plot_alternative_style --all` and `python -m experiments.shap_plots --config configs/sev.yaml --check --plots` | no | ~1 min, ~30 s, ~30 s, ~10 min |
| 11 | All tables | `python -m experiments.make_tables` | no | ~2 s (5 LaTeX tables) |

Notes:
- (a) The target files are frozen and the script refuses to overwrite them. To recompute them for a check:
  `python -m experiments.theta --config configs/sev.yaml --methods ngsac_m priority_rule --split validation --out <file>`
  (D11 targets). For D14 and D17, use `--parity` or `--noinv`; these write `theta_parity.json` / `theta_noinv.json`
  and need `--force` when the file exists. Recomputed from the saved validation logs (Nov 18), the noinv and
  parity targets match the saved files exactly.
- (b) Steps 2 and 3 write the files that fixed kappa and the D15 statistics before training. To check them
  without touching the frozen versions, give an output folder or file outside `results/sev/`.
- Steps 4-7 overwrite the files in `results/sev/sgds/` with the same content. The refactored code reproduces the
  former code with 0 action mismatches (`tests/test_sgds.py` replays golden actions).
- Steps 10 and 11 read only saved result files. They write to `results/sev/figures/<folder>/`;
  `results/sev/figures/README.md` lists every figure and table with its title, content, command and data source
  (full captions in each folder's `*index.json`).
- Step 8 needs the NG-SAC-M seed 0 test2 logs, which are not stored (Parquet logs are git-ignored except a few
  validation logs), so the evaluate command comes first.

### Retrain from scratch

300 episodes per run need a GPU. Measured wall time per run, from `train_log.csv` (seconds column): 1.7-6.1 h,
depending on the machine. Kaggle notes are in `kaggle/README.md`; long runs save `ckpt.pt` and continue with
`--resume` (and `--max-hours` for session limits).

```powershell
# s = 0, 1, 2, 3, 4
python -m experiments.train --config configs/sev.yaml --method ngsac_m --seed <s> --episodes 300 --device cuda
python -m experiments.train --config configs/sev.yaml --method static_penalty --beta 0.2 --seed <s> --episodes 300 --device cuda
python -m experiments.train --config configs/sev.yaml --method ours_act --beta 0.2 --seed <s> --episodes 300 --device cuda
```

Runs go to `results/sev/runs/ngsac_m_seed<s>`, `static_penalty_b0.2_seed<s>` and `ours_act_b0.2_seed<s>`. The beta
value 0.2 was chosen on the validation seeds (`results/sev/beta_static_penalty.json`, `beta_ours_act.json`;
`python -m experiments.select_beta --config configs/sev.yaml --method <method>`). ours_act needs
`results/sev/shap_selection.json`, `shap_selection_act.json` and `theta_parity.json` (steps 1-3 above).
Evaluate a run with `python -m experiments.evaluate --config configs/sev.yaml --run results/sev/runs/<run> --split <eval|validation|test2>`.
After retraining, repeat the reproduction steps above. The ablations v1_act / v2_act train the same way
(`--method v1_act` / `v2_act --beta 0.2`).

### Decisions (D1-D21)

Full text: below, `docs/PROJECT_PLAN.html` section 17 and `docs/CHANGELOG.md` (the entry where each decision was
made).

| # | Decision (one line) |
|---|---|
| D1 | Message complexity scales latency |
| D2 | l_off fitted so a heavy-offloading NG-SAC-M proxy gives [9]'s 0.62 s; the priority rule's 0.768 s is a check |
| D3 | Training cycles through the four scenarios episode by episode |
| D4 | Static penalty -beta_s w_k per late message with fixed weights (Informative 0.25, Alert 0.5, Urgent 1.0) |
| D5 | Welch tests on seed means (primary) + run-level tests (secondary), Holm-Bonferroni |
| D6 | Network sizes as in [9] Sec. 4.4 (actor 256-256-128, migration net 64-32); critics 2 x 256 (ours) |
| D7 | Connectivity decay as in [9] Eq. 14 (weight 0.05) |
| D8 | Urgent / Alert shares matched to [9] Table 4; Normal-patient share raised only as needed |
| D9 | A dead device loses only its local tasks |
| D10 | Complexity grows with severity for offloaded processing only: c = U(0.5, 1.5)(1 + a HSS), a = 0.911 (jointly fitted with l_loc, l_off) |
| D11 | Frozen targets theta_k = best class-k mean D_k over {NG-SAC-M, priority rule}, validation logs (`theta.json`) |
| D12 | Equal penalty strength: SHAP term scaled by kappa so its mean per late message equals the static penalty's |
| D13 | ours_ctrl: SHAP features chosen only among the server loads load_s1-s5 |
| D14 | Parity targets (NG-SAC-M overall MDR, all classes) as a sensitivity analysis (`theta_parity.json`) |
| D15 | ours_act: action-aware SHAP reward term -beta kappa w_k (1 - q_k)(1 + gamma_k g) for late messages; test2 split added |
| D16 | ours_act_lag: per-scenario beta adapted after each episode (Lagrangian, energy-capped) |
| D17 | No-inversion targets (NG-SAC-M's Informative D_I, all classes): primary CTFI for test2 (`theta_noinv.json`) |
| D18 | ours_act_q: the agent also observes the class shortfalls q_I, q_A, q_U (19 inputs) |
| D19 | ours_act_q_con: ours_act_q + class-weighted energy cost with a dual-ascent multiplier |
| D20 | SGDS: SHAP-guided decision-time shield over frozen NG-SAC-M; rho_min 0.5, budget 1.10 chosen on validation |
| D21 | ServerOutage stress test (pre-registered): server 1 down for steps 167-333, no retraining or retuning |

<details>
<summary>Full text of each decision</summary>

- **D1** Complexity scales latency.
- **D2** l_off fitted so a heavy-offloading NG-SAC-M proxy gives [9]'s 0.62 s; the priority rule's 0.768 s is a check.
- **D3** Scenarios cycle during training.
- **D4** Static penalty uses fixed weights.
- **D5** Seed-mean tests + run-level tests.
- **D6** Network sizes as in [9] Sec. 4.4: actor 256-256-128, migration net 64-32; critics 2 x 256 (not given in
  [9]; ours).
- **D7** Connectivity decay as in [9] Eq. 14 (0.05).
- **D8** Urgent/Alert shares matched; Normal-patient share raised only as needed.
- **D9** A dead device loses only local tasks.
- **D10** Complexity grows with severity, for offloaded processing only (Step 2h, `severity_scope: offload`):
  c = U(0.5, 1.5) x (1 + a x HSS) on servers, base U(0.5, 1.5) locally; a, l_loc, l_off fitted jointly so the
  NG-SAC-M proxy's Urgent on-time = 39.7 % ([9] Table 13): a = 0.911, l_loc = 1.355 s, l_off = 0.339 s. Scope
  chosen over "both" (Step 2g, a = 0.881) by the smaller MARE vs [9]'s 7 Normal numbers (4.8 % vs 12.7 %).
- **D11** Targets (Step 3a, Aya + Nakhoul, Nov 13): theta_k per scenario = max class-k mean D_k (mean over a
  method's seeds) over {NG-SAC-M (3 seeds), priority rule} only; the static penalty is a competitor and never sets
  targets. Frozen from the VALIDATION logs: `results/sev/theta.json` (provenance inside); `theta_eval.json` from
  eval logs for reporting only (`experiments.theta --freeze`).
- **D12** Equal penalty strength (Step 3a, Aya + Nakhoul, Nov 13): our term is scaled by kappa = mean static
  penalty (beta = 1, w_k) per late message / mean unscaled F_SHAP per late message, both over the same messages:
  pi_0's late messages (validation logs, 3 seeds) in (scenario, class) pairs where our term is active, q_k < 1
  under the frozen theta (revised Nov 13; pairs with q_k = 1 left out), Step B selection, fixed once before
  training and saved in `shap_selection.json`. Same for V1-V3 (each its own kappa). Same beta grid and selection
  rule for static penalty and ours.
- **D13** Variant ours_ctrl (Aya, Nov 14, revision after the Nov 14 validation screen): ours with F*_k chosen only
  among load_s1-load_s5 (features outside the agent's choice can't steer it); same selection rules,
  constant-in-class exclusion and D12 kappa; reuses `results/sev/shap/phi_seed<s>.parquet` (no new SHAP run);
  `shap_select --candidates ctrl` -> `results/sev/shap_selection_ctrl.json`; runs `ours_ctrl_b<beta>_seed<s>`.
  ours unchanged.
- **D14** Parity targets (Aya, Nov 16): parity targets added as a sensitivity analysis; frozen targets remain
  primary. theta_k^parity = NG-SAC-M overall MDR per scenario (validation split, mean of the 3 seed means), the
  same for all three classes; `results/sev/theta_parity.json` (`experiments.theta --parity`).
  `experiments.analyze` reports q_k, CTFI, CTFI tests and criteria under both sets (`theta` = frozen / parity);
  kappa, beta and the primary results use only the frozen D11 theta.
- **D15** Action-aware correction ours_act (Aya, Nov 16; revision after the Step 4 results; final comparison on the
  test2 split; g revised Nov 16 before training): r_extra = -beta kappa w_k (1 - q_k)(1 + gamma_k g) for late
  messages; w_k = D4 weights; q_k vs the parity targets (`theta_parity.json`), window 200 per scenario and class;
  g = max(0, (load_j - xbar_jk) / sd_jk) for a message sent to server j (any of 5), xbar_jk, sd_jk over pi_0's
  on-time class-k validation messages sent to server j; local: g = 0; gamma_k = sum mean abs(Delta) over
  load_s1-s5 / max over all 16 features (`shap_selection.json`). Ablations v1_act (factor 1) and v2_act
  (gamma_k abs(z) of one random non-server feature, seed 0); each its own kappa (D12 rule, active = below parity).
  3-sigma outlier cap: g = min(3, max(0, z)) (ours_act, ours_act_lag), min(3, abs(z)) (v2_act). v2_act draw kept
  (fixed seed); note: v2_act's Urgent feature (msg_complexity) is associated with lateness but not actionable.
  `experiments.act_select` -> `results/sev/shap_selection_act.json`. New eval split test2 = seeds 200-229.
- **D16** ours_act_lag (Aya, Nov 16; revision after the Step 4 results; final comparison on the test2 split):
  ours_act with beta_s per scenario, after each episode
  beta_s <- clip(beta_s + eta (theta_U - D_U_window) - eta max(0, E_ep / E_ref - 1.10), 0, 2); theta_U parity,
  E_ref = NG-SAC-M validation mean energy per scenario, start 0.2, `--eta`; beta_s logged in train_log.csv; runs
  `ours_act_lag_eta<eta>_seed<s>`. Note: the revision selects on parity targets; frozen targets still reported
  (select_beta default for the 4 revision methods; static penalty with `--theta theta_parity.json` ->
  `beta_static_penalty_parity.json`).
- **D17** No-inversion targets (Aya, Nov 16): primary CTFI for the test2 comparison. theta_k^noinv = NG-SAC-M's
  Informative D_I per scenario (validation, 3-seed mean), the same for all three classes ("no class served worse
  than the benchmark's best-served class"); `experiments.theta --noinv` -> `results/sev/theta_noinv.json` (never
  overwrites theta.json or theta_parity.json); `experiments.analyze --split test2 --methods ...` reports CTFI under
  noinv (primary), frozen and parity (sensitivity).
- **D18** ours_act_q (Aya, Nov 16): the agent observes the class shortfall, so it can prioritise Urgent only when
  it is behind. ours_act + 3 observation inputs q_I, q_A, q_U (q_k vs the parity targets, window 200, the reward's
  rule); actor, critics, migration net 16 -> 19 inputs for this method only (all others stay 16); same kappa as
  ours_act, which is its ablation. The observation window starts empty each shift in training and evaluation
  (confirmed by Aya, Nov 16; reward window unchanged); `agents/q_obs.py`.
- **D19** ours_act_q_con (Aya, Nov 17): fairness-aware agent with a direct energy constraint; motivated by the
  bounds (within-budget optimal routing reaches 74-91 % Urgent by spending energy on Urgent, saving it on other
  classes). ours_act_q (19 inputs, same term, class weights, parity switch, same kappa) at a fixed beta +
  class-weighted energy cost (reason: gap diagnostic; revised Nov 17 before any D19 run)
  r_extra_E = -lambda_s c_k e_msg / E_ref_s on every message, c_k = 1.25 - w_k (Informative 1.0, Alert 0.75,
  Urgent 0.25; D4 w_k) (E_ref_s as D16); after each episode (total energy, unweighted)
  lambda_s <- clip(lambda_s + eta (E_ep_s / E_ref_s - 1.10), 0, 5), start 0; lambda_s in train_log.csv; runs
  `ours_act_q_con_b<beta>_eta<eta>_seed<s>`; select_beta `--betas` + `--etas` (beta x eta grid);
  `reward/act_reward.ConActReward`.
- **D20** SGDS, SHAP-Guided Deadline Shield (Nakhoul, Nov 18; merged from sgds-shield): model-based decision-time
  layer over frozen NG-SAC-M; selected on validation with the noinv CTFI and the +10 % energy/latency rule; tuning
  grid and design iterations disclosed; NG-SAC-M's own action is never budget-blocked; local actions replaced when
  a server is predicted on time. Completion-time model fitted on NG-SAC-M validation logs; SHAP reservation +
  SHAP-priced server choice (Step B load_s1-s5 Delta); q_k vs noinv targets (D17), window 200; grid
  rho_min {0.3, 0.5, 0.7} x budget {1.05, 1.08, 1.10} on validation -> rho_min 0.5, budget 1.10
  (`results/sev/sgds/chosen.json`; configs/sev.yaml `sgds:`; option `sgds.hard_budget`, default false = this
  rule). test2: SGDS over NG-SAC-M seeds 0-4; competitors with all trained seeds (NG-SAC-M 0-4,
  static_penalty_b0.2 0-4, ours_act_b0.2 0-4, v1_act/v2_act b0.2 available seeds, ours_act_q_con screen = variant
  only); `experiments.sgds_run`, `experiments.sgds_stats`; outputs in `results/sev/sgds/` (moved from shap_shield/
  on Nov 18, equivalence-tested). Full description: `docs/SGDS.md`.
- **D21** ServerOutage (Aya, Nov 18; pre-registered): unseen stress test: server 1 down for steps 167-333 of the
  shift; tasks sent to it while down are undelivered; its observed load ratio is 1.0 while down; class mixes of
  Normal and MassCasualty; evaluated on test2 seeds 200-229 with trained models and validation-chosen settings, no
  retraining or retuning. Opt-in env option (configs/sev.yaml `outage:`; scenarios `Normal+Outage`,
  `MassCasualty+Outage` only; all other scenarios byte-identical); SGDS model not refitted; `experiments.outage`;
  outputs in `results/sev/outage/`.

</details>

### Seeds

| Use | Seeds |
|---|---|
| Training | 0-4 (NG-SAC-M, static penalty, ours_act, v1_act; v2_act 0-2) |
| Validation (all choices: theta, kappa, beta, SGDS settings) | 100-109 |
| Test, used during development (`--split eval`) | 42-71 |
| test2, final comparison, used once (`--split test2`) | 200-229 |
| Calibration only | 1000-1009 |

## Benchmark

[9] N. Bouchemal, N. Zendaoui, N. Bouchemal Siari, "NG-SAC-M: Nash-guided SAC with migration for IoT healthcare",
*Computer Networks*, vol. 287, 112535, 2026. doi:[10.1016/j.comnet.2026.112535](https://doi.org/10.1016/j.comnet.2026.112535).
We compare every method in our own simulation, built from [9]'s reported setup. [9]'s own tables are used only as a
trend check. All other references are listed in `references/README.md`.
