# A SHAP-Guided Fairness Correction for Energy- and QoE-Aware Task Offloading in Healthcare IoT

**Authors:** Aya Al Saleh, Nakhoul Nehra
**Course:** CSC637 Pervasive Computing and Wireless Networking, Lebanese American University (LAU)
**Instructor:** Dr. Nadine Abbas

**Status: Complete. Final results on test2 (seeds 200-229).**

## Summary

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
0.3 % of NG-SAC-M's level or above it (section 5).

## 1. Install

- Python 3.10 or newer (the final runs used Python 3.14.2 on Windows 11). A GPU is needed only for retraining.
- From the project root:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1          # macOS / Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q                 # about 5 min on a laptop
```

All commands below run from the project root with the virtual environment active.

## 2. Folder structure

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
docs/           PROJECT_PLAN.html (full spec), NG-SAC-M_benchmark.pdf ([9]), PROGRESS.md (session log), SGDS.md
references/     README.md: every paper cited in the code and docs
kaggle/         notebook and notes for GPU training on Kaggle
shap_shield/    compatibility aliases of the SGDS modules (old commands still work)
```

Every metric, target, SHAP result, figure and table is computed from saved files (Parquet message logs or the
CSV/JSON files derived from them). Pass `--config configs/sev.yaml` for the main setting. The SGDS, bounds,
outage and analysis scripts default to it. `train`, `evaluate`, `theta`, `shap_select`, `act_select`,
`select_beta` and `run_baselines` default to the base config (`configs/default.yaml`), so always pass it there.

## 3. Reproduce the paper without retraining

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

## 4. Retrain from scratch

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
`results/sev/shap_selection.json`, `shap_selection_act.json` and `theta_parity.json` (section 3, steps 1-3).
Evaluate a run with `python -m experiments.evaluate --config configs/sev.yaml --run results/sev/runs/<run> --split <eval|validation|test2>`.
After retraining, repeat section 3. The ablations v1_act / v2_act train the same way (`--method v1_act` /
`v2_act --beta 0.2`).

## 5. Main results (test2, mean over the four scenarios)

Seeds 200-229, 30 shifts per training seed and scenario. Values are means over the four scenarios, as mean
+- std over training seeds. Energy and latency are ratios to NG-SAC-M (E/E_0, L/L_0). CTFI uses the noinv
targets (D17, primary).

| Method (training seeds) | D_I | D_A | D_U | CTFI (noinv) | E/E_0 | L/L_0 |
|---|---|---|---|---|---|---|
| NG-SAC-M [9] (5) | 0.829 +- 0.008 | 0.658 +- 0.008 | 0.479 +- 0.006 | 0.555 +- 0.008 | 1.000 | 1.000 |
| Priority rule (1, deterministic) | 0.299 | 0.712 | 0.579 | 0.331 | 1.787 | 1.214 |
| Static penalty, beta 0.2 (5) | 0.846 +- 0.007 | 0.708 +- 0.011 | 0.561 +- 0.019 | 0.664 +- 0.025 | 0.997 | 0.966 |
| ours_act, beta 0.2 (5) | 0.838 +- 0.026 | 0.708 +- 0.005 | 0.562 +- 0.018 | 0.666 +- 0.024 | 0.985 | 0.962 |
| **SGDS** over NG-SAC-M (5) | 0.842 +- 0.002 | **0.820 +- 0.002** | **0.800 +- 0.001** | **0.970 +- 0.001** | 1.003 | 0.992 |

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

## 6. Decisions (D1-D21)

Full text: `docs/PROJECT_PLAN.html` section 17 and `docs/PROGRESS.md` (the entry where each decision was made).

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

## 7. Seeds

| Use | Seeds |
|---|---|
| Training | 0-4 (NG-SAC-M, static penalty, ours_act, v1_act; v2_act 0-2) |
| Validation (all choices: theta, kappa, beta, SGDS settings) | 100-109 |
| Test, used during development (`--split eval`) | 42-71 |
| test2, final comparison, used once (`--split test2`) | 200-229 |
| Calibration only | 1000-1009 |

## 8. Wording rules (code comments and outputs)

- Write "associated with", not "causes".
- Write "the reviewed studies", not "no study".
- Class names are always capitalized: Informative, Alert, Urgent.
- Fairness here means that each urgency class reaches its own on-time target. It does not mean fairness over
  servers or devices.

## 9. Benchmark

[9] N. Bouchemal, N. Zendaoui, N. Bouchemal Siari, "NG-SAC-M: Nash-guided SAC with migration for IoT healthcare",
*Computer Networks*, vol. 287, 112535, 2026. doi:10.1016/j.comnet.2026.112535 (PDF: `docs/NG-SAC-M_benchmark.pdf`).
We compare every method in our own simulation, built from [9]'s reported setup. [9]'s own tables are used only as a
trend check. All other references are listed in `references/README.md`.
