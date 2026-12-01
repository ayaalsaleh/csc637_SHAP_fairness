# SHAP-Guided Deadline Shield for Class-Fair, Energy- and QoE-Aware Healthcare IoT Offloading

Code, trained models and results for the paper by Aya Al Saleh, Nakhoul Nehra and Nadine Abbas
(Department of Computer Science and Mathematics, Lebanese American University).

NG-SAC-M [9], a Nash-guided soft actor-critic offloader for hospital IoT, delivers fewer than half of Urgent
messages on time. We measure class-level fairness with the Clinical Target Fairness Index (CTFI), explain the
trained policy with SHAP, and propose the SHAP-Guided Deadline Shield (SGDS), which corrects the frozen policy's
decisions at run time within an energy and latency budget.

| Method | D_U (Urgent on time) | CTFI | Energy E/E_0 | Latency L/L_0 |
|---|---|---|---|---|
| NG-SAC-M [9] | 0.479 ± 0.006 | 0.555 ± 0.008 | 1.000 | 1.000 |
| Priority rule | 0.579 | 0.331 | 1.787 | 1.214 |
| Static penalty | 0.561 ± 0.019 | 0.664 ± 0.025 | 0.997 | 0.966 |
| SHAP-guided reward | 0.562 ± 0.018 | 0.666 ± 0.024 | 0.985 | 0.962 |
| **SGDS (ours)** | **0.800 ± 0.001** | **0.970 ± 0.001** | 1.003 | 0.992 |

Test set (seeds 200-229, 30 shifts per training seed and scenario), mean over the four scenarios, mean ± std
over 5 training seeds (the priority rule is deterministic). Source: `results/sev/sgds/final_summary.csv`
(rows `scenario = all`).

## Method names in the paper and in the code

| Paper | Code / result files |
|---|---|
| SGDS | `SGDS-final` (`agents/sgds.py`, variant `final`) |
| SHAP-guided reward | `ours_act` (`reward/act_reward.py`, runs `ours_act_b0.2_seed<s>`) |
| Static penalty | `static_penalty` (runs `static_penalty_b0.2_seed<s>`) |
| NG-SAC-M [9] | `ngsac_m` / `NG-SAC-M` |
| Priority rule | `priority_rule` |

## Installation

Python 3.10 or newer (tested with Python 3.11 on Windows 11). A GPU is needed only for retraining.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q                  # optional, about 3-5 min on a laptop CPU
```

All commands run from the repository root. Every script uses `configs/sev.yaml` by default.

## How to reproduce the paper figures and tables

```bash
python -m experiments.sgds_stats --tags test2_r30_final test2_r30_compare test2_r30_noise05 test2_r30_noise10
python -m experiments.plot_main_figures   # Figs. 3-5 -> results/sev/figures/main/
python -m experiments.make_tables         # Tables  -> results/sev/tables/
python -m experiments.make_talk_media     # presentation: example message + shift animation -> results/sev/figures/talk/
```

### Where each figure and table is

| Paper | File | Script |
|---|---|---|
| Fig. 3 (SHAP gap, late vs on time) | `results/sev/figures/main/fig3_shap_gap.{pdf,png}` | `experiments/plot_main_figures.py` |
| Fig. 4 (on-time delivery per class) | `results/sev/figures/main/fig4_class_delivery.{pdf,png}` | `experiments/plot_main_figures.py` |
| Fig. 5 (Urgent delivery per scenario) | `results/sev/figures/main/fig5_urgent_scenario.{pdf,png}` | `experiments/plot_main_figures.py` |
| Table II (settings) | `results/sev/tables/settings.tex`, `configs/sev.yaml` | `experiments/make_tables.py` |
| Table III (Normal scenario) | `results/sev/sgds/final_summary.csv` (`scenario = Normal`) | `experiments/sgds_stats.py` |
| Table IV (SGDS ablation) | `results/sev/tables/sgds_ablation.tex` | `experiments/make_tables.py` |
| Significance tests | `results/sev/sgds/final_tests.csv`, `results/sev/tables/tests.tex` | `experiments/sgds_stats.py` |
| Success criteria (Eq. 6) | `results/sev/sgds/final_criteria.csv` | `experiments/sgds_stats.py` |
| Prediction noise | `results/sev/sgds/*_test2_r30_noise05.*`, `*_noise10.*` | `experiments/sgds_run.py` |
| MILP bounds | `results/sev/bounds/` | `experiments/bounds.py` |
| Server outage | `results/sev/outage/` | `experiments/outage.py` |

## Method in brief

- **Urgency classes:** Informative, Alert and Urgent, from the health severity score HSS ([9] Eqs. 2-3).
- **D_k:** share of class-k messages delivered within tau_max = 0.7 s.
- **Targets theta_k** (`experiments/theta.py`, validation logs): no-inversion targets (NG-SAC-M's Informative
  rate for every class, primary, `theta_noinv.json`); as checks, the best baseline rate per class
  (`theta.json`) and NG-SAC-M's overall MDR (`theta_parity.json`).
- **Clinical Target Fairness Index (CTFI)** = Jain(q_I, q_A, q_U) x min_k q_k with q_k = min(D_k / theta_k, 1) (`fairness/metrics.py`).
- **SHAP analysis** (`experiments/shap_select.py`): expected gradients on NG-SAC-M's actor, mean SHAP of late
  minus on-time messages per class and feature (`results/sev/shap_selection.json`); the per-message SHAP
  values of seeds 0-2 are in `results/sev/shap/`.
- **SHAP-guided reward** (`reward/act_reward.py`, run name `ours_act`): retrains NG-SAC-M with a penalty for late
  messages that grows with the load of the chosen server.
- **SGDS** (`agents/sgds.py`, `agents/sgds_model.py`): predicts the latency and energy of every action, reserves
  the servers that SHAP links to the shortfall of a class below target, and picks the on-time server with the
  lowest SHAP cost within the energy and latency budget. NG-SAC-M stays frozen.

## Repository layout

```
configs/sev.yaml   simulation, NG-SAC-M, reward and SGDS settings, each with its source
env/               hospital IoT environment (Gymnasium): patients, staff devices, edge servers
agents/            NG-SAC-M (ngsac_m.py, networks.py, buffer.py), priority rule and calibration proxy
                   (rules.py), SGDS shield (sgds.py) and its latency/energy model (sgds_model.py)
reward/            static penalty, SHAP-guided reward (act_reward.py), earlier SHAP terms (shap_reward.py)
fairness/          D_k, q_k, CTFI, priority inversions, Jain's index
experiments/       calibration, training, evaluation, targets, SHAP analysis, beta selection, SGDS runs,
                   statistics, bounds, outage test, figures and tables
tests/             pytest checks (tests/data/sgds_golden.json: saved SGDS actions for a regression test)
results/           scenario_mix.json (patient condition mix per scenario)
results/sev/       calibration, targets, SHAP selection, beta selection, trained models (runs/),
                   validation logs (logs/), SGDS results (sgds/), bounds/, outage/, figures/, tables/
```

## Full pipeline

Run times are approximate, measured on a laptop CPU (12 cores). "Models" = the step loads trained models from
`results/sev/runs/`; all of them are in the repository.

| # | Step | Command | Time |
|---|---|---|---|
| 1 | Scenario condition mix | `python -m experiments.calibrate_scenarios` | short |
| 2 | Fit l_loc, l_off and the severity factor a to [9] | `python -m experiments.calibrate_severity` | ~2 min |
| 3 | Baseline logs (priority rule, no offloading) | `python -m experiments.run_baselines --split validation` | short |
| 4 | Train (GPU, per seed s = 0-4) | see below | 1.7-6.1 h per run |
| 5 | Validation logs of NG-SAC-M (s = 0-2) | `python -m experiments.evaluate --run results/sev/runs/ngsac_m_seed<s> --split validation` | ~1 min each |
| 6 | Targets | `python -m experiments.theta --noinv`, `--freeze`, `--parity` | seconds |
| 7 | SHAP analysis (models) | `python -m experiments.shap_select --out-dir <folder>` | ~30-35 min |
| 8 | SHAP-guided reward inputs | `python -m experiments.act_select --out <file>` | seconds |
| 9 | beta selection (validation) | `python -m experiments.select_beta --method <static_penalty\|ours_act> ...` (docstring) | seconds |
| 10 | SGDS settings (validation, models) | `python -m experiments.sgds_select` | ~10-15 min |
| 11 | SGDS and ablations, test set (models) | `python -m experiments.sgds_run --split test2 --runs 30 --seeds 0 1 2 3 4 --variants off final rescue minimal uniform random speed --tag final` | ~75 min |
| 12 | Competitors, test set (models) | `python -m experiments.sgds_run --split test2 --runs 30 --seeds 0 1 2 3 4 --variants off --compare --tag compare` | ~45 min |
| 13 | Prediction noise (models) | `python -m experiments.sgds_run --split test2 --runs 30 --seeds 0 1 2 3 4 --variants off final --noise 0.05 --tag noise05` (and `--noise 0.1 --tag noise10`) | ~20 min each |
| 14 | Statistics and criteria | `python -m experiments.sgds_stats --tags test2_r30_final test2_r30_compare test2_r30_noise05 test2_r30_noise10` | seconds |
| 15 | MILP bounds (models) | `python -m experiments.evaluate --run results/sev/runs/ngsac_m_seed0 --split test2`, then `python -m experiments.bounds --parts quick ref efr efenv` and `python -m experiments.bounds --parts milp --shifts 10` | ~1 h |
| 16 | Server outage (models) | `python -m experiments.outage --group ngsac`, `--group sgds --seeds <s>` (s = 0-4), `--group compare`, then `python -m experiments.outage --analyze` | ~13 min in parallel |
| 17 | Figures and tables | `python -m experiments.plot_main_figures`, `python -m experiments.make_tables` | ~1 min |

The target files, the SHAP selection and the SHAP-guided reward inputs were fixed before the corrections were
trained; `theta.py` refuses to overwrite them without `--force`, and steps 7-8 should write to a folder outside
`results/sev/` when used as a check. Steps 10-14 rewrite the files in `results/sev/sgds/` with the same content.

Training (step 4), for s = 0, 1, 2, 3, 4:

```bash
python -m experiments.train --method ngsac_m --seed <s> --device cuda
python -m experiments.train --method static_penalty --beta 0.2 --seed <s> --device cuda
python -m experiments.train --method ours_act --beta 0.2 --seed <s> --device cuda
```

Runs are saved to `results/sev/runs/<method>[_b<beta>]_seed<s>/` (`model.pt`, `train_log.csv`, `meta.json`);
`--resume` continues a stopped run from its checkpoint and `--max-hours` stops cleanly before a session limit.
beta = 0.2 was chosen on the validation seeds (`results/sev/beta_static_penalty.json`, `beta_ours_act.json`).

## Seeds

| Use | Seeds |
|---|---|
| Training | 0-4 |
| Validation (every choice: targets, kappa, beta, SGDS settings) | 100-109 |
| Earlier test set (results not used in the paper) | 42-71 |
| Final test set (`--split test2`) | 200-229 |
| Calibration | 1000-1009 |

## Notes

- `results/sev/runs/` also holds the beta-selection runs and the two earlier SHAP-guided reward terms
  mentioned in Section V of the paper (`ours`: top SHAP features; `ours_ctrl`: server loads only), with
  their selections in `results/sev/beta_ours*.json` and `shap_selection_ctrl.json`.
- Per-message logs are not stored except the validation logs that the targets, the SHAP analysis and the SGDS
  latency model read; the scripts above regenerate the others.
- The figures use the Arial font.

## Reference

[9] N. Bouchemal, N. Zendaoui, N. Bouchemal Siari, "NG-SAC-M: Nash-guided SAC with migration for IoT healthcare,"
*Computer Networks*, vol. 287, Art. no. 112535, 2026. doi:[10.1016/j.comnet.2026.112535](https://doi.org/10.1016/j.comnet.2026.112535).
