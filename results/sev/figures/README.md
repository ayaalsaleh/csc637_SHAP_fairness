# Figures and tables (main setting, results/sev/)

Every figure and table here is drawn from saved result files only (no training, no tuning). Data sources are paths
relative to `results/sev/`. Commands run from the project root. Each figure is a PDF (vector) and a PNG.
Final comparisons use the test2 split (seeds 200-229, 30 shifts per training seed and scenario); SHAP figures
use the validation logs (seeds 100-109). Full captions are in each folder's `*index.json`.

Method names in the figures: NG-SAC-M [9], Priority rule, Static penalty, SHAP reward (run name `ours_act`),
SGDS (ours).

| Folder | What it holds | Script |
| --- | --- | --- |
| `main/` | Figures for the paper and poster (one style) | `experiments/plot_main_figures.py` |
| `supplementary/` | Multi-panel figures for the appendix and the LaTeX tables (`tables/`) | `experiments/plot_supplementary_figures.py`, `experiments/make_tables.py` |
| `alternative_style/` | The same results in a classic IEEE style (serif, full box) and standard SHAP plots | `experiments/plot_alternative_style.py`, `experiments/shap_plots.py` |
| `diagnostics/` | Working plots from Step B (SHAP selection) and the gap diagnostic | `experiments/shap_select.py`, `experiments/diagnose_gap.py` |

## main/

Command: `python -m experiments.plot_main_figures --fig <name>` (no `--fig`: all). PNG at 600 dpi.
Index: `main/figures_index.json`. `main/data/` holds the fig7 trace (`trace_seed0_test2.parquet`, not in git,
re-create with `python -m experiments.figtrace_run`, ~4-5 min), `trace_check.json` and `shap_additivity.json`.

| File | Title | What it shows | Data source |
| --- | --- | --- | --- |
| fig1_shap_beeswarm | SHAP summary for Urgent messages | Which state features drive NG-SAC-M's chosen action for 2,000 Urgent messages (validation, seed 0), coloured by feature value. | `shap/phi_seed0.parquet`; additivity from `shap/shap_values_seed{0,1,2}.npz` |
| fig2_shap_gap | Late vs on-time SHAP gap | Mean absolute difference in SHAP value between late and on-time messages per feature and class; the selected features in bold. | `shap_selection.json` |
| fig3_class_delivery | On-time delivery per urgency class | On-time rate of Informative, Alert and Urgent messages for the five methods, mean over scenarios, with the class target. | `sgds/seed_level_test2_r30_{final,compare}.csv`, `theta_noinv.json` |
| fig4_ctfi | Class-target fairness per scenario | CTFI (no-inversion targets) per scenario for the five methods. | `sgds/seed_level_test2_r30_{final,compare}.csv` |
| fig5_tradeoff | Urgent delivery vs energy | Urgent on-time rate against energy relative to NG-SAC-M, with the +10 % limit and the MILP bound. | `sgds/seed_level_test2_r30_{final,compare}.csv`, `bounds/bounds_summary.csv` |
| fig6_sgds_ablation | SGDS ablation | CTFI of SGDS and five variants that remove or replace its SHAP parts, with each variant's energy ratio. | `sgds/seed_level_test2_r30_final.csv` |
| fig7_shift_trace | Urgent delivery within a shift | Urgent on-time rate per 30-min interval of the Mass-casualty shift, NG-SAC-M seed 0 with and without SGDS. | `figures/main/data/trace_seed0_test2.parquet` |
| fig8_outage | Server outage stress test | Urgent on-time rate with all servers up and with server 1 down (D21), Normal and Mass-casualty mixes. | `outage/seed_level.csv` |
| fig9_urgent_scenario | Urgent delivery per scenario | Urgent on-time rate per scenario, one line per method. | `sgds/seed_level_test2_r30_{final,compare}.csv` |
| fig10_noise | SGDS under prediction noise | SGDS Urgent on-time rate and CTFI when its predicted completion times get noise (std 0-0.10 s); NG-SAC-M dashed. | `sgds/seed_level_test2_r30_{final,noise05,noise10}.csv` |
| fig11_bounds | Distance to the bounds | Urgent on-time rate per scenario of NG-SAC-M and SGDS next to the earliest-finish rule and the MILP bounds. | `bounds/bounds_summary.csv`, `sgds/seed_level_test2_r30_{final,compare}.csv` |
| fig12_training | Training curves | Urgent on-time rate per training episode (rolling mean 20) for the three trained methods, mean and std band over seeds. | `runs/{ngsac_m,static_penalty_b0.2,ours_act_b0.2}_seed<s>/train_log.csv` |
| fig13_waterfall_late | SHAP waterfall, late Urgent message | How each feature moves the logit of the chosen action for the first late Urgent message (seed 0, validation seed 100, Normal). | `shap/waterfall_seed0.npz` |
| fig14_waterfall_ontime | SHAP waterfall, on-time Urgent message | The same for the first on-time Urgent message. | `shap/waterfall_seed0.npz` |

## supplementary/

Command: `python -m experiments.plot_supplementary_figures --fig <name>` with `<name>` the part after the number
(e.g. `main_classes`), or `--all`. PNG at 300 dpi. Index: `supplementary/figures_index.json`.

| File | Title | What it shows | Data source |
| --- | --- | --- | --- |
| fig01_main_classes | On-time delivery per class and scenario | On-time rate per class for the five methods in each of the four scenarios, with the Urgent target. | `sgds/seed_level_test2_r30_{final,compare}.csv`, `theta_noinv.json` |
| fig02_ctfi | CTFI under three target sets | CTFI per scenario under the no-inversion (primary), frozen and parity targets. | `sgds/seed_level_test2_r30_{final,compare}.csv` |
| fig03_tradeoff | Urgent delivery vs energy, all variants | Urgent on-time rate against energy ratio for every method, variant and validation screen point. | `sgds/seed_level_test2_r30_*.csv`, `bounds/bounds_shifts.csv`, `beta_*.json`, `sgds/select_grid.csv` |
| fig04_sgds_ablation | SGDS ablation (CTFI and D_U) | CTFI and Urgent on-time rate of SGDS and its variants, with energy ratios. | `sgds/seed_level_test2_r30_final.csv` |
| fig05_noise | SGDS under prediction noise | CTFI and Urgent on-time rate of SGDS at three noise levels on its predicted latencies. | `sgds/seed_level_test2_r30_{final,noise05,noise10}.csv` |
| fig06_base_policies | SGDS over different base policies | Each base policy alone and with the SGDS shield (NG-SAC-M, SHAP reward, priority rule). | `sgds/seed_level_test2_r30_{final,act,base}.csv` |
| fig07_reward_ablation | Reward-term ablation | SHAP reward against its constant-factor and random-feature ablations. | `sgds/seed_level_test2_r30_compare.csv` |
| fig08_class_gap | Class gap and priority inversions | Informative minus Urgent on-time rate per scenario and the number of priority inversions. | `sgds/seed_level_test2_r30_{final,compare}.csv` |
| fig09_cost_ratios | Energy and latency ratios | Energy and latency per message relative to NG-SAC-M, with the +10 % limit. | `sgds/seed_level_test2_r30_{final,compare}.csv` |
| fig10_guardrails | Device and patient guardrails | Jain index of on-time delivery across device types and across patients, relative to NG-SAC-M. | `sgds/seed_level_test2_r30_{final,compare}.csv` |
| fig11_shap | SHAP diagnosis of NG-SAC-M | Late vs on-time SHAP gap per feature and class, and the SGDS server weights taken from it. | `shap_selection.json`, `sgds/chosen.json` |
| fig12_gap_diagnostic | Gap diagnostic (validation) | Action shares and energy shares per class of the policies vs the within-budget MILP routing, and the share of late Urgent messages that could have been on time. | `diagnose_gap/diagnose_gap.csv` |
| fig13_bounds | Bounds on Urgent delivery | Urgent on-time rate of NG-SAC-M and SGDS next to the earliest-finish rule and the MILP bounds. | `bounds/bounds_summary.csv`, `sgds/seed_level_test2_r30_final.csv` |
| fig14_training | Training curves (D_U and MDR) | Per-episode Urgent on-time rate and overall MDR, per seed and mean. | `runs/{ngsac_m,static_penalty_b0.2,ours_act_b0.2}_seed<s>/train_log.csv` |
| fig15_overrides | SGDS intervention rates | Share of messages where SGDS overrode, rescued a local action or was budget-blocked, per variant. | `sgds/shield_stats_test2_r30_*.csv` |
| fig16_urgent_delta | Urgent gain over NG-SAC-M | Change in Urgent on-time rate vs NG-SAC-M per scenario with 95 % Welch intervals. | `sgds/seed_level_test2_r30_*.csv` |
| fig17_outage | Server outage per class | On-time rate per class with and without server 1 down, every method. | `outage/seed_level.csv` |

Not possible from the saved files: per-scenario and per-class override rates (sgds_run saves only per-seed shield
counters, no SGDS message logs).

### supplementary/tables/

Command: `python -m experiments.make_tables` (all five, ~2 s). Index: `supplementary/tables/tables_index.json`.

| File | Title | What it shows | Data source |
| --- | --- | --- | --- |
| main_results.tex | Main results | Mean +- std over seeds of every metric, mean over scenarios, best in bold. | `sgds/seed_level_test2_r30_*.csv` |
| main_results_by_scenario.tex | Results per scenario | Urgent on-time rate and CTFI per scenario. | `sgds/seed_level_test2_r30_*.csv` |
| tests.tex | Significance tests | Welch + Holm p-values vs NG-SAC-M and vs the static penalty. | `sgds/seed_level_test2_r30_*.csv` |
| sgds_ablation.tex | SGDS ablation table | CTFI, D_U, MDR, energy/latency ratios, override rate and Holm p of each SGDS variant. | `sgds/seed_level_test2_r30_final.csv`, `sgds/final_tests.csv`, `sgds/shield_stats_test2_r30_final.csv` |
| settings.tex | Settings | Settings and hyperparameters with their sources. | `configs/sev.yaml`, `latency_calibration.json`, `sgds/chosen.json`, `beta_*.json` |

## alternative_style/

Commands: `python -m experiments.plot_alternative_style --fig <name>` (S figures; `--all` for all) and
`python -m experiments.shap_plots --config configs/sev.yaml --check --plots` (H figures, ~10 min because of the
waterfall sampling). PNG at 300 dpi. Index: `alternative_style/index.json` (also the SHAP recompute and
additivity checks). Colours / markers: NG-SAC-M [9] blue o, Priority rule red s, Static penalty black ^,
SHAP reward magenta x, SGDS (ours) green d.

| File | Title | What it shows | Data source |
| --- | --- | --- | --- |
| S1_class_ontime | On-time delivery per urgency class | On-time rate per class for the five methods, mean over scenarios. | `sgds/seed_level_test2_r30_{final,compare,act,base}.csv` |
| S2_urgent_by_scenario | Urgent delivery per scenario | Urgent on-time rate per scenario, one line per method. | same |
| S3_ctfi_by_scenario | CTFI per scenario | CTFI (no-inversion targets) per scenario, one line per method. | same |
| S4_energy_ratio | Energy ratio per scenario | Energy relative to NG-SAC-M per scenario with the +10 % limit; priority rule values written at the top. | same |
| S5_sgds_ablation | SGDS ablation (grouped bars) | CTFI and Urgent on-time rate of SGDS and its variants; NG-SAC-M dashed. | `sgds/seed_level_test2_r30_final.csv` |
| S6_sgds_noise | SGDS under prediction noise | SGDS Urgent on-time rate and CTFI vs noise std; NG-SAC-M dashed. | `sgds/seed_level_test2_r30_{final,noise05,noise10}.csv` |
| S7_bounds | Distance to the bounds | Urgent on-time rate per scenario of NG-SAC-M and SGDS next to the earliest-finish rule and the MILP bounds. | `bounds/bounds_summary.csv` + test2 seed-level files |
| S8_outage | Server outage stress test | Urgent on-time rate and CTFI with server 1 down, Normal and Mass-casualty mixes. | `outage/seed_level.csv` |
| S9_training | Training curves | Urgent on-time rate per episode (rolling mean 20), mean and std band over seeds. | `runs/<method>_seed<s>/train_log.csv` |
| S10_shap_gap | Late vs on-time SHAP gap | Heatmap of the mean absolute late-minus-on-time SHAP difference; selected features in bold. | `shap_selection.json` |
| S11_sgds_ablation_h | SGDS ablation (horizontal bars) | CTFI per SGDS variant with energy ratios in the labels. | `sgds/seed_level_test2_r30_final.csv` |
| H1_shap_summary_urgent | SHAP summary for Urgent messages | Beeswarm of all 16 features for Urgent messages, seeds 0-2 pooled. | `shap/shap_values_seed{0,1,2}.npz` |
| H2_shap_summary_classes | SHAP summary per class | One beeswarm panel per class, same feature order. | `shap/shap_values_seed{0,1,2}.npz` |
| H3_shap_late_vs_ontime_urgent | Mean SHAP, late vs on-time | Mean absolute SHAP value per feature for late and on-time Urgent messages. | `shap/shap_values_seed{0,1,2}.npz` |
| H4_shap_waterfall_late | SHAP waterfall, late Urgent message | Feature contributions for the first late Urgent message (same rule as main fig13). | `shap/waterfall_seed0.npz` |
| H5_shap_waterfall_ontime | SHAP waterfall, on-time Urgent message | The same for the first on-time Urgent message. | `shap/waterfall_seed0.npz` |

Not included: S12_shift_trace (needs `main/data/trace_seed0_test2.parquet`, created by
`python -m experiments.figtrace_run`; then `--fig S12_shift_trace`); H6 (outage SHAP summary: no message-level
outage states are saved).

## diagnostics/

Working plots, not for the paper. PNG at 150 dpi.

| File | Title | What it shows | Command | Data source |
| --- | --- | --- | --- | --- |
| shap_delta_bar.png | Step B SHAP gap per feature | Absolute late-minus-on-time SHAP difference per feature and class, min-max over seeds; selected features highlighted. | `python -m experiments.shap_select --config configs/sev.yaml --plots-only` | `shap_selection.json`, `shap/phi_seed<s>.parquet` |
| shap_late_vs_ontime.png | Selected feature values, late vs on-time | Distributions of the selected features for late and on-time messages per class. | same | same |
| shap_delta_bar_ctrl.png | SHAP gap, server-load candidates (D13) | As shap_delta_bar, with the selection restricted to the server loads. | `python -m experiments.shap_select --config configs/sev.yaml --candidates ctrl` | `shap_selection_ctrl.json`, `shap/phi_seed<s>.parquet` |
| shap_late_vs_ontime_ctrl.png | Selected server loads, late vs on-time (D13) | As shap_late_vs_ontime for the server-load selection. | same | same |
| diagnose_gap_actions.png | Action shares per class | Share of local and per-server actions per class for the policies and the within-budget routing (validation). | `python -m experiments.diagnose_gap --config configs/sev.yaml --milp-shifts 10` (~40 min) | `diagnose_gap/diagnose_gap.csv`, validation logs |
| diagnose_gap_energy.png | Energy per class | Energy spent per class by the policies and the within-budget routing (validation). | same | same |
