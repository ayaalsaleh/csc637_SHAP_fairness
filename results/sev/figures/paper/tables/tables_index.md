# Paper tables (LaTeX, booktabs)

Made by `python -m experiments.tables` from saved result files (paths relative to `results/sev/`).

| File | Data source | Caption |
| --- | --- | --- |
| main_results.tex | sgds/seed_level_test2_r30_*.csv | Main results, mean over scenarios, mean +- std over seeds, best in bold |
| main_results_by_scenario.tex | sgds/seed_level_test2_r30_*.csv | D_U and CTFI (noinv) per scenario |
| tests.tex | sgds/seed_level_test2_r30_*.csv (Welch + Holm via experiments.analyze) | Welch + Holm p-values vs NG-SAC-M and vs static penalty |
| sgds_ablation.tex | sgds/seed_level_test2_r30_final.csv, sgds/final_tests.csv, sgds/shield_stats_test2_r30_final.csv | SGDS ablation |
| settings.tex | configs/sev.yaml, latency_calibration.json, sgds/chosen.json, beta_*.json | Settings and hyperparameters with sources |

## Skipped

- none
