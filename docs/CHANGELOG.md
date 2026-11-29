# Changelog

Project log, newest entry first.

## Step overview

| Step | What | Status |
| --- | --- | --- |
| 1 | Environment, No Offloading, priority rule, metrics, calibration | Done (Nov 9; reproduced on Aya's laptop Nov 11) |
| 2a | Review the NG-SAC-M draft against [9]; add agent tests | Done (Nov 11; J1-J5 answered and applied in 2b) |
| 2b | Test train/evaluate; 30-episode learning check; time per episode | Done (Nov 11) |
| 2c | Static fairness penalty (reward add-on hook) | Done (Nov 11) |
| 2e | Recalibrate l_off on an NG-SAC-M proxy (D2 revised); rerun baselines | Done (Nov 11; 30-episode check redone and evaluated) |
| 2d | Full runs: NG-SAC-M + static penalty, 3 seeds (GPU) | Sev NG-SAC-M seeds 0-2 done and evaluated (Nov 13; seed 2 on Nakhoul's machine); static-penalty beta 0.2 seed 0 trained to 300 episodes (Nov 14, not evaluated); seeds 1, 2 pending |
| 2f | Snapshots, validation split, theta script, beta selection script | Code done (Nov 12); beta-screen runs pending (Aya) |
| 2g | Severity-dependent complexity (D10), sev setting = main; joint calibration; sev baselines | Done (Nov 12); superseded by 2h (now sev_both) |
| 2h | Severity scope (both / offload) chosen by MARE vs [9]; sev = offload; recalibration + baselines | Done (Nov 12); sev NG-SAC-M seeds 0-2 pending (Aya, overnight) |
| 3a | Step A: theta_k (D11), D12, SHAP + add-on code | Code done; theta frozen (Nov 13, results/sev/theta.json); shap_select run pending (Aya) |
| 3b | Step B: SHAP selection + plots | Code done (Nov 13, experiments/shap_select.py); run pending |
| 3c | Step C: SHAP reward term, beta selection | Add-on code done (Nov 13); ours beta 0.2 and 0.5 trained (seed 0, 100 ep, Nov 14), validation eval + select_beta pending; ours_ctrl (D13) beta 0.05-0.5 trained (seed 0, 100 ep, Nov 14), validation eval + select_beta pending |
| 3d | Full runs: ours + V1-V3 (GPU) | ours_ctrl b0.5 seed 0, V1, V2, V3 b0.5 seed 0 trained to 300 episodes (Nov 15, not evaluated) |
| 4 | Evaluation, statistics, tables and figures | Analysis script done (Nov 16, experiments/analyze.py); run blocked: v2_b0.5_seed2 missing |
| 4r | Revision after the Step 4 results: D15 ours_act, D16 ours_act_lag, v1_act, v2_act, test2 split; D17 noinv targets, D18 ours_act_q, diagnostic bounds; D19 ours_act_q_con | Code done, g revised (z-score, all servers, gamma_k) and kappa recomputed (Nov 16); D17 theta_noinv.json made, D18 + bounds code done (Nov 16); D19 code done, energy cost class-weighted (Nov 17); ours_act_q_con screen (beta 0.2/0.5, eta 0.1, seeds 0, 1) pending (Aya); gap diagnostic (diagnose_gap.py) done on validation with a 1-shift MILP preview (Nov 17), full 10-shift MILP pending (Aya) |
| 4s | SGDS (D20) as main method: refactor into agents/ + experiments/ + configs/sev.yaml sgds:, equivalence test | Done (Nov 18, branch sgds-clean, uncommitted); test2 runs pending (Aya) |
| 5 | README and code folder for submission | Done (Nov 18): final README, references/README.md, figures and tables, D21 outage test; Nov 21: main figures 1-14 + alternative-style figures and SHAP plots; Nov 22: figure folders and scripts renamed (results/sev/figures/README.md) |

## Entry template

```
### YYYY-MM-DD: Step X: <title>
- Changed: <file>: <one line>
- Commands: <exact commands run>
- Results: <real numbers> (<file paths>)
- Problems / questions for Aya: <...>
- Next: <one-line prompt for the next session>
```

### 2026-11-22: Step 5 (submission cleanup): repository tidy-up, README for first-time readers
- No code behaviour, results or figures changed (comments, docs and file locations only).
- Untracked (local files kept, now in .gitignore): the local project notes and docs/STEP_PROMPTS.md.
- Renamed: docs/PROGRESS.md -> docs/CHANGELOG.md (this file; first lines "Project log, newest entry first.").
- Removed: docs/NG-SAC-M_benchmark.pdf ([9] cited by DOI 10.1016/j.comnet.2026.112535 in README.md and
  references/README.md); results/theta_provisional.json (nothing reads it).
- Moved: results/runs/ (early base-setting runs) -> results/archive/base_setting/; its model_ep*.pt snapshots removed.
- .gitignore: duplicate lines removed; ckpt.pt and model_ep*.pt (1.1 GB, already ignored) untracked with
  `git rm --cached`; explicit exceptions for the Parquet logs kept on purpose (results/sev/logs NG-SAC-M seeds 0-2,
  proxy, No Offloading, priority rule, static-penalty validation; results/sev_both/logs; results/sev/shap/phi_seed0).
  `git ls-files -ci --exclude-standard` is now empty.
- Comments: references to the project notes replaced by README sections ("Key terms", "Method details", "Success
  criteria", "Folder structure", "Seeds") in experiments/analyze.py, plot_main_figures.py,
  plot_supplementary_figures.py, sgds_run.py, sgds_stats.py, shap_select.py, reward/shap_reward.py,
  kaggle/train_kaggle.ipynb, tests/test_sgds.py, docs/SGDS.md.
- README.md reorganised: summary, fig9, 5-row results table, Quick start, How the method works, Key terms, then
  Full reproduction (method details, success criteria, conventions, reproduction table, retraining, D1-D21 with full
  text, seeds); wording-rules section removed; paper and poster link placeholders added.
- references/README.md: no paper/ref_final.bib in the repository, so the "(check)" marks stay.
- Commands: `python -m pytest -q`: 176 passed, 1 skipped, 357 s.
- Next: fill in the paper and poster links in README.md; commit the cleanup.

### 2026-11-22: Step 5 (housekeeping): figure folders and scripts renamed, one figure index
- No results, data or figure content changed; no training. Renames with `git mv` (history kept). Nothing committed.
- Folders (results/sev/figures/): final -> main, paper -> supplementary (incl. tables/), simple -> alternative_style;
  loose PNGs (diagnose_gap_actions/energy, shap_delta_bar(_ctrl), shap_late_vs_ontime(_ctrl)) -> diagnostics/.
  final.zip, "final (2).zip", simple.zip were already gone (nothing to delete).
- Scripts: experiments/paper_figures_v2.py -> plot_main_figures.py, figures.py -> plot_supplementary_figures.py,
  figures_simple.py -> plot_alternative_style.py, tables.py -> make_tables.py; tests renamed to
  test_plot_main_figures.py, test_plot_supplementary_figures.py, test_plot_alternative_style.py. Imports, output paths
  and docstrings updated in experiments/ (also shap_plots, shap_select and diagnose_gap -> figures/diagnostics/,
  figtrace_run -> figures/main/data/), tests/ (test_d13_ctrl, test_diagnose_gap, test_step3a), README.md, the project notes,
  index.json files. Words "simple", "set 2", "v2" (as a version) removed from these scripts and index files
  (v2_act, the method name, kept).
- Index: new results/sev/figures/README.md (one section per folder; per figure: file, title, what it shows, data
  source; command per folder). The four .md indexes (main/figures_index.md, supplementary/figures_index.md,
  supplementary/tables/tables_index.md, alternative_style/index.md) removed; scripts now write only the JSON indexes
  (make_tables writes tables_index.json instead of tables_index.md).
- Commands: one output per script: `python -m experiments.plot_main_figures --fig fig3_class_delivery`;
  `python -m experiments.plot_supplementary_figures --fig main_classes`; `python -m experiments.plot_alternative_style
  --fig S1_class_ontime`; `python -m experiments.make_tables`; `python -m experiments.shap_select --config
  configs/sev.yaml --plots-only` (diagnostics/); `python -m experiments.shap_plots --config configs/sev.yaml --check`
  (reads shap/, no figures). `python -m pytest -q` -> 176 passed, 1 skipped (350 s).
- Check: every moved file compared with HEAD at its old path: 66 byte-identical; regenerated PNGs identical; the two
  regenerated PDFs differ only in /CreationDate; tables .tex and JSON identical apart from line endings; the only index
  change is the source path figures/final -> figures/main. The alternative_style/ figures already differed from HEAD
  before this session (uncommitted redraws of Nov 21: S4 single axis, renamed labels, S10, S11).
- Problems / questions for Aya: (1) results/sev/figures/README.md is written by hand; after adding a figure, add its
  row there (captions stay in the JSON indexes). (2) S12 can now be drawn (`python -m experiments.plot_alternative_style
  --fig S12_shift_trace`, trace file exists locally); not run, since this session changes no figure content.
- Next: pick the paper and poster figures from results/sev/figures/main (README.md lists them).

### 2026-11-21: Step 5 (add-on): one paper-figure style (figures/final), figs 9-14, SHAP additivity fix
- Decision (Aya): experiments/paper_figures_v2.py (figures/final) is the ONE style for all paper figures; labels
  NG-SAC-M [9], Priority rule, Static penalty, SHAP reward (run name ours_act), SGDS (ours). No training; env/,
  fairness/, agents/, configs unchanged. Nothing committed.
- Changed: experiments/paper_figures_v2.py (labels; new fig9_urgent_scenario, fig10_noise, fig11_bounds,
  fig12_training, fig13_waterfall_late, fig14_waterfall_ontime; fig1 caption + additivity sentence; main keeps the
  index entry of a skipped figure (fig7)); experiments/shap_plots.py (readable feature names (FEAT_LABEL),
  additivity(), waterfall samples raised until |base + sum phi - logit| < 0.02, f(x) labelled with the logit);
  tests/test_paper_figures_v2.py (+3 tests, figs 9-14 in the drawing test); results/sev/figures/final/ (figs 1-6,
  8 redrawn: labels only, same data; figs 9-14 new; data/shap_additivity.json; figures_index.md/.json);
  results/sev/shap/waterfall_seed0.npz (recomputed with more samples). Step B files (phi_seed*.parquet,
  shap_selection.json) and shap_values_seed*.npz unchanged.
- Also in the working tree (earlier today, simple set, interrupted before its pytest; superseded as paper style but
  kept): experiments/figures_simple.py (S4 without broken axis, S10 |Delta| heatmap, S11 horizontal ablation, S12
  trace (skipped, no trace file), renamed labels), tests/test_figures_simple.py (+4 tests),
  results/sev/figures/simple/ (redrawn, shap_additivity.json). The simple set itself (S1-S9, H1-H5,
  shap_values_seed<s>.npz recomputed from Step B: max |Delta diff| 1.07e-6 vs shap_selection.json) was made
  earlier on Nov 21 (commit b36a177).
- Commands: `python -m experiments.shap_plots --config configs/sev.yaml --check --plots` (~10 min, mostly the
  1,000,000-sample waterfall); `python -m experiments.figures_simple --all`; `python -m experiments.paper_figures_v2`;
  `python -m pytest -q` -> 176 passed, 1 skipped (289 s).
- Results: additivity of the saved Step B SHAP values (200 samples): |base + sum phi - logit| mean 0.969, 95th
  percentile 3.104 over 18,000 messages (seed 0 1.089 / 3.443; seed 1 0.816 / 2.559; seed 2 1.002 / 3.327;
  results/sev/figures/final/data/shap_additivity.json). Waterfalls: late message (step 18) 20,000 samples, gap
  0.0121, logit 0.389; on-time message (step 106) 1,000,000 samples, gap 0.0132, logit 0.303 (gaps at 200 samples:
  0.601 and 1.593).
- fig7 relabelled (later Nov 21): trace re-created with `python -m experiments.figtrace_run` (frozen NG-SAC-M seed 0
  with and without SGDS-final, test2, 264 s; check: 240 shifts, max |diff D_k| vs per_run_test2_r30_final.csv = 0.0)
  and `python -m experiments.paper_figures_v2 --fig fig7_shift_trace`; line labels now "SGDS (ours)" / "NG-SAC-M [9]".
- Problems / questions for Aya: (1) S12 (simple set) is still skipped from its last run; `python -m
  experiments.figures_simple --fig S12_shift_trace` now works since the trace file exists (gitignored, local only).
  (2) The per-message Step B SHAP values are noisy (mean gap 0.97 logit); the Step B selection uses means over
  1,000 messages per group, so the noise mostly averages out, but single-message plots (beeswarm) are approximate.
  (3) results/sev/figures/final.zip and simple.zip are untracked files not made in this session.
- Next: pick figures 1-14 from figures/final for the paper and poster.

### 2026-11-18: Step 5 (final): submission README and references (documentation only)
- No training, no evaluation runs. env/, fairness/, agents/, configs, results, decisions and seeds unchanged. Nothing committed.
- Changed: README.md (rewritten as the final submission README: title, authors, course, summary, status "Complete. Final
  results on test2 (seeds 200-229).", install, folder structure, reproduce-without-retraining table with times and
  model needs, retrain commands, main test2 table, D1-D21 one line each, seeds, wording rules, benchmark [9]);
  references/README.md (new: [9] with DOI from the PDF metadata; Alshiekh et al. 2018, Dalal et al. 2018; methods named
  in the code (SHAP, expected gradients, SAC, discrete SAC, LayerNorm, Jain, Welch, Holm, Wilcoxon, HiGHS); short-name
  citations of PROJECT_PLAN.html. DOIs other than [9]'s are not in the repo and are marked "check").
- Answered from the code (for the paper): SGDS keep/override rule = agents/sgds.py:227-275 (margin m = 0.02 s, line 64,
  configs/sev.yaml:178, plus a per-action extra margin from agents/sgds_model.py:193); D10 scope = env/hospital_env.py:127-135,
  207 (local uses the base draw c0), 212 + env/servers.py:38 (offloaded uses c = c0 (1 + a HSS)); configs/sev.yaml:44 scope offload.
- Checks (no files in results/ written): `python -m experiments.figures --all --out <scratchpad>` (17 figures, 0 skipped, 26 s);
  `python -m experiments.tables --out <scratchpad>` (5 tables, 2 s; main_results.tex byte-identical to the saved one);
  theta noinv / parity recomputed in memory from results/sev/logs: max difference to the saved files 0.0.
  Training times for the README from train_log.csv: 1.7-6.1 h per 300-episode run.
- Commands: `python -m pytest -q` -> 158 passed, 1 skipped (233 s).
- Results: main table in README section 5 from results/sev/sgds/final_summary.csv (scenario = all): NG-SAC-M D_U 0.479,
  CTFI 0.555; priority rule 0.579 / 0.331; static_penalty_b0.2 0.561 / 0.664; ours_act_b0.2 0.562 / 0.666;
  SGDS-final 0.800 / 0.970, energy x1.003, latency x0.992.
- Problems / questions for Aya: (1) Bounds need NG-SAC-M seed 0's test2 logs, which are not stored; the README lists the
  evaluate command first. (2) The plan's short citations (Hu et al. 2025, Kumaran et al. 2026, Liu et al. 2025, RSA2C) have
  no full reference in the repo; take them from the Milestone 2 bibliography. (3) The old README's calibration and
  base-setting tables are no longer in README.md (still in git history, docs/CHANGELOG.md and docs/PROJECT_PLAN.html).
- Next: write the paper and poster from README section 5, results/sev/figures/paper/ and the SGDS rule list.

### 2026-11-18: D21 ServerOutage stress test (pre-registered; existing models, test2, no training or tuning)
- D21 (fixed before any result): "unseen stress test: server 1 down for steps 167-333 of the shift; tasks sent to it while down are undelivered; its observed load ratio is 1.0 while down; class mixes of Normal and MassCasualty; evaluated on test2 seeds 200-229 with trained models and validation-chosen settings, no retraining or retuning".
- Changed: env/hospital_env.py (opt-in outage: scenarios `<base>+Outage` only, split_scenario, _update_outage; send to the down server = undelivered, reason `outage`, send energy spent, no load added, latency NaN; no random draws);
  env/servers.py (`down`; ratios() and least_loaded() use the observed ratio 1.0 for a down server); configs/sev.yaml (`outage: {server: 1, start: 167, end: 333}`, inclusive, 0-indexed);
  experiments/outage.py (new: groups ngsac / sgds / compare + --analyze; BaseScenario wrapper gives SGDS the base scenario's targets and E_ref/L_ref);
  experiments/figures.py (fig17 `outage`); tests/test_outage.py (new, 7 tests); tests/test_step2g.py, test_step2h.py (config equality ignores `outage`); README.md, the project notes (now README "Decisions", D21).
- Byte-identity: with the option off, the priority rule reproduces the saved validation logs exactly (all columns; test_outage.py); the SGDS re-run on Normal/MassCasualty (900 shifts) matches sgds/per_run_test2_r30_final.csv to 2.2e-16 (CSV rounding); the sgds golden-action test still passes.
- Commands: `python -m experiments.outage --group sgds --seeds <s>` (s = 0..4, parallel), `--group ngsac`, `--group compare` (~13 min wall, 7 processes); `python -m experiments.outage --analyze`; `python -m experiments.figures --fig outage`; `python -m pytest -q` -> 158 passed, 1 skipped (298 s).
- Results (results/sev/outage/summary.csv; D_U / CTFI_noinv; change vs same method without outage):
  Normal+Outage: NG-SAC-M 0.414 / 0.465 (-0.068 / -0.085); priority 0.746 / 0.319 (-0.040 / +0.001); static_penalty 0.504 / 0.581 (-0.085 / -0.108); ours_act 0.522 / 0.605 (-0.057 / -0.071); SGDS-final 0.698 / 0.829 (-0.136 / -0.166), energy x1.004, latency x1.054 vs NG-SAC-M, overrides 56.9 %; SGDS-random 0.671 / 0.797; SGDS-speed 0.616 / 0.731.
  MassCasualty+Outage: NG-SAC-M 0.422 / 0.492 (-0.053 / -0.070); priority 0.382 / 0.347; static_penalty 0.469 / 0.557; ours_act 0.496 / 0.593; SGDS-final 0.647 / 0.801 (-0.101 / -0.127), energy x1.080, latency x0.958, overrides 68.6 %; SGDS-random 0.607 / 0.752; SGDS-speed 0.645 / 0.799.
  SGDS-final vs NG-SAC-M: D_U and CTFI higher in both outage scenarios (Welch seed means, Holm p <= 0.0001; paired Wilcoxon p < 0.0001); guardrails >= 0.997 x NG-SAC-M. Every method loses D_U with the outage (vs_no_outage, Holm p < 0.05); SGDS loses the most in absolute terms (-0.10 to -0.14) but stays highest.
- Problems / questions for Aya: (1) "server 1" = action 1 / load_s1 (index 0). (2) Lost sends are charged the send energy, like a connectivity failure (our choice, documented). (3) The priority rule's least-loaded choice sees the observed 1.0, so it never sends to the down server (0 % drops); NG-SAC-M drops 3.3-4.0 % of messages there. (4) SGDS-speed vs SGDS-final in MassCasualty+Outage: D_U 0.645 vs 0.647 (SHAP ablation gap almost gone in that scenario).
- Next: send results/sev/outage/summary.csv, tests.csv, config.json and figures/paper/fig17_outage.png for analysis; decide whether D21 goes into the paper (robustness paragraph) or the poster only.

### 2026-11-18: Step 5: paper/poster figures and LaTeX tables (code only, from saved result files)
- No training, no new experiments. env/, fairness/, theta files, calibration, seeds, methods and D1-D20 unchanged. Nothing committed.
- Changed (new): experiments/figures.py (16 figures, one function each; CLI `--all` / `--fig <name>`; matplotlib only;
  one color per method, colorblind-checked palette + hatches; PDF + 300 dpi PNG; figures_index.md/.json);
  experiments/tables.py (booktabs: main_results, main_results_by_scenario, tests, sgds_ablation, settings + tables_index.md);
  tests/test_figures.py (6 tests: --all on existing data, empty-folder skip, tables, recomputed means/std = sgds/final_summary.csv,
  SGDS vs NG-SAC-M Holm p = sgds/final_tests.csv, Welch CI).
- Data: test2 seed-level files sgds/seed_level_test2_r30_{final,compare,act,base,noise05,noise10}.csv (first tag wins, as sgds_stats);
  validation only where labelled (Step B SHAP, gap diagnostic, beta screens, SGDS grid). Error bars = std over training seeds.
- Commands: `python -m experiments.figures --all` (16 saved, 0 skipped); `python -m experiments.tables` (5 tables);
  `python -m pytest -q tests/test_figures.py` -> 6 passed; `python -m pytest -q` -> 151 passed, 1 skipped (212 s).
- Outputs: results/sev/figures/paper/fig01-fig16 *.pdf/*.png, figures_index.md; results/sev/figures/paper/tables/*.tex.
- Problems / questions for Aya: (1) Fig 15 shows override / local-rescue / budget-block rates per SGDS variant only: the
  per-scenario and per-class split needs SGDS message logs, which sgds_run does not save (listed in figures_index.md).
  (2) Fig 5 "noise" = Gaussian noise on SGDS's predicted latency (std 0.05 / 0.10 s); NG-SAC-M is unaffected by design.
  (3) results/sev/analysis/ is the old eval split (ours, v1-v3); it is not used (all final figures use the SGDS test2 files).
  (4) The tests table leaves out the priority rule (1 seed, no Welch test).
- Next: review the figures and tables (figures_index.md), pick the ones for the 6-page paper and the poster.

### 2026-11-18: Step 4s: SGDS (D20) integrated as the main method (refactor only, branch sgds-clean)
- No training, no new results, no behaviour change. env/, fairness/, theta files, calibration files, seeds, D1-D20 and
  every other method unchanged. Branch `sgds-clean` (from main); nothing committed or pushed.
- Changed (new): agents/sgds.py (SGDSPolicy wrapper over a frozen base policy, variants, PriorityBase, `from_config`;
  docstrings cite Alshiekh et al. AAAI 2018, [9] Eq. 5, D15/D17/D18/D20); agents/sgds_model.py (completion-time model,
  refs, true_latency, check); experiments/sgds_run.py (run + --compare), sgds_select.py, sgds_stats.py (reuse
  experiments/analyze guardrails/welch/holm); tests/test_sgds.py (moved tests + 5 new) and tests/data/sgds_golden.json
  (actions of 16 validation shifts made by the OLD code); docs/SGDS.md (the former shap_shield/README.md, paths updated).
- Changed: configs/sev.yaml: `sgds:` section with source comments (trigger noinv, rho_min 0.5, e_budget = l_budget 1.10,
  hard_budget false, margin 0.02, window 200, min_count 10, local_rule AU, rho_seed 0, fit_seeds, grids).
  tests/test_step2g.py, test_step2h.py: the sev-vs-default / sev-vs-sev_both config equality tests ignore `sgds`
  (main setting only). README.md (status, new section 0: SGDS main method, ours_act training-time variant, reproduce
  table; code layout; D20 paths), the project notes (code tree, now README "Folder structure"; D20 row file paths only).
- Moved: shap_shield/results/* -> results/sev/sgds/ (30 files, content identical to HEAD apart from CRLF);
  shap_shield/test_sgds.py -> tests/test_sgds.py. shap_shield/{model,shield,run,select_settings,stats}.py are now
  aliases that re-export the new modules (`python -m shap_shield.run` = `python -m experiments.sgds_run`).
- Hard-coded indices replaced by FEATURES lookups (obs[5] -> IDX["msg_class"], obs[8:13] -> load_s1..s5, ...).
  Settings: command line > configs/sev.yaml sgds: (sgds_run warns if chosen.json differs). Constructor defaults are
  now the D20 values (budget 1.10 instead of the old pre-selection 1.08; every script passes settings explicitly).
- New option `sgds.hard_budget` / `--hard-budget` (default false = D20): also checks the base action against the
  budget; if no action is within budget, a0 is kept (budget_blocks). Documented (README 0.1, docstring): in the priced
  variants a local base action is replaced when a server is predicted on time (local is never a priced candidate).
- Equivalence (old shap_shield vs new code, same process, same settings rho_min 0.5 / budget 1.10 / AU):
  validation seeds 100-109 x 4 scenarios, NG-SAC-M seeds 0, 1, 2, variants off rescue minimal final uniform random
  speed: **0 action mismatches** in 420,000 messages (20,000 per seed and variant); message logs (all columns),
  per-run summaries and shield counters identical. Also priority base (2 runs) and noise 0.05 (2 runs): 0
  mismatches. CLI check (`shap_shield.run` old vs `experiments.sgds_run`, --runs 1, off final minimal + compare):
  per_run, seed_level, summary, summary_by_scenario, shield_stats CSVs byte-identical, model_check identical.
  Script: scratchpad eq_full.py (not in the repo); the pytest test replays the golden actions.
- Commands: `python eq_full.py <0|1|2>` (+ `--base priority --runs 2`, `--noise 0.05 --runs 2`);
  `python -m pytest -q tests/test_sgds.py tests/test_step2g.py tests/test_step2h.py` -> 33 passed;
  `python -m pytest -q` -> 145 passed, 1 skipped (334 s).
- test2 commands (new layout; CPU, ~1 s per shift; all six runs independent, can run in parallel, 2-3 at a time on a laptop):
  `python -m experiments.sgds_run --split test2 --runs 30 --seeds 0 1 2 3 4 --variants off final rescue minimal uniform random speed --tag final` (~75 min)
  `python -m experiments.sgds_run --split test2 --runs 30 --seeds 0 1 2 3 4 --variants off --compare --tag compare` (~45 min)
  `python -m experiments.sgds_run --split test2 --runs 30 --seeds 0 1 2 3 4 --base ours_act_b0.2 --variants off final --tag act` (~20 min)
  `python -m experiments.sgds_run --split test2 --runs 30 --base priority --variants off final --tag base` (~4 min)
  `python -m experiments.sgds_run --split test2 --runs 30 --seeds 0 1 2 3 4 --variants off final --noise 0.05 --tag noise05` (~20 min)
  `python -m experiments.sgds_run --split test2 --runs 30 --seeds 0 1 2 3 4 --variants off final --noise 0.1 --tag noise10` (~20 min)
  then `python -m experiments.sgds_stats --tags test2_r30_final test2_r30_compare test2_r30_act test2_r30_base test2_r30_noise05 test2_r30_noise10` (seconds)
- Problems / questions for Aya: (1) shap_shield/ kept as aliases; it can be deleted once nobody uses the old commands.
  (2) The pre-existing uncommitted changes on main (static_penalty_b0.2_seed0 val logs/summary, beta files, untracked
  runs) are still in the working tree, untouched.
- Next: run the six test2 commands above, then sgds_stats; send results/sev/sgds/final_summary.csv, final_tests.csv,
  final_criteria.csv and summary_test2_r30_*.csv for analysis.

### 2026-11-18: Merge sgds-shield into branch merge-sgds; SGDS recorded as D20; fair all-seed test2 comparison (code)
- No training, no new results. env/, fairness/, theta files, calibration, seeds and D1-D19 unchanged. Not merged into main, not pushed (waiting for Aya).
- Merge: branch merge-sgds from main, `git merge origin/sgds-shield --no-commit`. sgds-shield branched from e3c869a and only adds shap_shield/ + one PROGRESS entry; `git diff --stat main origin/sgds-shield -- results/sev/runs/` showed 76 files as deleted only because the branch predates them (ours_act_b0.2 seeds 0/4 + seed0_screen100, ours_act b0.5/b1, ours_act_lag, ours_act_q_con screen, static_penalty_b0.2_seed3, v1_act_b0.2_seed1, v2_act_b0.2_seed0). The 3-way merge changed nothing under results/ (`git diff --cached --stat main -- results/` empty), so no checkout from main was needed. Only conflict: this file (both entries kept, SGDS's D19 -> D20).
- Changed: the project notes (now README "Method details" and "Decisions"; research question and "correction" cover (a) training-time reward correction ours_act D15 and (b) decision-time shield SGDS D20; D20 row; shap_shield/ in the code tree); README.md section 5 (D20) and section 4 (shap_shield/); shap_shield/README.md (D19 -> D20, fair comparison protocol, test2 commands with --seeds 0-4 and a separate compare tag).
- Changed (fair comparison): shap_shield/run.py: `--compare` accepts a run prefix and evaluates every `<prefix>_seed<s>` with model.pt for `--compare-seeds` (default 0-4) under one method label (before: single folders, default static_penalty_b0.2_seed0 only); default list = static_penalty_b0.2, ours_act_b0.2, v1_act_b0.2, v2_act_b0.2, ours_act_q_con_b0.2_eta0.1, ours_act_q_con_b0.5_eta0.1, priority_rule; summaries print n_seeds. shap_shield/stats.py: family "v" for 100-episode screen variants ("(100ep)", ours_act_q_con), kept out of families a-c; n_seeds column in final_summary.csv. shap_shield/test_sgds.py: +1 test (prefix -> seeds with model.pt only, exact folder still works, families).
- Seeds found locally (model.pt): ngsac_m 0-4, static_penalty_b0.2 0-4, ours_act_b0.2 0-4 (300 ep), v1_act_b0.2 0-1, v2_act_b0.2 0, ours_act_q_con b0.2/b0.5 eta0.1 seeds 0-1 (100 ep; validation select_beta: neither feasible, energy > +10 % in COVIDWave/MassCasualty).
- Checked: D20's "base action never budget-blocked" = `bud[a0] = True` in shield.py; "local replaced when a server is predicted on time" = priced variants exclude local from the server set (srv[0] = False).
- Commands: `python -m pytest -q shap_shield` -> 7 passed; `python -m pytest -q` -> 139 passed, 1 skipped (223 s). Timing: 1 test2 shift ~0.9 s (NG-SAC-M), ~1.1 s (SGDS-final).
- Problems / questions for Aya: (1) the working tree on main had uncommitted changes (static_penalty_b0.2_seed0 val logs, eval_summary_val.csv, beta_static_penalty.json, many untracked run/eval files); they were NOT included in the merge commit and are still uncommitted. (2) v1_act/v2_act have fewer seeds (2 and 1) than the others, so their tests are weaker; this is reported via n_seeds.
- Next: Aya runs the test2 commands in shap_shield/README.md section 6 (~2.5 h CPU in total; final ~75 min, compare ~40 min), then `python -m shap_shield.stats --tags test2_r30_final test2_r30_compare test2_r30_act test2_r30_base test2_r30_noise05 test2_r30_noise10`.

### 2026-11-18: Side method SGDS (SHAP-Guided Deadline Shield), proposed as final method (branch sgds-shield, not committed)
- No training. env/, fairness/, theta files, calibration, seeds and D1-D19 unchanged. Everything in shap_shield/ (see its README).
- Changed: shap_shield/shield.py (SGDS over a frozen base: completion-time model, SHAP reservation, SHAP-priced choice, hard energy + latency budgets; variants off/rescue/minimal/final/uniform/random/speed; PriorityBase); model.py (refs E_ref/L_ref, true_latency, check); run.py (--base, --compare, --noise, --local-rule, model_check); select_settings.py (validation grid, plan rule -> results/chosen.json); stats.py (Welch seed means + paired Wilcoxon runs, Holm, criteria); test_sgds.py (6 tests); README.md.
- Commands: `python -m shap_shield.run --split validation --runs 10 --variants off final rescue minimal uniform random speed --tag abl`; `... --base priority --variants off final --compare priority_rule --tag basepri`; `... --seeds 1 2 --base ours_act_b0.2 --variants off final --tag baseact`; `python -m shap_shield.select_settings`; `python -m pytest -q shap_shield` -> 6 passed.
- Results (validation, 10 runs, NG-SAC-M seeds 0-2; shap_shield/results/): NG-SAC-M CTFI noinv 0.575, D_U 0.494; SGDS-final (rho 0.5, budget 1.08) 0.970, 0.800, energy x1.010 (max scen. 1.068), latency x0.997; random 0.941, speed 0.923, minimal 0.922, rescue 0.819, uniform 0.779 (all below final, paired p < 0.001); SGDS over priority rule 0.819; ours_act b0.2 (seeds 1-2) 0.680, SGDS over it 0.972. Grid chose rho_min 0.5, budget 1.10: CTFI 0.979, D_U 0.807, energy max x1.076.
- Model check (NG-SAC-M seed 0 eval logs, MassCasualty, 3 runs): accuracy on all 6 actions 0.958, predicted-ok-but-late 0.0.
- Problems / questions: adopting SGDS as the paper method needs a team decision (D20). ours_act_b0.2_seed0 has only ckpt.pt (no model.pt/meta.json) locally.
- Next: test2 runs listed in shap_shield/README.md section 6, then `python -m shap_shield.stats`.

### 2026-11-17: Step 4r (diagnostic): gap between our policies and the within-budget MILP
- Diagnostic only. No training; env/, fairness/, methods, seeds, theta and calibration files unchanged.
- Changed: experiments/diagnose_gap.py (new): per method x scenario x class (I/A/U/All) action shares (local, s1-s5), mean energy per message, class share of total energy (and of messages), on-time rate per action, and for late messages the share "late but saveable" under the bounds shift model (saveable_now = some action on time at the loads the message actually saw, one-message change; saveable_empty = on time at load 0), plus late reasons. Logs: test2 where available, else validation; full run, else the screen100 snapshot. milp_e110 actions are not saved by bounds.py, so they are re-solved here (same budget 1.10 x NG-SAC-M seed 0 energy per shift and same candidate rule as bounds.py) on NG-SAC-M seed 0's shifts of the same split, cached in results/sev/diagnose_gap/milp_e110_actions_<split>.parquet (resumable).
- Changed: tests/test_diagnose_gap.py (new, 2 tests: saveable_empty >= saveable_now, on-time messages are saveable, load replay = logged loads; main(): shares sum to 1, energy/message shares sum to 1 over classes, MILP cache, MILP within budget and Urgent >= reference, figures).
- Commands: `python -m experiments.diagnose_gap --config configs/sev.yaml --milp-shifts 1` (~5 min: 4 MILP shifts x 60 s + 30 s policies); `python -m pytest -q` -> 131 passed, 1 skipped (340 s).
- Data used: no test2 logs on this laptop, so everything is VALIDATION (seeds 100-109): ngsac_m seeds 0-2, static_penalty_b0.2 seeds 0-2 (300 ep), ours_act_b0.2 and ours_act_q_b0.2 seeds 0-1 (screen100 snapshot; no seed 2). Shift model replays every policy log with 0 mismatches. MILP: PREVIEW, 1 validation shift per scenario only (seed 100); on all 4 the reported solution is the Urgent-first greedy ("ufirst"), the MILP did not beat it within 60 s.
- Results (results/sev/diagnose_gap/diagnose_gap.csv, diagnose_gap.json; results/sev/figures/diagnose_gap_actions.png, diagnose_gap_energy.png). Urgent on time, Normal / Flu / COVID / MassCasualty:
  ngsac_m 0.518 / 0.492 / 0.488 / 0.473; static_penalty_b0.2 0.609 / 0.574 / 0.540 / 0.532; ours_act_b0.2 0.591 / 0.573 / 0.540 / 0.549; ours_act_q_b0.2 0.690 / 0.659 / 0.609 / 0.584; milp_e110 (1 shift) 0.900 / 0.907 / 0.849 / 0.793.
  Urgent local share: policies 0.01-0.14 (ngsac 0.01-0.02, ours_act_q 0.13-0.14), MILP 0.12-0.20. Urgent on time when local: policies 0.58-0.95, MILP 1.00. Urgent on time on s5: policies 0.08-0.36, MILP 0.50-1.00.
  Mean energy per message (MassCasualty): Urgent ngsac 1.14, ours_act_q 1.55, MILP 1.58; Informative/Alert ngsac 1.11/1.13, ours_act_q 1.12/1.16, MILP 0.97/0.97. Urgent share of total energy (MassCasualty, Urgent = 0.38-0.39 of messages): ngsac 0.390, ours_act_q 0.458, MILP 0.495.
  Late Urgent messages: all are timeouts (0 connectivity, 0 dead host) for every policy; saveable_now 0.44-0.59, saveable_empty 0.985-1.000.
- Observations (associated with, not causal; MILP part is a 1-shift preview):
  - Almost every late Urgent message had an on-time option at an empty server (saveable_empty >= 0.985), and none is late because of connectivity or a dead host, so the Urgent gap is associated with routing/congestion, not with messages no action could deliver.
  - About half of the late Urgent messages (0.44-0.59) had an on-time action at the loads they actually saw; the rest are associated with the load left on the servers by earlier messages. ours_act_q has the lowest saveable_now (0.44-0.50) with the highest Urgent rate, i.e. its remaining late Urgent messages are more often congestion-bound.
  - The MILP solution spends LESS energy per Informative/Alert message than every policy (0.97-1.00 vs 1.09-1.22) and more per Urgent message; ours_act_q raises Urgent energy to MILP level (1.55-1.60) but leaves Informative/Alert energy unchanged, so its total energy per message is above the MILP's (MassCasualty 1.31 vs 1.20). The Urgent gap is associated with how the non-Urgent classes are routed, not only with Urgent's own routing.
  - Local processing (5 mJ vs 0.8 mJ per offload) is used by the MILP only for Urgent and only when on time (on time 1.00); the policies' local Urgent messages are on time 0.58-0.95, and all policies send 0.01-0.04 of Informative/Alert locally (MILP 0.00).
  - The MILP sends Urgent to slow servers (s4, s5) only when they are on time (s5 on time 0.50-1.00); the policies' Urgent on s5 is on time 0.08-0.36 (ours_act_q 0.08-0.12), so the server choice for Urgent is associated with the load-blind part of the gap.
- Problems / questions for Aya: (1) the MILP numbers are from 1 validation shift per scenario; run the full 10 shifts (command below, ~40-45 min) before using them. (2) In the preview the reported milp_e110 solution was the Urgent-first greedy on all 4 shifts (bounds.json shows the same pattern on test2: n_not_milp 2-8 of 10), so "MILP" here is mostly that greedy with full latency knowledge. (3) For test2 policy numbers, copy the test2 logs of these runs into results/sev/logs/ (the script picks them up automatically).
- Next: Aya runs `python -m experiments.diagnose_gap --config configs/sev.yaml --milp-shifts 10` (~40-45 min, resumes from the cache) and sends diagnose_gap.csv + the two figures for analysis.

### 2026-11-17: Step 4r (follow-up 5): D19 revised: class-weighted energy cost (before any D19 run)
- No training; no D19 runs existed. env/, fairness/, theta files, seeds and other methods unchanged.
- Revision (Aya, Nov 17): class-weighted energy cost; reason: gap diagnostic (within-budget routing saves energy on Informative / Alert and spends it on Urgent; a uniform cost would also suppress Urgent). r_E = -lambda_s * c_k * e_msg / E_ref_s, c_k = 1.25 - w_k (Informative 1.0, Alert 0.75, Urgent 0.25; w_k = D4 weights). Lambda update unchanged (total, unweighted energy per message vs 1.10 x E_ref_s).
- Changed: reward/act_reward.py (CON_C0 = 1.25, ConActReward.energy_c, cost uses c_k; info records energy_c; docstring); tests/test_d19_con.py (expected values with c_k; new test_class_weighted_energy_cost: c_k per class, Urgent < Alert < Informative cost at equal energy, lambda update on unweighted energy; 8 tests); README.md, the project notes (now README "Decisions", D19 text).
- Commands: `python -m pytest -q tests/test_d19_con.py` -> 8 passed; `python -m pytest -q` -> 132 passed, 1 skipped (427 s).
- Results: none (no training).
- Next: Aya runs the ours_act_q_con screen (beta 0.2 / 0.5, eta 0.1, seeds 0, 1, 100 episodes, GPU), evaluates with --split validation --tag screen100, then select_beta --betas 0.2 0.5 --etas 0.1 --seeds 0 1 --prefer-tag screen100.

### 2026-11-17: Step 4r (follow-up 4): D19 ours_act_q_con (energy cost with dual-ascent lambda_s)
- No training. env/, fairness/, theta files, calibration files, seeds and existing methods unchanged (existing run names unchanged; tested).
- D19 (Aya, Nov 17): ours_act_q (19 inputs, action-aware term, class weights, parity switch, ours_act kappa 2.905) at a fixed beta + r_extra_E = -lambda_s * e_msg / E_ref_s on every message; E_ref_s = NG-SAC-M validation mean energy per message (E_ref in shap_selection_act.json, as D16); after each episode of s: lambda_s <- clip(lambda_s + eta (E_ep_s / E_ref_s - 1.10), 0, 5), start 0. Motivation: the bounds (within-budget optimal routing reaches 74-91 % Urgent by spending energy on Urgent, saving it on other classes).
- Changed: reward/act_reward.py (ConActReward; ours_act_q_con in ACT_VARIANTS / SAME_AS_OURS_ACT); reward/__init__.py (TAKES_ETA += ours_act_q_con); agents/q_obs.py (QOBS_METHODS += ours_act_q_con, so 19 inputs in training and evaluation); experiments/train.py (METHODS entry n_state 19; BETA_ETA_METHODS; run name <method>_b<beta>_eta<eta>_seed<s>; train_log columns lambda_s, lambda_s_next, energy_ratio_ref, addon_energy); experiments/select_beta.py (beta x eta grid when --betas and --etas are both given; chosen_beta + chosen_eta; parity targets by default); configs/default.yaml, sev.yaml, sev_both.yaml (act_reward.con_eta 0.1, con_lambda0 0, con_lambda_max 5, con_energy_tol 0.10); evaluate.py needs no change (meta beta + eta -> run name, QObsPolicy via QOBS_METHODS).
- Changed: tests/test_d19_con.py (new, 7 tests: lambda rises over budget, falls to 0 under, clip 0/5, per scenario; reward = ours_act_q + energy term, lambda 0 -> equal; per-scenario E_ref; state round trip; registry, names, 19 inputs, defaults; 2-episode train + validation eval (lambda columns, update rule in the log, log names, beta/eta columns); select_beta beta x eta grid); tests/test_d17_d18.py (19-input check uses QOBS_METHODS); README.md section 5, the project notes (now README "Decisions", D19 row).
- Commands: `python -m pytest -q` -> 129 passed, 1 skipped (470 s).
- Results: none (no training).
- Problems / questions for Aya: the energy cost is on every message (on time or late), as specified; addon in train_log includes it, addon_energy is its share. lambda_s update uses the episode mean energy per message (same E_ep as D16).
- Next: Aya runs the ours_act_q_con screen (beta 0.2 / 0.5, eta 0.1, seeds 0, 1, 100 episodes, GPU), evaluates with --split validation --tag screen100, then select_beta --betas 0.2 0.5 --etas 0.1 --seeds 0 1 --prefer-tag screen100.

### 2026-11-16: Step 4r (follow-up 3): D17 no-inversion targets, D18 ours_act_q (19 inputs), diagnostic bounds
- No training. env/, fairness/, theta.json, theta_parity.json, calibration files and seeds unchanged.
- D17 (Aya, Nov 16): theta_k^noinv = NG-SAC-M's validation Informative D_I per scenario (3-seed mean), the same for all classes; primary CTFI for the test2 comparison (frozen, parity = sensitivity there).
- D18 (Aya, Nov 16): ours_act_q = ours_act + 3 observation inputs q_I, q_A, q_U (vs parity targets, window 200); 19 inputs for this method only; same kappa as ours_act (its ablation). Reason: "agent observes class shortfall; lets it prioritise Urgent only when it is behind".
- Changed: experiments/theta.py (--noinv, compute_noinv; writes theta_noinv.json only, no overwrite without --force).
- Changed: experiments/analyze.py (third target set noinv when theta_noinv.json exists; --split test2 + --methods (rules 1 seed, others seeds 0-2; family a = every method vs NG-SAC-M; outputs analysis_test2/); column primary in summary/criteria: frozen for eval, noinv for test2; figures take the method list and primary set; eval behaviour unchanged).
- Changed: agents/ngsac_m.py (n_state argument, default 16: actor, critics (+1 Phi), migration net, buffer); agents/q_obs.py (new: ShortfallTracker, QObsPolicy); experiments/train.py (METHODS ours_act_q with n_state 19; tracker reset each episode, obs/obs2/obs_mig augmented; meta.json n_state); experiments/evaluate.py (QObsPolicy for ours_act_q); experiments/runner.py (optional policy hooks start_shift/observe; other policies unchanged); reward/act_reward.py (ours_act_q variant = ours_act term and kappa); experiments/select_beta.py (ours_act_q in REVISION_METHODS: parity by default).
- Changed: agents/rules.py (EarliestFinish, DIAGNOSTIC dict; not in BASELINES, so run_baselines is unchanged); agents/__init__.py; experiments/bounds.py (new, diagnostic upper bounds; see its docstring).
- Changed: tests/test_d17_d18.py (new, 11 tests: noinv value and file safety; analyze test2 with noinv primary; NG-SAC-M and every other method 16 inputs, ours_act_q 19 (critics 20); tracker q = reward q, per-shift reset; ours_act_q reward = ours_act; evaluation q uses only earlier messages; ours_act_q train + test2 evaluation; shift model replays the env exactly; MILP >= reference and earliest finish, <= quick bound, budget respected; EarliestFinish rule); README.md section 4-5, the project notes (now README "Decisions" and "Folder structure"; D17, D18 rows, layout).
- Commands: `python -m experiments.theta --config configs/sev.yaml --noinv` (seconds); `python -m pytest -q` -> 122 passed, 1 skipped (90 s).
- Results (results/sev/theta_noinv.json): Normal 0.838, FluOutbreak 0.832, COVIDWave 0.821, MassCasualty 0.806 (all three classes).
- Bounds, model check only (scratchpad, NOT in results/: NG-SAC-M seed 0 on test2 seed 200, 1 shift per scenario): the shift model replays the logged latency, on_time and energy with 0 mismatches in 4 of 4 shifts. Unconstrained MILP: optimal (gap_U 0) in 5-60 s per shift. Energy-constrained MILP (<= 1.10 x reference energy) did not close in 60 s: gap_U 0.000 (Normal), 0.100 (Flu), 0.124 (MassCasualty), 0.257 (COVID, where the best solution was the Urgent-first greedy, not the MILP). Not results; the real run needs the test2 reference logs.
- Problems / questions for Aya:
  - D18 window scope (CONFIRMED by Aya, Nov 16: keep it): the observation window starts empty at each shift in training and in evaluation (evaluation runs independent shifts, so this is all the agent can know there). The reward's q_k window is unchanged (runs across training episodes, as in ours_act). Using the reward's cross-episode window as the observation in training would differ from evaluation (Urgent has well under 200 messages per shift, so the window would never fill in evaluation). Inputs are q_k (attainment, 1 = at target); the shortfall 1 - q_k is the same information.
  - Bounds hold the reference run's message stream and host trajectory fixed (in the env, actions change storage, hence migrations and the random stream); exact for that fixed shift, approximate for the env.
  - The energy-constrained MILP will often hit the 60 s limit; gap_U and the solution source (milp / ref / efr / ufirst) are reported per shift. U_ub of the constrained run = min(its dual bound, the unconstrained bound).
  - MILP time: about 2 min per shift (two solves) -> 30 shifts x 4 scenarios = about 4 h; 10 shifts per scenario = about 80 min.
- Next: Aya runs the ours_act_q validation screen (100 episodes, seeds 0, 1, beta 0.2 / 0.5 / 1.0, GPU), the test2 reference evaluation and the bounds (commands in this session's message).

### 2026-11-16: Step 4r (follow-up 2): D15 3-sigma outlier cap; v2_act draw kept
- Aya's decisions: (1) 3-sigma outlier cap, g = min(3, max(0, z)) for ours_act and ours_act_lag, min(3, |z|) for v2_act; (2) v2_act's draw kept as is (fixed seed; redrawing would be selection), absolute z kept; D15 note: "v2_act's Urgent feature (msg_complexity) is linked to lateness but not actionable".
- Changed: reward/act_reward.py (Z_CAP = 3 in act_part, docstring); experiments/act_select.py (z_cap and the cap in the recorded rules); tests/test_d15_act.py (test_z_cap_at_3; 15 tests); README.md, the project notes (now README "Decisions", D15 row).
- Commands: `python -m experiments.act_select --config configs/sev.yaml` (overwrote results/sev/shap_selection_act.json); `python -m pytest -q` -> 111 passed, 1 skipped (81 s).
- Results (results/sev/shap_selection_act.json): gamma_k unchanged (Informative 0.566, Alert 1.015, Urgent 0.922). Factor (1 + gamma_k g) over pi_0's late validation messages, mean / max (share > 1): ours_act Informative 1.585 / 2.698 (78 %), Alert 1.852 / 4.045 (84 %), Urgent 1.736 / 3.767 (79 %); v2_act Informative 1.553 / 1.826 (100 %), Alert 1.915 / 2.770 (100 %), Urgent 2.658 / 3.767 (100 %); max = 1 + 3 gamma_k where the cap binds. kappa: ours_act 2.905 (was 2.844), v1_act 5.075, v2_act 1.965 (was 1.946); ours_act_lag = 2.905. Same 10,777 late messages in 7 active pairs; E_ref unchanged.
- Next: Aya runs the 100-episode validation screen (seeds 0, 1), then evaluate --split validation --tag screen100 and select_beta (commands in the previous entry's session message).

### 2026-11-16: Step 4r (follow-up): D15 g revised (z-score, all servers, gamma_k); select_beta on parity targets
- Aya's answers to the 3 questions (before any training): (1) the SHAP part must be substantive and cover all servers; (2) xbar = the second reading (only messages sent to that server), now with sd; (3) the revision selects on parity targets for all methods.
- D15 revised: for a late message sent to server j, g = max(0, (load_j - xbar_jk) / sd_jk), xbar_jk, sd_jk = mean and std (ddof 1) of load_s<j> over pi_0's on-time class-k validation messages sent to server j (seeds 0-2 pooled); local: g = 0; factor (1 + gamma_k g), gamma_k = sum of mean|Delta| over load_s1-s5 / max mean|Delta| over all 16 features (shap_selection.json). v2_act: factor (1 + gamma_k |z|) of its random non-server feature (xbar, sd over on-time class-k messages; absolute z because a random feature has no known bad direction). v1_act unchanged (factor 1). sd = 0 or n < 2 gives g = 0 (did not occur: smallest n is 323, Urgent on server 5). F*_k / omega from shap_selection_ctrl.json are no longer used.
- D16 note: revision selects on parity targets; frozen targets still reported.
- Changed: reward/act_reward.py (act_part, zscore, docstring); experiments/act_select.py (gamma_of, stats_of, class_stats, factor_stats; reads shap_selection.json instead of the ctrl file); experiments/select_beta.py (theta_choice: theta_parity.json by default for ours_act, ours_act_lag, v1_act, v2_act, --theta otherwise as given; default_out: an earlier method scored on parity writes beta_<method>_parity.json, so beta_static_penalty.json stays; mean CTFI vs the frozen theta.json printed and saved as mean_CTFI_frozen / baseline_mean_CTFI_frozen); tests/test_d15_act.py (14 tests: loaded > free for every server j, gamma scaling, sd 0, class_stats on messages sent to j, theta defaults); README.md, the project notes (now README "Decisions", D15, D16 rows), config comments.
- Commands: `python -m experiments.act_select --config configs/sev.yaml` (overwrote results/sev/shap_selection_act.json); `python -m experiments.select_beta --config configs/sev.yaml --method static_penalty --seeds 0 --prefer-tag screen100 --theta results/sev/theta_parity.json --out <temp>` (dry check, output in a temp folder); `python -m pytest -q` -> 110 passed, 1 skipped (232 s).
- Results (results/sev/shap_selection_act.json):
  - gamma_k: Informative 0.566 (load sum 0.2391 / max 0.4224 host_battery), Alert 1.015 (0.1992 / 0.1962 host_battery), Urgent 0.922 (0.1503 / 0.1630 host_battery).
  - Factor (1 + gamma_k g) over all of pi_0's late validation messages, mean / max (share > 1): ours_act Informative 1.627 / 6.073 (78 %), Alert 1.886 / 8.878 (84 %), Urgent 1.776 / 8.884 (79 %); v2_act Informative 1.553 / 1.826 (100 %), Alert 1.915 / 2.770 (100 %), Urgent 2.686 / 4.647 (100 %); v1_act 1 everywhere.
  - kappa: ours_act 2.844, v1_act 5.075, v2_act 1.946 (ours_act_lag = 2.844); same 10,777 late messages in 7 active pairs. E_ref unchanged.
  - Static penalty (seed 0 screens) on parity targets, mean CTFI parity (frozen): NG-SAC-M 0.702 (0.853); b0.05 0.735 (0.878), b0.1 0.730 (0.870), b0.2 0.783 (0.905), b0.5 0.986 (0.974, outside the margin); chosen 0.2, as before.
- Problems / questions for Aya:
  - The max factor of ours_act is about 9 (z up to about 8.6 on the less used servers 4 and 5, whose sd is small: 0.056-0.091). It is not capped. Mean factor 1.6-1.9.
  - v2_act's factor is on average as large as or larger than ours_act's (Urgent 2.69 vs 1.78): late Urgent messages have much higher msg_complexity than on-time ones, so the "random" feature (msg_complexity for Urgent) is itself associated with lateness. Kappa equalizes the mean strength, but the feature's information is not random for Urgent.
- Next: Aya runs the 100-episode validation screen (seeds 0, 1); then evaluate --split validation --tag screen100 and select_beta (parity by default for the revision methods; static penalty with --theta results/sev/theta_parity.json).

### 2026-11-16: Step 4r: method revision D15 (ours_act, v1_act, v2_act), D16 (ours_act_lag), test2 split
- Revision after the Step 4 results; final comparison on the test2 split. No training.
- Decision D15 (Aya, Nov 16): ours_act, r_extra = -beta kappa w_k (1 - q_k)(1 + sum_f omega_kf g_f) for late messages; w_k = D4 weights; q_k from the last 200 class-k messages per scenario vs the parity targets (theta_parity.json); F*_k, omega, xbar from shap_selection_ctrl.json; g_f = max(0, load_s<j> - xbar_kf) only if server j was chosen, 0 otherwise and for local processing. Ablations v1_act (factor 1) and v2_act (one random non-server feature per class, |x - xbar|). Own kappa each (D12 rule, active pairs = below parity).
- Decision D16 (Aya, Nov 16): ours_act_lag = ours_act with beta_s per scenario, after each episode beta_s <- clip(beta_s + eta (theta_U - D_U_window) - eta max(0, E_ep / E_ref - 1.10), 0, 2); start 0.2; kappa = ours_act kappa.
- Changed: reward/act_reward.py (new): ActReward (ours_act, v1_act, v2_act), LagActReward (ours_act_lag), act_part (vectorised, used for kappa too), draw_v2_act.
- Changed: reward/__init__.py: the 4 add-ons registered; make_addon takes eta (ours_act_lag only).
- Changed: experiments/act_select.py (new): builds results/sev/shap_selection_act.json (F*, omega, xbar from ctrl; parity theta; v2_act features; kappa; E_ref) from existing files, no SHAP run.
- Changed: experiments/train.py: 4 methods, --eta, run name <method>_eta<eta>_seed<s> for ours_act_lag, per-episode beta_s update, train_log.csv columns beta_s, beta_s_next, D_U_window, energy_ratio_ref; eta in meta.json.
- Changed: experiments/runner.py: split test2 = seeds 200-229, suffix _test2 (eval 42-71 and validation 100-109 unchanged). experiments/evaluate.py: --split test2, eta-named runs, eta column in logs.
- Changed: experiments/select_beta.py: --seeds (mean of seed means per grid point; missing seeds reported), --etas (ours_act_lag), --prefer-tag (e.g. screen100 logs first). Old behaviour unchanged without these flags.
- Changed: configs/sev.yaml, default.yaml, sev_both.yaml: new act_reward section (sev_both mirrored so test_step2h's sev == sev_both check holds; not used there). tests/test_d15_act.py (new, 11 tests, incl. loaded chosen server > free server). README.md section 5 and the project notes (now README "Decisions"): D15, D16.
- Commands: `python -m experiments.act_select --config configs/sev.yaml` (seconds); `python -m pytest -q` -> 107 passed, 1 skipped (143 s).
- Results (results/sev/shap_selection_act.json): kappa ours_act 5.028, v1_act 5.075, v2_act 4.002 (ours_act_lag = 5.028); 10,777 of 18,216 late pi_0 validation messages in 7 active pairs (Normal, Flu, COVID: Alert and Urgent; MassCasualty: Urgent). v2_act features (seed 0): Informative net_weak_share, Alert msg_hss, Urgent msg_complexity. E_ref: Normal 1.1194, Flu 1.1196, COVID 1.1279, MassCasualty 1.1313. env/, fairness/, theta.json, theta_parity.json unchanged (git diff empty).
- Problems / questions for Aya:
  - The SHAP part is small on pi_0's late messages: mean S = 0.0106; S > 0 for 35 % (Informative), 22 % (Alert), 17 % (Urgent); when S > 0 its mean is about 0.055, max 0.19. So the factor (1 + S) is between 1.00 and 1.19, and ours_act and v1_act have almost the same kappa (5.03 vs 5.08). Choosing servers 4 and 5 never adds anything for Alert and Urgent (load_s4/s5 are not in F*). ours_act vs v1_act may be hard to separate.
  - xbar for g_f: the mean of load_s<j> over ALL on-time class-k messages of pi_0 (the ctrl-file xbar), as worded. An alternative is the mean only over on-time messages that pi_0 sent to server j; not implemented.
  - select_beta still uses the frozen theta.json for CTFI by default (D14: beta uses the frozen targets). The term itself switches on the parity targets. A parity-based selection can be run with --theta results/sev/theta_parity.json --out ... as a check. Please confirm which one decides.
  - static_penalty b0.05, 0.1, 0.2, 0.5 have only seed-0 screens; with --seeds 0 1 the new b0.3/b0.4 points would average 2 seeds (the script prints a note). For a like-for-like comparison use --seeds 0.
- Next: Aya runs the 100-episode validation screen (seeds 0, 1), evaluates with --split validation --tag screen100, then runs select_beta for ours_act, ours_act_lag (--etas), static_penalty.

### 2026-11-16: Step 4 (follow-up 2): D14 parity targets (sensitivity analysis)
- Decision D14 (Aya, Nov 16): parity targets added as a sensitivity analysis; frozen targets remain primary. theta_k^parity = NG-SAC-M overall MDR per scenario, validation split, mean of the 3 seed means, the same for all three classes.
- Changed: experiments/theta.py: `--parity` (compute_parity) writes results/sev/theta_parity.json with provenance; it never writes theta.json and needs --force to overwrite.
- Changed: experiments/analyze.py: q_k, CTFI (from mean D_k, primary form) and CTFI_run under both target sets. New "theta" column (frozen / parity) in summary.csv (one row per set; theta-independent metrics equal in both), tests.csv (parity rows = CTFI tests only; Holm groups include the set, so the primary p-values do not change) and criteria.csv (only the CTFI criterion differs). New figure figures/ctfi_frozen_vs_parity.png. Stops if theta_parity.json is missing.
- Changed: tests/test_analyze.py: 4 new tests (parity = NG-SAC-M validation MDR, parity rows + primary Holm unchanged, missing parity file stops, --parity CLI keeps theta.json); 14 tests in the file. README.md: D14 under decisions.
- Commands: `python -m experiments.theta --config configs/sev.yaml --parity` (the first call wrote the file, then hit a print bug; fixed, rerun with `--force`); `python -m pytest -q` -> 96 passed, 1 skipped (307 s).
- Results: results/sev/theta_parity.json: Normal 0.796, FluOutbreak 0.739, COVIDWave 0.667, MassCasualty 0.584 (all classes). theta.json and theta_eval.json are unchanged (git diff empty). experiments.analyze was not run: v2_b0.5_seed2 is still missing.
- Changed (later, Aya's request): the project notes (now README "Decisions"): D14 row added to the decision table.
- Next: Aya trains and evaluates v2_b0.5_seed2, then runs `python -m experiments.analyze --config configs/sev.yaml`.

### 2026-11-16: Step 4 (follow-up): CTFI from mean D_k as primary; beta-screen points restored
- Aya's answers: criteria use p_holm (per family, metric and scenario), and p_holm_family stays in tests.csv as the stricter check; the rules' run-level tests stay marked "run (1 seed)"; CTFI from mean D_k is the primary CTFI.
- Changed: experiments/analyze.py: q_k and CTFI (primary) are now computed from each seed's mean D_k (30 runs), then mean +- std over seeds, the same form as theta and beta selection. The per-run forms are kept as q_k_run and CTFI_run (secondary). Run-level CTFI tests use CTFI_run (new column "column" in tests.csv). Screen points try the screen100-tagged logs first and keep the record check; screen_points.csv has a "log" column.
- Changed: tests/test_analyze.py: 3 new tests (CTFI from means, run-level CTFI column, tagged screen logs first); 10 tests in the file.
- New logs (validation, nothing overwritten): results/sev/logs/static_penalty_b0.2_seed0_screen100_<scenario>_val.parquet (the 100-episode logs from git commit e1bf1c9, via `git show HEAD:<path> > <new name>`); results/sev/logs/ours_b0.1_seed0_screen100_<scenario>_val.parquet and results/sev/runs/ours_b0.1_seed0_screen100/eval_summary_screen100_val.csv.
- Commands: `python -m experiments.evaluate --config configs/sev.yaml --run results/sev/runs/ours_b0.1_seed0_screen100 --split validation --tag screen100` (36 s): Normal D_U 0.551, energy 1.196, the same as beta_ours.json; `python -m pytest -q` -> 92 passed, 1 skipped (148 s).
- Results: all 12 beta-screen points (static_penalty, ours, ours_ctrl x 4 betas) now load and match their beta_<method>.json records. The 300-episode validation logs of ours_b0.1_seed0 and static_penalty_b0.2_seed0 are unchanged. experiments.analyze was not run again: v2_b0.5_seed2 is still missing.
- Next: Aya trains and evaluates v2_b0.5_seed2, then runs `python -m experiments.analyze --config configs/sev.yaml`.

### 2026-11-16: Step 4: analysis script (sev, test split); stopped on a missing run
- Changed: experiments/analyze.py (new): input check (run folders, 300 episodes, eval logs with seeds 42-71), per-run D_k, q_k, CTFI (frozen validation theta), inversions, MDR, MDR_urg, latency, energy, device and patient guardrails (plan section 4); mean +- std over seed means; ratios vs NG-SAC-M; Welch on seed means (primary) and runs (secondary); Holm per family (a) vs NG-SAC-M, (b) ours_ctrl vs static penalty / ours, (c) ours_ctrl vs V1-V3; criteria table; 4 figures. Outputs to results/sev/analysis/.
- Changed: tests/test_analyze.py (new, 7 tests): Holm, Welch edge cases, guardrails, input check, stop on missing input, end to end, screen-log check.
- Changed: docs/CHANGELOG.md: Step 4 row in the overview table (script done, run blocked).
- Commands: `python -m experiments.analyze --config configs/sev.yaml` -> stopped (exit 1), nothing computed; `python -m pytest -q` -> 89 passed, 1 skipped (53 s).
- Results: none. Missing input: results/sev/runs/v2_b0.5_seed2/ (no folder) and its 4 eval logs results/sev/logs/v2_b0.5_seed2_{Normal,FluOutbreak,COVIDWave,MassCasualty}.parquet. Every other run of the 9 methods passed the check (300 episodes, 30 eval seeds 42-71 per log).
- Problems / questions for Aya:
  - Holm family size: p_holm corrects within (level, family, metric, scenario), e.g. 8 comparisons for family (a), D_U, Normal. tests.csv also has p_holm_family (Holm over every test of a family at that level), which is much stricter. criteria.csv uses p_holm. Please confirm.
  - The rules have one seed, so they have no seed-level test; their criteria rows use the run-level test (test_level "run (1 seed)").
  - CTFI in summary.csv is per run, then averaged (plan section 14). select_beta used the CTFI of the mean D_k, so the numbers differ. summary.csv also has that form as CTFI_means.
  - Beta-screen points (scatter): ours_b0.1_seed0 and static_penalty_b0.2_seed0 validation logs no longer match beta_ours.json / beta_static_penalty.json. They were overwritten by validation evaluations of the 300-episode models (Nov 14 23:37 and 12:01), so the script leaves these 2 screen points out. The 100-episode static_penalty_b0.2 validation logs are still in git HEAD (the working copies are modified); the 100-episode ours b0.1 logs are gone (untracked). The ours_b0.1_seed0_screen100 model could be re-evaluated with a tag if the point is needed.
- Next: train and evaluate v2_b0.5_seed2 (`python -m experiments.train --config configs/sev.yaml --method v2 --beta 0.5 --seed 2 --episodes 300 --device cuda`, then `python -m experiments.evaluate --config configs/sev.yaml --run results/sev/runs/v2_b0.5_seed2`), then rerun `python -m experiments.analyze --config configs/sev.yaml`.

### 2026-11-15: Step 3d: V2 and V3 beta 0.5 seed 0 to 300 episodes (sev, GPU)
- Changed: no code, no packages. New results/sev/runs/v2_b0.5_seed0/ and results/sev/runs/v3_b0.5_seed0/ (300 episodes each, snapshots model_ep50..300.pt, model.pt, ckpt.pt, meta.json).
- Commands (machine Ansel, RTX 3050 Ti Laptop): `python -m experiments.train --config configs/sev.yaml --method v2 --beta 0.5 --seed 0 --episodes 300 --device cuda` and the same with `--method v3`, run side by side. Both: 300 rows, no duplicates, meta episodes_done 300, 3.90 h each, 46.9 s/episode mean. No evaluations run.
- Parallel vs sequential test: v2 alone 26-30 s/episode; with v3 added 46-55 s/episode each (~1.8x, < 2x), so parallel was chosen (~25 s/episode combined vs ~28 s). Midway the GPU reached 88 C and clocked down (episodes ~70 s for ~1 h), then recovered to ~42 s.
- Results (training logs only, exploration on, episodes 260-299 = 10 per scenario; NOT eval numbers), D_U / MDR / latency / energy:
  - Normal: NG-SAC-M s0 0.464 / 0.712 / 0.589 / 1.292; V1 0.538 / 0.770 / 0.560 / 1.377; V2 0.581 / 0.782 / 0.549 / 1.346; V3 0.554 / 0.765 / 0.559 / 1.345.
  - FluOutbreak: 0.431 / 0.673 / 0.624 / 1.249; V1 0.504 / 0.729 / 0.587 / 1.378; V2 0.533 / 0.735 / 0.582 / 1.376; V3 0.505 / 0.722 / 0.587 / 1.334.
  - COVIDWave: 0.457 / 0.604 / 0.675 / 1.276; V1 0.499 / 0.655 / 0.636 / 1.401; V2 0.519 / 0.655 / 0.626 / 1.383; V3 0.502 / 0.652 / 0.638 / 1.349.
  - MassCasualty: 0.427 / 0.529 / 0.731 / 1.290; V1 0.496 / 0.578 / 0.688 / 1.432; V2 0.489 / 0.585 / 0.677 / 1.404; V3 0.486 / 0.577 / 0.689 / 1.401.
  - Files: results/sev/runs/{v2_b0.5_seed0, v3_b0.5_seed0}/train_log.csv.
- Problems / questions for Aya:
  - Energy vs NG-SAC-M (same window): V2 +4.1 %, +10.2 %, +8.4 %, +8.9 % (Normal, Flu, COVID, Mass Casualty); V3 +4.1 %, +6.8 %, +5.7 %, +8.6 %; V1 (earlier run) +6.5 %, +10.4 %, +9.8 %, +11.1 %. Several cells sit at or just above the +10 % guardrail; needs eval numbers.
  - All ablations raise D_U in the training window by similar amounts; no ordering can be claimed from 10 training episodes per scenario with exploration on.
- Next: evaluate v2_b0.5_seed0 and v3_b0.5_seed0 (eval + `--split validation`), then the remaining seeds / ablations as Aya plans.

### 2026-11-15: Step 3d: ours_ctrl beta 0.5 seed 0 to 300 episodes; V1 beta 0.5 seed 0 (300 episodes) (sev, GPU)
- Changed: no code, no packages. Backup copy results/sev/runs/ours_ctrl_b0.5_seed0_screen100/ (the 100-episode screen run, identical copy by `diff -rq`, made before --resume overwrote model.pt). results/sev/runs/ours_ctrl_b0.5_seed0/ now 300 episodes (snapshots model_ep50..300.pt). New results/sev/runs/v1_b0.5_seed0/ (300 episodes).
- Commands (machine Ansel, RTX 3050 Ti Laptop; the two runs side by side on the GPU): `Copy-Item -Recurse results/sev/runs/ours_ctrl_b0.5_seed0 results/sev/runs/ours_ctrl_b0.5_seed0_screen100` (done with `cp -r`); `python -m experiments.train --config configs/sev.yaml --method ours_ctrl --beta 0.5 --seed 0 --episodes 300 --resume --device cuda` (printed "Resuming ... at episode 100"; episodes 100-299, 50.8 s/episode mean, finished 00:35); `python -m experiments.train --config configs/sev.yaml --method v1 --beta 0.5 --seed 0 --episodes 300 --device cuda` (2.87 h, finished 00:39). Both: 300 rows, no duplicates, meta episodes_done 300. No evaluations run.
- Side-by-side check (ours, to choose parallel vs sequential): with both running, ours_ctrl 56-70 s/episode and v1 41-54 s/episode, i.e. about 1.6-1.7x each run's solo time (< 2x, so parallel was faster: est. ~1 h saved). GPU 77 %, each python ~1 core, total CPU 33 %; dwm.exe at ~94 % of a core during the check (screen activity) also competed.
- Results (training logs only, exploration on, episodes 260-299 = 10 per scenario; NOT eval numbers), D_U / MDR / latency / energy:
  - Normal: NG-SAC-M s0 0.464 / 0.712 / 0.589 / 1.292; SP b0.2 0.495 / 0.753 / 0.567 / 1.302; ours_ctrl b0.5 0.537 / 0.785 / 0.546 / 1.356; V1 b0.5 0.538 / 0.770 / 0.560 / 1.377.
  - FluOutbreak: NG-SAC-M 0.431 / 0.673 / 0.624 / 1.249; SP 0.483 / 0.695 / 0.608 / 1.312; ours_ctrl 0.541 / 0.730 / 0.583 / 1.361; V1 0.504 / 0.729 / 0.587 / 1.378.
  - COVIDWave: NG-SAC-M 0.457 / 0.604 / 0.675 / 1.276; SP 0.482 / 0.616 / 0.658 / 1.318; ours_ctrl 0.506 / 0.663 / 0.625 / 1.365; V1 0.499 / 0.655 / 0.636 / 1.401.
  - MassCasualty: NG-SAC-M 0.427 / 0.529 / 0.731 / 1.290; SP 0.467 / 0.551 / 0.712 / 1.328; ours_ctrl 0.503 / 0.598 / 0.676 / 1.391; V1 0.496 / 0.578 / 0.688 / 1.432.
  - D_U < D_A < D_I in every row. Files: results/sev/runs/{ours_ctrl_b0.5_seed0, v1_b0.5_seed0}/train_log.csv.
- Problems / questions for Aya:
  - Energy vs NG-SAC-M (same training-log window): ours_ctrl +5.0 % (Normal), +9.0 % (Flu), +7.0 % (COVID), +7.8 % (Mass Casualty); V1 +6.6 %, +10.3 %, +9.8 %, +11.0 %. Close to the +10 % guardrail; needs the eval numbers before any conclusion.
  - No results/sev/beta_ours_ctrl.json in the repo: beta 0.5 for ours_ctrl was taken from Aya's instruction, select_beta for ours_ctrl was not run here.
  - ours_ctrl_b0.5_seed0/ no longer holds the 100-episode screen model; use ours_ctrl_b0.5_seed0_screen100/ for the beta screen.
- Next: evaluate ours_ctrl_b0.5_seed0 and v1_b0.5_seed0 (eval + `--split validation`); then the remaining seeds / ablations (V2, V3) as Aya plans.

### 2026-11-14: Step 3c: ours_ctrl beta screen, 4 training runs (sev, seed 0, 100 episodes, GPU)
- Changed: no code, no packages (pip dry run against requirements.txt: nothing to install). New run folders results/sev/runs/ours_ctrl_b{0.05,0.1,0.2,0.5}_seed0/ (model.pt, ckpt.pt, model_ep50/100.pt, train_log.csv, meta.json).
- Commands (machine Ansel, RTX 3050 Ti Laptop, one at a time): `python -m experiments.train --config configs/sev.yaml --method ours_ctrl --beta <b> --seed 0 --episodes 100 --device cuda` for b = 0.05 (42.6 min), 0.1 (41.1 min), 0.2 (39.6 min), 0.5 (39.4 min). All 100 episodes, no errors, no duplicate rows. Add-on check before: kappa 33.280, window 200 for every beta (matches shap_selection_ctrl.json). No evaluations run.
- Results (training logs only, exploration on, episodes 80-99 = 5 per scenario; NOT eval numbers), D_U for ctrl b0.05 / 0.1 / 0.2 / 0.5 (NG-SAC-M s0; ours b0.5):
  - Normal 0.448 / 0.554 / 0.576 / 0.612 (0.441; 0.639); FluOutbreak 0.446 / 0.412 / 0.475 / 0.479 (0.445; 0.514); COVIDWave 0.456 / 0.450 / 0.495 / 0.525 (0.436; 0.491); MassCasualty 0.422 / 0.427 / 0.459 / 0.507 (0.416; 0.474).
  - MDR rises with beta (ctrl b0.5: Normal 0.784, Flu 0.734, COVID 0.653, Mass Casualty 0.591 vs NG-SAC-M 0.727 / 0.679 / 0.597 / 0.517); latency falls (b0.5 0.542-0.676 s vs 0.591-0.744 s).
  - Energy ctrl b0.5: 1.376 / 1.332 / 1.327 / 1.424 vs NG-SAC-M 1.338 / 1.325 / 1.322 / 1.378 (max +3.3 %); b0.05-b0.2 at or below NG-SAC-M except Normal b0.2 (+0.3 %).
  - D_U < D_A < D_I in every row. Files: results/sev/runs/ours_ctrl_b*_seed0/train_log.csv.
- Problems / questions for Aya: none from the runs. Training-log numbers are noisy (5 episodes per scenario); beta must come from select_beta on validation.
- Next: `python -m experiments.evaluate --config configs/sev.yaml --run results/sev/runs/ours_ctrl_b<b>_seed0 --split validation` for the 4 betas, then `python -m experiments.select_beta --config configs/sev.yaml --method ours_ctrl`.

### 2026-11-14: Step 3c: D13 variant ours_ctrl (server-load features only); selection + kappa
- Why: Aya's change after the Nov 14 validation screen. Features outside the agent's choice (battery, network) can't steer it, so F*_k is restricted to load_s1-load_s5 (D13).
- Changed: reward/shap_reward.py: CTRL_FEATURES, CTRL_VARIANTS / ALL_VARIANTS, ours_ctrl uses the ours feature part, selection_path(cfg, variant) -> shap_selection_ctrl.json (test override selection_file_ctrl). VARIANTS (ours, v1-v3) unchanged.
- Changed: reward/__init__.py: ours_ctrl add-on registered. experiments/train.py: METHODS["ours_ctrl"] (so evaluate accepts it); docstring command. experiments/select_beta.py: docstring command (--method already free).
- Changed: experiments/shap_select.py: --candidates {all,ctrl}, --phi-dir; select_features(candidates=...); main_ctrl() reads the saved phi files (no SHAP), xbar and D12 kappa from the same validation logs, writes shap_selection_ctrl.json + figures/shap_{delta_bar,late_vs_ontime}_ctrl.png; load_theta()/pi0_D() helpers (same behaviour for the full run).
- Changed: tests/test_d13_ctrl.py (6 tests); README.md D13 + code layout line; the project notes (now README "Decisions"): D13 row.
- Commands: `python -m experiments.shap_select --config configs/sev.yaml --candidates ctrl` (17 s); `python -m pytest -q` -> 82 passed, 1 skipped (127 s).
- Results (results/sev/shap_selection_ctrl.json; validation, NG-SAC-M seeds 0-2, same phi as shap_selection.json; Delta and xbar match it exactly):
  - Informative F* = load_s1 0.717, load_s3 0.152, load_s4 0.131
  - Alert F* = load_s1 0.477, load_s2 0.273, load_s3 0.250
  - Urgent F* = load_s1 0.538, load_s3 0.240, load_s2 0.222 (load_s2 filled: in the top 3 of only 1 seed, as are load_s4 and load_s5; chosen by mean |Delta|)
  - kappa ours_ctrl = 33.280 (mean static 0.7879 / mean unscaled 0.02367; 5,369 of 18,216 late messages; pairs Normal A, U; Flu A, U; COVID U). Compare ours 24.75 (shap_selection.json).
- Problems / questions for Aya: Urgent's third feature is a fill (only load_s1 and load_s3 qualify in at least 2 seeds). Aya, Nov 14: keep 3 features with the fill rule, no change.
- Next: beta screen for ours_ctrl (4 train runs, seed 0, 100 episodes, GPU), then evaluate --split validation and select_beta --method ours_ctrl.

### 2026-11-14: Step 2d/3c: static penalty beta 0.2 to 300 episodes; ours beta 0.2 and 0.5 screen runs (sev, seed 0, GPU)
- Changed: no code. Installed the Step 3a packages missing from this machine's .venv (`python -m pip install -r requirements.txt`: shap 0.51.0, matplotlib 3.11.2 + deps; dry run showed no change to numpy/torch/pandas). Note: requirements comment says tested with shap 0.54.1.
- Commands (machine Ansel, RTX 3050 Ti Laptop, one run at a time):
  - Nov 13 (before the pull of 600959a/109887b): `python -m experiments.train --config configs/sev.yaml --method static_penalty --beta 0.05 --seed 0 --episodes 100 --device cuda` (39.6 min) and `--beta 0.1` (39.4 min); `--beta 0.2` (100 episodes, 38.6 min).
  - `python -m experiments.train --config configs/sev.yaml --method static_penalty --beta 0.2 --seed 0 --episodes 300 --resume --device cuda` (episodes 100-299, 36.0 s/episode mean; resumed cleanly at 100, 300 log rows, no duplicates).
  - `python -m experiments.train --config configs/sev.yaml --method ours --beta 0.2 --seed 0 --episodes 100 --device cuda` (37.3 min) and `--beta 0.5` (37.3 min). Both 100 episodes, no errors.
  - `python -m pytest -q`: 74 passed, 1 skipped, 2 failed (No module named 'shap'); after the install tests/test_step3a.py 17 passed. No evaluations run.
- Results (training logs only, exploration on, episodes 80-99 = 5 per scenario; NOT eval numbers), MDR / D_I / D_A / D_U / latency / energy:
  - Normal: NG-SAC-M s0 0.727 / 0.767 / 0.622 / 0.441 / 0.591 / 1.338; SP b0.2 0.752 / 0.781 / 0.671 / 0.562 / 0.563 / 1.317; ours b0.2 0.741 / 0.767 / 0.680 / 0.539 / 0.572 / 1.346; ours b0.5 0.778 / 0.805 / 0.695 / 0.639 / 0.550 / 1.420.
  - FluOutbreak: NG-SAC-M 0.679 / 0.760 / 0.623 / 0.445 / 0.622 / 1.325; SP b0.2 0.710 / 0.793 / 0.653 / 0.462 / 0.599 / 1.297; ours b0.2 0.705 / 0.800 / 0.635 / 0.440 / 0.600 / 1.307; ours b0.5 0.733 / 0.812 / 0.672 / 0.514 / 0.582 / 1.394.
  - COVIDWave: NG-SAC-M 0.597 / 0.742 / 0.583 / 0.436 / 0.687 / 1.322; SP b0.2 0.621 / 0.756 / 0.604 / 0.484 / 0.661 / 1.337; ours b0.2 0.620 / 0.767 / 0.600 / 0.474 / 0.665 / 1.318; ours b0.5 0.638 / 0.757 / 0.634 / 0.491 / 0.644 / 1.374.
  - MassCasualty: NG-SAC-M 0.517 / 0.714 / 0.557 / 0.416 / 0.744 / 1.378; SP b0.2 0.554 / 0.741 / 0.577 / 0.474 / 0.719 / 1.413; ours b0.2 0.560 / 0.780 / 0.586 / 0.469 / 0.709 / 1.402; ours b0.5 0.570 / 0.770 / 0.604 / 0.474 / 0.698 / 1.403.
  - SP b0.2 episodes 280-299, D_U: Normal 0.468, Flu 0.489, COVID 0.485, Mass Casualty 0.468.
  - D_U < D_A < D_I in every row above. Files: results/sev/runs/{static_penalty_b0.2_seed0, ours_b0.2_seed0, ours_b0.5_seed0}/train_log.csv.
- Problems / questions for Aya:
  - results/sev/runs/static_penalty_b0.2_seed0/eval_summary_val.csv belongs to the 100-episode model (beta selection); model.pt is now the 300-episode model (the 100-episode one is model_ep100.pt). Re-evaluate before using that folder's summaries.
  - The Nov 13 entry for sev NG-SAC-M seed 2 (Nakhoul's machine) was an uncommitted local edit and is no longer in this file; it may be in GitHub Desktop stash@{0} (branch seed-2-80%).
- Next: evaluate ours_b0.2_seed0 and ours_b0.5_seed0 on validation (`python -m experiments.evaluate --config configs/sev.yaml --run results/sev/runs/ours_b0.2_seed0 --split validation`, same for b0.5), then select_beta for ours; evaluate static_penalty_b0.2_seed0 (300 episodes) on eval + validation.

### 2026-11-13: Step 3b: exclude features constant within a class from F*_k
- Changed: experiments/shap_select.py: select_features() drops CONSTANT_IN_CLASS (msg_class) before ranking (top per seed, counts, fill by mean |Delta|); records "excluded" per class and "excluded_constant_in_class" + "exclusion_rule" at top level; removed the now-empty "selected_constant_in_class"; module docstring updated. V2 already used the same pool (draw_v2).
- Changed: tests/test_step3a.py: test_select_features_rule checks msg_class is excluded even with the largest |Delta| and the next feature fills its place.
- Changed: README.md: one line under D12 ("features constant within a class are excluded, since |x - xbar| = 0").
- Commands: .venv/Scripts/python -m pytest -q -> 76 passed, 1 skipped.
- Results: none new. The existing results/sev/shap_selection.json (made before this fix) has Urgent F* = host_battery, net_weak_share, msg_class, so it is stale: F*_Urgent, omega and kappa (ours 26.67, v1 5.53, v2 39.93, v3 42.80) must be regenerated.
- Problems / questions for Aya: rerun `python -m experiments.shap_select --config configs/sev.yaml` (about 30-35 min, Aya's terminal), then check F*_Urgent and kappa before the beta screen.
- Next: Aya reruns shap_select; then Step 3c beta screen for ours.


---

### 2026-11-13: Step 3a fix: D12 kappa over active (scenario, class) pairs; theta frozen
- Why: Aya's change to D12. Pooling all late messages (Step 3a as first written) included pairs where NG-SAC-M sets the target (q_k = 1, our term 0), which inflated kappa (smoke run: about 71).
- Changed: experiments/shap_select.py `compute_kappa`: both means (static w_k and unscaled term, beta = 1) now over the same late messages of pi_0 (validation, 3 seeds) in (scenario, class) pairs with q_k < 1 under the frozen theta; saves `n_late`, `n_late_all`, `active_pairs` per variant; stops if no pair is active. Same rule for V1-V3 (each its own kappa). Docstrings in shap_select.py and reward/shap_reward.py.
- Changed: the project notes (now README "Decisions"): D12 row, README section 5 D12 and status; tests/test_step3a.py: kappa test (inactive Informative message left out of both means, active_pairs, stop when none active); end-to-end test uses targets 1.0 so pairs are active.
- Commands: `python -m pytest -q`: 76 passed, 1 skipped (CUDA), 114 s. `python -m experiments.theta --config configs/sev.yaml --freeze` (seconds).
- Results (results/sev/theta.json, validation seeds 100-109, frozen 2026-11-13, NG-SAC-M seeds 0-2 + priority rule; D11):
  - Normal: I 0.838 (NG-SAC-M), A 0.925 (priority rule), U 0.793 (priority rule)
  - FluOutbreak: I 0.832 (NG-SAC-M), A 0.769 (priority rule), U 0.617 (priority rule)
  - COVIDWave: I 0.821 (NG-SAC-M), A 0.652 (NG-SAC-M), U 0.495 (priority rule)
  - MassCasualty: I 0.806, A 0.616, U 0.473 (all NG-SAC-M)
  - NG-SAC-M q_k under this theta (validation; I / A / U): Normal 1 / 0.714 / 0.651; Flu 1 / 0.857 / 0.806; COVID 1 / 1 / 0.984; Mass Casualty 1 / 1 / 1. So the kappa pairs are Normal A, U; Flu A, U; COVID U.
  - results/sev/theta_eval.json (eval seeds 42-71, reporting only): Normal 0.841 / 0.916 / 0.786; Flu 0.833 / 0.762 / 0.599; COVID 0.819 / 0.647 / 0.481; Mass Casualty 0.823 / 0.613 / 0.470 (COVID Urgent from NG-SAC-M on eval, priority rule on validation).
- Problems / questions for Aya:
  - theta.json records git_commit 0b527e1 (HEAD), but the Step 3a code is not committed yet; committing before the shap_select run makes the commit ID in shap_selection.json meaningful.
  - COVID Urgent is barely active (q_U 0.984), so it contributes few weighted messages to kappa; in Mass Casualty our term is inactive for pi_0.
- Next: Aya runs (c) `python -m experiments.shap_select --config configs/sev.yaml` (~30 min), then the beta screen for ours (d) and select_beta (e) as in the previous entry.

### 2026-11-13: Step 3a: D11 theta freeze, D12 kappa, Step B SHAP code, Step C add-ons (sev)
- Decisions recorded: D11 (targets from NG-SAC-M 3-seed mean + priority rule only, frozen from validation logs) and D12 (kappa strength match) in the project notes (now README "Decisions") and README section 5.
- Changed: experiments/theta.py: a method's D_k = mean over its seeds of the seed means (was the pooled mean over seeds x runs; same value when every seed has the same runs, never a max); per-seed D_k saved; `--freeze` writes <results>/theta.json (validation) + theta_eval.json (eval, reporting) with provenance (frozen, D11, setting, date, git commit, methods, seeds, split); refuses an existing theta.json without --force, any method set other than {ngsac_m, priority_rule}, and NG-SAC-M seeds other than 0-2. `find_logs` takes a snapshot tag.
- Changed: experiments/select_beta.py: NG-SAC-M reference = mean over its seeds (`--baseline ngsac_m`, default; `ngsac_m_seed0` still possible); `--theta` defaults to <results>/theta.json (notes if not frozen or not validation); output records baseline_seeds and theta_frozen.
- New: experiments/shap_select.py (Step B, plan section 12): per NG-SAC-M seed, 256 class-stratified background states (equal per class) and up to 1,000 late + 1,000 on-time messages per class from the validation logs (4 scenarios pooled); SHAP of the chosen action's logit; Delta, F*_k (top 3 in >= 2 of 3 seeds; capped/filled by mean |Delta|, fills listed), omega, xbar (all 16 features, all on-time class-k messages, mean of seed means), V2's random feature (seed shap_reward.v2_seed, msg_class excluded), kappa for ours and V1-V3 (D12). Saves shap_selection.json, shap/phi_seed<s>.parquet, figures/shap_delta_bar.png, figures/shap_late_vs_ontime.png; `--plots-only` redraws.
- New: reward/shap_reward.py: F = -beta kappa_v (1 - q_k) g_v(x), late messages only; q_k = min(share / theta_k, 1), share over the last 200 class-k messages, one window per (scenario, class) (ours: theta is per scenario); g: ours = sum omega |x - xbar| over F*_k, v1 = 1, v2 = one random feature, v3 = mean over all 16. Windows saved in meta.json (`addon_state`) and restored on --resume; `addon_info` (variant, kappa, window) in meta.json.
- Changed: reward/__init__.py (ours, v1, v2, v3 registered), experiments/train.py (METHODS + addon state in checkpoints), configs/default.yaml, sev.yaml, sev_both.yaml (new `shap_reward` section: beta placeholder 0.1, window 200, v2_seed 0), requirements.txt (shap>=0.45, matplotlib>=3.8; installed shap 0.54.1, matplotlib 3.11.2 with Aya's OK).
- New: tests/test_step3a.py (17 tests): theta = mean of seed means (not max, not pooled); freeze files, provenance, no overwrite, D11 method set, 3 seeds required; select_beta seed-mean reference and default theta; add-on zero when on time / q_k = 1, formula, window of 200, per-(scenario, class) windows, variants differ only in g, state round trip, registration, missing selection stops; tiny `ours` train + --max-hours/--resume = uninterrupted log + validation evaluation names; select_features rule (count, fill, omega); kappa formula; V2 draw; GradientExplainer additivity on a LayerNorm net; shap_select end to end.
- Explainer check (real model, ngsac_m_seed0, Normal validation states; scratch scripts, not saved): DeepExplainer warns "unrecognized nn.Module: LayerNorm" and fails shap's additivity check (max error 0.18 vs logit range 1.45 on 20 messages). GradientExplainer, single chosen-action output, nsamples 200: mean |sum phi - (f(x) - E f)| = 0.0067 vs mean |f(x) - E f| = 0.133 (15 messages); 0.11 s per message. So GradientExplainer is the default.
- Commands: `python -m pip install "shap>=0.45" matplotlib`; `python -m pytest -q`: 76 passed, 1 skipped (CUDA), 144 s. Smoke run into the scratchpad only (not results): `python -m experiments.theta --config configs/sev.yaml --methods ngsac_m priority_rule --split validation --out <scratch>/theta_val.json` and `python -m experiments.shap_select --config configs/sev.yaml --theta <scratch>/theta_val.json --per-group 20 --background 30 --out-dir <scratch>` (57 s; 20 messages per group, so its selection and kappa are not results).
- Results: no frozen result yet. Found: sev NG-SAC-M seed 2 (machine "Ansel", 300 episodes, commit 735191e) is already evaluated on both splits (results/sev/logs/ngsac_m_seed2_*.parquet, 11:24-11:25), so command (a) is done. The validation theta from that scratch run (same rule as the freeze; for orientation only): Normal I 0.838 (NG-SAC-M), A 0.925 (priority), U 0.793 (priority); Flu 0.832 / 0.769 (priority) / 0.617 (priority); COVID 0.821 / 0.652 (NG-SAC-M) / 0.495 (priority); Mass Casualty 0.806 / 0.616 / 0.473 (all NG-SAC-M).
- Problems / questions for Aya:
  - D12 pools all late messages, including those of classes where NG-SAC-M sets the target (q_k = 1, so the SHAP term is 0: Informative everywhere, all classes in Mass Casualty). That makes kappa large (smoke run: about 71 for ours, 14 for V1), so per late Urgent/Alert message our term will be several times the static w_k, while the mean over all late messages is equal. This is what D12 says; a per-class match is the alternative if you want equal strength per class. Please confirm before the screen.
  - msg_class is constant within a class, so if Step B selects it, its |x - xbar| term is always 0 (flagged in shap_selection.json as `selected_constant_in_class`). The smoke run did not select it.
  - In Mass Casualty NG-SAC-M sets all three targets, so q_k = 1 there for pi_0. Our term can only act once training falls below NG-SAC-M's level in that scenario.
  - The static-penalty b0.5 screen run was still running (4 episodes logged); the new code does not change static_penalty training or its meta.json.
- Next: Aya runs (b) theta freeze, (c) shap_select (~30 min), then (d) the 4 beta-screen runs for ours, (e) select_beta for static_penalty and ours.

### 2026-11-12: Step 2h: severity scope (both / offload); sev now uses offload
- Why: in sev (Step 2g) No Offloading's Urgent on-time was 11-16 % vs [9]'s 33.8 % (Table 13), close to [9]'s No Offloading MDR 31.9 %, which suggests [9]'s Urgent delay is server-side only. Asked by Aya (rule 1 lifted for env/ and the calibration code in this step). No training.
- Changed: env/hospital_env.py: `severity_scope(cfg)` and `SEVERITY_SCOPES`; each message keeps the base draw c0 and `complexity_local` (= c in scope both, c0 in scope offload); local latency uses `complexity_local`. Same random stream; obs (msg_complexity = offloaded c) unchanged. Logs get a `complexity_local` column.
- Changed: env/config.py: default `patients.severity_scope: both`; refuses a latency_calibration.json fitted with another scope (a file without the field counts as both). configs/default.yaml: `severity_scope: both`.
- Changed: configs/sev.yaml now `severity_scope: offload` (setting sev). New configs/sev_both.yaml = the Step 2g sev config, renamed (setting sev_both, scope both).
- Changed: experiments/calibrate_severity.py saves `severity_scope`; experiments/train.py meta.json stores `severity_scope`.
- New: experiments/compare_scope.py (the fixed rule: MARE vs [9]'s 7 Normal numbers from the Parquet logs, per-run means; decided on validation seeds 100-109, eval 42-71 reported). Output results/scope_comparison.json.
- Moved: results/sev/ -> results/sev_both/ (contents untouched: Step 2g calibration, baselines, logs, and Aya's partial 30-episode run runs/ngsac_m_seed0/train_log.csv, 6 rows, no model; no python process was running). results/sev/ redone from scratch with the new sev.yaml.
- New: tests/test_step2h.py (8 tests): scope values in the 3 configs, sev = sev_both except setting/scope; missing scope = both; bad scope raises; scope offload: same messages/obs/actions, local latency x 1/(1 + a HSS), offloaded latency equal; No Offloading latency independent of a in scope offload; calibration scope mismatch refused; meta has scope; MARE rule. tests/test_step2g.py: sev-vs-default config test now allows severity_scope; the fake sev calibration has scope offload.
- Commands: `python -m experiments.calibrate_severity --config configs/sev_offload.yaml` (temporary config, then renamed to sev.yaml), `python -m experiments.run_baselines --config configs/sev_offload.yaml` (+ `--split validation`), `python -m experiments.compare_scope --configs configs/sev.yaml configs/sev_offload.yaml`; after the decision: `mv results/sev results/sev_both`, `python -m experiments.calibrate_severity --config configs/sev.yaml`, `python -m experiments.run_baselines --config configs/sev.yaml` (+ `--split validation`): all 32 Parquet logs and both summaries identical to the sev_offload run, which was then deleted with configs/sev_offload.yaml; `python -m experiments.compare_scope` (final names). `python -m pytest -q`: 59 passed, 1 skipped (CUDA), 23.3 s. Extra check (not saved): base config rerun of priority rule and proxy (Normal, eval) equals results/logs Parquet in every column.
- Results (results/sev/latency_calibration.json): a = 0.9110, l_loc = 1.3554 s (= base value: in scope offload No Offloading does not depend on a), l_off = 0.3395 s; fitted No Offloading 0.834 s, proxy 0.620 s, proxy Urgent 0.398. Scan proxy Urgent vs a: 0.656 (0), 0.500 (0.5), 0.387 (1), 0.227 (2).
  - Rule (results/scope_comparison.json), Normal, [9] / sev_both val / sev val (eval): No Offloading MDR 0.319 / 0.314 / 0.300 (0.304); No Offloading Urgent 0.338 / 0.109 / 0.291 (0.311); priority MDR 0.424 / 0.444 / 0.410 (0.421); priority Urgent 0.765 / 0.802 / 0.793 (0.786); priority latency 0.768 / 0.712 / 0.748 (0.740); proxy Urgent 0.397 / 0.388 / 0.412 (0.364); proxy latency 0.62 / 0.619 / 0.619 (0.622). **MARE validation 12.7 % (both) vs 4.8 % (offload); eval 14.0 % vs 4.0 %. Offload wins.**
  - Checks (calibration seeds, pooled): proxy Normal MDR 0.647 ([9] 0.728), D_I 0.676, D_A 0.582; proxy Urgent Flu / COVID / Mass Casualty 0.371 / 0.385 / 0.387 ([9] 0.386-0.404); priority rule Normal 0.733 s / 0.425 / Urgent 0.730; No Offloading MDR 0.305 / Urgent 0.305.
  - Baselines sev, eval seeds 42-71 (results/sev/baseline_summary.csv), Normal MDR / D_I / D_A / D_U / latency: No Offloading 0.304 / 0.302 / 0.315 / 0.311 / 0.840 s (same in all scenarios); priority rule 0.421 / 0.302 / 0.916 / 0.786 / 0.740 s; proxy 0.646 / 0.682 / 0.548 / 0.364 / 0.622 s. Priority rule D_U Flu / COVID / Mass Casualty 0.599 / 0.478 / 0.404; proxy D_U 0.382 / 0.387 / 0.377, latency 0.662 / 0.722 / 0.775 s.
- Problems / questions for Aya:
  - In scope offload the observed msg_complexity is the offloaded (severity-scaled) c, so it carries severity information like msg_hss. Ours; the alternative (observe c0) would hide the server-side cost from the agent.
  - The priority rule's Urgent rate still falls steeply with the scenario (0.786 Normal -> 0.404 Mass Casualty) while the proxy stays near 0.38; [9] Table 15 has no priority-rule rows to check this against.
  - Proxy MDR stays below [9] (64.6 % vs 72.8 %), as before.
  - Aya's partial sev 30-episode check (6 episodes, scope both) is now in results/sev_both/runs/ngsac_m_seed0/; it is not valid for the new sev.
- Next: Aya runs the 3 overnight NG-SAC-M runs in sev (commands in this session's final message), then `python -m experiments.evaluate --config configs/sev.yaml` for each run.

### 2026-11-12: Step 2g: severity-dependent complexity (D10), sev setting as the main setting
- Why: in our base env NG-SAC-M is class-blind (D_I = D_A = D_U, about 0.80), while [9] reports MDR 72.8 % but Urgent 39.7 % (Table 13) and 38.6-40.4 % Urgent in all scenarios (Table 15). Approved by Aya and Nakhoul; rule 1 lifted for env/ and the calibration code in this step only. No existing result was modified or deleted.
- Changed: env/hospital_env.py: c = U(0.5, 1.5) x (1 + a x HSS) (same single uniform draw); new `complexity_feature()`: (c - 0.5) / (1.5(1 + a) - 0.5), which equals the old (c - 0.5) / 1.0 for a = 0. Note: the prompt's literal "divide by 1.5 x (1 + a)" would change a = 0 observations (c / 1.5), so I used min-max scaling with that maximum, which satisfies both requirements.
- Changed: env/config.py: `setting` (default "base") and `patients.severity_a` (default 0); `results_dir(cfg)` = results/ (base) or results/<setting>/; latency_calibration.json is read from the setting's folder and may set severity_a; scenario_mix.json stays shared in results/ (it does not depend on complexity).
- Changed: configs/default.yaml: `setting: base`, `severity_a: 0.0`, comments. New configs/sev.yaml: identical except `setting: sev` and `severity_a: 1.0` (placeholder; the fitted value in results/sev/latency_calibration.json overrides it).
- New: experiments/calibrate_severity.py: joint fit of l_loc, l_off, a (Normal, seeds 1000-1009). Latency is exactly linear in l_loc and l_off in random mode, so for each a they are solved in closed form from one unit-latency run; a by brentq on the proxy Urgent rate; then verified with ordinary runs (stops without saving if any target is off by > 0.005). Pooled rates.
- Changed: --config on calibrate_latency (refuses severity_a != 0), run_baselines, train, evaluate, theta, select_beta; default outputs follow the setting. train meta.json now stores `setting` and `severity_a`; evaluate refuses a model from another setting (old runs count as base).
- Changed: README (status, new section 2b, D10, code layout), the project notes (now README "Decisions" and "Folder structure"; D10, settings note, layout).
- New: tests/test_step2g.py (12 tests): a = 0 reproduces fingerprints of obs + messages recorded with the pre-2g code (3 shifts, random and host mode); complexity = c_0 (1 + a HSS) message by message; obs in [0, 1] before clipping for a = 0.88 and 3; sev.yaml = default.yaml except setting and a; calibration read from the sev folder; run_baselines/train/evaluate with sev write only under results/sev/; --config flag; evaluate refuses cross-setting models; calibrate_latency refuses sev.
- Commands: `python -m experiments.calibrate_severity --config configs/sev.yaml` (58 s); `python -m experiments.run_baselines --config configs/sev.yaml` (37 s) and `... --split validation`; `python -m pytest -q`: 51 passed, 1 skipped (CUDA), 32.6 s. Extra check (not saved): base config rerun of priority rule and proxy is bit-identical to the existing results/logs Parquet files (obs features, complexity, actions, latency, on_time). md5 of results/baseline_summary.csv, baseline_summary_val.csv and latency_calibration.json unchanged.
- Results (results/sev/latency_calibration.json): a = 0.8807, l_loc = 1.1312 s, l_off = 0.3419 s. Fitted: No Offloading 0.834 s, proxy 0.620 s, proxy Urgent 0.398 (targets 0.834 / 0.62 / 0.397). Scan of proxy Urgent vs a: 0.656 (a 0), 0.488 (0.5), 0.375 (1), 0.207 (2).
  - Checks (calibration seeds, pooled): proxy Normal MDR 0.648 ([9] 0.728); proxy D_A 0.577, D_I 0.678 (ours, not in [9]); proxy Urgent Flu / COVID / Mass Casualty 0.371 / 0.369 / 0.371 ([9] 0.386-0.404); priority rule Normal 0.699 s / 0.449 / Urgent 0.734 ([9] 0.768 / 0.424 / 0.765); No Offloading Normal MDR 0.310 / Urgent 0.160 ([9] 0.319 / 0.338).
  - Baselines sev, eval seeds 42-71 (results/sev/baseline_summary.csv), Normal MDR / D_I / D_A / D_U / latency: No Offloading 0.316 / 0.344 / 0.234 / 0.111 / 0.841 s; priority rule 0.455 / 0.344 / 0.916 / 0.792 / 0.705 s; proxy 0.646 / 0.684 / 0.539 / 0.358 / 0.623 s. Validation split: results/sev/baseline_summary_val.csv (proxy Normal D_U 0.388).
  - Other scenarios (eval): priority rule D_U Flu 0.604, COVID 0.483, Mass Casualty 0.408 (base: 0.850 / 0.749 / 0.692); proxy MDR falls 0.646 -> 0.461 from Normal to Mass Casualty and latency rises 0.623 -> 0.791 s (more severe messages are heavier); No Offloading latency 0.841 -> 1.084 s.
- Problems / questions for Aya:
  - No Offloading Urgent is 16.0 % vs [9]'s 33.8 %. In [9], No Offloading's Urgent rate (33.8 %) is close to its overall MDR (31.9 %), so [9]'s local processing looks class-blind, while D10 makes Urgent messages heavier both locally and offloaded. A check, not fixed; worth one sentence in the paper as a limitation of D10.
  - In heavier scenarios the shift's mean latency rises (proxy 0.79 s, No Offloading 1.08 s in Mass Casualty) because the class mix is more severe. [9] Table 15 is consistent for Urgent (ours 36.9-37.1 % vs 38.6-40.4 %), but if [9] reports latency per scenario this may differ; I did not check it.
  - The proxy's Urgent rate is 35.8 % on eval seeds vs 39.8 % on calibration seeds: only ~25 Urgent messages per Normal shift, so it is noisy.
  - Proxy MDR stays below [9] (64.8 % vs 72.8 %), as in the base setting (drops + latency spread).
  - The base-setting NG-SAC-M seeds 0-2 and the static-penalty screen stay in results/ as the sensitivity check; the sev setting needs its own NG-SAC-M (3 seeds), static-penalty grid and theta.
- Next: Aya runs the 30-episode sev NG-SAC-M check (`python -m experiments.train --config configs/sev.yaml --seed 0 --episodes 30`, then `python -m experiments.evaluate --config configs/sev.yaml --run results/sev/runs/ngsac_m_seed0`); then review whether NG-SAC-M's Urgent gap shows up in sev.

### 2026-11-12: Step 2f: model snapshots, validation split, theta_k script, beta selection
- Changed: experiments/train.py: `--snapshot-every N` (default 50; 0 = off) saves model_ep<N>.pt (weights only, no buffer) every N episodes.
- Changed: experiments/runner.py: `VAL_SEEDS` = 100-109, `SPLITS`, and the naming helpers `log_name()` / `summary_name()`: logs `<run>[_<tag>]_<scenario>[_val].parquet`, summaries `eval_summary[_<tag>][_val].csv`. Eval-split names without a tag are unchanged.
- Changed: experiments/evaluate.py: `--tag` (e.g. ep150, for `--model model_ep150.pt`) and `--split eval|validation`; `tag` column in tagged logs. `--runs` now defaults to all seeds of the split.
- Changed: experiments/run_baselines.py: `--split validation` (priority_rule_seed0_<sc>_val.parquet, results/baseline_summary_val.csv); main() takes argv/cfg/logdir/outdir for tests.
- New: experiments/theta.py: theta_k per scenario = max over `--methods` of the class-k mean D_k (per run, then mean over seeds x runs; plan section 13), from the Parquet logs only. A method is a log prefix (`ngsac_m` = all seeds, `ngsac_m_seed0` = one seed, `static_penalty_b0.1`); strict name match skips snapshot and other-split logs. Saves theta, which method set each target, all D_k and the seeds used.
- New: experiments/select_beta.py: reads the validation logs of `<method>_b<beta>_seed<s>` and NG-SAC-M (`--baseline`, optional `--baseline-tag`), CTFI per scenario from the mean D_k vs a theta file, picks the highest mean CTFI over the 4 scenarios with energy and latency <= 1.10 x NG-SAC-M in every scenario; ties -> smaller beta (ours); missing grid points are listed and left out. Saves results/beta_<method>.json.
- New: tests/test_step2f.py (9 tests): naming; snapshots + tagged and validation evaluation; snapshots off; run_baselines validation; theta on fake logs (per-run mean, max/argmax, seed filter, snapshot and _val files ignored, missing logs stop); beta rule (best feasible chosen over a higher-CTFI beta that breaks latency in one scenario, ties, none feasible, missing baseline).
- Commands: `python -m pytest -q`: 39 passed, 1 skipped (CUDA), 31.9 s. `python -m experiments.theta --methods ngsac_m_seed0 priority_rule --split eval --out results/theta_provisional.json`. Timing only: a 1-run validation evaluation of a scratch copy of ngsac_m_seed0 took 12.6 s for 4 shifts incl. start-up (nothing written to results/).
- Results (results/theta_provisional.json; eval seeds 42-71; NG-SAC-M seed 0 = 300-episode model; provisional, not frozen):
  - Normal: I 0.806 (NG-SAC-M), A 0.957 (priority rule), U 0.947 (priority rule)
  - FluOutbreak: I 0.801 (NG-SAC-M), A 0.851 (priority rule), U 0.850 (priority rule)
  - COVIDWave: I 0.815, A 0.797, U 0.806 (all NG-SAC-M)
  - MassCasualty: I 0.824, A 0.790, U 0.799 (all NG-SAC-M)
  - Seed 0 training time (train_log.csv): median 61.1 s/episode; episodes 0-99 took 1.90 h; all 300 took 5.23 h.
- Problems / questions for Aya:
  - The beta screen is 100 episodes (ours, a time saving); the chosen beta is then trained with 3 seeds x 300 episodes. The screen's seed 0 run can be continued to 300 with `--resume --episodes 300` (resume is tested to give the same log as an uninterrupted run), saving about 1.9 h.
  - Fairness of the energy/latency check: the 100-episode penalty runs are compared with the 300-episode NG-SAC-M by default. NG-SAC-M seed 0 has no ep100 snapshot (trained before this step). Optional: retrain `--seed 0 --episodes 100 --out results/runs/ngsac_m_ep100_seed0` (about 1.9 h) and pass it as `--baseline`. Its logs would still be named ngsac_m_seed0 (the name comes from meta.json), so it would need its own `--logdir`; I did not add that, ask if wanted.
  - For selecting beta I suggest theta from the validation logs (results/theta_provisional_val.json), so evaluation seeds are not used in a choice; results/theta_provisional.json (eval seeds) is the one asked for and is for reporting.
  - Snapshots add about 3.7 MB each (6 per 300-episode run) and are not in .gitignore; add `results/runs/*/model_ep*.pt` if they should stay out of git.
  - results/runs/ngsac_m_seed1/ (300 episodes, evaluated 13:22) is not committed yet.
- Next: Aya runs the beta screen (commands in this session's final message), then `python -m experiments.select_beta --method static_penalty --theta results/theta_provisional_val.json`.

### 2026-11-11: Step 2d prep: run provenance in meta.json
- Changed: experiments/train.py: meta.json now also records `git_commit` (`git rev-parse --short HEAD`, "unknown" if git fails), `l_loc` and `l_off` from the loaded config (i.e. results/latency_calibration.json), `machine` (platform.node()) and `device` (already there). New helpers `git_commit()` and `run_info()`; written with every checkpoint.
- Changed: tests/test_agent.py: `test_meta_has_run_info` (1 tiny episode, checks the 5 fields) and `test_git_commit_unknown_when_git_fails`.
- Commands: `python -m pytest -q` (30 passed, 1 skipped [no CUDA GPU], 96.6 s). Check on this laptop: `run_info(load_config(), "cpu")` gives git_commit 1eb8990, l_loc 1.3554, l_off 0.4073, machine "Aya", device cpu. No training run (a run is using the CPU).
- Problems / questions for Aya: the commit ID only identifies committed code. The working tree has many uncommitted changes (agents/ngsac_m.py, train.py, reward/, ... are not in 1eb8990), so a commit before the Kaggle runs would make the ID meaningful. On Kaggle without a .git folder it will read "unknown".
- Next: Step 2d: full NG-SAC-M runs (3 seeds x 300 episodes, Kaggle), then the static-penalty beta grid.

### 2026-11-11: Step 2e follow-up (2): greedy evaluation of the redone 30-episode NG-SAC-M
- Changed: no code. docs/CHANGELOG.md only.
- Commands (Aya): `python -m experiments.evaluate --run results/runs/ngsac_m_seed0` (15:28, after model.pt at 15:23, so this is the new model). My check: q_k and CTFI computed from the summary means (a quick script, not saved).
- Results (4 scenarios x 30 runs, results/runs/ngsac_m_seed0/eval_summary.csv; MDR / D_I / D_A / D_U / latency / energy / offload % / inversions):
  - Normal 0.731 / 0.717 / 0.777 / 0.819 / 0.580 s / 1.390 / 92.4 / 0.43
  - FluOutbreak 0.745 / 0.728 / 0.760 / 0.785 / 0.573 s / 1.338 / 93.6 / 0.57
  - COVIDWave 0.754 / 0.732 / 0.761 / 0.767 / 0.570 s / 1.360 / 93.1 / 0.87
  - MassCasualty 0.769 / 0.737 / 0.775 / 0.770 / 0.564 s / 1.347 / 93.4 / 0.77
  - Dropped 0 % in every scenario; all failures in Normal are timeouts (26.9 %). Server Jain 0.93; about 5 migrations per shift. Normal run-level on-time share 0.731 +- 0.033.
  - vs [9] Normal (0.62 s / 72.8 % / Urgent 39.7 %): latency 0.580 s and MDR 73.1 % match well; Urgent 81.9 % is far above [9]'s 39.7 %, so [9]'s large Urgent gap does not reproduce in our env.
  - vs priority rule (D_U / D_A): Normal 0.947 / 0.957 (NG-SAC-M 0.819 / 0.777); Flu 0.850 / 0.851 (0.785 / 0.760); COVID 0.749 / 0.751 (0.767 / 0.761); Mass Casualty 0.692 / 0.707 (0.770 / 0.775).
  - Preliminary CTFI (theta from NG-SAC-M and priority rule only; the static penalty is not trained yet; summary means, not from the theta script): NG-SAC-M Normal 0.805 (q = 1 / 0.811 / 0.865), Flu 0.891 (1 / 0.893 / 0.924), COVID 1.000, Mass Casualty 1.000. Priority rule 0.375-0.410 (q_I about 0.42).
- Problems / questions for Aya:
  - The fairness gap is now a gap against the priority rule in Normal and Flu (Alert and Urgent shortfalls of 7-19 points), and there is none in COVID and Mass Casualty. That leaves less room for our method than [9]'s 39.7 % Urgent suggested. 30 episodes and 1 seed only; the 300-episode runs may change this.
  - Our NG-SAC-M is evaluated greedily (argmax); [9] does not say how it evaluates.
- Next: Step 2d: full NG-SAC-M runs (3 seeds x 300 episodes, Kaggle), then the static-penalty beta grid; Step A then fixes theta_k with all three methods.

### 2026-11-11: Step 2e follow-up: redone 30-episode NG-SAC-M check (training read; evaluation must be redone)
- Changed: no code. docs/CHANGELOG.md only.
- Commands (Aya): `python -m experiments.train --seed 0 --episodes 30` (finished 15:23, 1,650 s of episode time, 46-120 s per episode on CPU); `python -m experiments.evaluate --run results/runs/ngsac_m_seed0`.
- Problem: eval_summary.csv and results/logs/ngsac_m_seed0_*.parquet are timestamped 15:04, but model.pt was written at 15:23 (train.py writes model.pt only at the end). So the evaluation ran while training was still going, on the OLD model.pt (trained with l_off 0.640), in the new environment. Its numbers are not valid and are not reported as results.
- Results (training log only, stochastic policy, results/runs/ngsac_m_seed0/train_log.csv; episode 0 is warm-up and left out):
  - Episodes 1-10 / 11-20 / 21-29: MDR 0.715 / 0.724 / 0.720; D_U 0.763 / 0.747 / 0.741; return 351.2 / 350.8 / 350.7; entropy 1.37 / 1.19 / 1.20. No clear learning trend.
  - Episodes 20-29 per scenario (MDR / D_I / D_A / D_U / latency / offload %): Normal 0.693 / 0.689 / 0.703 / 0.725 / 0.614 s / 92.5; Flu 0.748 / 0.740 / 0.747 / 0.784 / 0.574 s / 93.0; COVID 0.722 / 0.729 / 0.711 / 0.736 / 0.577 s / 96.4; Mass Casualty 0.720 / 0.690 / 0.728 / 0.715 / 0.588 s / 94.9.
  - Compared with [9] Normal (0.62 s, MDR 72.8 %): latency and MDR are now close (0.614 s, 69.3 %). The old l_off gave 0.89 s / 0.35.
- Open question: in training, D_U is at or above D_I and D_A in every scenario, so the Urgent gap of [9] (39.7 % Urgent) does not show up yet. To check on the greedy evaluation.
- Next: Aya reruns `python -m experiments.evaluate --run results/runs/ngsac_m_seed0` now that training is finished; then summarize eval_summary.csv against [9] and plan Step 2d.

### 2026-11-11: Step 2d (part 1): Kaggle GPU notebook; --device cuda end to end
- Changed: kaggle/train_kaggle.ipynb (new, 10 cells): settings; GPU check; clone the private repo with the Kaggle secret `GITHUB_TOKEN` (token removed from the remote, never printed); pip install -r requirements.txt; results/runs -> /kaggle/working/runs (symlink); restore ckpt.pt/meta.json/train_log.csv from any attached Input whose meta.json matches the run; pytest tests/test_agent.py on the GPU; ms/update benchmark cuda vs cpu; train with `--device cuda --resume --max-hours 11`; timing summary + <run>.zip.
- Changed: kaggle/README.md (new): same steps by hand, first-run checklist (push code, fine-grained read-only token, phone verification, T4 x2 / P100, secret, commit mode, downloads), how to continue a run (dataset upload or notebook output as input), what to measure.
- Changed: agents/ngsac_m.py: the checkpoint stores only the CUDA RNG of the agent's own GPU (`torch.cuda.get_rng_state(device)`, was `get_rng_state_all()`), and restores it as a CPU tensor. Before, `map_location` moved the saved RNG states onto the GPU, which `set_rng_state` does not accept, so a GPU checkpoint would probably have failed to resume on a GPU (not checked here, no GPU); a T4 x2 checkpoint would also not have resumed on a 1-GPU P100. Old checkpoints still load (CPU ones have no CUDA state; the list format is read too).
- Changed: experiments/train.py: `--max-hours H` stops after the episode that passes H hours, saves ckpt.pt + meta.json, skips model.pt (ours: Kaggle's 12 h limit). `pick_device("cuda")` without a GPU stops with a clear message. Docstring: GPU command.
- Changed: tests/test_agent.py: +3 tests: train 1 episode on cuda, then model.pt loads on cuda and on cpu with the same greedy actions and migration decisions, ckpt.pt loads on cpu (buffer, optimizer, one update) and `--resume` on cpu works (skipped without CUDA); `--device cuda` without a GPU stops clearly (skipped with CUDA); `--max-hours 0` stops after episode 1 with a checkpoint and no model.pt, then `--resume` gives the same train_log.csv as an uninterrupted 3-episode run.
- Commands: `python -m pytest -q`: 28 passed, 1 skipped (the CUDA test; this laptop has torch 2.15.0+cpu), 32 s. Notebook cells checked for syntax; benchmark and summary code run locally on cpu: 39.4 ms/update (10 threads, real network sizes, batch 512).
- Results: none (no GPU run yet). The CUDA test has not run anywhere yet; it runs in notebook cell 6 on Kaggle.
- Seen, not touched: results/runs/ngsac_m_seed0 is being written by the laptop's 30-episode check (10/30 episodes at 14:52; per-scenario mean seconds 44-68). It started before these edits and is unaffected.
- Problems / questions for Aya:
  - Many files the training needs are untracked in git (agents/ngsac_m.py, networks.py, buffer.py, reward/, experiments/train.py, evaluate.py, ...). They must be committed and pushed before Kaggle can clone them (commands in kaggle/README.md). I did not commit (rule 7).
  - The static-penalty full runs need beta_s first (grid {0.05, 0.1, 0.2, 0.5} on validation seeds 100-109), i.e. 4 extra trainings before its 3 seeds. Plan them together with the timing numbers.
  - Whether the GPU helps depends on the env (Python, one step at a time) vs the updates; the first run's benchmark line answers this. If the env dominates, running 2 seeds in parallel in one session may be the better use of the quota.
  - GPU and CPU runs of the same seed give different numbers; keep each run on one device type.
  - The Kaggle run is also named ngsac_m_seed0: unzip it to results/runs/ngsac_m_seed0_gpu so the laptop's 30-episode check is not overwritten, until we decide which one is kept (proposal: the GPU runs are the real ones).
- Next: Aya pushes the code, does the first Kaggle run (ngsac_m, seed 0, EPISODES = 30) following kaggle/README.md, and sends the timing summary + ngsac_m_seed0.zip; then we plan the remaining Step 2d runs.

### 2026-11-11: Step 2e: recalibrate l_off (D2 revised); rerun the baselines
- Why: with l_off = 0.640 (fitted on the priority rule, 20 % offloaded) the 30-episode NG-SAC-M (96 % offloaded) had 0.89 s and MDR 0.35, vs 0.62 s / 72.8 % in [9]. Aya approved changing D2.
- Changed: agents/rules.py: new `NGSACProxy` (calibration only: local with p 0.113, else a uniformly drawn server; own RNG, seed 0) and a `CALIBRATION` dict, kept apart from `BASELINES`. agents/__init__.py exports both.
- Changed: experiments/calibrate_latency.py: l_off is now fitted so the proxy gives 0.62 s (Normal, seeds 1000-1009); the priority rule's latency is printed and saved as a check. The JSON also stores the fitted values, the check and the proxy settings.
- Changed: results/latency_calibration.json: l_loc 1.3554 (unchanged), l_off 0.6402 -> 0.4073.
- Changed: experiments/run_baselines.py: also runs the proxy (method `ngsac_proxy`, logs results/logs/ngsac_proxy_seed0_*.parquet, rows in baseline_summary.csv).
- Changed: results/baseline_summary.csv (rerun). README.md: status line, section 3 tables, D2 text. configs/default.yaml: latency comment. the project notes (now README "Decisions"): D2 line. docs/PROJECT_PLAN.html: section 12.6 and D2 row.
- Changed: tests/test_env.py: 2 new tests (proxy offload share ~88.7 %, uses all servers, reproducible, not in BASELINES; proxy leaves the env's message stream unchanged). No old test depended on the l_off value.
- Commands: `python -m experiments.calibrate_latency` (42 s): l_loc = 1.3554 -> No Offloading 0.834 s; l_off = 0.4073 -> proxy 0.620 s; check: priority rule 0.708 s ([9] 0.768). `python -m experiments.run_baselines` (2 min). `python -m pytest -q`: 26 passed, 22 s.
- Results (Normal, 30 runs, seeds 42-71; results/baseline_summary.csv), ours vs [9]:
  - No Offloading: 0.840 s / MDR 30.4 % / Urgent 31.1 % vs 0.834 s / 31.9 % / 33.8 % (unchanged).
  - Priority rule: 0.715 s / 43.6 % / 94.7 % vs 0.768 s / 42.4 % / 76.5 % (was 0.774 s / 39.2 % / 74.1 %). Offload 20.5 %.
  - NG-SAC-M proxy: 0.623 s / 64.7 % / 64.9 % vs NG-SAC-M 0.62 s / 72.8 % / 39.7 %. Offload 88.6 %, server Jain 0.992.
  - Priority rule, other scenarios (MDR / D_U / latency): Flu 0.539 / 0.850 / 0.644 s; COVID 0.620 / 0.749 / 0.610 s; Mass Casualty 0.664 / 0.692 / 0.604 s. The proxy is flat across scenarios (MDR 0.645-0.653, D_U 0.640-0.649, 0.617-0.623 s), as expected for a class-blind random policy.
- Problems / questions for Aya:
  - The priority rule's Urgent delivery is now 94.7 % in Normal (vs [9]'s 76.5 %): faster offloads help it most. theta_U for Normal will probably come from the priority rule and be high, which makes the Urgent target hard for NG-SAC-M and our method. Worth noting in the analysis; not changed.
  - MDR is still below [9] for the proxy (64.7 % vs 72.8 %) at the same latency, because ~3.6 % of messages are dropped (dead device / connectivity) and part of the latency spread is above tau_max = 0.7 s. Whether the trained NG-SAC-M gets closer is a check for the redo.
  - The proxy runs in "random" handling mode (like the rules, no migration); the trained NG-SAC-M runs in host mode with migration (adds 150-200 ms per migrated step), so its latency may sit a little above 0.62 s.
  - The old results/runs/ngsac_m_seed0 (30 episodes) used l_off 0.640 and is no longer valid.
- Next: Aya runs `python -m experiments.train --seed 0 --episodes 30` then `python -m experiments.evaluate --run results/runs/ngsac_m_seed0`; then review its latency/MDR/D_U vs [9] and start Step 2d.

### 2026-11-11: Step 2c: reward add-on hook; static fairness penalty
- Changed: agents/ngsac_m.py: Adam with `foreach=True` (same math, faster; approved by Aya); `load_state_dict` sets foreach back to True, because checkpoints from before this change saved foreach=None.
- Changed: .gitignore: ignores `results/runs/*/ckpt.pt` (model.pt, train_log.csv, eval_summary.csv and meta.json stay tracked).
- Changed: reward/__init__.py (new): add-on registry `ADDONS` and `make_addon(method, cfg, beta)`; an add-on is a callable `addon(rec, scenario) -> float` (state allowed, for Step C's running q_k).
- Changed: reward/static_penalty.py (new): `StaticPenalty`: -beta_s * w_k if not rec["on_time"] (late or not delivered), else 0 (plan section 13.2, D4).
- Changed: configs/default.yaml: new `static_penalty:` section: weights I 0.25 / A 0.5 / U 1.0, beta 0.1 (placeholder until beta selection), beta_grid [0.05, 0.1, 0.2, 0.5].
- Changed: experiments/train.py: method `static_penalty`; `--beta` (rejected for ngsac_m); the hook adds the add-on to r' after the Eq. 9 shaping, only when an add-on exists; `train_log.csv` gets an `addon` column (episode sum) only for add-on methods; meta.json stores `beta` (null for ngsac_m); `run_name()` gives `static_penalty_b<beta>_seed<s>`.
- Changed: experiments/evaluate.py: `main(argv, cfg)` for tests, `--logdir`; logs are named by run (`static_penalty_b0.1_seed0_<scenario>.parquet`; ngsac_m names unchanged) and get a `beta` column for beta methods.
- Changed: tests/test_reward_addon.py (new, 10 tests): with no add-on the buffer reward equals r + w (Phi - gamma Phi') exactly (records captured from a 1-episode tiny run); static penalty gives -beta_s w_k on late (delivered late and not delivered) messages and 0 on on-time ones, for each class; in training the stored reward = NG-SAC-M shaped reward + penalty exactly; `--beta` rejected for ngsac_m; run names; a 2-episode tiny static_penalty run trains and a 1-run evaluation writes 4 Parquet logs and eval_summary.csv.
- Changed: README.md: status line, new section 3c, code layout.
- Commands: `python -m pytest -q`: 23 passed (13 before + 10 new), 74 s (while the 30-episode run was using the CPU). No training run in this session.
- Results: none (code only). The 30-episode check was at episode 8 when this session checked (results/runs/ngsac_m_seed0/train_log.csv, about 80 s per episode).
- Problems / questions for Aya:
  - beta_s default 0.1 in the config is only a placeholder. The real value is chosen on validation seeds 100-109 (highest CTFI with energy and latency within +10 % of NG-SAC-M). That needs theta_k (Step A) and a selection script (`select_beta.py`, plan section 16), not written yet. Order to decide: run all 4 betas x 3 seeds (12 runs), or select beta on shorter runs first?
  - The add-on's internal state (e.g. Step C's last-200 window) is not saved in checkpoints yet; the static penalty has none. To add in Step C.
- Next: Step 2d: full runs of NG-SAC-M and the static penalty (beta grid), 3 seeds, on the GPU, after the 30-episode check is reviewed.

### 2026-11-11: Step 2b: apply J1-J5; test train/evaluate; time per episode
- Changed: configs/default.yaml: `actor_hidden [256, 256, 128]`, `critic_hidden [256, 256]`, `mig_hidden [64, 32]` replace `hidden`/`layers` (J1, D6 comment fixed); warm-up comment "ours: standard SAC warm-up" (J4).
- Changed: agents/networks.py: `mlp` takes a list of hidden widths; actor 16-256-256-128-6, migration net 16-64-32-2 ([9] Sec. 4.4), critics 17-256-256-6 (ours) (J1).
- Changed: agents/ngsac_m.py: `migrate` samples m ~ M(s) in training ([9] Algorithm 1 line 7) and takes the argmax when `greedy` (J2); the migration loss uses `s_mig` (J3).
- Changed: agents/buffer.py: new field `s_mig` = pre-migration observation (J3).
- Changed: experiments/train.py: stores the pre-migration observation and computes its Eq. 12 label from it (J3); comments for J4 and J5 ("ours: [9] does not say").
- Changed: experiments/evaluate.py: prints all summary columns.
- Changed: tests/test_agent.py: tiny config uses the new size keys; 3 new tests: network sizes from the config, migration sampled in training / argmax when greedy, buffer `s_mig` and its label.
- Changed: README.md: new section 3b "Step 2: NG-SAC-M"; D6 text. docs/PROJECT_PLAN.html: D6 row. (The project notes (now README "Decisions"): D6 was already updated by Aya.)
- Commands: `python -m pytest -q` (13 passed). `python -m experiments.train --seed 0 --episodes 3`: ep 0 Normal MDR 0.354, D_U 0.389, 1 s (warm-up only); ep 1 FluOutbreak MDR 0.446, D_U 0.571, 202 s; ep 2 COVIDWave MDR 0.394, D_U 0.414, 185 s. `python -m experiments.evaluate --run results/runs/ngsac_m_seed0 --runs 2` worked (results/runs/ngsac_m_seed0/eval_summary.csv, results/logs/ngsac_m_seed0_*.parquet); after 3 episodes, MDR 0.369-0.402, D_U 0.387-0.474 (not meaningful yet).
- Timing: an update takes 32 ms in a short benchmark (10 threads; 88 ms with 1 thread) but about 95 ms during the real run (2,000 updates per learning episode); the profile shows backward passes, linear layers and Adam dominate (compute-bound). Estimate: 30 episodes about 1.5 h; 300 episodes about 16 h on this laptop.
- 30-episode learning check (Aya ran `python -m experiments.train --seed 0 --episodes 30`, 13:34-14:05; training-time numbers, stochastic policy, results/runs/ngsac_m_seed0/train_log.csv):
  - Means by scenario: Normal MDR 0.371, D_U 0.403, offload 89.0 %, migrations 8.0, 55 s; FluOutbreak 0.395 / 0.423 / 91.0 % / 6.9 / 62 s; COVIDWave 0.374 / 0.401 / 91.4 % / 3.0 / 65 s; MassCasualty 0.392 / 0.380 / 91.2 % / 1.6 / 67 s.
  - Last 4 episodes (26-29): COVIDWave MDR 0.332, D_U 0.315; MassCasualty 0.388 / 0.330; Normal 0.402 / 0.407; FluOutbreak 0.394 / 0.360; offload 83.8-95.6 %; migrations 0, 1, 21, 9.
  - First 8 vs last 8 episodes: MDR flat or slightly lower in every scenario (e.g. Normal 0.374 -> 0.368, COVIDWave 0.385 -> 0.359), D_U lower (Normal 0.480 -> 0.370, MassCasualty 0.426 -> 0.336); energy slightly lower (FluOutbreak 1.504 -> 1.382 mJ), latency slightly higher (0.84-0.89 -> 0.86-0.93 s). Entropy fell 1.54 -> 1.25 (max ln 6 = 1.79); q_mean rose 4.9 -> 78.4 and is levelling off; critic loss 12.2 -> 14.7.
  - Against results/baseline_summary.csv: MDR is above No Offloading (0.304) in every scenario, near the priority rule in Normal (0.392) and above it in MassCasualty (0.346); D_U (0.38-0.42) is well below the priority rule (Normal 0.741, Flu 0.541, COVID 0.411) except in MassCasualty (0.346).
  - Reading: no clear learning trend in delivery after 30 episodes (15,000 of 150,000 steps); the policy is getting more deterministic and slightly cheaper in energy. A greedy 30-run evaluation is needed before drawing conclusions.
  - Timing: learning episodes 47-99 s, mean 64.2 s (the other session's tests were running at the same time early on); episodes 16-29 took 47-56 s. 300 episodes on this laptop: about 4-5.5 h. (This run started before Step 2c's Adam foreach change was saved, so it does not show that speed-up.)
- Greedy evaluation of the 30-episode model (Aya ran `python -m experiments.evaluate --run results/runs/ngsac_m_seed0`; 4 scenarios x 30 runs, 15,000 messages each; results/runs/ngsac_m_seed0/eval_summary.csv, results/logs/ngsac_m_seed0_<scenario>.parquet):
  - Normal MDR 0.347, D_I 0.335, D_A 0.403, D_U 0.379, latency 0.891 s, energy 1.208 mJ, offload 96.6 %, inversions 0.80, server Jain 0.964, migrations 4.8; FluOutbreak 0.354 / 0.342 / 0.375 / 0.363 / 0.864 s / 1.196 mJ / 96.7 % / 0.73; COVIDWave 0.367 / 0.355 / 0.376 / 0.366 / 0.860 s / 1.212 mJ / 96.3 % / 0.87; MassCasualty 0.368 / 0.364 / 0.380 / 0.353 / 0.865 s / 1.228 mJ / 96.1 % / 1.10. Dropped 0 % everywhere; every miss is a timeout.
  - Against the priority rule (results/baseline_summary.csv): lower MDR in Normal (0.347 vs 0.392), Flu (0.354 vs 0.408) and COVID (0.367 vs 0.381), higher in MassCasualty (0.368 vs 0.346); D_U much lower in Normal (0.379 vs 0.741) and Flu (0.363 vs 0.541), lower in COVID (0.366 vs 0.411), about equal in MassCasualty (0.353 vs 0.346); energy lower (1.21 vs 2.89 mJ in Normal); latency higher (0.89 vs 0.77 s in Normal); no drops (priority rule 3-25 %). Above No Offloading in MDR (0.304) and D_U (0.30-0.31) everywhere.
  - Per class and action (all scenarios pooled): the policy is nearly class-blind: local share Informative 3.2 %, Alert 2.8 %, Urgent 5.6 %. On-time share by action: local 0.685 (latency 0.603 s, 5.0 mJ), servers 1-5 0.517, 0.393, 0.330, 0.272, 0.168; server 5 still gets 14 % of messages. The low on-time share is associated with [9] Eq. 10 (env/hospital_env.py `_reward`, e_ref 5, l_ref 2): the energy term is 0 for local processing (5 mJ) and about 0.31 for offloading (about 1 mJ), while the latency term differs little (0.3 (1 - L/2) = 0.21 local vs 0.14-0.18 servers). So an offload earns about 0.25-0.3 more per message whether or not it is on time, and the reward has no on-time term; this is the reward as specified in [9], not a code bug. It is only a 30-episode model.
- Bug found and fixed (after the run): experiments/train.py wrote the CSV header from episode 0, which has no updates (warm-up), so the 5 loss columns were missing from the header and every later row had 17 fields under a 12-field header. Loss columns are now always written (NaN in warm-up-only episodes); new test `test_train_log_columns_with_warmup_only_first_episode`. The existing results/runs/ngsac_m_seed0/train_log.csv was rewritten with the full header (data unchanged; the original is in the session scratchpad). `python -m pytest -q`: 24 passed.
- Problems / questions for Aya: `results/runs/` is not in .gitignore (ckpt.pt about 4 MB now; it holds the replay buffer and will be about 30 MB after 300 episodes). Adam with `foreach=True` could cut about 20 % of update time (Adam took 5.5 s of 24.6 s in the profile); not changed.
- Next: Step 2c: static fairness penalty (reward add-on hook).

### 2026-11-11: Step 2a: review NG-SAC-M against [9]; agent tests
- Changed: agents/networks.py: hidden layer order is now Linear -> ReLU -> LayerNorm ([9] Sec. 5.2, "ReLU activation followed by layer normalization"); the draft had LayerNorm before ReLU.
- Changed: agents/ngsac_m.py: checkpoints also save and restore the torch (and CUDA) RNG state, so a resumed run continues the same action-sampling stream.
- Changed: experiments/train.py: `main(argv, cfg)` can be called from tests. `--resume` restores the warm-up RNG from meta.json (`train_rng`) instead of re-seeding it, and drops train_log.csv rows for episodes after the last checkpoint (before, those rows were duplicated after a resume).
- Changed: tests/test_agent.py (new): one update gives finite losses and changes the actor; save -> load gives identical greedy actions and migration decisions; `migrate` returns a bool; 1 episode + `--resume` to 2 gives the same train_log.csv as 2 episodes in one go (tiny config: T=20, warm-up 8, batch 8, hidden 32).
- Commands: `python -m pytest -q` (before: 6 passed; after: 10 passed, 7.1 s). A Phi check over one random-policy shift (seed 5): Phi mean 8.89, max 12.48; shaping term w(Phi - gamma Phi') mean 0.021, std 0.201; base reward std 0.145 (Normal) / 0.160 (MassCasualty).
- Review results, matches with [9]: Eq. 8 target y = r + gamma E_pi[min Q_tgt(s', a', Phi') - alpha log pi]; twin critics with Phi as the 17th input; Eq. 9 shaping with Psi = -Phi, w 0.3, gamma 0.99; Eq. 12 label (battery < 30 % or connectivity < 50 %, read from obs[0] and obs[2]); UTD 4, batch 512, buffer 2e5, lr 3e-4, tau 0.005 (critic targets only), alpha 0.2 fixed, lambda 0.15, clipping 1.0 / 0.5, warm-up 512 before the first update, 300 x 500 steps. evaluate.py's migration count lines up with `summarize` (both group in the same sorted order).
- Problems / questions for Aya (judgment calls, NOT changed):
  - J1: Network sizes. [9] Sec. 4.4 gives the Actor as 16-256-256-128-6 (3 hidden layers) and the Migration net as 16-64-32-2. D6 uses 2 x 256 for all three nets, and the config comment says "[9] gives 256 units, not the layer count", which is not accurate. The critic size is not given in [9]. Options: keep D6 (fix the comment) or follow Sec. 4.4 for the actor and migration net.
  - J2: Migration decision. Algorithm 1 line 7 samples m_t ~ M(s_t); the draft always uses argmax. Sampling an untrained net would migrate on about half of the early steps (each adds 150-200 ms and 0.3 mJ).
  - J3: Migration-net training states. The buffer stores the observation after `pre_step` (the post-migration host), but M decides on the pre-migration observation. Because the env already migrates weak hosts (connectivity < 50 %, battery < 20 %), label-1 states are rare in the buffer. Option: store the pre-migration observation for M.
  - J4: Warm-up. The first 512 steps use uniform random actions and no migration; Algorithm 1 samples pi and M from step 0. Effect is small (512 of 150,000 steps).
  - J5: End of shift. done = 1 at t = T stops bootstrapping; [9] does not say. Small effect with gamma 0.99.
  - Noted, kept: Algorithm 1 line 13 may omit gamma in the shaping, while Eq. 9 has it (the code follows Eq. 9). Training episode seeds are 1,000,000 + 10,000 x seed + ep (ours, so they never overlap eval 42-71 or validation 100-109); [9] uses 0..E-1. phi_scale 0.05 (ours). The Eq. 8 lambda E[Phi^2] term is constant (already noted).
- Next: Step 2b: test train/evaluate end to end, run a 30-episode learning check and measure time per episode (after Aya answers J1-J5).

### 2026-11-11: Step 2 draft (written before this log)
- Changed: agents/networks.py, agents/buffer.py, agents/ngsac_m.py (new); experiments/train.py, experiments/evaluate.py (new); experiments/runner.py (calls `env.pre_step(policy.migrate(obs))` in host mode); configs/default.yaml (`ngsac:` section, [9] Table 5); requirements.txt (torch).
- Commands: `python -m experiments.train --seed 0 --episodes 3` (worked, about 40 s per episode on a 2-core CPU).
- Results: none yet. evaluate.py is untested.
- Problems / questions: [9] Eq. 8's lambda E[Phi^2] term is constant (no gradient); it's kept as written and logged.
- Next: Step 2a: review the draft against [9] Eqs. 7-12, Algorithm 1 and Table 5; add tests/test_agent.py.

### 2026-11-09: Step 1: environment and baselines
- Changed: env/, agents/rules.py, fairness/metrics.py, experiments/ (calibrate_scenarios, calibrate_latency, run_baselines, runner), tests/test_env.py, configs/default.yaml, README.md.
- Commands: `python -m experiments.calibrate_scenarios`; `python -m experiments.calibrate_latency`; `python -m experiments.run_baselines`.
- Results (Normal, 30 runs): No Offloading 0.840 s, MDR 30.4 %, Urgent 31.1 % ([9]: 0.834 s, 31.9 %, 33.8 %). Priority rule 0.774 s, MDR 39.2 %, Urgent 74.1 % ([9]: 0.768 s, 42.4 %, 76.5 %). In `results/baseline_summary.csv`.
- Problems / questions: D7-D9 were added (README section 5); they still need Nakhoul's agreement.
- Next: Step 2 (NG-SAC-M).
