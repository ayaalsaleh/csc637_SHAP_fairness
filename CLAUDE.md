# CLAUDE.md: project context for every Claude Code session

Read this whole file before doing anything. Then read `docs/PROGRESS.md` to see where we stopped.
Each session works on ONE step. At the end, follow "End of every session" at the bottom.

## 1. The project

- **Course:** CSC637 Pervasive Computing and Wireless Networking, LAU (instructor Dr. Nadine Abbas).
- **Team:** Aya Al Saleh (owner of this machine) and Nakhoul Nehra.
- **Due Nov 29, 2026:** final paper (IEEE, 6 pages), poster, presentation, this code folder with a README, and a references folder.
- **Working title:** "A SHAP-Guided Fairness Correction for Energy- and QoE-Aware Task Offloading in Healthcare IoT".
- **Roles:** Claude Code (you) writes and runs the code and produces results. Aya takes the results to a separate Claude chat for analysis and paper writing. Your job is code and real numbers, not the paper text.

## 2. The benchmark: NG-SAC-M ([9])

Bouchemal et al., "NG-SAC-M: Nash-guided SAC with migration for IoT healthcare", *Computer Networks* 287 (2026). The PDF is `docs/NG-SAC-M_benchmark.pdf`, cited as [9] everywhere in the code.

- A discrete soft actor-critic agent on a staff device offloads patient vital-sign messages: action 0 = process locally, 1-5 = one of 5 edge servers.
- Twin critics take the Nash potential Phi as a 17th input. The reward is shaped with Psi = -Phi. A migration network moves the agent to a better device.
- **Its gap, which is our motivation:** in the 8-hour shift ([9] Table 13), MDR is 72.8 % overall but only 39.7 % for Urgent messages, while a simple priority rule reaches 76.5 % Urgent. NG-SAC-M measures fairness only as Jain's index over server loads (about 0.42) and has no explainability.
- We re-implement NG-SAC-M in OUR OWN simulation environment (built from [9]'s reported setup) and compare every method there. We never compare our numbers with [9]'s tables except as a trend check.

## 3. Our research question and method

**Question:** can a SHAP-guided correction (a training-time reward adjustment, or a decision-time shield over the frozen policy) help NG-SAC-M meet each urgency class's on-time delivery target more fairly than NG-SAC-M, a static fairness penalty and a priority rule, without unacceptable losses in energy, latency, overall delivery, or fairness across devices and patients?

**Definitions (use these words exactly):**
- **Fairness:** each urgency class (Informative, Alert, Urgent; always capitalized) reaches its own on-time delivery target. It is NOT fairness over servers or devices.
- **D_k:** share of class-k messages delivered within tau_max = 0.7 s.
- **theta_k:** target for class k = the best class-k mean D_k among {NG-SAC-M (mean over its 3 seeds), priority rule}, per scenario (D11). The static penalty never sets targets. Frozen from the validation logs before our method is trained (`results/sev/theta.json`).
- **q_k** = min(D_k / theta_k, 1). The **shortfall** of class k = 1 - q_k.
- **CTFI** = Jain(q_I, q_A, q_U) x min_k q_k. It equals 1 only when every class meets its target.
- **Priority inversions:** count of D_U < D_A and D_A < D_I (0-2).
- **Correction:** two forms. (a) Training-time reward correction (ours_act, D15): retraining NG-SAC-M with ONE added reward term that penalizes late messages of classes below target; its reward, Nash critic and migration stay unchanged. (b) Decision-time SHAP-guided shield (SGDS, D20): NG-SAC-M stays frozen, and a layer in front of its action overrides it only when SHAP-identified servers must be protected for a class below target, within hard energy and latency budgets.

**Pipeline:**
- **Step A:** train NG-SAC-M (pi_0), the static penalty and the priority rule. Compute theta_k (D11), CTFI, inversions and guardrails. Save `results/sev/theta.json` (validation, frozen) and `theta_eval.json` (reporting).
- **Step B:** SHAP on pi_0's actor (GradientExplainer: DeepExplainer has no rule for our LayerNorm layers, Step 3a) (the column of the chosen action), with 256 background states stratified by class. For each class, compare up to 1,000 late vs 1,000 on-time messages: Delta_kf = mean phi(late) - mean phi(on-time). F*_k = top 3 features by |Delta| in at least 2 of 3 seeds. omega = normalized |Delta|, x-bar = mean value over on-time messages. Then kappa (D12). Save `results/sev/shap_selection.json`, `results/sev/shap/`, plots in `results/sev/figures/` (`experiments/shap_select.py`).
- **Step C:** F_SHAP = -beta kappa (1 - q_k) * sum over f in F*_k of omega_kf |x_if - x-bar_kf|, for late messages only. During training, q_k = min(share / theta_k, 1), share = on-time share of the last 200 class-k messages (one window per scenario and class; `reward/shap_reward.py`, methods ours, v1, v2, v3). beta is chosen from {0.05, 0.1, 0.2, 0.5} on validation seeds 100-109: the highest CTFI with energy and latency within +10 % of NG-SAC-M. Retrain from scratch with 3 seeds.
- **Ablations (same beta grid):** V1 = constant feature factor (adaptive penalty alone), V2 = one random feature, V3 = all 16 features equally weighted, V4 = ours.
- **Static penalty:** -beta_s * w_k for every late message, with fixed w = (I 0.25, A 0.5, U 1.0). Same beta grid and rule.

**Success criteria (fixed before running):** Urgent delivery and CTFI significantly higher than NG-SAC-M; energy and latency within 10 %; device and patient guardrails (Jain of on-time delivery across device types and across the 50 patients) no more than 5 % below NG-SAC-M.

**Statistics:** 3 training seeds (0, 1, 2) x 30 evaluation runs (seeds 42-71) per scenario; mean +- std. Welch t-tests with Holm-Bonferroni on seed means, plus run-level tests as a secondary check. Validation seeds are 100-109.

**Scenarios:** Normal, FluOutbreak, COVIDWave, MassCasualty ([9] Table 4). Training cycles through them episode by episode.

## 4. The code

```
configs/default.yaml   every setting, with its source ([9] or "plan"); base setting (a = 0)
configs/sev.yaml       main setting: same + severity_a, severity_scope offload (D10, Step 2h), sgds: section (D20); outputs in results/sev/
configs/sev_both.yaml  the Step 2g sev setting (severity_scope both), kept as a check; outputs in results/sev_both/
env/                   HospitalEnv (Gymnasium): patients, devices, servers, reward ([9] Eqs. 2-6, 10-11, 14)
agents/rules.py        No Offloading, priority rule (training-free); EarliestFinish (diagnostic, bounds.py)
agents/ngsac_m.py      NG-SAC-M (+ networks.py, buffer.py); agents/q_obs.py = D18 shortfall inputs
agents/sgds.py         D20 SGDS (main method): SGDSPolicy shield wrapper over a frozen base policy, variants; agents/sgds_model.py = completion-time model
fairness/metrics.py    D_k, q_k, CTFI, inversions, MDR, server-load Jain
experiments/           calibrate_scenarios, calibrate_latency (base), calibrate_severity (sev), compare_scope (2h), run_baselines, train, evaluate, theta, select_beta, shap_select (Step B), act_select (D15), analyze (Step 4; --split test2), bounds (diagnostic), sgds_run (D20; --compare: all seeds), sgds_select, sgds_stats, outage (D21), runner;
                       figures: plot_main_figures (main/), plot_supplementary_figures (supplementary/), plot_alternative_style
                       + shap_plots (alternative_style/), make_tables (supplementary/tables/), figtrace_run (fig7 trace)
shap_shield/           compatibility aliases of the SGDS modules (old commands still work); docs/SGDS.md = full SGDS description
reward/               static_penalty.py (D4), shap_reward.py (F_SHAP = ours, ablations v1-v3; D12), act_reward.py (D15, D16)
tests/                 pytest sanity checks
results/               base setting: scenario_mix.json (shared), latency_calibration.json (frozen), *.csv summaries,
                       logs/ (Parquet, one row per message, not committed), runs/<method>_seed<s>/
results/sev/           main setting: same layout (latency_calibration.json with severity_a + scope, logs/, runs/, summaries),
                       theta.json (frozen, D11), theta_eval.json, theta_parity.json (D14), theta_noinv.json (D17),
                       shap_selection.json, shap/, figures/ (main/, supplementary/, alternative_style/, diagnostics/; README.md), beta_<method>.json, analysis(_test2)/, bounds/ (diagnostic), sgds/ (D20 outputs), outage/ (D21)
results/sev_both/      Step 2g sev setting (scope both), sensitivity check; results/scope_comparison.json = Step 2h rule
docs/                  PROJECT_PLAN.html (full spec), NG-SAC-M_benchmark.pdf, PROGRESS.md
```

- **Environment:** Windows, PowerShell, VS Code, folder `C:\csc637_SHAP_fairness`, virtual environment `.venv`. Use `python -m pip` and `python -m <module>`. All commands run from the project root.
- **Settings (Step 2g, 2h):** `results/sev/` (configs/sev.yaml, D10, severity_scope offload) is the MAIN setting; `results/sev_both/` (scope both, the Step 2g sev) and `results/` (base, configs/default.yaml, a = 0) are sensitivity checks. Pass `--config configs/sev.yaml` to every script for main results; never mix logs of the two settings.
- **Every metric, theta, SHAP result and plot is computed from the Parquet logs only**, so every number in the paper can be regenerated.

**Decisions** (details in README section 5 and in the plan, section 17):

| # | Decision |
| --- | --- |
| D1 | Complexity scales latency |
| D2 | l_off fitted so a heavy-offloading NG-SAC-M proxy gives [9]'s 0.62 s; the priority rule's 0.768 s is a check |
| D3 | Scenarios cycle during training |
| D4 | Static penalty uses fixed weights |
| D5 | Seed-mean tests + run-level tests |
| D6 | Network sizes as in [9] Sec. 4.4: actor 256-256-128, migration net 64-32; critics 2 x 256 (not given in [9]; ours) |
| D7 | Connectivity decay as in [9] Eq. 14 (0.05) |
| D8 | Urgent/Alert shares matched; Normal-patient share raised only as needed |
| D9 | A dead device loses only local tasks |
| D10 | Complexity grows with severity, for offloaded processing only (Step 2h, `severity_scope: offload`): c = U(0.5, 1.5) x (1 + a x HSS) on servers, base U(0.5, 1.5) locally; a, l_loc, l_off fitted jointly so the NG-SAC-M proxy's Urgent on-time = 39.7 % ([9] Table 13): a = 0.911, l_loc = 1.355 s, l_off = 0.339 s. Scope chosen over "both" (Step 2g, a = 0.881) by the smaller MARE vs [9]'s 7 Normal numbers (4.8 % vs 12.7 %) |
| D11 | Targets (Step 3a, Aya + Nakhoul, Nov 13): theta_k per scenario = max class-k mean D_k (mean over a method's seeds) over {NG-SAC-M (3 seeds), priority rule} only; the static penalty is a competitor and never sets targets. Frozen from the VALIDATION logs: `results/sev/theta.json` (provenance inside); `theta_eval.json` from eval logs for reporting only (`experiments.theta --freeze`) |
| D12 | Equal penalty strength (Step 3a, Aya + Nakhoul, Nov 13): our term is scaled by kappa = mean static penalty (beta = 1, w_k) per late message / mean unscaled F_SHAP per late message, both over the same messages: pi_0's late messages (validation logs, 3 seeds) in (scenario, class) pairs where our term is active, q_k < 1 under the frozen theta (revised Nov 13; pairs with q_k = 1 left out), Step B selection, fixed once before training and saved in `shap_selection.json`. Same for V1-V3 (each its own kappa). Same beta grid and selection rule for static penalty and ours |
| D13 | Variant ours_ctrl (Aya, Nov 14, revision after the Nov 14 validation screen): ours with F*_k chosen only among load_s1-load_s5 (features outside the agent's choice can't steer it); same selection rules, constant-in-class exclusion and D12 kappa; reuses results/sev/shap/phi_seed<s>.parquet (no new SHAP run); `shap_select --candidates ctrl` -> `results/sev/shap_selection_ctrl.json`; runs `ours_ctrl_b<beta>_seed<s>`. ours unchanged |
| D14 | Parity targets (Aya, Nov 16): parity targets added as a sensitivity analysis; frozen targets remain primary. theta_k^parity = NG-SAC-M overall MDR per scenario (validation split, mean of the 3 seed means), the same for all three classes; `results/sev/theta_parity.json` (`experiments.theta --parity`). `experiments.analyze` reports q_k, CTFI, CTFI tests and criteria under both sets (`theta` = frozen / parity); kappa, beta and the primary results use only the frozen D11 theta |
| D15 | Action-aware correction ours_act (Aya, Nov 16; revision after the Step 4 results; final comparison on the test2 split; g revised Nov 16 before training): r_extra = -beta kappa w_k (1 - q_k)(1 + gamma_k g) for late messages; w_k = D4 weights; q_k vs the parity targets (theta_parity.json), window 200 per scenario and class; g = max(0, (load_j - xbar_jk) / sd_jk) for a message sent to server j (any of 5), xbar_jk, sd_jk over pi_0's on-time class-k validation messages sent to server j; local: g = 0; gamma_k = sum mean abs(Delta) over load_s1-s5 / max over all 16 features (shap_selection.json). Ablations v1_act (factor 1) and v2_act (gamma_k abs(z) of one random non-server feature, seed 0); each its own kappa (D12 rule, active = below parity). 3-sigma outlier cap: g = min(3, max(0, z)) (ours_act, ours_act_lag), min(3, abs(z)) (v2_act). v2_act draw kept (fixed seed); note: v2_act's Urgent feature (msg_complexity) is linked to lateness but not actionable. `experiments.act_select` -> `results/sev/shap_selection_act.json`. New eval split test2 = seeds 200-229 |
| D16 | ours_act_lag (Aya, Nov 16; revision after the Step 4 results; final comparison on the test2 split): ours_act with beta_s per scenario, after each episode beta_s <- clip(beta_s + eta (theta_U - D_U_window) - eta max(0, E_ep / E_ref - 1.10), 0, 2); theta_U parity, E_ref = NG-SAC-M validation mean energy per scenario, start 0.2, `--eta`; beta_s logged in train_log.csv; runs `ours_act_lag_eta<eta>_seed<s>`. Note: revision selects on parity targets; frozen targets still reported (select_beta default for the 4 revision methods; static penalty with --theta theta_parity.json -> beta_static_penalty_parity.json) |
| D17 | No-inversion targets (Aya, Nov 16): primary CTFI for the test2 comparison. theta_k^noinv = NG-SAC-M's Informative D_I per scenario (validation, 3-seed mean), the same for all three classes ("no class served worse than the benchmark's best-served class"); `experiments.theta --noinv` -> `results/sev/theta_noinv.json` (never overwrites theta.json or theta_parity.json); `experiments.analyze --split test2 --methods ...` reports CTFI under noinv (primary), frozen and parity (sensitivity) |
| D18 | ours_act_q (Aya, Nov 16): agent observes class shortfall; reason: lets it prioritise Urgent only when it is behind. ours_act + 3 observation inputs q_I, q_A, q_U (q_k vs the parity targets, window 200, reward's rule); actor, critics, migration net 16 -> 19 inputs for this method only (all others stay 16); same kappa as ours_act, which is its ablation. Observation window starts empty each shift in training and evaluation (confirmed by Aya, Nov 16; reward window unchanged); `agents/q_obs.py` |
| D19 | ours_act_q_con (Aya, Nov 17): fairness-aware agent with a direct energy constraint; motivated by the bounds (within-budget optimal routing reaches 74-91 % Urgent by spending energy on Urgent, saving it on other classes). ours_act_q (19 inputs, same term, class weights, parity switch, same kappa) at a fixed beta + class-weighted energy cost (reason: gap diagnostic; revised Nov 17 before any D19 run) r_extra_E = -lambda_s c_k e_msg / E_ref_s on every message, c_k = 1.25 - w_k (Informative 1.0, Alert 0.75, Urgent 0.25; D4 w_k) (E_ref_s as D16); after each episode (total energy, unweighted) lambda_s <- clip(lambda_s + eta (E_ep_s / E_ref_s - 1.10), 0, 5), start 0; lambda_s in train_log.csv; runs `ours_act_q_con_b<beta>_eta<eta>_seed<s>`; select_beta --betas + --etas (beta x eta grid); `reward/act_reward.ConActReward` |
| D20 | SGDS, SHAP-Guided Deadline Shield (Nakhoul, Nov 18; merged from sgds-shield): model-based decision-time layer over frozen NG-SAC-M; selected on validation with the noinv CTFI and the +10% energy/latency rule; tuning grid and design iterations disclosed; NG-SAC-M's own action is never budget-blocked; local actions replaced when a server is predicted on time. Completion-time model fitted on NG-SAC-M validation logs; SHAP reservation + SHAP-priced server choice (Step B load_s1-s5 Delta); q_k vs noinv targets (D17), window 200; grid rho_min {0.3, 0.5, 0.7} x budget {1.05, 1.08, 1.10} on validation -> rho_min 0.5, budget 1.10 (`results/sev/sgds/chosen.json`; configs/sev.yaml `sgds:`; option `sgds.hard_budget`, default false = this rule). test2: SGDS over NG-SAC-M seeds 0-4; competitors with all trained seeds (NG-SAC-M 0-4, static_penalty_b0.2 0-4, ours_act_b0.2 0-4, v1_act/v2_act b0.2 available seeds, ours_act_q_con screen = variant only); `experiments.sgds_run`, `experiments.sgds_stats`; outputs in results/sev/sgds/ (moved from shap_shield/ on Nov 18, equivalence-tested) |
| D21 | ServerOutage (Aya, Nov 18; pre-registered): unseen stress test: server 1 down for steps 167-333 of the shift; tasks sent to it while down are undelivered; its observed load ratio is 1.0 while down; class mixes of Normal and MassCasualty; evaluated on test2 seeds 200-229 with trained models and validation-chosen settings, no retraining or retuning. Opt-in env option (configs/sev.yaml `outage:`; scenarios `Normal+Outage`, `MassCasualty+Outage` only; all other scenarios byte-identical); SGDS model not refitted; `experiments.outage`; outputs in results/sev/outage/ |

## 5. Rules

1. **Never change** `env/`, `fairness/`, the calibration JSON files, the decisions above, or seeds **without asking Aya first**. If you think something is wrong, explain why and wait.
2. **Never make up or estimate results.** Report only numbers you actually ran, with the command that produced them.
3. Every new function or setting gets a short docstring or comment saying where it comes from: a [9] equation or table, "plan section X", or "ours" with a one-line reason.
4. Keep runs reproducible: fixed seeds, a config file, outputs under `results/`. Long runs save checkpoints and can `--resume`.
5. Before any run longer than about 10 minutes, tell Aya the expected time and ask. Full training runs (300 episodes) go to the uni GPU machine, Kaggle or Colab, not the laptop, unless Aya says otherwise.
   To save credits, don't run anything longer than about 5 minutes yourself: give Aya the exact command to run in her own terminal, and when she says it's done, read the output files (train_log.csv, eval_summary.csv) and summarize them in a few lines. Don't print whole CSVs or logs; show per-scenario means or the last rows.
6. Run `python -m pytest -q` after any code change. Add tests for new code.
7. Don't commit or push unless asked. Don't install packages beyond requirements.txt without asking.
8. Wording in comments and outputs: "associated with" (not "causes"), "the reviewed studies" (not "no study"), class names capitalized.
9. Keep it simple: no new frameworks, no refactors outside the step you are on.

## 6. End of every session (always)

1. Append an entry to `docs/PROGRESS.md`, newest first, using its template: date, step, what changed (files), commands run, results (real numbers + file paths), problems/open questions, next step.
2. Update the "Status" line at the top of README.md if a step finished.
3. Give Aya a short final message with:
   - **For the tracker:** the files changed (one line each) and the step status.
   - **For analysis:** the exact result files to send to the analysis chat (e.g. `results/runs/ngsac_m_seed0/train_log.csv`, `eval_summary.csv`, `results/baseline_summary.csv`).
   - The next step, as a one-line prompt for the next session.
