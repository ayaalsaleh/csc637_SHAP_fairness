# SGDS: SHAP-Guided Deadline Shield (proposed final method)

**Status (Nov 18):** code done and tested; settings chosen on validation (rho_min 0.5, budget 1.10); final test2 runs pending.
This folder is self-contained: it reads existing files and writes only to `shap_shield/results/`.
No code outside it is changed (env/, fairness/, theta files, calibration, seeds and decisions D1-D19 are
untouched); the only edit outside is a docs/PROGRESS.md entry.
Recorded as decision D20 (CLAUDE.md, README section 5).

## 1. Idea in one paragraph
SGDS keeps NG-SAC-M ([9]) exactly as trained and adds a decision-time layer in front of its offloading action.
For every message, the layer predicts the latency and energy of all 6 actions, and it overrides NG-SAC-M only
when that is needed to meet the class targets and stays within hard energy and latency budgets.
SHAP is what tells the layer *which* servers each urgency class depends on: Step B's explanation of NG-SAC-M's
actor ranks the server-load features by how strongly they separate late from on-time messages of each class.
SGDS turns those SHAP weights into (a) server reservations that protect a struggling class and (b) a price that
routes other messages away from the servers the struggling classes need.
It is the shielded-RL pattern (Alshiekh et al., AAAI 2018; safety layer, Dalal et al., 2018), and the
constraints come from the explanation of the policy itself.

**Why not another reward term:** every reward-shaping variant in this repo (static penalty, ours, ours_ctrl,
V1-V3, ours_act, ours_act_lag, ours_act_q) moves along one Urgent-vs-energy line set by the penalty size. A late
Urgent message is late mostly because *earlier* messages filled the fast servers within the 10-step load window,
which is a credit-assignment problem the critic does not solve. A decision-time layer sees the current load
and acts on it directly.

## 2. Method (per message of class k; NG-SAC-M proposes a0)
1. **Completion-time model** (`model.py`). It is fitted by least squares on NG-SAC-M's validation logs (seeds 0-2,
   validation seeds 100-109). It uses regressors in the form of [9] Eq. 5 (complexity x (1 + 0.2 n_j), plus a
   saturation term) and predicts latency L(s, a) and energy E(s, a) of all 6 actions from the 16 observed features
   only, with no simulator access. ok(a) = L(s, a) + 0.02 s + margin(a) < tau_max (0.7 s).
2. **SHAP reservation.** rho_kj = Step B mean |Delta| of `load_s<j>` for class k (late vs on time, NG-SAC-M actor,
   `results/sev/shap_selection.json`), divided by the class's largest server value. If a higher class k' is below
   target (q_k' < 1) while k is better served (q_k > q_k'), then server j is closed to k when
   rho_k'j >= rho_min **and** (n_j + 1) / cap_j > xbar_k'j. Here xbar_k'j is the load at which NG-SAC-M's class-k'
   messages to j were on time (`shap_selection_act.json`, D15).
3. **SHAP-priced choice.** Among servers that are on time, not reserved and within budget, SGDS takes the lowest
   SHAP cost c_j = sum_k' (1 - q_k') rho_k'j, then the lowest energy. a0 is kept when it is one of the cheapest.
   If no server is on time, it falls back to local processing, for Alert/Urgent below target only (energy).
   Otherwise it takes the non-reserved server with the lowest predicted latency.
4. **Hard budgets.** An override is allowed only if the shift's running mean energy and running mean latency
   (delivered messages), including this message's prediction, stay <= budget x E_ref and <= budget x L_ref.
   E_ref and L_ref are NG-SAC-M's validation means per scenario (`refs.json`; E_ref = D16's E_ref). So the
   energy and latency criteria are enforced by construction, not hoped for.

q_k = min(on-time share of the last 200 class-k messages of this shift / theta_k, 1), with the noinv targets
(D17). A window with fewer than 10 messages counts as below target. This is the same window rule as
`agents/q_obs.py` (D18). NG-SAC-M keeps its learned migration decision and is the default action.

## 3. Settings: what is fixed and what is chosen
- **Fixed in advance, not tuned:** window 200, noinv targets (D17), margin 0.02 s, min_count 10, the local-rescue
  rule (Alert/Urgent below target), and the SHAP weights, xbar and E_ref from existing files.
- **Chosen on validation only** (`select_settings.py`): rho_min in {0.3, 0.5, 0.7} and budget in {1.05, 1.08, 1.10}.
  The rule is the plan's beta rule (section 13). A point is kept only if, in every scenario, energy and latency
  are within +10 % of NG-SAC-M and the device/patient guardrails are no more than 5 % below NG-SAC-M. Among the
  kept points, it takes the highest mean CTFI (noinv). Ties go to the weaker intervention.
  The result is in `results/chosen.json`.
  **Chosen (Nov 18): rho_min 0.5, budget 1.10.** All 9 points were feasible. On validation the chosen point gives
  CTFI 0.979, D_U 0.807, worst-scenario energy x1.076 and latency x1.050 (`results/select_grid.csv`).
  rho_min 0.5 marks server 1 as critical for every class, and servers 2 and 3 also for Alert.
- **No test2 information is used anywhere:** the model, refs, SHAP weights, xbar and settings all come from
  validation logs.

## 4. Final evaluation protocol (test2 split, seeds 200-229, 30 runs x 4 scenarios)
- **Main:** SGDS-final over NG-SAC-M seeds 0-4. Seeds 3 and 4 were not used to fit the model, the refs or the SHAP
  weights, so they show that the shield transfers to policies it was not built from.
- **Compared with (fair: every method with ALL its trained seeds, Nov 18):** NG-SAC-M seeds 0-4 (the paired
  base), static_penalty_b0.2 seeds 0-4, ours_act_b0.2 seeds 0-4 (the training-time correction, D15),
  v1_act_b0.2 and v2_act_b0.2 (available seeds: 0-1 and 0), the priority rule, and the ours_act_q_con screen
  points (b0.2 / b0.5, eta 0.1, seeds 0-1, 100 episodes; variant only, stats family "v", never in the main
  tests; neither passed the energy rule on validation). `run.py --compare` with no value evaluates this list;
  a prefix loads `<prefix>_seed<s>` for every s in `--compare-seeds` (default 0-4) that has model.pt, under
  one method label, and the summaries print `n_seeds` per method.
- **Ablations (V1-V3 style, same base, same shifts):**

  | Variant | What it is |
  | --- | --- |
  | rescue | no SHAP at all |
  | minimal | reservation only, minimal intervention |
  | uniform | rho = 1 everywhere (all servers equal) |
  | random | SHAP values randomly permuted over servers |
  | speed | rho = 1/lambda_j (physics instead of SHAP) |

- **Base-policy check:** the shield over the training-free priority rule, and over ours_act b0.2. This shows how
  much the RL base contributes.
- **Robustness:** the shield with Gaussian noise added to its latency predictions (sd 0.05 s and 0.10 s).
- **Statistics (`stats.py`, D5):** Welch on seed means (primary) and paired Wilcoxon on runs (same base, same
  shifts) as the secondary check. Holm-Bonferroni within each family x metric. CLAUDE.md criteria are checked
  per scenario.

## 5. Validation evidence so far (validation split, 10 runs x 4 scenarios, NG-SAC-M seeds 0-2; not test results)
Defaults rho_min 0.5, budget 1.08. Source: `results/summary_validation_r10_{abl,basepri,baseact}.csv`.

| method | D_I | D_A | D_U | CTFI noinv | energy x (max scen.) | latency x (max scen.) |
| --- | --- | --- | --- | --- | --- | --- |
| NG-SAC-M | 0.824 | 0.647 | 0.494 | 0.575 | 1.000 | 1.000 |
| **SGDS-final** | 0.847 | 0.818 | **0.800** | **0.970** | 1.010 (1.068) | 0.997 (1.050) |
| random SHAP | 0.804 | 0.789 | 0.777 | 0.941 | 1.053 (1.074) | 1.015 (1.062) |
| speed (no SHAP) | 0.783 | 0.777 | 0.765 | 0.923 | 1.067 (1.081) | 1.049 (1.079) |
| minimal | 0.784 | 0.770 | 0.761 | 0.922 | 1.042 (1.092) | 0.972 (1.024) |
| rescue (no SHAP) | 0.945 | 0.803 | 0.681 | 0.819 | 1.053 (1.097) | 0.925 (0.930) |
| uniform | 0.836 | 0.708 | 0.650 | 0.779 | 1.099 (1.108) | 0.959 (0.972) |
| SGDS over priority rule | 0.781 | 0.785 | 0.712 | 0.819 | (vs rule in host mode) | |
| ours_act b0.2 (seeds 1-2) | 0.850 | 0.705 | 0.573 | 0.680 | | |
| SGDS over ours_act b0.2 | 0.849 | 0.818 | 0.801 | 0.972 | | |

On the same shifts, SGDS-final is higher than every ablation on D_U and CTFI (paired Wilcoxon, p < 0.001), and
it uses less energy than all of them. Device and patient guardrails stay >= 0.999 x NG-SAC-M.
Diagnostic (`results/sev/bounds`): the best energy-capped (+10 %) MILP solutions found on fixed test2 shifts
reach D_U 0.74-0.91 (60 s limit, not all proven optimal), so SGDS is in the range the energy limit allows. MassCasualty is the hardest scenario: validation
CTFI there is 0.94.

## 6. How to run (from the project root, CPU only, no training)
See the ordered run list in the session notes. Each command prints a summary and writes CSVs to `shap_shield/results/`.

    python -m pytest -q shap_shield                          # 6 sanity tests, seconds
    python -m shap_shield.run --refit --split validation --runs 10 --variants off final rescue minimal uniform random speed --tag abl
    python -m shap_shield.select_settings                    # writes results/chosen.json
    # about 1 s per shift on a laptop CPU: final ~75 min, compare ~40 min, act ~20 min, base ~4 min, noise ~20 min each
    python -m shap_shield.run --split test2 --runs 30 --seeds 0 1 2 3 4 --variants off final rescue minimal uniform random speed --tag final
    python -m shap_shield.run --split test2 --runs 30 --seeds 0 1 2 3 4 --variants off --compare --tag compare
    python -m shap_shield.run --split test2 --runs 30 --seeds 0 1 2 3 4 --base ours_act_b0.2 --variants off final --tag act
    python -m shap_shield.run --split test2 --runs 30 --base priority --variants off final --tag base
    python -m shap_shield.run --split test2 --runs 30 --seeds 0 1 2 3 4 --variants off final --noise 0.05 --tag noise05
    python -m shap_shield.run --split test2 --runs 30 --seeds 0 1 2 3 4 --variants off final --noise 0.1 --tag noise10
    python -m shap_shield.stats --tags test2_r30_final test2_r30_compare test2_r30_act test2_r30_base test2_r30_noise05 test2_r30_noise10

## 7. Files
- `model.py`: the completion-time model fit, `refs` (E_ref, L_ref), `true_latency` and `check` (out-of-sample
  accuracy on all 6 actions using the env's own formulas).
- `shield.py`: SGDSPolicy, the variants, and PriorityBase.
- `run.py`: evaluation; writes per_run, seed_level, summary(_by_scenario), shield_stats, config and model_check
  files `*_<split>_r<runs>_<tag>.*`.
- `select_settings.py`: the validation grid and `chosen.json`.
- `stats.py`: tests and criteria; writes `final_summary.csv`, `final_tests.csv` and `final_criteria.csv`.
- `test_sgds.py`: the sanity tests. `results/old_prototype/`: outputs of the first prototype (superseded).
