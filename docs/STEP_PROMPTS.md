# Prompts for Claude Code, one new chat per step

Each chat starts by reading CLAUDE.md and docs/PROGRESS.md, so each prompt only names the step.
Paste one prompt per new chat. Paste the next one only after the previous step is finished and checked.

---

## Step 2a: review NG-SAC-M and add agent tests

Read CLAUDE.md and docs/PROGRESS.md, then do Step 2a only.

1. Check the setup: `.venv` is active, `import torch` works, and `python -m pytest -q` passes.
2. Review agents/ngsac_m.py, agents/networks.py, agents/buffer.py and experiments/train.py against [9] Eqs. 7-12, Algorithm 1 and Table 5 (docs/NG-SAC-M_benchmark.pdf). List every mismatch. Fix only clear bugs; for judgment calls, explain them and ask me.
3. Add tests/test_agent.py: one update step runs and its losses are finite; save -> load gives identical greedy actions; the migration net returns a bool; --resume continues from the right episode (use 2 episodes and a tiny warm-up so it's fast).
4. Run `python -m pytest -q`.

Stop there and finish with the "End of every session" steps in CLAUDE.md.

---

## Step 2b: test training/evaluation and check that NG-SAC-M learns

Read CLAUDE.md and docs/PROGRESS.md, then do Step 2b only.

0. First apply Aya's answers to the Step 2a judgment calls. Then run `python -m pytest -q` and update the tests if needed:
   - J1: use [9] Sec. 4.4 sizes: actor 16-256-256-128-6, migration net 16-64-32-2; critics stay 2 x 256 (not given in [9]; ours). Make the sizes configurable in configs/default.yaml (`ngsac:` section) and fix the D6 comment there.
   - J2: during training, sample the migration decision m ~ M(s) (Algorithm 1 line 7); at evaluation (greedy), use argmax.
   - J3: train the migration net on the PRE-migration observation (the one M decides on), with its label computed from that observation. Store it as a separate buffer field.
   - J4: keep the 512-step warm-up; add a comment "ours: standard SAC warm-up".
   - J5: keep done = 1 at the end of the shift; add a comment "ours: [9] does not say".

1. Run `python -m experiments.train --seed 0 --episodes 3`, then `python -m experiments.evaluate --run results/runs/ngsac_m_seed0 --runs 2`. Fix anything that breaks.
2. Time one episode on this laptop, then tell me how long 30 episodes will take.
3. Give me the command for the 30-episode run (`python -m experiments.train --seed 0 --episodes 30`); I'll run it in my own terminal and tell you when it's done. Then read results/runs/ngsac_m_seed0/train_log.csv and show MDR, D_U, offload %, migrations and seconds per episode, as means grouped by scenario plus the last 4 episodes. Say whether it is learning compared with the first episodes and with the baselines in results/baseline_summary.csv.
4. Estimate how long a full 300-episode run takes on this laptop.
5. Add a "Step 2: NG-SAC-M" section to README.md: how to train, resume and evaluate, the outputs, and the measured time per episode.

Stop there and finish with the "End of every session" steps in CLAUDE.md.

---

## Step 2c: static fairness penalty + reward add-on hook

Read CLAUDE.md and docs/PROGRESS.md, then do Step 2c only. (A 30-episode training run may be using the CPU; only write code and run the tests, no training.)

0. Two small changes Aya approved: Adam with `foreach=True` in agents/ngsac_m.py (same math, faster); and in .gitignore, ignore `results/runs/*/ckpt.pt` but keep model.pt, train_log.csv, eval_summary.csv and meta.json.
1. Add a reward add-on hook to experiments/train.py: an optional term added to the shaped reward r' at the step the message is handled, given the step record (class, on_time, delivered, state features) and the scenario. Default: no add-on, so NG-SAC-M training is unchanged. Our SHAP term (Step C) and ablations V1-V3 will reuse this hook later, so keep it general.
2. Implement the static fairness penalty as one add-on (plan section 13.2, D4): F_static = -beta_s * w_k for every late message (delivered late or not delivered), with fixed w = (Informative 0.25, Alert 0.5, Urgent 1.0). beta_s is a config value and a `--beta` flag; the grid is {0.05, 0.1, 0.2, 0.5}. Register the method name `static_penalty` in train.py and evaluate.py, saving runs to results/runs/static_penalty_b<beta>_seed<s>/.
3. Tests: with no add-on, the reward equals the NG-SAC-M shaped reward exactly; the static penalty gives -beta_s * w_k on late messages and 0 on on-time ones; a 2-episode tiny-config run of static_penalty trains and evaluates.
4. Run `python -m pytest -q`.

Stop there and finish with the "End of every session" steps in CLAUDE.md.

---

## Step 2d: run training on a GPU (Kaggle)

Read CLAUDE.md and docs/PROGRESS.md, then do Step 2d only. The code is on GitHub (private repo): <PASTE REPO URL>.

1. Write `kaggle/train_kaggle.ipynb` (and the same steps as `kaggle/README.md`): clone the repo (with a GitHub token stored as a Kaggle secret), `pip install -r requirements.txt`, check that the GPU is visible (`torch.cuda.is_available()`), and run `python -m experiments.train --method <m> --seed <s> --device cuda --resume`, with results/runs/ written to /kaggle/working so checkpoints survive. Explain how to download the outputs, and how to continue a run in a new session (Kaggle sessions stop after 12 h) by uploading the last ckpt.pt and meta.json.
2. Make sure `--device cuda` works end to end in the code (model, buffer sampling, saving and loading on a CPU machine afterwards with map_location). Add a test that a model saved on one device loads on CPU (skip it if CUDA isn't available locally).
3. Give me a step-by-step checklist for my first Kaggle run: account, phone verification for GPU, add the GitHub token as a secret, choose GPU T4 x2 or P100, upload/run the notebook, and what to download at the end.
4. Tell me what to measure on the first Kaggle run (seconds per episode) so we can plan the remaining runs.

Stop there and finish with the "End of every session" steps in CLAUDE.md.

---

## Step 2e: recalibrate l_off (D2 revised) and redo the baselines

Read CLAUDE.md and docs/PROGRESS.md, then do Step 2e only. Aya approved changing D2 (rule 1 allows this step to touch experiments/calibrate_latency.py and results/latency_calibration.json).

Why: with l_off = 0.64 (fitted on the priority rule, which offloads 20 %), heavy offloading congests the servers, so the 30-episode NG-SAC-M (96 % offloaded) has 0.89 s and MDR 0.35, vs 0.62 s and 72.8 % in [9]. The analysis chat checked: a fastest-option rule reaches 0.616 s and MDR 0.67 in our env, and a NG-SAC-M-like spread gives 0.63 s at l_off = 0.42. [9]'s reward (Eq. 10) favours offloading regardless of timeouts, so NG-SAC-M will stay near full offloading; our env must make that fast, as in [9]. Our Milestone 2 paper already says we fit to 0.834 s No Offloading and 0.62 s NG-SAC-M.

1. Change experiments/calibrate_latency.py:
   - l_loc: unchanged (No Offloading -> 0.834 s, [9] Table 6).
   - l_off: fit so that a training-free NG-SAC-M proxy has a mean latency of 0.62 s in the Normal scenario. Proxy: 11.3 % local / 88.7 % offloaded ([9] Table 6 offload share), offloaded messages to a server drawn uniformly (ours: matches the near-even server spread of our 30-episode NG-SAC-M, server Jain 0.96). Same calibration seeds 1000-1009. Put the proxy in agents/rules.py as `NGSACProxy` with a docstring explaining it is calibration-only.
   - Keep the priority rule's latency as a reported check, not a target.
2. Run it and show l_loc, l_off, and the proxy and priority-rule latencies.
3. Rerun `python -m experiments.run_baselines` and show the Normal rows next to [9] (No Offloading 0.834 s / 31.9 % / 33.8 % Urgent; priority rule 0.768 s / 42.4 % / 76.5 %; NG-SAC-M 0.62 s / 72.8 % / 39.7 %, using the proxy as a stand-in).
4. Update README (section 3 table, D2 text), configs comment, CLAUDE.md D2 line ("l_off fitted so a heavy-offloading NG-SAC-M proxy gives [9]'s 0.62 s; the priority rule's 0.768 s is a check"), and tests if any depend on the old value. Run `python -m pytest -q`.
5. The old 30-episode run is no longer valid. Give me the command to redo it (`python -m experiments.train --seed 0 --episodes 30`, then `python -m experiments.evaluate --run results/runs/ngsac_m_seed0`) and stop. I'll run both and come back.

Finish with the "End of every session" steps in CLAUDE.md.

---

## Step 2f: model snapshots + beta selection for the static penalty

Read CLAUDE.md and docs/PROGRESS.md, then do Step 2f only. No long training in this session (a run may be using the CPU); give me the commands.

Context from the analysis chat (NG-SAC-M seed 0, 300 episodes, results/runs/ngsac_m_seed0): greedy MDR about 0.80 in every scenario (0.73 after 30 episodes), D_I = D_A = D_U (class-blind), 98 % offloaded, 5.2 h on the laptop. The fairness gap against the priority rule exists only in Normal (q_A 0.84, q_U 0.85, CTFI about 0.83) and Flu (about 0.93).

1. Snapshots: in experiments/train.py, also save `model_ep<N>.pt` (weights only, no buffer) every 50 episodes (`--snapshot-every`, default 50). Then `experiments/evaluate.py --model model_ep150.pt --tag ep150` must save to a separate summary file (eval_summary_ep150.csv) and log names, so we can see when training levels off.
2. Provisional targets: write experiments/theta.py. It computes theta_k per scenario as the max class-k D_k over the methods given (from the Parquet logs only), with `--methods`, `--split eval|validation` and `--out`. Provisional file for now: results/theta_provisional.json from ngsac_m_seed0 + priority_rule on the evaluation seeds. The final frozen results/theta.json comes later (Step 3a) from NG-SAC-M (3 seeds) + static penalty (chosen beta, 3 seeds) + priority rule.
3. Validation: let evaluate.py take `--split validation` (seeds 100-109) and write logs and summaries with a `_val` suffix. The priority rule needs validation logs too (extend run_baselines with `--split`).
4. Beta selection script experiments/select_beta.py (plan section 13): for a method (static_penalty now, ours later), read the validation summaries of its beta runs and of NG-SAC-M, compute CTFI per scenario against a theta file, and pick the beta with the highest mean CTFI whose energy and latency are within +10 % of NG-SAC-M (per scenario, on validation). Print a table and save results/beta_<method>.json. Add tests with small fake logs.
5. Give me the exact commands for the beta-selection runs: static_penalty with beta in {0.05, 0.1, 0.2, 0.5}, seed 0, `--episodes 100`, each followed by a validation evaluation. Estimate the time from seed 0's 61 s/episode median. Note that the 100-episode beta screen is ours (a time saving), and that the chosen beta is then trained with 3 seeds x 300 episodes.

Run `python -m pytest -q`, then finish with the "End of every session" steps in CLAUDE.md.

---

## Step 2g: severity-dependent complexity, calibrated to [9]'s Urgent shortfall (new main setting)

Read CLAUDE.md and docs/PROGRESS.md, then do Step 2g only. No long training (give me the commands). Aya and Nakhoul approved this change; rule 1 allows this step to touch env/ and the calibration code, but do NOT modify or delete any existing results: they become the sensitivity check ("base" setting).

Why: in our env, NG-SAC-M (3 seeds) is class-blind (D_I = D_A = D_U, about 0.80), while [9] reports MDR 72.8 % but Urgent MDR 39.7 % (Table 13), and Urgent 38.6-40.4 % in all scenarios (Table 15). [9] does not say why. We calibrate our env to this published result, as we did for latency (D2), by making processing load grow with severity. [9] reports ONLY overall MDR and Urgent MDR; Alert/Informative are not reported, so they are outputs of our model, never fit targets.

1. Severity factor (new decision D10): message complexity c = U(0.5, 1.5) x (1 + a x HSS), with `patients.severity_a` in the config. a = 0 must reproduce the current env exactly (same results for the same seeds). Fix the `msg_complexity` observation scaling so it stays in [0, 1] for a > 0 (divide by the maximum, 1.5 x (1 + a)); for a = 0 the old scaling must still give identical observations.
2. Two settings side by side: add `--config` to every script (calibration, run_baselines, train, evaluate, theta, select_beta) and a `setting` name in the config (`base` = current, a = 0; `sev` = new). Outputs of the sev setting go to a separate tree (e.g. results/sev/: calibration JSONs, logs/, runs/, summaries), so nothing in the base results is overwritten. Create configs/sev.yaml (same as default.yaml except severity_a and setting: sev).
3. Joint calibration (experiments/calibrate_severity.py), Normal scenario, calibration seeds 1000-1009, fitting three numbers to three [9] targets:
   - l_loc: No Offloading mean latency = 0.834 s ([9] Table 6)
   - l_off: NG-SAC-M proxy (11.3 % local, uniform servers) mean latency = 0.62 s ([9] Table 6)
   - a: proxy Urgent on-time rate = 39.7 % ([9] Table 13)
   (alternate root-finding until all three hold to about 0.005). Save results/sev/latency_calibration.json with a, l_loc, l_off and the targets.
   Report as checks, not targets: proxy overall MDR vs 72.8 %; proxy Urgent in Flu/COVID/Mass Casualty vs 38.6-40.4 % ([9] Table 15); priority rule latency / MDR / Urgent vs 0.768 s / 42.4 % / 76.5 %; No Offloading MDR / Urgent vs 31.9 % / 33.8 %; proxy Alert and Informative (ours, not in [9]). If the three targets can't all be met, say which and why, and stop.
4. Run the baselines in the sev setting (test and validation splits) and show the Normal rows next to [9].
5. Tests: a = 0 gives identical observations and messages to the current env; with a > 0 observations stay in [0, 1]; complexity follows the formula; sev outputs never touch the base paths. Run `python -m pytest -q`.
6. Update CLAUDE.md (new D10 line; note that results/sev/ is the main setting from now on and results/ (base) is the sensitivity check), README (settings, D10, calibration table), configs comments, docs/PROGRESS.md.
7. Give me the commands for the 30-episode NG-SAC-M check in the sev setting (train + evaluate) and stop. Also say how to run the same in .venv-gpu with --device cuda.

Finish with the "End of every session" steps in CLAUDE.md.
