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
