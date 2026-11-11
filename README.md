# SHAP-Guided Fairness Correction for Healthcare IoT Offloading

Code for the CSC637 project (Aya Al Saleh, Nakhoul Nehra; instructor Dr. Nadine Abbas, LAU).
We build our own simulation of the hospital network of NG-SAC-M [9]
(Bouchemal et al., *Computer Networks* 287, 2026), implement NG-SAC-M in it,
and compare it with baselines and our SHAP-guided fairness correction.

**Status (Nov 11, 2026): Step 2e done.** ℓ_off is recalibrated on a heavy-offloading
NG-SAC-M proxy (D2 revised) and the baselines are rerun (section 3). NG-SAC-M is reviewed
against [9] and tested; the static fairness penalty is a reward add-on (section 3c).
The old 30-episode NG-SAC-M check used the old ℓ_off and must be redone.
Next: redo the 30-episode check, then Step 2d (full runs on the GPU).

---

## 1. Setup (once per computer)

You need **Python 3.10 or newer** and **VS Code** (with the Python extension).

1. Unzip the folder somewhere simple, e.g. `Documents/csc637_fairness`.
2. Open VS Code → **File → Open Folder…** → choose `csc637_fairness`.
3. Open a terminal inside VS Code: **Terminal → New Terminal**.
4. Create a virtual environment (a private Python for this project):

   | Windows (PowerShell) | macOS / Linux |
   |---|---|
   | `python -m venv .venv` | `python3 -m venv .venv` |
   | `.venv\Scripts\Activate.ps1` | `source .venv/bin/activate` |

   Your prompt now starts with `(.venv)`. Do this "activate" line every time
   you open a new terminal. On Windows, if PowerShell refuses to run the
   script, run once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
5. Install the packages:
   ```
   pip install -r requirements.txt
   ```
6. In VS Code, press `Ctrl+Shift+P` → **Python: Select Interpreter** → pick the
   one inside `.venv`.

## 2. Run (in this order)

All commands are run from the project folder, with `(.venv)` active.

| # | Command | What it does | Time |
|---|---|---|---|
| 1 | `python -m pytest -q` | 6 sanity checks; must say `6 passed` | seconds |
| 2 | `python -m experiments.calibrate_scenarios` | Patient-condition mix per scenario → `results/scenario_mix.json` | ~1 s |
| 3 | `python -m experiments.calibrate_latency` | Fits ℓ_loc, ℓ_off → `results/latency_calibration.json` | ~15 s |
| 4 | `python -m experiments.run_baselines` | No Offloading + priority rule, 4 scenarios × 30 runs → logs + summary | ~30 s |

Steps 2 and 3 are already done and their JSON files are included, so you can
go straight to step 4. Re-run 2 and 3 only if you change `configs/default.yaml`
(then re-run 4 as well). Quick check with fewer runs: `python -m experiments.run_baselines --runs 5`.

**Outputs** (all in `results/`):
- `scenario_mix.json`, `latency_calibration.json`: frozen calibration (commit these).
- `logs/<method>_seed0_<scenario>.parquet`: one row per message (not committed; regenerated).
- `baseline_summary.csv`: mean metrics per method and scenario.

To read a log in Python:
```python
import pandas as pd
df = pd.read_parquet("results/logs/priority_rule_seed0_Normal.parquet")
df.groupby("class")["on_time"].mean()      # D_k per class
```

## 3. Current results (30 runs per scenario)

Latency calibration revised in Step 2e (D2, Nov 11): ℓ_loc = 1.355 s (No Offloading → 0.834 s),
ℓ_off = 0.407 s (NG-SAC-M proxy → 0.620 s). Before, ℓ_off = 0.640 s (fitted on the priority rule).

| Method | Scenario | MDR | Urgent MDR | D_I | D_A | D_U | Latency (s) | Offload % |
|---|---|---|---|---|---|---|---|---|
| No Offloading | Normal | 0.304 | 0.311 | 0.302 | 0.315 | 0.311 | 0.840 | 0 |
| Priority rule | Normal | 0.436 | 0.947 | 0.302 | 0.957 | 0.947 | 0.715 | 20.5 |
| Priority rule | Flu Outbreak | 0.539 | 0.850 | 0.305 | 0.851 | 0.850 | 0.644 | 43.0 |
| Priority rule | COVID Wave | 0.620 | 0.749 | 0.314 | 0.751 | 0.749 | 0.610 | 70.1 |
| Priority rule | Mass Casualty | 0.664 | 0.692 | 0.327 | 0.707 | 0.692 | 0.604 | 90.3 |
| NG-SAC-M proxy* | Normal | 0.647 | 0.649 | 0.645 | 0.655 | 0.649 | 0.623 | 88.6 |

\* Calibration only (`agents.rules.NGSACProxy`): 11.3 % local, 88.7 % to a uniformly drawn
server, class-blind. Not a baseline; it stands in for NG-SAC-M only in this check.

**Check against NG-SAC-M (Normal, 8-hour shift, [9] Tables 6 and 13):**

| | Ours | [9] |
|---|---|---|
| No Offloading latency / MDR / Urgent MDR | 0.840 s / 30.4 % / 31.1 % | 0.834 s / 31.9 % / 33.8 % |
| Priority rule latency / MDR / Urgent MDR | 0.715 s / 43.6 % / 94.7 % | 0.768 s / 42.4 % / 76.5 % |
| Priority rule offload share | 20.5 % | 21.3 % |
| NG-SAC-M (proxy) latency / MDR / Urgent MDR | 0.623 s / 64.7 % / 64.9 % | 0.62 s / 72.8 % / 39.7 % |

No Offloading and the proxy hit their fit targets (0.834 s and 0.62 s on calibration seeds
1000-1009; 0.840 s and 0.623 s on evaluation seeds 42-71). The priority rule is now a check:
its latency (0.715 s) is close to [9]'s, but its Urgent MDR (94.7 %) is well above [9]'s 76.5 %,
because offloads are faster now. The proxy is class-blind, so its Urgent MDR says nothing about
the trained NG-SAC-M's Urgent gap. The priority rule's Urgent MDR falls in heavier scenarios
as the servers fill up.

## 3b. Step 2: NG-SAC-M

NG-SAC-M ([9] Sec. 4, Algorithm 1) is in `agents/ngsac_m.py` (+ `networks.py`, `buffer.py`);
all hyperparameters are in the `ngsac:` section of `configs/default.yaml` ([9] Table 5).

```powershell
python -m experiments.train --seed 0 --episodes 30     # short learning check
python -m experiments.train --seed 0                   # full run, 300 episodes (GPU machine)
python -m experiments.train --seed 0 --resume          # continue a stopped run from ckpt.pt
python -m experiments.evaluate --run results/runs/ngsac_m_seed0            # 4 scenarios x 30 runs
python -m experiments.evaluate --run results/runs/ngsac_m_seed0 --runs 2   # quick check
```

Options: `--device auto|cpu|cuda`, `--ckpt-every 10` (episodes between checkpoints),
`--out <folder>`. Without `--resume`, an existing `train_log.csv` in the run folder is deleted.

**Outputs** in `results/runs/ngsac_m_seed<s>/`:
- `train_log.csv`: one row per episode (scenario, return, MDR, D_I/D_A/D_U, latency, energy,
  offload %, migrations, mean losses, seconds).
- `ckpt.pt`: latest checkpoint with the replay buffer (for `--resume`); `model.pt`: final weights.
- `meta.json`: method, seed, episodes done, total steps, RNG state.
- `eval_summary.csv`: per-scenario means from `evaluate`; the per-message logs go to
  `results/logs/ngsac_m_seed<s>_<scenario>.parquet`.

**Training details:** the scenario cycles Normal → FluOutbreak → COVIDWave → MassCasualty every
episode (D3). The first 512 steps use random actions and no migration (warm-up). During training
the migration decision is sampled from M(s); at evaluation it is the argmax. The migration net
is trained on the pre-migration observation.

**Time per episode (Aya's laptop, CPU, 12 cores, torch 10 threads, Nov 11):** episode 0 is
all warm-up (0.1 s). In the 30-episode run (`python -m experiments.train --seed 0 --episodes 30`,
31 min in total), learning episodes (2,000 gradient updates each) took 47-99 s, mean 64 s;
episodes 16-29, with nothing else running, took 47-56 s. An earlier 3-episode test under heavier
load took 185-202 s per episode. Estimate for 300 episodes on this laptop: about 4-5.5 h.
Full runs still go to a GPU machine (section 6) unless Aya decides otherwise.

## 3c. Static fairness penalty (reward add-ons)

`experiments/train.py` has a reward add-on hook: an optional term added to NG-SAC-M's shaped
reward r' at the step the message is handled. An add-on is a callable `addon(rec, scenario)`
that receives the env's step record (class, on_time, delivered, latency, `s_<feature>` state
features, ...). Add-ons live in `reward/` and are registered in `reward.ADDONS`. `ngsac_m` has
none, so its reward is unchanged. Step C (F_SHAP) and the ablations V1-V3 will use the same hook.

The static penalty (`reward/static_penalty.py`, plan section 13.2, D4) is
F_static = -beta_s * w_k for every late message (delivered late or not delivered), with fixed
w = (Informative 0.25, Alert 0.5, Urgent 1.0). beta_s comes from `static_penalty.beta` in the
config or from `--beta`. The grid is {0.05, 0.1, 0.2, 0.5}.

```powershell
python -m experiments.train --method static_penalty --beta 0.1 --seed 0
python -m experiments.evaluate --run results/runs/static_penalty_b0.1_seed0
```

Runs go to `results/runs/static_penalty_b<beta>_seed<s>/`, and logs go to
`results/logs/static_penalty_b<beta>_seed<s>_<scenario>.parquet` (with a `beta` column).
`train_log.csv` gets an extra `addon` column (the episode's sum of penalty terms, included in
`return`). `ckpt.pt` is git-ignored; `model.pt`, `train_log.csv`, `eval_summary.csv` and
`meta.json` are kept.

## 4. Code layout

```
configs/default.yaml        every setting, with its source ([9] or "plan")
env/
  config.py                 loads the YAML + calibration files
  patients.py               vitals (Table 3), HSS and classes (Eqs. 2-3)
  devices.py                batteries, storage, connectivity, migration utility (Eq. 4, Eq. 14)
  servers.py                10-step load window, latency, energy, Nash potential (Eqs. 5-6)
  hospital_env.py           the Gymnasium environment (16-feature state, actions 0..5, reward Eqs. 10-11)
agents/rules.py             No Offloading, priority rule
agents/ngsac_m.py           NG-SAC-M (+ networks.py, buffer.py)
reward/                     reward add-ons: static_penalty.py (later F_SHAP, V1-V3)
fairness/metrics.py         D_k, q_k, CTFI, inversions, MDR, server-load Jain
experiments/
  calibrate_scenarios.py    step 2
  calibrate_latency.py      step 3
  run_baselines.py          step 4
  runner.py                 runs a policy for full shifts and collects logs
tests/                      sanity checks (env, agent, reward add-ons)
results/                    outputs
```

**Two handling modes** in `HospitalEnv(mode=...)`:
- `"random"`: each message goes to a random staff device (methods without migration).
- `"host"`: one agent on one host device, with migration (NG-SAC-M). Call
  `env.pre_step(migrate=...)` before `env.step(action)`; the migration network decides there.

Each log row also stores `reward`, `phi` and `phi_next` (the Nash potential before and after
the step), which NG-SAC-M's critic and shaping term need.

## 5. Decisions

Agreed in the plan (section 17): D1 complexity scales latency; D2 ℓ_off fitted so a heavy-offloading
NG-SAC-M proxy (88.7 % offloaded, uniform servers) gives [9]'s 0.62 s, with the priority rule's
0.768 s as a check (revised in Step 2e; was: fit on the priority rule); D3 cycle scenarios across training episodes; D4 static penalty with fixed
weights; D5 run-level tests as a secondary check; D6 network sizes: actor 16-256-256-128-6
and migration net 16-64-32-2 as in [9] Sec. 4.4, critics 17-256-256-6 (ours; [9] does not
give them). Changed Nov 11 after the Step 2a review (was 2 × 256 for all three).

**New**
- **D7 — connectivity decay** (`devices.conn_decay_weight`). [9] Eq. 14 blends with weight
  0.05·δ, so connectivity never falls below ~76 % and the "connectivity < 50 %" failure never
  happens. We keep the literal 0.05 for now. Setting 1.0 gives a full linear decay to C_min.
- **D8 — Normal-patient share.** With [9]'s HSS, 60 % Normal patients cannot give 80 %
  Informative messages. We match the Urgent/Alert shares of Table 4 exactly and raise the Normal
  share only as needed (Normal 84 %, Flu 50 %, COVID 18 %, Mass Casualty 6 %).
- **D9 — offloaded messages on a dead device** (`devices.dead_device_drops_offloaded`).
  `false` (default): only local processing needs a live device. This reproduces [9] Table 13
  (priority rule 39.2 % / 74.1 % Urgent vs 42.4 % / 76.5 %). With `true` it drops to about
  35 % / 52 %.
- **Undelivered messages' reward** (our choice): only the battery term remains, so a drop earns nothing.

## 6. Where to run

- **Now (environment, baselines, short tests):** your laptop, in VS Code.
- **Full training (NG-SAC-M, our method, ablations):** GPU machine, Kaggle or Colab.
  The same code runs there: `git clone`, `pip install -r requirements.txt`, run the command.
