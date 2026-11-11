# SHAP-Guided Fairness Correction for Healthcare IoT Offloading

Code for the CSC637 project (Aya Al Saleh, Nakhoul Nehra; instructor Dr. Nadine Abbas, LAU).
We build our own simulation of the hospital network of NG-SAC-M [9]
(Bouchemal et al., *Computer Networks* 287, 2026), implement NG-SAC-M in it,
and compare it with baselines and our SHAP-guided fairness correction.

**Status (Nov 9, 2026): Step 1 done.** The environment, the two training-free
baselines, the fairness metrics, and the calibration all work and are tested.
Next: NG-SAC-M, then Steps A-C.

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

| Method | Scenario | MDR | Urgent MDR | D_I | D_A | D_U | Latency (s) | Offload % |
|---|---|---|---|---|---|---|---|---|
| No Offloading | Normal | 0.304 | 0.311 | 0.302 | 0.315 | 0.311 | 0.840 | 0 |
| Priority rule | Normal | 0.392 | 0.741 | 0.302 | 0.742 | 0.741 | 0.774 | 20.5 |
| Priority rule | Flu Outbreak | 0.408 | 0.541 | 0.305 | 0.549 | 0.541 | 0.785 | 43.0 |
| Priority rule | COVID Wave | 0.381 | 0.411 | 0.314 | 0.408 | 0.411 | 0.852 | 70.1 |
| Priority rule | Mass Casualty | 0.346 | 0.346 | 0.327 | 0.351 | 0.346 | 0.917 | 90.3 |

**Check against NG-SAC-M (Normal, 8-hour shift, [9] Tables 6 and 13):**

| | Ours | [9] |
|---|---|---|
| No Offloading latency / MDR / Urgent MDR | 0.840 s / 30.4 % / 31.1 % | 0.834 s / 31.9 % / 33.8 % |
| Priority rule latency / MDR / Urgent MDR | 0.774 s / 39.2 % / 74.1 % | 0.768 s / 42.4 % / 76.5 % |
| Priority rule offload share | 20.5 % | 21.3 % |

All three "done when" checks of the plan (section 11) pass: No Offloading ≈ 0.834 s,
priority rule ≈ 0.768 s, and the priority rule's Urgent MDR is clearly above No Offloading.
The priority rule weakens in heavier scenarios because the servers saturate.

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
fairness/metrics.py         D_k, q_k, CTFI, inversions, MDR, server-load Jain
experiments/
  calibrate_scenarios.py    step 2
  calibrate_latency.py      step 3
  run_baselines.py          step 4
  runner.py                 runs a policy for full shifts and collects logs
tests/test_env.py           sanity checks
results/                    outputs
```

**Two handling modes** in `HospitalEnv(mode=...)`:
- `"random"`: each message goes to a random staff device (methods without migration).
- `"host"`: one agent on one host device, with migration (NG-SAC-M). Call
  `env.pre_step(migrate=...)` before `env.step(action)`; the migration network decides there.

Each log row also stores `reward`, `phi` and `phi_next` (the Nash potential before and after
the step), which NG-SAC-M's critic and shaping term need.

## 5. Decisions

Agreed in the plan (section 17): D1 complexity scales latency; D2 calibrate ℓ_off on the
priority rule; D3 cycle scenarios across training episodes; D4 static penalty with fixed
weights; D5 run-level tests as a secondary check; D6 2 × 256 hidden layers.

**New, to confirm with Nakhoul:**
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
- **Full training (NG-SAC-M, our method, ablations):** the uni GPU machine, Kaggle or Colab.
  The same code runs there: `git clone`, `pip install -r requirements.txt`, run the command.
