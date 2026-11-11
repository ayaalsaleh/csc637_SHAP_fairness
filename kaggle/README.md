# Training on a Kaggle GPU (Step 2d)

`kaggle/train_kaggle.ipynb` runs one training run per notebook version:

```
python -m experiments.train --method <m> --seed <s> --device cuda --resume --max-hours 11
```

It clones the private repo with a token stored as a Kaggle secret, installs `requirements.txt`, checks the GPU,
runs `tests/test_agent.py` on the GPU, times the gradient updates (cuda vs cpu), trains, and prints a timing summary.
`results/runs/` is a link to `/kaggle/working/runs/`, so everything the run writes is saved with the notebook version:

```
/kaggle/working/runs/<run>/train_log.csv   one row per episode (incl. "seconds")
/kaggle/working/runs/<run>/meta.json       settings + episodes done (needed for --resume)
/kaggle/working/runs/<run>/ckpt.pt         latest checkpoint incl. replay buffer (~45 MB; needed for --resume)
/kaggle/working/runs/<run>/model.pt        final weights (only when all episodes are done)
/kaggle/working/runs/<run>/kaggle_env.txt  git commit, GPU, torch version
/kaggle/working/<run>.zip                  the run folder, zipped, for one download
```

`<run>` is `ngsac_m_seed<s>` or `static_penalty_b<beta>_seed<s>` (as on the laptop).

## The steps the notebook runs (the same, by hand)

1. Settings: GPU on (T4 x2 or P100), Internet on, secret `GITHUB_TOKEN` attached.
2. `git clone --depth 1 https://<token>@github.com/ayaalsaleh/csc637_SHAP_fairness.git /tmp/csc637_SHAP_fairness`
   (the notebook removes the token from the remote URL afterwards and never prints it).
3. `cd /tmp/csc637_SHAP_fairness && python -m pip install -q -r requirements.txt`
   (Kaggle's CUDA build of torch already satisfies `torch>=2.2`, so it stays).
4. `python -c "import torch; print(torch.cuda.is_available())"` must print `True`.
5. `rm -rf results/runs && ln -s /kaggle/working/runs results/runs`
6. Optional resume: copy `ckpt.pt`, `meta.json`, `train_log.csv` into `/kaggle/working/runs/<run>/`.
7. `python -m pytest -q tests/test_agent.py` (includes the test that a model saved on cuda loads on cpu).
8. `python -m experiments.train --method ngsac_m --seed 0 --device cuda --resume --max-hours 11`

## Checklist for the first Kaggle run

**On the laptop (once, before any Kaggle run)**

- [ ] Let the laptop's running 30-episode check finish first (it reads the code at start; nothing to restart).
- [ ] `python -m pytest -q` passes (Nov 11: 28 passed, 1 skipped = the CUDA test).
- [ ] Commit and push everything Kaggle needs. Several files the training imports are still untracked
      (`agents/ngsac_m.py`, `agents/networks.py`, `agents/buffer.py`, `reward/`, `experiments/train.py`, ...):
      ```
      git add -A
      git status            # check: no results/logs/, no ckpt.pt
      git commit -m "Step 2d: Kaggle GPU training notebook, --max-hours, CUDA checkpoint fixes"
      git push
      ```

**GitHub token (once)**

- [ ] GitHub → Settings → Developer settings → Personal access tokens → **Fine-grained tokens** → Generate new token.
- [ ] Repository access: *Only select repositories* → `csc637_SHAP_fairness`.
      Permissions → Repository → **Contents: Read-only** (nothing else). Expiry: after Nov 29, 2026.
- [ ] Copy the token (shown once).

**Kaggle account (once)**

- [ ] Create an account at kaggle.com (or sign in).
- [ ] Settings → **Phone verification**. Without it, notebooks get no GPU and no Internet.
- [ ] Check your weekly GPU quota (shown in the notebook editor's right panel or under your profile's settings;
      usually about 30 h per week, resets weekly). Note it for the planning below.

**Notebook (once)**

- [ ] Create → **New Notebook** → File → **Import Notebook** → upload `kaggle/train_kaggle.ipynb`.
- [ ] Right panel → Session options: **Accelerator: GPU T4 x2** (or **GPU P100**; either is fine, note which one).
      **Internet: On**. Persistence can stay off (outputs are saved by "Save Version").
- [ ] Add-ons → **Secrets** → Add secret: Label `GITHUB_TOKEN`, Value = the token → make sure the checkbox
      that attaches it to this notebook is ticked.
- [ ] Cell 1: for the first run set `METHOD = "ngsac_m"`, `SEED = 0`, **`EPISODES = 30`**.
      Leave the other settings as they are.

**First run: a short interactive test (about 10 min)**

- [ ] Run cells 1 to 7 one by one (Run All also works; stop it at cell 8). Expect: `CUDA available: True`,
      `commit: <hash> Step 2d ...`, tests `N passed` (none skipped: the CUDA test runs here), and a benchmark line
      `cuda: X ms/update | cpu (...): Y ms/update`.
- [ ] Start cell 8 and let it run 2-3 episodes, so you see the per-episode lines (`... 123s`). Then stop the session
      (interactive sessions lose their files when they stop, which is fine for this test).

**First real run: 30 episodes in the background (commit mode)**

- [ ] Top right: **Save Version** → **Save & Run All (Commit)** → Save. This runs the whole notebook in the
      background, up to 12 h, and you can close the browser. `--max-hours 11` stops training cleanly before the limit.
- [ ] Watch progress: your notebook → **Versions** → the running version → Log.
- [ ] When it finishes: open that version → **Output** tab → download `ngsac_m_seed0.zip`
      (or the single files under `runs/ngsac_m_seed0/`).
- [ ] Copy the last cell's printed timing summary (it starts with `commit ...`) and send it with the files.

**At the end of each run, download**

- [ ] `<run>.zip`, which holds `train_log.csv`, `meta.json`, `ckpt.pt`, `kaggle_env.txt`, and `model.pt` if finished.
- [ ] Unzip into `results/runs/<run>/` on the laptop. Then evaluate on the laptop's CPU:
      `python -m experiments.evaluate --run results/runs/<run>` (it loads with `map_location="cpu"`).
      **First run only:** the laptop already has its own `results/runs/ngsac_m_seed0` (the CPU 30-episode check),
      so unzip the Kaggle one to `results/runs/ngsac_m_seed0_gpu` instead, and give its Parquet logs their own folder
      (they are named by method and seed): `python -m experiments.evaluate --run results/runs/ngsac_m_seed0_gpu --logdir results/logs/gpu`.

## Continuing a run in a new session (12 h limit)

A run that is not finished stops with `Stopped after --max-hours 11: N/300 episodes done. Continue with --resume`.
Its checkpoint is at most 10 episodes old (or exactly at the stop, with `--max-hours`). To continue:

**Option A: upload the checkpoint (works everywhere)**

1. From the stopped version's Output, download `runs/<run>/ckpt.pt`, `meta.json` and **`train_log.csv`**
   (all three: without train_log.csv the log would only contain the new episodes).
2. Kaggle → Create → **New Dataset** → upload the three files → name it e.g. `ngsac-m-seed0-ckpt` → Private → Create.
   (For a later continuation, upload the newer files as a new version of this dataset.)
3. In the notebook: right panel → **Add Input** → Your Datasets → that dataset.
4. Same settings in cell 1 (method, seed, beta; `EPISODES = None` for 300) → Save Version → Save & Run All.
   Cell 5 finds the `meta.json` under `/kaggle/input/`, checks that it is the same run, copies the three files to
   `/kaggle/working/runs/<run>/`, and `--resume` continues from `episodes_done`.

**Option B: no download (shortcut)**

Right panel → **Add Input** → *Your Work* / *Notebook Output Files* → this notebook's last version. Its
`runs/<run>/` folder appears under `/kaggle/input/`, and cell 5 restores it the same way.

The 30-episode first run can be continued to 300 this way: the training does not depend on the total number of
episodes (no schedule), so episodes 0-29 are the same as the first 30 episodes of a 300-episode run.

Notes:
- Keep each run on one kind of device (start and resume it on Kaggle GPUs). Loading on a CPU works, but GPU and CPU
  arithmetic differ slightly, so a run continued on the other device type does not repeat the exact same numbers.
- T4 and P100 can be mixed for resuming. The checkpoint stores only the RNG of the GPU in use (`cuda:0`).
- Training on CPU and GPU gives different numbers for the same seed; this does not matter for the study (all methods
  are trained the same way), but write down which device each run used (`meta.json` "device", `kaggle_env.txt`).

## What to measure on the first run (to plan the remaining runs)

The last cell prints these lines; send them with the zip:

1. **GPU type** (T4 or P100) and the **benchmark**: `cuda X ms/update` vs `cpu Y ms/update`.
   Each learning episode has 2,000 updates (500 steps x UTD 4), so `2000 x X / 1000` s is the update part of an episode.
2. **Seconds per episode**, from `train_log.csv` column `seconds`: the first episode (warm-up, no updates) separately,
   then the mean / median / min / max of the learning episodes, and per scenario (on the laptop, Mass Casualty
   episodes were the slowest and Normal the fastest).
   Laptop reference (CPU): about 80-95 s per episode in Step 2b; 44-68 s per-scenario means in the first 10 episodes
   of the Nov 11 30-episode check.
3. **Projected hours for 300 episodes** = 300 x median seconds / 3600, and so whether one run fits in one 11 h session.
4. If seconds per episode is much larger than the update part from (1), the environment (Python, CPU) is the
   bottleneck, not the GPU. Then the next step is to test running 2 seeds at once in one session
   (one per GPU on T4 x2), which we can only decide from this measurement.

With these numbers we plan the remaining runs against the weekly GPU quota:
Step 2d needs NG-SAC-M x 3 seeds and the static penalty x 3 seeds (plus its beta selection on the 4-value grid);
Step 3d later needs our method and V1-V3, each with beta selection and 3 seeds.
