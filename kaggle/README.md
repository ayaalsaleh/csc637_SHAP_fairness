# Training on a Kaggle GPU

`kaggle/train_kaggle.ipynb` runs one training run per notebook version:

```
python -m experiments.train --config configs/sev.yaml --method <m> --seed <s> [--beta 0.2] --device cuda --resume --max-hours 11
```

It clones the repository with a token stored as a Kaggle secret, installs `requirements.txt`, checks the GPU,
runs `tests/test_agent.py` on the GPU, times the gradient updates (cuda vs cpu), trains, and prints a timing summary.
`results/sev/runs/` is linked to `/kaggle/working/runs/`, so everything the run writes is saved with the notebook
version:

```
/kaggle/working/runs/<run>/train_log.csv   one row per episode (incl. "seconds")
/kaggle/working/runs/<run>/meta.json       settings + episodes done (needed for --resume)
/kaggle/working/runs/<run>/ckpt.pt         latest checkpoint incl. replay buffer (~45 MB; needed for --resume)
/kaggle/working/runs/<run>/model.pt        final weights (only when all episodes are done)
/kaggle/working/runs/<run>/kaggle_env.txt  git commit, GPU, torch version
/kaggle/working/<run>.zip                  the run folder, zipped, for one download
```

`<run>` is `ngsac_m_seed<s>`, `static_penalty_b0.2_seed<s>` or `ours_act_b0.2_seed<s>` (the same names as in
`results/sev/runs/`).

## Setup

1. Notebook settings: accelerator GPU (T4 x2 or P100), Internet on, and a Kaggle secret `GITHUB_TOKEN` holding a
   fine-grained GitHub token with read-only access to this repository. The notebook removes the token from the
   remote URL after cloning and never prints it. Kaggle needs a phone-verified account for GPU and Internet access.
2. Cell 1: set `METHOD`, `SEED` and `BETA` (0.2 for `static_penalty` and `ours_act`; ignored for `ngsac_m`).
   `EPISODES = None` trains the full 300 episodes.
3. Save Version -> "Save & Run All (Commit)". The run continues in the background for up to 12 h;
   `--max-hours 11` stops training cleanly before that limit.
4. When it finishes, download `<run>.zip` from the version's Output tab, unzip it into `results/sev/runs/<run>/`
   and evaluate on a CPU:
   `python -m experiments.evaluate --config configs/sev.yaml --run results/sev/runs/<run> --split <eval|validation|test2>`.

## Continuing a run (12 h session limit)

A run that is not finished stops with `Stopped after --max-hours 11: N/300 episodes done. Continue with --resume`.
Its checkpoint is at most 10 episodes old (or exactly at the stop, with `--max-hours`). To continue:

- **Upload the checkpoint:** download `ckpt.pt`, `meta.json` and `train_log.csv` (all three; without
  `train_log.csv` the log would only contain the new episodes), upload them as a private Kaggle dataset, add it as
  Input to the notebook, keep the same settings in cell 1 and run it again. Cell 5 finds the `meta.json` under
  `/kaggle/input/`, checks that it belongs to the same run, copies the three files back, and `--resume` continues
  from `episodes_done`.
- **Or, without downloading:** add the notebook's previous version as Input (*Your Work* / *Notebook Output
  Files*); its `runs/<run>/` folder is restored the same way.

Training does not depend on the total number of episodes (no schedule), so a short run can be continued to 300.

Notes:
- Keep each run on one kind of device. A model saved on cuda loads on cpu, but GPU and CPU arithmetic differ
  slightly, so a run continued on the other device type does not repeat the exact same numbers. T4 and P100 can be
  mixed for resuming (the checkpoint stores only the RNG of `cuda:0`).
- The device of each run is recorded in `meta.json` ("device") and `kaggle_env.txt`.
- Each learning episode has 2,000 gradient updates (500 steps x 4 updates per step). The last cell prints the
  seconds per episode and the projected time for 300 episodes.
