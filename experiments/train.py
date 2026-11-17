"""Train NG-SAC-M, the static penalty, our method (ours) and the ablations v1-v3.

Follows [9] Algorithm 1: each step the migration net decides, the actor picks
an action, the reward is shaped with the Nash potential (Eq. 9), the
transition is stored, and 4 gradient updates follow (UTD = 4). The scenario
cycles Normal -> Flu -> COVID -> Mass Casualty episode by episode (D3).

Checkpoints are saved every --ckpt-every episodes (with the replay buffer),
so a stopped run continues with --resume.

Run:
  python -m experiments.train --seed 0 --episodes 30          # short test run
  python -m experiments.train --seed 0                        # full run (300 episodes)
  python -m experiments.train --seed 0 --resume               # continue a stopped run
  python -m experiments.train --seed 0 --device cuda --resume --max-hours 11   # GPU (kaggle/README.md)
  python -m experiments.train --config configs/sev.yaml --seed 0     # sev setting (Step 2g, D10)
  python -m experiments.train --config configs/sev.yaml --method ours --beta 0.1 --seed 0 --episodes 100
                                                                     # Step C beta screen (needs shap_selection.json)
  python -m experiments.train --config configs/sev.yaml --method ours_ctrl --beta 0.1 --seed 0 --episodes 100
                                                                     # D13 variant (needs shap_selection_ctrl.json)
  python -m experiments.train --config configs/sev.yaml --method ours_act --beta 0.5 --seed 0 --episodes 100
  python -m experiments.train --config configs/sev.yaml --method ours_act_lag --eta 0.05 --seed 0 --episodes 100
                                                                     # D15 / D16 (need shap_selection_act.json)
  python -m experiments.train --config configs/sev.yaml --method ours_act_q --beta 0.5 --seed 0 --episodes 100
                                                                     # D18: 19 inputs (agents/q_obs.py)
  python -m experiments.train --config configs/sev.yaml --method ours_act_q_con --beta 0.2 --eta 0.1 --seed 0 --episodes 100
                                                                     # D19: + energy cost, dual-ascent lambda_s
Outputs in <results>/runs/<method>_seed<seed>/ (<results> = results/ for the base setting,
results/sev/ for configs/sev.yaml):
  train_log.csv  one row per episode     model.pt  final weights
  ckpt.pt        latest checkpoint       meta.json settings and progress
  model_ep<N>.pt weights after N episodes (every --snapshot-every episodes, no buffer; ours,
                 Step 2f: evaluate them with evaluate --model model_ep150.pt --tag ep150
                 to see when training levels off)
"""
import argparse
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from agents.ngsac_m import NGSACM
from agents.q_obs import N_Q, QOBS_METHODS, ShortfallTracker
from env import HospitalEnv, load_config
from env.config import CLASSES, ROOT, results_dir
from reward import ADDONS, TAKES_ETA, make_addon

# method -> NGSACM kwargs. Every method is NG-SAC-M; they differ only in the reward add-on
# (reward/ADDONS). static_penalty: plan section 13.2 (D4).
LOSS_KEYS = ("critic_loss", "actor_loss", "mig_loss", "q_mean", "entropy")   # keys of NGSACM.update()

METHODS = {"ngsac_m": dict(use_migration=True),
           "static_penalty": dict(use_migration=True),
           # Step C (plan section 12-13, D12): F_SHAP and ablations V1-V3, reward/shap_reward.py
           "ours": dict(use_migration=True), "v1": dict(use_migration=True),
           "v2": dict(use_migration=True), "v3": dict(use_migration=True),
           # D13 (Nov 14): ours with F*_k from load_s1-load_s5 only (shap_selection_ctrl.json)
           "ours_ctrl": dict(use_migration=True),
           # D15/D16 (Nov 16, revision after the Step 4 results): action-aware correction, its
           # Lagrangian form and ablations (reward/act_reward.py, shap_selection_act.json)
           "ours_act": dict(use_migration=True), "ours_act_lag": dict(use_migration=True),
           "v1_act": dict(use_migration=True), "v2_act": dict(use_migration=True),
           # D18 (Nov 16): ours_act + 3 observation inputs q_I, q_A, q_U (agents/q_obs.py), 16 -> 19
           # inputs for this method only; every other method keeps the 16 env features
           "ours_act_q": dict(use_migration=True, n_state=16 + N_Q),
           # D19 (Nov 17): ours_act_q + energy cost -lambda_s e_msg / E_ref_s, lambda_s by dual ascent
           # (reward/act_reward.ConActReward); same 19 inputs as ours_act_q
           "ours_act_q_con": dict(use_migration=True, n_state=16 + N_Q)}
# D19: methods with a fixed beta AND an eta (step size of lambda_s); runs <method>_b<beta>_eta<eta>_seed<s>
BETA_ETA_METHODS = ("ours_act_q_con",)


def run_name(method, seed, beta=None, eta=None):
    """Run folder name: <method>_seed<s>, or <method>_b<beta>_seed<s> for methods with a beta.
    D16: ours_act_lag runs are named by eta, <method>_eta<eta>_seed<s> (beta is only the start
    value of beta_s, 0.2; a different start adds _b<beta>).
    D19: ours_act_q_con has both a fixed beta and an eta: <method>_b<beta>_eta<eta>_seed<s>."""
    if method in BETA_ETA_METHODS and beta is not None and eta is not None:
        return f"{method}_b{beta:g}_eta{eta:g}_seed{seed}"
    if eta is not None:
        b = "" if beta is None or abs(beta - 0.2) < 1e-12 else f"_b{beta:g}"
        return f"{method}_eta{eta:g}{b}_seed{seed}"
    return f"{method}_seed{seed}" if beta is None else f"{method}_b{beta:g}_seed{seed}"


def pick_device(name):
    """auto -> cuda if available, else cpu. Asking for cuda without a GPU stops with a clear
    message (ours, Step 2d: e.g. a Kaggle notebook with the accelerator switched off)."""
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("--device cuda, but torch sees no GPU (torch.cuda.is_available() is False)")
    return name


def git_commit():
    """Short commit ID of the code that ran (ours: so every run can be traced to its code).
    "unknown" if git is missing or the folder is not a repository (e.g. a Kaggle copy)."""
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() if out.returncode == 0 and out.stdout.strip() else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def run_info(cfg, device):
    """Provenance fields for meta.json (ours): git commit, the l_loc / l_off actually loaded
    (from <results>/latency_calibration.json via load_config, D2), machine name and device.
    Step 2g: also the setting and severity_a (D10), so evaluate can check it uses the same env."""
    return {"git_commit": git_commit(), "setting": cfg.get("setting", "base"),
            "severity_a": float(cfg["patients"].get("severity_a", 0.0)),
            "severity_scope": cfg["patients"].get("severity_scope", "both"),   # Step 2h
            "l_loc": float(cfg["latency"]["l_loc"]), "l_off": float(cfg["latency"]["l_off"]),
            "machine": platform.node() or "unknown", "device": device}


def episode_seed(train_seed, ep):
    return 1_000_000 + 10_000 * train_seed + ep   # never overlaps eval (42-71) or validation (100-109)


def main(argv=None, cfg=None):
    """argv/cfg can be passed by tests (tiny config); default = command line + configs/default.yaml."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="ngsac_m", choices=list(METHODS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=None, help="default: config ngsac.episodes (300)")
    ap.add_argument("--device", default="auto", help="auto, cpu or cuda")
    ap.add_argument("--ckpt-every", type=int, default=10)
    ap.add_argument("--snapshot-every", type=int, default=50,
                    help="save model_ep<N>.pt (weights only) every N episodes; 0 = off (ours, Step 2f)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--beta", type=float, default=None,
                    help="add-on weight (static_penalty: beta_s, default config static_penalty.beta; "
                         "ours/v1-v3: beta, default config shap_reward.beta)")
    ap.add_argument("--eta", type=float, default=None,
                    help="ours_act_lag (D16): step size of the per-scenario beta_s update "
                         "(default config act_reward.eta); --beta is then the start value (0.2). "
                         "ours_act_q_con (D19): step size of lambda_s (default act_reward.con_eta); "
                         "--beta stays fixed")
    ap.add_argument("--out", default=None)
    ap.add_argument("--config", default=None,
                    help="config file, e.g. configs/sev.yaml (default configs/default.yaml = base setting; "
                         "outputs go to that setting's results folder; ours, Step 2g)")
    # ours (Step 2d): Kaggle stops a session after 12 h; stopping cleanly a bit earlier
    # keeps the last checkpoint and lets the next session continue with --resume
    ap.add_argument("--max-hours", type=float, default=None,
                    help="stop after the episode that passes this wall-clock time, save a checkpoint")
    args = ap.parse_args(argv)
    t_start = time.time()

    cfg = cfg or load_config(args.config)
    c = cfg["ngsac"]
    episodes = args.episodes or c["episodes"]
    if args.method not in ADDONS and args.beta is not None:
        ap.error(f"--beta has no effect for {args.method}")
    if args.eta is not None and args.method not in TAKES_ETA:
        ap.error(f"--eta is only for {TAKES_ETA} (D16, D19)")
    addon = make_addon(args.method, cfg, args.beta, args.eta)   # None for ngsac_m: reward unchanged
    beta = getattr(addon, "beta", None)
    eta = getattr(addon, "eta", None)                            # D16 only
    out = Path(args.out) if args.out else results_dir(cfg) / "runs" / run_name(args.method, args.seed, beta, eta)
    out.mkdir(parents=True, exist_ok=True)
    device = pick_device(args.device)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    info = run_info(cfg, device)   # computed once per run (git call), written with each checkpoint

    agent = NGSACM(cfg, seed=args.seed, device=device, **METHODS[args.method])
    # D18: shortfall observation (per-shift window); None = the 16 env features as before
    tracker = ShortfallTracker.from_config(cfg) if args.method in QOBS_METHODS else None
    aug = tracker.augment if tracker is not None else (lambda o: o)
    env = HospitalEnv(cfg, mode="host")
    rng = np.random.default_rng(args.seed)
    start_ep, total_steps = 0, 0
    log_path = out / "train_log.csv"
    if args.resume and (out / "ckpt.pt").exists():
        agent.load(out / "ckpt.pt")
        meta = json.loads((out / "meta.json").read_text())
        start_ep, total_steps = meta["episodes_done"], meta["total_steps"]
        if "train_rng" in meta:
            rng.bit_generator.state = meta["train_rng"]
        if "addon_state" in meta and hasattr(addon, "load_state_dict"):
            addon.load_state_dict(meta["addon_state"])     # Step C: q_k windows continue (ours)
        # drop log rows of episodes that ran after the last checkpoint; they are re-run now
        if log_path.exists():
            import pandas as pd
            old = pd.read_csv(log_path)
            old[old["episode"] < start_ep].to_csv(log_path, index=False)
        print(f"Resuming {out.name} at episode {start_ep}")
    elif log_path.exists():
        log_path.unlink()

    w, gamma = c["shaping_w"], c["gamma"]
    cycle = c["scenario_cycle"]
    print(f"Training {args.method} seed {args.seed} on {device} ({cfg.get('setting', 'base')} setting, "
          f"severity_a {cfg['patients'].get('severity_a', 0.0):g}): episodes {start_ep}..{episodes - 1} -> {out}")

    for ep in range(start_ep, episodes):
        t0 = time.time()
        scenario = cycle[ep % len(cycle)]
        obs, _ = env.reset(seed=episode_seed(args.seed, ep), options={"scenario": scenario})
        if tracker is not None:
            tracker.reset(scenario)                         # D18: window per shift (agents/q_obs.py)
        done, ep_ret, ep_addon, recs, losses = False, 0.0, 0.0, [], []
        while not done:
            # ours: standard SAC warm-up (random actions, no migration for the first 512 steps)
            learning = total_steps >= c["warmup"]
            obs_mig = aug(obs)                              # pre-migration obs, M decides on it (J3)
            obs = aug(env.pre_step(agent.migrate(obs_mig) if learning else False))
            a = agent.act(obs) if learning else int(rng.integers(6))
            # ours: done = 1 at the end of the shift (t = T) stops bootstrapping; [9] does not say
            obs2, r, done, _, rec = env.step(a)
            if tracker is not None:
                tracker.update(rec)                         # D18: q of s2 includes this message
            obs2 = aug(obs2)
            # [9] Eq. 9 with Psi = -Phi:  r' = r + w (gamma * (-Phi') - (-Phi))
            r_shaped = r + w * (rec["phi"] - gamma * rec["phi_next"])
            # reward add-on hook (ours): one extra term at the step the message is handled
            # (static penalty, later F_SHAP and V1-V3); none for NG-SAC-M
            if addon is not None:
                f = float(addon(rec, scenario))
                r_shaped += f
                ep_addon += f
            # [9] Eq. 12 label, from the pre-migration observation (obs[0] battery, obs[2] connectivity)
            mig_label = float(obs_mig[0] * 100 < c["mig_battery_below"]
                              or obs_mig[2] * 100 < c["mig_conn_below"])
            agent.buffer.push(obs, a, r_shaped, obs2, float(done), rec["phi"], rec["phi_next"],
                              obs_mig, mig_label)
            total_steps += 1
            if total_steps >= c["warmup"]:
                for _ in range(c["utd"]):
                    losses.append(agent.update())
            ep_ret += r_shaped
            recs.append(rec)
            obs = obs2[:16] if tracker is not None else obs2   # env features; aug() adds q again

        on_time = np.array([x["on_time"] for x in recs])
        cls = np.array([x["class"] for x in recs])
        row = {"episode": ep, "scenario": scenario, "return": ep_ret,
               "MDR": on_time.mean(), "latency": np.nanmean([x["latency"] for x in recs]),
               "energy": np.mean([x["energy"] for x in recs]),
               "offload_pct": 100 * np.mean([x["action"] > 0 for x in recs]),
               "migrations": int(sum(x["migrated"] for x in recs)),
               "seconds": time.time() - t0}
        if addon is not None:
            row["addon"] = ep_addon                  # sum of add-on terms this episode (in return)
        for k in CLASSES:
            row[f"D_{k[0]}"] = on_time[cls == k].mean() if (cls == k).any() else np.nan
        # D16: per-scenario beta_s update after the episode; log beta_s (used in this episode),
        # beta_s_next, D_U_window and E_ep / E_ref. D19: lambda_s (used), lambda_s_next,
        # E_ep / E_ref and addon_energy (sum of the energy-cost terms, part of addon)
        if hasattr(addon, "end_episode"):
            row.update(addon.end_episode(scenario, row["energy"]))
        # always write the loss columns (NaN in warm-up-only episodes), so the CSV header
        # written by episode 0 matches every later row (ours: bug fix, Step 2b)
        for key in LOSS_KEYS:
            row[key] = float(np.mean([l[key] for l in losses])) if losses else np.nan
        import pandas as pd
        pd.DataFrame([row]).to_csv(log_path, mode="a", header=not log_path.exists(), index=False)
        lag = f"  beta_s {row['beta_s']:.3f}->{row['beta_s_next']:.3f}" if "beta_s" in row else ""
        if "lambda_s" in row:                                     # D19
            lag = (f"  E/E_ref {row['energy_ratio_ref']:.3f}  lambda_s "
                   f"{row['lambda_s']:.3f}->{row['lambda_s_next']:.3f}")
        print(f"ep {ep:3d} {scenario:<12s} return {ep_ret:7.1f}  MDR {row['MDR']:.3f}  "
              f"D_U {row['D_U']:.3f}  off {row['offload_pct']:5.1f}%  migr {row['migrations']:3d}  "
              f"{row['seconds']:.0f}s{lag}", flush=True)

        if args.snapshot_every > 0 and (ep + 1) % args.snapshot_every == 0:
            agent.save(out / f"model_ep{ep + 1}.pt", with_buffer=False)
        time_up = args.max_hours is not None and time.time() - t_start > 3600 * args.max_hours
        if (ep + 1) % args.ckpt_every == 0 or ep + 1 == episodes or time_up:
            agent.save(out / "ckpt.pt", with_buffer=True)
            (out / "meta.json").write_text(json.dumps({
                "method": args.method, "seed": args.seed, "beta": beta,
                **({"eta": eta} if eta is not None else {}), "episodes_done": ep + 1,
                "n_state": agent.n_state,                       # D18/D19: 19 for ours_act_q(_con), else 16
                "episodes_total": episodes, "total_steps": total_steps, **info,
                "train_rng": rng.bit_generator.state,       # warm-up action RNG, for --resume
                # Step C (ours): the add-on's running q_k windows and kappa, for --resume / provenance
                **({"addon_state": addon.state_dict()} if hasattr(addon, "state_dict") else {}),
                **({"addon_info": addon.info()} if hasattr(addon, "info") else {})}, indent=2))
        if time_up and ep + 1 < episodes:
            print(f"Stopped after --max-hours {args.max_hours}: {ep + 1}/{episodes} episodes done. "
                  f"Continue with --resume (checkpoint {out / 'ckpt.pt'})")
            return

    agent.save(out / "model.pt", with_buffer=False)
    print(f"Done. Model in {out / 'model.pt'}")


if __name__ == "__main__":
    main()
