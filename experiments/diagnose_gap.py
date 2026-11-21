"""Diagnostic: where our policies differ from the within-budget MILP (ours, Nov 17; diagnostic only).

Nothing here is a method and nothing feeds theta, kappa, beta or a test. env/, fairness/ and every
method are unchanged; the per-message limits come from the bounds shift model (experiments/bounds.py
Shift: env latency and energy formulas, checked by replay).

Question: why do our policies reach ~57 % Urgent on time while the energy-constrained MILP
(milp_e110, results/sev/bounds/) reaches 74-91 %? Per method, scenario and class (I / A / U) it reports:
  1. action shares: local vs s1-s5;
  2. mean energy per message and the share of total energy spent on each class (with the class's
     share of messages, for comparison);
  3. on-time rate per action (local, s1-s5);
  4. late Urgent messages: share "late but saveable", i.e. at least one action would have been on
     time for that message under the bounds model, with the other messages' actions unchanged:
       saveable_now   = on time at the server loads the message actually saw (logged server_load),
       saveable_empty = on time at load 0 (the quick bound's per-message limit; >= saveable_now),
     plus the late reasons that no action can fix (connectivity, dead host).
     saveable_now is a one-message change: it would raise the load seen by the next messages, so it
     is an upper bound on what re-routing that message alone recovers, not a policy result.

Data: Parquet logs only. Per run, the first of test2 / validation (and of the full run / the
"screen100" snapshot tag) whose 4 scenario logs exist is used (columns split, tag in the CSV).
MILP: bounds.py saves no actions, so milp_e110 is re-solved here (Shift.milp, energy <= 1.10 x the
reference NG-SAC-M seed 0 energy on that shift, same candidate rule as bounds.py: the best of the MILP,
the reference, earliest finish and Urgent-first within the budget) on the reference run's shifts of
the SAME split as the policies, and the actions are cached in
<results>/diagnose_gap/milp_e110_actions_<split>.parquet (--resume-safe; --milp-shifts N per scenario).

Run (main setting):
  python -m experiments.diagnose_gap --config configs/sev.yaml --milp-shifts 10        (~40 min, 60 s/shift)
  python -m experiments.diagnose_gap --config configs/sev.yaml --milp-shifts 0         (policies only, seconds)
Outputs: <results>/diagnose_gap/diagnose_gap.csv, <results>/figures/diagnostics/diagnose_gap_actions.png,
         <results>/figures/diagnostics/diagnose_gap_energy.png.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from env import load_config
from env.config import CLASSES, results_dir
from experiments.bounds import LOG_COLS, Shift
from experiments.runner import SCENARIOS, log_name

# method label -> run stem pattern and training seeds (ours: the four policies Aya named, Nov 17)
METHODS = {"ngsac_m": ("ngsac_m_seed{s}", (0, 1, 2)),
           "static_penalty_b0.2": ("static_penalty_b0.2_seed{s}", (0, 1, 2)),
           "ours_act_b0.2": ("ours_act_b0.2_seed{s}", (0, 1, 2)),
           "ours_act_q_b0.2": ("ours_act_q_b0.2_seed{s}", (0, 1, 2))}
MILP = "milp_e110"
SPLIT_ORDER = ("test2", "validation")          # test2 where available, else validation (Aya, Nov 17)
TAG_ORDER = (None, "screen100")                # full run first, else the 100-episode screen snapshot
ACTIONS = ["local", "s1", "s2", "s3", "s4", "s5"]
CLS_ALL = list(CLASSES) + ["All"]


# ---------------------------------------------------------------- loading
def find_logs(logdir, stem, splits=SPLIT_ORDER, tags=TAG_ORDER):
    """(split, tag) of the first log set with all 4 scenarios for this run, else None."""
    for split in splits:
        for tag in tags:
            if all((Path(logdir) / log_name(stem, sc, split, tag)).exists() for sc in SCENARIOS):
                return split, tag
    return None


def load_method(logdir, label, splits=SPLIT_ORDER):
    """All available runs of one method: DataFrame with LOG_COLS + scenario, seed, split, tag."""
    pattern, seeds = METHODS[label]
    parts = []
    for s in seeds:
        stem = pattern.format(s=s)
        found = find_logs(logdir, stem, splits)
        if found is None:
            continue
        split, tag = found
        for sc in SCENARIOS:
            df = pd.read_parquet(Path(logdir) / log_name(stem, sc, split, tag), columns=LOG_COLS)
            parts.append(df.assign(scenario=sc, seed=s, split=split, tag=tag or ""))
    return pd.concat(parts, ignore_index=True) if parts else None


# ---------------------------------------------------------------- per-message limits
def saveable(sh, loads):
    """Per message: (now, empty) = some action on time at the loads seen / at load 0 (module doc, 4).
    loads: (T, S) server loads each message saw."""
    now, empty = np.zeros(sh.T, bool), np.zeros(sh.T, bool)
    for t in range(sh.T):
        if sh.conn_fail[t]:
            continue
        loc = sh.local_on_time(t)
        srv_ok = not sh.drop_server(t)
        now[t] = loc or (srv_ok and any(sh.server_lat(t, j, loads[t, j]) + sh.mig_lat[t] < sh.tau
                                        for j in range(sh.S)))
        empty[t] = loc or (srv_ok and any(sh.nmax(t, j) >= 0 for j in range(sh.S)))
    return now, empty


def replay_loads(sh, actions):
    """Server loads seen by each message under an action sequence (env load window, as Shift.replay)."""
    from collections import deque
    hist, load, out = deque(maxlen=sh.W), np.zeros(sh.S), np.zeros((sh.T, sh.S))
    for t, a in enumerate(actions):
        out[t] = load
        v = np.zeros(sh.S)
        if a > 0 and not sh.drop_server(t):
            v[a - 1] = 1
        hist.append(v)
        load = np.sum(hist, axis=0)
    return out


def annotate(df, cfg):
    """Adds saveable_now, saveable_empty and the model check (replay mismatches) per shift."""
    out = []
    for _, g in df.groupby(["seed", "scenario", "run"], sort=False):
        g = g.sort_values("step").reset_index(drop=True)
        sh = Shift(g, cfg)
        now, empty = saveable(sh, np.array(g["server_load"].tolist(), float))
        out.append(g.assign(saveable_now=now, saveable_empty=empty, mismatch=sh.check()))
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------- MILP actions
def solve_milp(cfg, logdir, split, n_shifts, cache, time_limit=60.0, factor=1.10, ref="ngsac_m_seed0"):
    """milp_e110 actions on the reference run's first n_shifts shifts per scenario (cached, resumable).
    Same budget and candidate rule as bounds.py main()."""
    old = pd.read_parquet(cache) if Path(cache).exists() else pd.DataFrame()
    done = set(zip(old["scenario"], old["run"])) if len(old) else set()
    new = []
    for sc in SCENARIOS:
        p = Path(logdir) / log_name(ref, sc, split)
        if not p.exists():
            print(f"MILP: no {p}; skipped")
            continue
        df = pd.read_parquet(p, columns=LOG_COLS)
        for run in sorted(df["run"].unique())[:n_shifts]:
            if (sc, run) in done:
                continue
            g = df[df["run"] == run].sort_values("step").reset_index(drop=True)
            sh = Shift(g, cfg)
            budget = factor * float(g["energy"].sum())
            acts, info = sh.milp(budget, time_limit)
            cands = ([("milp", acts)] if acts is not None else []) + \
                [("ref", sh.a_ref), ("efr", sh.earliest_finish()), ("ufirst", sh.urgent_first())]
            best = None
            for src, a in cands:
                _, on, en = sh.replay(a)
                if en.sum() > budget + 1e-9:
                    continue
                n_u = int(on[sh.cls == "Urgent"].sum())
                if best is None or n_u > best[1]:
                    best = (src, n_u, np.asarray(a, int))
            src, n_u, a = best
            print(f"MILP {sc:<12s} run {run}: source {src}, Urgent on time {n_u}/{int((sh.cls == 'Urgent').sum())}, "
                  f"{info['seconds']:.0f}s", flush=True)
            new.append(pd.DataFrame({"scenario": sc, "run": int(run), "eval_seed": g["eval_seed"].to_numpy(),
                                     "step": g["step"].to_numpy(), "action": a, "source": src}))
            pd.concat([old] + new, ignore_index=True).to_parquet(cache, index=False)
    return pd.concat([old] + new, ignore_index=True) if (len(old) or new) else None


def milp_frame(cfg, logdir, split, acts, ref="ngsac_m_seed0"):
    """The MILP solution as a log-like frame (replayed in the shift model) + saveable columns."""
    out = []
    for sc, ga in acts.groupby("scenario"):
        df = pd.read_parquet(Path(logdir) / log_name(ref, sc, split), columns=LOG_COLS)
        for run, a in ga.groupby("run"):
            g = df[df["run"] == run].sort_values("step").reset_index(drop=True)
            a = a.sort_values("step")["action"].to_numpy(int)
            sh = Shift(g, cfg)
            _, on, en = sh.replay(a)
            now, empty = saveable(sh, replay_loads(sh, a))
            out.append(pd.DataFrame({"run": run, "step": g["step"], "class": g["class"], "action": a,
                                     "energy": en, "on_time": on, "failure_reason": g["failure_reason"],
                                     "scenario": sc, "seed": 0, "split": split, "tag": "",
                                     "saveable_now": now, "saveable_empty": empty, "mismatch": 0}))
    return pd.concat(out, ignore_index=True) if out else None


# ---------------------------------------------------------------- metrics
def class_rows(df, method):
    """One row per (scenario, class incl. All): metrics 1-4 of the module doc, pooled over messages."""
    rows = []
    for sc, gs in df.groupby("scenario"):
        e_tot = gs["energy"].sum()
        for k in CLS_ALL:
            g = gs if k == "All" else gs[gs["class"] == k]
            if g.empty:
                continue
            r = {"method": method, "scenario": sc, "class": k, "split": ",".join(sorted(set(g["split"]))),
                 "tag": ",".join(sorted(set(g["tag"]))) or "-", "seeds": ",".join(map(str, sorted(set(g["seed"])))),
                 "n_msgs": len(g), "msg_share": len(g) / len(gs), "on_time": g["on_time"].mean(),
                 "energy_mean": g["energy"].mean(), "energy_share": g["energy"].sum() / e_tot if e_tot else np.nan}
            for a, name in enumerate(ACTIONS):
                m = g["action"] == a
                r[f"share_{name}"] = m.mean()
                r[f"on_time_{name}"] = g.loc[m, "on_time"].mean() if m.any() else np.nan
            late = g[~g["on_time"].astype(bool)]
            r["n_late"] = len(late)
            r["late_saveable_now"] = late["saveable_now"].mean() if len(late) else np.nan
            r["late_saveable_empty"] = late["saveable_empty"].mean() if len(late) else np.nan
            for reason in ("timeout", "connectivity", "dead"):
                r[f"late_{reason}"] = (late["failure_reason"] == reason).mean() if len(late) else np.nan
            r["replay_mismatch_msgs"] = int(gs.drop_duplicates(["seed", "run"])["mismatch"].sum())
            rows.append(r)
    return rows


# ---------------------------------------------------------------- figures
def figures(tab, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    methods = list(dict.fromkeys(tab["method"]))
    colors = ["#7a7a7a", "#2f6db5", "#5aa0e0", "#8cc4f0", "#c2ddf5", "#e3eefa"]   # local + s1-s5
    fig, axes = plt.subplots(len(SCENARIOS), 3, figsize=(12, 2.6 * len(SCENARIOS)), sharey=True, sharex=True)
    for i, sc in enumerate(SCENARIOS):
        for j, k in enumerate(CLASSES):
            ax = axes[i, j]
            g = tab[(tab["scenario"] == sc) & (tab["class"] == k)].set_index("method").reindex(methods)
            left = np.zeros(len(methods))
            for c, name in zip(colors, ACTIONS):
                v = g[f"share_{name}"].fillna(0).to_numpy()
                ax.barh(range(len(methods)), v, left=left, color=c, label=name, edgecolor="white", linewidth=0.5)
                left += v
            ax.set_yticks(range(len(methods)))
            ax.set_yticklabels(methods, fontsize=7)
            ax.invert_yaxis()
            ax.set_xlim(0, 1)
            if i == 0:
                ax.set_title(k)
            if j == 0:
                ax.set_ylabel(sc, fontsize=9)
    axes[0, -1].legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=7, frameon=False)
    fig.suptitle("Action share per class (local vs servers s1-s5)", fontsize=11)
    fig.tight_layout()
    p1 = Path(fig_dir) / "diagnose_gap_actions.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)

    ccol = {"Informative": "#9bbbe0", "Alert": "#e0b05a", "Urgent": "#c4473a"}
    fig, axes = plt.subplots(1, len(SCENARIOS), figsize=(3.2 * len(SCENARIOS), 3.4), sharey=True)
    for i, sc in enumerate(SCENARIOS):
        ax = axes[i]
        g = tab[tab["scenario"] == sc]
        x = np.arange(len(methods))
        bottom = np.zeros(len(methods))
        for k in CLASSES:
            v = g[g["class"] == k].set_index("method").reindex(methods)["energy_share"].fillna(0).to_numpy()
            ax.bar(x, v, bottom=bottom, color=ccol[k], label=k, edgecolor="white", linewidth=0.5)
            bottom += v
        u_msg = g[g["class"] == "Urgent"].set_index("method").reindex(methods)["msg_share"].to_numpy()
        ax.hlines(1 - u_msg, x - 0.4, x + 0.4, colors="black", linewidth=1, linestyles="dashed",
                  label="Urgent share of messages" if i == 0 else None)
        ax.set_xticks(x)
        ax.set_xticklabels(methods, rotation=45, ha="right", fontsize=7)
        ax.set_title(sc, fontsize=9)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("share of total energy")
    axes[-1].legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=7, frameon=False)
    fig.suptitle("Energy share per class (dashed: Urgent's share of messages, measured from the top)", fontsize=10)
    fig.tight_layout()
    p2 = Path(fig_dir) / "diagnose_gap_energy.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    return p1, p2


# ---------------------------------------------------------------- driver
def main(argv=None, cfg=None, res_dir=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/sev.yaml", help="default: the main (sev) setting")
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    ap.add_argument("--split", choices=["auto", "test2", "validation"], default="auto",
                    help="auto = test2 where available, else validation (per run)")
    ap.add_argument("--milp-split", choices=["test2", "validation"], default=None,
                    help="split of the MILP shifts (default: the split NG-SAC-M seed 0 was read from)")
    ap.add_argument("--milp-shifts", type=int, default=10, help="MILP shifts per scenario (0 = no MILP)")
    ap.add_argument("--time-limit", type=float, default=60.0, help="HiGHS time limit per shift (s), as bounds.py")
    args = ap.parse_args(argv)
    cfg = cfg or load_config(args.config)
    res_dir = Path(res_dir) if res_dir else results_dir(cfg)
    logdir, out, fig_dir = res_dir / "logs", res_dir / "diagnose_gap", res_dir / "figures" / "diagnostics"
    out.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    splits = SPLIT_ORDER if args.split == "auto" else (args.split,)

    rows = []
    for m in args.methods:
        df = load_method(logdir, m, splits)
        if df is None:
            print(f"{m}: no logs found; skipped")
            continue
        rows += class_rows(annotate(df, cfg), m)
    ref = find_logs(logdir, "ngsac_m_seed0", splits, (None,))
    milp_split = args.milp_split or (ref[0] if ref else None)
    if args.milp_shifts > 0 and milp_split:
        cache = out / f"milp_e110_actions_{milp_split}.parquet"
        acts = solve_milp(cfg, logdir, milp_split, args.milp_shifts, cache, args.time_limit)
        if acts is not None:
            acts = acts[acts.groupby("scenario")["run"].rank(method="dense") <= args.milp_shifts]
            mf = milp_frame(cfg, logdir, milp_split, acts)
            if mf is not None:
                rows += class_rows(mf, MILP)
    tab = pd.DataFrame(rows)
    csv = out / "diagnose_gap.csv"
    tab.to_csv(csv, index=False)
    p1, p2 = figures(tab, fig_dir)
    meta = {"note": "diagnostic only (experiments/diagnose_gap.py module doc)", "milp_split": milp_split,
            "milp_shifts_per_scenario": {sc: int(n) for sc, n in
                                         tab[(tab["method"] == MILP) & (tab["class"] == "All")]
                                         .set_index("scenario")["n_msgs"].items()} if MILP in set(tab["method"]) else {},
            "sources": tab[tab["class"] == "All"].groupby("method")[["split", "tag", "seeds"]].first().to_dict("index")}
    (out / "diagnose_gap.json").write_text(json.dumps(meta, indent=2, default=str))
    print_summary(tab)
    print(f"Saved {csv}, {p1}, {p2}")
    return tab


def print_summary(tab):
    """Short per-scenario summary: Urgent on time, Urgent action mix, energy shares, saveable."""
    cols = ["method", "U_on", "U_local", "U_top_server", "E_U/msg", "E_share_U", "E_share_I+A",
            "lateU_save_now", "lateU_save_empty"]
    for sc in SCENARIOS:
        g = tab[tab["scenario"] == sc]
        if g.empty:
            continue
        lines = []
        for m in dict.fromkeys(g["method"]):
            u = g[(g["method"] == m) & (g["class"] == "Urgent")]
            if u.empty:                                              # no Urgent message (tiny test shifts)
                continue
            u = u.iloc[0]
            ia = g[(g["method"] == m) & g["class"].isin(["Informative", "Alert"])]["energy_share"].sum()
            srv = {n: u[f"share_{n}"] for n in ACTIONS[1:]}
            top = max(srv, key=srv.get)
            lines.append([m, f"{u['on_time']:.3f}", f"{u['share_local']:.2f}", f"{top} {srv[top]:.2f}",
                          f"{u['energy_mean']:.3f}", f"{u['energy_share']:.3f}", f"{ia:.3f}",
                          f"{u['late_saveable_now']:.3f}", f"{u['late_saveable_empty']:.3f}"])
        print(f"\n{sc}")
        print(pd.DataFrame(lines, columns=cols).to_string(index=False))


if __name__ == "__main__":
    main()
