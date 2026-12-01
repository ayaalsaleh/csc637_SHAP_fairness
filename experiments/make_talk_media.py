"""Presentation media for the talk (no training, no tuning; nothing in env/, agents/, the saved results or the
paper figures is changed). Everything is written to results/sev/figures/talk/.

Input: the message trace behind the shift-trace figure (fig7_shift_trace): NG-SAC-M training seed 0 (frozen),
alone and with SGDS-final, test2 seeds 200-229, results/sev/figures/final/data/trace_seed0_test2.parquet.
If it is missing it is re-created here with the same code path as experiments.sgds_run (--rebuild-trace).

  1. Running example. The trace has no patient data, so the chosen scenario's shifts are replayed once (same
     policies, same seeds) with the message's patient, vital signs, server loads, NG-SAC-M's proposal under SGDS
     and the shield's reservations; the replay must equal the trace row for row. One Urgent message that is late
     under NG-SAC-M and on time under SGDS at the same shift and step is chosen (rule in pick_example).
     -> example_message.json, example_message.txt (5 sentences), data/replay_<scenario>.parquet
  2. Animation of the shift: cumulative Urgent on-time rate, mean over the 30 shifts, both methods, Urgent
     target dashed, shift clock, final values at the end.
     -> urgent_shift.mp4 (1920x1080, 30 fps; needs an ffmpeg binary), urgent_shift.gif, urgent_shift_last.png
  3. Check of the final values against the saved test2 results and against the fig7 series. -> check.json

  python -m experiments.make_talk_media                   # ~1-2 min on a laptop CPU
  python -m experiments.make_talk_media --skip-example    # animation and check only (no replay)
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import animation  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from experiments.plot_main_figures import (INDIGO, INK, INK2, SC_LABEL, SEV, SG, SLATE, STYLE,  # noqa: E402
                                           setup_style, theta_noinv)

OUT = SEV / "figures" / "talk"
TRACE = SEV / "figures" / "final" / "data" / "trace_seed0_test2.parquet"
METHODS = ("NG-SAC-M", "SGDS-final")
T_STEPS = 500                          # messages per shift (configs/sev.yaml shift.T)
HOURS = 8.0                            # time axis as in fig7: the 500 steps drawn over the 8-h shift ([9] Table 13)
LOAD_WINDOW = 10                       # n_j = tasks sent to server j in the last 10 steps (configs/sev.yaml)
TRACE_COLS = ["step", "class", "action", "latency", "energy", "delivered", "on_time"]

# video layout (ours): 1920x1080 px = 19.2 x 10.8 in at 100 dpi; 0.5 s empty axes, 15 s sweep, 2.5 s hold
FPS, DPI_MP4, DPI_GIF, GIF_EVERY = 30, 100, 50, 2      # GIF: 960x540, 15 fps
PRE, SWEEP, HOLD = 15, 450, 75                         # frames -> 540 frames = 18 s


def clock(step):
    """Time in shift as hh:mm on the fig7 time axis (step x 8 h / 500)."""
    m = int(round(step * HOURS * 60 / T_STEPS))
    return f"{m // 60:02d}:{m % 60:02d}"


# ------------------------------------------------------------------------------------------------ replay
class Recorder:
    """Thin wrapper (ours): forwards every runner hook to an SGDSPolicy and records, per message, the message
    itself (env.msg: patient, vital signs, HSS), the class shortfalls q_k before the decision, the base policy's
    proposal a0, the reserved mask (agents/sgds.SGDSPolicy.reserved) and whether the shield changed a0.
    Nothing in the decision is changed: a0 and the mask are read from the calls the policy makes anyway."""

    def __init__(self, pol):
        self.pol, self.mode, self.name, self.rows = pol, pol.mode, pol.name, []
        base, rec = pol.base, self

        class Base:
            def act(_, obs, env=None):
                rec.a0 = int(base.act(obs, env))
                return rec.a0

            def migrate(_, obs):
                return base.migrate(obs)

        pol.base = Base()
        reserved = pol.reserved

        def spy(k, obs):
            rec.res = reserved(k, obs)
            return rec.res

        pol.reserved = spy
        cm = pol.cm

        class Model:
            def __getattr__(_, k):
                return getattr(cm, k)

            def predict(_, obs, migrated):
                out = cm.predict(obs, migrated)
                rec.pred = np.asarray(out[0], float).copy()
                return out

        pol.cm = Model()

    def __getattr__(self, k):
        return getattr(self.pol, k)

    def act(self, obs, env=None):
        m = env.msg
        self.res, self.pred = None, None
        q = {f"q_{k[0]}": self.pol.q(k) for k in ("Informative", "Alert", "Urgent")}
        before = self.pol.stats["overrides"]
        a = self.pol.act(obs, env)
        res = np.zeros(6, bool) if self.res is None else np.asarray(self.res, bool)
        pred = np.full(6, np.nan) if self.pred is None else self.pred
        self.rows.append({"patient_id": m["patient_id"], "hr": m["hr"], "spo2": m["spo2"], "sbp": m["sbp"],
                          "a0": self.a0, "override": self.pol.stats["overrides"] > before,
                          "pred_lat_a0": float(pred[self.a0]), "pred_lat_action": float(pred[a]),
                          **{f"res_s{j}": bool(res[j]) for j in range(1, 6)}, **q})
        return a


def replay(scenarios, runs=30, seed=0):
    """Message logs of NG-SAC-M (shield off) and SGDS-final over `seed`'s frozen NG-SAC-M, test2 seeds, with the
    same code path as experiments.sgds_run (configs/sev.yaml sgds: settings) plus the Recorder fields."""
    from env import load_config
    from env.hospital_env import HospitalEnv
    from experiments.runner import SPLITS, run_shift
    from experiments.sgds_run import CONFIG, load_agent, load_inputs, make_policy, shield_settings

    cfg = load_config(CONFIG)
    inp = load_inputs(cfg)
    st = shield_settings(argparse.Namespace(), cfg)
    base, _ = load_agent(cfg, SEV / "runs" / f"ngsac_m_seed{seed}")
    env = HospitalEnv(cfg, mode="host")
    rows, t0 = [], time.time()
    for variant, label in (("off", "NG-SAC-M"), ("final", "SGDS-final")):
        pol = Recorder(make_policy(base, inp, cfg, variant, **st))
        for sc in scenarios:
            for run, s in enumerate(SPLITS["test2"][:runs]):
                pol.rows = []
                recs = run_shift(env, pol, s, sc)
                for r, x in zip(recs, pol.rows):
                    rows.append({"method": label, "scenario": sc, "run": run, "eval_seed": s,
                                 **{k: r[k] for k in TRACE_COLS}, "hss": r["hss"], "condition": r["condition"],
                                 "failure_reason": r["failure_reason"], "migrated": r["migrated"],
                                 **{f"n_s{j + 1}": float(v) for j, v in enumerate(r["server_load"])}, **x})
            print(f"  replay {label} {', '.join(scenarios)} done ({time.time() - t0:.0f} s)", flush=True)
    return pd.DataFrame(rows), cfg


def rebuild_trace(runs=30, seed=0):
    """Re-create the fig7 trace (all four scenarios; same columns as before)."""
    from experiments.runner import SCENARIOS
    df, _ = replay(SCENARIOS, runs, seed)
    TRACE.parent.mkdir(parents=True, exist_ok=True)
    df[["method", "scenario", "run", "eval_seed", *TRACE_COLS, "override"]].to_parquet(TRACE, index=False)
    print(f"  wrote {rel(TRACE)}")


# ------------------------------------------------------------------------------------------------ example
SELECTION_RULE = (
    "Urgent message present in both runs at the same shift and step (same patient and HSS), delivered late "
    "(timeout) by NG-SAC-M on a server and on time under SGDS; NG-SAC-M proposes the same server in both runs "
    "and SGDS sends the message to a server (not the local fallback), so the slide compares one decision; then "
    "the top 10 % of HSS among these and the largest latency difference (NG-SAC-M - SGDS); ties -> earliest "
    "shift and step.")


def pick_example(rp):
    """One example message (SELECTION_RULE). Returns (row, counts)."""
    a = rp[rp["method"] == "NG-SAC-M"]
    b = rp[rp["method"] == "SGDS-final"]
    j = a.merge(b, on=["run", "step"], suffixes=("_ng", "_sg")).set_index(["run", "step"])
    same = (j["patient_id_ng"] == j["patient_id_sg"]) & np.isclose(j["hss_ng"], j["hss_sg"])
    c = j[same & (j["class_ng"] == "Urgent") & (j["class_sg"] == "Urgent")
          & (j["failure_reason_ng"] == "timeout") & (j["action_ng"] > 0) & j["on_time_sg"]]
    d = c[(c["a0_sg"] == c["action_ng"]) & (c["action_sg"] > 0)].copy()
    counts = {"paired_messages": int(len(j)), "same_message_in_both_runs": int(same.sum()),
              "urgent_late_vs_on_time": int(len(c)), "same_proposal_and_sgds_on_a_server": int(len(d))}
    if d.empty:
        return None, counts
    d["gap"] = d["latency_ng"] - d["latency_sg"]
    top = d[d["hss_ng"] >= d["hss_ng"].quantile(0.9)]
    counts["top10pct_hss"] = int(len(top))
    best = top.sort_values(["gap", "run", "step"], ascending=[False, True, True], kind="mergesort").iloc[0]
    return best, counts


def describe_example(rp, best, cfg, scenario):
    """example_message.json fields and the five slide sentences."""
    run, step = best.name
    cap = np.array(cfg["servers"]["capacity"], float)
    tau = float(cfg["shift"]["tau_max"])

    def server(a, sfx):
        if a == 0:
            return {"action": 0, "where": "local (staff device)"}
        n = float(best[f"n_s{a}_{sfx}"])
        return {"action": int(a), "where": f"server {a}", "server_load_tasks": n, "server_capacity": int(cap[a - 1]),
                "server_load_ratio": round(n / cap[a - 1], 3)}

    sg = rp[(rp["method"] == "SGDS-final") & (rp["run"] == run)].set_index("step")
    a_sg, a0 = int(best["action_sg"]), int(best["a0_sg"])
    # reservation (agents/sgds.py step 2): lower-class messages in the load window before this one for which the
    # server SGDS used was closed, and those among them that NG-SAC-M had proposed to send there (redirected)
    win = sg.loc[max(0, step - LOAD_WINDOW): step - 1]
    win = win[win["class"] != "Urgent"]
    if a_sg > 0:
        closed = win[win[f"res_s{a_sg}"]]
        redirected = closed[(closed["a0"] == a_sg) & (closed["action"] != a_sg)]
        n_closed, n_redir = int(len(closed)), int(len(redirected))
    else:
        n_closed = n_redir = 0
    ng_srv, sg_srv = server(int(best["action_ng"]), "ng"), server(a_sg, "sg")
    ex = {
        "scenario": scenario, "shift_run": int(run), "eval_seed": int(best["eval_seed_ng"]), "step": int(step),
        "time_in_shift": clock(step), "patient_id": int(best["patient_id_ng"]),
        "condition": best["condition_ng"], "class": "Urgent",
        "vital_signs": {"HR_bpm": round(float(best["hr_ng"]), 1), "SpO2_pct": round(float(best["spo2_ng"]), 1),
                        "SBP_mmHg": round(float(best["sbp_ng"]), 1)},
        "HSS": round(float(best["hss_ng"]), 3), "tau_max_s": tau,
        "NG-SAC-M": {**ng_srv, "latency_s": round(float(best["latency_ng"]), 3), "on_time": bool(best["on_time_ng"])},
        "SGDS": {**sg_srv, "latency_s": round(float(best["latency_sg"]), 3), "on_time": bool(best["on_time_sg"]),
                 "ngsac_m_proposal_in_this_state": int(a0), "overrode": bool(best["override_sg"]),
                 "predicted_latency_of_proposal_s": round(float(best["pred_lat_a0_sg"]), 3),
                 "predicted_latency_of_action_s": round(float(best["pred_lat_action_sg"]), 3),
                 "q_U_before_decision": round(float(best["q_U_sg"]), 3),
                 "reservation": {"window_steps": LOAD_WINDOW, "server": a_sg if a_sg > 0 else None,
                                 "lower_class_messages_server_closed_to": n_closed,
                                 "lower_class_messages_redirected_from_it": n_redir},
                 "reserved_for_urgent": n_closed > 0},
        "selection_rule": SELECTION_RULE,
        "notes": "server_load_tasks = tasks sent to that server in the last 10 steps (n_j, configs/sev.yaml "
                 "load_window), seen just before this message; time_in_shift on the fig7 axis (500 steps = 8 h).",
        "source": "NG-SAC-M training seed 0 (frozen), alone and with SGDS-final, test2; replay of the "
                  "fig7 trace (experiments.make_talk_media)",
    }
    sc_txt = SC_LABEL[scenario].lower()
    v = ex["vital_signs"]
    ng, sgd = ex["NG-SAC-M"], ex["SGDS"]

    # speed rank of each server from its latency factor lambda_j ([9] Sec. 3.4; smaller = faster)
    lam = np.asarray(cfg["servers"]["latency_factor"], float)
    rank = {int(j) + 1: r for r, j in enumerate(np.argsort(lam, kind="stable"))}
    speed = ["the fastest", "the second fastest", "the middle", "the second slowest", "the slowest"]

    def tasks(n):
        return f"{n:.0f} task{'' if n == 1 else 's'}"

    def srv(a):
        return f"server {a}, {speed[rank[a]]} of the five edge servers" if a > 0 else "the staff device (local)"

    p = sgd["predicted_latency_of_proposal_s"]
    again = " again" if a0 == ng["action"] else ""
    if sgd["overrode"]:
        s4 = (f"In the same shift at the same minute, NG-SAC-M proposes {'server ' + str(a0) if a0 else 'local'}"
              f"{again}; SGDS predicts {p:.2f} s there and moves the message to {srv(a_sg)}, where it arrives "
              f"in {sgd['latency_s']:.2f} s, on time.")
    else:
        s4 = (f"In the same shift at the same minute, SGDS keeps NG-SAC-M's choice, {srv(a_sg)}, and the "
              f"message arrives in {sgd['latency_s']:.2f} s, on time.")
    if n_closed:
        s5 = (f"SGDS had kept server {a_sg} free for Urgent messages: in the 10 minutes before, it closed it to "
              f"{n_closed} lower-priority message{'s' if n_closed != 1 else ''}.")
    elif sgd["q_U_before_decision"] < 1:
        s5 = (f"Urgent messages were at {sgd['q_U_before_decision']:.0%} of their target, so the shield was "
              f"active.")
    else:
        s5 = "Urgent messages were at their target; the shield acted on its deadline prediction alone."
    sentences = [
        f"At {clock(step)} into a {sc_txt} shift, patient {ex['patient_id']} sends an Urgent message: heart "
        f"rate {v['HR_bpm']:.0f} bpm, SpO2 {v['SpO2_pct']:.0f} %, systolic pressure {v['SBP_mmHg']:.0f} mmHg "
        f"(severity score {ex['HSS']:.2f}).",
        f"NG-SAC-M sends it to {srv(ng['action'])} ({tasks(ng['server_load_tasks'])} in the last 10 minutes, "
        f"capacity {ng['server_capacity']}).",
        f"It arrives after {ng['latency_s']:.2f} s, past the {tau:.1f} s clinical deadline.",
        s4,
        s5,
    ]
    ex["slide_sentences"] = sentences
    return ex


# ------------------------------------------------------------------------------------------------ curves
def cumulative(trace, scenario="MassCasualty"):
    """Per method: steps x shifts matrix of the cumulative Urgent on-time share (on time / Urgent messages so far,
    carried forward between Urgent messages; NaN before a shift's first Urgent message) and its mean over shifts.
    The value at the last step is each shift's D_U, so the final mean equals the saved per-shift mean."""
    t = trace[(trace["scenario"] == scenario) & (trace["class"] == "Urgent")]
    out = {}
    for m in METHODS:
        d = t[t["method"] == m]
        runs = sorted(d["run"].unique())
        M = np.full((T_STEPS, len(runs)), np.nan)
        for i, r in enumerate(runs):
            g = d[d["run"] == r].sort_values("step")
            share = np.cumsum(g["on_time"].to_numpy()) / np.arange(1, len(g) + 1)
            s = pd.Series(share, index=g["step"].to_numpy()).reindex(range(T_STEPS)).ffill()
            M[:, i] = s.to_numpy()
        out[m] = {"per_shift": M, "mean": np.nanmean(M, axis=1) if np.isfinite(M).any() else None,
                  "start": int(np.argmax(np.isfinite(M).all(axis=1)))}   # first step every shift has a value
    return out


def fig7_series(trace, scenario="MassCasualty", n_bins=16):
    """The fig7_shift_trace series (Urgent on-time rate per 30-min bin, mean over shifts; same rule as the paper
    figure's code)."""
    t = trace[(trace["scenario"] == scenario) & (trace["class"] == "Urgent")].copy()
    t["bin"] = np.minimum((t["step"].clip(lower=0) * n_bins // T_STEPS).astype(int), n_bins - 1)
    return {m: t[t["method"] == m].groupby(["run", "bin"])["on_time"].mean().unstack().mean().to_numpy()
            for m in METHODS}


# ------------------------------------------------------------------------------------------------ animation
def talk_style():
    """plot_main_figures style (Arial, colours, spines) with sizes for a 1080p slide."""
    setup_style()
    plt.rcParams.update({"font.size": 22, "axes.labelsize": 24, "xtick.labelsize": 21, "ytick.labelsize": 21,
                         "legend.fontsize": 22, "axes.linewidth": 1.4, "xtick.major.width": 1.4,
                         "ytick.major.width": 1.4, "xtick.major.size": 7, "ytick.major.size": 7,
                         "grid.linewidth": 1.0, "xtick.major.pad": 8, "ytick.major.pad": 8})


def build_frames(cur, th, scenario):
    """Figure and an update(frame) function; frames 0..PRE+SWEEP+HOLD-1."""
    fig = plt.figure(figsize=(19.2, 10.8), dpi=DPI_MP4)
    ax = fig.add_axes([0.085, 0.13, 0.70, 0.66])
    hrs = np.arange(T_STEPS) * HOURS / T_STEPS
    ax.set_xlim(0, HOURS)
    ax.set_xticks(range(0, int(HOURS) + 1))
    ax.set_ylim(0.3, 1.0)
    ax.set_yticks(np.arange(0.3, 1.01, 0.1))
    ax.yaxis.grid(True)
    ax.set_xlabel("Time in shift (h)")
    ax.set_ylabel("Urgent on-time rate (cumulative)")
    ax.axhline(th, color=INK, lw=2.0, ls=(0, (3, 2)))
    ax.text(HOURS - 0.08, th + 0.012, f"Urgent target ({th:.2f})", fontsize=21, va="bottom", ha="right",
            color=INK2)
    fig.text(0.085, 0.925, f"{SC_LABEL[scenario]} shift: Urgent messages delivered on time (≤ 0.7 s)",
             fontsize=32, color=INK, ha="left", va="baseline")
    fig.text(0.085, 0.875, "Share of Urgent messages on time since the start of the shift, mean over 30 test "
                           "shifts", fontsize=21, color=INK2, ha="left", va="baseline")
    clk = fig.text(0.965, 0.905, "00:00", fontsize=56, color=INK, ha="right", va="center",
                   fontfamily="Arial", fontweight="bold")
    fig.text(0.965, 0.835, "time in shift", fontsize=19, color=INK2, ha="right", va="center")
    order = ("SGDS-final", "NG-SAC-M")
    h = [Line2D([], [], color=STYLE[m][1], lw=5) for m in order]
    h.append(Line2D([], [], color=INK, lw=2.0, ls=(0, (3, 2))))
    ax.legend(h, [STYLE[m][0] for m in order] + ["Urgent target"], loc="lower left", bbox_to_anchor=(0.0, 0.0),
              ncol=3, handlelength=2.2, columnspacing=2.0, borderaxespad=0.6)
    lines, heads, finals = {}, {}, {}
    for m in METHODS:
        lines[m], = ax.plot([], [], color=STYLE[m][1], lw=5, solid_capstyle="round")
        heads[m], = ax.plot([], [], "o", color=STYLE[m][1], ms=14, mew=0, clip_on=False)
        end = cur[m]["mean"][-1]
        finals[m] = ax.text(HOURS + 0.12, end, f"{STYLE[m][0]}\n{end:.2f}", color=STYLE[m][1], fontsize=26,
                            fontweight="bold", va="center", ha="left", linespacing=1.15, clip_on=False,
                            visible=False)
    start = max(cur[m]["start"] for m in METHODS)

    def update(f):
        step = -1 if f < PRE else min(T_STEPS - 1, int(round((f - PRE) * (T_STEPS - 1) / (SWEEP - 1))))
        for m in METHODS:
            if step >= start:
                x, y = hrs[start: step + 1], cur[m]["mean"][start: step + 1]
                lines[m].set_data(x, y)
                heads[m].set_data([x[-1]], [y[-1]])
            else:
                lines[m].set_data([], [])
                heads[m].set_data([], [])
            finals[m].set_visible(f >= PRE + SWEEP)
        # clock: the end of the last message's minute on the fig7 axis (08:00 at the end of the shift)
        clk.set_text(clock(step + 1) if step >= 0 else "00:00")
        return []

    return fig, update


def rel(p):
    """Path relative to the repository root (for check.json)."""
    return Path(p).relative_to(SEV.parents[1]).as_posix()


def write_media(cur, th, scenario):
    """MP4 (if an ffmpeg binary is found), GIF fallback, last frame as PNG. Returns {name: path or reason}."""
    n = PRE + SWEEP + HOLD
    talk_style()
    fig, update = build_frames(cur, th, scenario)
    res = {}
    ff = shutil.which("ffmpeg")
    if ff is None:
        try:
            import imageio_ffmpeg                 # optional; not in requirements.txt
            ff = imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            ff = None
    if ff:
        plt.rcParams["animation.ffmpeg_path"] = ff
        w = animation.FFMpegWriter(fps=FPS, codec="libx264", bitrate=-1,
                                   extra_args=["-pix_fmt", "yuv420p", "-crf", "18", "-preset", "slow"])
        with w.saving(fig, OUT / "urgent_shift.mp4", dpi=DPI_MP4):
            for f in range(n):
                update(f)
                w.grab_frame()
        res["mp4"] = rel(OUT / "urgent_shift.mp4")
    else:
        res["mp4"] = ("skipped: no ffmpeg binary (PATH or the imageio-ffmpeg package); "
                      "python -m pip install imageio-ffmpeg, then rerun with --skip-example")
        print(f"  MP4 {res['mp4']}")
    w = animation.PillowWriter(fps=FPS // GIF_EVERY)
    with w.saving(fig, OUT / "urgent_shift.gif", dpi=DPI_GIF):
        for f in list(range(0, n, GIF_EVERY)) + [n - 1]:
            update(f)
            w.grab_frame()
    res["gif"] = rel(OUT / "urgent_shift.gif")
    update(n - 1)
    fig.savefig(OUT / "urgent_shift_last.png", dpi=DPI_MP4)
    res["png"] = rel(OUT / "urgent_shift_last.png")
    plt.close(fig)
    return res


# ------------------------------------------------------------------------------------------------ check
def check_values(trace, cur, scenario, seed=0):
    """Final cumulative values vs the saved test2 files (same base seed and shifts) and vs the fig7 series."""
    pr = pd.read_csv(SG / "per_run_test2_r30_final.csv")
    pr = pr[(pr["seed"] == seed) & (pr["scenario"] == scenario)]
    sl = pd.read_csv(SG / "seed_level_test2_r30_final.csv")
    sl = sl[(sl["seed"] == seed) & (sl["scenario"] == scenario)].set_index("method")
    bs = pd.read_csv(SG / "summary_by_scenario_test2_r30_final.csv")
    bs = bs[bs["scenario"] == scenario].set_index("method")
    f7 = fig7_series(trace, scenario)
    t = trace[trace["scenario"] == scenario]
    per_shift = (t[t["class"] == "Urgent"].groupby(["method", "run"])["on_time"].mean().rename("D_U_trace")
                 .reset_index().merge(pr[["method", "run", "D_U"]], on=["method", "run"]))
    out = {"scenario": scenario, "base_seed": seed, "shifts": int(t["run"].nunique()), "methods": {}}
    for m in METHODS:
        final = float(cur[m]["mean"][-1])
        saved = float(pr.loc[pr["method"] == m, "D_U"].mean())
        out["methods"][m] = {
            "animation_final": final,
            "saved_per_run_mean (per_run_test2_r30_final.csv, seed 0)": saved,
            "saved_seed_level (seed_level_test2_r30_final.csv, seed 0)": float(sl.loc[m, "D_U"]),
            "diff_animation_vs_saved": final - saved,
            "fig7_last_30min_bin": float(f7[m][-1]),
            "fig7_mean_of_16_bins": float(np.mean(f7[m])),
            "fig7_bins": [round(float(v), 4) for v in f7[m]],
            "five_seed_mean (summary_by_scenario_test2_r30_final.csv)": float(bs.loc[m, "D_U"]),
        }
    out["max_abs_diff_per_shift_D_U_trace_vs_saved"] = float((per_shift["D_U_trace"] - per_shift["D_U"]).abs().max())
    out["n_shift_pairs_compared"] = int(len(per_shift))
    return out


def check_replay(rp, trace, scenario):
    """The replay must give the trace's messages exactly (same decisions, latencies, outcomes)."""
    t = trace[trace["scenario"] == scenario].sort_values(["method", "run", "step"]).reset_index(drop=True)
    r = rp.sort_values(["method", "run", "step"]).reset_index(drop=True)
    cols = ["method", "run", "step", "class", "action", "delivered", "on_time", "override"]
    same = len(t) == len(r) and all((t[c].to_numpy() == r[c].to_numpy()).all() for c in cols)
    lat = float(np.nanmax(np.abs(t["latency"].to_numpy() - r["latency"].to_numpy()))) if len(t) == len(r) else None
    return {"rows": int(len(r)), "identical_decisions_and_outcomes": bool(same), "max_abs_latency_diff": lat}


# ------------------------------------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scenario", default="MassCasualty")
    ap.add_argument("--skip-example", action="store_true", help="no replay; animation and check only")
    ap.add_argument("--rebuild-trace", action="store_true", help="re-create the fig7 trace (~4-5 min)")
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.rebuild_trace or not TRACE.exists():
        rebuild_trace()
    trace = pd.read_parquet(TRACE)
    th = theta_noinv()[args.scenario]["Urgent"]
    log = {}

    if not args.skip_example:
        rp, cfg = replay([args.scenario])
        (OUT / "data").mkdir(exist_ok=True)
        rp.to_parquet(OUT / "data" / f"replay_{args.scenario}.parquet", index=False)
        log["replay_vs_trace"] = check_replay(rp, trace, args.scenario)
        print(f"  replay vs trace: {log['replay_vs_trace']}")
        best, log["example_candidates"] = pick_example(rp)
        if best is None:
            print(f"  no candidate in {args.scenario}; try --scenario COVIDWave")
        else:
            ex = describe_example(rp, best, cfg, args.scenario)
            ex["candidates"] = log["example_candidates"]
            (OUT / "example_message.json").write_text(json.dumps(ex, indent=2))
            (OUT / "example_message.txt").write_text("\n".join(ex["slide_sentences"]) + "\n", encoding="utf-8")
            print("\nRunning example (5 sentences):")
            for s in ex["slide_sentences"]:
                print(f"  {s}")
            print()

    cur = cumulative(trace, args.scenario)
    log["media"] = write_media(cur, th, args.scenario)
    chk = check_values(trace, cur, args.scenario)
    chk["urgent_target_noinv"] = th
    chk["curve_starts_at_step"] = max(cur[m]["start"] for m in METHODS)
    old = json.loads((OUT / "check.json").read_text()) if (OUT / "check.json").exists() else {}
    if old.get("scenario") == args.scenario:       # --skip-example keeps the earlier replay check
        chk.update({k: old[k] for k in ("replay_vs_trace", "example_candidates") if k in old})
    chk.update(log)
    (OUT / "check.json").write_text(json.dumps(chk, indent=2))
    for m, d in chk["methods"].items():
        print(f"  {m:11s} final {d['animation_final']:.4f}  "
              f"saved {d['saved_per_run_mean (per_run_test2_r30_final.csv, seed 0)']:.4f}  "
              f"fig7 last bin {d['fig7_last_30min_bin']:.4f}  "
              f"5-seed {d['five_seed_mean (summary_by_scenario_test2_r30_final.csv)']:.4f}")
    print(f"  per-shift D_U trace vs saved: max |diff| = {chk['max_abs_diff_per_shift_D_U_trace_vs_saved']:.2g} "
          f"over {chk['n_shift_pairs_compared']} shifts")


if __name__ == "__main__":
    main()
