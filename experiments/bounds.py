"""Diagnostic upper bounds on Urgent on-time delivery, test2 split (ours, Nov 16; diagnostic only).

Nothing here is a method: no bound is used for theta, kappa, beta or a test. env/ and fairness/ are
not changed; the shift model below re-implements the env's latency and energy formulas
(env/hospital_env.py step(), env/servers.py; [9] Eqs. 3, 5, Table 5, D9, D10 offload scope) and
checks itself by replaying the reference actions and comparing with the logged latency, on_time
and energy ("replay_mismatch" in bounds.json).

Fixed shift (full knowledge): one test2 shift = the message stream and host trajectory of a
REFERENCE run (default NG-SAC-M seed 0, its <ref>_<scenario>_test2.parquet logs): class,
complexity, host device (cpu), migrations and their delay/energy, dead and low-connectivity steps.
These are held fixed; only the 6-way action per message is optimised. In the real env the actions
also change device storage, hence later migrations and the random stream, so the bounds are exact
for this fixed trajectory and approximate for the env (ours: the only way to define one shift).

Parts (--parts):
  quick  (b) share of messages of each class that are on time if sent to an EMPTY server (load 0)
         or processed locally, the better of the two; congestion ignored -> upper bound on D_k of any
         policy on the fixed shift. No energy (NaN).
  ref    the reference actions replayed in the shift model (= the reference run; model check).
  efr    (c) earliest-finish rule replayed on the fixed shift (same rule as agents.rules.EarliestFinish).
  milp   (a) MILP optimum (scipy.optimize.milp / HiGHS, --time-limit s per shift), twice:
         "milp" unconstrained, "milp_e110" with total energy <= 1.10 x the reference run's energy on
         that shift. Objective: maximise on-time Urgent; Alert and Informative on-time get weight
         1 / (T + 1) each, so they only break ties (one Urgent message outweighs all of them).
         Reported per shift: D_k and energy of the solution (replayed in the shift model), the
         MILP status, mip_gap (HiGHS, whole objective), U_ub = floor of the dual bound (upper bound
         on the on-time Urgent count) and gap_U = (U_ub - U_found) / U_ub. If the time limit ends
         without a MILP solution better than a known feasible one, the reported solution is the
         best of the reference actions, the earliest-finish rule and an Urgent-first greedy
         (Urgent earliest finish, others cheapest energy) within the budget (column "source" = ref /
         efr / ufirst; n_not_milp in the summary). U_ub of milp_e110 = min(its dual bound, the
         unconstrained U_ub), since the unconstrained problem is a relaxation.
  efenv  (c) earliest-finish rule run in the real env on the test2 seeds (host mode, migration only
         when the env forces it); logs earliest_finish_seed0_<scenario>_test2.parquet.

MILP (per shift, T steps, servers j = 1..5, load window W = 10):
  x[t,a] in {0,1}, sum_a x[t,a] = 1                          action of message t
  n[t,j] = sum_{s=t-W}^{t-1} x[s,j]                          load seen by message t (env: last 10 steps)
  u[t,j] in {0,1}, u <= x[t,j], n[t,j] + (W - nmax[t,j]) u[t,j] <= W
        nmax[t,j] = largest n with latency(j, c_t, n) + mig_t < tau_max (latency increases with n)
  local on time: x[t,0] if l_loc c_loc,t / cpu_t + mig_t < tau_max (host alive and connected)
  energy (milp_e110 only): server energy e_server (1 + 0.2 n) linearised with z[t,j] >= n[t,j] - W (1 - x[t,j]),
        z >= 0; sum (const_ta x[t,a]) + 0.2 e_server sum z <= 1.10 E_ref(shift).

Run (after the reference test2 logs exist):
  python -m experiments.evaluate --config configs/sev.yaml --run results/sev/runs/ngsac_m_seed0 --split test2
  python -m experiments.bounds --config configs/sev.yaml --parts quick ref efr efenv
  python -m experiments.bounds --config configs/sev.yaml --parts milp --shifts 10 --resume
Outputs in <results>/bounds/: bounds_shifts.csv (one row per part, scenario, shift; appended, so
--resume skips finished shifts), bounds_summary.csv (mean per part and scenario), bounds.json.
"""
import argparse
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

from env import load_config
from env.config import CLASSES, results_dir
from experiments.runner import SCENARIOS, SPLITS, evaluate, log_name

PARTS = ("quick", "ref", "efr", "milp", "efenv")
COLUMNS = ["part", "scenario", "run", "eval_seed", "D_I", "D_A", "D_U", "energy", "energy_budget",
           "source", "status", "seconds", "mip_gap", "U_found", "U_ub", "n_U", "gap_U"]
LOG_COLS = ["run", "eval_seed", "step", "class", "complexity", "complexity_local", "host_id",
            "host_type", "migrated", "action", "server_load", "latency", "energy", "delivered",
            "on_time", "failure_reason", "s_host_battery", "s_host_connectivity"]


# ---------------------------------------------------------------- shift model
class Shift:
    """One fixed test2 shift from a reference run's log (module doc). Arrays have length T."""

    def __init__(self, df, cfg):
        df = df.sort_values("step").reset_index(drop=True)
        self.cfg, self.df = cfg, df
        sv, lat = cfg["servers"], cfg["latency"]
        self.lam, self.cap = np.array(sv["latency_factor"], float), np.array(sv["capacity"], float)
        self.k, self.W, self.S = sv["congestion"], int(sv["load_window"]), len(sv["latency_factor"])
        self.l_loc, self.l_off, self.tau = lat["l_loc"], lat["l_off"], cfg["shift"]["tau_max"]
        self.e_loc, self.e_srv = cfg["energy"]["e_loc"], cfg["energy"]["e_server"]
        self.bypass = not cfg["devices"].get("dead_device_drops_offloaded", True)   # D9
        self.T = len(df)
        self.cls = df["class"].to_numpy()
        self.c, self.c_loc = df["complexity"].to_numpy(float), df["complexity_local"].to_numpy(float)
        cpu = {t: v["cpu"] for t, v in cfg["devices"]["types"].items()}
        self.no_host = df["host_id"].to_numpy() == -1
        self.cpu = np.array([cpu.get(t, np.nan) for t in df["host_type"]], float)
        self.dead = self.no_host | (df["s_host_battery"].to_numpy() <= 0.0)
        reason = df["failure_reason"].to_numpy()
        conn_low = df["s_host_connectivity"].to_numpy() * 100 < cfg["devices"]["weak"]["conn_below"]
        # logged reason first; the observed connectivity only where the log says "dead" (not checked)
        self.conn_fail = ~self.no_host & np.where(reason == "connectivity", True,
                                                  np.where(reason == "dead", conn_low, False))
        mig = df["migrated"].to_numpy(bool)
        self.mig_e = np.where(mig, cfg["migration"]["e_mig"], 0.0)
        self.mig_lat = np.zeros(self.T)
        loads = np.array(df["server_load"].tolist(), float)
        a_ref = df["action"].to_numpy(int)
        lat_ref = df["latency"].to_numpy(float)
        for t in np.flatnonzero(mig):
            base = (self.local_lat(t) if a_ref[t] == 0 else self.server_lat(t, a_ref[t] - 1, loads[t, a_ref[t] - 1]))
            self.mig_lat[t] = (lat_ref[t] - base if np.isfinite(lat_ref[t]) and np.isfinite(base)
                               else float(np.mean(cfg["migration"]["t_mig"])))
        self.a_ref = a_ref

    def local_lat(self, t):
        return self.l_loc * self.c_loc[t] / self.cpu[t] if not self.no_host[t] else np.inf

    def server_lat(self, t, j, n):
        """env/servers.py latency(): l_off c lam_j (1 + k n) + queueing (n - cap + 1) l_off lam_j if n >= cap."""
        lat = self.l_off * self.c[t] * self.lam[j] * (1 + self.k * n)
        return lat + ((n - self.cap[j] + 1) * self.l_off * self.lam[j] if n >= self.cap[j] else 0.0)

    def drop_local(self, t):
        return bool(self.dead[t])

    def drop_server(self, t):
        return bool(self.dead[t] and not self.bypass)

    def nmax(self, t, j):
        """Largest load n in 0..W with an on-time offload to j; -1 if none (or not deliverable)."""
        if self.conn_fail[t] or self.drop_server(t):
            return -1
        best = -1
        for n in range(self.W + 1):
            if self.server_lat(t, j, n) + self.mig_lat[t] < self.tau:
                best = n
            else:
                break
        return best

    def local_on_time(self, t):
        return (not self.drop_local(t) and not self.conn_fail[t]
                and self.local_lat(t) + self.mig_lat[t] < self.tau)

    def replay(self, actions):
        """Latency, on_time, energy per message for an action sequence (env step() logic)."""
        hist, load = deque(maxlen=self.W), np.zeros(self.S)
        lat, on, en = np.full(self.T, np.nan), np.zeros(self.T, bool), np.zeros(self.T)
        for t, a in enumerate(actions):
            sent = None
            if a == 0 and not self.drop_local(t):
                lat[t] = self.local_lat(t) + self.mig_lat[t]
                en[t] = self.e_loc + self.mig_e[t]
            elif a > 0 and not self.drop_server(t):
                j = a - 1
                lat[t] = self.server_lat(t, j, load[j]) + self.mig_lat[t]
                en[t] = self.e_srv * (1 + self.k * load[j]) + self.mig_e[t]
                sent = j
            on[t] = np.isfinite(lat[t]) and not self.conn_fail[t] and lat[t] < self.tau
            v = np.zeros(self.S)
            if sent is not None:
                v[sent] = 1
            hist.append(v)
            load = np.sum(hist, axis=0)
        return lat, on, en

    def check(self):
        """Replay of the reference actions vs the log: number of messages that differ."""
        lat, on, en = self.replay(self.a_ref)
        lr, er = self.df["latency"].to_numpy(float), self.df["energy"].to_numpy(float)
        bad_lat = ~((np.isnan(lat) & np.isnan(lr)) | np.isclose(lat, lr, atol=1e-9))
        bad = bad_lat | (on != self.df["on_time"].to_numpy(bool)) | ~np.isclose(en, er, atol=1e-9)
        return int(bad.sum())

    def rates(self, on, en):
        d = {f"D_{k[0]}": float(on[self.cls == k].mean()) if (self.cls == k).any() else np.nan
             for k in CLASSES}
        return {**d, "energy": float(np.mean(en)) if en is not None else np.nan}

    # ------------------------------------------------------------ parts
    def quick(self):
        """(b) on time on an empty server (n = 0) or locally, the better option per message."""
        on = np.array([self.local_on_time(t) or any(self.nmax(t, j) >= 0 for j in range(self.S))
                       for t in range(self.T)])
        return self.rates(on, None)

    def earliest_finish(self):
        """(c) earliest-finish rule on the fixed shift (agents.rules.EarliestFinish's rule)."""
        hist, load, acts = deque(maxlen=self.W), np.zeros(self.S), []
        for t in range(self.T):
            opts = [self.local_lat(t) if not self.drop_local(t) else np.inf]
            opts += [self.server_lat(t, j, load[j]) for j in range(self.S)]
            a = int(np.argmin(opts))
            acts.append(a)
            v = np.zeros(self.S)
            if a > 0 and not self.drop_server(t):
                v[a - 1] = 1
            hist.append(v)
            load = np.sum(hist, axis=0)
        return np.array(acts)

    def urgent_first(self):
        """Feasible candidate for milp_e110 (ours): every message takes the cheapest option in energy
        (env energy formulas); an Urgent message the cheapest among its on-time options, if any."""
        hist, load, acts = deque(maxlen=self.W), np.zeros(self.S), []
        for t in range(self.T):
            energy = np.array([self.e_loc] + [self.e_srv * (1 + self.k * load[j]) for j in range(self.S)])
            if self.cls[t] == "Urgent" and not self.conn_fail[t]:
                lat = np.array([self.local_lat(t) if not self.drop_local(t) else np.inf]
                               + [self.server_lat(t, j, load[j]) if not self.drop_server(t) else np.inf
                                  for j in range(self.S)]) + self.mig_lat[t]
                energy = np.where(lat < self.tau, energy, energy + 1e6)   # on-time options first
            a = int(np.argmin(energy))
            acts.append(a)
            v = np.zeros(self.S)
            if a > 0 and not self.drop_server(t):
                v[a - 1] = 1
            hist.append(v)
            load = np.sum(hist, axis=0)
        return np.array(acts)

    def milp(self, budget=None, time_limit=60.0):
        """(a) MILP (module doc). Returns (actions, info dict)."""
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import coo_matrix
        T, S, W = self.T, self.S, self.W
        nA = S + 1
        ix = lambda t, a: t * nA + a                              # noqa: E731
        iu = lambda t, j: T * nA + t * S + j                      # noqa: E731
        use_z = budget is not None
        iz = lambda t, j: T * nA + T * S + t * S + j              # noqa: E731
        nv = T * nA + T * S + (T * S if use_z else 0)
        eps = 1.0 / (T + 1)
        w = np.where(self.cls == "Urgent", 1.0, eps)
        cost = np.zeros(nv)
        lo, hi = np.zeros(nv), np.ones(nv)
        if use_z:
            hi[T * nA + T * S:] = W
        nm = np.array([[self.nmax(t, j) for j in range(S)] for t in range(T)])
        for t in range(T):
            if self.local_on_time(t):
                cost[ix(t, 0)] = -w[t]
            for j in range(S):
                cost[iu(t, j)] = -w[t]
                if nm[t, j] < 0:
                    hi[iu(t, j)] = 0.0
            if self.drop_server(t):                                # every action is a drop: fix local
                lo[ix(t, 0)] = 1.0
        rows, cols, vals, lb, ub = [], [], [], [], []
        r = 0

        def add(entries, lower, upper):
            nonlocal r
            for c_, v_ in entries:
                rows.append(r)
                cols.append(c_)
                vals.append(v_)
            lb.append(lower)
            ub.append(upper)
            r += 1

        for t in range(T):
            add([(ix(t, a), 1.0) for a in range(nA)], 1.0, 1.0)
            window = range(max(0, t - W), t)
            for j in range(S):
                if hi[iu(t, j)] > 0:
                    add([(iu(t, j), 1.0), (ix(t, j + 1), -1.0)], -np.inf, 0.0)
                    if nm[t, j] < min(W, t):                       # else the load can never exceed nmax
                        add([(ix(s, j + 1), 1.0) for s in window] + [(iu(t, j), float(W - nm[t, j]))],
                            -np.inf, float(W))
                m = min(W, t)                                      # n[t,j] <= min(W, t): tighter big-M
                if use_z and m > 0:                                # z >= n - m (1 - x)
                    add([(ix(s, j + 1), 1.0) for s in window] + [(ix(t, j + 1), float(m)), (iz(t, j), -1.0)],
                        -np.inf, float(m))
        if use_z:
            e_row = []
            for t in range(T):
                e_row.append((ix(t, 0), 0.0 if self.drop_local(t) else self.e_loc + self.mig_e[t]))
                for j in range(S):
                    e_row.append((ix(t, j + 1), 0.0 if self.drop_server(t) else self.e_srv + self.mig_e[t]))
                    e_row.append((iz(t, j), self.e_srv * self.k))
            add(e_row, -np.inf, float(budget))
        A = coo_matrix((vals, (rows, cols)), shape=(r, nv)).tocsr()
        integrality = np.ones(nv)
        if use_z:
            integrality[T * nA + T * S:] = 0                       # z continuous (integral at optimum)
        t0 = time.time()
        res = milp(cost, constraints=LinearConstraint(A, lb, ub), integrality=integrality,
                   bounds=Bounds(lo, hi), options={"time_limit": float(time_limit), "disp": False})
        gap, dual = getattr(res, "mip_gap", None), getattr(res, "mip_dual_bound", None)
        info = {"status": int(res.status), "message": str(res.message), "seconds": time.time() - t0,
                "mip_gap": float(gap) if gap is not None else np.nan,
                # the secondary terms sum to < 1, so floor(-dual) bounds the on-time Urgent count
                "U_ub": int(np.floor(-dual + 1e-6)) if dual is not None and np.isfinite(dual) else np.nan}
        if res.x is None:
            return None, info
        acts = res.x[: T * nA].reshape(T, nA).argmax(1)
        return acts, info


# ---------------------------------------------------------------- driver
def ref_logs(logdir, ref, scenario):
    p = Path(logdir) / log_name(ref, scenario, "test2")
    if not p.exists():
        raise SystemExit(f"no {p}; evaluate the reference run on test2 first:\n  python -m experiments.evaluate "
                         f"--config configs/sev.yaml --run results/sev/runs/{ref} --split test2")
    return pd.read_parquet(p, columns=LOG_COLS)


def run_ef_env(cfg, scenarios, seeds, logdir):
    """(c) earliest-finish rule in the real env (test2 seeds); logs like the other rules (seed 0)."""
    from agents.rules import EarliestFinish
    from fairness import summarize
    logs = evaluate(EarliestFinish(), scenarios=scenarios, seeds=seeds, cfg=cfg)
    for sc, g in logs.groupby("scenario"):
        g.to_parquet(Path(logdir) / log_name("earliest_finish_seed0", sc, "test2"), index=False)
    per_run = summarize(logs)
    return [{"part": "efenv", "scenario": r["scenario"], "run": int(r["run"]),
             "eval_seed": int(seeds[int(r["run"])]), "D_I": r["D_I"], "D_A": r["D_A"], "D_U": r["D_U"],
             "energy": r["energy"]} for _, r in per_run.iterrows()]


def main(argv=None, cfg=None, res_dir=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/sev.yaml", help="default: the main (sev) setting")
    ap.add_argument("--ref", default="ngsac_m_seed0", help="reference run whose test2 shifts are fixed")
    ap.add_argument("--parts", nargs="+", default=list(PARTS), choices=list(PARTS))
    ap.add_argument("--shifts", type=int, default=None, help="first N test2 shifts per scenario (default 30)")
    ap.add_argument("--scenarios", nargs="+", default=list(SCENARIOS), choices=list(SCENARIOS))
    ap.add_argument("--time-limit", type=float, default=60.0, help="HiGHS time limit per MILP (s)")
    ap.add_argument("--energy-factor", type=float, default=1.10, help="milp_e110 budget x reference energy")
    ap.add_argument("--resume", action="store_true", help="skip (part, scenario, run) rows already saved")
    args = ap.parse_args(argv)
    cfg = cfg or load_config(args.config)
    res_dir = Path(res_dir) if res_dir else results_dir(cfg)
    logdir, out = res_dir / "logs", res_dir / "bounds"
    out.mkdir(parents=True, exist_ok=True)
    shifts_csv = out / "bounds_shifts.csv"
    old = pd.read_csv(shifts_csv) if shifts_csv.exists() else pd.DataFrame()
    if not args.resume and shifts_csv.exists():
        old = old[~old["part"].isin([p for p in args.parts] + (["milp_e110"] if "milp" in args.parts else []))]
        old.to_csv(shifts_csv, index=False)
    done = set(zip(old["part"], old["scenario"], old["run"])) if len(old) else set()
    seeds = SPLITS["test2"][: args.shifts]
    meta_path = out / "bounds.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta.update({"ref": args.ref, "split": "test2", "shifts_per_scenario": len(seeds),
                 "time_limit_s": args.time_limit, "energy_factor": args.energy_factor,
                 "secondary_weight": "1 / (T + 1) for Alert and Informative on-time (tie-break)",
                 "note": "diagnostic only; fixed message stream and host trajectory of the reference run"})
    meta.setdefault("replay_mismatch", {})

    def save(row):
        pd.DataFrame([row]).reindex(columns=COLUMNS).to_csv(shifts_csv, mode="a",
                                                            header=not shifts_csv.exists(), index=False)

    if "efenv" in args.parts:
        print(f"earliest-finish rule in the env, {len(seeds)} test2 shifts x {len(args.scenarios)} scenarios")
        for row in run_ef_env(cfg, args.scenarios, seeds, logdir):
            if (row["part"], row["scenario"], row["run"]) not in done:
                save(row)
    model_parts = [p for p in args.parts if p != "efenv"]
    for sc in args.scenarios if model_parts else []:
        df = ref_logs(logdir, args.ref, sc)
        for run in range(len(seeds)):
            g = df[df["run"] == run]
            if g.empty:
                raise SystemExit(f"{args.ref} {sc} test2: no run {run}")
            sh = Shift(g, cfg)
            meta["replay_mismatch"][f"{sc}|{run}"] = sh.check()
            base = {"scenario": sc, "run": run, "eval_seed": int(g["eval_seed"].iloc[0])}
            e_ref = float(g["energy"].sum())
            if "quick" in model_parts and ("quick", sc, run) not in done:
                save({"part": "quick", **base, **sh.quick()})
            if "ref" in model_parts and ("ref", sc, run) not in done:
                _, on, en = sh.replay(sh.a_ref)
                save({"part": "ref", **base, **sh.rates(on, en)})
            if "efr" in model_parts and ("efr", sc, run) not in done:
                _, on, en = sh.replay(sh.earliest_finish())
                save({"part": "efr", **base, **sh.rates(on, en)})
            if "milp" in model_parts:
                u_ub_free = np.nan                                 # unconstrained bound, also bounds e110
                for part, budget in (("milp", None), ("milp_e110", args.energy_factor * e_ref)):
                    if (part, sc, run) in done:
                        continue
                    acts, info = sh.milp(budget, args.time_limit)
                    if part == "milp":
                        u_ub_free = info["U_ub"]
                    elif np.isfinite(u_ub_free):                   # a relaxation: U_ub(e110) <= U_ub(free)
                        info["U_ub"] = min(info["U_ub"], u_ub_free) if np.isfinite(info["U_ub"]) else u_ub_free
                    row = {"part": part, **base, "status": info["status"], "seconds": info["seconds"],
                           "mip_gap": info["mip_gap"], "U_ub": info["U_ub"],
                           "n_U": int((sh.cls == "Urgent").sum()),
                           "energy_budget": budget / sh.T if budget is not None else np.nan}
                    # the reported solution: the MILP's, or (time limit without a better one) the best
                    # feasible known one, the reference actions or the earliest-finish rule ("source")
                    cands = [("milp", acts)] if acts is not None else []
                    cands += [("ref", sh.a_ref), ("efr", sh.earliest_finish()), ("ufirst", sh.urgent_first())]
                    best = None
                    for src, a in cands:
                        _, on, en = sh.replay(a)
                        if budget is not None and en.sum() > budget + 1e-9:
                            continue
                        n_u = int(on[sh.cls == "Urgent"].sum())
                        if best is None or n_u > best[1]:
                            best = (src, n_u, on, en)
                    src, n_u, on, en = best
                    row.update(sh.rates(on, en), source=src, U_found=n_u,
                               gap_U=(row["U_ub"] - n_u) / row["U_ub"]
                               if np.isfinite(row["U_ub"]) and row["U_ub"] > 0 else np.nan)
                    save(row)
                    print(f"{part:<9s} {sc:<12s} run {run:2d}: D_U {row.get('D_U', np.nan):.3f}  "
                          f"U {row.get('U_found', '-')}/{row['U_ub']} (ub)  gap_U {row.get('gap_U', np.nan):.3f}  "
                          f"energy {row.get('energy', np.nan):.3f}  {info['seconds']:.0f}s", flush=True)
        meta_path.write_text(json.dumps(meta, indent=2))

    allrows = pd.read_csv(shifts_csv)
    cols = ["D_I", "D_A", "D_U", "energy", "energy_budget", "gap_U", "mip_gap", "seconds"]
    grp = allrows.groupby(["part", "scenario"])
    summ = grp[cols].mean()
    summ["gap_U_max"] = grp["gap_U"].max()
    summ["n_shifts"] = grp.size()
    summ["n_not_milp"] = grp["source"].apply(lambda s: int((s.notna() & (s != "milp")).sum()))
    summ = summ.reset_index()
    summ.to_csv(out / "bounds_summary.csv", index=False)
    mism = sum(v > 0 for v in meta["replay_mismatch"].values())
    meta["replay_mismatch_shifts"] = int(mism)
    meta_path.write_text(json.dumps(meta, indent=2))
    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", lambda v: f"{v:.3f}")
    print(summ.to_string(index=False))
    print(f"Replay check: {mism} of {len(meta['replay_mismatch'])} shifts differ from the reference log")
    print(f"Saved {shifts_csv}, {out / 'bounds_summary.csv'}, {meta_path}")
    return summ


if __name__ == "__main__":
    main()
