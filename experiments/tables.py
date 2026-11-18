"""Paper tables as LaTeX (booktabs) from saved result files only (Step 4/5; ours).

  python -m experiments.tables
Writes results/sev/figures/paper/tables/:
  main_results.tex              mean +- std over training seeds, test2, mean over scenarios; best in bold
  main_results_by_scenario.tex  D_U and CTFI (noinv) per scenario
  tests.tex                     Welch t-tests on seed means (D5) vs NG-SAC-M and vs the static penalty,
                                Holm-Bonferroni over the 4 scenarios + overall per (method, reference, metric),
                                as experiments/sgds_stats.py
  sgds_ablation.tex             SGDS variants: CTFI, D_U, MDR, energy/latency ratios, override rate, Holm p vs final
  settings.tex                  settings and hyperparameters with their sources
  tables_index.md               file, data source, caption
Inputs: results/sev/sgds/seed_level_test2_r30_*.csv, sgds/final_tests.csv, sgds/shield_stats_test2_r30_*.csv,
sgds/chosen.json, configs/sev.yaml, results/sev/latency_calibration.json, results/sev/beta_*.json.
Booktabs needs \\usepackage{booktabs} in the paper.
"""
import argparse
import json

import numpy as np
import pandas as pd
import yaml

from experiments.analyze import holm, welch
from experiments.figures import ABL, MAIN, ROOT, SCEN, Missing, Paths, agg, label, nseeds, seed_table

ALSO = ["v1_act_b0.2", "v2_act_b0.2"]          # reward ablations (D15) in the main table, below a rule
HIGHER = {"D_I", "D_A", "D_U", "MDR", "CTFI_noinv", "CTFI_frozen", "CTFI_parity"}   # higher is better
TEST_METRICS = [("D_U", "$D_U$"), ("CTFI_noinv", "CTFI"), ("energy", "Energy"), ("latency", "Latency")]


def tex(s):
    """Escape LaTeX specials in plain text (method names)."""
    return str(s).replace("\\", "\\textbackslash{}").replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")


def fmt(mu, sd, nd=3, bold=False):
    """'0.800 $\\pm$ 0.004' (no std for one seed); bold if best."""
    if np.isnan(mu):
        return "--"
    s = f"{mu:.{nd}f}" + ("" if np.isnan(sd) else f" $\\pm$ {sd:.{nd}f}")
    return f"\\textbf{{{s}}}" if bold else s


def fmt_p(p):
    if p is None or np.isnan(p):
        return "--"
    s = "$<$0.001" if p < 0.001 else f"{p:.3f}"
    return f"\\textbf{{{s}}}" if p < 0.05 else s


def table(cols, header, rows, caption, lab, note=None, size="\\footnotesize", wide=True):
    env = "table*" if wide else "table"
    out = [f"\\begin{{{env}}}[t]", "\\centering", size, f"\\caption{{{caption}}}", f"\\label{{{lab}}}",
           f"\\begin{{tabular}}{{{cols}}}", "\\toprule", header + " \\\\", "\\midrule"]
    out += [r if r.startswith("\\") else r + " \\\\" for r in rows]
    out += ["\\bottomrule", "\\end{tabular}"]
    if note:
        out += [f"\\\\[2pt]\\parbox{{\\linewidth}}{{\\scriptsize {note}}}"]
    out += [f"\\end{{{env}}}", ""]
    return "\n".join(out)


def best(vals, metric):
    """Index of the best mean (max for rates and CTFI, min for ratios / inversions); ratios: closest to 1 is not
    'best', lower energy/latency is."""
    v = np.array(vals, float)
    if np.all(np.isnan(v)):
        return -1
    return int(np.nanargmax(v) if metric in HIGHER else np.nanargmin(v))


# ---------------------------------------------------------------- tables
def t_main(p, sm):
    ms = [m for m in MAIN + ALSO if m in set(sm["method"])]
    if len(ms) < 2:
        raise Missing("fewer than 2 main methods")
    cols = [("D_I", "$D_I$"), ("D_A", "$D_A$"), ("D_U", "$D_U$"), ("MDR", "MDR"), ("CTFI_noinv", "CTFI"),
            ("inversions", "Inv."), ("energy_ratio", "$E/E_0$"), ("latency_ratio", "$L/L_0$")]
    cell = {c: [agg(sm, m, c) for m in ms] for c, _ in cols}
    bi = {c: best([x[0] for x in cell[c][:len([m for m in ms if m in MAIN])]], c) for c, _ in cols}
    rows = []
    for i, m in enumerate(ms):
        if m == ALSO[0] and i > 0:
            rows.append("\\midrule")
        rows.append(" & ".join([f"{tex(label(m))} ({nseeds(sm, m)})"] +
                               [fmt(*cell[c][i][:2], nd=2 if c == "inversions" else 3, bold=(i == bi[c]))
                                for c, _ in cols]))
    s1 = table("l" + "c" * len(cols), "Method (seeds) & " + " & ".join(h for _, h in cols), rows,
               "Main results on test2 (seeds 200-229, 30 runs per training seed), mean over the four scenarios; "
               "mean $\\pm$ std over training seeds; best of the main methods in bold (higher is better for "
               "$D_k$, MDR, CTFI; lower for inversions and the energy/latency ratios vs NG-SAC-M).",
               "tab:main", note="CTFI under the noinv targets (D17, primary). Priority rule: deterministic, 1 seed. "
               "v1\\_act/v2\\_act: reward ablations of ours\\_act.")
    rows = []
    cs = [(sc, c) for sc in SCEN for c in ("D_U", "CTFI_noinv")]
    cell = {k: [agg(sm, m, k[1], k[0]) for m in ms] for k in cs}
    nmain = len([m for m in ms if m in MAIN])
    bi = {k: best([x[0] for x in cell[k][:nmain]], k[1]) for k in cs}
    for i, m in enumerate(ms):
        if m == ALSO[0] and i > 0:
            rows.append("\\midrule")
        rows.append(" & ".join([tex(label(m))] + [fmt(*cell[k][i][:2], bold=(i == bi[k])) for k in cs]))
    head = (" & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{sc}}}" for sc in SCEN) + " \\\\\n"
            + " ".join(f"\\cmidrule(lr){{{2 + 2 * j}-{3 + 2 * j}}}" for j in range(4)) + "\nMethod & "
            + " & ".join(["$D_U$ & CTFI"] * 4))
    s2 = table("l" + "c" * 8, head, rows, "Urgent on-time rate and CTFI (noinv) per scenario on test2; mean $\\pm$ "
               "std over training seeds; best of the main methods in bold.", "tab:main_sc", size="\\scriptsize")
    return {"main_results.tex": (s1, "sgds/seed_level_test2_r30_*.csv",
                                 "Main results, mean over scenarios, mean +- std over seeds, best in bold"),
            "main_results_by_scenario.tex": (s2, "sgds/seed_level_test2_r30_*.csv",
                                             "D_U and CTFI (noinv) per scenario")}


def test_rows(sm, methods, refs):
    """Welch t-test on seed means + Holm over the 4 scenarios and 'all' per (method, ref, metric) (D5)."""
    rows = []
    for m in methods:
        for ref in refs:
            if ref == m or ref not in set(sm["method"]):
                continue
            for metric, _ in TEST_METRICS:
                ps, ds = [], []
                for sc in SCEN + ["all"]:
                    a = sm[(sm["method"] == m) & (sm["scenario"] == sc)][metric].values
                    b = sm[(sm["method"] == ref) & (sm["scenario"] == sc)][metric].values
                    ps.append(welch(a, b)[1])
                    ds.append(a.mean() - b.mean() if len(a) and len(b) else np.nan)
                rows.append({"method": m, "vs": ref, "metric": metric, "diff": ds, "p": ps, "p_holm": list(holm(ps))})
    return pd.DataFrame(rows)


def t_tests(p, sm):
    ms = [m for m in MAIN + ALSO if m in set(sm["method"]) and m != "NG-SAC-M" and nseeds(sm, m) >= 2]
    refs = ["NG-SAC-M", "static_penalty_b0.2"]
    d = test_rows(sm, ms, refs)
    if d.empty:
        raise Missing("no method pairs to test")
    rows, last = [], None
    for _, r in d.iterrows():
        key = (r["method"], r["vs"])
        first = last != key
        last = key
        if first and rows:
            rows.append("\\addlinespace[2pt]")
        mlab = f"{tex(label(r['method']))} ({nseeds(sm, r['method'])})" if first else ""
        vlab = tex(label(r["vs"])) if first else ""
        mname = dict(TEST_METRICS)[r["metric"]]
        cells = [f"{dd:+.3f} ({fmt_p(pp)})" if not np.isnan(dd) else "--" for dd, pp in zip(r["diff"], r["p_holm"])]
        rows.append(" & ".join([mlab, vlab, mname] + cells))
    s = table("lllccccc", "Method (seeds) & vs & Metric & " + " & ".join(SCEN) + " & All", rows,
              "Differences of seed means on test2 and Holm-adjusted Welch $p$-values (in parentheses; bold = "
              "$p<0.05$), vs NG-SAC-M and vs the static penalty. Holm over the four scenarios and the overall mean "
              "per method, reference and metric. Energy in mJ, latency in s per message.", "tab:tests",
              size="\\scriptsize",
              note="Welch needs $\\geq$2 seeds per side: the priority rule (1 seed, deterministic) is not tested. The SGDS vs "
              "NG-SAC-M rows match sgds/final\\_tests.csv (family a, p\\_seed\\_holm).")
    return {"tests.tex": (s, "sgds/seed_level_test2_r30_*.csv (Welch + Holm via experiments.analyze)",
                          "Welch + Holm p-values vs NG-SAC-M and vs static penalty")}


def t_ablation(p, sm):
    ms = [m for m in ABL if m in set(sm["method"])]
    if len(ms) < 2:
        raise Missing("fewer than 2 SGDS variants")
    ft = p.sg / "final_tests.csv"
    tests = pd.read_csv(ft) if ft.exists() else None
    fs = sorted(p.sg.glob("shield_stats_test2_r30_*.csv"))
    ss = pd.concat([pd.read_csv(f) for f in fs]).drop_duplicates(["method", "seed"]) if fs else None
    max_sc = {}
    for m in ms:
        for c in ("energy_ratio", "latency_ratio"):
            max_sc[(m, c)] = max(agg(sm, m, c, sc)[0] for sc in SCEN)
    rows = []
    cols = ["CTFI_noinv", "D_U", "MDR"]
    bi = {c: best([agg(sm, m, c)[0] for m in ms], c) for c in cols}
    for i, m in enumerate(ms):
        cells = [f"{tex(label(m))}"] + [fmt(*agg(sm, m, c)[:2], bold=(i == bi[c])) for c in cols]
        cells += [f"{agg(sm, m, 'energy_ratio')[0]:.3f} / {max_sc[(m, 'energy_ratio')]:.3f}",
                  f"{agg(sm, m, 'latency_ratio')[0]:.3f} / {max_sc[(m, 'latency_ratio')]:.3f}"]
        if ss is not None and m in set(ss["method"]):
            q = ss[ss["method"] == m]
            cells.append(f"{(q['overrides'] / q['messages']).mean():.3f}")
        else:
            cells.append("--")
        for metric in ("CTFI_noinv", "D_U"):
            if tests is None or m == "SGDS-final":
                cells.append("--")
                continue
            r = tests[(tests["vs"] == m) & (tests["metric"] == metric) & (tests["scenario"] == "all")]
            cells.append(fmt_p(float(r["p_seed_holm"].iloc[0])) if len(r) else "--")
        rows.append(" & ".join(cells))
    s = table("lccccccccc", "Variant & CTFI & $D_U$ & MDR & $E/E_0$ mean / max & $L/L_0$ mean / max & Override & "
              "$p$ CTFI & $p$ $D_U$", rows,
              "SGDS ablation on test2 (base NG-SAC-M seeds 0-4; mean over scenarios, mean $\\pm$ std over seeds; best "
              "in bold). Energy/latency ratios vs NG-SAC-M: mean over scenarios / worst scenario. Override = share of "
              "messages where the shield replaced the base action. $p$: Holm-adjusted Welch $p$ of final vs the "
              "variant on seed means (sgds/final\\_tests.csv, family c, overall).", "tab:sgds_ablation",
              size="\\scriptsize")
    return {"sgds_ablation.tex": (s, "sgds/seed_level_test2_r30_final.csv, sgds/final_tests.csv, "
                                     "sgds/shield_stats_test2_r30_final.csv", "SGDS ablation")}


def t_settings(p, sm=None):
    cfg_f = ROOT / "configs" / "sev.yaml"
    if not cfg_f.exists():
        raise Missing("missing configs/sev.yaml")
    cfg = yaml.safe_load(cfg_f.read_text(encoding="utf-8"))
    cal_f = p.sev / "latency_calibration.json"
    cal = json.loads(cal_f.read_text()) if cal_f.exists() else {}
    ch = json.loads((p.sg / "chosen.json").read_text())["chosen"] if (p.sg / "chosen.json").exists() else {}

    def beta(meth):
        f = p.sev / f"beta_{meth}.json"
        return json.loads(f.read_text()).get("chosen_beta", "--") if f.exists() else "--"

    def num(x, nd=3):
        return f"{x:.{nd}f}" if isinstance(x, float) else str(x)
    ng, sg = cfg["ngsac"], cfg.get("sgds", {})
    rows = [
        ("Environment", "Shift length $T$ (steps of 1 min)", cfg["shift"]["T"], "[9] Sec. 5.2"),
        ("", "Deadline $\\tau_{max}$ (s)", cfg["shift"]["tau_max"], "[9] Sec. 6.4"),
        ("", "Patients / staff devices / edge servers", f"{cfg['patients']['P']} / {cfg['devices']['N']} / "
                                                         f"{len(cfg['servers']['latency_factor'])}", "plan / [9] Table 5"),
        ("", "Server latency factors $\\lambda_j$", ", ".join(map(str, cfg["servers"]["latency_factor"])), "[9] Sec. 3.4"),
        ("", "Server capacities $c_j$", ", ".join(map(str, cfg["servers"]["capacity"])), "[9] Table 5"),
        ("", "Energy local / server (mJ)", f"{cfg['energy']['e_loc']} / {cfg['energy']['e_server']}", "[9] Table 5"),
        ("", "$l_{loc}$, $l_{off}$ (s), severity $a$", ", ".join(num(cal.get(k, "--")) for k in
                                                              ("l_loc", "l_off", "severity_a")), "calibrated (D2, D10)"),
        ("NG-SAC-M", "Actor / critics / migration net", f"{'-'.join(map(str, ng['actor_hidden']))} / "
                                                        f"2$\\times${'-'.join(map(str, ng['critic_hidden']))} / "
                                                        f"{'-'.join(map(str, ng['mig_hidden']))}", "[9] Sec. 4.4 (D6)"),
        ("", "Learning rate, batch, buffer", f"{ng['lr']}, {ng['batch']}, {ng['buffer']}", "[9] Table 5"),
        ("", "$\\gamma$, $\\tau$, $\\alpha$", f"{ng['gamma']}, {ng['tau']}, {ng['alpha']}", "[9] Table 5"),
        ("", "Nash $\\lambda$, shaping weight", f"{ng['nash_lambda']}, {ng['shaping_w']}", "[9] Eqs. 8-9"),
        ("", "Training episodes (scenario cycle)", ng["episodes"], "[9] Sec. 5.2 (D3)"),
        ("Corrections", "Static penalty weights $w_k$ (I/A/U)", ", ".join(map(str, cfg["static_penalty"]["weights"].values())),
         "plan 13.2 (D4)"),
        ("", "$\\beta$ static penalty / ours\\_act (validation)", f"{beta('static_penalty')} / {beta('ours_act')}",
         "select\\_beta (plan 13)"),
        ("", "$q_k$ window (messages per class)", cfg["act_reward"]["window"], "plan Sec. 3"),
        ("SGDS", "Reservation threshold $\\rho_{min}$", ch.get("rho_min", sg.get("rho_min", "--")), "validation grid (D20)"),
        ("", "Energy / latency budget", f"{ch.get('e_budget', sg.get('e_budget', '--'))} / "
                                        f"{ch.get('l_budget', sg.get('l_budget', '--'))}", "validation grid (D20)"),
        ("", "Safety margin (s), window, min.\\ count", f"{sg.get('margin', '--')}, {sg.get('window', '--')}, "
                                                        f"{sg.get('min_count', '--')}", "fixed (D20)"),
        ("", "Targets of $q_k$", sg.get("trigger", "--"), "D17"),
        ("Evaluation", "Training seeds / eval runs", "0-4 (v2\\_act: 0-2) / 30 per seed (test2: 200-229)", "plan Sec. 3, D15"),
        ("", "Validation seeds", "100-109", "plan Sec. 3"),
    ]
    body = [" & ".join([g, d, tex(v) if "$" not in str(v) and "\\" not in str(v) else str(v), s])
            for g, d, v, s in rows]
    s = table("llll", "Group & Setting & Value & Source", body,
              "Simulation settings and hyperparameters (main setting, configs/sev.yaml) with their sources.",
              "tab:settings", size="\\scriptsize", wide=False)
    return {"settings.tex": (s, "configs/sev.yaml, latency_calibration.json, sgds/chosen.json, beta_*.json",
                             "Settings and hyperparameters with sources")}


TABLES = [t_main, t_tests, t_ablation, t_settings]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sev", help="results folder (default results/sev)")
    ap.add_argument("--out", help="output folder (default <sev>/figures/paper/tables)")
    args = ap.parse_args(argv)
    p = Paths(args.sev, None)
    out = p.out / "tables" if not args.out else __import__("pathlib").Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        sm = seed_table(p)
    except Missing as e:
        sm, why = None, str(e)
    done, skipped = [], []
    for fn in TABLES:
        try:
            if sm is None and fn is not t_settings:
                raise Missing(why)
            res = fn(p, sm)
        except Missing as e:
            skipped.append((fn.__name__, str(e)))
            print(f"skip {fn.__name__}: {e}")
            continue
        for name, (s, src, cap) in res.items():
            (out / name).write_text(s, encoding="utf-8")
            done.append((name, src, cap))
            print(f"saved {name}")
    lines = ["# Paper tables (LaTeX, booktabs)", "", "Made by `python -m experiments.tables` from saved result files "
             "(paths relative to `results/sev/`).", "", "| File | Data source | Caption |", "| --- | --- | --- |"]
    lines += [f"| {n} | {s} | {c} |" for n, s, c in done]
    lines += ["", "## Skipped", ""] + ([f"- {n}: {w}" for n, w in skipped] or ["- none"])
    (out / "tables_index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return done, skipped


if __name__ == "__main__":
    main()
