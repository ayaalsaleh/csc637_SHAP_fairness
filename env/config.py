"""Load the YAML config and the calibration files that override it.

results_dir(cfg) gives the output folder of the config's `setting` (results/sev/ for configs/sev.yaml);
calibration files, logs, runs and summaries are written there. results/scenario_mix.json (the patient
condition mix per scenario) depends only on the vital signs and HSS and is stored in results/.
"""
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CLASSES = ("Informative", "Alert", "Urgent")


def rel_path(p):
    """Path as written to result files: relative to the repository root when inside it (forward slashes),
    so the files do not depend on where the repository is."""
    p = Path(p)
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def results_dir(cfg=None):
    """Output folder of the config's setting: results/<setting>/ (results/ for setting "base").
    Reads RESULTS at call time, so tests can point it to a temporary folder."""
    setting = (cfg or {}).get("setting", "base")
    return RESULTS if setting == "base" else RESULTS / setting


def load_config(path=None):
    """Return the config dict, with calibrated values applied if they exist.

    From <results_dir>/latency_calibration.json: l_loc, l_off and severity_a (fitted by
    experiments/calibrate_severity.py; the YAML values are defaults until then).
    Missing keys default to setting "base", patients.severity_a 0, severity_scope "both".
    """
    path = Path(path) if path else ROOT / "configs" / "sev.yaml"
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg.setdefault("setting", "base")
    cfg["patients"].setdefault("severity_a", 0.0)
    cfg["patients"].setdefault("severity_scope", "both")   # "both" or "offload"
    cfg["config_file"] = str(path)

    lat_file = results_dir(cfg) / "latency_calibration.json"
    if lat_file.exists():
        cal = json.loads(lat_file.read_text())
        cfg["latency"]["l_loc"] = cal["l_loc"]
        cfg["latency"]["l_off"] = cal["l_off"]
        cfg["latency"]["calibrated"] = True
        if "severity_a" in cal:
            cfg["patients"]["severity_a"] = cal["severity_a"]
        # a calibration is valid only for the scope it was fitted with
        if cal.get("severity_scope", "both") != cfg["patients"]["severity_scope"]:
            raise ValueError(f"{lat_file} was fitted with severity_scope "
                             f"{cal.get('severity_scope', 'both')!r}, the config has "
                             f"{cfg['patients']['severity_scope']!r}")
    else:
        cfg["latency"]["calibrated"] = False

    mix_file = RESULTS / "scenario_mix.json"   # see module docstring
    cfg["scenario_mix"] = json.loads(mix_file.read_text()) if mix_file.exists() else None
    return cfg
