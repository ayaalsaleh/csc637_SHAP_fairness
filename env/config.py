"""Load the YAML config and the calibration files that override it.

Settings (ours, Step 2g, decision D10): a config names its `setting`.
  base : configs/default.yaml (severity_a = 0), outputs in results/ (sensitivity check)
  sev  : configs/sev.yaml (severity-dependent complexity), outputs in results/sev/ (main setting)
  sev_both : the Step 2g sev setting (patients.severity_scope both), kept as a check (Step 2h);
             sev itself has severity_scope offload since Step 2h
results_dir(cfg) gives the output folder of a setting; every script writes there, so the
two settings never share calibration files, logs, runs or summaries. The only shared
file is results/scenario_mix.json: the condition mix depends on the vital signs and HSS
only, not on complexity or latency, so it is the same in both settings.
"""
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CLASSES = ("Informative", "Alert", "Urgent")


def results_dir(cfg=None):
    """Output folder of the config's setting (ours, Step 2g): results/ for base, results/<setting>/ else.
    Reads RESULTS at call time, so tests can point it to a temporary folder."""
    setting = (cfg or {}).get("setting", "base")
    return RESULTS if setting == "base" else RESULTS / setting


def load_config(path=None):
    """Return the config dict, with calibrated values applied if they exist.

    From <results_dir>/latency_calibration.json: l_loc, l_off (D2) and, if present,
    severity_a (D10, fitted by experiments/calibrate_severity.py; the YAML value is a
    placeholder until then). Missing keys default to the base env: setting "base",
    patients.severity_a 0.
    """
    path = Path(path) if path else ROOT / "configs" / "default.yaml"
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg.setdefault("setting", "base")
    cfg["patients"].setdefault("severity_a", 0.0)
    cfg["patients"].setdefault("severity_scope", "both")   # Step 2h (ours): "both" or "offload"
    cfg["config_file"] = str(path)

    lat_file = results_dir(cfg) / "latency_calibration.json"
    if lat_file.exists():
        cal = json.loads(lat_file.read_text())
        cfg["latency"]["l_loc"] = cal["l_loc"]
        cfg["latency"]["l_off"] = cal["l_off"]
        cfg["latency"]["calibrated"] = True
        if "severity_a" in cal:
            cfg["patients"]["severity_a"] = cal["severity_a"]
        # Step 2h (ours): a calibration is valid only for the scope it was fitted with
        if cal.get("severity_scope", "both") != cfg["patients"]["severity_scope"]:
            raise ValueError(f"{lat_file} was fitted with severity_scope "
                             f"{cal.get('severity_scope', 'both')!r}, the config has "
                             f"{cfg['patients']['severity_scope']!r}")
    else:
        cfg["latency"]["calibrated"] = False

    mix_file = RESULTS / "scenario_mix.json"   # shared by all settings (see module docstring)
    cfg["scenario_mix"] = json.loads(mix_file.read_text()) if mix_file.exists() else None
    return cfg
