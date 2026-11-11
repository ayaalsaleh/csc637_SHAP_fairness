"""Load the YAML config and the calibration files that override it."""
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CLASSES = ("Informative", "Alert", "Urgent")


def load_config(path=None):
    """Return the config dict, with calibrated values applied if they exist."""
    path = Path(path) if path else ROOT / "configs" / "default.yaml"
    with open(path) as f:
        cfg = yaml.safe_load(f)

    lat_file = RESULTS / "latency_calibration.json"
    if lat_file.exists():
        cal = json.loads(lat_file.read_text())
        cfg["latency"]["l_loc"] = cal["l_loc"]
        cfg["latency"]["l_off"] = cal["l_off"]
        cfg["latency"]["calibrated"] = True
    else:
        cfg["latency"]["calibrated"] = False

    mix_file = RESULTS / "scenario_mix.json"
    cfg["scenario_mix"] = json.loads(mix_file.read_text()) if mix_file.exists() else None
    return cfg
