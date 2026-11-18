"""Deprecated alias: `python -m shap_shield.run ...` runs `python -m experiments.sgds_run ...` (D20; refactor
Nov 18). Outputs now go to results/sev/sgds/; settings come from configs/sev.yaml (sgds:)."""
from experiments.sgds_run import *  # noqa: F401,F403
from experiments.sgds_run import main

if __name__ == "__main__":
    main()
