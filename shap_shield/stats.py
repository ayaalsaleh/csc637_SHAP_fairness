"""Deprecated alias: `python -m shap_shield.stats ...` runs `python -m experiments.sgds_stats ...` (D20;
refactor Nov 18). Reads and writes results/sev/sgds/."""
from experiments.sgds_stats import *  # noqa: F401,F403
from experiments.sgds_stats import main

if __name__ == "__main__":
    main()
