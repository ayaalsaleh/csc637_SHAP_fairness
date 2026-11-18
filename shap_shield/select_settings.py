"""Deprecated alias: `python -m shap_shield.select_settings` runs `python -m experiments.sgds_select` (D20;
refactor Nov 18). Writes results/sev/sgds/chosen.json and select_grid.csv."""
from experiments.sgds_select import *  # noqa: F401,F403
from experiments.sgds_select import main

if __name__ == "__main__":
    main()
