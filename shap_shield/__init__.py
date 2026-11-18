"""Compatibility layer (refactor, Nov 18): SGDS (D20) now lives in agents/sgds.py, agents/sgds_model.py and
experiments/sgds_{run,select,stats}.py, with settings in configs/sev.yaml (sgds:) and outputs in results/sev/sgds/.
The modules here only re-export the new code so that old imports and `python -m shap_shield.<x>` still work."""
