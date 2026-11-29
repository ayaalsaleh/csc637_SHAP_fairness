# shap_shield/ (compatibility aliases)

SGDS (D20) was moved into the project structure on Nov 18 (refactor; equivalence-tested, 0 action mismatches on
the full validation split). The modules here only re-export the new code:

| old | new |
| --- | --- |
| `shap_shield/shield.py` | `agents/sgds.py` |
| `shap_shield/model.py` | `agents/sgds_model.py` |
| `python -m shap_shield.run` | `python -m experiments.sgds_run` |
| `python -m shap_shield.select_settings` | `python -m experiments.sgds_select` |
| `python -m shap_shield.stats` | `python -m experiments.sgds_stats` |
| `shap_shield/test_sgds.py` | `tests/test_sgds.py` |
| `shap_shield/results/` | `results/sev/sgds/` |

Settings: `configs/sev.yaml`, section `sgds:`. Method description, protocol and validation evidence: `docs/SGDS.md`;
final results: README "Main results".
