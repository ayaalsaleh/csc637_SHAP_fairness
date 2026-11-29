# References

This list covers every paper cited in the code (docstrings and comments) and in `docs/`. The column "Where"
shows where each one is cited. No PDFs are stored in the repository; [9] is cited by its DOI,
https://doi.org/10.1016/j.comnet.2026.112535.

**DOI source.** The DOI of [9] was taken from the metadata of the published PDF. The code and docs name the other
works only by author, venue and year; their full references and DOIs were added from the standard published
versions and are marked "check". Check each one against the publisher page before it goes into the paper's
bibliography.

## 1. Benchmark

| Key | Full reference | DOI | Where |
|---|---|---|---|
| [9] | N. Bouchemal, N. Zendaoui, N. Bouchemal Siari, "NG-SAC-M: Nash-guided SAC with migration for IoT healthcare," *Computer Networks*, vol. 287, Art. no. 112535, 2026. | [10.1016/j.comnet.2026.112535](https://doi.org/10.1016/j.comnet.2026.112535) | everywhere ("[9]") |

## 2. Papers cited in the code and docs

| Full reference | DOI / identifier | Where |
|---|---|---|
| M. Alshiekh, R. Bloem, R. Ehlers, B. Könighofer, S. Niekum, U. Topcu, "Safe Reinforcement Learning via Shielding," in *Proc. AAAI Conference on Artificial Intelligence*, vol. 32, no. 1, 2018. | 10.1609/aaai.v32i1.11797 (check) | `agents/sgds.py` docstring, `docs/SGDS.md` (the shield idea behind SGDS, D20) |
| G. Dalal, K. Dvijotham, M. Vecerik, T. Hester, C. Paduraru, Y. Tassa, "Safe Exploration in Continuous Action Spaces," arXiv preprint, 2018. | arXiv:1801.08757 (check) | `agents/sgds.py` docstring, `docs/SGDS.md` (safety layer) |

## 3. Methods and tools named in the code (no citation text in the repository)

These methods are used by name in the code. For each one, the standard reference is listed so the paper can cite it.

| Method (where) | Full reference | DOI / identifier |
|---|---|---|
| SHAP values (`experiments/shap_select.py`, Step B) | S. M. Lundberg, S.-I. Lee, "A Unified Approach to Interpreting Model Predictions," in *Advances in Neural Information Processing Systems 30 (NeurIPS)*, 2017. | arXiv:1705.07874 (check) |
| shap GradientExplainer = expected gradients (`experiments/shap_select.py`) | G. Erion, J. D. Janizek, P. Sturmfels, S. M. Lundberg, S.-I. Lee, "Improving performance of deep learning models with axiomatic attribution priors and expected gradients," *Nature Machine Intelligence*, vol. 3, pp. 620-631, 2021. | 10.1038/s42256-021-00343-w (check) |
| Soft actor-critic (`agents/ngsac_m.py`; NG-SAC-M builds on it) | T. Haarnoja, A. Zhou, P. Abbeel, S. Levine, "Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor," in *Proc. ICML*, PMLR 80, 2018. | arXiv:1801.01290 (check) |
| Discrete-action SAC (`agents/ngsac_m.py`, "discrete SAC") | P. Christodoulou, "Soft Actor-Critic for Discrete Action Settings," arXiv preprint, 2019. | arXiv:1910.07207 (check) |
| Layer normalization (`nn.LayerNorm` in the actor, [9] Sec. 5.2; the reason for GradientExplainer) | J. L. Ba, J. R. Kiros, G. E. Hinton, "Layer Normalization," arXiv preprint, 2016. | arXiv:1607.06450 (check) |
| Jain's fairness index (`fairness/metrics.py`: CTFI, server-load Jain, device / patient guardrails) | R. Jain, D.-M. Chiu, W. R. Hawe, "A Quantitative Measure of Fairness and Discrimination for Resource Allocation in Shared Computer Systems," DEC Technical Report DEC-TR-301, 1984. | arXiv:cs/9809099 (check) |
| Welch t-test (`experiments/analyze.py`, `sgds_stats.py`; D5) | B. L. Welch, "The generalization of 'Student's' problem when several different population variances are involved," *Biometrika*, vol. 34, no. 1-2, pp. 28-35, 1947. | 10.1093/biomet/34.1-2.28 (check) |
| Holm-Bonferroni correction (`experiments/analyze.py`, `sgds_stats.py`; D5) | S. Holm, "A Simple Sequentially Rejective Multiple Test Procedure," *Scandinavian Journal of Statistics*, vol. 6, no. 2, pp. 65-70, 1979. | no DOI; JSTOR 4615733 (check) |
| Wilcoxon signed-rank test (`experiments/sgds_stats.py`, `outage.py`; paired run-level check) | F. Wilcoxon, "Individual Comparisons by Ranking Methods," *Biometrics Bulletin*, vol. 1, no. 6, pp. 80-83, 1945. | 10.2307/3001968 (check) |
| HiGHS MILP solver via `scipy.optimize.milp` (`experiments/bounds.py`, diagnostic) | Q. Huangfu, J. A. J. Hall, "Parallelizing the dual revised simplex method," *Mathematical Programming Computation*, vol. 10, pp. 119-142, 2018. | 10.1007/s12532-017-0130-5 (check) |

## 4. Cited in `docs/PROJECT_PLAN.html` by short name only

The plan's literature table cites these works only by first author and year. Their full references are not in
the repository. Take them from the Milestone 2 report's bibliography (22 references), which is not part of this
folder.

| Short citation in the plan | Role in the plan |
|---|---|
| Hu et al., 2025 | SHAP on an offloading policy + Jain's index, never linked |
| Kumaran et al., 2026 | Response time per priority level; no targets, no fairness measure, no explanation |
| Liu et al., 2025 | Minimum success rate per device; not per urgency class |
| RSA2C, ICML 2026 (marked "not yet cited") | SHAP guides actor-critic training (robot control) |
