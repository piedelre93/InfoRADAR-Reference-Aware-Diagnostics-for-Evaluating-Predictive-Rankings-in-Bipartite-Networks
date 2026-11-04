# Literature comparators and terminology

All comparators mentioned in the miR-RADAR manuscript should be represented in the scientific audit, but their **mathematical estimand, implementation and software provenance** must remain distinguishable.

| Manuscript family | Toolkit component | Scope |
|---|---|---|
| Pooled/within-query AUROC | `discriminations` | Implemented, labeled test pairs only |
| Degree-only / degree-product prior | `discriminations`, `pdc` | Implemented from training edges |
| Exact-degree and log2-degree discrimination | `exact_degree_auroc` | Implemented within-query degree-conditional comparisons |
| Donor-matched query assignment | `qar`, `qar_auc` | Implemented, explicit donor pools/masks |
| Fixed-margin network reference / extended cycles | `fmap` | Implemented conditional MCMC, full paper-exact trace replay pending |
| Preferential attachment view | `pa_overlap` | Adaptation, rank overlap with training disease degree |
| CoLiPE (Yilmaz et al., PNAS 2025) | `colipe_inspired` | Five-view **adaptation**, not upstream MATLAB CoLiPE |
| AWARE weighted and stratified evaluation | `discriminations`, `colipe_inspired` | Adaptation; node/degree-weighted proxy clearly named |
| Entity-balanced sampled AUROC / EBS | `discriminations` macro query AUROC | Research adaptation; not an independently validated named EBS implementation |
| XSwap (Hanhijarvi / Zietz et al.) | `edge_swap_prior` | In-house 2×2 bipartite degree-preserving prior; not original package |
| Score-row correlation | `spearman_rows` | Matched-degree query-row similarity with symmetric candidate eligibility |
| Synthetic known-mechanism calibration | `tests/` plus study SI | Unit calibrations included; full SI synthetic reproductions still to integrate |

Official resources:

- CoLiPE: https://github.com/serhan-yilmaz/colipe (MATLAB code), paper https://doi.org/10.1073/pnas.2416646122
- XSwap: https://github.com/hetio/xswap , https://hetio.github.io/xswap/ (C++/Python)
- XSwap degree prior paper: https://doi.org/10.1093/gigascience/giae001
- Strona et al. fixed-margin binary randomization: https://doi.org/10.1038/ncomms5114
- Sampled evaluation critique: https://doi.org/10.1145/3535335

The tool does **not** clone or bundle third-party repositories. Optional external adapters can be added after verifying licenses and exact input/output contracts. Variable graph dimensions are supported; degree-reference validity depends on masks, constraints and the task.

## v0.1.1: source-compatible numerical comparators

The CLI now supports `--colipe-bias` and `--xswap-grouped` in addition to
`--colipe-inspired` and `--xswap`. The added computations are different outputs:

- `--colipe-bias`: global PA rank-overlap bias using an independent Python
  implementation of the CoLiPE MATLAB computeBias.m equation. Its population
  is `--colipe-universe` (all-eligible or sampled-test).
- `--xswap-grouped`: independent bipartite degree-preserving checkerboard
  permutations with exact degree-group pooling. Includes the Zietz et al.
  analytical prior as a distinct matched comparator.

The full experimental reconciliation and the source/execution distinction are
in `EXTERNAL_NUMERICAL_VALIDATION.md`. The upstream XSwap C++ backend and
CoLiPE MATLAB source are not redistributed or executed in this release.
