> Historical v0.1.2 validation retained for provenance. For the corrected manuscript and the known raw-vs-log PDC discrepancy see [RC3 validation](VALIDATION_RC3.md).

# Numerical validation against original-method audit sources

Status: 2026-11-04. Independent-source parity, **not upstream executable parity**.

## Sources and provenance

- CoLiPE: Yilmaz et al., PNAS 2025, doi:10.1073/pnas.2416646122, official MATLAB `computeBias.m` within the user-provided original CoLiPE archive (`YILMAZ_ORIGINAL_COLIPE_MATLAB_CODE_ARCHIVE.tar`). The available runtime has neither MATLAB nor Octave. We independently implemented the `computeBias.m` mathematical definition in Python and inspected the original source. We then computed the identical metrics on the exact archived HMDD v2.0 score exports and degree-product reference.
- XSwap: Zietz et al., GigaScience 2024, doi:10.1093/gigascience/giae001, official repository `https://github.com/hetio/xswap`. Its C++ backend is **not installed in the runtime**. The user-provided `XSWAP_STRICT_HMDDV2.zip` archives a separate independent implementation and 100-chain and 500-chain runs. We independently integrated the formula and grouped swap sampler, with the original audit's recorded RNG schedule as a replay option.

## Protocol and complete paired numerical comparison

Both controls use exact original HMDD v2.0 five-fold membership from recovered exports. Each fold has 495 queries, 383 candidates, 4,344 training-positive edges, 1,086 held-out positives and 1,086 sampled unannotated comparison pairs. The score matrices from the published exports are unchanged. Labels of held-out pairs do not enter the training-degree controls.

### CoLiPE

Five methods on the 2,172 sampled test pairs per fold, plus two models on all 185,241 non-training candidate pairs, produce **35 fold x model x candidate-universe records**. The new implementation matches the independently archived CoLiPE mathematical-formula audit on all 35 records. Maximum absolute bias difference: **1.1102230246251565e-16**. The archived audit itself was independently rerun from source, producing 35/35 exactly equal rows. Random tie breakers (16 repetitions per experiment) and seed schedules match the archived audit. Note: this is a Python implementation of the original MATLAB formula; it is **not a direct execution of the original MATLAB program**.

| Model | CoLiPE bias, 2,172 test-pair universe (5-fold mean) |
| --- | ---: |
| HiSHANMDA | 0.590917 |
| NIMCGCN | 0.460687 |
| MINIMDA | 0.895373 |
| SAEMDA | 0.601127 |
| ABMDA | 0.556034 |

For the full non-training universe: HiSHANMDA 0.679374, NIMCGCN 0.586898. Candidate universe matters: these are different estimands.

### XSwap

The 100-permutation-per-fold reproduction uses **20 swap attempts per training edge**, independent chains initialized from the training graph, degree-class pooling and the recorded random seeds. The independent toolkit's sampled *edge-prior probability* is compared on every one of **10,860** original test pairs.

| Fold | Original independent XSwap AUROC | Toolkit grouped XSwap AUROC |
| --- | ---: | ---: |
| 1 | 0.897955394 | 0.897955394 |
| 2 | 0.893708305 | 0.893708305 |
| 3 | 0.892126987 | 0.892126987 |
| 4 | 0.895779280 | 0.895779280 |
| 5 | 0.889249243 | 0.889249243 |

Mean **0.893763842** across five folds. Maximum probability difference from archived 12-digit CSV values: **4.7621e-13**. Zietz analytical-prior formula difference from the same archived CSV values: **4.9977e-13**. These reflect CSV rounding. The archived **higher-precision 500-chain** study yields grouped XSwap AUROC **0.893804** and analytical AUROC **0.893179**; do not present 100-chain and 500-chain means as identical experiments.

**Important:** The exact replay establishes that the code follows the audited independent implementation, not numerical parity with the upstream C++ package. Any direct upstream test should use identical input graphs, seeds where APIs permit, sufficient Monte Carlo samples, degree-class pooling, and confidence bounds. Even with equal target distributions, individual edge permutations need not match when RNG implementations differ.

### Correct interpretation

CoLiPE's global overlap bias is different from a top-K within-query preferential-attachment overlap. Both are useful but must have separate field names. The XSwap direct Monte Carlo prior is different from the XSwap degree-grouped estimator. The Zietz analytical edge prior gives a separate original-method formula-based comparator. None of these directly measures FMAP's fixed-margin test-association placement under paper-specific eligibility masks and bin constraints.

## License and distribution

The official CoLiPE repository is GPL-3.0 and upstream XSwap is BSD-2-Clause. No original external files, source implementations, or binaries are bundled into this toolkit. The independent Python formulas were newly authored with attribution. Upstream licenses govern any future direct source-code integration.
