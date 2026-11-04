# Validation roadmap before paper-linked release

## Already implemented in candidate
- Variable query/candidate counts and string ID matching across CSV/TSV/NPY/NPZ.
- Common fixed-population AUROC/PDC; donor-matched, symmetric-mask QAR@K.
- Fixed-margin MCMC with conservation checks and 3 FMAP effect channels.
- Conventional metrics, structural priors, degree-aware controls and adapted comparator views.
- CLI, Conda packaging, structured JSON/CSV outputs, reproducible seeds, checksums.
- Independent original HMDD v3.2 replay gate **PASSED** for PDC (+0.091060206895), Binary QAR@50 (1.108789517), LambdaRank QAR@50 (1.083624022), both FMAP observed percentiles and denominator checks (503 recipients; 22,471 matched pairs). See `original_split_validation.json`.

## To certify before the manuscript links this as paper-exact software
1. FMAP original LambdaRank 12-chain trace replay passed separately; expand certification to AMHMDA/MHMDA and all model conditions, including Monte Carlo uncertainties.
2. Compare all 5 split × 5/6 conditions of each pipeline against the archived paper tables and denominators.
3. Verify full synthetic calibration from SI Part F/G/H and store calibration source configurations.
4. Benchmark large matrices, sparse-memory behavior, performance and partial-candidate eligibility.
5. Source-compatible CoLiPE formula and independent degree-grouped XSwap now numerically certified against archived independent results; upstream MATLAB and official xswap C++ executable parity remain to test (optional dependencies).
6. Generate a golden `test_examples/` folder and a complete reproducibility report for a third party.
7. Align GitHub tagged release and Zenodo code snapshot; ensure README does not overstate software capabilities.
