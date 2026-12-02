# Validation of v0.2.0rc1 (2 December 2026)

## Changes relative to supplied GitHub archive (v0.1.2)

- PDC defaults to raw degree counts, as specified by corrected MS/SI; historical log1p replay remains explicit. Complete-row vs eligible-row centering is selectable. Pooled AUROC is decomposed by comparison counts. Numerical rank invariance is checked before interpreting centering.
- QAR-AUC now uses common eligible two-class pairs and excludes comparison-specific unavailable candidates. Retrieval excludes empty intersections from the donor average, retains nonempty zero-positive intersections, and reports coverage.
- FMAP supports all feasible cycle lengths (no hard-coded buffer cap) and does not invent a percentile for singleton eligible rows. Approximate mean ESS/MCSE are provided as numerical diagnostics; joint-null stratum contributions are not the separate conditional strata in the study.
- A two-file guided interface (`info-radar analyze`) handles rectangular and nonrectangular lists, external reference edges, fractional ties, orientation, explicit sampled/full backgrounds, and clear reports. No automatic refitting or invented missing scores.
- Original advanced matrix CLI and research-code comparators are retained. Historical validation evidence remains historical.

## Executed tests

- 23 original tests plus 8 new regression tests, all passing (31/31). The six-cycle masked FMAP case also agrees with its exact two-state reference within Monte Carlo tolerance and verifies that no 2x2 move was accepted. See `validation_rc1/pytest.log` for final count.
- HMDD v3.2 Binary and LambdaRank full-GIP original-split regression: 10/10 comparisons passed. QAR ratios match to floating-point precision; 503 recipient queries and 22,471 comparisons each. AUROC comparison tolerance follows manuscript precision (5e-5). See `validation_rc1/hmdd_parity.csv`.
- RNAmigos2, Aff seeds 0/1/42, rDock, ligand-degree: 60/60 deterministic comparisons passed at absolute tolerance 1e-10; maximum absolute discrepancy 5.56e-16. Candidate mask, 65 queries, 49,400 scored cells, 79 positives and observed degrees also checked. See `validation_rc1/rna_parity.csv`.
- Two-file example run end to end using the Python module entry point and the built wheel installed to an isolated target with the existing dependency environment. A separate empty virtual environment with --no-deps could not access pandas in the host virtual environment; a fresh installation with dependencies resolved from package repositories was not attempted. The sample report is included under `examples/guided_demo/`.

Environment for checks: Python 3.13.5, numpy 2.3.5, pandas 2.2.3, scipy 1.17.0, scikit-learn 1.8.0, numba 0.65.1.

## Limits / release gates

These are local regression checks, not an external audit. The remote GitHub repository was not modified. The new FMAP null has not yet been replayed against the original archived occupancy reference for HMDD/DTI/RNA, and quick generic estimates are exploratory. The new generic command does not yet reproduce synthetic-world generation, every HMDD partition, DTI IC-index, uncertainty/sensitivity tables or model refits. Packaging on clean OS environments and manuscript/SI release metadata must be finalized before a public release. The candidate version and profile defaults are proposed, not user-approved release decisions.
