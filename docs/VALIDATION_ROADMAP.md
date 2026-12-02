# Validation roadmap before paper-linked release

For the current evidence and exact coverage see [RC3 validation](VALIDATION_RC3.md) and [paper reproduction](PAPER_REPRODUCTION.md). Earlier RC1/RC2 and v0.1.2 validation files are retained for provenance; historical values must not be interpreted as the corrected manuscript's raw-degree PDC.

## Verified in RC3

- Generic toolkit tests and common-mask diagnostics; unsigned FMAP rank fix.
- Primary RNAmigos2 Table 5 and S50 numerical replay using frozen scores and all 12,000 primary saved states.
- Selected original HMDD v3.2 metrics, exact primary LambdaRank FMAP regeneration (four chains).
- HMDD v2.0 frozen-score and centering values; one open PDC scale discrepancy explicitly fails the raw-scale comparison.
- DTI target-degree baseline and archived occupancy/endpoint constraints; full model-score path remains unexecuted.
- Exact small-network enumeration and formal invariances, not the original factorial simulations.

## Before final release

1. Resolve the HMDD PDC scale and all related resampling provenance; align MS/SI and code without forcing agreement.
2. Obtain and verify external DTI predictions; execute the full DTI path and companion IC-index checks.
3. Reproduce remaining HMDD frozen-score, cross-release, graph refit/stratified/bootstrap and synthetic calibration experiments.
4. Review the public data release's licenses and provenance; confirm stable DOI links and version alignment.
5. Retest clean installations and platform support; benchmark the final software and update manuscript software scope and runtime.
6. Perform independent final review of user documentation and failure reporting.
