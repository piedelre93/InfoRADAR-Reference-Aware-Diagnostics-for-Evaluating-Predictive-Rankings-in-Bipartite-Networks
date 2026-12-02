# InfoRADAR evaluation

Toolkit version: 0.2.0rc2; profile: quick.

Input: 8 queries; 8 held-out associations; 144 AUROC background pairs.

| Metric | Value | Reference | Status |
|---|---:|---:|---|
| Pooled AUROC | 0.715278 | 0.833333 | OK |
| Macro query AUROC | 0.736111 | 0.833333 | OK |
| Recall@10 | 0.875000 | 1.000000 | OK |
| Recall@20 | 1.000000 | 1.000000 | OK |
| Recall@50 | 1.000000 | 1.000000 | OK |
| MRR | 0.415427 | 0.370408 | OK |
| PDC row centering | 0.000000 | 0.000000 | OK |
| PDC degree offset | 0.000000 | 0.000000 | OK |
| QAR@10 | 1.312500 | 1.000000 | OK |
| QAR@20 | 1.000000 | 1.000000 | OK |
| QAR@50 | 1.000000 | 1.000000 | OK |
| QAR-AUC | 1.274841 | 1.000000 | OK |
| FMAP | 0.143229 | 0.000000 | EXPLORATORY |

## Input and coverage checks

Scored pairs: 152; eligible: 152; scored known pairs excluded: 0.
Queries: 8; with held-out links: 8; with both AUROC classes: 8.
Held-out links: 8; AUROC background: 144; ranking-only pairs: 0.
Reference links: 8 (0 outside the rectangular score-ID panel).
Potential QAR comparisons before masking: 56 across 8 queries.
Score direction: higher; PDC centering scope: eligible.
Warning: K=20: 8/8 positive queries have at most K candidates; top-K includes their entire list. Consider a smaller experimental budget if appropriate.
Warning: K=50: 8/8 positive queries have at most K candidates; top-K includes their entire list. Consider a smaller experimental budget if appropriate.
Warning: FMAP chain diagnostics are incomplete or below the screening thresholds (R-hat <= 1.01, approximate mean ESS >= 400). Do not use the estimate for publication without further assessment.

## How to read the results

PDC: signed change in pooled AUROC under the specified intervention, not an accuracy gain. QAR > 1: original rankings recover more links (or discriminate better for QAR-AUC) than matched alternatives. FMAP > 0: observed links rank higher than the constrained reference; this is not proof of pair-specific biological information.

QAR-AUC eligible queries: 8. QAR coverage and native/comparison hits for each K are in summary.json.

FMAP sampler status: OK; profile: quick; split rank R-hat: 1.008192. Approximate mean ESS: 385.452433; mean MCSE: 0.004985. Even a mobile chain is not proof of adequate mixing. Quick estimates are exploratory. Check traces, acceptance, and repeat with a longer schedule before publication.

NA indicates an undefined or unestimated quantity, not zero. Background labels are unannotated comparison pairs, not proven negatives.

This generic run is not an exact replay of all manuscript tables; archived protocols specify distinct masks, ties, sampling and seeds.

## Reference details

PDC original / centered model AUROC: 0.715278 / 0.715278. Centering scope: eligible.
PDC candidate degree / candidate plus query degree AUROC: 0.833333 / 0.833333.

| K | Eligible queries | Matched comparisons | Native hits | Alternative hits |
|---:|---:|---:|---:|---:|
| 10 | 8 | 56 | 6.000000 | 4.571429 |
| 20 | 8 | 56 | 6.857143 | 6.857143 |
| 50 | 8 | 56 | 6.857143 | 6.857143 |

QAR-AUC native / alternative macro AUROC: 0.738971 / 0.579657.
FMAP observed / reference mean percentile: 0.736111 / 0.592882.

Original pooled AUROC: within-query comparison weight 0.125000; within-query AUROC component 0.736111; between-query AUROC component 0.712302. The within-query component is comparison-weighted, not macro query AUROC.

| FMAP chain | Accepted proposals | Total proposals | Acceptance fraction |
|---:|---:|---:|---:|
| 1 | 37059 | 55000 | 0.673800 |
| 2 | 37040 | 55000 | 0.673455 |
| 3 | 36811 | 55000 | 0.669291 |
| 4 | 36879 | 55000 | 0.670527 |

## Metric-specific interpretation

| Metric | Meaning of reference and contrast | Reason if unavailable |
|---|---|---|
| Pooled AUROC | Global discrimination; reference = candidate degree | - |
| Macro query AUROC | Equal query weight; reference = candidate degree | - |
| Recall@10 | Macro retrieval; reference = candidate degree | - |
| Recall@20 | Macro retrieval; reference = candidate degree | - |
| Recall@50 | Macro retrieval; reference = candidate degree | - |
| MRR | Expected reciprocal rank; reference = candidate degree | - |
| PDC row centering | Centered minus original pooled AUROC on fixed pairs | - |
| PDC degree offset | AUROC(candidate degree + query degree) minus AUROC(candidate degree) | - |
| QAR@10 | Native/matched hits on common candidates | - |
| QAR@20 | Native/matched hits on common candidates | - |
| QAR@50 | Native/matched hits on common candidates | - |
| QAR-AUC | Native/matched macro AUROC on common two-class pairs | - |
| FMAP | Observed minus constrained reference mean percentile; inspect chain diagnostics | - |

## Next steps

Open metrics.csv for the compact numeric table. Use summary.json for exact settings, input hashes, denominators and diagnostic details. Confirm that every intended candidate has a score and the known-association file reflects the intended reference network. This cannot be inferred from CSV validation.
