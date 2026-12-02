# RC3 numerical validation and remaining release gates

Date: 2026-12-02. Toolkit candidate: 0.2.0rc3. This is a targeted reproduction audit, not a declaration of full manuscript reproducibility.

## Manuscript reference

- `InfoRADAR_MS_PDC_Corretto_RED.docx`: SHA-256 `fbb115e6f9ae7940d7844e7aa598a5f0e7dddaa1b2ce6548a5768a9be3472219`
- `InfoRADAR_SI_PDC_Corretto_RED.docx`: SHA-256 `520be0b95679f97d3fa34a9be1fa18701ff07d771b28a810f2f0d2aa89915fa6`

The unpublished documents are not distributed in this candidate. MS/SI were not edited.

## Actual executed results

| Test | Result | Meaning |
|---|---:|---|
| Unit/integration suite | 43/43 | Original tests plus five RC3 tests, including unsigned ranks, every-state constraints, CLI output, wrong archives and missing DTI inputs. |
| RNA | 119/119 | 84 full-precision archive comparisons (including Aff mean), plus 35 direct MS Table 5 entries checked at printed precision. All 12,000 primary archived networks passed per-state binary-edge uniqueness, eligibility, row/column and row-by-bin margins. Replayed states, not fresh MCMC. |
| HMDD v3.2 original split | 12/12 | AUROC, macro AUROC, Recall@50, QAR@50 and QAR counts for two full-GIP scorers. |
| HMDD v3.2 LambdaRank FMAP | 11/11 | Four primary historical chains regenerated: 4,400 retained network draws x 2 scalar scores = 8,800 exactly identical scalar trace values, all endpoint margin checks passed. Includes the printed Table 2 FMAP. |
| HMDD v2.0 | 7/8 | Six printed frozen-score checks, one log1p scale diagnostic agrees, one raw-scale PDC check fails. No suppression of the failure. |
| Synthetic structural check | 9/9 | Enumeration of 22 x 22 = 484 matrices, six invariance checks; not the historical 120-world simulation. |
| DTI reference-only | 110/110 | Four baseline quantities per block and two MS rounded values. All 324 occupancy arrays and saved initial/end binary matrices satisfied the aggregate/endpoint constraints. The external model scores were unavailable. |

Do not sum heterogeneous checks as a statistical validation sample size. Each command's scope and modes appear in the generated report. Evidence: `validation_rc3/`.

## PDC: reproducible protocol discrepancy

The archived HMDD v2.0 test-pair calculations produce exactly the following means:

| Score intervention | PDC |
|---|---:|
| Raw candidate degree + raw query degree, relative to raw candidate degree | +0.05757769231030123 |
| log1p(candidate degree) + log1p(query degree), relative to log1p(candidate degree) | +0.06486370989896524 |

The second value rounds to +0.0649 in MS Section 3.2.1 / SI Tables S3B and S27. The manuscript's present protocol describes the first. The generic toolkit still implements raw degree by default, as stated in the current manuscript. The log-scale diagnostic is reported separately.

To test the other sampling schemes independently, `tools/hmdd_sampling_scale_sensitivity.py` generated new 1:1 backgrounds with a fixed seed (20261202) from the exact archived positive folds. The global pool excludes all documented positives; same-query samples are drawn without replacement; nearest-degree samples greedily match a randomized positive order to the nearest remaining disease degree with random tie-breaking. Both PDC interventions use the same pairs. The run is not exact replay of the archived draws. Five-fold means:

| Background | Raw PDC | log1p PDC | Printed MS/SI PDC |
|---|---:|---:|---:|
| Archived | +0.057578 | +0.064864 | +0.0649 |
| Global uniform (200 per fold) | +0.059530 | +0.067897 | +0.0678 |
| Same query (200 per fold) | -0.047207 | -0.031410 | -0.0315 |
| Same query, nearest degree (40 per fold) | +0.000545 | -0.007506 | -0.0075 |

The close agreement of the log-scale results across protocols, including the exact archived-pair result, strongly supports a log1p implementation for this HMDD experiment. It does not prove exact seed-level provenance for the three resampled protocols. Recover the historical script/background samples to confirm, or regenerate all values under a declared frozen protocol and update MS, SI, figures and released scripts together. This does not require changing the general additive PDC definition. DTI companion `audit_pdc.py` explicitly adds raw degrees; do not globally substitute log1p in DTI or RNA.

Re-run the independent check (optional):

```bash
python tools/hmdd_sampling_scale_sensitivity.py InfoRADAR_HMDD_frozen_inputs_rc3.zip --output sampling_scale_check
```

## FMAP unsigned-reference fix

Descending ranks via `rankdata(-scores)` can wrap unsigned integer scores, incorrectly placing degree-zero candidates above positive-degree candidates. The revised implementation uses equivalent ascending midranks directly. The old problem changed the absolute prior percentiles in the historical HMDD LambdaRank replay; its signed FMAP excess happened to remain unchanged in that instance because the reference margins fixed the offset. This is not a general guarantee. The final replay is exact for both model and prior traces, and a regression test covers unsigned values and integers above float64's exact integer range.

## Tested environment

Python 3.13.5, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, scikit-learn 1.8.0, numba 0.65.1. Timing in `run_summary.json` is this environment only and is not the final manuscript software benchmark. The historical cap-16 primary chain replay is distinct from the generic full-support sampler. The original source members in the minimal HMDD input pack are unchanged, with member-level provenance and exact outer hash.

The wheel built successfully and installed into a separate virtual environment (`--no-deps`). The first smoke test failed because the container-specific host dependency location was not inherited by the virtual environment. After explicitly adding the preinstalled host dependency directory (the same arrangement used for RC2), the installed CLI passed the synthetic and HMDD v3.2 replay checks and the example/check/analyze deterministic workflow from outside the source tree. No source changes were required for this environment issue. An internet-connected clean dependency installation remains unverified.

## Remaining gates

- Resolve the manuscript PDC scale (above), and re-certify the matching code and data release.
- Obtain the checksum-matched upstream DTI score ZIP; execute `reproduce dti` end to end; retain the companion's separate IC-index replay and intervention analyses. The binary download failed here, although the public record was accessible.
- Reproduce the original complete synthetic calibration, exact resampling draws, remaining HMDD v2.0 score sets, all placebo/refit conditions, stratified references and cross-release population, as listed in `PAPER_REPRODUCTION.md`.
- Verify full source rebuilds and sensitivities via the companion releases, not merely primary metric replays.
- Review HMDD data redistribution permission and attribution, confirm stable public data release DOIs, retime the final software, and align MS/SI version and command.
- No remote GitHub repository, public Zenodo record, MS or SI was changed in this cycle.
