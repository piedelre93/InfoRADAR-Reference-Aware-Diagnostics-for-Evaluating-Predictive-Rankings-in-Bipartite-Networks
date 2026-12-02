# Reproduce the paper

This guide concerns the corrected InfoRADAR manuscript and Supporting Information supplied on 2 December 2026. Version 0.2.0rc3 is a **release candidate**, not the final public reproducibility deposit. Use the root README for evaluating your own predictions.

## Start here

1. Install the toolkit (`python -m pip install .`).
2. Place the appropriate ZIP(s) in your current directory. Do **not** extract them.
3. Run the command for the result of interest. Each command creates a new result directory. Open `report.html` there.

```bash
info-radar reproduce list
info-radar reproduce synthetic-check
info-radar reproduce hmdd-v2
info-radar reproduce hmdd-v32
info-radar reproduce hmdd-v32-fmap
info-radar reproduce rna
info-radar reproduce dti-reference
info-radar reproduce dti
```

Run only the commands for the datasets you have. If the ZIP is elsewhere, append `--archive /path/to/file.zip`. For a new output directory, append `--output my_results`. Do not reuse a result directory. No GPU or model refitting is required by these entry points.

### Which ZIP do I need?

| Command | Exact filename expected in current directory | Purpose |
|---|---|---|
| `synthetic-check` | None | Enumerate the 484 admissible matrices described in SI S3 and check selected formal invariances. Not replay of the archived 120 synthetic worlds. |
| `hmdd-v2` | `InfoRADAR_HMDD_frozen_inputs_rc3.zip` | Selected frozen-score values of Figure 3A/B and Tables S3/S27. **Known discrepancy:** raw-degree PDC differs from the manuscript value. Both scales are reported, and the command returns a nonzero status. |
| `hmdd-v32` | same HMDD ZIP | Selected original-split, full-GIP Binary and LambdaRank metrics in Table 2 and SI S5/S11. |
| `hmdd-v32-fmap` | same HMDD ZIP | Regenerate the historical LambdaRank log2, cap-16 primary FMAP chains (4 × 1100 draws), compare every scalar trace with its archive. This is a historical-schedule replay, not the generic full-support default. |
| `rna` | `miR_RADAR_RNAmigos2_Zenodo_v1.1.zip` | Table 5 and primary Table S50 values. Recalculate deterministic metrics and FMAP on the 12,000 original retained states; no new randomization. |
| `dti-reference` | `miR_RADAR_DTI_ZENODO_v1.0.0_FINAL.zip` | Recalculate the target-degree AUROC and FMAP on 27 original blocks and check 324 archived occupancy arrays and their endpoint margins. No external predictions needed. |
| `dti` | same DTI ZIP **and** `IC-index_experiments_predictions.zip` | Intended to recalculate the primary model-level AUROC, PDC, QAR, matched Recall@10 and FMAP across all 27 blocks. Not yet executed with the external score archive in RC3. Does not calculate IC-index. |

The HMDD input pack is a minimal, private candidate export of the exact source member bytes needed by these commands. It is not a public deposit yet. Review third-party redistribution rights and attribution before publishing it. Original internal audit archives can also be supplied explicitly: `TCBB_EXTERNAL_CONTROLS_HANDOFF_STRICT_AUDITED_2026-10-30(1).zip` for `hmdd-v2`, and `TCBB_LAMBDARANK_SIX_VIEWS_FULL_AUDIT_2026-10-30.zip` for both v3.2 commands. Do not distribute those complete internal audit archives as the public data release.

The runner verifies ZIP fingerprints before computing. Renaming a ZIP does not affect its fingerprint; repacking changes the fingerprint and requires explicit release re-certification. No companion code is executed by these CLI tasks. The archived reference values are only comparison targets (FMAP additionally uses archived states/occupancies when specified).

### DTI upstream scores

Obtain the original score archive from the upstream persistent record: [Zenodo 10.5281/zenodo.18140023](https://doi.org/10.5281/zenodo.18140023). The 146,611,432-byte file is `IC-index_experiments_predictions.zip`; the verified expected SHA-256 is `19b4799c3eae36fc72be9548d227c3db5ba74643aac6f10ccc7fc64511132c36`. Put it alongside the companion ZIP or pass `--predictions-archive /path/to/file.zip`.

The companion also provides `fetch_inputs.py` for downloading and checking this archive. In RC3 the public record could be located but the environment could not download its binary ZIP. The DTI full model runner remains an unexecuted integration path until that input is supplied. The DTI reference-only command was actually executed without it. The original DTI companion `run_replay.py` and its README cover IC-index and additional analysis paths, separate from the new generic toolkit comparison.

## Read your output

- `report.html`: open in a browser. Shows the computed value, archived or manuscript reference, tolerance, and PASS/FAIL for each comparison. Failed comparisons appear first.
- `comparison.csv`: machine-readable comparison rows, including the comparison `mode` and evaluation unit.
- `run.json`: scope, status, version, input hash and elapsed time. PASS refers **only to listed comparisons**, never to all manuscript results.
- Additional files (`primary_metrics.csv`, `fold_metrics.csv`, `block_metrics.csv`, `chains.csv`, etc.) are task-specific details.

A failed comparison returns a nonzero exit status and preserves the report. An unavailable or wrong input stops before calculation. The archive PDC issue in `hmdd-v2` is intentionally reported as a failure; the log-scale diagnostic is separate and does not change the default raw-degree PDC of the generic toolkit.

## Known issue in the current manuscript: HMDD v2.0 PDC scale

Sections 2.4.2, 3.2.1, SI S2 and Tables S3B/S27 describe the addition of raw training association counts. On the exact archived folds the raw-degree PDC is +0.0575776923; applying log1p to both the candidate-degree reference and the query offset yields +0.0648637099, which rounds to the printed +0.0649. (The precise result is in `docs/validation_rc3/hmdd-v2/pdc_scale_comparison.csv`.) This is a protocol-description issue, not a change to the general definition of PDC. See the accompanying validation report. An independent fresh-seed sensitivity run is included, but it does not recreate the archived random negative samples. Do not silently substitute the log-scale statistic in the generic interface.

## Main-text result map

| Location | Available RC3 command or source | Coverage / remaining work |
|---|---|---|
| Fig. 1 / Box 2 | `synthetic-check`, unit tests | Selected formal invariances; illustrative figure not redrawn. |
| Fig. 2 / Table 1 / SI S7–S10 | `synthetic-check` | Exact state-space count and selected invariances; original factorial-world generation and matched-performance calibration not yet replayed. |
| Fig. 3A/B / SI S3, S27 | `hmdd-v2` | Archived pairs and centering; known raw-vs-log PDC mismatch. Fresh sampling sensitivity available, not archived resamples. |
| Fig. 3C / SI S23 | generic score rank-normalization tools | Historical population-specific panel not integrated. |
| Table 2 / Fig. 4 / SI S5, S11–S17, S29, S39 | `hmdd-v32`, `hmdd-v32-fmap` | Original full-GIP endpoints and LambdaRank FMAP trace; 23 placebo means, other refits, stratum references, bootstrap and five-partition contrasts not integrated. |
| Table 3 / Fig. 5 / SI S19, S38 | none in RC3 | Cross-release recipient-only masking, donors and annotation mapping need dedicated replay. |
| Table 4 / SI S41–S49 | `dti-reference`, `dti` (not executed on external scores), DTI companion | Baseline reference replay tested; full frozen-score model replay and IC-index transformations require the upstream input. |
| Table 5 / SI S50 | `rna` | All primary numerical Table 5 entries checked directly (35 values) and seed-specific/aggregate profiles checked against the archive (84 values). Other library/chemical identity, development mean-docking and bootstrap controls remain in the companion. |
| Table 6 | Not a numerical experiment | Literature/method comparison. |
| SI S24–S25 | `analyze`, historical v0.1.2 logs | Benchmark and package version in the manuscript must be updated after final release and retiming. |

## Three different kinds of reproduction

1. **Frozen-score recalculation:** compute metrics from original model scores and labels, without training.
2. **Archived-reference replay:** recalculate FMAP using saved states or occupancy counts. In RNA all 12,000 primary states are validated; in DTI the saved occupancies permit aggregate and endpoint checks but not per-state verification.
3. **Regeneration:** generate fresh or historical MCMC states with specified seeds/schedule and compare. The historical HMDD LambdaRank primary trace was regenerated exactly under the tested environment. General full-support sampling uses a separate default; new chains need numerical precision and mixing checks.

These are not interchangeable. The current command set does not fully regenerate all model refits or all SI experiments.

## Companion full regeneration

For RNA, extract the original companion in a separate directory and follow its pinned environment and README. It contains the source-level audit, saved-state sensitivities and the separate source reconstruction path using `RNAmigos2_source_rebuild_inputs_v1.1.zip`:

```bash
python run_reproduction.py verify
python run_reproduction.py replay --out ../replay_results
```

For DTI, follow the companion README and pinned environment:

```bash
python fetch_inputs.py
python run_replay.py
```

The companion distinguishes full-background QAR-AUC (the primary Table 4 variant) from the sampled-background sensitivity. The manuscript's current full-background definition takes precedence over obsolete companion prose that refers to a sampled variant as the manuscript protocol. No claim of full companion replay in this RC3 cycle is made.

Before submission, confirm stable public DOIs for our own companions and minimal HMDD data, update the version and software benchmark in MS/SI, resolve the PDC scale, finish outstanding paper panels, and verify an installation from an internet-connected clean environment. Do not represent this release candidate as full reproducibility.
