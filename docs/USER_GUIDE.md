# InfoRADAR user guide

Start with the [main README](../README.md) for installation, the example and the scientific interpretation. This guide provides the detailed input conventions and configuration of the standard workflow in version 0.2.0rc3.

## Alternative installation and example

From the repository folder, run `conda env create -f environment.yml`, then `conda activate mir-radar`. The original `mir-radar` command invokes the same CLI as `info-radar`.

The example can also be inspected before calculation:

```bash
info-radar example --output example
info-radar check --predictions example/predictions.csv --known example/known_associations.csv --k 5,10,15
info-radar analyze --predictions example/predictions.csv --known example/known_associations.csv --k 5,10,15 --output results_example
```

The checked-in [example report](../examples/guided_demo/results/report.html) uses the default budgets to illustrate the warning when K covers the entire short candidate list.

## Input files

At least one held-out association (label `1`) is required.

### `predictions.csv`

```csv
query_id,candidate_id,score,label
q1,c1,0.91,1
q1,c2,0.82,0
q1,c3,0.73,
q2,c1,0.65,0
q2,c2,0.95,1
q2,c4,0.41,
```

- `query_id`: the entity you want to prioritize partners for (e.g., a miRNA, drug or RNA binding site).
- `candidate_id`: the potential partner (e.g., disease, protein target or ligand).
- `score`: exported model score. Higher is better by default. Use `--score-direction lower` for lower-is-better scores such as docking energies.
- `label`: `1` for a held-out documented association; `0` for an unannotated pair designated for AUROC evaluation; **blank** for a candidate that enters the ranking but not AUROC evaluation.

Include all scores in the intended candidate lists, not merely a positive/negative sample. Missing query–candidate pairs are treated as unavailable for evaluation, **not** as zero scores. Nonrectangular candidate lists are supported. Do not mix folds, models or independent screening blocks in a single file. Analyze each separately. For seeds, calculate metrics separately before averaging the metrics (do not ensemble scores unless that is your scientific question).

### `known_associations.csv`

```csv
query_id,candidate_id
q1,c4
q2,c3
q3,c1
```

Include the complete documented reference network used to compute degrees (usually training associations; in the RNA study, the observed development annotations at structural-cluster level). The file may contain entities not present in the prediction file. Their edges still contribute to query and candidate degrees. Known links are automatically excluded from eligible rankings; they must never have a `0` or `1` evaluation label. If retaining their scores for complete-row centering, leave their labels blank. Use a header-only file only when the observed reference graph is genuinely empty, not when it is unknown. All-zero degree references may be uninformative.

IDs are opaque strings; use exactly the same identifiers in both files. Duplicate pairs, missing IDs, nonfinite scores, invalid labels and overlapping reference/evaluation links produce errors rather than silent corrections.

## Commands and profiles

```bash
info-radar analyze --predictions predictions.csv --known known_associations.csv --output results
```

Run `info-radar check` with the same input paths, K values and score direction before analysis if you want to inspect coverage. It does not confirm that the candidate lists are complete or the reference graph is scientifically appropriate; only you can confirm these. The analysis repeats these checks automatically.

This calculates conventional retrieval and discrimination, candidate-degree references, PDC (two specified interventions), QAR@10/20/50, QAR-AUC, and an exploratory FMAP estimate. There are no required statistical tuning parameters.

Common options:

| Option | When to use |
|---|---|
| `--score-direction lower` | Lower scores are more favorable. |
| `--k 10,20,50` | Change the candidate-selection budget. K is capped by the available candidates. |
| `--center-scope all` | Match complete-row centering in the HMDD analysis; provide every original scored candidate, including scored known links (blank label). Default `eligible` is the RNA/DTI convention. |
| `--profile deterministic` | Skip FMAP explicitly for a first look at PDC, QAR and conventional metrics. FMAP is reported as NOT_RUN, never as zero. |
| `--profile thorough` | Longer FMAP run (four chains, 250,000 burn-in proposals, 1,100 draws per chain, 1,600 proposals between draws). Check mixing and precision; this schedule is not a universal guarantee. |

Use a new output directory for each run. The default quick profile uses four chains, 15,000 burn-in proposals, 100 draws per chain and 400 proposals between draws. The two MCMC profiles use log2 candidate-degree bins and all feasible alternating-cycle lengths. Long runs may be needed on tightly constrained networks. Do not treat quick estimates as publication-grade FMAP values. The advanced matrix command permits explicit donor policies, bins, chain settings, and selected literature controls.

### Choose the protocol for your data

| Application | Key input choice | Command option |
|---|---|---|
| miRNA–disease (HMDD complete-row centering) | Export the original complete score rows, with known links unlabeled; keep the exact test background. | `--center-scope all --k 50` |
| Drug–target interaction | Evaluate one independent block at a time; include the complete reference network for degree calculation. | `--k 10,20,50` |
| RNA–ligand virtual screening | Use each site's actual scored ligand library; do not fill in missing site–ligand pairs. Use the same observed development reference as the evaluation. | `--score-direction lower` for untransformed lower-is-better docking energies only. |

These are settings for the general diagnostics, not substitutes for the exact archived protocols. Never change the background, K or reference population simply to obtain more favorable values.

## Output files and interpretation

| File | Purpose |
|---|---|
| `report.html` | **Start here.** Browser-readable results, coverage, interpretation, warnings, and FMAP numerical diagnostics. No internet connection required. |
| `report.md` | Same report in Markdown for version control. |
| `metrics.csv` | Compact table for spreadsheet/statistical software; one row per metric. |
| `summary.json` | Full numeric precision, parameters, counts, degree references, status/reasons, FMAP diagnostics, and SHA-256 input hashes. |
| `per_query_retrieval.csv` | Per-query retrieval and ranking metrics. |
| `per_query_auroc.csv` | Per-query AUROC/AP where both classes exist. |
| `per_query_qar.csv` | Per-query matched comparisons, native/alternative hits and retained positives, by K. |
| `fmap_traces.npz` | Overall FMAP reference draws when the sampler can run. |

An `OK` metric is numerically defined, not necessarily biologically useful. `EXPLORATORY` and `CHECK_CHAINS` are FMAP cautions; `NOT_RUN` means explicitly skipped, and `NOT_ESTIMABLE` means no estimate is available. The program reports reasons and never relaxes the matching rule or invents a background.

Per-query files are emitted when the respective population is nonempty. `NA` or a missing value means undefined/not estimable, not zero. A `0` label is not evidence of experimental inactivity.

### Interpretation aligned with the manuscript

| Diagnostic | Neutral reference | What is measured |
|---|---:|---|
| PDC (row centering) | 0 | Signed AUROC(centered model) minus AUROC(original model), on exactly the same labeled pairs. |
| PDC (degree offset) | 0 | Signed AUROC(candidate degree + query degree) minus AUROC(candidate degree), on exactly the same labeled pairs. Counts are raw, not log-transformed. |
| QAR@K | 1 | Ratio of summed per-query mean native and matched-ranking hits on common candidates. |
| QAR-AUC | 1 | Ratio of macro native and matched AUROCs, averaging over common two-class comparisons within each query first. |
| FMAP | 0 | Observed mean rank percentile minus its uniform constrained-network expectation. A value of 0.01 equals one percentile point. |

PDC is not a fraction of bias; the additive intervention preserves individual rankings. QAR > 1 indicates an assignment advantage under the specified comparison population, not biological specificity. FMAP > 0 indicates favorable placement relative to the chosen margins, which can reflect shared candidate preferences as well as pair-specific information.

Primary generic QAR uses all exact-degree matched queries in the test panel (queries with held-out positives or explicit AUROC background labels), excludes self-comparisons, intersects both eligible candidate lists, and assigns fractional credit at top-K ties. For retrieval, nonempty common masks with no retained positives contribute zero hits to both rankings; empty intersections are excluded. QAR-AUC only uses common pairs with both classes. Undefined ratios are not imputed.

FMAP preserves held-out row and column margins, eligibility, and per-query counts in log2 bins of observed candidate degree. Tied scores receive average ranks. Percentiles require more than one eligible candidate. The sampler reports constraint checks, chain mobility, split rank R-hat, and approximate mean ESS/MCSE. These are numerical diagnostics, not biological uncertainty. A constant trace, zero moves, or poor mixing must be investigated. The generic workflow does not claim that finite-chain diagnostics establish uniform sampling or exact agreement with every archived protocol.

## Advanced analysis and study reproduction

See [paper reproduction](PAPER_REPRODUCTION.md) for what has been verified, application-specific settings and separate companion archives. The manuscript also includes controlled synthetic experiments, feature interventions, sampling sensitivities, separately conditioned degree strata, uncertainty analyses and literature comparators. Those are not automatically reproduced by the generic `analyze` command.

For existing rectangular score matrices and separate train/test/background files, see [matrix interface](LEGACY_MATRIX_INTERFACE.md). Selected adaptations of AWARE, CoLiPE and XSwap remain available in the matrix interface; they are not upstream executables. Use `mir-radar evaluate --help` for advanced options.

Run software checks with `python -m pytest -q` after installing pytest. See [current reproducibility validation](VALIDATION_RC3.md), [usability validation](VALIDATION_RC2.md), and [initial scientific validation](VALIDATION_RC1.md).

## Troubleshooting

| Situation | What to check |
|---|---|
| No AUROC or PDC estimate | Supply the intended labeled background (`0`) as well as held-out positives (`1`). Do not fabricate negative labels. |
| No QAR estimate | Check the exact-degree matching coverage, common candidate lists, and denominator. A different matching rule changes the reference question. |
| FMAP unavailable or chain warning | Inspect the candidate mask, positive counts and chain diagnostics. Increase sampling only if warranted; a longer run cannot resolve a structurally immobile reference. |
| Output directory already contains files | Use `--output` with a new directory. |
| Memory limit exceeded | The standard interface internally materializes dense arrays even for nonrectangular inputs. The default `--max-dense-gib 4` applies a conservative size guard, not a guarantee of total process memory. Analyze independent panels separately when scientifically appropriate. |

The generic degree-offset PDC uses raw counts. The HMDD archive-specific discrepancy and its separate log-scale recalculation are described in [numerical validation](VALIDATION_RC3.md) and [paper reproduction](PAPER_REPRODUCTION.md). Do not interpret the standard run as a replay of every manuscript protocol.
