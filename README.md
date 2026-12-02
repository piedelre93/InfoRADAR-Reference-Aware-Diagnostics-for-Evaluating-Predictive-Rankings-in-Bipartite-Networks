# InfoRADAR: Reference-Aware Diagnostics for Evaluating Predictive Rankings in Bipartite Networks

When a prediction model ranks diseases for a miRNA, protein targets for a drug, or ligands for an RNA binding site, a high global discrimination score does not necessarily mean that the ranking is useful for the entity being investigated. InfoRADAR helps characterize what these rankings provide for candidate selection.

The toolkit evaluates exported prediction scores using conventional discrimination and retrieval measures, a reference based on the number of documented associations, and three complementary diagnostics. It requires no access to the trained model and no model refitting.

| Diagnostic | Scientific question |
|---|---|
| **Pooled-discrimination contrast (PDC)** | How much does pooled AUROC change when score levels vary across queries but each candidate ranking remains unchanged? |
| **Query-assignment robustness (QAR)** | Does a query's own ranking recover its held-out associations better than rankings from comparable queries? |
| **Fixed-margin association placement (FMAP)** | Do held-out associations occupy higher positions than expected when links are rearranged while rankings and specified network properties remain fixed? |

InfoRADAR is distributed under the Python package name `mir-radar`. The current version is `0.2.0rc3` (release candidate). Follow the instructions below to evaluate your own predictions, or use the [paper reproduction guide](docs/PAPER_REPRODUCTION.md) to recalculate selected results from the accompanying study.

## 1. Install

Download and extract the repository. Open a terminal in the extracted folder with Python 3.10 or later installed.

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Linux or macOS:

```bash
source .venv/bin/activate
```

On Windows PowerShell, use `.venv\Scripts\Activate.ps1` instead. Then install the toolkit:

```bash
python -m pip install .
info-radar --version
```

A GPU is not required. A Conda installation is also available in the [user guide](docs/USER_GUIDE.md).

## 2. Try the toolkit

The following commands create a small synthetic dataset and calculate its diagnostics:

```bash
info-radar example --output example
info-radar analyze --predictions example/predictions.csv --known example/known_associations.csv --k 5,10,15 --output results_example
```

Open `results_example/report.html` in your browser. The example is independent of the synthetic experiments in the manuscript. Its FMAP estimate is exploratory.

## 3. Prepare your data

Two CSV files are sufficient for the standard workflow. A **query** is the entity for which you want to prioritize candidates, such as a miRNA or a drug. A **candidate** is a potential association partner, such as a disease or a protein target.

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

| Column | Contents |
|---|---|
| `query_id` | Query identifier |
| `candidate_id` | Candidate identifier |
| `score` | Model prediction (higher is better by default) |
| `label` | `1`: held-out documented association; `0`: unannotated pair selected as AUROC background; blank: candidate used for ranking only |

Include the scores of **all candidates in the intended rankings**, even if only a subset is used to calculate the area under the receiver operating characteristic curve (AUROC). For example, if you rank 500 diseases for a miRNA but use 20 unannotated diseases to calculate AUROC, retain all 500 scores and mark only the designated background pairs with `0`. A zero label does not establish biological inactivity or the absence of an association.

Candidate lists may differ between queries. Missing pairs are excluded from evaluation rather than assigned a score of zero. Evaluate each model, fold, seed or independent screening block separately. At least one held-out association is required.

### `known_associations.csv`

```csv
query_id,candidate_id
q1,c4
q2,c3
q3,c1
```

Provide the complete reference network of documented associations, usually the training associations. InfoRADAR counts how many documented partners each entity has (its **degree**) and excludes known associations from the candidate rankings. The reference network may include entities outside the prediction panel; their associations still contribute to the degree counts.

Use consistent identifiers in both files. If scores for known associations are included in `predictions.csv`, leave their labels blank. Held-out associations and AUROC background pairs must not overlap with known associations. A header-only reference file is appropriate only when the observed reference network is genuinely empty.

## 4. Evaluate your predictions

Place both CSV files in the current folder and run:

```bash
info-radar check
info-radar analyze
```

The first command checks the files and reports the available evaluation pairs, candidate coverage and potential matched-query comparisons. The second repeats these checks and calculates the metrics. The user must confirm that the candidate lists and reference network represent the intended scientific evaluation.

The default candidate budgets are 10, 20 and 50. If a list contains fewer than K candidates, K is capped at its size. Choose budgets that reflect the number of candidates you would investigate experimentally. For example, to evaluate the first 20 candidates when lower scores are preferable (as for some docking energies):

```bash
info-radar analyze --score-direction lower --k 20 --output results_top20
```

Use a new output directory for each run. The default analysis includes an exploratory FMAP estimate. For a first assessment without FMAP randomization, use `--profile deterministic`; for longer FMAP sampling, use `--profile thorough`. The longer profile still requires an assessment of chain mixing and numerical precision. See the [user guide](docs/USER_GUIDE.md) for centering options, application-specific settings and sampling details.

## 5. Interpret the results

Start with `results/report.html`. The report presents conventional metrics alongside PDC, QAR and FMAP, including their reference values and evaluation coverage. `results/metrics.csv` contains the numerical summary, while `results/summary.json` records the parameters, denominators, input hashes and diagnostic details.

### Conventional performance

Pooled AUROC compares labeled pairs across the evaluation population. Macro query-wise AUROC averages discrimination within queries containing both classes, giving each query equal weight. Macro Recall@K measures the mean fraction of eligible held-out associations recovered among the first K candidates of each query with held-out associations. Mean reciprocal rank (MRR) describes how early the first held-out association appears. At a top-K score tie, retrieval credits are fractional, corresponding to uniform tie-breaking. InfoRADAR reports these metrics for both the model and a ranking based on candidate degree.

### Reference-aware diagnostics

**PDC (neutral reference: 0).** The standard workflow subtracts each query's mean score over its eligible candidates from its scores and recalculates pooled AUROC on the same labeled pairs. The reported contrast is centered minus original AUROC. For example, a PDC of -0.07 means that pooled AUROC decreases by 0.07 although the candidate order within each query is unchanged. The workflow also measures the change in pooled AUROC after adding raw query degree to raw candidate-degree scores. Each PDC value refers to its specific additive intervention and evaluation pairs; it does not quantify the fraction of model bias.

**QAR (neutral reference: 1).** The toolkit compares each query's held-out associations using its own ranking and rankings from other queries with the same observed degree. Both rankings use the intersection of their eligible candidates. QAR@K first averages the hit counts across matched comparisons for each query, then divides the sum for native rankings by the sum for matched rankings. A ratio of 1.20 means that the native rankings recover 20% more held-out associations in this comparison. QAR-AUC instead compares macro query-wise AUROC on common labeled pairs containing both classes. A ratio above one supports an assignment advantage under the chosen matching rule, not biological specificity by itself.

**FMAP (neutral reference: 0).** The toolkit holds rankings fixed and rearranges held-out associations while preserving the number of held-out links per query and candidate, candidate eligibility and per-query link counts within candidate-degree groups (log2 bins by default). Tied scores receive average ranks. FMAP is the observed mean rank percentile minus the expected mean under the uniform constrained-network reference. A value of +0.01 means that documented associations rank one percentile point higher on average than expected. Both shared candidate preferences and pair-specific preferences can contribute to positive FMAP.

The three diagnostics describe different properties of the rankings. In the supplied synthetic example, QAR@10 is 1.3125, yet macro Recall@10 is 0.875 for the model and 1.000 for the candidate-degree reference. The native rankings therefore have a retrieval advantage over matched alternative rankings in this example, while the degree-based ranking recovers a larger fraction of held-out associations overall. Interpret the diagnostics alongside conventional performance and their respective reference populations. InfoRADAR does not provide a universal model score or an automatic test for information leakage.

If a metric cannot be calculated, the report indicates why. For example, QAR requires comparable queries, and PDC requires labeled pairs from both classes. An unavailable estimate is not zero. Check the FMAP sampling diagnostics before using an estimate in a scientific publication.

## 6. Further information

- [User guide](docs/USER_GUIDE.md): input conventions, options, evaluation populations, detailed outputs and troubleshooting.
- [Paper reproduction](docs/PAPER_REPRODUCTION.md): selected manuscript results, companion input archives, numerical validation and remaining limitations. Run `info-radar reproduce list` to see the available commands.
- [Matrix interface](docs/LEGACY_MATRIX_INTERFACE.md): advanced configuration and compatibility with the original `mir-radar evaluate` workflow.
- [Numerical validation](docs/VALIDATION_RC3.md): executed benchmark comparisons and scope of verification. The HMDD sampling experiment has a documented raw-versus-log degree-scale discrepancy; the standard workflow uses raw degrees.

## Citation and license

If you use InfoRADAR, please cite the accompanying manuscript when available and acknowledge the relevant benchmark sources. See [CITATION.cff](CITATION.cff) for software citation details, the [MIT license](LICENSE), and [external code and data notes](docs/LICENSE_AND_EXTERNAL_CODE.md).
