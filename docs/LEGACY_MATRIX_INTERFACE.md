# Legacy matrix interface and v0.1.2 validation history

For the current recommended workflow see the root README. Historical PDC values below use the legacy logarithmic offset; they are not results for the corrected manuscript.

**miR-RADAR** is a model-agnostic Python toolkit for evaluating and interpreting ranked predictions in bipartite association problems, including miRNA–disease, drug–target and gene–phenotype prediction. Given a **query × candidate score matrix**, the known training associations and a held-out test set, it computes retrieval metrics (Recall@K, Precision@K, MRR and NDCG) and three reference-aware diagnostics: **PDC**, which measures changes in pooled discrimination under defined score interventions; **QAR**, which compares each query's ranking with matched donor rankings; and **FMAP**, which evaluates association placement against a constrained-network reference. With sampled comparison pairs, it also computes AUROC, AUPRC and degree-aware controls; optional modules add literature-based bias and network-randomization comparators. The toolkit accepts **rectangular matrices of arbitrary size**, does not require retraining prediction models, and exports documented JSON/CSV reports, eligibility counts, reproducibility settings and optional Monte Carlo traces.

## 1. Create and activate the Conda environment

```bash
conda env create -f environment.yml
conda activate mir-radar
mir-radar --version
```

If the environment already exists, use `conda env update -f environment.yml --prune`.

## 2. Prepare your files

| Required file | Shape / columns | Meaning |
|---|---|---|
| `scores.csv` | Wide table: first column `query_id`; remaining column headers are candidate IDs | Row × column predicted scores, any number of rows/columns |
| `train.csv` | `query_id,candidate_id` | Documented training-positive pairs |
| `test.csv` | `query_id,candidate_id` | Documented held-out positive pairs |
| `background.csv` | `query_id,candidate_id` | Sampled unannotated comparison pairs for AUROC, AUPRC, PDC and degree controls (optional) |
| `eligibility.csv` | `query_id,candidate_id` | Explicit eligible query/candidate cells, if not all nontraining pairs are allowed (optional) |

IDs are **strings** and must be unique along each matrix axis. The order of files `train/test/background` does **not** matter: each pair is mapped by ID. Unknown IDs, overlaps and duplicates cause explicit errors. Common biological aliases `mirna,disease_id` are accepted in edge lists.

**Other score formats:** `.tsv` wide matrix; `.npz` with `scores`, `query_ids`, `candidate_ids`; `.npy` with `--query-ids queries.csv --candidate-ids diseases.csv`. SciPy CSR/CSC `.npz` is accepted with those two ID sidecars. Internally the current prototype densifies sparse scores, with a configurable RAM guard (`--max-dense-gib`, default 4 GiB). Sparse zeros are interpreted as real score zero, not missing predictions.

## 3. Run a complete reproducible example

```bash
mir-radar make-demo --queries 12 --candidates 20 --output demo
mir-radar evaluate \
  --scores demo/scores.csv \
  --train demo/train.csv \
  --test demo/test.csv \
  --background demo/background.csv \
  --output outputs/demo \
  --ks 10,20,50 --qar-k 50 \
  --fmap --fmap-bins none --fmap-burn 15000 \
  --fmap-draws 100 --fmap-thin 400 --fmap-chains 4 \
  --fmap-traces --xswap --xswap-permutations 100 \
  --colipe-inspired --colipe-bias --xswap-grouped
```

`--fmap-bins none` is for this tiny demonstration. For biological datasets with disease-degree stratification use `--fmap-bins log2` and larger MCMC settings after inspecting convergence and mobility. To run the fast metrics without MCMC, omit `--fmap` and `--xswap`.

## 4. Outputs

```
outputs/demo/
  summary.json              # all estimands, eligibility counts, methods, caveats
  run_config.json           # full command arguments and random seeds
  per_query_retrieval.csv   # macro retrieval source rows
  per_query_sampled_auc.csv # AUROC/AP per eligible query
  per_query_qar.csv         # exact donor matching and symmetric-mask hits
  fmap_traces.npz           # if --fmap-traces: MCMC chains x draws x 3 strata
  edge_swap_prior.npz       # if --xswap: direct (ungrouped) Monte Carlo prior
  xswap_degree_grouped_prior.npz # if --xswap-grouped: grouped prior + analytic prior
```

`summary.json` also records **SHA-256 hashes of all inputs** and exact counts. An unavailable estimand is recorded as `NOT_ESTIMABLE` with a reason, never filled with fabricated zero values.

## 5. Available diagnostics and metrics

| Section | Implemented measures | Conditions |
|---|---|---|
| Retrieval | macro Recall@K, Precision@K, expected tie-aware hits@K, NDCG@K, MRR, AP | Held-out positives; exclude training positives |
| Discrimination | sampled pooled AUROC / AUPRC; mean per-query AUROC / AUPRC | Requires `background.csv` |
| PDC | disease-degree vs disease+query-degree pooled AUROC difference; model score row-centering | Requires `background.csv`; fixed labeled pairs |
| QAR@K | native/donor top-K ratio, exact training-query-degree donors, symmetric candidate masks | Donor panel selectable; report denominators |
| QAR-AUC | sampled-pair AUROC under score-row reassignment | Requires `background.csv`; distinct from QAR@K |
| FMAP | observed minus fixed-margin conditional rank percentile; low/high contributions under a joint null (not separate stratum references) | MCMC; row, column, row-within-degree-bin and eligibility margins preserved |
| Degree-aware | exact-degree and log2-degree within-query AUROC | Requires `background.csv`; report count of comparable pairs |
| Structural | training disease-degree AUROC; degree-product prior; PA top-K overlap; score-row Spearman | Structural comparator; clarify eligible populations |
| AWARE / CoLiPE-inspired | five-view *adaptation*: PA alignment, benchmark imbalance, node-balanced view, degree strata and summary | **Not** original MATLAB CoLiPE; the last view combines the four preceding reports |
| XSwap-style | in-house bipartite 2x2-swap training-degree edge prior; model minus prior AUROC | **Not** upstream `xswap` package; sampling and mixing diagnostics reported |

**Two essential distinctions:** CoLiPE is a standalone **MATLAB** framework with a broader five-view bias-aware workflow; we expose compatible *concepts* and adapted analyses, not its entire algorithm. The original **XSwap** is a separate maintained network-permutation package; our internal swap is identified `XSwap-style`, and is not presented as the original implementation. See `docs/LITERATURE_COMPARATORS.md`.

## 6. Paper-profile reproduction gate

The earlier v0.1.2 validation archive reports **PDC with log(1+training-degree) offsets**, **QAR@50 on exact-degree test-panel donors with symmetric common masks**, and **FMAP using fixed margins, candidate masks and degree-bin constraints**. `tools/validate_zenodo_original_split.py` independently compares the toolkit's PDC and QAR with deposited original-split outputs from the scientific release. For example:

```bash
python tools/validate_zenodo_original_split.py \
  --zenodo-zip /path/to/miR_RADAR_ZENODO_SINGLE_ARCHIVE_v0.4.1rc_2026-11-04.zip
```

Independently verified against the provided Zenodo v0.4.1-rc archive: PDC +0.091060206895; Binary QAR@50 1.108789517; LambdaRank QAR@50 1.083624022 (503 eligible recipients and 22,471 ordered recipient–donor pairs). FMAP observed-percentile values also match to machine precision; the conditional Monte Carlo null still requires a full paper-profile replay. The generic matrix CLI uses the exact-degree test-panel donor rule by default. For the historical logarithmic PDC and eligible row centering use `--pdc-degree-scale log1p --pdc-center-scope eligible`. **Full FMAP paper-exact equivalence remains a separate replay gate**, including the original sampler settings, masks, chain diagnostics and archived trace comparisons; agreement of an MCMC average alone is insufficient to certify exact reproduction.

A full-GIP input encodes held-out associations by construction. Accordingly, its results are retrospective information-sensitivity audits, **not leakage-free prospective predictions**. Samples of unannotated pairs are not proven negatives.

## 7. Quality checks

```bash
pytest -q
python -m compileall -q src/mir_radar
```

For production-scale FMAP, inspect `summary.json`: acceptance rate, number of accepted cycles by length, observed-edge mobility and split R-hat. Low mobility and non-convergence require further sampler investigation before interpreting FMAP. This code is portable to any bipartite association data, but a study-specific scientifically valid null requires explicit domain knowledge about admissible candidates and margins.

## 8. Repository layout

- `src/mir_radar/` — validated I/O, retrieval/discrimination, PDC/QAR, FMAP, structural comparators, CLI.
- `tests/` — shape invariance, score/ID alignment, ties, fixed margins, end-to-end reports.
- `tools/` — external Zenodo original-split replay verifier.
- `docs/` — literature comparators, limitations, scope and future tests.
- `environment.yml`, `pyproject.toml` — reproducible Conda and command installation.

## Status and scope

**GitHub-ready research software — v0.1.2 candidate (4 November 2026).**


This is an **initial, functional GitHub candidate**, not yet a certified replacement for every study-specific script in MS/SI. It provides the unified input interface and core estimands, with explicit differences between original third-party methods and compatible adaptations. Completion of the FMAP paper-exact gate and additional large-matrix performance tests are part of the validation roadmap.

## 9. Numerically audited literature formulas (v0.1.2)

Two additional optional controls use **numerically validated, independent Python
implementations** of the cited mathematical definitions. They are **not direct
executions of the original MATLAB and C++ programs**.

```bash
mir-radar evaluate \
  --scores scores.csv --train train.csv --test test.csv \
  --background background.csv --output results \
  --colipe-bias --colipe-universe all-eligible \
  --colipe-tie-repeats 16 \
  --xswap-grouped --xswap-grouped-permutations 100 \
  --xswap-attempts-per-edge 20
```

- `colipe_original_formula_compatible` is the **global ranked-edge
  log-overlap bias functional** of Yilmaz et al.'s `computeBias.m`, using a
  training-degree-product PA reference and an explicit candidate universe.
  With `--colipe-universe sampled-test` it evaluates only sampled positive
  and background pairs; this **changes the estimand**, so report the universe.
  It is different from `--colipe-inspired`, which reports several simplified
  bias-aware views and top-K overlap fractions.
- `xswap_degree_grouped_independent` uses degree-preserving bipartite
  checkerboard swaps and **degree-class pooling** following Zietz et al.
  It differs from `--xswap`, the original in-house direct-frequency estimator.
  It reports the **original analytical edge-prior formula** on the same test
  pairs as an additional numeric comparator.

The independent comparators were tested on the recovered five HMDD v2.0
folds. Against archived audit CSVs, maximal absolute prediction differences
were <=5e-13 for grouped XSwap and Zietz's analytical formula; CoLiPE's
35 biases agreed within 1.2e-16. This is regression agreement against
**archived independent reproductions**, not package-level parity against the
upstream compiled XSwap backend or original MATLAB runtime. See
`docs/EXTERNAL_NUMERICAL_VALIDATION.md` and `docs/external_comparator_audit/`.

The original CoLiPE repository is GPL-3.0. This release does not include its
source or binaries; our separate, independently authored function implements
its published mathematical ranking-overlap definition and credits the
original publication. The original XSwap package uses BSD-2-Clause, and
remains an external optional reference, not vendored code here.

Independent legacy-audit replay (the four original input/source archives are
**not bundled**, because they have separate provenance and distribution terms):

```bash
python tools/validate_external_comparator_archives.py \
  --folds path/to/HMDDV2_FOLDS_RECOVERED.zip \
  --motifmda path/to/MotifMDA-main.zip \
  --xswap-ref path/to/test_predictions_xswap_all5.csv \
  --colipe-ref path/to/COLIPE_MATLAB_FORMULA_BIAS_ORIGINAL_SCORES_PER_FOLD.csv \
  --output external-audit-results
```

The resulting CSV files contain fold-by-fold numerical differences, while
`new_toolkit_comparator_parity.json` summarizes all validation gates.

## License

The original **miR-RADAR toolkit source code** is released under the [MIT License](LICENSE), copyright (c) 2026 Pietro Delre. The license allows reuse and modification with attribution and preservation of the copyright and license notice.

Third-party datasets (including HMDD), external model score banks, and upstream software such as CoLiPE and XSwap are **not relicensed** by this repository. Their original terms remain applicable. The independent comparator implementations included here are part of the original miR-RADAR codebase; the external upstream programs are not bundled. See [license and external code notes](docs/LICENSE_AND_EXTERNAL_CODE.md).
