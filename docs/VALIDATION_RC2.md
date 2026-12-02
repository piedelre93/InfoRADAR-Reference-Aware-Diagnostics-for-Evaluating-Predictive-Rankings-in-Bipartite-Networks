# Cycle 2: guided workflow and usability validation (2 December 2026)

Release candidate v0.2.0rc2 builds on v0.2.0rc1. The scientific estimands, defaults for candidate masks and matching, and FMAP sampler are unchanged. The long-form loader now rejects inconsistent field counts and malformed CSVs and gives clearer numeric-score errors. Floating-point conversion remains the same as rc1.

## User-facing changes

- Default filenames allow `info-radar check` and `info-radar analyze` in the input directory. Both use the same validated loader. The check previews denominators and potential exact-degree comparisons before masking; it cannot establish scientific provenance or candidate completeness.
- The analysis repeats these checks, flags missing AUROC background, limited QAR matching, zero reference degrees, singleton eligible lists and K values covering an entire candidate list. It never silently changes matching, labels or score direction.
- The default quick profile still computes all three diagnostics. A separately selected deterministic profile explicitly skips FMAP, reporting `NOT_RUN`; a longer thorough profile remains available. Undefined quantities remain missing, never imputed as zero. The FMAP status and approximate ESS/R-hat screening thresholds are usability cues, not convergence guarantees.
- The browser-readable, dependency-free HTML report includes the same values as the CSV/JSON and Markdown reports, with denominators, reference interpretations, reason codes, and chain acceptance. Inputs and old result directories are protected against accidental overwriting by normal single-process use.

## Checks executed

| Check | Result |
|---|---|
| Unit/regression suite | 38/38 passed (31 prior + 7 workflow tests) |
| Original HMDD v3.2 Binary and LambdaRank | 10/10 deterministic comparisons passed |
| RNAmigos2 Aff (3 seeds), rDock and degree reference | 60/60 deterministic comparisons passed; maximum absolute discrepancy 5.55e-16 |
| Installed example quick vs deterministic | 12/12 non-FMAP metrics exactly identical |
| Installed example rc2 vs archived rc1 | 13/13 metrics exactly identical, including FMAP at the same seed/schedule |
| Wheel build and installed entry-point smoke test outside source directory | Passed with host dependencies explicitly exposed to a new virtual environment |

Evidence is in `validation_rc2/`. The demo result is generated from the example input with the default quick profile and default K values (10,20,50); K=20 and K=50 intentionally demonstrate the coverage warning. For a meaningful toy example of smaller candidate budgets the README recommends K=5,10,15.

## Remaining limits

The host's preinstalled dependencies reside in a separate Python environment. A new venv using `--system-site-packages` and `--no-deps` did not inherit pandas (see `isolated_dependency_limit.log`); an explicit `.pth` to the host dependency directory allowed the installed-wheel smoke test to pass. This does not constitute a clean online dependency resolution or multi-platform installation test. No remote GitHub release was changed. The new guide covers generic evaluation; the full study replay, DTI parity, archived FMAP null, HMDD v2.0 and synthetic replay, and public input/DOI mapping remain release gates. The manuscript/SI still describe the earlier v0.1.2 release and must be updated after finalizing the software version and benchmark. No archived results or manuscript text were altered by this cycle.
