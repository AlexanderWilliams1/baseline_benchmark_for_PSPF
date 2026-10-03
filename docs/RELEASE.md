# Release procedure

Do not commit local machine configuration or formal result directories.
After a passed complete run or passed consolidation, archive the five formal
files plus `RESULTS_README.md` and `SHA256SUMS.txt` with
`tools/build_release_results.py`. The default asset name is
`wu_2021_baseline_benchmark_v1.3.2_results.zip`.

Before publishing verify that:

- the five-file allowlist and fairness audit passed;
- sealed baseline scores total 74,214 rows (three methods x three seeds);
- PSPF is the read-only v1.6.28 Joint comparator at seeds 17/42/101;
- all four rows report mean and sample SD, excluding PSPF primary seed 4217;
- any configured historical comparison passed evaluation identity checks;
- consolidated manifests distinguish retained versus corrected runs and report
  `training_performed=false` for the summary itself; and
- archive checksums and source artifact lineage are preserved.

A consolidated table is complete for reporting; it does not claim a complete
new training run. PR review, merging and remote release publication remain
separate user-controlled actions.
