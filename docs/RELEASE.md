# Release procedure

Do not commit local machine configuration or formal result directories.
After a passed complete run, archive the formal files plus `RESULTS_README.md`
and `SHA256SUMS.txt` with `tools/build_release_results.py`. The default asset
name is `wu_2021_baseline_benchmark_v1.3.3_results.zip`.

Before publishing verify that:

- the five-file allowlist and fairness audit passed;
- sealed baseline scores total 74,214 rows (three methods x three seeds);
- PSPF is the read-only v1.6.28 Joint comparator at seeds 17/42/101;
- all four rows report mean and sample SD, excluding PSPF primary seed 4217;
- any configured historical comparison passed evaluation identity checks;
- the manifest has `delivery_version=1.3.3`, `execution_status=COMPLETE`, and
  all nine method--seed runs; and
- archive checksums and source artifact lineage are preserved.

The 1.3.3 result is a complete new training run; historical values are retained
only in `baseline_metric_differences.tsv` and are never used as optimization
targets. PR review and merging remain separate from the local run audit.
