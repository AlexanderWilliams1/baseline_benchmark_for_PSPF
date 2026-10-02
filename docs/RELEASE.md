# Release procedure

Do not commit the local configuration or the formal results directory. The
repository release contains source, documentation, the committed snapshot,
tests, adapter checksums, and the final run report only.

After a successful formal run, make one results archive containing the five
formal output files plus `RESULTS_README.md` and `SHA256SUMS.txt`. The archive
is a GitHub Release asset; creating a remote repository, uploading the asset,
or pushing a branch is intentionally outside this project.

Before publishing, verify that:

- the five-file output allowlist passed;
- the fairness audit passed with 74,214 consolidated score rows;
- the run manifest records frozen PSPF v1.6.23 rather than retraining;
- the v1.2 regression gate passed; and
- the archive checksum and asset name are recorded in `BASELINE_RUN_REPORT.md`.
