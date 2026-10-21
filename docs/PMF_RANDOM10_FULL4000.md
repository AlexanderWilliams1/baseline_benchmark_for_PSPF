# PMF-GRN full-budget Expanded Random Search diagnostic

Run from the independent test branch only. This is **not** the combined formal `--hpo` command and does not produce the official `*.hpo_selection.local.json`.

- Exactly 20 unique configurations sampled uniformly **without replacement** from the explicitly expanded 96 discrete combinations (A: 8 original values; U: 2, 5, 10, 20; Annealing: 1, 10, 20) using frozen search seed `20261021`.
- Each of the twenty configurations is evaluated at HPO biological seeds **17, 42, 101**, giving **60 independent fits**.
- Each fit trains for exactly **4,000 epochs**; the prior-validation best checkpoint AUPRC is recorded. The existing `patience=100` is disabled for these fits; all other author-compatible training parameters and prior-row holdout stay unchanged.
- Select the descriptive winner by average held-out target-row CollecTRI prior AUPRC across three seeds. Also report AUROC measured at each seed's AUPRC-selected epoch, including three-seed means and SDs; AUROC never controls checkpoint or configuration selection. Preserve individual seed results and choose earliest frozen candidate index on exact mean ties.
- No sealed-test evaluation, automated search-range expansion, use of prior SMAC performance to select candidates, or mutation of formal selection files.
- Default request is **10 concurrent spawned Python processes**, each single-threaded for PMF. Effective concurrency is capped by CPU affinity, cgroup CPU quota, and a conservative estimated 2 GiB available memory per worker. This is a conservative startup estimate, not live process autoscaling.
- The independent experiment writes to `output_dir/pmf_random20_full4000/report.json`, individual trial JSON artifacts, and shared model input snapshots. Existing output directories are never overwritten. A failed run may leave partial results; the current entrypoint is intentionally not a resume protocol.

## Command

```bash
singularity exec --bind /mnt/DATA:/mnt/DATA --pwd /mnt/DATA/home/lenin823543/baseline_benchmark_for_PSPF /mnt/DATA/home/lenin823543/baseline.sif python -u -m grn_baselines.cli --config config/baseline_config.local.json --pmf-random20 --pmf-workers 10
```

The formal benchmark is **not authorized** to consume this standalone diagnostic selection without a separate, explicitly audited selection-contract change. Verify identity and results before considering promotion.
