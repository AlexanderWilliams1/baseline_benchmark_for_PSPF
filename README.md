# Wu 2021 baseline benchmark for PSPF

Reproducible predictive-ranking comparisons of **GENELink**, **GRNBoost2**, and **PMF-GRN** on Wu 2021 treatment-naive malignant epithelial cells. All three methods use the frozen PSPF candidate/split/test evaluation contract, and their sealed-test results are reported with the **PSPF v1.6.29 Joint (P+C), 20-seed** comparator. This is a predictive-ranking benchmark, **not** a validation of individual TF–target links or of PSPF support-source assignments.

The current formal workflow is **baseline v1.4.0**. Its HPO, scientific configuration, matched 20-seed roster, and method-specific training/checkpoint policies are fixed independently of sealed-test performance.

## Reproduction at a glance

```text
Wu malignant-cell CoGAPS input + raw UMI counts + human TF census
                      +
PSPF v1.6.29 source + frozen Wu prepared inputs + 20 Joint seed results
                      |
                  preflight
                      |
    development-only HPO: GENELink 45 fits; PMF-GRN 60 fits
                      |
    GENELink / GRNBoost2 / PMF-GRN: 20 formal seeds each
                      |
         sealed scores + 4-row comparison + audits
```

**Inputs are not bundled with this repository.** Use existing, verified prepared inputs or rebuild them from the same frozen PSPF sources and then pass the baseline identity checks. The two supported routes and a realistic workspace layout are in [Data preparation](docs/DATA_PREPARATION.md).

## Quick start

From the checkout at the intended commit/tag, with a validated Python environment and scientific inputs in place:

```bash
cp config/baseline_config.example.json config/baseline_config.local.json
# Edit machine paths in the local JSON; set historical_reference_results_dir to "".
python -u -m grn_baselines.cli --config config/baseline_config.local.json --preflight
python -u -m grn_baselines.cli --config config/baseline_config.local.json --hpo --genelink-workers 10 --pmf-workers 10
python -u -m grn_baselines.cli --config config/baseline_config.local.json --method all
```

Each command must succeed before starting the next. For Linux/HPC, run these through the validated Singularity/Apptainer image with all paths bind-mounted. A run-specific local config such as `config/baseline_config.server.local.json` is also supported; its HPO selection file uses the same filename stem. Keep `output_dir` inside the checkout, use a new output directory for each independent run, and keep logs outside it. Do not change scientific configuration or seeds to fit the machine.

The final full run requires **60 method–seed results**. It writes:

```text
results/
├── comparison/baseline_performance.tsv
└── audit/
    ├── baseline_seed_metrics.tsv
    ├── sealed_test_scores.tsv.gz
    ├── baseline_metric_differences.tsv
    ├── baseline_fairness_audit.json
    └── run_manifest.json
```

Formal HPO selection is stored beside the local config as `*.hpo_selection.local.json`. A complete manifest must report `execution_status=COMPLETE` and passed fairness/output audits. Source-only CI is **not** a real-data reproduction.

## Guides and source boundaries

- **[Data preparation](docs/DATA_PREPARATION.md):** Wu inputs, PSPF source/prepared/results layout, optional regeneration, evidence manifest relocation, path configuration and identity gates.
- **[Reproduction and scientific contract](docs/REPRODUCTION.md):** environments, HPO and final policies, concurrency, restart rules, outputs, optional diagnostics, and release checks.
- **[Historical checksums](CHECKSUMS.md)** and **[NOTICE](NOTICE):** legacy reference digests and third-party/source attribution; historical releases are not current formal instructions.

The authoritative commands are in `grn_baselines/cli.py`. `run_wu_baselines.ps1` is a legacy wrapper that does not orchestrate HPO. The standalone scripts in `tools/` (including `build_release_results.py`, `summarize_existing_results.py` and `verify_v1_3_3_delivery.py`) are **historical 1.3.3 workflows**, not called by the current formal CLI and not suitable for releasing v1.4.0 artifacts without revision. Historical pilot and full-4,000-epoch diagnostic entry points must not be used as formal HPO selection.

For upstream study design and input preparation see [PSPF](https://github.com/AlexanderWilliams1/PSPF), [PSPF-CoGAPS](https://github.com/AlexanderWilliams1/PSPF-CoGAPS), and [data_preprocess_for_PSPF](https://github.com/AlexanderWilliams1/data_preprocess_for_PSPF). Scientific inputs, local configs, environments, trained models, and result files are kept outside version control.
