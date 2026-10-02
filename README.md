# Wu_2021 baseline benchmark v1.3

This repository benchmarks three independently executed Wu_2021 GRN baselines
against a frozen PSPF v1.6.23 comparator:

- GRNBoost2 (Arboreto)
- GENELink
- PMF-GRN

PSPF is not trained, copied, or imported here. The runtime reads only the
committed `frozen_contracts/wu_2021_pspf_v1.6.23` snapshot and validates the
configured, read-only v1.6.23 frozen result before reporting its single Joint
metric row.

The algorithm adapter files are byte-preserved from v1.2 and are checked on
every formal run:

| File | SHA256 |
| --- | --- |
| `grnboost2_adapter.py` | `79afd586a16a56f21d28d8d04939633c548b49f10b828ce8388da0daedc1c798` |
| `genelink_adapter.py` | `cd7a8e37d0c3a4294c54d342f91bbd27da09b54ed035643b1e514e728b75bd11` |
| `pmf_grn_adapter.py` | `5d51f63628f184de4e98892aae110da4f54b452b76acb7d8a5dfae0174a63983` |

See [the contract guide](docs/CONTRACT.md), [reproduction guide](docs/REPRODUCTION.md),
and [release guide](docs/RELEASE.md).

## Local setup

Copy `config/baseline_config.example.json` to
`config/baseline_config.local.json`. The local file is ignored. Set all of the
following environment variables before invoking the runner:

`WU_BASELINE_COGAPS_H5AD`, `WU_BASELINE_WU_PREPROCESSING_ROOT`,
`WU_BASELINE_RAW_UMI_ROOT`, `WU_BASELINE_CELL_METADATA_CSV`,
`WU_BASELINE_TF_CSV`, `WU_BASELINE_PSPF_FROZEN_ROOT`,
`WU_BASELINE_OUTPUT_DIR`, `WU_BASELINE_PYTHON`, and
`WU_BASELINE_V12_RESULTS_DIR`.

Undefined or empty variables are hard failures before training. The example
configuration intentionally contains no machine path.

## Commands

```powershell
./run_wu_baselines.ps1 -Preflight
./run_wu_baselines.ps1 -Smoke
./run_wu_baselines.ps1 -Method all
```

The complete formal run produces exactly five files in the configured output
directory: the performance table, per-seed metrics, consolidated sealed
scores, fairness audit, and run manifest. Runtime intermediates are removed on
success.

## Scope and licenses

The benchmark glue and snapshot are MIT licensed; see [LICENSE](LICENSE).
Bundled upstream baseline implementations retain their own licenses; see
[NOTICE](NOTICE) and `third_party/THIRD_PARTY_MANIFEST.json`.
