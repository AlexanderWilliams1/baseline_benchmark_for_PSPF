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

Adapter checksums are checked before execution. GRNBoost2 and PMF-GRN retain
the v1.2 bytes; GENELink includes the evaluation-mode correction:

| File | SHA256 |
| --- | --- |
| `grnboost2_adapter.py` | `79afd586a16a56f21d28d8d04939633c548b49f10b828ce8388da0daedc1c798` |
| `genelink_adapter.py` | `f9254bf06d97a541e61b1d8b7fa290f7d297047852361bb1d4f13e6bf330c0e1` |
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


## Corrected GENELink rerun

Use branch `fix/evaluation-audit-2026-10-03`, the original inputs and
configuration, seeds `[17, 42, 101]`, and a new output directory. After
preflight, run only GENELink:

```powershell
./run_wu_baselines.ps1 -Preflight
./run_wu_baselines.ps1 -Method genelink
```

The equivalent Python entry point is
`python -m grn_baselines.cli --config config/baseline_config.local.json --method genelink`.
This performs development epoch selection, final fitting, and corrected test
scoring for GENELink only. It does not train PSPF or the other two baselines.
The method adapter does not save final model checkpoints, so the existing
runner cannot perform checkpoint-only rescoring.

The resulting manifest is `PARTIAL`: three GENELink runs are checked against
the frozen evaluation contract, without requiring absent methods. The fairness
audit reports `PASS_PARTIAL` for those results and `PASS_PENDING_RESULTS` for
the whole benchmark. The output is not a complete replacement benchmark.
Retain the old benchmark separately; consolidate the corrected GENELink rows
with the existing GRNBoost2/PMF-GRN results after checking evaluation hashes.
Do not use `-Method all` for this correction: it trains all methods and retains
the historical v1.2 metric-equivalence gate, which is inappropriate for corrected
GENELink test scores.
