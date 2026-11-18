# Data preparation: Wu 2021 baseline benchmark

The baseline CLI does **not** download or prepare PSPF study inputs automatically. It needs (1) the Wu malignant-cell CoGAPS **input expression** and processed cell metadata, (2) original Wu UMI counts for PMF-GRN, (3) the independent BEELINE human TF census, (4) **PSPF v1.6.29 formal-v4** source plus a matching frozen prepared-input directory and base configuration, and (5) the completed **20-seed** PSPF Wu Joint View A predictions and metrics.

Use an **existing, verified** PSPF prepared directory when it matches the completed PSPF formal results. Regeneration is an alternative only when the exact upstream sources are available; matching 960 genes and 86 TFs alone is insufficient. Baseline preflight rebuilds the PSPF contract, verifies exact identities/hashes and refuses inconsistent artifacts.

## Suggested workspace (not a required archive layout)

```text
<WORKSPACE>/
├── baseline_benchmark_for_PSPF/                # baseline checkout
│   ├── config/baseline_config.<name>.local.json
│   └── results_<name>/                          # new baseline outputs
├── baseline.sif                                 # optional Singularity/Apptainer image
├── PSPF/                                        # matching v1.6.29 PSPF source checkout
│   ├── grn_audit/_frozen_core.py
│   ├── configs/formal_20261015/wu_2021.base.json
│   └── frozen_inputs/
│       ├── formal_seed_registry_20261015.json
│       └── formal_v4_hyperparameters_20261015.json
├── input/                                       # external input data, read-only
│   ├── data_preprocess_dataset/
│   │   ├── input/Wu/Data_Wu2021_Breast/
│   │   │   ├── Exp_data_UMIcounts.mtx
│   │   │   ├── Genes.txt
│   │   │   └── Cells.csv                        # raw-cell index
│   │   └── output_of_datapreprocess/Wu2021/
│   │       ├── cogaps_input.h5ad
│   │       └── cell_metadata.csv                # processed malignant-cell metadata
│   └── PSPF/input/
│       ├── human-tfs.csv
│       ├── cogaps_results/Wu2021/
│       └── evidence/wu_2021/
├── pspf_formal_results/wu_2021/                 # 20 completed PSPF seed_* dirs
└── pspf_prepared/                               # only if rebuilding
    ├── prepared_inputs/wu_2021/
    └── wu_2021/run_config.generated.json
```

This arrangement is illustrative. Keep raw/preprocessed/PSPF-result inputs outside the baseline checkout and read-only. Reference files in place, rather than copying them into the benchmark. The PSPF formal code, prepared inputs, base config and results are **independently configurable absolute paths**; they need not share a parent directory. Mount each referenced path inside the selected container.

Wu `cogaps_input.h5ad` is the **expression matrix supplied to CoGAPS**, not its downstream A/P latent-feature matrices; GENELink/GRNBoost2 consume the expression. PMF-GRN reconstructs counts from `Exp_data_UMIcounts.mtx`, `Genes.txt`, and `Cells.csv`, matching processed `cell_metadata.csv` to the CoGAPS cell/gene order. The two `Cells.csv`/`cell_metadata.csv` files are not interchangeable. Baseline checks malignant-only metadata, exact ordering and count alignment.

## Route A: reuse frozen prepared inputs (preferred)

Acquire a PSPF v1.6.29 **prepared_inputs/wu_2021** directory already associated with the same 20-seed formal runs and source code. Keep the **whole directory**, not selected tables. It includes the frozen gene and TF tables, marker gate, CoGAPS summaries/realizations, CollecTRI-derived priors and effects, TRRUST supervision labels, and prepared-input provenance. Also obtain the matching **original generated Wu run config**, PSPF source, seed registry/HPO file and completed sealed predictions. Never substitute v1.6.28 or a single primary run.

The baseline's `formal_v4.py` builds a new **runtime** snapshot from the actual supplied prepared inputs and PSPF code. It checks 960 nodes, 86 TFs, 82,474 candidate edges, 8,246 sealed-test edges with 13 positives, frozen split/candidate hashes, the 20-seed roster, View A artifacts and evaluated metrics. Runtime materialization does not retrain PSPF or change the source files.

## Route B: regenerate matching PSPF prepared inputs (only if necessary)

Use the current [PSPF data preparation guide](https://github.com/AlexanderWilliams1/PSPF/blob/main/docs/DATA_PREPARATION.md) and the exact source versions/materials underlying the completed PSPF results. The PSPF commands below exist in current `grn_audit.cli`. This prepares inputs **only**, not PSPF model training.

1. Use the matching Wu preprocessing and complete CoGAPS results, frozen `collectri_evidence.json`, `trrust_evidence.json`, `evidence_manifest.json` and independent `human-tfs.csv`. Avoid a fresh OmniPath retrieval as a stand-in for the frozen evidence. Ensure the manifest's `production_contract.frozen_snapshot_directory` points to the **local** `sources.evidence_directory`. The evidence JSON byte contents and manifest response hashes must remain intact. Use a local working copy/PSPF's documented evidence relocation procedure when an archive's paths differ.
2. In `<WORKSPACE>/PSPF`, create `configs/workflow_config.wu.local.json` from `configs/workflow_config.wu.example.json` and set:

| Workflow JSON field | Suggested value |
|---|---|
| `sources.independent_tf_universe` | `<WORKSPACE>/input/PSPF/input/human-tfs.csv` |
| `sources.preprocessing_output_dir` | `<WORKSPACE>/input/data_preprocess_dataset/output_of_datapreprocess/Wu2021` |
| `sources.cogaps_results_dir` | `<WORKSPACE>/input/PSPF/input/cogaps_results/Wu2021` |
| `sources.evidence_directory` | `<WORKSPACE>/input/PSPF/input/evidence/wu_2021` (or an updated local evidence copy) |
| `outputs.prepared_inputs_dir` | `<WORKSPACE>/pspf_prepared/prepared_inputs/wu_2021` |
| `outputs.run_config` | `<WORKSPACE>/pspf_prepared/wu_2021/run_config.generated.json` |
| `outputs.full_run_output_dir` | a **new, unused path**, not used for baseline training |
| `outputs.frozen_hyperparameters` | `<WORKSPACE>/PSPF/frozen_inputs/formal_v4_hyperparameters_20261015.json` |

3. Run from PSPF checkout (inside the matching PSPF software environment; for Singularity use an appropriate bind and a compatible image):

```bash
cd <WORKSPACE>/PSPF
python gat_support_source_audit.py inspect-sources --config configs/workflow_config.wu.local.json
python gat_support_source_audit.py verify-evidence --config configs/workflow_config.wu.local.json
python gat_support_source_audit.py prepare-workflow-inputs --config configs/workflow_config.wu.local.json --confirm-scientific-choices
python gat_support_source_audit.py verify-workflow --config configs/workflow_config.wu.local.json
```

`prepare-workflow-inputs` fails if either output already exists; it never overwrites frozen inputs. The regenerated files must match the previously completed formal-v4 run in **content and exact identity**. PSPF's own PASS verifies its local chain, but is **not sufficient** to prove identity with the existing 20-seed comparator. Run baseline `--preflight` next; an identity mismatch is a failure, not a request to relax a hash guard.

## Configure baseline paths

```bash
cd <WORKSPACE>/baseline_benchmark_for_PSPF
cp config/baseline_config.example.json config/baseline_config.<name>.local.json
```

Replace `<name>` with a real label and replace the illustrative paths in your **entire** copied JSON, rather than copying the partial table as a complete config. Key fields:

| Baseline JSON key | Suggested value/meaning |
|---|---|
| `cogaps_input_h5ad` | `<WORKSPACE>/input/data_preprocess_dataset/output_of_datapreprocess/Wu2021/cogaps_input.h5ad` |
| `wu_preprocessing_root` | matching preprocessing output directory |
| `wu_raw_data_root` | `<WORKSPACE>/input/data_preprocess_dataset/input/Wu/Data_Wu2021_Breast` |
| `cell_metadata_csv` | processed `cell_metadata.csv`, **not** raw `Cells.csv` |
| `human_tf_csv` | `<WORKSPACE>/input/PSPF/input/human-tfs.csv` |
| `pspf_formal_root` | nonempty PSPF workspace fallback; set an existing directory, e.g. `<WORKSPACE>` |
| `pspf_formal_code_root` | `<WORKSPACE>/PSPF` |
| `pspf_wu_prepared_inputs_root` | frozen directory (Route A), or `<WORKSPACE>/pspf_prepared/prepared_inputs/wu_2021` (Route B) |
| `pspf_wu_results_root` | `<WORKSPACE>/pspf_formal_results/wu_2021` |
| `pspf_wu_base_config` | matching **generated** Wu `run_config.generated.json` from the PSPF formal run; Route B uses `<WORKSPACE>/pspf_prepared/wu_2021/run_config.generated.json` |
| `historical_reference_results_dir` | `""` unless an identical 20-seed baseline reference is available |
| `output_dir` | new directory **inside** baseline checkout, e.g. `<WORKSPACE>/baseline_benchmark_for_PSPF/results_<name>` |
| `python_executable` | executable accessible to the runtime; inspect actual container/environment |
| `parallel_workers` | final run workers for `--method all` and non-PMF single method |
| `pmf_final_workers` | final workers for `--method pmf_grn` only |

**Important frozen-config distinction:** `configs/formal_20261015/wu_2021.base.json` is a tracked *template/base configuration*. Baseline's `formal_v4.py` expects a **generated primary Wu configuration** with its actual `inputs` bound to frozen prepared files and the primary seed identity (4217). Passing the unmodified tracked base file in place of the generated config is **not guaranteed** to work; use the matching generated config and verify its contents. This is a source-identity requirement, not merely a path preference.

The example JSON contains the exact formal seed roster and scientific protocol. Keep `delivery_version=1.4.0`, `benchmark_protocol`, registered seeds, fixed HPO/model policies and source identities unchanged; tune only paths and scheduling for the host. For final PMF-GRN, the example fixes `pmf_grn.final_max_epochs=10000`, while the separately frozen HPO budget remains `4000`. Validate all paths using:

```bash
python -u -m grn_baselines.cli --config config/baseline_config.<name>.local.json --preflight
```

A valid preflight reports `PREFLIGHT_PASS` and audits the source, prior isolation, TF census, metadata, evaluation and provenance contracts. More detail: [Reproduction and scientific contract](REPRODUCTION.md).

## External source references

- [PSPF input preparation](https://github.com/AlexanderWilliams1/PSPF/blob/main/docs/DATA_PREPARATION.md) and [PSPF reproduction](https://github.com/AlexanderWilliams1/PSPF/blob/main/docs/REPRODUCIBILITY_GUIDE_EN.md)
- [Preprocessing repository](https://github.com/AlexanderWilliams1/data_preprocess_for_PSPF) and [CoGAPS repository](https://github.com/AlexanderWilliams1/PSPF-CoGAPS)
- Study inputs: Zenodo DOI `10.5281/zenodo.22979436`; PSPF frozen evidence: DOI `10.5281/zenodo.24283895`. Check actual publication/access and file identities before presenting records as freely downloadable. Archived environment record: DOI `10.5281/zenodo.23060002`.

Availability of an external DOI is not proof that all frozen PSPF prepared/result artifacts are contained in that archive. Do not infer an archive layout from this example.
