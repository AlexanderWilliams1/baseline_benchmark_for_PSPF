#!/usr/bin/env python
"""Historical three-seed result-package builder, not for current formal runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path


FORMAL = (
    Path("comparison/baseline_performance.tsv"),
    Path("audit/baseline_seed_metrics.tsv"),
    Path("audit/sealed_test_scores.tsv.gz"),
    Path("audit/baseline_metric_differences.tsv"),
    Path("audit/baseline_fairness_audit.json"),
    Path("audit/run_manifest.json"),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--release-dir", type=Path, required=True)
    parser.add_argument("--asset-name", default="wu_2021_baseline_benchmark_v1.3.3_results.zip")
    args = parser.parse_args()
    results = args.results.resolve()
    files = [results / relative for relative in FORMAL]
    missing = [str(path) for path in files if not path.is_file()]
    observed = {path.relative_to(results) for path in results.rglob("*") if path.is_file()}
    if missing or observed != set(FORMAL):
        raise RuntimeError(f"formal result allowlist failed; missing={missing}, unexpected={sorted(map(str, observed-set(FORMAL)))}")
    manifest = json.loads((results / "audit/run_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("execution_status") != "COMPLETE" or manifest.get("fairness_audit_status") != "PASS":
        raise RuntimeError("formal result manifest is not complete and passed")
    args.release_dir.mkdir(parents=True, exist_ok=True)
    archive = args.release_dir / args.asset_name
    if archive.exists():
        raise RuntimeError(f"refusing to overwrite release asset: {archive}")
    with tempfile.TemporaryDirectory(prefix="wu_v13_release_") as temporary:
        package = Path(temporary)
        for source in files:
            destination = package / source.relative_to(results)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
        (package / "RESULTS_README.md").write_text(
            "# Wu_2021 baseline benchmark v1.3.3 results\n\n"
            "This historical archive contains the six listed deliverables from the complete 3-method x 3-seed run. "
            "PSPF is the read-only frozen v1.6.29 three-seed Joint comparator (17/42/101, sample SD); it was not retrained.\n\n"
            f"- PSPF source version: {manifest['pspf_v1629']['source_version']}\n"
            f"- Candidate edges: {manifest['candidate_count']}\n"
            f"- Sealed test: {manifest['test_evaluation_count']} edges / {manifest['test_positive_count']} positives\n"
            f"- Snapshot hash: {manifest['frozen_pspf_contract_snapshot']['canonical_snapshot_sha256']}\n"
            f"- Historical comparison: {manifest['historical_comparison']['status']}\n",
            encoding="utf-8",
        )
        checksums = []
        for path in sorted(package.rglob("*")):
            if path.is_file():
                checksums.append(f"{sha256(path)}  {path.relative_to(package).as_posix()}")
        (package / "SHA256SUMS.txt").write_text("\n".join(checksums) + "\n", encoding="utf-8")
        shutil.make_archive(str(archive.with_suffix("")), "zip", package)
    print(f"RELEASE_ASSET_PASS {archive} {sha256(archive)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
