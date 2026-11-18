"""Command-line entry point for the Wu baseline benchmark."""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import load_config, output_dir
from .contracts import HardContractError
from .runner import run_all, run_method, run_preflight
from .smoke import run_smoke


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Independent Wu_2021 GRN baseline benchmark")
    parser.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "config" / "baseline_config.local.json"))
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--preflight", action="store_true")
    group.add_argument("--method", choices=["grnboost2", "genelink", "pmf_grn", "all"])
    group.add_argument("--smoke", action="store_true")
    group.add_argument("--hpo", action="store_true", help="Run frozen GENELink and PMF-GRN hyperparameter search")
    group.add_argument("--pmf-random20", action="store_true", help="Run independent full-4000 PMF expanded random20 diagnostic")
    group.add_argument("--hpo-pilot", choices=["genelink", "pmf_grn"], help="Run isolated diagnostic development-only HPO pilot")
    parser.add_argument("--pmf-workers", type=int, default=20, help="PMF formal HPO requested workers (default 20); adaptive CPU/memory cap")
    parser.add_argument("--genelink-workers", type=int, default=23, help="GENELink formal HPO requested workers (default 23); capped by CPU/memory")
    args = parser.parse_args(argv)
    try:
        if args.pmf_random20:
            from .pmf_random10 import run_random10
            return run_random10(args.config, requested_workers=args.pmf_workers)
        if args.hpo_pilot:
            from .hpo_pilot import run_hpo_pilot
            return run_hpo_pilot(args.config, args.hpo_pilot)
        if args.hpo:
            from .hpo_runner import run_hpo
            return run_hpo(args.config, requested_workers=args.pmf_workers, genelink_workers=args.genelink_workers)
        if args.preflight:
            return run_preflight(args.config)
        if args.smoke:
            config, config_path = load_config(args.config)
            return run_smoke(output_dir(config, config_path) / "runtime" / "smoke")
        if args.method == "all":
            return run_all(args.config)
        return run_method(args.config, args.method)
    except HardContractError as exc:
        print(f"HARD_CONTRACT_FAIL: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
