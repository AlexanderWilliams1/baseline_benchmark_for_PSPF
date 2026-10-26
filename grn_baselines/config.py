"""Configuration loading for the independent Wu baseline benchmark."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from .contracts import HardContractError, require_file
from .seed_protocol import FORMAL_PROTOCOL, validate_formal_seeds


_ENV_TOKEN = re.compile(r"\$(?:\{(?P<braced>[A-Za-z_][A-Za-z0-9_]*)\}|(?P<plain>[A-Za-z_][A-Za-z0-9_]*))")


def _expand_environment(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _expand_environment(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand_environment(item) for item in value]
    if not isinstance(value, str):
        return value
    names = [match.group("braced") or match.group("plain") for match in _ENV_TOKEN.finditer(value)]
    undefined = sorted({name for name in names if not os.environ.get(name)})
    if undefined:
        raise HardContractError(f"undefined or empty environment variables in configuration: {undefined}")
    return os.path.expandvars(os.path.expanduser(value))


def load_json(path: str | Path) -> dict[str, Any]:
    source = require_file(path, "JSON configuration")
    try:
        value = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise HardContractError(f"invalid JSON configuration: {source}: {exc}") from exc
    if not isinstance(value, dict):
        raise HardContractError(f"configuration root must be an object: {source}")
    return _expand_environment(value)


def load_config(path: str | Path) -> tuple[dict[str, Any], Path]:
    config_path = Path(path).resolve()
    config = load_json(config_path)
    required = {
        "delivery_version",
        "cohort",
        "cogaps_input_h5ad",
        "wu_preprocessing_root",
        "wu_raw_data_root",
        "human_tf_csv",
        "pspf_formal_root",
        "output_dir",
        "python_executable",
        "seeds",
        "third_party_paths",
    }
    missing = sorted(required.difference(config))
    if missing:
        raise HardContractError(f"baseline configuration is missing required keys: {missing}")
    if str(config["cohort"]) != "Wu_2021":
        raise HardContractError("this benchmark is restricted to cohort Wu_2021")
    if str(config["delivery_version"]) != "1.4.0":
        raise HardContractError("this benchmark requires delivery_version 1.4.0")
    forbidden = sorted(key for key in config if any(version in key.casefold() for version in ("v1622", "v1623")))
    if forbidden:
        raise HardContractError(f"legacy PSPF comparator configuration is forbidden: {forbidden}")
    validate_formal_seeds(config["seeds"])
    if config.get("benchmark_protocol") != FORMAL_PROTOCOL:
        raise HardContractError(f"benchmark_protocol must be {FORMAL_PROTOCOL}")
    workers = config.get("parallel_workers", 1)
    if type(workers) is not int or not 1 <= workers <= 8:
        raise HardContractError("parallel_workers must be in [1, 8]")
    final_workers = config.get("pmf_final_workers", 20)
    if type(final_workers) is not int or final_workers < 1:
        raise HardContractError("pmf_final_workers must be a positive integer")
    project_root = config_path.parents[1]
    for key in ("output_dir",):
        resolved = path_from_config(config, key, config_path)
        try:
            resolved.relative_to(project_root)
        except ValueError as exc:
            raise HardContractError(
                f"{key} must remain inside the 1.4.0 project directory: {resolved}"
            ) from exc
    from .hpo_contract import selection_path
    config["_hpo_selection_path"] = str(selection_path(config_path))
    return config, config_path


def path_from_config(config: dict[str, Any], key: str, config_path: str | Path) -> Path:
    if key not in config:
        raise HardContractError(f"configuration path key is absent: {key}")
    text = _expand_environment(config[key])
    path = Path(str(text))
    if not path.is_absolute():
        path = Path(config_path).parent / path
    return path.resolve()


def output_dir(config: dict[str, Any], config_path: str | Path) -> Path:
    return path_from_config(config, "output_dir", config_path)


def nested_path(config: dict[str, Any], group: str, key: str, config_path: str | Path) -> Path:
    section = config.get(group)
    if not isinstance(section, dict) or key not in section:
        raise HardContractError(f"configuration path key is absent: {group}.{key}")
    return expand_path(section[key], Path(config_path).parent)
