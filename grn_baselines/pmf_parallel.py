"""Isolated, immutable PMF trial records for two-worker SMAC."""
import hashlib
import json
from pathlib import Path
from .contracts import HardContractError

FIELDS = ("prior_std_logit_A", "prior_std_log_U", "initial_annealing_factor")

def normalized(config):
    return {key: float(config[key]) for key in FIELDS}

def key(params):
    return hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:20]

class Objective:
    """SMAC worker callback: each Dask process gets its own Pyro ParamStore."""
    def __init__(self, config, data, prior, root, shards):
        self.config, self.data, self.prior = config, data, prior
        self.root, self.shards = root, Path(shards)

    def __call__(self, configuration, seed=0):
        from .hpo_runner import _pmf_trial
        params = normalized(configuration)
        outcome = _pmf_trial(self.config, self.data, self.prior, params, 17, self.root)
        score = float(outcome["selection_AUPRC"])
        if not 0 <= score <= 1:
            raise HardContractError("invalid PMF score")
        self.shards.mkdir(parents=True, exist_ok=True)
        path = self.shards / (key(params) + ".json")
        with path.open("x", encoding="utf8") as stream:
            json.dump({"parameters": params, "per_seed": [{"seed": 17, **outcome}]}, stream)
        return 1-score

def reconcile(shards, runhistory, count=8):
    shards = Path(shards)
    files = sorted(shards.glob("*.json"))
    if len(files) != count:
        raise HardContractError("PMF worker shards incomplete")
    entries = {}
    for file in files:
        record = json.loads(file.read_text())
        identifier = key(record["parameters"])
        if identifier != file.stem or identifier in entries:
            raise HardContractError("PMF worker shard duplicate or corrupt")
        entries[identifier] = record
    order = [key(normalized(c)) for c in runhistory.get_configs()]
    if len(order) != count or len(set(order)) != count or set(order) != set(entries):
        raise HardContractError("SMAC runhistory does not match worker artifacts")
    return [{"candidate_index": i, **entries[k]} for i, k in enumerate(order)]

def recheck(config, data, prior, params, seed, root):
    from .hpo_runner import _pmf_trial
    return _pmf_trial(config, data, prior, params, seed, root)
