"""Small native API smoke checks that do not touch Wu input files."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from .contracts import HardContractError, atomic_json


def run_smoke(output_dir: str | Path) -> int:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    project = Path(__file__).resolve().parents[1]
    results: dict[str, str] = {}
    try:
        sys.path.insert(0, str(project / "third_party" / "arboreto"))
        from arboreto.algo import grnboost2
        from distributed import Client, LocalCluster
        from .methods.grnboost2_adapter import patch_arboreto_dask_compatibility, patch_arboreto_scipy_compatibility

        patch_arboreto_dask_compatibility()
        patch_arboreto_scipy_compatibility()

        cluster = LocalCluster(n_workers=1, threads_per_worker=1, processes=False, dashboard_address=None)
        client = Client(cluster)
        try:
            table = sp.csc_matrix(np.arange(40, dtype=float).reshape(8, 5))
            links = grnboost2(table, gene_names=[f"G{i}" for i in range(5)], tf_names=["G0", "G1"], client_or_address=client, seed=17)
            results["grnboost2"] = f"PASS:{len(links)}"
        finally:
            client.close()
            cluster.close()
    except Exception as exc:
        raise HardContractError(f"GRNBoost2 native smoke failed: {exc}") from exc
    try:
        source = project / "third_party" / "genelink" / "Code" / "scGNN.py"
        spec = importlib.util.spec_from_file_location("smoke_genelink_scgnn", source)
        if spec is None or spec.loader is None:
            raise RuntimeError("GENELink source cannot be loaded")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        model = module.GENELink(8, 4, 3, 2, 2, 1, 1, 0.2, torch.device("cpu"), "MLP", "mean")
        feature = torch.randn(5, 8)
        adjacency = torch.sparse_coo_tensor(torch.tensor([[0, 1, 2, 3], [1, 0, 3, 2]]), torch.ones(4), (5, 5))
        output = model(feature, adjacency.coalesce(), torch.tensor([[0, 1], [2, 3]], dtype=torch.long))
        if tuple(output.shape) != (2, 2):
            raise RuntimeError(f"unexpected GENELink output shape: {tuple(output.shape)}")
        results["genelink"] = "PASS"
    except Exception as exc:
        raise HardContractError(f"GENELink native smoke failed: {exc}") from exc
    try:
        sys.path.insert(0, str(project / "third_party" / "pmf_grn"))
        from modules.pmf import Gaussian3M
        import pyro

        pyro.clear_param_store()
        pyro.set_rng_seed(17)
        data = torch.rand(6, 5)
        prior = torch.full((5, 2), 0.5)
        model = Gaussian3M(num_u=6, dim_u=2, V_prior_hparams=prior, dataset_size=6, use_gpu=False, use_mask=False)
        svi = pyro.infer.SVI(model.model, model.guide, pyro.optim.Adam({"lr": 0.001}), loss=pyro.infer.Trace_ELBO())
        svi.step(torch.arange(6), torch.zeros(6, 2), data, 1.0, None)
        if "A_means" not in pyro.get_param_store():
            raise RuntimeError("Gaussian3M did not initialise A_means")
        results["pmf_grn"] = "PASS"
    except Exception as exc:
        raise HardContractError(f"PMF-GRN native smoke failed: {exc}") from exc
    atomic_json({"status": "PASS", "results": results, "training_performed": False}, root / "smoke_report.json")
    print("SMOKE_PASS")
    return 0
