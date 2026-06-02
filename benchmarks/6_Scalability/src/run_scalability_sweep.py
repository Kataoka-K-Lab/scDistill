"""
Scalability sweep across multiple dataset sizes.

Methods:
    - Harmony (embedding-only)
    - scVI (full generative)
    - scDistill (this work)

Sizes (number of cells, sampled from the COVID dataset):
    [5_000, 10_000, 25_000, 50_000, 93_748]  (93_748 = full)

For each (method, n_cells), record:
    - wall-clock seconds (training + correction)
    - peak GPU memory MiB (if CUDA) else peak RSS MiB

Writes the result to results/scalability_sweep.csv.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src"))

import anndata as ad
import scanpy as sc

import torch

OUT_CSV = REPO_ROOT / "benchmarks/6_Scalability/results/scalability_sweep.csv"
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

COVID_H5AD = REPO_ROOT / "benchmarks/3_RealData/data/covid/combined_qc.h5ad"


def peak_rss_mib() -> float:
    """Maximum RSS (Linux ru_maxrss is KiB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def cuda_peak_mib() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated() / (1024 ** 2)


def reset_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def subsample_adata(adata: ad.AnnData, n: int, seed: int = 0) -> ad.AnnData:
    if n >= adata.n_obs:
        return adata.copy()
    rng = np.random.default_rng(seed)
    idx = rng.choice(adata.n_obs, size=n, replace=False)
    return adata[idx].copy()


def prepare_adata(adata: ad.AnnData, n_top_genes: int = 2000) -> ad.AnnData:
    """Normalize/log/HVG so all methods start from the same matrix."""
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, n_top_genes=n_top_genes,
                                 flavor="seurat_v3" if "counts" in adata.layers else "seurat",
                                 batch_key="study" if "study" in adata.obs else None)
    adata = adata[:, adata.var.highly_variable].copy()
    sc.pp.scale(adata, max_value=10)
    return adata


# ---------------------------------------------------------------------------
# Runners
# ---------------------------------------------------------------------------

def run_harmony(adata: ad.AnnData) -> dict:
    import harmonypy as hm

    reset_memory()
    t0 = time.perf_counter()

    sc.tl.pca(adata, n_comps=50)
    ho = hm.run_harmony(adata.obsm["X_pca"], adata.obs, "study")
    adata.obsm["X_harmony"] = ho.Z_corr.T

    dt = time.perf_counter() - t0
    return {"runtime_s": dt,
            "peak_gpu_mib": cuda_peak_mib(),
            "peak_cpu_mib": peak_rss_mib()}


def run_scvi(adata: ad.AnnData, max_epochs: int = 50) -> dict:
    import scvi

    reset_memory()
    t0 = time.perf_counter()

    raw = adata.copy()
    if "counts" in adata.layers:
        raw.X = adata.layers["counts"]
    scvi.model.SCVI.setup_anndata(raw, batch_key="study")
    model = scvi.model.SCVI(raw)
    model.train(max_epochs=max_epochs, early_stopping=True,
                check_val_every_n_epoch=1, plan_kwargs={"lr": 1e-3})
    _ = model.get_latent_representation()

    dt = time.perf_counter() - t0
    return {"runtime_s": dt,
            "peak_gpu_mib": cuda_peak_mib(),
            "peak_cpu_mib": peak_rss_mib()}


def run_scdistill(adata: ad.AnnData, max_epochs: int = 50) -> dict:
    from scdistill import Distiller

    reset_memory()
    t0 = time.perf_counter()

    model = Distiller(adata, batch_key="study")
    model.train(n_epochs_encoder=max_epochs, n_epochs_decoder=max_epochs, verbose=False)
    _ = model.latent.student

    dt = time.perf_counter() - t0
    return {"runtime_s": dt,
            "peak_gpu_mib": cuda_peak_mib(),
            "peak_cpu_mib": peak_rss_mib()}


METHODS: dict[str, Callable] = {
    "Harmony":   run_harmony,
    "scVI":      run_scvi,
    "scDistill": run_scdistill,
}


# ---------------------------------------------------------------------------
# Sweep
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+",
                    default=[5000, 10000, 25000, 50000, 93748])
    ap.add_argument("--methods", nargs="+", default=list(METHODS),
                    choices=list(METHODS))
    ap.add_argument("--max-epochs", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    print(f"Loading {COVID_H5AD} ...", flush=True)
    full = ad.read_h5ad(COVID_H5AD)
    print(f"  full: {full.shape}", flush=True)

    if "counts" not in full.layers:
        full.layers["counts"] = full.X.copy()

    rows = []

    for n in args.sizes:
        print(f"\n=== n_cells = {n} ===", flush=True)
        sub = subsample_adata(full, n, seed=args.seed)
        proc = prepare_adata(sub)
        proc.layers["counts"] = sub[:, proc.var_names].layers["counts"].copy()
        n_cells, n_genes = proc.shape

        for m in args.methods:
            print(f"  -> {m} ...", flush=True)
            try:
                out = METHODS[m](proc.copy() if m == "Harmony" else proc.copy())
            except Exception as e:
                print(f"     [FAIL] {e}", flush=True)
                out = {"runtime_s": float("nan"),
                       "peak_gpu_mib": float("nan"),
                       "peak_cpu_mib": float("nan")}
            row = dict(method=m, n_cells=n_cells, n_genes=n_genes,
                       max_epochs=args.max_epochs, **out)
            rows.append(row)
            print(f"     runtime={out['runtime_s']:.1f}s "
                  f"gpu={out['peak_gpu_mib']:.0f}MiB "
                  f"cpu={out['peak_cpu_mib']:.0f}MiB", flush=True)
            reset_memory()

        df = pd.DataFrame(rows)
        df.to_csv(OUT_CSV, index=False)
        print(f"  [checkpoint] saved {len(rows)} rows -> {OUT_CSV}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    print(f"\nDone -> {OUT_CSV}", flush=True)


if __name__ == "__main__":
    main()
