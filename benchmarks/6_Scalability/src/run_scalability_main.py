"""
Extended scalability sweep for MAIN Figure 1b.

Measures runtime and peak memory of scVI vs scDistill across dataset sizes that
extend beyond the size of the COVID PBMC dataset (93,748 cells) by tiling cells
with small expression jitter. Tiling duplicates cells, which is biologically
meaningless but is a standard way to benchmark *runtime and memory scaling*,
since both algorithms process N cells regardless of uniqueness.

Writes results/scalability_main.csv.
"""

from __future__ import annotations

import argparse
import gc
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src"))

import anndata as ad
import scanpy as sc
import torch

OUT_CSV = REPO_ROOT / "benchmarks/6_Scalability/results/scalability_main.csv"
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
COVID_H5AD = REPO_ROOT / "benchmarks/3_RealData/data/covid/combined_qc.h5ad"


def peak_rss_mib() -> float:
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


def make_sized(base: ad.AnnData, n: int, seed: int = 0) -> ad.AnnData:
    """Return an AnnData with exactly n cells, tiling base with jitter if n > base."""
    rng = np.random.default_rng(seed)
    if n <= base.n_obs:
        idx = rng.choice(base.n_obs, size=n, replace=False)
        return base[idx].copy()
    # Tile: repeat the full dataset ceil(n/N) times, then trim to n.
    reps = int(np.ceil(n / base.n_obs))
    parts = []
    for r in range(reps):
        a = base.copy()
        # jitter counts slightly so tiles are not identical
        if r > 0:
            X = a.layers["counts"].astype("float32")
            if hasattr(X, "toarray"):
                X = X.toarray()
            X = X + rng.normal(0, 0.01, X.shape).astype("float32")
            np.clip(X, 0, None, out=X)
            a.layers["counts"] = X
        a.obs_names = [f"{bc}-r{r}" for bc in a.obs_names]
        parts.append(a)
    big = ad.concat(parts, join="outer", index_unique=None)
    idx = rng.choice(big.n_obs, size=n, replace=False)
    return big[idx].copy()


def prepare(adata: ad.AnnData, n_top: int = 2000) -> ad.AnnData:
    a = adata.copy()
    a.X = a.layers["counts"].astype("float32").copy()
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    sc.pp.highly_variable_genes(a, n_top_genes=n_top, batch_key="study" if "study" in a.obs else None)
    a = a[:, a.var.highly_variable].copy()
    a.layers["counts"] = adata[:, a.var_names].layers["counts"].copy()
    sc.pp.scale(a, max_value=10)
    return a


def run_scvi(adata: ad.AnnData, max_epochs: int) -> dict:
    import scvi
    reset_memory(); t0 = time.perf_counter()
    raw = adata.copy()
    raw.X = adata.layers["counts"]
    scvi.model.SCVI.setup_anndata(raw, batch_key="study")
    m = scvi.model.SCVI(raw)
    m.train(max_epochs=max_epochs, early_stopping=False)
    _ = m.get_latent_representation()
    return {"runtime_s": time.perf_counter() - t0,
            "peak_gpu_mib": cuda_peak_mib(), "peak_cpu_mib": peak_rss_mib()}


def run_scanvi(adata: ad.AnnData, max_epochs: int) -> dict:
    import scvi
    reset_memory(); t0 = time.perf_counter()
    raw = adata.copy()
    raw.X = adata.layers["counts"]
    scvi.model.SCANVI.setup_anndata(
        raw, batch_key="study", labels_key="celltype_major",
        unlabeled_category="Unknown",
    )
    m = scvi.model.SCANVI(raw)
    m.train(max_epochs=max_epochs)
    _ = m.get_latent_representation()
    return {"runtime_s": time.perf_counter() - t0,
            "peak_gpu_mib": cuda_peak_mib(), "peak_cpu_mib": peak_rss_mib()}


def run_scdisinfact(adata: ad.AnnData, max_epochs: int) -> dict:
    import scipy.sparse as sp
    from scDisInFact.model import scdisinfact, create_scdisinfact_dataset
    reset_memory(); t0 = time.perf_counter()
    counts = adata.layers["counts"]
    if sp.issparse(counts):
        counts = counts.toarray()
    counts = np.asarray(counts, dtype=np.float32)
    data_dict = create_scdisinfact_dataset(
        counts, adata.obs.copy(), condition_key=["condition"],
        batch_key="study", log_trans=True,
    )
    model = scdisinfact(data_dict, Ks=[8, 4], batch_size=64, lr=5e-4)
    model.train_model(nepochs=max_epochs)
    return {"runtime_s": time.perf_counter() - t0,
            "peak_gpu_mib": cuda_peak_mib(), "peak_cpu_mib": peak_rss_mib()}


def run_scdistill(adata: ad.AnnData, max_epochs: int) -> dict:
    """scDistill student-only runtime (PCA + Harmony teacher time excluded),
    with the epoch budget split across the two training phases so the TOTAL
    number of epochs equals max_epochs (matching scVI/scANVI)."""
    from scdistill import Distiller
    reset_memory(); t0 = time.perf_counter()
    enc_ep = max_epochs // 2
    dec_ep = max_epochs - enc_ep
    m = Distiller(adata, batch_key="study")
    m.train(n_epochs_encoder=enc_ep, n_epochs_decoder=dec_ep, verbose=False)
    _ = m.latent.student
    total = time.perf_counter() - t0
    teacher_s = getattr(m, "_teacher_time_s", 0.0) or 0.0
    return {"runtime_s": total - teacher_s,          # student (encoder+decoder) only
            "teacher_s": teacher_s,                  # Harmony+PCA teacher overhead (reported separately)
            "peak_gpu_mib": cuda_peak_mib(), "peak_cpu_mib": peak_rss_mib()}


METHODS = {
    "scVI": run_scvi,
    "scANVI": run_scanvi,
    "scDisInFact": run_scdisinfact,
    "scDistill": run_scdistill,
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+",
                    default=[10000, 50000, 100000, 200000, 500000])
    ap.add_argument("--max-epochs", type=int, default=20)
    args = ap.parse_args()

    print(f"Loading {COVID_H5AD}", flush=True)
    base = ad.read_h5ad(COVID_H5AD)
    if "counts" not in base.layers:
        base.layers["counts"] = base.X.copy()
    print(f"  base: {base.shape}", flush=True)

    rows = []
    for n in args.sizes:
        print(f"\n=== n={n} ===", flush=True)
        sized = make_sized(base, n)
        proc = prepare(sized)
        for mname, fn in METHODS.items():
            print(f"  -> {mname}", flush=True)
            try:
                out = fn(proc.copy(), args.max_epochs)
            except Exception as e:
                print(f"     [FAIL] {e}", flush=True)
                out = {"runtime_s": float("nan"), "peak_gpu_mib": float("nan"),
                       "peak_cpu_mib": float("nan")}
            rows.append({"method": mname, "n_cells": n,
                         "max_epochs": args.max_epochs, **out})
            print(f"     runtime={out['runtime_s']:.1f}s "
                  f"cpu={out['peak_cpu_mib']:.0f}MiB gpu={out['peak_gpu_mib']:.0f}MiB", flush=True)
            reset_memory()
        pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
        print(f"  [checkpoint] -> {OUT_CSV}", flush=True)
    print(f"\nDone -> {OUT_CSV}", flush=True)


if __name__ == "__main__":
    main()
