"""scANVI scalability runs (appends to scalability_main.csv). Runs in the .venv (scvi-tools)."""
from __future__ import annotations
import argparse, sys, time, gc
from pathlib import Path
import pandas as pd

REPO = Path("/mnt/work3/yuyasato/libs/scDistill")
sys.path.insert(0, str(REPO / "benchmarks/6_Scalability/src"))
import anndata as ad
from run_scalability_main import make_sized, prepare, peak_rss_mib, cuda_peak_mib, reset_memory

OUT = REPO / "benchmarks/6_Scalability/results/scalability_main.csv"
COVID = REPO / "benchmarks/3_RealData/data/covid/combined_qc.h5ad"


def run_scanvi(adata, max_epochs):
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
    return time.perf_counter() - t0, cuda_peak_mib(), peak_rss_mib()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[10000, 25000, 50000, 93748])
    ap.add_argument("--max-epochs", type=int, default=20)
    args = ap.parse_args()

    base = ad.read_h5ad(COVID)
    if "counts" not in base.layers:
        base.layers["counts"] = base.X.copy()
    print(f"base {base.shape}", flush=True)

    rows = []
    for n in args.sizes:
        proc = prepare(make_sized(base, n))
        try:
            dt, gpu, cpu = run_scanvi(proc.copy(), args.max_epochs)
        except Exception as e:
            print(f"scANVI n={n} FAIL: {e}", flush=True)
            dt, gpu, cpu = float("nan"), float("nan"), float("nan")
        rows.append({"method": "scANVI", "n_cells": n, "max_epochs": args.max_epochs,
                     "runtime_s": dt, "peak_gpu_mib": gpu, "peak_cpu_mib": cpu})
        print(f"scANVI n={n}: {dt:.1f}s cpu={cpu:.0f}MiB", flush=True)
        gc.collect()

    df = pd.read_csv(OUT)
    df = (pd.concat([df, pd.DataFrame(rows)])
          .drop_duplicates(["method", "n_cells"], keep="last")
          .sort_values(["n_cells", "method"]))
    df.to_csv(OUT, index=False)
    print("appended scANVI rows", flush=True)


if __name__ == "__main__":
    main()
