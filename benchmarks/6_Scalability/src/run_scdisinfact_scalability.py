"""scDisInFact scalability runs (appends to scalability_main.csv).
Run with the scdisinfact micromamba env python:
  /home/yuyasato/micromamba/envs/scdisinfact/bin/python run_scdisinfact_scalability.py
"""
from __future__ import annotations
import argparse, sys, time, gc
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp

REPO = Path("/mnt/work3/yuyasato/libs/scDistill")
sys.path.insert(0, str(REPO / "benchmarks/6_Scalability/src"))
import anndata as ad
from run_scalability_main import make_sized, prepare, peak_rss_mib

OUT = REPO / "benchmarks/6_Scalability/results/scalability_main.csv"
COVID = REPO / "benchmarks/3_RealData/data/covid/combined_qc.h5ad"


def run_scdisinfact(proc, nepochs):
    from scDisInFact.model import scdisinfact, create_scdisinfact_dataset
    gc.collect()
    t0 = time.perf_counter()
    counts = proc.layers["counts"]
    if sp.issparse(counts):
        counts = counts.toarray()
    counts = np.asarray(counts, dtype=np.float32)
    meta = proc.obs.copy()
    data_dict = create_scdisinfact_dataset(
        counts, meta, condition_key=["condition"], batch_key="study", log_trans=True,
    )
    model = scdisinfact(data_dict, Ks=[8, 4], batch_size=64, lr=5e-4)
    model.train_model(nepochs=nepochs)
    return time.perf_counter() - t0, 0.0, peak_rss_mib()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[10000, 25000, 50000, 93748])
    ap.add_argument("--nepochs", type=int, default=20)
    args = ap.parse_args()

    base = ad.read_h5ad(COVID)
    if "counts" not in base.layers:
        base.layers["counts"] = base.X.copy()
    print(f"base {base.shape}", flush=True)

    rows = []
    for n in args.sizes:
        proc = prepare(make_sized(base, n))
        try:
            dt, gpu, cpu = run_scdisinfact(proc.copy(), args.nepochs)
        except Exception as e:
            import traceback; traceback.print_exc()
            print(f"scDisInFact n={n} FAIL: {e}", flush=True)
            dt, gpu, cpu = float("nan"), float("nan"), float("nan")
        rows.append({"method": "scDisInFact", "n_cells": n, "max_epochs": args.nepochs,
                     "runtime_s": dt, "peak_gpu_mib": gpu, "peak_cpu_mib": cpu})
        print(f"scDisInFact n={n}: {dt:.1f}s cpu={cpu:.0f}MiB", flush=True)
        gc.collect()

    df = pd.read_csv(OUT)
    df = (pd.concat([df, pd.DataFrame(rows)])
          .drop_duplicates(["method", "n_cells"], keep="last")
          .sort_values(["n_cells", "method"]))
    df.to_csv(OUT, index=False)
    print("appended scDisInFact rows", flush=True)


if __name__ == "__main__":
    main()
