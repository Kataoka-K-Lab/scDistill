#!/usr/bin/env python
"""Per-celltype Null DEG FP rate using pseudobulk DESeq2.

Uses model.differential_expression() with pseudobulk DESeq2
on Healthy (Wilk) vs Healthy (Stephenson) null comparison.
Also evaluates Raw data for comparison.

Usage:
    PYTHONPATH=. uv run python benchmarks/3_RealData/test_null_deg_pseudobulk.py
"""

import os
import sys

os.environ["PYTHONUNBUFFERED"] = "1"
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
from scipy.stats import ranksums
from statsmodels.stats.multitest import multipletests

from scdistill import Distiller
from scdistill.de import PseudobulkConfig

# Paths
DATA_PATH = Path("benchmarks/3_RealData/data/covid/combined_qc.h5ad")
MODEL_DIR = Path("benchmarks/3_RealData/results/covid/scdistill_pearson/model")
OUTPUT_DIR = Path("benchmarks/3_RealData/results/covid/test")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# DE thresholds
LFC_THRESHOLD = 0.5
FDR_THRESHOLD = 0.05

# Cell types with sufficient samples in both studies
TARGET_CELLTYPES = ["B", "CD4_T", "CD8_T", "NK", "Platelet", "pDC"]

MIN_CELLS_PER_SAMPLE = 5


def compute_raw_pseudobulk_de(adata, celltype, sample_key="sample"):
    """Compute pseudobulk DE on raw data for a given celltype."""
    healthy = adata[adata.obs["condition"] == "healthy"]
    ct_data = healthy[healthy.obs["celltype_major"] == celltype].copy()

    # Get raw counts
    X = ct_data.X
    if hasattr(X, "toarray"):
        X = X.toarray()
    X = np.asarray(X, dtype=np.float64)

    sample_labels = ct_data.obs[sample_key].values
    study_labels = ct_data.obs["study"].values
    gene_names = np.array(ct_data.var_names)

    # Aggregate pseudobulk per sample
    unique_samples = np.unique(sample_labels)
    samples_g1, samples_g2 = [], []

    for s in unique_samples:
        s_mask = sample_labels == s
        s_study = study_labels[s_mask][0]
        n_cells = s_mask.sum()
        if n_cells < MIN_CELLS_PER_SAMPLE:
            continue
        if s_study == "wilk":
            samples_g1.append(s)
        else:
            samples_g2.append(s)

    if len(samples_g1) < 2 or len(samples_g2) < 2:
        return None

    def make_pseudobulk(samples):
        pb = []
        for s in samples:
            mask = sample_labels == s
            # Normalize: CPM then log2(CPM+1)
            counts = X[mask]
            total = counts.sum(axis=1, keepdims=True)
            total = np.where(total == 0, 1, total)
            cpm = counts / total * 1e6
            log_cpm = np.log2(cpm + 1)
            pb.append(log_cpm.mean(axis=0))
        return np.array(pb)

    pb_g1 = make_pseudobulk(samples_g1)
    pb_g2 = make_pseudobulk(samples_g2)

    # LFC
    eps = 1.0
    mean_g1 = pb_g1.mean(axis=0)
    mean_g2 = pb_g2.mean(axis=0)
    lfc = np.log2((mean_g1 + eps) / (mean_g2 + eps))

    # P-values (Wilcoxon rank-sum per gene)
    n_genes = X.shape[1]
    pvals = np.ones(n_genes)
    for g in range(n_genes):
        try:
            _, pvals[g] = ranksums(pb_g1[:, g], pb_g2[:, g])
        except Exception:
            pass

    pvals = np.nan_to_num(pvals, nan=1.0)

    # FDR correction
    _, fdr, _, _ = multipletests(pvals, method="fdr_bh")

    is_fp = (fdr < FDR_THRESHOLD) & (np.abs(lfc) >= LFC_THRESHOLD)

    return pd.DataFrame({
        "gene": gene_names,
        "lfc": lfc,
        "fdr": fdr,
        "is_fp": is_fp,
    })


def main():
    print("=" * 60)
    print("Null DEG FP Rate: Pseudobulk (per celltype)")
    print("Healthy (Wilk) vs Healthy (Stephenson)")
    print(f"Thresholds: |LFC| >= {LFC_THRESHOLD}, FDR < {FDR_THRESHOLD}")
    print("=" * 60)

    # Load data
    print("\nLoading data...")
    adata = sc.read_h5ad(DATA_PATH)
    print(f"  Data: {adata.n_obs} cells, {adata.n_vars} genes")

    # Load scDistill model
    print("\nLoading scDistill model...")
    model = Distiller.load(str(MODEL_DIR), adata=adata)
    print(f"  Model loaded")

    results = []

    for ct in TARGET_CELLTYPES:
        print(f"\n{'='*50}")
        print(f"Cell type: {ct}")
        print(f"{'='*50}")

        # Cell indices for this celltype within healthy
        ct_healthy_mask = (
            (adata.obs["condition"] == "healthy")
            & (adata.obs["celltype_major"] == ct)
        )
        ct_idx = np.where(ct_healthy_mask)[0]

        n_wilk = (adata.obs.iloc[ct_idx]["study"] == "wilk").sum()
        n_steph = (adata.obs.iloc[ct_idx]["study"] == "stephenson").sum()
        print(f"  Cells: wilk={n_wilk}, stephenson={n_steph}")

        if n_wilk < 10 or n_steph < 10:
            print(f"  Skipped: insufficient cells")
            continue

        # --- scDistill pseudobulk DE ---
        print(f"  Running scDistill pseudobulk DE...")
        try:
            de_sd = model.differential_expression(
                groupby="study",
                group1="wilk",
                group2="stephenson",
                sample_key="sample",
                how=PseudobulkConfig(method="deseq2"),
                idx=ct_idx,
            )
            n_fp = ((de_sd["fdr"] < FDR_THRESHOLD) & (de_sd["lfc"].abs() >= LFC_THRESHOLD)).sum()
            n_genes = len(de_sd)
            pct_fp = 100 * n_fp / n_genes if n_genes > 0 else 0
            print(f"  scDistill FP: {n_fp}/{n_genes} ({pct_fp:.1f}%)")
            results.append({
                "method": "scDistill",
                "celltype": ct,
                "n_genes": n_genes,
                "n_fp": int(n_fp),
                "pct_fp": pct_fp,
                "n_wilk": n_wilk,
                "n_steph": n_steph,
            })
        except Exception as e:
            print(f"  scDistill DE failed: {e}")

        # --- Raw pseudobulk DE ---
        print(f"  Running Raw pseudobulk DE...")
        try:
            de_raw = compute_raw_pseudobulk_de(adata, ct)
            if de_raw is not None:
                n_fp = de_raw["is_fp"].sum()
                n_genes = len(de_raw)
                pct_fp = 100 * n_fp / n_genes if n_genes > 0 else 0
                print(f"  Raw FP: {n_fp}/{n_genes} ({pct_fp:.1f}%)")
                results.append({
                    "method": "Raw",
                    "celltype": ct,
                    "n_genes": n_genes,
                    "n_fp": int(n_fp),
                    "pct_fp": pct_fp,
                    "n_wilk": n_wilk,
                    "n_steph": n_steph,
                })
            else:
                print(f"  Raw DE: insufficient samples")
        except Exception as e:
            print(f"  Raw DE failed: {e}")

    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY: Pseudobulk DESeq2 FP Rate by Celltype")
    print(f"{'='*60}")
    df = pd.DataFrame(results)
    if len(df) > 0:
        pivot = df.pivot_table(index="celltype", columns="method", values="pct_fp")
        print(pivot.round(1).to_string())

        output_path = OUTPUT_DIR / "null_deg_pseudobulk_by_celltype.csv"
        df.to_csv(output_path, index=False)
        print(f"\nSaved: {output_path}")
    else:
        print("No results.")


if __name__ == "__main__":
    main()
