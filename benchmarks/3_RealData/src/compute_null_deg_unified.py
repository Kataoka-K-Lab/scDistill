#!/usr/bin/env python
"""Unified Null DEG FP rate: pseudobulk DESeq2 on corrected expression for ALL methods.

Fair comparison: apply the SAME DE test (pseudobulk DESeq2) to each method's
corrected gene expression. This isolates the effect of batch correction quality
from the DE method choice.

Usage:
    PYTHONPATH=. uv run python benchmarks/3_RealData/src/compute_null_deg_unified.py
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

DATA_PATH = Path("benchmarks/3_RealData/data/covid/combined_qc.h5ad")
RESULTS_DIR = Path("benchmarks/3_RealData/results/covid")
OUTPUT_DIR = RESULTS_DIR / "null_deg_unified"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LFC_THRESHOLD = 0.5
FDR_THRESHOLD = 0.05
TARGET_CELLTYPES = ["B", "CD4_T", "CD8_T"]
MIN_CELLS_PER_SAMPLE = 5


def pseudobulk_deseq2_fp(X, obs_df, celltype, gene_names):
    """Run pseudobulk DESeq2 on expression matrix for healthy Wilk vs Stephenson.

    Parameters
    ----------
    X : np.ndarray (n_cells, n_genes) - expression in log2(CPM+1) or similar scale
    obs_df : pd.DataFrame with 'condition', 'celltype_major', 'study', 'sample'
    celltype : str
    gene_names : np.ndarray
    """
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds import DeseqStats

    mask = (obs_df["condition"] == "healthy") & (obs_df["celltype_major"] == celltype)
    X_ct = X[mask.values]
    obs_ct = obs_df[mask].copy()

    sample_labels = obs_ct["sample"].values
    study_labels = obs_ct["study"].values

    unique_samples = np.unique(sample_labels)
    samples_wilk, samples_steph = [], []
    for s in unique_samples:
        s_mask = sample_labels == s
        if s_mask.sum() < MIN_CELLS_PER_SAMPLE:
            continue
        s_study = study_labels[s_mask][0]
        if s_study == "wilk":
            samples_wilk.append(s)
        else:
            samples_steph.append(s)

    if len(samples_wilk) < 2 or len(samples_steph) < 2:
        print(f"    [{celltype}] Insufficient samples: wilk={len(samples_wilk)}, steph={len(samples_steph)}")
        return None

    # Pseudobulk: mean expression per sample
    def make_pseudobulk(samples, group_mask):
        pb = []
        for s in samples:
            s_mask = (sample_labels == s) & group_mask
            expr = X_ct[s_mask]
            # Convert from log scale to approximate counts for DESeq2
            counts = np.power(2, expr) - 1
            pb.append(counts.mean(axis=0))
        return np.array(pb)

    wilk_mask = study_labels == "wilk"
    steph_mask = study_labels == "stephenson"

    pb_wilk = make_pseudobulk(samples_wilk, wilk_mask)
    pb_steph = make_pseudobulk(samples_steph, steph_mask)

    counts = np.vstack([pb_wilk, pb_steph])
    counts = np.round(counts).astype(int)
    counts = np.maximum(counts, 0)

    sample_ids = [f"wilk_{s}" for s in samples_wilk] + [f"steph_{s}" for s in samples_steph]
    conditions = ["wilk"] * len(samples_wilk) + ["stephenson"] * len(samples_steph)

    counts_df = pd.DataFrame(counts, index=sample_ids, columns=gene_names)
    meta_df = pd.DataFrame({"condition": conditions}, index=sample_ids)

    if counts_df.shape[1] == 0:
        return None

    try:
        dds = DeseqDataSet(
            counts=counts_df,
            metadata=meta_df,
            design="~condition",
            refit_cooks=True,
            quiet=True,
        )
        dds.deseq2()

        stats = DeseqStats(dds, contrast=["condition", "wilk", "stephenson"], quiet=True)
        stats.summary()
        results = stats.results_df

        lfc = results["log2FoldChange"].values
        fdr = results["padj"].values
        fdr = np.nan_to_num(fdr, nan=1.0)

        n_genes_tested = len(results)
        n_fp = int(((fdr < FDR_THRESHOLD) & (np.abs(lfc) >= LFC_THRESHOLD)).sum())

        return {
            "n_genes": n_genes_tested,
            "n_fp": n_fp,
            "pct_fp": 100 * n_fp / n_genes_tested,
        }

    except Exception as e:
        print(f"    [{celltype}] DESeq2 error: {e}")
        return None


def get_corrected_expression(adata, method):
    """Get gene-level corrected expression for a method."""

    if method == "raw":
        X = adata.X
        if hasattr(X, "toarray"):
            X = X.toarray()
        X = np.asarray(X, dtype=np.float64)
        # Convert to log2(CPM+1)
        total = X.sum(axis=1, keepdims=True)
        total = np.where(total == 0, 1, total)
        cpm = X / total * 1e6
        return np.log2(cpm + 1)

    elif method == "scdistill_pearson":
        from scdistill import Distiller
        model_dir = RESULTS_DIR / "scdistill_pearson" / "model"
        model = Distiller.load(str(model_dir), adata=adata)
        # corrected_expression returns log2(CPM+1) scale
        return model.corrected_expression()

    elif method == "scvi":
        import scvi as scvi_lib
        model_dir = RESULTS_DIR / "scvi" / "model" / "scvi_model"
        scvi_lib.model.SCVI.setup_anndata(adata, batch_key="study")
        model = scvi_lib.model.SCVI.load(str(model_dir), adata=adata)
        # get_normalized_expression returns library-size normalized counts
        norm_expr = model.get_normalized_expression(adata, library_size=1e6)
        return np.log2(norm_expr.values + 1)

    elif method == "scanvi":
        import scvi as scvi_lib
        model_dir = RESULTS_DIR / "scanvi" / "model" / "scanvi_model"
        scvi_lib.model.SCANVI.setup_anndata(
            adata, batch_key="study", labels_key="celltype_major",
            unlabeled_category="Unknown",
        )
        model = scvi_lib.model.SCANVI.load(str(model_dir), adata=adata)
        norm_expr = model.get_normalized_expression(adata, library_size=1e6)
        return np.log2(norm_expr.values + 1)

    elif method == "scdisinfact":
        corrected_path = RESULTS_DIR / "scdisinfact" / "model" / "corrected.npy"
        corrected = np.load(corrected_path)
        # corrected is in log1p scale (natural log)
        # Convert to linear scale, then to log2(CPM+1) to match other methods
        linear = np.expm1(corrected)  # exp(x) - 1
        # Normalize to CPM
        lib_sizes = linear.sum(axis=1, keepdims=True)
        lib_sizes = np.where(lib_sizes == 0, 1, lib_sizes)
        cpm = linear / lib_sizes * 1e6
        return np.log2(cpm + 1)

    elif method == "scgen":
        corrected_path = RESULTS_DIR / "scgen" / "model" / "corrected.npy"
        corrected = np.load(corrected_path)
        # scGen outputs count-space; convert to log2(CPM+1)
        lib_sizes = corrected.sum(axis=1, keepdims=True)
        lib_sizes = np.where(lib_sizes == 0, 1, lib_sizes)
        cpm = corrected / lib_sizes * 1e6
        return np.log2(cpm + 1)

    else:
        raise ValueError(f"Unknown method: {method}")


def main():
    print("=" * 60)
    print("Unified Null DEG: pseudobulk DESeq2 on corrected expression")
    print("Healthy (Wilk) vs Healthy (Stephenson)")
    print(f"Thresholds: |LFC| >= {LFC_THRESHOLD}, FDR < {FDR_THRESHOLD}")
    print("=" * 60)

    print("\nLoading data...")
    adata = sc.read_h5ad(DATA_PATH)
    print(f"  Data: {adata.n_obs} cells, {adata.n_vars} genes")

    gene_names = adata.var_names.values
    obs_df = adata.obs.copy()

    methods = ["raw", "scdistill_pearson", "scvi", "scanvi", "scdisinfact", "scgen"]
    method_labels = {
        "raw": "Raw",
        "scdistill_pearson": "scDistill",
        "scvi": "scVI",
        "scanvi": "scANVI",
        "scdisinfact": "scDisInFact",
        "scgen": "scGen",
    }

    results = []

    for method in methods:
        print(f"\n{'='*40}")
        print(f"Method: {method_labels[method]}")
        print(f"{'='*40}")

        try:
            print("  Loading corrected expression...")
            X_corrected = get_corrected_expression(adata, method)
            print(f"  Shape: {X_corrected.shape}, range: [{X_corrected.min():.2f}, {X_corrected.max():.2f}]")
        except Exception as e:
            print(f"  ERROR loading: {e}")
            continue

        for ct in TARGET_CELLTYPES:
            n_wilk = ((obs_df["condition"] == "healthy") & (obs_df["celltype_major"] == ct) & (obs_df["study"] == "wilk")).sum()
            n_steph = ((obs_df["condition"] == "healthy") & (obs_df["celltype_major"] == ct) & (obs_df["study"] == "stephenson")).sum()
            print(f"\n  [{ct}] wilk={n_wilk}, steph={n_steph}")

            result = pseudobulk_deseq2_fp(X_corrected, obs_df, ct, gene_names)

            if result is not None:
                result["method"] = method_labels[method]
                result["celltype"] = ct
                result["n_wilk"] = int(n_wilk)
                result["n_steph"] = int(n_steph)
                results.append(result)
                print(f"    FP: {result['n_fp']}/{result['n_genes']} ({result['pct_fp']:.1f}%)")
            else:
                print(f"    SKIPPED")

    # Save results
    df = pd.DataFrame(results)
    df = df[["method", "celltype", "n_wilk", "n_steph", "n_genes", "n_fp", "pct_fp"]]
    df.to_csv(OUTPUT_DIR / "null_deg_unified.csv", index=False)

    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY (Unified pseudobulk DESeq2)")
    print(f"{'='*60}")
    pivot = df.pivot_table(index="celltype", columns="method", values="pct_fp")
    pivot = pivot.reindex(columns=["Raw", "scDistill", "scVI", "scANVI", "scDisInFact", "scGen"])
    print(pivot.round(1).to_string())

    avg = df.groupby("method")["pct_fp"].mean().reset_index()
    avg.columns = ["method", "avg_pct_fp"]
    print("\nAverage FP rate:")
    for _, row in avg.sort_values("avg_pct_fp").iterrows():
        print(f"  {row['method']:15s}: {row['avg_pct_fp']:.1f}%")

    print(f"\nResults saved to: {OUTPUT_DIR / 'null_deg_unified.csv'}")


if __name__ == "__main__":
    main()
