#!/usr/bin/env python
"""
08_null_deg_evaluation.py

Null DEG Evaluation: Healthy (Wilk) vs Healthy (Stephenson)
Any detected DEG is a false positive (no true biological difference).

Methods:
- Raw: Wilcoxon test on raw expression
- scVI: native differential_expression() with mode="change"
- scDistill: Wilcoxon test on corrected expression
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import scvi

# Add src to path
sys.path.insert(0, str(Path(__file__).parents[3] / "src"))
from scdistill import Distiller

# Paths
DATA_DIR = Path(__file__).parents[2] / "data" / "covid"
RESULTS_DIR = Path(__file__).parents[2] / "results" / "covid"
OUTPUT_DIR = Path(__file__).parents[1] / "data"
OUTPUT_DIR.mkdir(exist_ok=True)

# DE threshold
LFC_THRESHOLD = 0.5
FDR_THRESHOLD = 0.05


def compute_null_deg_wilcoxon(adata, method_name):
    """Compute Null DEG using Wilcoxon test (for Raw and scDistill)."""
    # Filter to healthy only
    healthy = adata[adata.obs["condition"] == "healthy"].copy()

    # Check study counts
    study_counts = healthy.obs["study"].value_counts()
    print(f"    {method_name} healthy cells by study: {study_counts.to_dict()}")

    if len(study_counts) < 2 or study_counts.min() < 50:
        print(f"    Skipping: insufficient cells")
        return None

    # Run Wilcoxon test: Wilk vs Stephenson
    sc.tl.rank_genes_groups(healthy, groupby="study", method="wilcoxon", use_raw=False)
    result = sc.get.rank_genes_groups_df(healthy, group="wilk")

    # FP definition: FDR < 0.05 AND |LFC| >= 0.5
    result["is_fp"] = (result["pvals_adj"] < FDR_THRESHOLD) & (result["logfoldchanges"].abs() >= LFC_THRESHOLD)
    result["method"] = method_name

    return result


def compute_null_deg_scvi(model, adata):
    """Compute Null DEG using scVI native DE with mode='change'."""
    # Filter to healthy only
    healthy_mask = adata.obs["condition"] == "healthy"
    wilk_mask = healthy_mask & (adata.obs["study"] == "wilk")
    stephenson_mask = healthy_mask & (adata.obs["study"] == "stephenson")

    idx1 = np.where(wilk_mask)[0]
    idx2 = np.where(stephenson_mask)[0]

    print(f"    scVI: Wilk healthy={len(idx1)}, Stephenson healthy={len(idx2)}")

    if len(idx1) < 50 or len(idx2) < 50:
        print(f"    Skipping: insufficient cells")
        return None

    # Run scVI native DE with mode="change"
    de_df = model.differential_expression(
        idx1=idx1,
        idx2=idx2,
        batch_correction=True,
        mode="change",
    )

    # Extract columns
    if "lfc_mean" in de_df.columns:
        lfc = de_df["lfc_mean"].values
    else:
        eps = 1e-8
        lfc = np.log2((de_df["scale1"].values + eps) / (de_df["scale2"].values + eps))

    # proba_de for FDR-like control
    if "is_de_fdr_0.05" in de_df.columns:
        is_de_fdr = de_df["is_de_fdr_0.05"].values
    else:
        proba_de = de_df.get("proba_de", pd.Series(np.full(len(de_df), 0.5)))
        is_de_fdr = proba_de > 0.95  # Conservative threshold

    # FP definition: is_de_fdr AND |LFC| >= threshold
    is_fp = is_de_fdr & (np.abs(lfc) >= LFC_THRESHOLD)

    result = pd.DataFrame({
        "names": de_df.index.values,
        "logfoldchanges": lfc,
        "pvals_adj": de_df.get("proba_not_de", 1 - de_df.get("proba_de", 0.5)).values,
        "is_de_fdr": is_de_fdr,
        "is_fp": is_fp,
        "method": "scVI",
    })

    return result


def main():
    print("=" * 60)
    print("Null DEG Evaluation: Healthy vs Healthy")
    print("(Any detected DEG is a false positive)")
    print("=" * 60)
    print(f"Thresholds: |LFC| >= {LFC_THRESHOLD}, FDR < {FDR_THRESHOLD}")

    # Load data
    print("\nLoading data...")
    adata = sc.read_h5ad(DATA_DIR / "combined_qc.h5ad")
    print(f"  Data: {adata.n_obs} cells, {adata.n_vars} genes")

    # Load scVI model
    print("\nLoading scVI model...")
    scvi.model.SCVI.setup_anndata(adata, batch_key="study")
    scvi_model = scvi.model.SCVI.load(str(RESULTS_DIR / "scvi" / "model" / "scvi_model"), adata=adata)
    print(f"  scVI model loaded")

    # Load scDistill model
    print("\nLoading scDistill model...")
    scdistill_model_path = RESULTS_DIR / "scdistill_pearson" / "model"
    if not scdistill_model_path.exists():
        scdistill_model_path = RESULTS_DIR / "scdistill" / "model"
    scdistill_model = Distiller.load(str(scdistill_model_path), adata=adata)
    print(f"  scDistill model loaded")

    # Prepare scDistill corrected expression
    print("\nPreparing corrected expression...")
    scdistill_expr = scdistill_model.corrected_expression()
    adata_scdistill = sc.AnnData(scdistill_expr, obs=adata.obs.copy())
    adata_scdistill.var_names = scdistill_model.gene_names
    sc.pp.normalize_total(adata_scdistill, target_sum=1e4)
    sc.pp.log1p(adata_scdistill)

    # === Compute Null DEG for each method ===
    results = []

    # 1. Raw
    print("\n--- Raw ---")
    result_raw = compute_null_deg_wilcoxon(adata, "Raw")
    if result_raw is not None:
        n_fp = result_raw["is_fp"].sum()
        pct_fp = 100 * n_fp / len(result_raw)
        print(f"    FP: {n_fp}/{len(result_raw)} ({pct_fp:.1f}%)")
        results.append({"method": "Raw", "n_genes": len(result_raw), "n_fp": n_fp, "pct_fp": pct_fp})

    # 2. scVI (native DE)
    print("\n--- scVI (native DE, mode='change') ---")
    result_scvi = compute_null_deg_scvi(scvi_model, adata)
    if result_scvi is not None:
        n_fp = result_scvi["is_fp"].sum()
        pct_fp = 100 * n_fp / len(result_scvi)
        print(f"    FP: {n_fp}/{len(result_scvi)} ({pct_fp:.1f}%)")
        results.append({"method": "scVI", "n_genes": len(result_scvi), "n_fp": n_fp, "pct_fp": pct_fp})

    # 3. scDistill
    print("\n--- scDistill ---")
    result_scdistill = compute_null_deg_wilcoxon(adata_scdistill, "scDistill")
    if result_scdistill is not None:
        n_fp = result_scdistill["is_fp"].sum()
        pct_fp = 100 * n_fp / len(result_scdistill)
        print(f"    FP: {n_fp}/{len(result_scdistill)} ({pct_fp:.1f}%)")
        results.append({"method": "scDistill", "n_genes": len(result_scdistill), "n_fp": n_fp, "pct_fp": pct_fp})

    # === Save results ===
    summary_df = pd.DataFrame(results)
    summary_df["celltype"] = "ALL"
    summary_df = summary_df[["method", "celltype", "n_genes", "n_fp", "pct_fp"]]

    output_path = OUTPUT_DIR / "pvalue_summary_all.csv"
    summary_df.to_csv(output_path, index=False)
    print(f"\nSaved: {output_path}")

    # === Summary ===
    print("\n" + "=" * 60)
    print("SUMMARY: Null DEG False Positive Rate")
    print("=" * 60)
    print(summary_df.to_string(index=False))

    # Regenerate plot
    print("\nRegenerating FP Rate plot...")
    import subprocess
    subprocess.run(["Rscript", str(Path(__file__).parent / "07_plot_fp_rate.R")], check=True)

    print("\nDone!")


if __name__ == "__main__":
    main()
