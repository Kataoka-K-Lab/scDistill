"""
01_compute_batch_metrics.py

Compute batch correction evaluation metrics for Raw, scDistill, and scVI.

All methods use combined_qc.h5ad (93,748 cells, 15,310 genes).

Metrics (all higher = better, following scib-metrics convention):
1. Null DEG analysis: Healthy(Wilk) vs Healthy(Stephenson) - should have no DEGs
2. scib-metrics: silhouette_batch, silhouette_label
3. P-value distribution from null DEG analysis

Output:
- data/null_deg_{method}_{celltype}.csv
- data/scib_metrics.csv (with celltype column for error bar calculation)
- data/pvalue_summary.csv
"""

import scanpy as sc
import pandas as pd
import numpy as np
from pathlib import Path
from scib_metrics import silhouette_batch, silhouette_label
from sklearn.metrics import silhouette_score
import sys
import warnings
warnings.filterwarnings("ignore")

# Add src to path for scDistill
sys.path.insert(0, str(Path(__file__).parents[3] / "src"))

from scdistill import Distiller


# Cell types with sufficient samples in both studies for Null DEG analysis
CELLTYPES = ["B", "CD4_T", "CD8_T"]


def compute_null_deg(adata, method_name, celltype):
    """
    Compute Null DEG: Healthy vs Healthy across studies.
    Any significant genes are false positives.
    """
    # Filter to healthy only
    healthy = adata[adata.obs["condition"] == "healthy"].copy()

    # Check if both studies have enough cells
    study_counts = healthy.obs["study"].value_counts()
    if len(study_counts) < 2 or study_counts.min() < 50:
        print(f"  Skipping {method_name}: insufficient cells in one study")
        return None

    # Run DE: Wilk vs Stephenson (both healthy)
    sc.tl.rank_genes_groups(healthy, groupby="study", method="wilcoxon", use_raw=False)

    # Get results
    result = sc.get.rank_genes_groups_df(healthy, group="wilk")
    result["method"] = method_name
    result["celltype"] = celltype

    # Count false positives (FDR < 0.05 AND |LFC| >= 0.5)
    result["is_fp"] = (result["pvals_adj"] < 0.05) & (result["logfoldchanges"].abs() >= 0.5)

    return result


def compute_scib_metrics(X, batch_labels, bio_labels, method_name, celltype):
    """
    Compute scib-metrics for batch correction and bio conservation.
    All metrics are higher = better.
    """
    # Batch correction metric (higher = better batch mixing)
    sil_batch = silhouette_batch(X, labels=bio_labels, batch=batch_labels, rescale=True)

    # Bio conservation metric (higher = better bio signal)
    sil_label = silhouette_label(X, labels=bio_labels, rescale=True)

    return {
        "method": method_name,
        "celltype": celltype,
        "silhouette_batch": float(sil_batch),
        "silhouette_label": float(sil_label),
    }


def process_celltype(celltype, adata, scvi_model, scdistill_model, output_dir):
    """Process a single cell type and return metrics."""
    print(f"\n{'='*60}")
    print(f"Processing: {celltype}")
    print(f"{'='*60}")

    # Filter to celltype
    ct_adata = adata[adata.obs["celltype_major"] == celltype].copy()
    ct_indices = adata.obs["celltype_major"] == celltype

    print(f"  Cells: {ct_adata.n_obs}")
    print(f"  By study (healthy): {ct_adata[ct_adata.obs['condition']=='healthy'].obs['study'].value_counts().to_dict()}")

    # Get embeddings for this cell type
    # Raw: PCA
    sc.pp.pca(ct_adata, n_comps=30)
    X_raw = ct_adata.obsm["X_pca"]

    # scVI: get latent from model
    X_scvi = scvi_model.get_latent_representation(ct_adata)

    # scDistill: get student latent
    scdistill_model_ct = Distiller.load(str(scdistill_model), adata=ct_adata)
    X_scdistill = scdistill_model_ct.latent.student

    print(f"  Embeddings: Raw PCA {X_raw.shape}, scVI {X_scvi.shape}, scDistill {X_scdistill.shape}")

    # === Null DEG Analysis ===
    print("  Computing Null DEG...")
    null_deg_results = []

    # Raw
    result_raw = compute_null_deg(ct_adata, "Raw", celltype)
    if result_raw is not None:
        null_deg_results.append(result_raw)
        n_fp = result_raw["is_fp"].sum()
        print(f"    Raw: {n_fp} FP ({100*n_fp/len(result_raw):.1f}%)")

    # scVI - use corrected expression
    scvi_expr = scvi_model.get_normalized_expression(ct_adata, return_numpy=True) * 1e4
    ct_scvi = sc.AnnData(scvi_expr, obs=ct_adata.obs.copy())
    ct_scvi.var_names = ct_adata.var_names
    sc.pp.log1p(ct_scvi)
    result_scvi = compute_null_deg(ct_scvi, "scVI", celltype)
    if result_scvi is not None:
        null_deg_results.append(result_scvi)
        n_fp = result_scvi["is_fp"].sum()
        print(f"    scVI: {n_fp} FP ({100*n_fp/len(result_scvi):.1f}%)")

    # scDistill - use corrected expression
    scdistill_expr = scdistill_model_ct.corrected_expression()
    ct_scdistill = sc.AnnData(scdistill_expr, obs=ct_adata.obs.copy())
    ct_scdistill.var_names = scdistill_model_ct.gene_names
    sc.pp.normalize_total(ct_scdistill, target_sum=1e4)
    sc.pp.log1p(ct_scdistill)
    result_scdistill = compute_null_deg(ct_scdistill, "scDistill", celltype)
    if result_scdistill is not None:
        null_deg_results.append(result_scdistill)
        n_fp = result_scdistill["is_fp"].sum()
        print(f"    scDistill: {n_fp} FP ({100*n_fp/len(result_scdistill):.1f}%)")

    # Save Null DEG results
    for result in null_deg_results:
        method = result["method"].iloc[0]
        output_path = output_dir / f"null_deg_{method.lower()}_{celltype}.csv"
        result.to_csv(output_path, index=False)

    # === scib-metrics ===
    print("  Computing scib-metrics...")
    batch_labels = ct_adata.obs["study"].values
    bio_labels = ct_adata.obs["condition"].values

    scib_results = []

    # Raw
    metrics_raw = compute_scib_metrics(X_raw, batch_labels, bio_labels, "Raw", celltype)
    scib_results.append(metrics_raw)
    print(f"    Raw: batch={metrics_raw['silhouette_batch']:.3f}, label={metrics_raw['silhouette_label']:.3f}")

    # scVI
    metrics_scvi = compute_scib_metrics(X_scvi, batch_labels, bio_labels, "scVI", celltype)
    scib_results.append(metrics_scvi)
    print(f"    scVI: batch={metrics_scvi['silhouette_batch']:.3f}, label={metrics_scvi['silhouette_label']:.3f}")

    # scDistill
    metrics_scdistill = compute_scib_metrics(X_scdistill, batch_labels, bio_labels, "scDistill", celltype)
    scib_results.append(metrics_scdistill)
    print(f"    scDistill: batch={metrics_scdistill['silhouette_batch']:.3f}, label={metrics_scdistill['silhouette_label']:.3f}")

    # === P-value Summary ===
    pval_summary = []
    for result in null_deg_results:
        method = result["method"].iloc[0]
        n_genes = len(result)
        n_fp = result["is_fp"].sum()
        pval_summary.append({
            "method": method,
            "celltype": celltype,
            "n_genes": n_genes,
            "n_fp": n_fp,
            "pct_fp": 100 * n_fp / n_genes
        })

    return scib_results, pval_summary


def compute_all_cells_metrics(adata, scvi_model, scdistill_model_path):
    """
    Compute scib-metrics on ALL cells together.
    Uses celltype_subtype for bio conservation metric (finer annotation).
    """
    print(f"\n{'='*60}")
    print(f"Computing ALL cells scib-metrics ({adata.n_obs} cells)")
    print(f"{'='*60}")

    # Get embeddings for ALL cells
    # Raw: PCA
    adata_copy = adata.copy()
    sc.pp.pca(adata_copy, n_comps=30)
    X_raw = adata_copy.obsm["X_pca"]

    # scVI: get latent from model
    X_scvi = scvi_model.get_latent_representation(adata)

    # scDistill: get student latent
    scdistill_model_all = Distiller.load(str(scdistill_model_path), adata=adata)
    X_scdistill = scdistill_model_all.latent.student

    print(f"  Embeddings: Raw PCA {X_raw.shape}, scVI {X_scvi.shape}, scDistill {X_scdistill.shape}")

    # Labels for scib-metrics
    batch_labels = adata.obs["study"].values
    # Use celltype_subtype if available, otherwise celltype_major
    if "celltype_subtype" in adata.obs.columns:
        bio_labels = adata.obs["celltype_subtype"].values
        print(f"  Using celltype_subtype for bio conservation ({adata.obs['celltype_subtype'].nunique()} subtypes)")
    else:
        bio_labels = adata.obs["celltype_major"].values
        print(f"  Using celltype_major for bio conservation")

    scib_results = []

    # Raw
    print("  Computing Raw scib-metrics...")
    metrics_raw = compute_scib_metrics(X_raw, batch_labels, bio_labels, "Raw", "ALL")
    scib_results.append(metrics_raw)
    print(f"    Raw: batch={metrics_raw['silhouette_batch']:.3f}, label={metrics_raw['silhouette_label']:.3f}")

    # scVI
    print("  Computing scVI scib-metrics...")
    metrics_scvi = compute_scib_metrics(X_scvi, batch_labels, bio_labels, "scVI", "ALL")
    scib_results.append(metrics_scvi)
    print(f"    scVI: batch={metrics_scvi['silhouette_batch']:.3f}, label={metrics_scvi['silhouette_label']:.3f}")

    # scDistill
    print("  Computing scDistill scib-metrics...")
    metrics_scdistill = compute_scib_metrics(X_scdistill, batch_labels, bio_labels, "scDistill", "ALL")
    scib_results.append(metrics_scdistill)
    print(f"    scDistill: batch={metrics_scdistill['silhouette_batch']:.3f}, label={metrics_scdistill['silhouette_label']:.3f}")

    return scib_results


def main():
    import scvi

    # Paths
    DATA_DIR = Path(__file__).parents[2] / "data" / "covid"
    RESULTS_DIR = Path(__file__).parents[2] / "results" / "covid"
    OUTPUT_DIR = Path(__file__).parents[1] / "data"
    OUTPUT_DIR.mkdir(exist_ok=True)

    print("="*60)
    print("Batch Correction Evaluation: Raw vs scVI vs scDistill")
    print(f"Cell types: {CELLTYPES}")
    print("="*60)

    # Load data (single source for all methods)
    # Use subtype-annotated data if available
    print("\nLoading data...")
    subtype_path = DATA_DIR / "combined_qc_subtypes.h5ad"
    if subtype_path.exists():
        adata = sc.read_h5ad(subtype_path)
        print(f"  Data: {adata.n_obs} cells, {adata.n_vars} genes (with subtype annotations)")
    else:
        adata = sc.read_h5ad(DATA_DIR / "combined_qc.h5ad")
        print(f"  Data: {adata.n_obs} cells, {adata.n_vars} genes")

    # Load scVI model
    print("\nLoading scVI model...")
    scvi_model_path = RESULTS_DIR / "scvi" / "model" / "scvi_model"
    scvi.model.SCVI.setup_anndata(adata, batch_key="study")
    scvi_model = scvi.model.SCVI.load(str(scvi_model_path), adata=adata)
    print(f"  scVI model loaded: {scvi_model.adata.n_vars} genes")

    # scDistill model path
    scdistill_model_path = RESULTS_DIR / "scdistill_pearson" / "model"
    if not scdistill_model_path.exists():
        scdistill_model_path = RESULTS_DIR / "scdistill" / "model"
    print(f"  scDistill model: {scdistill_model_path}")

    # === 1. Compute ALL cells scib-metrics ===
    all_cells_scib = compute_all_cells_metrics(adata, scvi_model, scdistill_model_path)

    # === 2. Process each cell type (for Null DEG and per-celltype metrics) ===
    all_scib_results = list(all_cells_scib)  # Start with ALL cells results
    all_pval_summary = []

    for celltype in CELLTYPES:
        scib_results, pval_summary = process_celltype(
            celltype, adata, scvi_model, scdistill_model_path, OUTPUT_DIR
        )
        all_scib_results.extend(scib_results)
        all_pval_summary.extend(pval_summary)

    # Save combined results
    scib_df = pd.DataFrame(all_scib_results)
    scib_df.to_csv(OUTPUT_DIR / "scib_metrics.csv", index=False)
    print(f"\nSaved: scib_metrics.csv")

    pval_df = pd.DataFrame(all_pval_summary)
    pval_df.to_csv(OUTPUT_DIR / "pvalue_summary.csv", index=False)
    print(f"Saved: pvalue_summary.csv")

    # === Final Summary ===
    print("\n" + "="*60)
    print("SUMMARY: scib-metrics (all higher = better)")
    print("="*60)
    print(scib_df.to_string(index=False))

    print("\n" + "="*60)
    print("SUMMARY: ALL cells scib-metrics")
    print("="*60)
    all_cells_df = scib_df[scib_df["celltype"] == "ALL"]
    print(all_cells_df.to_string(index=False))

    print("\n" + "="*60)
    print("SUMMARY: False Positive Rate by cell type")
    print("="*60)
    print(pval_df.to_string(index=False))

    print("\nDone!")


if __name__ == "__main__":
    main()
