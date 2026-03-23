"""
05_annotate_subtypes.py

Annotate cell subtypes using marker genes for consistent cross-study comparison.
Creates unified subtype labels for CD8_T, CD4_T, B, and Monocyte cells.
"""

import scanpy as sc
import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")


# Marker gene definitions for subtypes
SUBTYPE_MARKERS = {
    # CD8 T cell subtypes
    "CD8_T": {
        "CD8_Naive": ["CCR7", "SELL", "LEF1", "TCF7"],
        "CD8_Effector": ["GZMB", "PRF1", "GNLY", "NKG7", "GZMA"],
        "CD8_Memory": ["GZMK", "EOMES", "IL7R"],
    },
    # CD4 T cell subtypes
    "CD4_T": {
        "CD4_Naive": ["CCR7", "SELL", "LEF1", "TCF7"],
        "CD4_Memory": ["S100A4", "GPR183"],
        "CD4_Th17": ["RORC", "CCR6", "IL23R"],
    },
    # B cell subtypes
    "B": {
        "B_Naive": ["IGHD", "IGHM", "TCL1A", "FCER2"],
        "B_Memory": ["CD27", "IGHG1", "IGHG2", "IGHA1"],
    },
    # Monocyte subtypes
    "Monocyte": {
        "Mono_CD14": ["CD14", "S100A8", "S100A9"],
        "Mono_CD16": ["FCGR3A", "MS4A7", "CDKN1C"],
    },
}


def score_cells(adata, markers, score_name):
    """Score cells based on marker gene expression."""
    available = [g for g in markers if g in adata.var_names]
    if len(available) == 0:
        return np.zeros(adata.n_obs)

    # Use scanpy's score_genes
    sc.tl.score_genes(adata, available, score_name=score_name, use_raw=False)
    return adata.obs[score_name].values


def annotate_subtypes(adata, celltype_col="celltype_major"):
    """Annotate subtypes for each major cell type using marker genes."""

    # Initialize subtype column
    adata.obs["celltype_subtype"] = adata.obs[celltype_col].astype(str)

    for major_type, subtypes in SUBTYPE_MARKERS.items():
        print(f"\nAnnotating {major_type} subtypes...")

        # Filter to this cell type
        mask = adata.obs[celltype_col] == major_type
        if mask.sum() == 0:
            print(f"  No {major_type} cells found")
            continue

        print(f"  Total cells: {mask.sum()}")

        # Score each subtype
        scores = {}
        for subtype, markers in subtypes.items():
            score_name = f"score_{subtype}"
            score_cells(adata, markers, score_name)
            scores[subtype] = adata.obs[score_name].values

            # Print mean score for this cell type
            mean_score = scores[subtype][mask].mean()
            print(f"  {subtype}: mean score = {mean_score:.3f}")

        # Assign subtype based on highest score
        score_matrix = np.column_stack([scores[s][mask] for s in subtypes.keys()])
        best_idx = np.argmax(score_matrix, axis=1)
        subtype_names = list(subtypes.keys())

        assigned_subtypes = [subtype_names[i] for i in best_idx]
        adata.obs.loc[mask, "celltype_subtype"] = assigned_subtypes

        # Count assignments
        for subtype in subtype_names:
            count = sum(1 for s in assigned_subtypes if s == subtype)
            print(f"    Assigned {subtype}: {count} cells ({100*count/mask.sum():.1f}%)")

    return adata


def main():
    # Paths
    DATA_DIR = Path(__file__).parents[2] / "data" / "covid"
    OUTPUT_DIR = Path(__file__).parents[1] / "data"

    print("="*60)
    print("Subtype Annotation using Marker Genes")
    print("="*60)

    # Load data
    print("\nLoading data...")
    adata = sc.read_h5ad(DATA_DIR / "combined_qc.h5ad")
    print(f"  Data: {adata.n_obs} cells, {adata.n_vars} genes")

    # Annotate subtypes
    adata = annotate_subtypes(adata)

    # Summary
    print("\n" + "="*60)
    print("SUMMARY: Subtype distribution")
    print("="*60)
    print(adata.obs["celltype_subtype"].value_counts().to_string())

    # Check distribution by study
    print("\n" + "="*60)
    print("Subtype distribution by study:")
    print("="*60)
    ct_study = pd.crosstab(adata.obs["celltype_subtype"], adata.obs["study"])
    ct_study["total"] = ct_study.sum(axis=1)
    ct_study = ct_study.sort_values("total", ascending=False)
    print(ct_study.to_string())

    # Check subtypes present in both studies
    print("\n" + "="*60)
    print("Subtypes with >50 cells in BOTH studies:")
    print("="*60)
    both = ct_study[(ct_study["stephenson"] >= 50) & (ct_study["wilk"] >= 50)]
    print(both.to_string())
    print(f"\nTotal: {len(both)} subtypes usable for bio conservation")

    # Save annotated data
    output_path = DATA_DIR / "combined_qc_subtypes.h5ad"
    adata.write(output_path)
    print(f"\nSaved: {output_path}")

    # Also save subtype mapping as CSV
    subtype_df = adata.obs[["study", "celltype_major", "celltype_subtype"]].copy()
    subtype_df.to_csv(OUTPUT_DIR / "celltype_subtypes.csv")
    print(f"Saved: {OUTPUT_DIR / 'celltype_subtypes.csv'}")

    print("\nDone!")


if __name__ == "__main__":
    main()
