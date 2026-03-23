#!/usr/bin/env python
"""Recompute scVI DE for COVID data with correct settings."""

from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import scvi

# Paths
RESULTS_DIR = Path("benchmarks/3_RealData/results/covid")
DATA_PATH = Path("benchmarks/3_RealData/data/covid/combined_qc.h5ad")
CELLTYPES = ["Monocyte", "CD8_T", "CD4_T", "B", "NK"]


def main():
    print("=" * 60)
    print("Recomputing scVI DE for COVID data")
    print("=" * 60)

    # Load data (use combined_qc.h5ad which has the same gene count as the model)
    print("\nLoading data...")
    adata = sc.read_h5ad(DATA_PATH)
    print(f"  Cells: {adata.n_obs}, Genes: {adata.n_vars}")

    # Load scVI model
    model_dir = RESULTS_DIR / "scvi" / "model" / "scvi_model"
    print(f"\nLoading scVI model from {model_dir}...")

    # Setup anndata (required before loading)
    scvi.model.SCVI.setup_anndata(adata, batch_key="study")
    model = scvi.model.SCVI.load(str(model_dir), adata=adata)
    print("  Model loaded successfully")

    # Verify model can generate representations
    print("  Testing model...")
    _ = model.get_latent_representation(adata[:100])
    print("  Model verification passed")

    # Prepare output directory
    de_output_dir = RESULTS_DIR / "scvi" / "de_per_celltype"
    de_output_dir.mkdir(parents=True, exist_ok=True)

    # DE results per celltype
    all_results = []
    summary_records = []

    for celltype in CELLTYPES:
        print(f"\n--- {celltype} ---")

        # Get cell indices
        ct_col = "celltype_major" if "celltype_major" in adata.obs.columns else "celltype"
        mask = adata.obs[ct_col] == celltype

        # Get condition indices
        condition_col = "condition"
        covid_mask = (adata.obs[condition_col] == "covid") & mask
        healthy_mask = (adata.obs[condition_col] == "healthy") & mask

        idx1 = np.where(covid_mask)[0]  # COVID
        idx2 = np.where(healthy_mask)[0]  # Healthy

        print(f"  COVID cells: {len(idx1)}, Healthy cells: {len(idx2)}")

        if len(idx1) < 10 or len(idx2) < 10:
            print(f"  Skipping: not enough cells")
            continue

        # Run DE with correct settings
        de_df = model.differential_expression(
            idx1=idx1,
            idx2=idx2,
            weights="uniform",
            batch_correction=True,
            mode="change",
        )

        print(f"  DE computed: {len(de_df)} genes")

        # Extract relevant columns
        # lfc_mean: mean LFC (log2 fold change)
        # proba_de: probability of being DE
        # proba_not_de: probability of NOT being DE (for FDR-like control)

        if "lfc_mean" in de_df.columns:
            lfc = de_df["lfc_mean"].values
        elif "lfc" in de_df.columns:
            lfc = de_df["lfc"].values
        else:
            # Compute from scale values
            eps = 1e-8
            lfc = np.log2((de_df["scale1"].values + eps) / (de_df["scale2"].values + eps))

        lfc_std = de_df.get("lfc_std", de_df.get("lfc_std", np.zeros(len(de_df))))
        if isinstance(lfc_std, pd.Series):
            lfc_std = lfc_std.values

        proba_de = de_df.get("proba_de", np.full(len(de_df), 0.5))
        if isinstance(proba_de, pd.Series):
            proba_de = proba_de.values

        # Use proba_not_de for FDR-like control
        proba_not_de = de_df.get("proba_not_de", 1 - proba_de)
        if isinstance(proba_not_de, pd.Series):
            proba_not_de = proba_not_de.values

        # Define is_de: proba_de > 0.9 AND |lfc| >= 0.2
        is_de = (proba_de > 0.9) & (np.abs(lfc) >= 0.2)

        # Create result DataFrame
        result_df = pd.DataFrame({
            "gene": de_df.index.values,
            "lfc": lfc,
            "lfc_std": lfc_std,
            "proba_de": proba_de,
            "proba_not_de": proba_not_de,
            "fdr": proba_not_de,  # Use proba_not_de as pseudo-FDR
            "is_de": is_de,
            "celltype": celltype,
        })

        # Save
        output_path = de_output_dir / f"de_{celltype}.csv"
        result_df.to_csv(output_path, index=False)
        print(f"  Saved: {output_path}")

        # Summary
        n_de = is_de.sum()
        n_up = ((result_df["is_de"]) & (result_df["lfc"] > 0)).sum()
        n_down = ((result_df["is_de"]) & (result_df["lfc"] < 0)).sum()
        print(f"  DE genes: {n_de} (up: {n_up}, down: {n_down})")

        summary_records.append({
            "celltype": celltype,
            "n_cells": len(idx1) + len(idx2),
            "n_de_genes": n_de,
            "n_up": n_up,
            "n_down": n_down,
        })

        result_df["celltype"] = celltype
        all_results.append(result_df)

    # Save summary
    summary_df = pd.DataFrame(summary_records)
    summary_df.to_csv(de_output_dir / "de_summary.csv", index=False)
    print(f"\nSaved summary: {de_output_dir / 'de_summary.csv'}")

    # Save combined
    if all_results:
        combined_df = pd.concat(all_results, ignore_index=True)
        combined_df.to_csv(de_output_dir / "de_combined.csv", index=False)
        print(f"Saved combined: {de_output_dir / 'de_combined.csv'}")

    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)


if __name__ == "__main__":
    main()
