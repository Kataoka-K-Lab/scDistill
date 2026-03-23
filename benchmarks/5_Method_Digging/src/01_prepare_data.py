#!/usr/bin/env python
"""
01_prepare_data.py

Prepare data for comparing scVI vs scDistill information retention.
Using Scenario1 (basic validation, 400 DE genes, medium batch effect).

Outputs:
- data/scenario1_summary.csv: Basic info
- data/latent_scvi.csv: scVI latent representation
- data/latent_scdistill.csv: scDistill student latent representation
- data/de_comparison.csv: DE detection comparison
- data/lfc_comparison.csv: LFC comparison (true vs estimated)
- data/gene_info.csv: Gene-level information (DE status, batch effect, etc.)
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import scvi

# Add src to path
sys.path.insert(0, str(Path(__file__).parents[2] / "src"))
from scdistill import Distiller

# Paths
SCENARIO_DIR = Path("simulation/results/scenario1")
RESULTS_DIR = Path("benchmarks/1_Method_Comparison/results/scenario1")
OUTPUT_DIR = Path("benchmarks/5_Method_Digging/data")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("=" * 60)
    print("Preparing data for scVI vs scDistill comparison")
    print("=" * 60)

    # Load scenario info
    with open(SCENARIO_DIR / "scenario_info.json") as f:
        scenario_info = json.load(f)
    print(f"\nScenario: {scenario_info['name']}")
    print(f"  Cells: {scenario_info['n_cells']}, Genes: {scenario_info['n_genes']}")
    print(f"  DE genes: {scenario_info['n_de_genes']}")
    print(f"  Batch effect: {scenario_info['batch_effect_strength']} (multiplier={scenario_info['batch_effect_multiplier']})")

    # Load data
    print("\nLoading data...")
    adata = sc.read_h5ad(SCENARIO_DIR / "data.h5ad")
    print(f"  Shape: {adata.shape}")
    print(f"  Obs columns: {list(adata.obs.columns)}")
    print(f"  Var columns: {list(adata.var.columns)}")

    # === 1. Save scenario summary ===
    summary = {
        "scenario": "scenario1",
        "name": scenario_info["name"],
        "n_cells": adata.n_obs,
        "n_genes": adata.n_vars,
        "n_de_genes": scenario_info["n_de_genes"],
        "batch_effect_strength": scenario_info["batch_effect_strength"],
        "batch_effect_multiplier": scenario_info["batch_effect_multiplier"],
    }
    pd.DataFrame([summary]).to_csv(OUTPUT_DIR / "scenario1_summary.csv", index=False)
    print(f"\nSaved: scenario1_summary.csv")

    # === 2. Load scVI model and get latent ===
    print("\nLoading scVI model...")
    scvi.model.SCVI.setup_anndata(adata, batch_key="batch")
    scvi_model = scvi.model.SCVI.load(str(RESULTS_DIR / "scvi" / "model" / "scvi_model"), adata=adata)

    latent_scvi = scvi_model.get_latent_representation(adata)
    print(f"  scVI latent shape: {latent_scvi.shape}")

    latent_scvi_df = pd.DataFrame(
        latent_scvi,
        columns=[f"z{i}" for i in range(latent_scvi.shape[1])],
        index=adata.obs_names
    )
    latent_scvi_df["batch"] = adata.obs["batch"].values
    latent_scvi_df["condition"] = adata.obs["condition"].values
    latent_scvi_df.to_csv(OUTPUT_DIR / "latent_scvi.csv")
    print(f"Saved: latent_scvi.csv")

    # === 3. Load scDistill model and get latent ===
    print("\nLoading scDistill model...")
    scdistill_model = Distiller.load(str(RESULTS_DIR / "scdistill" / "model"), adata=adata)

    latent_student = scdistill_model.latent.student
    latent_teacher = scdistill_model.latent.teacher
    print(f"  scDistill student latent shape: {latent_student.shape}")
    print(f"  scDistill teacher latent shape: {latent_teacher.shape}")

    latent_scdistill_df = pd.DataFrame(
        latent_student,
        columns=[f"z{i}" for i in range(latent_student.shape[1])],
        index=adata.obs_names
    )
    latent_scdistill_df["batch"] = adata.obs["batch"].values
    latent_scdistill_df["condition"] = adata.obs["condition"].values
    latent_scdistill_df.to_csv(OUTPUT_DIR / "latent_scdistill.csv")
    print(f"Saved: latent_scdistill.csv")

    # === 4. Gene information (DE status, batch effect) ===
    print("\nPreparing gene information...")

    # Handle different column names (is_de_gene vs is_de, de_log2fc vs true_lfc)
    is_de_col = "is_de_gene" if "is_de_gene" in adata.var.columns else "is_de"
    lfc_col = "de_log2fc" if "de_log2fc" in adata.var.columns else "true_lfc"

    gene_info = pd.DataFrame({
        "gene": adata.var_names.values,
        "is_de": adata.var[is_de_col].values if is_de_col in adata.var.columns else np.zeros(adata.n_vars, dtype=bool),
        "true_lfc": adata.var[lfc_col].values if lfc_col in adata.var.columns else np.zeros(adata.n_vars),
    })

    # Add batch effect info if available
    if "batch_effect" in adata.var.columns:
        gene_info["batch_effect"] = adata.var["batch_effect"].values

    gene_info.to_csv(OUTPUT_DIR / "gene_info.csv", index=False)
    print(f"Saved: gene_info.csv")
    print(f"  True DE genes: {gene_info['is_de'].sum()}")

    # === 5. DE detection comparison ===
    print("\nLoading DE results...")

    # scVI DE results
    de_scvi = pd.read_csv(RESULTS_DIR / "scvi" / "de_results.csv")
    print(f"  scVI DE results: {len(de_scvi)} genes")

    # scDistill DE results
    de_scdistill = pd.read_csv(RESULTS_DIR / "scdistill" / "de_results.csv")
    print(f"  scDistill DE results: {len(de_scdistill)} genes")

    # Merge with true DE status
    de_comparison = gene_info[["gene", "is_de", "true_lfc"]].copy()
    de_comparison = de_comparison.rename(columns={"is_de": "true_de", "true_lfc": "true_lfc"})

    # Add scVI results
    de_scvi_subset = de_scvi[["gene", "lfc_mean", "is_de"]].rename(columns={"lfc_mean": "lfc_scvi", "is_de": "detected_scvi"})
    de_comparison = de_comparison.merge(de_scvi_subset, on="gene", how="left")

    # Add scDistill results
    de_scdistill_subset = de_scdistill[["gene", "lfc_mean", "is_de"]].rename(columns={"lfc_mean": "lfc_scdistill", "is_de": "detected_scdistill"})
    de_comparison = de_comparison.merge(de_scdistill_subset, on="gene", how="left")

    de_comparison.to_csv(OUTPUT_DIR / "de_comparison.csv", index=False)
    print(f"Saved: de_comparison.csv")

    # === 6. Summary statistics ===
    print("\n" + "=" * 60)
    print("DE Detection Summary")
    print("=" * 60)

    true_de = de_comparison["true_de"].values
    detected_scvi = de_comparison["detected_scvi"].fillna(False).values
    detected_scdistill = de_comparison["detected_scdistill"].fillna(False).values

    # scVI
    tp_scvi = (true_de & detected_scvi).sum()
    fp_scvi = (~true_de & detected_scvi).sum()
    fn_scvi = (true_de & ~detected_scvi).sum()
    precision_scvi = tp_scvi / (tp_scvi + fp_scvi) if (tp_scvi + fp_scvi) > 0 else 0
    recall_scvi = tp_scvi / (tp_scvi + fn_scvi) if (tp_scvi + fn_scvi) > 0 else 0
    f1_scvi = 2 * precision_scvi * recall_scvi / (precision_scvi + recall_scvi) if (precision_scvi + recall_scvi) > 0 else 0

    print(f"\nscVI:")
    print(f"  TP: {tp_scvi}, FP: {fp_scvi}, FN: {fn_scvi}")
    print(f"  Precision: {precision_scvi:.3f}, Recall: {recall_scvi:.3f}, F1: {f1_scvi:.3f}")

    # scDistill
    tp_scdistill = (true_de & detected_scdistill).sum()
    fp_scdistill = (~true_de & detected_scdistill).sum()
    fn_scdistill = (true_de & ~detected_scdistill).sum()
    precision_scdistill = tp_scdistill / (tp_scdistill + fp_scdistill) if (tp_scdistill + fp_scdistill) > 0 else 0
    recall_scdistill = tp_scdistill / (tp_scdistill + fn_scdistill) if (tp_scdistill + fn_scdistill) > 0 else 0
    f1_scdistill = 2 * precision_scdistill * recall_scdistill / (precision_scdistill + recall_scdistill) if (precision_scdistill + recall_scdistill) > 0 else 0

    print(f"\nscDistill:")
    print(f"  TP: {tp_scdistill}, FP: {fp_scdistill}, FN: {fn_scdistill}")
    print(f"  Precision: {precision_scdistill:.3f}, Recall: {recall_scdistill:.3f}, F1: {f1_scdistill:.3f}")

    # === 7. LFC correlation ===
    print("\n" + "=" * 60)
    print("LFC Correlation (True DE genes only)")
    print("=" * 60)

    de_genes = de_comparison[de_comparison["true_de"]]

    # scVI LFC correlation
    valid_scvi = de_genes[["true_lfc", "lfc_scvi"]].dropna()
    if len(valid_scvi) > 0:
        corr_scvi = valid_scvi["true_lfc"].corr(valid_scvi["lfc_scvi"])
        print(f"  scVI: r = {corr_scvi:.3f} (n={len(valid_scvi)})")

    # scDistill LFC correlation
    valid_scdistill = de_genes[["true_lfc", "lfc_scdistill"]].dropna()
    if len(valid_scdistill) > 0:
        corr_scdistill = valid_scdistill["true_lfc"].corr(valid_scdistill["lfc_scdistill"])
        print(f"  scDistill: r = {corr_scdistill:.3f} (n={len(valid_scdistill)})")

    # === 8. Save LFC comparison for true DE genes ===
    lfc_comparison = de_genes[["gene", "true_lfc", "lfc_scvi", "lfc_scdistill"]].copy()
    lfc_comparison.to_csv(OUTPUT_DIR / "lfc_comparison.csv", index=False)
    print(f"\nSaved: lfc_comparison.csv")

    print("\n" + "=" * 60)
    print("Data preparation complete!")
    print("=" * 60)
    print(f"\nOutput files in: {OUTPUT_DIR}")
    for f in sorted(OUTPUT_DIR.glob("*.csv")):
        print(f"  - {f.name}")


if __name__ == "__main__":
    main()
