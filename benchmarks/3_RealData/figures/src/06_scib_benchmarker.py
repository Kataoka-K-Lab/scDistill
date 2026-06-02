"""
06_scib_benchmarker.py

Compute proper scib-metrics using the Benchmarker API.
"""

import scanpy as sc
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import warnings
warnings.filterwarnings("ignore")

# Add src to path for scDistill
sys.path.insert(0, str(Path(__file__).parents[3] / "src"))

from scdistill import Distiller


def main():
    import scvi
    from scib_metrics.benchmark import Benchmarker, BioConservation, BatchCorrection

    # Paths
    DATA_DIR = Path(__file__).parents[2] / "data" / "covid"
    RESULTS_DIR = Path(__file__).parents[2] / "results" / "covid"
    OUTPUT_DIR = Path(__file__).parents[1] / "data"
    FIGURES_DIR = Path(__file__).parents[1]
    OUTPUT_DIR.mkdir(exist_ok=True)

    print("="*60)
    print("scib-metrics Benchmarker")
    print("="*60)

    # Load data with subtype annotations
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
    print(f"  scVI model loaded")

    # Load scDistill model
    scdistill_model_path = RESULTS_DIR / "scdistill_pearson" / "model"
    if not scdistill_model_path.exists():
        scdistill_model_path = RESULTS_DIR / "scdistill" / "model"
    print(f"  scDistill model: {scdistill_model_path}")
    scdistill_model = Distiller.load(str(scdistill_model_path), adata=adata)

    # Compute embeddings and store in obsm
    print("\nComputing embeddings...")

    # Raw: PCA
    sc.pp.pca(adata, n_comps=30)
    adata.obsm["X_Raw"] = adata.obsm["X_pca"].copy()
    print(f"  Raw PCA: {adata.obsm['X_Raw'].shape}")

    # scVI latent
    adata.obsm["X_scVI"] = scvi_model.get_latent_representation(adata)
    print(f"  scVI: {adata.obsm['X_scVI'].shape}")

    # scDistill student latent
    adata.obsm["X_scDistill"] = scdistill_model.latent.student
    print(f"  scDistill: {adata.obsm['X_scDistill'].shape}")

    # Run Benchmarker
    print("\n" + "="*60)
    print("Running scib-metrics Benchmarker...")
    print("="*60)

    # Use celltype_subtype for bio conservation if available
    label_key = "celltype_subtype" if "celltype_subtype" in adata.obs.columns else "celltype_major"
    print(f"  batch_key: study")
    print(f"  label_key: {label_key} ({adata.obs[label_key].nunique()} categories)")

    bm = Benchmarker(
        adata,
        batch_key="study",
        label_key=label_key,
        bio_conservation_metrics=BioConservation(),
        batch_correction_metrics=BatchCorrection(),
        embedding_obsm_keys=["X_Raw", "X_scVI", "X_scDistill"],
        n_jobs=-1,  # Use all cores
    )

    bm.benchmark()

    # Get results
    print("\n" + "="*60)
    print("Results")
    print("="*60)

    df = bm.get_results(min_max_scale=False)
    print("\nRaw results (no scaling):")
    print(df.to_string())

    df_scaled = bm.get_results(min_max_scale=True)
    print("\nScaled results (min-max):")
    print(df_scaled.to_string())

    # Save results
    df.to_csv(OUTPUT_DIR / "scib_benchmarker_raw.csv")
    df_scaled.to_csv(OUTPUT_DIR / "scib_benchmarker_scaled.csv")
    print(f"\nSaved: scib_benchmarker_raw.csv, scib_benchmarker_scaled.csv")

    # Plot results table
    print("\nGenerating results table plot...")
    import matplotlib.pyplot as plt

    # plot_results_table returns a Table object, need to get the figure
    table = bm.plot_results_table(min_max_scale=True, show=False)

    # Get current figure
    fig = plt.gcf()
    fig.savefig(FIGURES_DIR / "fig06_scib_benchmarker.pdf", bbox_inches="tight", dpi=150)
    fig.savefig(FIGURES_DIR / "fig06_scib_benchmarker.png", bbox_inches="tight", dpi=400)
    plt.close()
    print(f"Saved: fig06_scib_benchmarker.pdf/png")

    print("\nDone!")


if __name__ == "__main__":
    main()
