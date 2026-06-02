"""
03_compute_umap.py

Compute UMAP coordinates for Raw, scVI, and scDistill latent spaces.
Export as CSV for R plotting.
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

    # Paths
    DATA_DIR = Path(__file__).parents[2] / "data" / "covid"
    RESULTS_DIR = Path(__file__).parents[2] / "results" / "covid"
    OUTPUT_DIR = Path(__file__).parents[1] / "data"
    OUTPUT_DIR.mkdir(exist_ok=True)

    print("="*60)
    print("Computing UMAP coordinates for all methods")
    print("="*60)

    # Load data (use subtype-annotated if available)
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

    # Get embeddings
    print("\nComputing embeddings...")

    # Raw: PCA
    adata_copy = adata.copy()
    sc.pp.pca(adata_copy, n_comps=30)
    X_raw = adata_copy.obsm["X_pca"]
    print(f"  Raw PCA: {X_raw.shape}")

    # scVI latent
    X_scvi = scvi_model.get_latent_representation(adata)
    print(f"  scVI latent: {X_scvi.shape}")

    # scDistill student latent
    X_scdistill = scdistill_model.latent.student
    print(f"  scDistill latent: {X_scdistill.shape}")

    # Compute UMAPs
    print("\nComputing UMAPs...")

    # Raw UMAP
    print("  Computing Raw UMAP...")
    adata_raw = sc.AnnData(obs=adata.obs.copy())
    adata_raw.obsm["X_pca"] = X_raw
    sc.pp.neighbors(adata_raw, use_rep="X_pca", n_neighbors=15)
    sc.tl.umap(adata_raw, random_state=42)
    umap_raw = adata_raw.obsm["X_umap"]

    # scVI UMAP
    print("  Computing scVI UMAP...")
    adata_scvi = sc.AnnData(obs=adata.obs.copy())
    adata_scvi.obsm["X_latent"] = X_scvi
    sc.pp.neighbors(adata_scvi, use_rep="X_latent", n_neighbors=15)
    sc.tl.umap(adata_scvi, random_state=42)
    umap_scvi = adata_scvi.obsm["X_umap"]

    # scDistill UMAP
    print("  Computing scDistill UMAP...")
    adata_scdistill = sc.AnnData(obs=adata.obs.copy())
    adata_scdistill.obsm["X_latent"] = X_scdistill
    sc.pp.neighbors(adata_scdistill, use_rep="X_latent", n_neighbors=15)
    sc.tl.umap(adata_scdistill, random_state=42)
    umap_scdistill = adata_scdistill.obsm["X_umap"]

    # Create combined dataframe
    print("\nSaving UMAP coordinates...")

    # Base metadata
    df_base = pd.DataFrame({
        "cell_id": adata.obs.index,
        "study": adata.obs["study"].values,
        "celltype": adata.obs["celltype_major"].values,
        "celltype_subtype": adata.obs.get("celltype_subtype", adata.obs["celltype_major"]).values,
        "condition": adata.obs["condition"].values,
    })

    # Raw UMAP
    df_raw = df_base.copy()
    df_raw["UMAP1"] = umap_raw[:, 0]
    df_raw["UMAP2"] = umap_raw[:, 1]
    df_raw["method"] = "Raw"

    # scVI UMAP
    df_scvi = df_base.copy()
    df_scvi["UMAP1"] = umap_scvi[:, 0]
    df_scvi["UMAP2"] = umap_scvi[:, 1]
    df_scvi["method"] = "scVI"

    # scDistill UMAP
    df_scdistill = df_base.copy()
    df_scdistill["UMAP1"] = umap_scdistill[:, 0]
    df_scdistill["UMAP2"] = umap_scdistill[:, 1]
    df_scdistill["method"] = "scDistill"

    # Combine all
    df_all = pd.concat([df_raw, df_scvi, df_scdistill], ignore_index=True)

    output_path = OUTPUT_DIR / "umap_coordinates.csv"
    df_all.to_csv(output_path, index=False)
    print(f"  Saved: {output_path}")
    print(f"  Shape: {df_all.shape}")

    print("\nDone!")


if __name__ == "__main__":
    main()
