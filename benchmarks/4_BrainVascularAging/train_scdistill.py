"""Train scDistill on Brain Vascular Aging dataset.

This script trains scDistill on the integrated mouse brain vascular aging dataset,
saves the model, and generates UMAP visualizations.

Usage:
    PYTHONPATH=. uv run python benchmarks/4_BrainVascularAging/train_scdistill.py
"""

import os
import sys
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
    ]
)
logger = logging.getLogger(__name__)

# Force unbuffered output
os.environ["PYTHONUNBUFFERED"] = "1"


def main():
    # Paths
    DATA_PATH = Path("benchmarks/4_BrainVascularAging/data/integrated_mouse.h5ad")
    RESULTS_DIR = Path("benchmarks/4_BrainVascularAging/results/scdistill")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    FIGURES_DIR = RESULTS_DIR / "figures"
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    MODEL_DIR = RESULTS_DIR / "model"

    # Load data
    logger.info("=" * 70)
    logger.info("Loading data...")
    logger.info("=" * 70)
    adata = sc.read_h5ad(DATA_PATH)
    logger.info(f"Shape: {adata.shape}")
    logger.info(f"Samples: {adata.obs['sample'].nunique()}")
    logger.info(f"Cell types: {adata.obs['celltype'].nunique()}")

    # Check if raw counts exist
    if adata.raw is not None:
        logger.info("Using adata.raw for training")
        adata_train = adata.raw.to_adata()
        adata_train.obs = adata.obs.copy()
    else:
        logger.info("Using adata.X for training")
        adata_train = adata

    # Initialize scDistill
    logger.info("=" * 70)
    logger.info("Initializing scDistill...")
    logger.info("=" * 70)

    from scdistill import Distiller
    from scdistill.teachers import HarmonyTeacher

    teacher = HarmonyTeacher(theta=2.0)
    model = Distiller(
        adata_train,
        batch_key="sample",
        teacher=teacher,
        n_latent=50,
        n_hidden=128,
        n_layers=2,
        use_batch_conditioning=True,
        n_batch_embedding=10,
    )
    logger.info(f"Model: {model}")

    # Train
    logger.info("=" * 70)
    logger.info("Training scDistill...")
    logger.info("=" * 70)

    model.train(
        n_epochs_encoder=100,
        n_epochs_decoder=100,
        batch_size=512,
        lr=1e-3,
        early_stopping=True,
        patience=15,
        verbose=True,
    )

    # Save model
    logger.info("=" * 70)
    logger.info(f"Saving model to {MODEL_DIR}...")
    logger.info("=" * 70)
    model.save(str(MODEL_DIR), overwrite=True)

    # Get latent representation
    logger.info("=" * 70)
    logger.info("Getting latent representation...")
    logger.info("=" * 70)
    Z = model.latent.student
    logger.info(f"Latent shape: {Z.shape}")

    # Store in original adata for visualization
    adata.obsm['X_scDistill'] = Z

    # Compute UMAP
    logger.info("=" * 70)
    logger.info("Computing UMAP...")
    logger.info("=" * 70)
    sc.pp.neighbors(adata, use_rep='X_scDistill', n_neighbors=30)
    sc.tl.umap(adata)

    # Save UMAP coordinates
    umap_df = pd.DataFrame({
        'UMAP1': adata.obsm['X_umap'][:, 0],
        'UMAP2': adata.obsm['X_umap'][:, 1],
        'sample': adata.obs['sample'].values,
        'celltype': adata.obs['celltype'].values,
        'age': adata.obs['age'].values,
        'project': adata.obs['project'].values,
    })
    umap_path = FIGURES_DIR / "scdistill_umap.csv"
    umap_df.to_csv(umap_path, index=False)
    logger.info(f"Saved UMAP coordinates to {umap_path}")

    # Plot UMAPs
    logger.info("=" * 70)
    logger.info("Generating UMAP plots...")
    logger.info("=" * 70)

    # UMAP by sample
    fig, ax = plt.subplots(figsize=(12, 10))
    sc.pl.umap(adata, color='sample', ax=ax, show=False, title='Sample', legend_loc='right margin')
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "umap_sample.png", dpi=150, bbox_inches='tight')
    plt.savefig(FIGURES_DIR / "umap_sample.pdf", bbox_inches='tight')
    plt.close()

    # UMAP by celltype
    fig, ax = plt.subplots(figsize=(12, 10))
    sc.pl.umap(adata, color='celltype', ax=ax, show=False, title='Cell Type', legend_loc='right margin')
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "umap_celltype.png", dpi=150, bbox_inches='tight')
    plt.savefig(FIGURES_DIR / "umap_celltype.pdf", bbox_inches='tight')
    plt.close()

    # UMAP by age
    fig, ax = plt.subplots(figsize=(12, 10))
    sc.pl.umap(adata, color='age', ax=ax, show=False, title='Age')
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "umap_age.png", dpi=150, bbox_inches='tight')
    plt.savefig(FIGURES_DIR / "umap_age.pdf", bbox_inches='tight')
    plt.close()

    # UMAP by project
    fig, ax = plt.subplots(figsize=(12, 10))
    sc.pl.umap(adata, color='project', ax=ax, show=False, title='Project', legend_loc='right margin')
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "umap_project.png", dpi=150, bbox_inches='tight')
    plt.savefig(FIGURES_DIR / "umap_project.pdf", bbox_inches='tight')
    plt.close()

    # Combined plot
    fig, axes = plt.subplots(2, 2, figsize=(20, 16))
    sc.pl.umap(adata, color='sample', ax=axes[0, 0], show=False, title='Sample')
    sc.pl.umap(adata, color='celltype', ax=axes[0, 1], show=False, title='Cell Type')
    sc.pl.umap(adata, color='age', ax=axes[1, 0], show=False, title='Age')
    sc.pl.umap(adata, color='project', ax=axes[1, 1], show=False, title='Project')
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "umap_combined.png", dpi=150, bbox_inches='tight')
    plt.savefig(FIGURES_DIR / "umap_combined.pdf", bbox_inches='tight')
    plt.close()

    logger.info("=" * 70)
    logger.info("Done!")
    logger.info("=" * 70)
    logger.info(f"Model saved to: {MODEL_DIR}")
    logger.info(f"Figures saved to: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
