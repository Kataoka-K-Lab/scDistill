#!/usr/bin/env python
"""Preprocess COVID-19 PBMC datasets with proper QC.

Features:
- Scrublet doublet detection and removal
- MT% filtering
- min_genes/min_cells filtering
- NO HVG selection (keeps all common genes for DE analysis)
- Cell type harmonization (celltype_major)

Usage:
    PYTHONPATH=. uv run python benchmarks/3_RealData/preprocess_covid.py
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import scrublet as scr

# Configuration
MIN_GENES_PER_CELL = 200
MIN_CELLS_PER_GENE = 3
MAX_MT_PCT = 20.0
MAX_GENES_PER_CELL = 6000  # Upper bound for doublet filtering
SCRUBLET_THRESHOLD = 0.25  # Default threshold

# Sample selections (top N by cell count)
WILK_COVID_SAMPLES = ["C3", "C1 B", "C4", "C7", "C1 A"]
WILK_HEALTHY_SAMPLES = ["H4", "H5", "H3", "H1", "H6"]
STEPHENSON_COVID_SAMPLES = ["MH9143427", "AP6", "MH9143277", "AP11", "MH9143326"]
STEPHENSON_HEALTHY_SAMPLES = ["MH8919333", "MH8919332", "MH8919283", "MH8919178", "newcastle74"]

# Cell type harmonization mapping
CELLTYPE_MAPPING = {
    # Wilk cell types (coarse)
    "CD4 T": "CD4_T",
    "CD8 T": "CD8_T",
    "NK": "NK",
    "B": "B",
    "Monocyte": "Monocyte",
    "DC": "DC",
    "Platelet": "Platelet",
    "RBC": "RBC",
    "Neutrophil": "Neutrophil",
    "Plasma cell": "Plasma",
    "gdT": "gdT",
    "Stem cell": "HSPC",
    # Stephenson cell types (fine-grained)
    "CD4.Naive": "CD4_T",
    "CD4.CM": "CD4_T",
    "CD4.EM": "CD4_T",
    "CD4.IL22": "CD4_T",
    "CD4.Tfh": "CD4_T",
    "CD4.Th1": "CD4_T",
    "CD4.Th17": "CD4_T",
    "CD4.Th2": "CD4_T",
    "Treg": "CD4_T",
    "CD8.Naive": "CD8_T",
    "CD8.CM": "CD8_T",
    "CD8.EM": "CD8_T",
    "CD8.TE": "CD8_T",
    "gdT_TRGV9": "gdT",
    "gdT_TRDV1": "gdT",
    "gdT_TRDV2": "gdT",
    "MAIT": "MAIT",
    "NKT": "NKT",
    "NK_CD56bright": "NK",
    "NK_CD56dim": "NK",
    "NK_prolif": "NK",
    "ILC": "ILC",
    "B_exhausted": "B",
    "B_immature": "B",
    "B_malignant": "B",
    "B_naive": "B",
    "B_non-switched_memory": "B",
    "B_switched_memory": "B",
    "Plasmablast": "Plasma",
    "CD14_mono": "Monocyte",
    "CD16_mono": "Monocyte",
    "cDC1": "DC",
    "cDC2": "DC",
    "pDC": "pDC",
    "ASDC": "DC",
    "Platelets": "Platelet",
    "RBC": "RBC",
    "Eryth": "RBC",
    "HSPC": "HSPC",
    "HSC": "HSPC",
    "LMPP": "HSPC",
    "GMP": "HSPC",
    "Neutrophil": "Neutrophil",
    "Megakaryocyte": "Megakaryocyte",
}

MAJOR_CELLTYPES = ["Monocyte", "CD8_T", "NK", "CD4_T", "B"]


def run_scrublet(adata: sc.AnnData, verbose: bool = True) -> sc.AnnData:
    """Run Scrublet doublet detection on AnnData.

    Returns adata with doublet_score and predicted_doublet columns added.
    """
    if verbose:
        print("  Running Scrublet doublet detection...")

    # Get count matrix
    X = adata.X
    if hasattr(X, 'toarray'):
        X = X.toarray()

    # Run Scrublet
    scrub = scr.Scrublet(X, expected_doublet_rate=0.06)
    doublet_scores, predicted_doublets = scrub.scrub_doublets(
        min_counts=2,
        min_cells=3,
        min_gene_variability_pctl=85,
        n_prin_comps=30,
        verbose=False
    )

    # Use automatic threshold if available, else use default
    threshold = scrub.threshold_
    if threshold is None or np.isnan(threshold):
        threshold = SCRUBLET_THRESHOLD
        predicted_doublets = doublet_scores > threshold

    adata.obs["doublet_score"] = doublet_scores
    adata.obs["predicted_doublet"] = predicted_doublets

    n_doublets = predicted_doublets.sum()
    if verbose:
        print(f"    Detected {n_doublets} doublets ({100*n_doublets/len(adata):.1f}%), threshold={threshold:.3f}")

    return adata


def load_wilk(data_dir: Path, verbose: bool = True) -> sc.AnnData:
    """Load and process Wilk dataset."""
    if verbose:
        print("\n" + "=" * 60)
        print("Loading Wilk dataset (GSE150728)")
        print("=" * 60)

    adata = sc.read_h5ad(data_dir / "wilk" / "raw" / "blish_wilk.h5ad")
    if verbose:
        print(f"  Original shape: {adata.shape}")

    # Use raw counts from 'matrix' layer
    adata.X = adata.layers["matrix"].copy()

    # Select samples
    covid_mask = adata.obs["Donor_full"].isin(WILK_COVID_SAMPLES)
    healthy_mask = adata.obs["Donor_full"].isin(WILK_HEALTHY_SAMPLES)
    adata = adata[covid_mask | healthy_mask].copy()

    if verbose:
        print(f"  After sample selection: {adata.shape}")

    # Standardize metadata
    adata.obs["study"] = "wilk"
    adata.obs["batch"] = "wilk"
    adata.obs["sample"] = adata.obs["Donor_full"].astype(str)
    adata.obs["condition"] = adata.obs["Status"].map(
        {"COVID": "covid", "Healthy": "healthy"}
    ).astype(str)
    adata.obs["celltype"] = adata.obs["cell_type_coarse"].astype(str)

    # Keep only necessary columns
    adata.obs = adata.obs[["study", "batch", "sample", "condition", "celltype"]]
    adata.layers = {}

    return adata


def load_stephenson(data_dir: Path, verbose: bool = True) -> sc.AnnData:
    """Load and process Stephenson dataset."""
    if verbose:
        print("\n" + "=" * 60)
        print("Loading Stephenson dataset (E-MTAB-10026)")
        print("=" * 60)

    adata = sc.read_h5ad(data_dir / "stephenson" / "raw" / "haniffa_stephenson.h5ad")
    if verbose:
        print(f"  Original shape: {adata.shape}")

    # Use raw counts from 'raw' layer
    adata.X = adata.layers["raw"].copy()

    # Filter to Covid and Healthy only
    adata = adata[adata.obs["Status"].isin(["Covid", "Healthy"])].copy()

    # Select samples
    covid_mask = adata.obs["sample_id"].isin(STEPHENSON_COVID_SAMPLES)
    healthy_mask = adata.obs["sample_id"].isin(STEPHENSON_HEALTHY_SAMPLES)
    adata = adata[covid_mask | healthy_mask].copy()

    if verbose:
        print(f"  After sample selection: {adata.shape}")

    # Standardize metadata
    adata.obs["study"] = "stephenson"
    adata.obs["batch"] = "stephenson"
    adata.obs["sample"] = adata.obs["sample_id"].astype(str)
    adata.obs["condition"] = adata.obs["Status"].map(
        {"Covid": "covid", "Healthy": "healthy"}
    ).astype(str)
    adata.obs["celltype"] = adata.obs["full_clustering"].astype(str)

    # Keep only necessary columns
    adata.obs = adata.obs[["study", "batch", "sample", "condition", "celltype"]]
    adata.layers = {}

    return adata


def preprocess_adata(adata: sc.AnnData, verbose: bool = True) -> sc.AnnData:
    """Apply QC filtering including Scrublet to a single AnnData."""
    if verbose:
        study = adata.obs["study"].iloc[0]
        print(f"\n  Preprocessing {study}...")
        print(f"    Initial shape: {adata.shape}")

    # Store raw counts
    adata.layers["counts"] = adata.X.copy()

    # Basic QC
    sc.pp.filter_cells(adata, min_genes=MIN_GENES_PER_CELL)
    sc.pp.filter_genes(adata, min_cells=MIN_CELLS_PER_GENE)

    if verbose:
        print(f"    After basic QC: {adata.shape}")

    # Calculate QC metrics
    adata.var["mt"] = adata.var_names.str.startswith(("MT-", "mt-"))
    sc.pp.calculate_qc_metrics(
        adata, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True
    )

    # Filter high MT cells
    n_before = adata.n_obs
    adata = adata[adata.obs["pct_counts_mt"] < MAX_MT_PCT].copy()
    if verbose:
        print(f"    Removed {n_before - adata.n_obs} high-MT cells (>{MAX_MT_PCT}%)")

    # Filter cells with too many genes (likely doublets)
    n_before = adata.n_obs
    adata = adata[adata.obs["n_genes_by_counts"] < MAX_GENES_PER_CELL].copy()
    if verbose:
        print(f"    Removed {n_before - adata.n_obs} high-gene cells (>{MAX_GENES_PER_CELL})")

    # Run Scrublet doublet detection
    adata = run_scrublet(adata, verbose)

    # Remove doublets
    n_before = adata.n_obs
    adata = adata[~adata.obs["predicted_doublet"]].copy()
    if verbose:
        print(f"    Removed {n_before - adata.n_obs} Scrublet-detected doublets")
        print(f"    Final shape: {adata.shape}")

    return adata


def harmonize_celltypes(adata: sc.AnnData, verbose: bool = True) -> sc.AnnData:
    """Add harmonized cell type labels."""
    if verbose:
        print("\n  Harmonizing cell types...")

    # Map to major cell types
    celltype_major = adata.obs["celltype"].map(CELLTYPE_MAPPING)

    # Handle unmapped cell types
    unmapped = celltype_major.isna()
    if unmapped.any():
        unmapped_types = adata.obs.loc[unmapped, "celltype"].unique()
        if verbose:
            print(f"    Unmapped cell types: {list(unmapped_types)}")
        celltype_major = celltype_major.fillna("Other")

    adata.obs["celltype_major"] = celltype_major.astype("category")

    if verbose:
        print(f"    Major cell types: {adata.obs['celltype_major'].value_counts().to_dict()}")

    return adata


def combine_datasets(adatas: list, verbose: bool = True) -> sc.AnnData:
    """Combine datasets WITHOUT HVG selection (keep all common genes)."""
    if verbose:
        print("\n" + "=" * 60)
        print("Combining datasets (NO HVG selection)")
        print("=" * 60)

    # Find common genes
    common_genes = set(adatas[0].var_names)
    for adata in adatas[1:]:
        common_genes = common_genes.intersection(set(adata.var_names))

    if verbose:
        print(f"  Common genes: {len(common_genes)}")

    # Subset to common genes
    common_genes = sorted(list(common_genes))
    adatas_subset = [adata[:, common_genes].copy() for adata in adatas]

    # Concatenate
    adata_combined = sc.concat(adatas_subset, join="outer", label="dataset")

    if verbose:
        print(f"  Combined shape: {adata_combined.shape}")
        print(f"  Studies: {adata_combined.obs['study'].value_counts().to_dict()}")
        print(f"  Conditions: {adata_combined.obs['condition'].value_counts().to_dict()}")

    # Ensure counts layer is present
    if "counts" not in adata_combined.layers:
        adata_combined.layers["counts"] = adata_combined.X.copy()

    return adata_combined


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess COVID-19 PBMC datasets with Scrublet QC"
    )
    parser.add_argument(
        "--quiet", action="store_true", help="Suppress progress output"
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output file path (default: benchmarks/3_RealData/data/covid/combined_qc.h5ad)"
    )

    args = parser.parse_args()
    verbose = not args.quiet

    # Paths - use v1 raw data
    v1_data_dir = Path("benchmarks/__depr/v1/3_real_data/data")
    output_dir = Path("benchmarks/3_RealData/data/covid")

    # Load datasets
    adata_wilk = load_wilk(v1_data_dir, verbose)
    adata_stephenson = load_stephenson(v1_data_dir, verbose)

    # Preprocess with Scrublet
    adata_wilk = preprocess_adata(adata_wilk, verbose)
    adata_stephenson = preprocess_adata(adata_stephenson, verbose)

    # Combine (no HVG selection)
    adata_combined = combine_datasets([adata_wilk, adata_stephenson], verbose)

    # Harmonize cell types
    adata_combined = harmonize_celltypes(adata_combined, verbose)

    # Filter out "Other" cells (unmapped cell types)
    n_before = adata_combined.n_obs
    adata_combined = adata_combined[adata_combined.obs["celltype_major"] != "Other"].copy()
    n_removed = n_before - adata_combined.n_obs
    if verbose:
        print(f"\n  Removed {n_removed} 'Other' cells ({100*n_removed/n_before:.1f}%)")
        print(f"  Shape after Other removal: {adata_combined.shape}")

    # Ensure correct data types
    for col in ["study", "batch", "condition", "sample"]:
        adata_combined.obs[col] = adata_combined.obs[col].astype("category")

    # Save
    output_path = args.output or output_dir / "combined_qc.h5ad"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if verbose:
        print(f"\n  Saving to: {output_path}")

    adata_combined.write_h5ad(output_path)

    # Print summary
    print("\n" + "=" * 60)
    print("PREPROCESSING COMPLETE")
    print("=" * 60)
    print(f"Output: {output_path}")
    print(f"Shape: {adata_combined.shape}")
    print(f"\nStudy distribution:")
    print(adata_combined.obs["study"].value_counts())
    print(f"\nCondition distribution:")
    print(adata_combined.obs["condition"].value_counts())
    print(f"\nMajor cell type distribution:")
    print(adata_combined.obs["celltype_major"].value_counts())

    # Check major cell types for DE
    print(f"\nCells per major celltype and condition:")
    for ct in MAJOR_CELLTYPES:
        ct_mask = adata_combined.obs["celltype_major"] == ct
        n_covid = (ct_mask & (adata_combined.obs["condition"] == "covid")).sum()
        n_healthy = (ct_mask & (adata_combined.obs["condition"] == "healthy")).sum()
        print(f"  {ct}: {n_covid} covid, {n_healthy} healthy")


if __name__ == "__main__":
    main()
