#!/usr/bin/env python
"""Preprocess COVID-19 PBMC datasets for scVI vs scDistill benchmark.

Loads Wilk (GSE150728) and Stephenson (E-MTAB-10026) datasets,
extracts balanced samples, and creates combined h5ad files.

Usage:
    python benchmarks/3_real_data/preprocess_covid.py
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse


# Configuration
N_SAMPLES_PER_CONDITION = 5
N_TOP_GENES = 2000
MIN_GENES_PER_CELL = 200
MIN_CELLS_PER_GENE = 3
MAX_MT_PCT = 20.0

# Sample selections (top N by cell count)
WILK_COVID_SAMPLES = ["C3", "C1 B", "C4", "C7", "C1 A"]
WILK_HEALTHY_SAMPLES = ["H4", "H5", "H3", "H1", "H6"]
STEPHENSON_COVID_SAMPLES = ["MH9143427", "AP6", "MH9143277", "AP11", "MH9143326"]
STEPHENSON_HEALTHY_SAMPLES = ["MH8919333", "MH8919332", "MH8919283", "MH8919178", "newcastle74"]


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
        print(f"  COVID samples: {WILK_COVID_SAMPLES}")
        print(f"  Healthy samples: {WILK_HEALTHY_SAMPLES}")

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

    # Clear layers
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
        print(f"  COVID samples: {STEPHENSON_COVID_SAMPLES}")
        print(f"  Healthy samples: {STEPHENSON_HEALTHY_SAMPLES}")

    # Standardize metadata
    adata.obs["study"] = "stephenson"
    adata.obs["batch"] = "stephenson"
    adata.obs["sample"] = adata.obs["sample_id"].astype(str)
    adata.obs["condition"] = adata.obs["Status"].map(
        {"Covid": "covid", "Healthy": "healthy"}
    ).astype(str)
    # Map cell type from full_clustering
    adata.obs["celltype"] = adata.obs["full_clustering"].astype(str)

    # Keep only necessary columns
    adata.obs = adata.obs[["study", "batch", "sample", "condition", "celltype"]]

    # Clear layers
    adata.layers = {}

    return adata


def preprocess_adata(adata: sc.AnnData, verbose: bool = True) -> sc.AnnData:
    """Apply QC filtering to a single AnnData."""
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

    # Calculate MT metrics
    adata.var["mt"] = adata.var_names.str.startswith(("MT-", "mt-"))
    sc.pp.calculate_qc_metrics(
        adata, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True
    )

    # Filter high MT cells
    if "pct_counts_mt" in adata.obs.columns:
        n_before = adata.n_obs
        adata = adata[adata.obs["pct_counts_mt"] < MAX_MT_PCT].copy()
        if verbose:
            print(f"    Removed {n_before - adata.n_obs} high-MT cells")

    if verbose:
        print(f"    Final shape: {adata.shape}")

    return adata


def combine_datasets(adatas: list, verbose: bool = True) -> sc.AnnData:
    """Combine datasets and select HVGs."""
    if verbose:
        print("\n" + "=" * 60)
        print("Combining datasets")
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

    # Normalize for HVG selection
    adata_for_hvg = adata_combined.copy()
    sc.pp.normalize_total(adata_for_hvg, target_sum=1e4)
    sc.pp.log1p(adata_for_hvg)

    # Select HVGs using batch-aware method
    if verbose:
        print(f"\n  Selecting {N_TOP_GENES} HVGs...")

    sc.pp.highly_variable_genes(
        adata_for_hvg,
        n_top_genes=N_TOP_GENES,
        batch_key="study",
        flavor="seurat_v3",
        layer="counts" if "counts" in adata_for_hvg.layers else None,
    )

    # Transfer HVG info
    adata_combined.var["highly_variable"] = adata_for_hvg.var["highly_variable"]

    # Subset to HVGs
    adata_hvg = adata_combined[:, adata_combined.var["highly_variable"]].copy()

    if verbose:
        print(f"  HVG subset shape: {adata_hvg.shape}")

    return adata_hvg


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess COVID-19 PBMC datasets for benchmark"
    )
    parser.add_argument(
        "--quiet", action="store_true", help="Suppress progress output"
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output file path (default: data/processed/combined_covid.h5ad)"
    )

    args = parser.parse_args()
    verbose = not args.quiet

    # Paths
    base_dir = Path(__file__).parent
    data_dir = base_dir / "data"

    # Load datasets
    adata_wilk = load_wilk(data_dir, verbose)
    adata_stephenson = load_stephenson(data_dir, verbose)

    # Preprocess
    adata_wilk = preprocess_adata(adata_wilk, verbose)
    adata_stephenson = preprocess_adata(adata_stephenson, verbose)

    # Combine
    adata_combined = combine_datasets([adata_wilk, adata_stephenson], verbose)

    # Ensure correct data types
    adata_combined.obs["study"] = adata_combined.obs["study"].astype("category")
    adata_combined.obs["batch"] = adata_combined.obs["batch"].astype("category")
    adata_combined.obs["condition"] = adata_combined.obs["condition"].astype("category")
    adata_combined.obs["sample"] = adata_combined.obs["sample"].astype("category")

    # Save
    output_path = args.output or data_dir / "processed" / "combined_covid.h5ad"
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
    print(f"\nSample distribution:")
    sample_summary = adata_combined.obs.groupby(["study", "condition"])["sample"].nunique()
    print(sample_summary)
    print(f"\nCell type distribution (top 10):")
    print(adata_combined.obs["celltype"].value_counts().head(10))


if __name__ == "__main__":
    main()
