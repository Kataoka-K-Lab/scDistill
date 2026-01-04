#!/usr/bin/env python
"""Preprocess mouse hypothalamus scRNA-seq datasets.

Loads Campbell (GSE93374) and Chen (GSE87544) datasets,
performs QC, normalization, and creates a combined h5ad file.

Usage:
    python benchmarks/3_real_data/preprocess_data.py
"""
import argparse
import gzip
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse

from config import RealDataConfig


def load_campbell(config: RealDataConfig, verbose: bool = True) -> sc.AnnData:
    """Load Campbell dataset (GSE93374).

    Parameters
    ----------
    config : RealDataConfig
        Configuration object
    verbose : bool
        Print progress

    Returns
    -------
    adata : AnnData
        Loaded and annotated data
    """
    if verbose:
        print("\n" + "=" * 60)
        print("Loading Campbell dataset (GSE93374)")
        print("=" * 60)

    raw_dir = config.data_dir / "campbell" / "raw"
    dge_file = raw_dir / "GSE93374_Merged_all_020816_DGE.txt.gz"

    if verbose:
        print(f"  Reading: {dge_file}")

    # Read DGE matrix (genes x cells, tab-separated)
    # First row is cell barcodes, first column is gene names
    with gzip.open(dge_file, 'rt') as f:
        # Read header (cell barcodes)
        header = f.readline().strip().split('\t')
        cell_ids = header  # All are cell IDs

        # Read data
        genes = []
        data_rows = []
        for line in f:
            parts = line.strip().split('\t')
            genes.append(parts[0])
            data_rows.append([int(x) for x in parts[1:]])

    if verbose:
        print(f"  Found {len(genes)} genes and {len(cell_ids)} cells")

    # Create count matrix (cells x genes)
    X = np.array(data_rows, dtype=np.float32).T
    X = sparse.csr_matrix(X)

    # Create AnnData
    adata = sc.AnnData(X=X)
    adata.var_names = genes
    adata.obs_names = cell_ids

    # Add metadata
    adata.obs["study"] = "campbell"
    adata.obs["batch"] = "campbell"

    # Extract sample info from cell IDs (e.g., arc1_TACTAACAGTAN)
    # Format: {sample}_{barcode}
    sample_ids = [cid.split('_')[0] if '_' in cid else 'unknown' for cid in cell_ids]
    adata.obs["sample"] = sample_ids

    if verbose:
        print(f"  Created AnnData: {adata.shape}")
        print(f"  Samples: {adata.obs['sample'].nunique()}")

    return adata


def load_chen(config: RealDataConfig, verbose: bool = True) -> sc.AnnData:
    """Load Chen dataset (GSE87544).

    Parameters
    ----------
    config : RealDataConfig
        Configuration object
    verbose : bool
        Print progress

    Returns
    -------
    adata : AnnData
        Loaded and annotated data
    """
    if verbose:
        print("\n" + "=" * 60)
        print("Loading Chen dataset (GSE87544)")
        print("=" * 60)

    raw_dir = config.data_dir / "chen" / "raw"
    count_file = raw_dir / "GSE87544_Merged_17samples_14437cells_count.txt.gz"
    cluster_file = raw_dir / "GSE87544_1443737Cells.SVM.cluster.identity.renamed.csv.gz"

    # Read count matrix
    if verbose:
        print(f"  Reading counts: {count_file}")

    df_counts = pd.read_csv(count_file, sep='\t', index_col=0)

    if verbose:
        print(f"  Raw shape: {df_counts.shape}")

    # Transpose to cells x genes
    X = sparse.csr_matrix(df_counts.values.T.astype(np.float32))
    cell_ids = df_counts.columns.tolist()
    genes = df_counts.index.tolist()

    # Create AnnData
    adata = sc.AnnData(X=X)
    adata.var_names = genes
    adata.obs_names = cell_ids

    # Add metadata
    adata.obs["study"] = "chen"
    adata.obs["batch"] = "chen"

    # Extract condition from cell IDs (e.g., B0CCCCGGGCTTGT_Normal, B1GCAAACCCGCGA_Hungry)
    # Format: {batch_id}{barcode}_{condition}
    conditions = []
    samples = []
    for cid in cell_ids:
        parts = cid.rsplit('_', 1)
        if len(parts) == 2:
            barcode, condition = parts
            # Map Hungry to food_deprived for clarity
            # Map all hungry variants to food_deprived
            if "hungry" in condition.lower():
                condition = "food_deprived"
            elif "normal" in condition.lower():
                condition = "normal"
            conditions.append(condition)
            # Sample is the batch prefix (B0, B1, etc.)
            sample = barcode[0:2] if len(barcode) >= 2 else "unknown"
            samples.append(sample)
        else:
            conditions.append("unknown")
            samples.append("unknown")

    adata.obs["condition"] = conditions
    adata.obs["sample"] = samples

    # Load cluster annotations
    if verbose:
        print(f"  Reading cluster annotations: {cluster_file}")

    df_clusters = pd.read_csv(cluster_file, index_col=0)

    # Map cluster IDs to cells
    cluster_map = dict(zip(df_clusters["Cell_ID_temp"], df_clusters["SVM_clusterID"]))
    adata.obs["celltype"] = [cluster_map.get(cid, "unknown") for cid in cell_ids]

    if verbose:
        print(f"  Created AnnData: {adata.shape}")
        print(f"  Conditions: {adata.obs['condition'].value_counts().to_dict()}")
        print(f"  Cell types: {adata.obs['celltype'].nunique()}")

    return adata


def preprocess_adata(
    adata: sc.AnnData,
    config: RealDataConfig,
    verbose: bool = True,
) -> sc.AnnData:
    """Preprocess a single AnnData object.

    Parameters
    ----------
    adata : AnnData
        Raw counts
    config : RealDataConfig
        Configuration
    verbose : bool
        Print progress

    Returns
    -------
    adata : AnnData
        Preprocessed data
    """
    if verbose:
        print(f"\n  Preprocessing {adata.obs['study'].iloc[0]}...")
        print(f"    Initial shape: {adata.shape}")

    # Store raw counts
    adata.layers["counts"] = adata.X.copy()

    # Basic QC
    sc.pp.filter_cells(adata, min_genes=config.min_genes_per_cell)
    sc.pp.filter_genes(adata, min_cells=config.min_cells_per_gene)

    if verbose:
        print(f"    After QC: {adata.shape}")

    # Calculate QC metrics
    adata.var["mt"] = adata.var_names.str.startswith(("mt-", "MT-"))
    sc.pp.calculate_qc_metrics(
        adata, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True
    )

    # Filter high MT cells
    if "pct_counts_mt" in adata.obs.columns:
        n_before = adata.n_obs
        adata = adata[adata.obs["pct_counts_mt"] < config.max_mt_pct, :].copy()
        if verbose:
            print(f"    Removed {n_before - adata.n_obs} high-MT cells")

    # Normalize
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)

    # Store normalized counts
    adata.layers["log1p"] = adata.X.copy()

    if verbose:
        print(f"    Final shape: {adata.shape}")

    return adata


def combine_datasets(
    adatas: list,
    config: RealDataConfig,
    verbose: bool = True,
) -> sc.AnnData:
    """Combine multiple datasets and select common HVGs.

    Parameters
    ----------
    adatas : list
        List of preprocessed AnnData objects
    config : RealDataConfig
        Configuration
    verbose : bool
        Print progress

    Returns
    -------
    adata_combined : AnnData
        Combined dataset
    """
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

    # Select HVGs
    if verbose:
        print(f"\n  Selecting {config.n_top_genes} HVGs...")

    # Need to use raw counts for HVG selection
    # First, reconstruct counts from layers
    adata_for_hvg = adata_combined.copy()
    if "counts" in adata_combined.layers:
        adata_for_hvg.X = adata_combined.layers["counts"]
        sc.pp.normalize_total(adata_for_hvg, target_sum=1e4)
        sc.pp.log1p(adata_for_hvg)

    sc.pp.highly_variable_genes(
        adata_for_hvg,
        n_top_genes=config.n_top_genes,
        batch_key="study",
        flavor="seurat_v3" if "counts" in adata_combined.layers else "seurat",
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
        description="Preprocess mouse hypothalamus scRNA-seq datasets"
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress output",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output file path (default: data/processed/combined.h5ad)",
    )

    args = parser.parse_args()
    config = RealDataConfig()
    verbose = not args.quiet

    # Load datasets
    adata_campbell = load_campbell(config, verbose)
    adata_chen = load_chen(config, verbose)

    # Add condition to Campbell (all normal, no treatment)
    adata_campbell.obs["condition"] = "normal"

    # Add celltype placeholder for Campbell (will need separate annotation)
    if "celltype" not in adata_campbell.obs.columns:
        adata_campbell.obs["celltype"] = "unknown"

    # Preprocess
    adata_campbell = preprocess_adata(adata_campbell, config, verbose)
    adata_chen = preprocess_adata(adata_chen, config, verbose)

    # Combine
    adata_combined = combine_datasets([adata_campbell, adata_chen], config, verbose)

    # Ensure correct data types
    adata_combined.obs["study"] = adata_combined.obs["study"].astype("category")
    adata_combined.obs["batch"] = adata_combined.obs["batch"].astype("category")
    adata_combined.obs["condition"] = adata_combined.obs["condition"].astype("category")

    # Save
    output_path = args.output or config.data_dir / "processed" / "combined.h5ad"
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
    print(f"\nCell type distribution (top 10):")
    print(adata_combined.obs["celltype"].value_counts().head(10))


if __name__ == "__main__":
    main()
