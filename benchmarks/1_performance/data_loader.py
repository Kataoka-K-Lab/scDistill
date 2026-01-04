"""Load and prepare simulation data for benchmarking."""
import json
import numpy as np
import scanpy as sc
from pathlib import Path
from typing import Tuple, Dict, Any
from anndata import AnnData


def load_scenario_data(
    scenario_dir: Path,
    log_normalize: bool = True,
) -> AnnData:
    """Load simulation data for a scenario.

    Parameters
    ----------
    scenario_dir : Path
        Path to scenario directory containing data.h5ad
    log_normalize : bool
        Whether to apply log1p normalization

    Returns
    -------
    adata : AnnData
        Prepared AnnData object with:
        - X: log-normalized expression (with batch effects)
        - layers['counts']: Raw counts with batch effects
        - layers['counts_no_batch']: Ground truth counts (no batch)
        - layers['X_no_batch']: Log-normalized ground truth
        - obs['sample']: Sample IDs for pseudobulk DE
    """
    adata_path = scenario_dir / "data.h5ad"
    adata = sc.read_h5ad(adata_path)

    # Ensure sample column exists (fallback for old data)
    if "sample" not in adata.obs.columns:
        print("  Warning: sample column missing, adding dynamically...")
        adata = _add_sample_column(adata)

    # Store raw counts if not already in layers
    if "counts" not in adata.layers:
        if hasattr(adata.X, "toarray"):
            adata.layers["counts"] = adata.X.toarray().copy()
        else:
            adata.layers["counts"] = adata.X.copy()

    if log_normalize:
        # Normalize X (with batch effects)
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)

        # Also normalize ground truth if available
        if "counts_no_batch" in adata.layers:
            X_no_batch = adata.layers["counts_no_batch"]
            if hasattr(X_no_batch, "toarray"):
                X_no_batch = X_no_batch.toarray()

            # Normalize per cell
            cell_sums = X_no_batch.sum(axis=1, keepdims=True)
            cell_sums[cell_sums == 0] = 1
            X_no_batch_norm = X_no_batch / cell_sums * 1e4
            adata.layers["X_no_batch"] = np.log1p(X_no_batch_norm)

    # Compute PCA and HVGs if not present
    if "highly_variable" not in adata.var:
        sc.pp.highly_variable_genes(adata, n_top_genes=min(2000, adata.n_vars))

    if "X_pca" not in adata.obsm:
        sc.pp.pca(adata, n_comps=min(50, adata.n_vars - 1))

    return adata


def _add_sample_column(adata: AnnData, n_samples_per_group: int = 3) -> AnnData:
    """Add sample column for scenarios generated without it.

    Creates samples as batch x condition x replicate combinations.
    """
    adata.obs["sample"] = ""

    for batch in adata.obs["batch"].unique():
        batch_mask = adata.obs["batch"] == batch

        for condition in adata.obs["condition"].unique():
            group_mask = batch_mask & (adata.obs["condition"] == condition)
            group_indices = np.where(group_mask)[0]

            if len(group_indices) == 0:
                continue

            # Distribute cells across samples
            np.random.seed(42)  # For reproducibility
            np.random.shuffle(group_indices)
            cells_per_sample = len(group_indices) // n_samples_per_group

            for s in range(n_samples_per_group):
                start = s * cells_per_sample
                end = (
                    (s + 1) * cells_per_sample
                    if s < n_samples_per_group - 1
                    else len(group_indices)
                )
                sample_cells = group_indices[start:end]
                sample_id = f"{batch}_{condition}_rep{s+1}"
                adata.obs.loc[adata.obs.index[sample_cells], "sample"] = sample_id

    return adata


def get_ground_truth_de(adata: AnnData) -> Tuple[np.ndarray, np.ndarray]:
    """Extract ground truth DE information.

    Returns
    -------
    is_de : np.ndarray
        Boolean array indicating DE genes
    log2fc : np.ndarray
        Ground truth log2 fold changes
    """
    is_de = adata.var["is_de_gene"].values.astype(bool)
    log2fc = adata.var["de_log2fc"].values.astype(float)
    return is_de, log2fc


def load_scenario_info(scenario_dir: Path) -> Dict[str, Any]:
    """Load scenario metadata from JSON file."""
    info_path = scenario_dir / "scenario_info.json"
    with open(info_path, "r") as f:
        return json.load(f)
