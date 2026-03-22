"""Data loading utilities for benchmarks.

Provides functions for loading simulation data and extracting ground truth
for DE detection evaluation.
"""

from pathlib import Path
from typing import Tuple, Optional, Dict, Any, Union

import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData


def load_scenario_data(
    data_path: Union[str, Path],
    batch_key: str = "batch",
    condition_key: str = "condition",
    celltype_key: str = "celltype",
) -> AnnData:
    """Load scenario data from h5ad file or directory.

    Parameters
    ----------
    data_path : Path
        Path to h5ad file or directory containing data.h5ad.
    batch_key : str, default="batch"
        Key for batch labels.
    condition_key : str, default="condition"
        Key for condition labels.
    celltype_key : str, default="celltype"
        Key for cell type labels.

    Returns
    -------
    AnnData
        Loaded data with validated keys.
    """
    data_path = Path(data_path)

    # Handle directory or file path
    if data_path.is_dir():
        h5ad_path = data_path / "data.h5ad"
        if not h5ad_path.exists():
            # Try alternative names
            for name in ["adata.h5ad", "simulated.h5ad"]:
                alt_path = data_path / name
                if alt_path.exists():
                    h5ad_path = alt_path
                    break
    else:
        h5ad_path = data_path

    if not h5ad_path.exists():
        raise FileNotFoundError(f"Data file not found: {h5ad_path}")

    adata = sc.read_h5ad(h5ad_path)

    # Validate required keys
    for key, name in [(batch_key, "batch"), (condition_key, "condition")]:
        if key not in adata.obs.columns:
            raise ValueError(f"Required column '{key}' ({name}) not found in adata.obs")

    return adata


def get_ground_truth_de(
    adata: AnnData,
    de_key: str = "is_de_gene",
    lfc_key: str = "de_log2fc",
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract ground truth DE information from AnnData.

    Parameters
    ----------
    adata : AnnData
        AnnData with ground truth in var.
    de_key : str, default="is_de_gene"
        Column name for DE status (boolean).
    lfc_key : str, default="de_log2fc"
        Column name for true log2 fold-change.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        (is_de, lfc) - boolean array of DE status and float array of LFCs.
    """
    if de_key not in adata.var.columns:
        raise ValueError(f"Ground truth DE column '{de_key}' not found in adata.var")

    is_de = adata.var[de_key].values.astype(bool)

    if lfc_key in adata.var.columns:
        lfc = adata.var[lfc_key].values.astype(float)
    else:
        # If no LFC provided, return zeros
        lfc = np.zeros(adata.n_vars)

    return is_de, lfc


def prepare_adata(
    adata: AnnData,
    method: str = "scdistill",
    counts_layer: str = "counts",
) -> AnnData:
    """Prepare AnnData for a specific batch correction method.

    IMPORTANT:
    - scDistill normalizes internally (raw counts → log2(CPM + 1))
    - Other methods may need pre-normalized data (log1p, scanpy default)

    Parameters
    ----------
    adata : AnnData
        Input data. Should have raw counts in X or layers['counts'].
    method : str, default="scdistill"
        Method name. Determines preprocessing:
        - "scdistill": raw counts (normalizes internally to log2(CPM + 1))
        - "scvi", "scanvi", "scarches": raw counts (have internal normalization)
        - "harmonypy", "fastmnn", "liger", "bbknn": log1p normalized
        - "scgen", "scdisinfact": log1p normalized
    counts_layer : str, default="counts"
        Layer name for raw counts.

    Returns
    -------
    AnnData
        Prepared data with appropriate normalization.

    Notes
    -----
    scDistill performs its own normalization:
        raw counts → CPM → log2(CPM + 1)

    Do NOT pre-normalize data for scDistill - it expects raw counts.
    """
    # Methods that handle raw counts internally (or use raw counts directly)
    RAW_COUNTS_METHODS = {
        "scdistill",
        "scvi",
        "scanvi",
        "scarches",
        "raw",  # Raw baseline - no preprocessing
    }

    # Get raw counts
    if counts_layer in adata.layers:
        X_counts = adata.layers[counts_layer]
    else:
        X_counts = adata.X

    method_lower = method.lower()

    # Check if method matches (exact match or starts with any raw counts method)
    uses_raw_counts = (
        method_lower in RAW_COUNTS_METHODS or
        any(method_lower.startswith(m + "_") for m in RAW_COUNTS_METHODS)
    )

    if uses_raw_counts:
        # Return raw counts - method will normalize internally
        adata_prep = AnnData(
            X=X_counts.copy() if hasattr(X_counts, "copy") else X_counts,
            obs=adata.obs.copy(),
            var=adata.var.copy(),
        )
        # Keep raw counts in layers for methods that need it
        adata_prep.layers[counts_layer] = adata_prep.X.copy()

    else:
        # Normalize for other methods (log1p, base e)
        adata_prep = AnnData(
            X=X_counts.copy() if hasattr(X_counts, "copy") else X_counts,
            obs=adata.obs.copy(),
            var=adata.var.copy(),
        )
        sc.pp.normalize_total(adata_prep, target_sum=1e4)
        sc.pp.log1p(adata_prep)

    return adata_prep


def prepare_adata_for_scdistill(
    adata: AnnData,
    counts_layer: str = "counts",
) -> AnnData:
    """Prepare AnnData specifically for scDistill.

    scDistill expects raw counts and normalizes internally to log2(CPM + 1).
    Do NOT pre-normalize the data.

    Parameters
    ----------
    adata : AnnData
        Input data with raw counts.
    counts_layer : str, default="counts"
        Layer name for raw counts.

    Returns
    -------
    AnnData
        AnnData with raw counts in X and layers['counts'].
    """
    if counts_layer in adata.layers:
        X_counts = adata.layers[counts_layer]
    else:
        X_counts = adata.X

    adata_prep = AnnData(
        X=X_counts.copy() if hasattr(X_counts, "copy") else X_counts,
        obs=adata.obs.copy(),
        var=adata.var.copy(),
    )
    adata_prep.layers[counts_layer] = adata_prep.X.copy()

    return adata_prep


def load_scenario_info(scenario_dir: Path) -> Optional[Dict[str, Any]]:
    """Load scenario metadata if available.

    Parameters
    ----------
    scenario_dir : Path
        Scenario directory.

    Returns
    -------
    Dict or None
        Scenario metadata dictionary.
    """
    import json

    info_path = scenario_dir / "scenario_info.json"
    if info_path.exists():
        with open(info_path, "r") as f:
            return json.load(f)
    return None


def validate_ground_truth(
    adata: AnnData,
    de_key: str = "is_de_gene",
    lfc_key: str = "de_log2fc",
) -> Dict[str, Any]:
    """Validate and summarize ground truth DE information.

    Parameters
    ----------
    adata : AnnData
        AnnData with ground truth.
    de_key : str
        DE status column.
    lfc_key : str
        LFC column.

    Returns
    -------
    Dict
        Summary statistics.
    """
    summary = {}

    if de_key in adata.var.columns:
        is_de = adata.var[de_key].values.astype(bool)
        summary["n_de"] = int(is_de.sum())
        summary["pct_de"] = float(100 * is_de.mean())
        summary["has_de_labels"] = True
    else:
        summary["has_de_labels"] = False

    if lfc_key in adata.var.columns:
        lfc = adata.var[lfc_key].values
        summary["lfc_min"] = float(lfc.min())
        summary["lfc_max"] = float(lfc.max())
        summary["lfc_mean_abs"] = float(np.abs(lfc[is_de]).mean()) if summary.get("has_de_labels") else None
        summary["has_lfc"] = True
    else:
        summary["has_lfc"] = False

    return summary


def set_random_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility.

    Parameters
    ----------
    seed : int, default=42
        Random seed.
    """
    import random
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
