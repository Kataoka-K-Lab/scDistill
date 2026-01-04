"""MNN (Mutual Nearest Neighbors) teacher for batch correction."""

import numpy as np
import pandas as pd
from typing import Optional
from .base import BaseTeacher


class MNNTeacher(BaseTeacher):
    """MNN (Mutual Nearest Neighbors) batch correction.

    Implements the MNN correction approach from Haghverdi et al. 2018.
    This teacher applies MNN correction to PCA embeddings.

    Note: Requires the 'mnnpy' package to be installed.
    Install with: pip install mnnpy

    Parameters
    ----------
    k : int, default=20
        Number of nearest neighbors for MNN.
    sigma : float, default=1.0
        Bandwidth for Gaussian kernel.
    var_adj : bool, default=True
        Adjust variances.

    Examples
    --------
    >>> teacher = MNNTeacher()
    >>> Z_corrected = teacher.fit_transform(X_pca, batch_labels)
    """

    name = "MNNTeacher"

    def __init__(
        self,
        k: int = 20,
        sigma: float = 1.0,
        var_adj: bool = True,
    ):
        super().__init__()
        self.k = k
        self.sigma = sigma
        self.var_adj = var_adj

    def fit_transform(
        self,
        X_pca: np.ndarray,
        batch_labels: np.ndarray,
        obs: Optional[pd.DataFrame] = None,
        verbose: bool = True,
        adata=None,
        batch_key: str = "batch",
        **kwargs,
    ) -> np.ndarray:
        """Apply MNN batch correction.

        Parameters
        ----------
        X_pca : np.ndarray
            PCA embeddings (n_cells, n_pcs).
        batch_labels : np.ndarray
            Batch labels (n_cells,).
        obs : pd.DataFrame, optional
            Not used.
        verbose : bool
            Print progress.

        Returns
        -------
        Z_corrected : np.ndarray
            MNN-corrected embeddings.
        """
        try:
            import mnnpy
        except ImportError:
            raise ImportError(
                "MNNTeacher requires the 'mnnpy' package. "
                "Install with: pip install mnnpy"
            )

        if verbose:
            print(f"{self.name}: k={self.k}, sigma={self.sigma}")

        # Split by batch
        unique_batches = np.unique(batch_labels)
        datasets = []
        batch_indices = []

        for batch in unique_batches:
            mask = batch_labels == batch
            datasets.append(X_pca[mask])
            batch_indices.append(np.where(mask)[0])

        # Run MNN
        corrected, _, _ = mnnpy.mnn_correct(
            *datasets,
            k=self.k,
            sigma=self.sigma,
            var_adj=self.var_adj,
            var_index=0,  # Use first batch as reference
        )

        # mnnpy returns concatenated array
        # Need to reorder to original cell order
        self.Z_corrected = np.zeros_like(X_pca)
        start_idx = 0
        for indices in batch_indices:
            end_idx = start_idx + len(indices)
            self.Z_corrected[indices] = corrected[start_idx:end_idx]
            start_idx = end_idx

        self._is_fitted = True

        if verbose:
            print(f"  Corrected shape: {self.Z_corrected.shape}")

        return self.Z_corrected

    def __repr__(self) -> str:
        return f"MNNTeacher(k={self.k}, sigma={self.sigma})"
