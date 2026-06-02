"""Harmony teacher for batch correction.

Simple wrapper around the harmonypy library.
"""

import numpy as np
import pandas as pd
from typing import Optional
import logging

from .base import BaseTeacher

logger = logging.getLogger(__name__)


class HarmonyTeacher(BaseTeacher):
    """Harmony batch correction using harmonypy.

    Parameters
    ----------
    theta : float or None, default=None
        Diversity penalty for batch correction.
        If None (default), theta is adaptively determined based on
        the PCA centroid distance between batches.
    max_iter : int, default=10
        Maximum Harmony iterations.

    Examples
    --------
    >>> teacher = HarmonyTeacher()
    >>> Z_corrected = teacher.fit_transform(X_pca, batch_labels)
    """

    name = "HarmonyTeacher"

    def __init__(
        self,
        theta: Optional[float] = None,
        max_iter: int = 10,
    ):
        super().__init__()
        self.theta = theta
        self.max_iter = max_iter

    @staticmethod
    def _estimate_theta(X_pca: np.ndarray, batch_labels: np.ndarray) -> float:
        """Estimate theta based on PCA centroid distance between batches.

        Computes the mean pairwise centroid distance between batches
        and maps it to an appropriate theta value.

        Parameters
        ----------
        X_pca : np.ndarray
            PCA embeddings (n_cells, n_pcs).
        batch_labels : np.ndarray
            Batch labels (n_cells,).

        Returns
        -------
        float
            Estimated theta value.
        """
        unique_batches = np.unique(batch_labels)
        if len(unique_batches) <= 1:
            return 2.0

        # Compute batch centroids
        centroids = []
        for b in unique_batches:
            mask = batch_labels == b
            centroids.append(X_pca[mask].mean(axis=0))

        # Mean pairwise centroid distance
        dists = []
        for i in range(len(centroids)):
            for j in range(i + 1, len(centroids)):
                dists.append(np.linalg.norm(centroids[i] - centroids[j]))
        mean_dist = np.mean(dists)

        # Adaptive mapping:
        #   dist < 5  (weak batch)   -> theta = 2.0
        #   dist ~ 10 (medium batch) -> theta = 2.0
        #   dist ~ 20 (strong batch) -> theta = 4.0
        #   dist > 30                -> theta = 6.0
        if mean_dist < 10:
            theta = 2.0
        else:
            theta = 2.0 + 2.0 * (mean_dist - 10) / 10
            theta = min(theta, 6.0)

        return round(theta, 1)

    def fit_transform(
        self,
        X_pca: np.ndarray,
        batch_labels: np.ndarray,
        obs: Optional[pd.DataFrame] = None,
        verbose: bool = True,
        **kwargs,
    ) -> np.ndarray:
        """Apply Harmony batch correction.

        Parameters
        ----------
        X_pca : np.ndarray
            PCA embeddings (n_cells, n_pcs).
        batch_labels : np.ndarray
            Batch labels (n_cells,).
        obs : pd.DataFrame, optional
            Not used (for API compatibility).
        verbose : bool
            Print progress.
        **kwargs
            Additional arguments (ignored).

        Returns
        -------
        Z_corrected : np.ndarray
            Harmony-corrected embeddings (n_cells, n_pcs).
        """
        import harmonypy

        # Ensure X_pca is (N, d)
        if X_pca.shape[0] < X_pca.shape[1]:
            X_pca = X_pca.T

        # Determine theta
        if self.theta is None:
            theta = self._estimate_theta(X_pca, batch_labels)
            if verbose:
                logger.info(f"{self.name}: adaptive theta={theta}, max_iter={self.max_iter}")
        else:
            theta = self.theta
            if verbose:
                logger.info(f"{self.name}: theta={theta}, max_iter={self.max_iter}")

        # Create DataFrame for batch labels
        meta_data = pd.DataFrame({'batch': batch_labels})

        # Run harmonypy. theta must be given per covariate as a sequence
        # (harmonypy calls len(theta)); we have a single covariate ('batch').
        harmony_out = harmonypy.run_harmony(
            X_pca,
            meta_data,
            'batch',
            theta=[float(theta)],
            max_iter_harmony=self.max_iter,
            verbose=verbose,
        )

        # Get corrected embedding (harmonypy returns Z_corr as (d, N))
        Z_corr = harmony_out.Z_corr.T  # Convert to (N, d)

        self.Z_corrected = Z_corr
        self._is_fitted = True
        return self.Z_corrected

    def __repr__(self) -> str:
        return f"HarmonyTeacher(theta={self.theta}, max_iter={self.max_iter})"
