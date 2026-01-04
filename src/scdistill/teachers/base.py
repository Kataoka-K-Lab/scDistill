"""Base class for teacher models."""

from abc import ABC, abstractmethod
import numpy as np
import pandas as pd
from typing import Optional


class BaseTeacher(ABC):
    """Abstract base class for batch correction teachers.

    Teachers are batch correction methods that operate in PCA/latent space.
    They produce batch-corrected embeddings that serve as teaching signals
    for the MLP student in the distillation framework.

    Subclasses must implement:
    - fit_transform(): Apply batch correction and return corrected embeddings

    Attributes
    ----------
    name : str
        Name of the teacher method.
    needs_normalization : bool
        Whether the teacher's embeddings need normalization before distillation.
        Methods with small-scale embeddings (fastMNN, LIGER) need normalization.
    Z_corrected : np.ndarray
        Corrected embeddings after fit_transform() is called.
    """

    name: str = "BaseTeacher"
    needs_normalization: bool = False  # Default: no normalization needed

    def __init__(self):
        self.Z_corrected = None
        self._is_fitted = False

    @abstractmethod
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
        """Apply batch correction to PCA embeddings.

        Parameters
        ----------
        X_pca : np.ndarray
            PCA embeddings of shape (n_cells, n_pcs).
        batch_labels : np.ndarray
            Batch labels of shape (n_cells,).
        obs : pd.DataFrame, optional
            Cell metadata (for methods that use covariates).
        verbose : bool, default=True
            Print progress.
        adata : AnnData, optional
            Full AnnData object (required for some teachers like fastMNN, Symphony, LIGER).
        batch_key : str, default="batch"
            Key in adata.obs for batch labels.
        **kwargs
            Additional keyword arguments for specific teachers.

        Returns
        -------
        Z_corrected : np.ndarray
            Batch-corrected embeddings of shape (n_cells, n_pcs).
        """
        pass

    def get_corrected_embeddings(self) -> np.ndarray:
        """Get the corrected embeddings from last fit_transform call."""
        if not self._is_fitted:
            raise ValueError(f"{self.name} has not been fitted. Call fit_transform() first.")
        return self.Z_corrected.copy()

    def __repr__(self) -> str:
        return f"{self.name}()"
