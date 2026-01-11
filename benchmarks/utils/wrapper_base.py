"""Base class for batch correction method wrappers.

Provides a unified interface for benchmarking different batch correction methods.
All wrappers should inherit from BatchCorrectionWrapper and implement the
abstract methods.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional, Dict, Any
import numpy as np
from anndata import AnnData


class BatchCorrectionWrapper(ABC):
    """Base class for batch correction method wrappers.

    All batch correction methods should inherit from this class and implement
    the abstract methods to enable consistent benchmarking.

    Parameters
    ----------
    method_name : str
        Name of the method (e.g., "scDistill", "scVI").
    **kwargs
        Method-specific hyperparameters.

    Attributes
    ----------
    method_name : str
        Method name.
    hyperparameters : Dict
        Method hyperparameters.
    model : Any
        Trained model (method-specific).
    is_trained : bool
        Whether the model has been trained.

    Examples
    --------
    >>> class MyMethodWrapper(BatchCorrectionWrapper):
    ...     def train(self, adata, batch_key, **kwargs):
    ...         # Training implementation
    ...         pass
    ...
    ...     def correct(self, adata, **kwargs):
    ...         # Correction implementation
    ...         return adata_corrected
    """

    def __init__(self, method_name: str, **kwargs):
        self.method_name = method_name
        self.hyperparameters = kwargs
        self.model = None
        self.is_trained = False

    @abstractmethod
    def train(
        self,
        adata: AnnData,
        batch_key: str = "batch",
        labels_key: Optional[str] = None,
        condition_key: Optional[str] = None,
        **kwargs,
    ) -> None:
        """Train the batch correction model.

        Parameters
        ----------
        adata : AnnData
            Training data (appropriately normalized for this method).
        batch_key : str, default="batch"
            Column name for batch labels in adata.obs.
        labels_key : str, optional
            Column name for cell type labels (for supervised methods).
        condition_key : str, optional
            Column name for condition labels (for condition-preserving methods).
        **kwargs
            Method-specific training parameters.
        """
        pass

    @abstractmethod
    def correct(self, adata: AnnData, **kwargs) -> AnnData:
        """Apply batch correction.

        Parameters
        ----------
        adata : AnnData
            Data to correct.
        **kwargs
            Method-specific correction parameters.

        Returns
        -------
        AnnData
            Corrected data with:
            - .X: Corrected expression (if outputs_expression_matrix is True)
            - .obsm['X_emb']: Latent embedding (if outputs_embedding is True)
            - .obsp['connectivities']: k-NN graph (if outputs_graph is True)
        """
        pass

    def get_embedding(self, adata: AnnData) -> Optional[np.ndarray]:
        """Get latent embedding.

        Parameters
        ----------
        adata : AnnData
            Corrected data (from self.correct()).

        Returns
        -------
        np.ndarray or None
            Embedding matrix (n_cells, n_latent), or None if not available.
        """
        if hasattr(adata, "obsm") and "X_emb" in adata.obsm:
            return adata.obsm["X_emb"]
        return None

    def get_umap(self, adata: AnnData, n_neighbors: int = 15) -> dict:
        """Compute UMAP coordinates from embedding.

        Parameters
        ----------
        adata : AnnData
            Corrected data with embedding in obsm['X_emb'].
        n_neighbors : int, default=15
            Number of neighbors for UMAP.

        Returns
        -------
        dict
            Dictionary with UMAP coordinates. Keys depend on method:
            - scDistill: {'student': ..., 'teacher': ...}
            - scVI/scANVI: {'latent': ...}
            - Default: {'latent': ...}
        """
        import scanpy as sc

        adata_copy = adata.copy()
        if "X_emb" not in adata_copy.obsm:
            raise ValueError("Embedding not found. Run correct() first.")

        sc.pp.neighbors(adata_copy, use_rep="X_emb", n_neighbors=n_neighbors)
        sc.tl.umap(adata_copy)

        return {"latent": adata_copy.obsm["X_umap"]}

    def get_corrected_expression(self, adata: AnnData) -> Optional[np.ndarray]:
        """Get corrected expression matrix.

        Parameters
        ----------
        adata : AnnData
            Corrected data (from self.correct()).

        Returns
        -------
        np.ndarray or None
            Corrected expression (n_cells, n_genes), or None if not available.
        """
        if self.outputs_expression_matrix and adata.X is not None:
            X = adata.X
            if hasattr(X, "toarray"):
                return X.toarray()
            return np.asarray(X)
        return None

    def save(self, path: Path) -> None:
        """Save the trained model.

        Parameters
        ----------
        path : Path
            Directory to save the model.

        Raises
        ------
        NotImplementedError
            If the method doesn't support saving.
        """
        raise NotImplementedError(
            f"{self.method_name} does not implement save method"
        )

    @classmethod
    def load(cls, path: Path, **kwargs) -> "BatchCorrectionWrapper":
        """Load a saved model.

        Parameters
        ----------
        path : Path
            Directory containing the saved model.
        **kwargs
            Additional arguments (e.g., adata for scDistill).

        Returns
        -------
        BatchCorrectionWrapper
            Loaded wrapper instance.

        Raises
        ------
        NotImplementedError
            If the method doesn't support loading.
        """
        raise NotImplementedError(
            f"{cls.__name__} does not implement load method"
        )

    # Properties indicating method capabilities

    @property
    def outputs_expression_matrix(self) -> bool:
        """Whether this method outputs a corrected expression matrix."""
        return True

    @property
    def outputs_embedding(self) -> bool:
        """Whether this method outputs a latent embedding."""
        return False

    @property
    def outputs_graph(self) -> bool:
        """Whether this method outputs a k-NN graph."""
        return False

    @property
    def has_native_de(self) -> bool:
        """Whether this method has native DE analysis."""
        return False

    @property
    def requires_labels(self) -> bool:
        """Whether this method requires cell type labels for training."""
        return False

    @property
    def needs_raw_counts(self) -> bool:
        """Whether this method needs raw counts (vs pre-normalized).

        If True, the method handles normalization internally.
        If False, the method expects log-normalized data.
        """
        return True

    def get_info(self) -> Dict[str, Any]:
        """Get method information.

        Returns
        -------
        Dict[str, Any]
            Method information including capabilities.
        """
        return {
            "method_name": self.method_name,
            "hyperparameters": self.hyperparameters,
            "is_trained": self.is_trained,
            "outputs_expression_matrix": self.outputs_expression_matrix,
            "outputs_embedding": self.outputs_embedding,
            "outputs_graph": self.outputs_graph,
            "has_native_de": self.has_native_de,
            "requires_labels": self.requires_labels,
            "needs_raw_counts": self.needs_raw_counts,
        }

    def __repr__(self) -> str:
        status = "trained" if self.is_trained else "not trained"
        return f"{self.__class__.__name__}(method='{self.method_name}', {status})"
