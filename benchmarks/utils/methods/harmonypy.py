"""Harmonypy wrapper for batch correction benchmarks.

Uses the harmonypy library (Python native implementation) for batch correction.
Operates in embedding space (PCA → Harmony).
"""

from typing import Optional
import numpy as np
from anndata import AnnData

from ..wrapper_base import BatchCorrectionWrapper


class HarmonypyWrapper(BatchCorrectionWrapper):
    """Wrapper for harmonypy batch correction.

    Harmonypy operates on PCA embeddings and outputs corrected embeddings.
    It does not produce corrected expression matrices.

    Parameters
    ----------
    n_pcs : int, default=50
        Number of principal components.
    theta : float, default=2.0
        Diversity penalty parameter.
    max_iter_harmony : int, default=10
        Maximum number of Harmony iterations.
    """

    def __init__(
        self,
        n_pcs: int = 50,
        theta: float = 2.0,
        max_iter_harmony: int = 10,
        **kwargs,
    ):
        super().__init__(
            method_name="Harmonypy",
            n_pcs=n_pcs,
            theta=theta,
            max_iter_harmony=max_iter_harmony,
            **kwargs,
        )
        self.n_pcs = n_pcs
        self.theta = theta
        self.max_iter_harmony = max_iter_harmony
        self.harmony_result = None

    def train(
        self,
        adata: AnnData,
        batch_key: str = "batch",
        labels_key: Optional[str] = None,
        condition_key: Optional[str] = None,
        **kwargs,
    ) -> None:
        """Train Harmony model.

        Parameters
        ----------
        adata : AnnData
            Training data (log-normalized).
        batch_key : str
            Batch column name.
        labels_key : str, optional
            Not used (Harmony is unsupervised).
        condition_key : str, optional
            Not used in current implementation.
        """
        import scanpy as sc
        import harmonypy

        self.adata_train = adata.copy()
        self.batch_key = batch_key

        # Compute PCA if not present
        if "X_pca" not in self.adata_train.obsm:
            n_comps = min(self.n_pcs, adata.n_vars - 1, adata.n_obs - 1)
            sc.pp.pca(self.adata_train, n_comps=n_comps)

        # Run Harmony
        pca_result = self.adata_train.obsm["X_pca"]
        self.harmony_result = harmonypy.run_harmony(
            pca_result,
            self.adata_train.obs,
            batch_key,
            theta=self.theta,
            max_iter_harmony=self.max_iter_harmony,
        )

        self.is_trained = True

    def correct(self, adata: AnnData, **kwargs) -> AnnData:
        """Apply Harmony correction.

        Returns AnnData with:
        - .obsm['X_emb']: Harmony-corrected embedding
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")

        adata_corrected = adata.copy()
        adata_corrected.obsm["X_emb"] = self.harmony_result.Z_corr.T

        return adata_corrected

    @property
    def outputs_expression_matrix(self) -> bool:
        """Harmony does not output expression matrix."""
        return False

    @property
    def outputs_embedding(self) -> bool:
        return True

    @property
    def needs_raw_counts(self) -> bool:
        """Expects log-normalized data."""
        return False
