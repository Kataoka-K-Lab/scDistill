"""BBKNN wrapper for batch correction benchmarks.

BBKNN is a graph-based method that builds a batch-balanced k-NN graph.
It does not modify expression matrices.
"""

from typing import Optional
import numpy as np
from anndata import AnnData

from ..wrapper_base import BatchCorrectionWrapper


class BBKNNWrapper(BatchCorrectionWrapper):
    """Wrapper for BBKNN batch correction.

    BBKNN operates on PCA embeddings and outputs a batch-balanced k-NN graph.
    It does not produce corrected expression matrices.

    Parameters
    ----------
    neighbors_within_batch : int, default=3
        Number of neighbors within each batch.
    n_pcs : int, default=50
        Number of principal components.
    """

    def __init__(
        self,
        neighbors_within_batch: int = 3,
        n_pcs: int = 50,
        **kwargs,
    ):
        super().__init__(
            method_name="BBKNN",
            neighbors_within_batch=neighbors_within_batch,
            n_pcs=n_pcs,
            **kwargs,
        )
        self.neighbors_within_batch = neighbors_within_batch
        self.n_pcs = n_pcs
        self.pca_result = None

    def train(
        self,
        adata: AnnData,
        batch_key: str = "batch",
        labels_key: Optional[str] = None,
        condition_key: Optional[str] = None,
        **kwargs,
    ) -> None:
        """Prepare PCA for BBKNN (no actual training needed).

        Parameters
        ----------
        adata : AnnData
            Training data (log-normalized).
        batch_key : str
            Batch column name.
        labels_key : str, optional
            Not used.
        condition_key : str, optional
            Not used.
        """
        import scanpy as sc

        self.batch_key = batch_key

        # Compute PCA if not present
        if "X_pca" not in adata.obsm:
            n_comps = min(self.n_pcs, adata.shape[1] - 1)
            sc.pp.pca(adata, n_comps=n_comps)

        self.pca_result = adata.obsm["X_pca"].copy()
        self.is_trained = True

    def correct(self, adata: AnnData, **kwargs) -> AnnData:
        """Apply BBKNN correction.

        Returns AnnData with:
        - .obsp['connectivities']: Batch-balanced k-NN graph
        - .obsm['X_emb']: PCA embedding (for UMAP computation)
        """
        import bbknn
        import scanpy as sc

        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")

        adata_corrected = adata.copy()

        # Use stored PCA or compute new
        if "X_pca" not in adata_corrected.obsm:
            if self.pca_result is not None:
                adata_corrected.obsm["X_pca"] = self.pca_result
            else:
                sc.pp.pca(adata_corrected, n_comps=self.n_pcs)

        # Run BBKNN
        bbknn.bbknn(
            adata_corrected,
            batch_key=self.batch_key,
            neighbors_within_batch=self.neighbors_within_batch,
            n_pcs=self.n_pcs,
        )

        # Store PCA as embedding for evaluation
        adata_corrected.obsm["X_emb"] = adata_corrected.obsm["X_pca"]

        return adata_corrected

    @property
    def outputs_expression_matrix(self) -> bool:
        """BBKNN does not output expression matrix."""
        return False

    @property
    def outputs_embedding(self) -> bool:
        return True

    @property
    def outputs_graph(self) -> bool:
        return True

    @property
    def needs_raw_counts(self) -> bool:
        """Expects log-normalized data."""
        return False
