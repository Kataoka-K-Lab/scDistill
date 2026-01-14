"""Raw baseline wrapper for batch correction benchmarks.

This wrapper performs NO batch correction, serving as a baseline.
It uses pseudobulk DE directly on the raw/normalized expression data.
"""

from pathlib import Path
from typing import Optional
import numpy as np
import scanpy as sc
from anndata import AnnData

from ..wrapper_base import BatchCorrectionWrapper


class RawWrapper(BatchCorrectionWrapper):
    """Raw baseline wrapper (no batch correction).

    This serves as a baseline showing performance without any batch correction.
    Uses pseudobulk DE for differential expression analysis.

    Parameters
    ----------
    n_pcs : int, default=50
        Number of principal components for embedding.
    """

    def __init__(self, n_pcs: int = 50, **kwargs):
        super().__init__(method_name="Raw", n_pcs=n_pcs, **kwargs)
        self.n_pcs = n_pcs
        self.adata_train = None
        self.batch_key = None
        self.condition_key = None

    def train(
        self,
        adata: AnnData,
        batch_key: str = "batch",
        labels_key: Optional[str] = None,
        condition_key: Optional[str] = None,
        **kwargs,
    ) -> None:
        """'Train' the raw baseline (just stores data).

        Parameters
        ----------
        adata : AnnData
            Input data.
        batch_key : str
            Batch column name.
        labels_key : str, optional
            Not used.
        condition_key : str, optional
            Condition column name (for DE analysis).
        """
        self.adata_train = adata.copy()
        self.batch_key = batch_key
        self.condition_key = condition_key

        # Compute PCA for embedding/evaluation
        if "X_pca" not in self.adata_train.obsm:
            n_comps = min(self.n_pcs, adata.n_vars - 1, adata.n_obs - 1)
            sc.pp.pca(self.adata_train, n_comps=n_comps)

        self.is_trained = True

    def correct(self, adata: AnnData, **kwargs) -> AnnData:
        """Return data unchanged (no batch correction).

        Returns AnnData with:
        - .X: Original expression (unchanged)
        - .obsm['X_emb']: PCA embedding (for evaluation)
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")

        adata_corrected = adata.copy()

        # Use PCA as embedding for scib-metrics evaluation
        if "X_pca" in self.adata_train.obsm:
            adata_corrected.obsm["X_emb"] = self.adata_train.obsm["X_pca"]
        else:
            # Compute PCA if not available
            n_comps = min(self.n_pcs, adata.n_vars - 1, adata.n_obs - 1)
            sc.pp.pca(adata_corrected, n_comps=n_comps)
            adata_corrected.obsm["X_emb"] = adata_corrected.obsm["X_pca"]

        return adata_corrected

    def save(self, path: Path) -> None:
        """Save the 'model' (just PCA coordinates)."""
        import json

        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        # Save config
        config = {
            "method_name": self.method_name,
            "n_pcs": self.n_pcs,
            "batch_key": self.batch_key,
            "condition_key": self.condition_key,
        }
        with open(path / "config.json", "w") as f:
            json.dump(config, f, indent=2)

        # Save PCA
        if self.adata_train is not None and "X_pca" in self.adata_train.obsm:
            np.save(path / "X_pca.npy", self.adata_train.obsm["X_pca"])

    @classmethod
    def load(cls, path: Path, adata: AnnData = None, **kwargs) -> "RawWrapper":
        """Load a saved model."""
        import json

        path = Path(path)

        with open(path / "config.json") as f:
            config = json.load(f)

        wrapper = cls(n_pcs=config.get("n_pcs", 50))
        wrapper.batch_key = config.get("batch_key")
        wrapper.condition_key = config.get("condition_key")

        # Load PCA if available
        pca_path = path / "X_pca.npy"
        if pca_path.exists() and adata is not None:
            wrapper.adata_train = adata.copy()
            wrapper.adata_train.obsm["X_pca"] = np.load(pca_path)

        wrapper.is_trained = True
        return wrapper

    @property
    def outputs_expression_matrix(self) -> bool:
        """Raw returns original expression (for DE analysis)."""
        return True

    @property
    def outputs_embedding(self) -> bool:
        """Outputs PCA embedding for evaluation."""
        return True

    @property
    def has_native_de(self) -> bool:
        """Supports pseudobulk DE on raw expression."""
        return True

    @property
    def de_method(self) -> str:
        """Use pseudobulk DE method."""
        return "pseudobulk"

    @property
    def needs_raw_counts(self) -> bool:
        """Uses raw counts for pseudobulk DE."""
        return True
