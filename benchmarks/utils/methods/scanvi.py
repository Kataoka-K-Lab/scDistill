"""scANVI wrapper for batch correction benchmarks.

scANVI is a semi-supervised extension of scVI that uses cell type labels.
It expects raw counts and handles normalization internally.
"""

import logging
from pathlib import Path
from typing import Optional

from anndata import AnnData

from ..wrapper_base import BatchCorrectionWrapper

logger = logging.getLogger("benchmark")


class scANVIWrapper(BatchCorrectionWrapper):
    """Wrapper for scANVI batch correction.

    scANVI is a semi-supervised extension of scVI that uses cell type labels.
    It expects raw counts and normalizes internally using ZINB model.

    Parameters
    ----------
    n_latent : int, default=10
        Latent dimension.
    n_epochs : int, default=100
        Maximum training epochs.
    early_stopping : bool, default=True
        Enable early stopping.
    unlabeled_category : str, default="Unknown"
        Category name for unlabeled cells.
    """

    def __init__(
        self,
        n_latent: int = 10,
        n_epochs: int = 100,
        early_stopping: bool = True,
        unlabeled_category: str = "Unknown",
        **kwargs,
    ):
        super().__init__(
            method_name="scANVI",
            n_latent=n_latent,
            n_epochs=n_epochs,
            early_stopping=early_stopping,
            unlabeled_category=unlabeled_category,
            **kwargs,
        )
        self.n_latent = n_latent
        self.n_epochs = n_epochs
        self.early_stopping = early_stopping
        self.unlabeled_category = unlabeled_category

    def train(
        self,
        adata: AnnData,
        batch_key: str = "batch",
        labels_key: Optional[str] = "celltype",
        condition_key: Optional[str] = None,
        **kwargs,
    ) -> None:
        """Train scANVI model.

        Parameters
        ----------
        adata : AnnData
            Training data with RAW COUNTS (not pre-normalized).
        batch_key : str
            Batch column name.
        labels_key : str
            Cell type labels column (required).
        condition_key : str, optional
            Not used in current implementation.
        """
        import scvi

        if labels_key is None:
            raise ValueError("scANVI requires labels_key for cell type labels")

        # Enable progress bar and INFO level logging
        scvi.settings.progress_bar_style = "tqdm"
        scvi.settings.verbosity = 20  # logging.INFO

        scvi.model.SCANVI.setup_anndata(
            adata,
            batch_key=batch_key,
            labels_key=labels_key,
            unlabeled_category=self.unlabeled_category,
        )

        self.model = scvi.model.SCANVI(
            adata,
            n_latent=self.n_latent,
            **kwargs,
        )

        logger.info(f"  Training scANVI (n_latent={self.n_latent}, epochs={self.n_epochs})...")
        self.model.train(
            max_epochs=self.n_epochs,
            early_stopping=self.early_stopping,
        )
        self.is_trained = True

    def correct(self, adata: AnnData, **kwargs) -> AnnData:
        """Get batch-corrected data.

        Returns AnnData with:
        - .X: Normalized expression (CPM scale, linear)
        - .obsm['X_emb']: Latent embedding
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")

        # get_normalized_expression returns ratio (sum to 1), scale to 1e4
        TARGET_SUM = 1e4
        corrected_expression = self.model.get_normalized_expression(
            adata, return_numpy=True
        )
        corrected_expression = corrected_expression * TARGET_SUM

        latent = self.model.get_latent_representation(adata)

        adata_corrected = AnnData(
            X=corrected_expression,
            obs=adata.obs.copy(),
            var=adata.var.copy(),
        )
        adata_corrected.obsm["X_emb"] = latent

        return adata_corrected

    def save(self, path: Path) -> None:
        """Save scANVI model."""
        if not self.is_trained:
            raise ValueError("Model not trained. Cannot save.")
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save(str(path / "scanvi_model"), overwrite=True)

    @classmethod
    def load(cls, path: Path, adata: AnnData = None, **kwargs) -> "scANVIWrapper":
        """Load saved scANVI model.

        Parameters
        ----------
        path : Path
            Model directory.
        adata : AnnData
            AnnData for setup_anndata (required for scANVI).
        """
        import scvi

        path = Path(path)

        if adata is not None:
            scvi.model.SCANVI.setup_anndata(
                adata,
                batch_key=kwargs.get("batch_key", "batch"),
                labels_key=kwargs.get("labels_key", "celltype"),
                unlabeled_category=kwargs.get("unlabeled_category", "Unknown"),
            )

        model = scvi.model.SCANVI.load(str(path / "scanvi_model"), adata=adata)

        instance = cls(**kwargs)
        instance.model = model
        instance.is_trained = True
        return instance

    def get_umap(self, adata: AnnData, n_neighbors: int = 15) -> dict:
        """Compute UMAP coordinates from latent embedding.

        Parameters
        ----------
        adata : AnnData
            Corrected data with embedding in obsm['X_emb'].
        n_neighbors : int, default=15
            Number of neighbors for UMAP.

        Returns
        -------
        dict
            Dictionary with 'latent' UMAP coordinates.
        """
        import scanpy as sc

        adata_copy = adata.copy()
        if "X_emb" not in adata_copy.obsm:
            raise ValueError("Embedding not found. Run correct() first.")

        sc.pp.neighbors(adata_copy, use_rep="X_emb", n_neighbors=n_neighbors)
        sc.tl.umap(adata_copy)

        return {"latent": adata_copy.obsm["X_umap"]}

    @property
    def outputs_embedding(self) -> bool:
        return True

    @property
    def requires_labels(self) -> bool:
        return True

    @property
    def needs_raw_counts(self) -> bool:
        return True

    @property
    def has_native_de(self) -> bool:
        return True

    @property
    def de_method(self) -> str:
        """DE method type: 'scvi_native' uses model.differential_expression()"""
        return "scvi_native"
