"""scVI wrapper for batch correction benchmarks.

scVI uses a ZINB-based VAE for batch correction.
It expects raw counts and handles normalization internally.
"""

import logging
from pathlib import Path
from typing import Optional

from anndata import AnnData

from ..wrapper_base import BatchCorrectionWrapper

logger = logging.getLogger("benchmark")


class scVIWrapper(BatchCorrectionWrapper):
    """Wrapper for scVI batch correction.

    scVI expects raw counts and normalizes internally using ZINB model.

    Parameters
    ----------
    n_latent : int, default=10
        Latent dimension.
    n_epochs : int, default=100
        Maximum training epochs.
    early_stopping : bool, default=True
        Enable early stopping.
    """

    def __init__(
        self,
        n_latent: int = 10,
        n_epochs: int = 100,
        early_stopping: bool = True,
        **kwargs,
    ):
        super().__init__(
            method_name="scVI",
            n_latent=n_latent,
            n_epochs=n_epochs,
            early_stopping=early_stopping,
            **kwargs,
        )
        self.n_latent = n_latent
        self.n_epochs = n_epochs
        self.early_stopping = early_stopping
        self._adata_setup = None

    def train(
        self,
        adata: AnnData,
        batch_key: str = "batch",
        labels_key: Optional[str] = None,
        condition_key: Optional[str] = None,
        **kwargs,
    ) -> None:
        """Train scVI model.

        Parameters
        ----------
        adata : AnnData
            Training data with RAW COUNTS (not pre-normalized).
        batch_key : str
            Batch column name.
        labels_key : str, optional
            Not used (scVI is unsupervised).
        condition_key : str, optional
            Not used in current implementation.
        """
        import scvi

        # Enable progress bar and INFO level logging
        scvi.settings.progress_bar_style = "tqdm"
        scvi.settings.verbosity = 20  # logging.INFO

        scvi.model.SCVI.setup_anndata(adata, batch_key=batch_key)
        self._adata_setup = adata  # Keep reference for loading

        self.model = scvi.model.SCVI(
            adata,
            n_latent=self.n_latent,
            **kwargs,
        )

        logger.info(f"  Training scVI (n_latent={self.n_latent}, epochs={self.n_epochs})...")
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
        """Save scVI model."""
        if not self.is_trained:
            raise ValueError("Model not trained. Cannot save.")
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save(str(path / "scvi_model"), overwrite=True)

    @classmethod
    def load(cls, path: Path, adata: AnnData = None, **kwargs) -> "scVIWrapper":
        """Load saved scVI model.

        Parameters
        ----------
        path : Path
            Model directory.
        adata : AnnData
            AnnData for setup_anndata (required for scVI).
        """
        import scvi

        path = Path(path)

        if adata is not None:
            # Need to setup anndata before loading
            scvi.model.SCVI.setup_anndata(
                adata,
                batch_key=kwargs.get("batch_key", "batch"),
            )

        model = scvi.model.SCVI.load(str(path / "scvi_model"), adata=adata)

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
    def needs_raw_counts(self) -> bool:
        return True

    @property
    def has_native_de(self) -> bool:
        return True

    @property
    def de_method(self) -> str:
        """DE method type: 'scvi_native' uses model.differential_expression()"""
        return "scvi_native"
