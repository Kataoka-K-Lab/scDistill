"""scGen wrapper for batch correction benchmarks.

scGen is a VAE-based method that uses cell type labels for batch correction.
Uses scgen 2.x API (scvi-tools based).
"""

from pathlib import Path
from typing import Optional

import numpy as np
from anndata import AnnData

from ..wrapper_base import BatchCorrectionWrapper


class scGenWrapper(BatchCorrectionWrapper):
    """Wrapper for scGen batch correction.

    scGen uses a VAE architecture with cell type labels for batch correction.
    Uses scgen 2.x API (scvi-tools based).

    Parameters
    ----------
    n_latent : int, default=10
        Latent dimension.
    n_epochs : int, default=100
        Number of training epochs.
    """

    def __init__(
        self,
        n_latent: int = 10,
        n_epochs: int = 100,
        **kwargs,
    ):
        super().__init__(
            method_name="scGen",
            n_latent=n_latent,
            n_epochs=n_epochs,
            **kwargs,
        )
        self.n_latent = n_latent
        self.n_epochs = n_epochs
        self.batch_key: Optional[str] = None
        self.labels_key: Optional[str] = None

    def train(
        self,
        adata: AnnData,
        batch_key: str = "batch",
        labels_key: Optional[str] = "celltype",
        condition_key: Optional[str] = None,
        **kwargs,
    ) -> None:
        """Train scGen model.

        Parameters
        ----------
        adata : AnnData
            Training data.
        batch_key : str
            Batch column name.
        labels_key : str
            Cell type labels column name (REQUIRED for scGen).
        condition_key : str, optional
            Not used.
        """
        import scgen

        if labels_key is None:
            raise ValueError("scGen requires labels_key (cell type labels)")

        self.batch_key = batch_key
        self.labels_key = labels_key

        # Setup anndata for scgen
        scgen.SCGEN.setup_anndata(adata, batch_key=batch_key, labels_key=labels_key)

        # Create model
        self.model = scgen.SCGEN(adata, n_latent=self.n_latent)

        # Train
        self.model.train(
            max_epochs=self.n_epochs,
            batch_size=32,
            early_stopping=True,
            early_stopping_patience=25,
        )

        self.is_trained = True

    def correct(self, adata: AnnData, **kwargs) -> AnnData:
        """Apply scGen batch correction.

        Returns AnnData with:
        - .X: Batch-corrected expression
        - .obsm['X_emb']: Latent embedding (corrected_latent)
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")

        # Batch removal
        corrected_adata = self.model.batch_removal()

        # Get latent representation
        if "corrected_latent" in corrected_adata.obsm:
            corrected_adata.obsm["X_emb"] = corrected_adata.obsm["corrected_latent"]
        elif "latent" in corrected_adata.obsm:
            corrected_adata.obsm["X_emb"] = corrected_adata.obsm["latent"]

        return corrected_adata

    def save(self, path: Path) -> None:
        """Save scGen model to disk."""
        import json

        if not self.is_trained:
            raise ValueError("Model not trained. Cannot save.")

        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        # Save model using scgen's save method
        model_path = path / "scgen_model"
        self.model.save(str(model_path), overwrite=True)

        # Save metadata
        metadata = {
            "n_latent": self.n_latent,
            "n_epochs": self.n_epochs,
            "batch_key": self.batch_key,
            "labels_key": self.labels_key,
        }
        with open(path / "metadata.json", "w") as f:
            json.dump(metadata, f)

    @classmethod
    def load(cls, path: Path, adata: AnnData = None, **kwargs) -> "scGenWrapper":
        """Load scGen model from disk."""
        import json
        import scgen

        path = Path(path)

        # Load metadata
        with open(path / "metadata.json", "r") as f:
            metadata = json.load(f)

        # Create instance
        instance = cls(
            n_latent=metadata["n_latent"],
            n_epochs=metadata["n_epochs"],
            **kwargs,
        )
        instance.batch_key = metadata["batch_key"]
        instance.labels_key = metadata["labels_key"]

        # Load model
        model_path = path / "scgen_model"
        instance.model = scgen.SCGEN.load(str(model_path), adata=adata)

        instance.is_trained = True
        return instance

    @property
    def outputs_expression_matrix(self) -> bool:
        return True

    @property
    def outputs_embedding(self) -> bool:
        return True

    @property
    def requires_labels(self) -> bool:
        """scGen requires cell type labels."""
        return True

    @property
    def needs_raw_counts(self) -> bool:
        """scGen works with normalized data."""
        return False

    @property
    def has_native_de(self) -> bool:
        return True

    @property
    def de_method(self) -> str:
        """DE method type: 'pseudobulk' uses log1p-transformed corrected expression + Wilcoxon."""
        return "pseudobulk"
