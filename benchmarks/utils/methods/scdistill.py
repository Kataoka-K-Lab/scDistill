"""scDistill wrapper for batch correction benchmarks.

scDistill uses knowledge distillation from Harmony to learn a batch-free
representation. It expects raw counts and normalizes internally to log2(CPM + 1).
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
from anndata import AnnData

from ..wrapper_base import BatchCorrectionWrapper

logger = logging.getLogger("benchmark")


class scDistillWrapper(BatchCorrectionWrapper):
    """Wrapper for scDistill batch correction.

    scDistill expects raw counts and normalizes internally to log2(CPM + 1).

    Parameters
    ----------
    n_hidden : int, default=128
        Hidden layer size.
    n_layers : int, default=2
        Number of hidden layers.
    n_latent : int, default=50
        Latent dimension.
    n_epochs : int, default=100
        Training epochs per phase.
    teacher_method : str, default="harmony"
        Teacher method for batch correction.
    pca_method : str, default="standard"
        PCA method: 'standard' or 'pearson_residuals'.
    """

    def __init__(
        self,
        n_hidden: int = 128,
        n_layers: int = 2,
        n_latent: int = 50,
        n_epochs: int = 100,
        teacher_method: str = "harmony",
        pca_method: str = "standard",
        **kwargs,
    ):
        super().__init__(
            method_name="scDistill",
            n_hidden=n_hidden,
            n_layers=n_layers,
            n_latent=n_latent,
            n_epochs=n_epochs,
            **kwargs,
        )
        self.n_hidden = n_hidden
        self.n_layers = n_layers
        self.n_latent = n_latent
        self.n_epochs = n_epochs
        self.teacher_method = teacher_method
        self.pca_method = pca_method

    def train(
        self,
        adata: AnnData,
        batch_key: str = "batch",
        labels_key: Optional[str] = None,
        condition_key: Optional[str] = None,
        **kwargs,
    ) -> None:
        """Train scDistill model.

        Parameters
        ----------
        adata : AnnData
            Training data with RAW COUNTS (not pre-normalized).
        batch_key : str
            Batch column name.
        labels_key : str, optional
            Not used (scDistill is unsupervised).
        condition_key : str, optional
            Not used in current implementation.
        """
        from scdistill import Distiller

        self.model = Distiller(
            adata,
            batch_key=batch_key,
            n_hidden=self.n_hidden,
            n_layers=self.n_layers,
            n_latent=self.n_latent,
            pca_method=self.pca_method,
        )

        logger.info(f"  Training scDistill (n_latent={self.n_latent}, pca={self.pca_method}, epochs={self.n_epochs}x2)...")
        self.model.train(
            n_epochs_encoder=self.n_epochs,
            n_epochs_decoder=self.n_epochs,
            **kwargs,
        )
        self.is_trained = True

    def correct(self, adata: AnnData, **kwargs) -> AnnData:
        """Get batch-corrected data.

        Returns AnnData with:
        - .X: log2(CPM + 1) corrected expression
        - .obsm['X_emb']: Student latent embedding
        - .obsm['X_emb_teacher']: Teacher latent embedding (Z*)
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")

        # Get corrected expression (log2(CPM + 1) scale)
        X_corrected = self.model.get_corrected_expression()
        embedding_student = self.model.get_latent_representation()
        embedding_teacher = self.model.get_teacher_representation()

        adata_corrected = adata.copy()
        adata_corrected.X = X_corrected
        adata_corrected.obsm["X_emb"] = embedding_student
        adata_corrected.obsm["X_emb_teacher"] = embedding_teacher

        return adata_corrected

    def get_umap(self, adata: AnnData, n_neighbors: int = 15) -> dict:
        """Compute UMAP coordinates for both teacher and student embeddings.

        Parameters
        ----------
        adata : AnnData
            Corrected data with embeddings.
        n_neighbors : int, default=15
            Number of neighbors for UMAP.

        Returns
        -------
        dict
            Dictionary with 'student_[method]' and 'teacher_[method]' UMAP coordinates.
        """
        import scanpy as sc

        result = {}
        method = self.teacher_method

        # Student UMAP
        adata_student = adata.copy()
        if "X_emb" in adata_student.obsm:
            sc.pp.neighbors(adata_student, use_rep="X_emb", n_neighbors=n_neighbors)
            sc.tl.umap(adata_student)
            result[f"student_{method}"] = adata_student.obsm["X_umap"]

        # Teacher UMAP
        adata_teacher = adata.copy()
        if "X_emb_teacher" in adata_teacher.obsm:
            adata_teacher.obsm["X_emb"] = adata_teacher.obsm["X_emb_teacher"]
            sc.pp.neighbors(adata_teacher, use_rep="X_emb", n_neighbors=n_neighbors)
            sc.tl.umap(adata_teacher)
            result[f"teacher_{method}"] = adata_teacher.obsm["X_umap"]

        return result

    def save(self, path: Path) -> None:
        """Save scDistill model."""
        if not self.is_trained:
            raise ValueError("Model not trained. Cannot save.")
        self.model.save(str(path), overwrite=True)

    @classmethod
    def load(cls, path: Path, adata: AnnData = None, **kwargs) -> "scDistillWrapper":
        """Load saved scDistill model."""
        from scdistill import Distiller

        instance = cls(**kwargs)
        instance.model = Distiller.load(str(path), adata=adata)
        instance.is_trained = True
        return instance

    @property
    def outputs_embedding(self) -> bool:
        return True

    @property
    def has_native_de(self) -> bool:
        return True

    @property
    def de_method(self) -> str:
        """DE method type: 'scdistill_pseudobulk' uses Distiller.differential_expression."""
        return "scdistill_pseudobulk"

    @property
    def needs_raw_counts(self) -> bool:
        return True
