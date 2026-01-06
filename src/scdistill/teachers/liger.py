"""LIGER teacher for batch correction.

Uses the rliger R package via wrapper.
"""

import numpy as np
import pandas as pd
from typing import Optional
from pathlib import Path
import sys

from .base import BaseTeacher


class LIGERTeacher(BaseTeacher):
    """LIGER (Linked Inference of Genomic Experimental Relationships) teacher.

    Uses integrative non-negative matrix factorization for batch correction.
    Requires R and the rliger package.

    Note: LIGER produces very small-scale embeddings, so needs_normalization=True.

    Parameters
    ----------
    k : int, default=20
        Number of factors for NMF.
    lambda_param : float, default=5.0
        Regularization parameter.
    rscript_path : str
        Path to Rscript executable.

    Examples
    --------
    >>> teacher = LIGERTeacher()
    >>> Z_corrected = teacher.fit_transform(X_pca, batch_labels, adata=adata)
    """

    name = "LIGER"
    needs_normalization = True  # LIGER has very small-scale embeddings

    def __init__(
        self,
        k: int = 20,
        lambda_param: float = 5.0,
        rscript_path: str = "/usr/local/bin/Rscript",
    ):
        super().__init__()
        self.k = k
        self.lambda_param = lambda_param
        self.rscript_path = rscript_path
        self._wrapper = None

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
        """Apply LIGER batch correction.

        Parameters
        ----------
        X_pca : np.ndarray
            PCA embeddings (n_cells, n_pcs). Not used directly - LIGER
            works on gene expression.
        batch_labels : np.ndarray
            Batch labels (n_cells,).
        obs : pd.DataFrame, optional
            Cell metadata.
        verbose : bool
            Print progress.
        adata : AnnData, optional
            Full AnnData object. Required for LIGER.
        batch_key : str
            Key in adata.obs for batch labels.

        Returns
        -------
        Z_corrected : np.ndarray
            LIGER-corrected embeddings.
        """
        if adata is None:
            raise ValueError(
                "LIGER requires the full AnnData object. "
                "Pass adata=adata to fit_transform()."
            )

        # Import wrapper from benchmarks/4_bench_others/wrappers
        wrapper_dir = Path(__file__).parent.parent.parent.parent / "benchmarks/4_bench_others"
        wrapper_path = wrapper_dir / "wrappers"
        if str(wrapper_dir) not in sys.path:
            sys.path.insert(0, str(wrapper_dir))
        if str(wrapper_path) not in sys.path:
            sys.path.insert(0, str(wrapper_path))

        from wrappers.liger_wrapper import LIGERWrapper

        if verbose:
            print(f"{self.name}: k={self.k}, lambda={self.lambda_param}")

        # Run LIGER via wrapper
        self._wrapper = LIGERWrapper(
            k=self.k,
            lambda_param=self.lambda_param,
            rscript_path=self.rscript_path
        )
        self._wrapper.train(adata, batch_key=batch_key)
        adata_corrected = self._wrapper.correct(adata)

        # Extract embeddings
        if "X_emb" in adata_corrected.obsm:
            self.Z_corrected = adata_corrected.obsm["X_emb"]
        else:
            raise ValueError("LIGER did not produce embeddings (X_emb)")

        self._is_fitted = True

        if verbose:
            print(f"  Corrected shape: {self.Z_corrected.shape}")
            norm = np.mean(np.linalg.norm(self.Z_corrected, axis=1))
            print(f"  Mean L2 norm: {norm:.4f} (very small scale - normalization needed)")

        return self.Z_corrected

    def cleanup(self):
        """Clean up temporary files."""
        if self._wrapper is not None:
            self._wrapper.cleanup()

    def __repr__(self) -> str:
        return f"LIGERTeacher(k={self.k}, lambda={self.lambda_param})"
