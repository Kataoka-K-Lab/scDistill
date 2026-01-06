"""Symphony teacher for batch correction.

Uses the symphony R package via wrapper.
"""

import numpy as np
import pandas as pd
from typing import Optional
from pathlib import Path
import sys

from .base import BaseTeacher


class SymphonyTeacher(BaseTeacher):
    """Symphony batch correction teacher.

    Uses reference-based batch correction.
    Requires R and the symphony package.

    Note: Symphony produces normal-scale embeddings, so needs_normalization=False.

    Parameters
    ----------
    n_pcs : int, default=20
        Number of PCA components.
    theta : float, default=2.0
        Soft clustering parameter.
    rscript_path : str
        Path to Rscript executable.

    Examples
    --------
    >>> teacher = SymphonyTeacher()
    >>> Z_corrected = teacher.fit_transform(X_pca, batch_labels, adata=adata)
    """

    name = "Symphony"
    needs_normalization = False  # Symphony has normal-scale embeddings

    def __init__(
        self,
        n_pcs: int = 20,
        theta: float = 2.0,
        rscript_path: str = "/usr/local/bin/Rscript",
    ):
        super().__init__()
        self.n_pcs = n_pcs
        self.theta = theta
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
        """Apply Symphony batch correction.

        Parameters
        ----------
        X_pca : np.ndarray
            PCA embeddings (n_cells, n_pcs). Not used directly.
        batch_labels : np.ndarray
            Batch labels (n_cells,).
        obs : pd.DataFrame, optional
            Cell metadata.
        verbose : bool
            Print progress.
        adata : AnnData, optional
            Full AnnData object. Required for Symphony.
        batch_key : str
            Key in adata.obs for batch labels.

        Returns
        -------
        Z_corrected : np.ndarray
            Symphony-corrected embeddings.
        """
        if adata is None:
            raise ValueError(
                "Symphony requires the full AnnData object. "
                "Pass adata=adata to fit_transform()."
            )

        # Import wrapper from benchmarks/4_bench_others/wrappers
        wrapper_dir = Path(__file__).parent.parent.parent.parent / "benchmarks/4_bench_others"
        wrapper_path = wrapper_dir / "wrappers"
        if str(wrapper_dir) not in sys.path:
            sys.path.insert(0, str(wrapper_dir))
        if str(wrapper_path) not in sys.path:
            sys.path.insert(0, str(wrapper_path))

        from wrappers.symphony_wrapper import SymphonyWrapper

        if verbose:
            print(f"{self.name}: n_pcs={self.n_pcs}, theta={self.theta}")

        # Run Symphony via wrapper
        self._wrapper = SymphonyWrapper(
            n_pcs=self.n_pcs,
            theta=self.theta,
            rscript_path=self.rscript_path
        )
        self._wrapper.train(adata, batch_key=batch_key)
        adata_corrected = self._wrapper.correct(adata)

        # Extract embeddings
        if "X_emb" in adata_corrected.obsm:
            self.Z_corrected = adata_corrected.obsm["X_emb"]
        else:
            raise ValueError("Symphony did not produce embeddings (X_emb)")

        self._is_fitted = True

        if verbose:
            print(f"  Corrected shape: {self.Z_corrected.shape}")
            norm = np.mean(np.linalg.norm(self.Z_corrected, axis=1))
            print(f"  Mean L2 norm: {norm:.4f}")

        return self.Z_corrected

    def cleanup(self):
        """Clean up temporary files."""
        if self._wrapper is not None:
            self._wrapper.cleanup()

    def __repr__(self) -> str:
        return f"SymphonyTeacher(n_pcs={self.n_pcs}, theta={self.theta})"
