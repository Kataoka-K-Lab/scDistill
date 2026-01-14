"""Symphony wrapper for batch correction benchmarks.

Uses the Symphony R package for reference-based batch correction
using Harmony-based reference mapping.
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
from anndata import AnnData

from ..wrapper_base import BatchCorrectionWrapper
from .r_utils import (
    RScriptRunner,
    generate_r_header,
    generate_data_loading_code,
    generate_data_saving_code,
)

logger = logging.getLogger("benchmark")


class SymphonyWrapper(BatchCorrectionWrapper):
    """Wrapper for Symphony batch correction.

    Symphony uses Harmony-based reference mapping for batch correction.
    This implementation uses all data to build a reference.

    Parameters
    ----------
    n_pcs : int, default=20
        Number of PCA dimensions.
    theta : float, default=2.0
        Harmony theta parameter.
    rscript_path : str
        Path to Rscript executable.
    """

    def __init__(
        self,
        n_pcs: int = 20,
        theta: float = 2.0,
        rscript_path: str = "/usr/local/bin/Rscript",
        **kwargs,
    ):
        super().__init__(
            method_name="Symphony",
            n_pcs=n_pcs,
            theta=theta,
            **kwargs,
        )
        self.n_pcs = n_pcs
        self.theta = theta
        self.runner = RScriptRunner(rscript_path=rscript_path)

    def train(
        self,
        adata: AnnData,
        batch_key: str = "batch",
        labels_key: Optional[str] = None,
        condition_key: Optional[str] = None,
        **kwargs,
    ) -> None:
        """Run Symphony.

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
        # Create temp directory
        self.runner.create_temp_dir(prefix="symphony_")

        # Save data
        data_paths = self.runner.save_anndata_for_r(
            adata,
            self.runner.temp_dir,
            prefix="input",
        )

        # Generate R script
        r_script = self._generate_symphony_script(
            expr_path=data_paths["expression"],
            obs_path=data_paths["obs"],
            var_path=data_paths["var"],
            batch_key=batch_key,
            output_dir=self.runner.temp_dir,
        )

        script_path = self.runner.temp_dir / "run_symphony.R"
        script_path.write_text(r_script)

        # Run script with real-time logging
        logger.info("  Running Symphony...")
        self.runner.run_r_script(script_path, timeout=600)

        self.is_trained = True

    def correct(self, adata: AnnData, **kwargs) -> AnnData:
        """Get batch-corrected data.

        Returns AnnData with:
        - .X: Original expression (Symphony corrects embeddings only)
        - .obsm['X_emb']: Symphony-corrected embedding
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")

        # Load corrected data
        adata_corrected = self.runner.load_anndata_from_r(
            self.runner.temp_dir,
            prefix="corrected",
            original_adata=adata,
        )

        return adata_corrected

    def cleanup(self):
        """Clean up temporary files."""
        self.runner.cleanup()

    def __del__(self):
        try:
            self.cleanup()
        except Exception:
            pass

    def _generate_symphony_script(
        self,
        expr_path: Path,
        obs_path: Path,
        var_path: Path,
        batch_key: str,
        output_dir: Path,
    ) -> str:
        """Generate R script for Symphony."""
        header = generate_r_header(["symphony", "harmony", "Seurat"])
        data_loading = generate_data_loading_code(expr_path, obs_path, var_path)

        symphony_code = f'''
# Build Symphony reference
cat("Building Symphony reference...\\n")

library(Matrix)

# Convert to sparse matrix
expr_mat_sparse <- as(expr_mat_t, "dgCMatrix")

# Get batch info
batch_labels <- obs_df[["{batch_key}"]]
unique_batches <- unique(batch_labels)

# Set vars parameter based on batch count
vars_param <- if (length(unique_batches) > 1) "{batch_key}" else NULL

# Adjust parameters for small datasets
n_genes <- nrow(expr_mat_sparse)
n_cells <- ncol(expr_mat_sparse)
d_param <- min({self.n_pcs}, n_genes - 1, n_cells - 1)

reference <- symphony::buildReference(
  exp_ref = expr_mat_sparse,
  metadata_ref = obs_df,
  vars = vars_param,
  verbose = TRUE,
  do_umap = FALSE,
  do_normalize = FALSE,
  vargenes_method = "vst",
  topn = min(2000, n_genes),
  d = d_param,
  K = max(1, min(10, n_cells %/% 10)),
  theta = {self.theta}
)

# Get embeddings
embedding_mat <- t(reference$Z_corr)
rownames(embedding_mat) <- rownames(obs_df)

# Use original expression
corrected_mat <- expr_mat_t

cat("Symphony completed successfully\\n")
'''

        data_saving = generate_data_saving_code(
            output_dir,
            prefix="corrected",
            save_embedding=True,
        )

        return header + data_loading + symphony_code + data_saving

    @property
    def outputs_expression_matrix(self) -> bool:
        return True

    @property
    def outputs_embedding(self) -> bool:
        return True

    @property
    def requires_labels(self) -> bool:
        return False

    @property
    def needs_raw_counts(self) -> bool:
        return False
