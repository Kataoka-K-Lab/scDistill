"""Seurat-Harmony wrapper for batch correction benchmarks.

Uses Seurat's integration with the Harmony algorithm for batch correction.
Runs via R subprocess.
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


class SeuratHarmonyWrapper(BatchCorrectionWrapper):
    """Wrapper for Seurat + Harmony batch correction.

    Uses Seurat's integration with Harmony for batch correction.
    Operates in embedding space (PCA -> Harmony).

    Parameters
    ----------
    n_pcs : int, default=30
        Number of principal components.
    theta : float, default=2.0
        Harmony diversity penalty parameter.
    max_iter_harmony : int, default=10
        Maximum Harmony iterations.
    rscript_path : str
        Path to Rscript executable.
    """

    def __init__(
        self,
        n_pcs: int = 30,
        theta: float = 2.0,
        max_iter_harmony: int = 10,
        rscript_path: str = "/usr/local/bin/Rscript",
        **kwargs,
    ):
        super().__init__(
            method_name="Seurat-Harmony",
            n_pcs=n_pcs,
            theta=theta,
            max_iter_harmony=max_iter_harmony,
            **kwargs,
        )
        self.n_pcs = n_pcs
        self.theta = theta
        self.max_iter_harmony = max_iter_harmony
        self.runner = RScriptRunner(rscript_path=rscript_path)

    def train(
        self,
        adata: AnnData,
        batch_key: str = "batch",
        labels_key: Optional[str] = None,
        condition_key: Optional[str] = None,
        **kwargs,
    ) -> None:
        """Run Seurat + Harmony.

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
        self.runner.create_temp_dir(prefix="seurat_harmony_")

        # Save data
        data_paths = self.runner.save_anndata_for_r(
            adata,
            self.runner.temp_dir,
            prefix="input",
        )

        # Generate R script
        r_script = self._generate_harmony_script(
            expr_path=data_paths["expression"],
            obs_path=data_paths["obs"],
            var_path=data_paths["var"],
            batch_key=batch_key,
            output_dir=self.runner.temp_dir,
        )

        script_path = self.runner.temp_dir / "run_harmony.R"
        script_path.write_text(r_script)

        # Run script with real-time logging
        logger.info("  Running Seurat + Harmony...")
        self.runner.run_r_script(script_path, timeout=600)

        self.is_trained = True

    def correct(self, adata: AnnData, **kwargs) -> AnnData:
        """Get batch-corrected data.

        Returns AnnData with:
        - .X: Original expression (Harmony corrects embeddings only)
        - .obsm['X_emb']: Harmony-corrected embedding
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

    def _generate_harmony_script(
        self,
        expr_path: Path,
        obs_path: Path,
        var_path: Path,
        batch_key: str,
        output_dir: Path,
    ) -> str:
        """Generate R script for Harmony."""
        header = generate_r_header(["Seurat", "harmony"])
        data_loading = generate_data_loading_code(expr_path, obs_path, var_path)

        harmony_code = f'''
# Create Seurat object
cat("Creating Seurat object...\\n")
seurat_obj <- CreateSeuratObject(
  counts = expr_mat_t,
  meta.data = obs_df
)

# Set normalized data (assuming input is log-normalized)
seurat_obj <- SetAssayData(seurat_obj, layer = "data", new.data = expr_mat_t)

# Run PCA
cat("Running PCA...\\n")
seurat_obj <- FindVariableFeatures(seurat_obj, selection.method = "vst", nfeatures = 2000)
seurat_obj <- ScaleData(seurat_obj)
seurat_obj <- RunPCA(seurat_obj, npcs = {self.n_pcs}, verbose = FALSE)

# Run Harmony
cat("Running Harmony...\\n")
seurat_obj <- RunHarmony(
  seurat_obj,
  group.by.vars = "{batch_key}",
  theta = {self.theta},
  max.iter.harmony = {self.max_iter_harmony},
  verbose = FALSE
)

# Extract corrected data
cat("Extracting corrected data...\\n")

# Get Harmony embeddings
harmony_embeddings <- Embeddings(seurat_obj, reduction = "harmony")
embedding_mat <- harmony_embeddings

# Use original normalized data for expression
corrected_mat <- GetAssayData(seurat_obj, layer = "data")
'''

        data_saving = generate_data_saving_code(
            output_dir,
            prefix="corrected",
            save_embedding=True,
        )

        return header + data_loading + harmony_code + data_saving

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
