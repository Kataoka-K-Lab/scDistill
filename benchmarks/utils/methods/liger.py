"""LIGER wrapper for batch correction benchmarks.

Uses the rliger R package for integrative non-negative matrix factorization
based batch correction.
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


class LIGERWrapper(BatchCorrectionWrapper):
    """Wrapper for LIGER batch correction.

    LIGER uses integrative non-negative matrix factorization (iNMF)
    for batch correction.

    Parameters
    ----------
    k : int, default=20
        Number of factors.
    lambda_param : float, default=5.0
        Penalty parameter.
    resolution : float, default=1.0
        Clustering resolution.
    rscript_path : str
        Path to Rscript executable.
    """

    def __init__(
        self,
        k: int = 20,
        lambda_param: float = 5.0,
        resolution: float = 1.0,
        rscript_path: str = "/usr/local/bin/Rscript",
        **kwargs,
    ):
        super().__init__(
            method_name="LIGER",
            k=k,
            lambda_param=lambda_param,
            resolution=resolution,
            **kwargs,
        )
        self.k = k
        self.lambda_param = lambda_param
        self.resolution = resolution
        self.runner = RScriptRunner(rscript_path=rscript_path)

    def train(
        self,
        adata: AnnData,
        batch_key: str = "batch",
        labels_key: Optional[str] = None,
        condition_key: Optional[str] = None,
        **kwargs,
    ) -> None:
        """Run LIGER.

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
        self.runner.create_temp_dir(prefix="liger_")

        # Save data
        data_paths = self.runner.save_anndata_for_r(
            adata,
            self.runner.temp_dir,
            prefix="input",
        )

        # Generate R script
        r_script = self._generate_liger_script(
            expr_path=data_paths["expression"],
            obs_path=data_paths["obs"],
            var_path=data_paths["var"],
            batch_key=batch_key,
            output_dir=self.runner.temp_dir,
        )

        script_path = self.runner.temp_dir / "run_liger.R"
        script_path.write_text(r_script)

        # Run script with real-time logging
        logger.info("  Running LIGER...")
        self.runner.run_r_script(script_path, timeout=600)

        self.is_trained = True

    def correct(self, adata: AnnData, **kwargs) -> AnnData:
        """Get batch-corrected data.

        Returns AnnData with:
        - .X: Normalized expression
        - .obsm['X_emb']: LIGER factor loadings (H.norm)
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

    def _generate_liger_script(
        self,
        expr_path: Path,
        obs_path: Path,
        var_path: Path,
        batch_key: str,
        output_dir: Path,
    ) -> str:
        """Generate R script for LIGER."""
        header = generate_r_header(["rliger"])
        data_loading = generate_data_loading_code(expr_path, obs_path, var_path)

        liger_code = f'''
# Split data by batch
cat("Splitting data by batch...\\n")
batch_labels <- obs_df[["{batch_key}"]]
unique_batches <- unique(batch_labels)

# Create list of expression matrices per batch
batch_list <- list()
for (batch in unique_batches) {{
  batch_idx <- which(batch_labels == batch)
  batch_mat <- expr_mat_t[, batch_idx, drop=FALSE]
  batch_list[[as.character(batch)]] <- batch_mat
}}

cat("Creating LIGER object...\\n")
liger_obj <- createLiger(batch_list)

# Process data
cat("Processing data...\\n")
liger_obj <- normalize(liger_obj)

# Select genes with fallback
result <- tryCatch({{
  selectGenes(liger_obj, thresh = 0.001, combine = "union")
}}, error = function(e) {{
  cat("selectGenes() failed:", conditionMessage(e), "\\n")
  return(NULL)
}})

if (!is.null(result) && length(varFeatures(result)) > 0) {{
  liger_obj <- result
  cat("Selected", length(varFeatures(liger_obj)), "variable genes\\n")
}} else {{
  cat("Using all genes as variable genes\\n")
  all_genes <- rownames(liger_obj@datasets[[1]]@rawData)
  varFeatures(liger_obj) <- all_genes
}}

liger_obj <- scaleNotCenter(liger_obj)

# Run integrative NMF
cat("Running integrative NMF...\\n")
liger_obj <- runIntegration(liger_obj, k = {self.k}, lambda = {self.lambda_param}, method = "iNMF")

# Quantile normalization
cat("Running quantile normalization...\\n")
n_cells_total <- ncol(getMatrix(liger_obj, slot = "rawData", returnList = FALSE))
min_cells_param <- max(2, min(20, n_cells_total %/% 10))
liger_obj <- quantileNorm(liger_obj, minCells = min_cells_param)

# Extract corrected data
cat("Extracting corrected data...\\n")
embedding_mat <- slot(liger_obj, "H.norm")

# Get normalized data and combine
all_cells <- rownames(obs_df)
corrected_list <- list()
cell_mapping <- data.frame(original = character(), liger = character(), stringsAsFactors = FALSE)

for (ds_name in names(datasets(liger_obj))) {{
  ds <- dataset(liger_obj, ds_name)
  norm_data <- slot(ds, "normData")
  corrected_list[[ds_name]] <- norm_data

  # Build cell name mapping
  liger_cells <- colnames(norm_data)
  batch_mask <- batch_labels == ds_name
  orig_cells <- all_cells[batch_mask]

  if (length(liger_cells) == length(orig_cells)) {{
    new_mapping <- data.frame(original = orig_cells, liger = liger_cells, stringsAsFactors = FALSE)
    cell_mapping <- rbind(cell_mapping, new_mapping)
  }}
}}

# Combine batches
corrected_mat <- do.call(cbind, corrected_list)

# Reorder using mapping
if (nrow(cell_mapping) == length(all_cells)) {{
  liger_order <- match(cell_mapping$liger[match(all_cells, cell_mapping$original)], colnames(corrected_mat))
  corrected_mat <- corrected_mat[, liger_order, drop=FALSE]
  colnames(corrected_mat) <- all_cells

  emb_liger_names <- cell_mapping$liger[match(all_cells, cell_mapping$original)]
  emb_order <- match(emb_liger_names, rownames(embedding_mat))

  if (any(is.na(emb_order))) {{
    valid_idx <- !is.na(emb_order)
    embedding_mat <- embedding_mat[emb_order[valid_idx], , drop=FALSE]
    rownames(embedding_mat) <- all_cells[valid_idx]
    corrected_mat <- corrected_mat[, valid_idx, drop=FALSE]
    obs_df <- obs_df[valid_idx, , drop=FALSE]
  }} else {{
    embedding_mat <- embedding_mat[emb_order, , drop=FALSE]
    rownames(embedding_mat) <- all_cells
  }}
}} else {{
  n_cells <- min(ncol(corrected_mat), nrow(embedding_mat), length(all_cells))
  corrected_mat <- corrected_mat[, 1:n_cells, drop=FALSE]
  colnames(corrected_mat) <- all_cells[1:n_cells]
  embedding_mat <- embedding_mat[1:n_cells, , drop=FALSE]
  rownames(embedding_mat) <- all_cells[1:n_cells]
  obs_df <- obs_df[1:n_cells, , drop=FALSE]
}}

cat("LIGER completed successfully\\n")
'''

        data_saving = generate_data_saving_code(
            output_dir,
            prefix="corrected",
            save_embedding=True,
        )

        return header + data_loading + liger_code + data_saving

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
