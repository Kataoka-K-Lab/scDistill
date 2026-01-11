"""fastMNN wrapper for batch correction benchmarks.

Uses the batchelor package's fastMNN function for batch correction
via mutual nearest neighbors algorithm.
"""

import logging
from pathlib import Path
from typing import Optional
import tempfile
import shutil

import numpy as np
import pandas as pd
from anndata import AnnData

from ..wrapper_base import BatchCorrectionWrapper
from .r_utils import RScriptRunner

logger = logging.getLogger("benchmark")


class fastMNNWrapper(BatchCorrectionWrapper):
    """Wrapper for fastMNN batch correction.

    fastMNN uses mutual nearest neighbors (MNN) for batch correction.
    Uses the batchelor R package directly.

    Parameters
    ----------
    k : int, default=20
        Number of nearest neighbors.
    d : int, default=50
        Number of PCA dimensions.
    rscript_path : str
        Path to Rscript executable.
    """

    def __init__(
        self,
        k: int = 20,
        d: int = 50,
        rscript_path: str = "/usr/local/bin/Rscript",
        **kwargs,
    ):
        super().__init__(
            method_name="fastMNN",
            k=k,
            d=d,
            **kwargs,
        )
        self.k = k
        self.d = d
        self.runner = RScriptRunner(rscript_path=rscript_path)
        self.temp_dir: Optional[Path] = None
        self.batch_key: Optional[str] = None

    def train(
        self,
        adata: AnnData,
        batch_key: str = "batch",
        labels_key: Optional[str] = None,
        condition_key: Optional[str] = None,
        **kwargs,
    ) -> None:
        """Run fastMNN.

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
        self.batch_key = batch_key
        self.temp_dir = Path(tempfile.mkdtemp(prefix="fastmnn_"))

        # Save data
        expr_path = self.temp_dir / "expression.csv"
        obs_path = self.temp_dir / "obs.csv"

        X = adata.X
        if hasattr(X, "toarray"):
            X = X.toarray()
        expr_df = pd.DataFrame(X, index=adata.obs_names, columns=adata.var_names)
        expr_df.to_csv(expr_path)
        adata.obs.to_csv(obs_path)

        # Create R script
        r_script = self.temp_dir / "run_fastmnn.R"
        r_script.write_text(f'''
suppressPackageStartupMessages({{
    library(batchelor)
    library(SingleCellExperiment)
}})

cat("Loading data...\\n")
expr <- read.csv("{expr_path}", row.names=1, check.names=FALSE)
obs <- read.csv("{obs_path}", row.names=1, stringsAsFactors=FALSE)

# Transpose: genes x cells
expr_t <- t(as.matrix(expr))

cat("Creating SingleCellExperiment...\\n")
sce <- SingleCellExperiment(assays=list(logcounts=expr_t))
colData(sce) <- DataFrame(obs)

# Get batch labels
batch_labels <- obs[["{batch_key}"]]
unique_batches <- unique(batch_labels)

cat("Running fastMNN on", length(unique_batches), "batches...\\n")

# Run fastMNN
mnn_result <- fastMNN(sce, batch=batch_labels, k={self.k}, d={self.d})

cat("Extracting results...\\n")
# Get MNN corrected embeddings
mnn_embedding <- reducedDim(mnn_result, "corrected")

# Get reconstructed expression
if ("reconstructed" %in% assayNames(mnn_result)) {{
    corrected_expr <- t(as.matrix(assay(mnn_result, "reconstructed")))
}} else {{
    corrected_expr <- t(as.matrix(assay(mnn_result, "logcounts")))
}}

# Ensure correct cell order
rownames(corrected_expr) <- rownames(obs)
rownames(mnn_embedding) <- rownames(obs)

cat("Saving results...\\n")
write.csv(corrected_expr, "{self.temp_dir}/corrected.csv", row.names=TRUE)
write.csv(mnn_embedding, "{self.temp_dir}/embedding.csv", row.names=TRUE)

cat("fastMNN completed successfully\\n")
''')

        # Run script with real-time logging
        logger.info("  Running fastMNN via batchelor...")
        self.runner.run_r_script(r_script, timeout=600)
        self.is_trained = True

    def correct(self, adata: AnnData, **kwargs) -> AnnData:
        """Get batch-corrected data.

        Returns AnnData with:
        - .X: MNN-reconstructed expression
        - .obsm['X_emb']: MNN-corrected embedding
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")

        # Load results
        corrected_df = pd.read_csv(self.temp_dir / "corrected.csv", index_col=0)
        embedding_df = pd.read_csv(self.temp_dir / "embedding.csv", index_col=0)

        # Reorder to match input
        if not all(idx in corrected_df.index for idx in adata.obs_names):
            corrected_df.index = adata.obs_names
            embedding_df.index = adata.obs_names
        else:
            corrected_df = corrected_df.loc[adata.obs_names]
            embedding_df = embedding_df.loc[adata.obs_names]

        # Create corrected AnnData
        adata_corrected = AnnData(
            X=corrected_df.values,
            obs=adata.obs.copy(),
            var=adata.var.copy(),
        )
        adata_corrected.obsm["X_emb"] = embedding_df.values

        return adata_corrected

    def cleanup(self):
        """Clean up temporary files."""
        if self.temp_dir and self.temp_dir.exists():
            shutil.rmtree(self.temp_dir)
            self.temp_dir = None

    def __del__(self):
        try:
            self.cleanup()
        except Exception:
            pass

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
