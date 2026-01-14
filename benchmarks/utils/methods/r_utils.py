"""R script execution utilities for R-based batch correction methods.

Provides helper classes and functions for running R scripts and converting
data between AnnData and R formats.
"""

import gc
import logging
import os
from pathlib import Path
from typing import Dict, Optional
import subprocess
import tempfile
import shutil

import anndata as ad
import numpy as np
import pandas as pd

logger = logging.getLogger("benchmark")


class RScriptRunner:
    """Helper class for running R scripts."""

    def __init__(self, rscript_path: str = "/usr/local/bin/Rscript"):
        """Initialize R script runner.

        Parameters
        ----------
        rscript_path : str
            Path to Rscript executable.
        """
        self.rscript_path = rscript_path
        self.temp_dir: Optional[Path] = None

    def create_temp_dir(self, prefix: str = "r_wrapper_") -> Path:
        """Create a temporary directory."""
        self.temp_dir = Path(tempfile.mkdtemp(prefix=prefix))
        return self.temp_dir

    def cleanup(self):
        """Remove temporary directory."""
        if self.temp_dir and self.temp_dir.exists():
            shutil.rmtree(self.temp_dir)
            self.temp_dir = None

    def save_anndata_for_r(
        self,
        adata: ad.AnnData,
        output_dir: Path,
        prefix: str = "data",
    ) -> Dict[str, Path]:
        """Save AnnData in R-compatible format.

        Parameters
        ----------
        adata : AnnData
            AnnData object to save.
        output_dir : Path
            Output directory.
        prefix : str
            Filename prefix.

        Returns
        -------
        Dict[str, Path]
            Paths to saved files.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        paths = {}

        # Save expression matrix
        expr_path = output_dir / f"{prefix}_expression.csv"
        X = adata.X
        if hasattr(X, "toarray"):
            X = X.toarray()
        expr_df = pd.DataFrame(X, index=adata.obs_names, columns=adata.var_names)
        expr_df.to_csv(expr_path)
        paths["expression"] = expr_path

        # Save metadata
        obs_path = output_dir / f"{prefix}_obs.csv"
        adata.obs.to_csv(obs_path)
        paths["obs"] = obs_path

        var_path = output_dir / f"{prefix}_var.csv"
        adata.var.to_csv(var_path)
        paths["var"] = var_path

        return paths

    def load_anndata_from_r(
        self,
        input_dir: Path,
        prefix: str = "corrected",
        original_adata: Optional[ad.AnnData] = None,
    ) -> ad.AnnData:
        """Load AnnData from R output.

        Parameters
        ----------
        input_dir : Path
            Input directory.
        prefix : str
            Filename prefix.
        original_adata : AnnData, optional
            Original AnnData for metadata reference.

        Returns
        -------
        AnnData
            Loaded AnnData object.
        """
        input_dir = Path(input_dir)

        # Load expression
        expr_path = input_dir / f"{prefix}_expression.csv"
        expr_df = pd.read_csv(expr_path, index_col=0)

        # Create AnnData
        adata = ad.AnnData(X=expr_df.values)
        adata.obs_names = expr_df.index.astype(str)
        adata.var_names = expr_df.columns.astype(str)

        # Load metadata if available
        obs_path = input_dir / f"{prefix}_obs.csv"
        if obs_path.exists():
            adata.obs = pd.read_csv(obs_path, index_col=0)
        elif original_adata is not None:
            adata.obs = original_adata.obs.copy()

        var_path = input_dir / f"{prefix}_var.csv"
        if var_path.exists():
            adata.var = pd.read_csv(var_path, index_col=0)
        elif original_adata is not None:
            adata.var = original_adata.var.copy()

        # Load embedding if available
        emb_path = input_dir / f"{prefix}_embedding.csv"
        if emb_path.exists():
            emb_df = pd.read_csv(emb_path, index_col=0)
            adata.obsm["X_emb"] = emb_df.values

        return adata

    def run_r_script(
        self,
        script_path: Path,
        timeout: int = 600,
        verbose: bool = True,
    ) -> int:
        """Run an R script with real-time output streaming.

        Parameters
        ----------
        script_path : Path
            Path to R script.
        timeout : int
            Timeout in seconds.
        verbose : bool
            Whether to log output in real-time.

        Returns
        -------
        int
            Return code of script execution.

        Raises
        ------
        RuntimeError
            If script execution fails.
        """
        env = os.environ.copy()
        env["R_LIBS_USER"] = os.environ.get("R_LIBS_USER", "")

        process = subprocess.Popen(
            [self.rscript_path, str(script_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,  # Line buffered
            env=env,
        )

        # Stream output in real-time
        output_lines = []
        try:
            for line in process.stdout:
                line_stripped = line.rstrip()
                if verbose:
                    logger.info(f"    [R] {line_stripped}")
                output_lines.append(line)
        finally:
            # Explicitly close pipe to prevent "Broken pipe" errors
            if process.stdout:
                process.stdout.close()

        process.wait(timeout=timeout)

        # Force garbage collection to clean up file descriptors
        gc.collect()

        if process.returncode != 0:
            error_msg = f"R script failed:\n{''.join(output_lines)}"
            raise RuntimeError(error_msg)

        return process.returncode


def generate_r_header(packages: list) -> str:
    """Generate R script header with package loading.

    Parameters
    ----------
    packages : list
        List of package names to load.

    Returns
    -------
    str
        R code for package loading.
    """
    lines = [
        "# Auto-generated R script",
        "suppressPackageStartupMessages({",
    ]
    for pkg in packages:
        lines.append(f"  library({pkg})")
    lines.append("})")
    lines.append("")
    return "\n".join(lines)


def generate_data_loading_code(
    expr_path: Path,
    obs_path: Path,
    var_path: Path,
) -> str:
    """Generate R code for loading data.

    Parameters
    ----------
    expr_path : Path
        Path to expression matrix CSV.
    obs_path : Path
        Path to obs metadata CSV.
    var_path : Path
        Path to var metadata CSV.

    Returns
    -------
    str
        R code for data loading.
    """
    return f'''
# Load data
cat("Loading data...\\n")
expr_mat <- as.matrix(read.csv("{expr_path}", row.names=1, check.names=FALSE))
obs_df <- read.csv("{obs_path}", row.names=1, stringsAsFactors=FALSE)
var_df <- read.csv("{var_path}", row.names=1, stringsAsFactors=FALSE)

# Transpose for R (genes x cells)
expr_mat_t <- t(expr_mat)

cat("Data loaded:", nrow(expr_mat), "cells x", ncol(expr_mat), "genes\\n")
'''


def generate_data_saving_code(
    output_dir: Path,
    prefix: str = "corrected",
    save_embedding: bool = True,
) -> str:
    """Generate R code for saving data.

    Parameters
    ----------
    output_dir : Path
        Output directory.
    prefix : str
        Filename prefix.
    save_embedding : bool
        Whether to save embedding.

    Returns
    -------
    str
        R code for data saving.
    """
    code = f'''
# Save corrected data
cat("Saving corrected data...\\n")

# Save expression matrix (cells x genes)
corrected_expr <- t(as.matrix(corrected_mat))
write.csv(corrected_expr, "{output_dir}/{prefix}_expression.csv")

# Save metadata
write.csv(obs_df, "{output_dir}/{prefix}_obs.csv")
write.csv(var_df, "{output_dir}/{prefix}_var.csv")
'''

    if save_embedding:
        code += f'''
# Save embedding if available
if (exists("embedding_mat")) {{
  write.csv(embedding_mat, "{output_dir}/{prefix}_embedding.csv")
}}
'''

    code += '\ncat("Data saved successfully\\n")\n'
    return code
