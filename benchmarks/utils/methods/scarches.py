"""scArches wrapper for batch correction benchmarks.

scArches is a transfer learning-based method using TRVAE.
Runs in an external environment via subprocess.
"""

import gc
import logging
import os
from pathlib import Path
from typing import Optional
import subprocess
import tempfile
import shutil

import numpy as np
from anndata import AnnData

from ..wrapper_base import BatchCorrectionWrapper

logger = logging.getLogger("benchmark")


class scArchesWrapper(BatchCorrectionWrapper):
    """Wrapper for scArches (TRVAE) batch correction.

    scArches uses transfer learning for batch correction.
    It requires an external environment with scarches installed.

    Parameters
    ----------
    n_latent : int, default=10
        Latent dimension.
    n_epochs : int, default=100
        Number of training epochs.
    hidden_layer_sizes : list, optional
        Hidden layer sizes, default [256, 64].
    env_path : str
        Path to Python executable in scArches environment.
    """

    def __init__(
        self,
        n_latent: int = 10,
        n_epochs: int = 100,
        hidden_layer_sizes: Optional[list] = None,
        env_path: str = "/home/yuyasato/micromamba/envs/scarches/bin/python",
        **kwargs,
    ):
        if hidden_layer_sizes is None:
            hidden_layer_sizes = [256, 64]

        super().__init__(
            method_name="scArches",
            n_latent=n_latent,
            n_epochs=n_epochs,
            hidden_layer_sizes=hidden_layer_sizes,
            **kwargs,
        )
        self.n_latent = n_latent
        self.n_epochs = n_epochs
        self.hidden_layer_sizes = hidden_layer_sizes
        self.env_path = env_path
        self.temp_dir: Optional[Path] = None

    def train(
        self,
        adata: AnnData,
        batch_key: str = "batch",
        labels_key: Optional[str] = None,
        condition_key: Optional[str] = None,
        **kwargs,
    ) -> None:
        """Train scArches model.

        Parameters
        ----------
        adata : AnnData
            Training data.
        batch_key : str
            Batch column name.
        labels_key : str, optional
            Not used (scArches is unsupervised).
        condition_key : str, optional
            Not used.
        """
        # Create temp directory
        self.temp_dir = Path(tempfile.mkdtemp(prefix="scarches_"))

        # Save data (clear uns for compatibility)
        adata_clean = adata.copy()
        adata_clean.uns = {}
        adata_path = self.temp_dir / "input.h5ad"
        adata_clean.write_h5ad(adata_path)

        # Create training script
        train_script = self.temp_dir / "train_scarches.py"
        train_script.write_text(f'''
import anndata as ad
import numpy as np
import scarches as sca

print("Loading data...")
adata = ad.read_h5ad("{adata_path}")
print(f"Data shape: {{adata.shape}}")

print("Creating TRVAE model...")
model = sca.models.TRVAE(
    adata,
    condition_key="{batch_key}",
    latent_dim={self.n_latent},
    hidden_layer_sizes={self.hidden_layer_sizes}
)

print("Training (n_epochs={self.n_epochs})...")
model.train(n_epochs={self.n_epochs}, early_stopping_kwargs=None)

print("Getting latent representation...")
latent = model.get_latent()

print("Saving results...")
np.save("{self.temp_dir}/embedding.npy", latent)

# Save model
model.save("{self.temp_dir}/model", overwrite=True)

print(f"Embedding shape: {{latent.shape}}")
print("Training completed successfully")
''')

        # Run training with real-time output streaming
        logger.info("  Running scArches in external environment...")
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"

        process = subprocess.Popen(
            [self.env_path, "-u", str(train_script)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )

        # Stream output in real-time
        output_lines = []
        try:
            for line in process.stdout:
                logger.info(f"    {line.rstrip()}")
                output_lines.append(line)
        finally:
            if process.stdout:
                process.stdout.close()

        process.wait(timeout=1200)

        if process.returncode != 0:
            raise RuntimeError(f"scArches training failed:\n{''.join(output_lines)}")

        # Force garbage collection
        gc.collect()

        self.is_trained = True

    def correct(self, adata: AnnData, **kwargs) -> AnnData:
        """Apply scArches batch correction.

        Returns AnnData with:
        - .obsm['X_emb']: Latent embedding
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")

        # Load embedding
        embedding = np.load(self.temp_dir / "embedding.npy")

        # Create corrected AnnData
        adata_corrected = adata.copy()
        adata_corrected.obsm["X_emb"] = embedding

        return adata_corrected

    def save(self, path: Path) -> None:
        """Save scArches model."""
        if not self.is_trained:
            raise ValueError("Model not trained. Cannot save.")

        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        # Copy model and embedding from temp_dir
        if self.temp_dir and self.temp_dir.exists():
            model_src = self.temp_dir / "model"
            if model_src.exists():
                shutil.copytree(model_src, path / "model", dirs_exist_ok=True)

            emb_src = self.temp_dir / "embedding.npy"
            if emb_src.exists():
                shutil.copy(emb_src, path / "embedding.npy")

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
        """scArches primarily outputs embedding."""
        return False

    @property
    def outputs_embedding(self) -> bool:
        return True

    @property
    def requires_labels(self) -> bool:
        return False

    @property
    def needs_raw_counts(self) -> bool:
        return False
