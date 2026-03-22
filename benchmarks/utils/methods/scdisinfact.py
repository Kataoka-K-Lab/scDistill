"""scDisInFact wrapper for batch correction benchmarks.

scDisInFact uses disentangled representation learning to separate
shared and condition-specific factors for batch correction.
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


class scDisInFactWrapper(BatchCorrectionWrapper):
    """Wrapper for scDisInFact batch correction.

    scDisInFact uses disentangled representation learning with
    shared and condition-specific factors.

    Parameters
    ----------
    Ks : list, optional
        Latent factor dimensions. Format: [shared_dim, diff_dim_1, diff_dim_2, ...]
        - Ks[0]: Shared factor dimension (batch-invariant biological signal)
        - Ks[1:]: Differential factor dimensions for each condition key
        Default [8, 4] assumes 1 condition key (e.g., treated vs control).
    batch_size : int, default=64
        Training batch size.
    lr : float, default=0.0005
        Learning rate.
    n_epochs : int, default=100
        Number of training epochs.
    reg_mmd_comm : float, default=0.0001
        MMD regularization weight for shared factors.
    reg_mmd_diff : float, default=0.0001
        MMD regularization weight for condition-specific factors.
    env_path : str
        Path to Python executable in scDisInFact environment.
    """

    def __init__(
        self,
        Ks: Optional[list] = None,
        batch_size: int = 64,
        lr: float = 0.0005,
        n_epochs: int = 100,
        reg_mmd_comm: float = 0.0001,
        reg_mmd_diff: float = 0.0001,
        env_path: str = "/home/yuyasato/micromamba/envs/scdisinfact/bin/python",
        **kwargs,
    ):
        # Default Ks for 1 condition key: [shared_dim=8, diff_dim=4]
        if Ks is None:
            Ks = [8, 4]

        super().__init__(
            method_name="scDisInFact",
            Ks=Ks,
            batch_size=batch_size,
            lr=lr,
            n_epochs=n_epochs,
            **kwargs,
        )
        self.Ks = Ks
        self.batch_size = batch_size
        self.lr = lr
        self.n_epochs = n_epochs
        self.reg_mmd_comm = reg_mmd_comm
        self.reg_mmd_diff = reg_mmd_diff
        self.env_path = env_path
        self.temp_dir: Optional[Path] = None
        self.batch_key: Optional[str] = None
        self.condition_key: Optional[str] = None

    def train(
        self,
        adata: AnnData,
        batch_key: str = "batch",
        labels_key: Optional[str] = None,
        condition_key: Optional[str] = "condition",
        **kwargs,
    ) -> None:
        """Train scDisInFact model.

        Parameters
        ----------
        adata : AnnData
            Training data.
        batch_key : str
            Batch column name.
        labels_key : str, optional
            Not used.
        condition_key : str, optional
            Condition column for disentanglement.
        """
        self.batch_key = batch_key
        self.condition_key = condition_key

        # Create temp directory
        self.temp_dir = Path(tempfile.mkdtemp(prefix="scdisinfact_"))

        # Save data
        adata_clean = adata.copy()
        adata_clean.uns = {}
        adata_path = self.temp_dir / "input.h5ad"
        adata_clean.write_h5ad(adata_path)

        # Create training script
        train_script = self.temp_dir / "train_scdisinfact.py"
        train_script.write_text(f'''
import anndata as ad
import numpy as np
import pandas as pd
import torch

from scDisInFact import scdisinfact, create_scdisinfact_dataset

# Load data
print("Loading data...")
adata = ad.read_h5ad("{adata_path}")

# Prepare data
X = adata.X
if hasattr(X, "toarray"):
    X = X.toarray()

counts = X.astype(np.float32)
batch_labels = adata.obs["{batch_key}"].astype(str).values

# Create scDisInFact dataset
print("Creating dataset...")
condition_key_list = ["{self.condition_key}"] if "{self.condition_key}" in adata.obs.columns else []
print(f"Using condition_key: {{condition_key_list}}")

# Validate Ks matches number of condition keys
# Ks format: [shared_dim, diff_dim_1, diff_dim_2, ...]
# len(Ks) should be 1 + len(condition_key_list)
Ks = {self.Ks}
expected_ks_len = 1 + len(condition_key_list)
if len(Ks) != expected_ks_len:
    print(f"WARNING: Ks={{Ks}} has {{len(Ks)}} elements, but expected {{expected_ks_len}} for {{len(condition_key_list)}} condition keys")
    print(f"  Adjusting Ks to match condition keys...")
    if len(condition_key_list) == 0:
        Ks = [Ks[0]]  # Only shared factor
    else:
        # Pad or truncate diff dimensions
        diff_dim = Ks[1] if len(Ks) > 1 else 4
        Ks = [Ks[0]] + [diff_dim] * len(condition_key_list)
    print(f"  Adjusted Ks: {{Ks}}")

data_dict = create_scdisinfact_dataset(
    counts=counts,
    meta_cells=adata.obs,
    condition_key=condition_key_list,
    batch_key="{batch_key}"
)

# Create model
print("Creating model...")
print(f"Final Ks: {{Ks}}")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = scdisinfact(
    data_dict,
    Ks=Ks,  # Use validated/adjusted Ks
    batch_size={self.batch_size},
    interval=10,
    lr={self.lr},
    reg_mmd_comm={self.reg_mmd_comm},
    reg_mmd_diff={self.reg_mmd_diff},
    seed=0,
    device=device
)

# Train
print("Training...")
model.train_model(nepochs={self.n_epochs}, recon_loss="NB")

# Get corrected expression
print("Getting corrected expression...")

# Get latent representation
model.eval()
all_z_comm = []
all_z_diff = []

for ds in data_dict['datasets']:
    with torch.no_grad():
        result = model.inference(
            counts=ds.counts_norm.to(model.device),
            batch_ids=ds.batch_id[:,None].to(model.device)
        )
        z_comm = result['mu_c']
        z_diff_list = result['mu_d']
        z_diff = torch.cat(z_diff_list, dim=1) if z_diff_list else torch.zeros(len(ds.counts), 0)
        all_z_comm.append(z_comm.detach().cpu().numpy())
        all_z_diff.append(z_diff.detach().cpu().numpy())

# Combine latent representations
z_comm_combined = np.vstack(all_z_comm)
z_diff_combined = np.vstack(all_z_diff)
z_combined = np.hstack([z_comm_combined, z_diff_combined])

# Get corrected expression
meta_cells_for_predict = adata.obs.copy()
for col in meta_cells_for_predict.columns:
    if hasattr(meta_cells_for_predict[col], 'cat'):
        meta_cells_for_predict[col] = meta_cells_for_predict[col].astype(str)

# Use first batch name as reference batch for batch correction
ref_batch = data_dict["matching_dict"]["batch_name"][0]
print(f"Using reference batch for correction: {{ref_batch}}")

corrected = model.predict_counts(
    input_counts=counts,
    meta_cells=meta_cells_for_predict,
    condition_keys=condition_key_list,
    batch_key="{batch_key}",
    predict_conds=None,
    predict_batch=ref_batch
)
corrected_combined = np.array(corrected)

# Extract gene scores for native DE detection
print("Extracting gene scores for DE detection...")
gene_scores = model.extract_gene_scores()
print(f"Gene scores: {{len(gene_scores)}} condition types")

# gene_scores[i] contains scores for condition type i
# For single condition, gene_scores[0] gives condition-associated genes
# Higher score = more associated with condition differences
if len(gene_scores) > 0:
    # Save gene scores as numpy array
    gene_scores_array = gene_scores[0].cpu().detach().numpy() if hasattr(gene_scores[0], 'cpu') else np.array(gene_scores[0])
    np.save("{self.temp_dir}/gene_scores.npy", gene_scores_array)
    print(f"Gene scores shape: {{gene_scores_array.shape}}")
    print(f"Top 10 gene scores: {{np.sort(gene_scores_array)[-10:]}}")

# Save results
np.save("{self.temp_dir}/embedding.npy", z_combined)
np.save("{self.temp_dir}/corrected.npy", corrected_combined)

# Save model state dict
print("Saving model...")
torch.save({{
    'model_state_dict': model.state_dict(),
    'Ks': {self.Ks},
    'batch_size': {self.batch_size},
    'lr': {self.lr},
    'n_epochs': {self.n_epochs},
    'n_genes': counts.shape[1],
    'n_batches': len(data_dict['datasets']),
    'condition_keys': condition_key_list,
}}, "{self.temp_dir}/model.pt")

print(f"Embedding shape: {{z_combined.shape}}")
print(f"Corrected shape: {{corrected_combined.shape}}")
print("Model saved to {self.temp_dir}/model.pt")
print("Training completed successfully")
''')

        # Run training with real-time output streaming
        logger.info("  Running scDisInFact in external environment...")
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"

        process = subprocess.Popen(
            [self.env_path, "-u", str(train_script)],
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
                logger.info(f"    {line.rstrip()}")
                output_lines.append(line)
        finally:
            # Explicitly close pipe to prevent "Broken pipe" errors
            # in subsequent multiprocessing (e.g., scib-metrics)
            if process.stdout:
                process.stdout.close()

        process.wait(timeout=1200)

        if process.returncode != 0:
            raise RuntimeError(f"scDisInFact training failed:\n{''.join(output_lines)}")

        # Force garbage collection to clean up file descriptors
        # This helps prevent "Broken pipe" errors in scib-metrics
        gc.collect()

        self.is_trained = True

    def correct(self, adata: AnnData, **kwargs) -> AnnData:
        """Get batch-corrected data.

        Returns AnnData with:
        - .X: Corrected expression
        - .obsm['X_emb']: Latent embedding (shared + condition-specific)
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")

        # Load results
        corrected_expression = np.load(self.temp_dir / "corrected.npy")
        embedding = np.load(self.temp_dir / "embedding.npy")

        # Create corrected AnnData
        adata_corrected = AnnData(
            X=corrected_expression,
            obs=adata.obs.copy(),
            var=adata.var.copy(),
        )
        adata_corrected.obsm["X_emb"] = embedding

        return adata_corrected

    def save(self, path: Path) -> None:
        """Save scDisInFact model to disk."""
        if not self.is_trained:
            raise ValueError("Model not trained. Cannot save.")

        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        # Copy model and results from temp_dir
        if self.temp_dir and self.temp_dir.exists():
            model_src = self.temp_dir / "model.pt"
            if model_src.exists():
                shutil.copy(model_src, path / "model.pt")

            # Also copy embedding and corrected expression for inference
            for fname in ["embedding.npy", "corrected.npy", "gene_scores.npy"]:
                src = self.temp_dir / fname
                if src.exists():
                    shutil.copy(src, path / fname)

            # Save metadata
            import json
            metadata = {
                "Ks": self.Ks,
                "batch_size": self.batch_size,
                "lr": self.lr,
                "n_epochs": self.n_epochs,
                "batch_key": self.batch_key,
                "condition_key": self.condition_key,
            }
            with open(path / "metadata.json", "w") as f:
                json.dump(metadata, f)

    @classmethod
    def load(cls, path: Path, adata: AnnData = None, **kwargs) -> "scDisInFactWrapper":
        """Load scDisInFact model from disk.

        Note: This only loads cached results (embeddings, gene_scores).
        Full model inference requires re-training or running in subprocess.
        """
        import json

        path = Path(path)

        # Load metadata
        with open(path / "metadata.json", "r") as f:
            metadata = json.load(f)

        instance = cls(
            Ks=metadata.get("Ks", [8, 4]),
            batch_size=metadata.get("batch_size", 64),
            lr=metadata.get("lr", 0.0005),
            n_epochs=metadata.get("n_epochs", 100),
            **kwargs,
        )
        instance.batch_key = metadata.get("batch_key")
        instance.condition_key = metadata.get("condition_key")

        # Create temp_dir and copy files for get_gene_scores() etc
        instance.temp_dir = Path(tempfile.mkdtemp(prefix="scdisinfact_loaded_"))
        for fname in ["embedding.npy", "corrected.npy", "gene_scores.npy", "model.pt"]:
            src = path / fname
            if src.exists():
                shutil.copy(src, instance.temp_dir / fname)

        instance.is_trained = True
        return instance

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

    def get_gene_scores(self) -> Optional[np.ndarray]:
        """Get condition-associated gene scores from scDisInFact.

        Returns
        -------
        np.ndarray or None
            Gene scores (n_genes,). Higher = more condition-associated.
        """
        if self.temp_dir is None:
            return None
        gene_scores_path = self.temp_dir / "gene_scores.npy"
        if gene_scores_path.exists():
            return np.load(gene_scores_path)
        return None

    @property
    def has_native_de(self) -> bool:
        return True

    @property
    def de_method(self) -> str:
        """DE method type: 'scdisinfact_native' uses extract_gene_scores()."""
        return "scdisinfact_native"
