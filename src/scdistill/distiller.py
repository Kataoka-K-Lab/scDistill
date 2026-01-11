"""scDistill: 3-Step batch correction via knowledge distillation.

Architecture:
    Step 1: PCA + Teacher (Harmony) → Z* (batch-corrected teacher signal)
    Step 2: Train Encoder: X → Z* (Encoder Distillation)
    Step 3: Train Decoder: Z* → X (Decoder Training)

Example
-------
>>> from scdistill import Distiller
>>> model = Distiller(adata, batch_key="batch")
>>> model.train()
>>> Z = model.get_latent_representation()
>>> X_corrected = model.get_corrected_expression()

>>> # With different teacher
>>> from scdistill.teachers import CombatTeacher
>>> model = Distiller(adata, batch_key="batch", teacher=CombatTeacher())
>>> model.train()
"""

import logging
import torch
import numpy as np
import pandas as pd
import scipy.sparse as sp
from typing import Optional, Literal, List, Union
from anndata import AnnData

from .nn.encoder import Encoder

logger = logging.getLogger(__name__)
from .nn.decoder import Decoder
from .nn.training import (
    get_device,
    train_step3_encoder,
    train_step4_decoder,
)
from .teachers.base import BaseTeacher
from .teachers import HarmonyTeacher


class Distiller:
    """3-Step batch correction via knowledge distillation.

    Step 1: PCA + Teacher (Harmony) to get batch-corrected Z*
    Step 2: Train student Encoder to distill X → Z*
    Step 3: Train student Decoder Z* → X

    Parameters
    ----------
    adata : AnnData
        AnnData object with expression data.
    batch_key : str
        Key in adata.obs for batch labels.
    teacher : BaseTeacher, optional
        Teacher method for batch correction.
        Default is HarmonyTeacher().
    n_latent : int, default=50
        Dimension of latent space.
    n_hidden : int, default=128
        Hidden layer size in MLP.
    n_layers : int, default=2
        Number of hidden layers.
    dropout : float, default=0.1
        Dropout rate.
    device : str, default='auto'
        Device for training ('auto', 'cuda', 'mps', 'cpu').

    Examples
    --------
    >>> # Default teacher (HarmonyTeacher)
    >>> model = Distiller(adata, batch_key="batch")
    >>> model.train()

    >>> # Use ComBat
    >>> from scdistill.teachers import CombatTeacher
    >>> model = Distiller(adata, batch_key="batch", teacher=CombatTeacher())

    >>> # Custom Harmony configuration
    >>> from scdistill.teachers import HarmonyTeacher
    >>> teacher = HarmonyTeacher(theta=1.5, covariate_key="condition")
    >>> model = Distiller(adata, batch_key="batch", teacher=teacher)
    """

    def __init__(
        self,
        adata: AnnData,
        batch_key: str,
        teacher: Optional[BaseTeacher] = None,
        n_latent: int = 50,
        n_hidden: int = 128,
        n_layers: int = 2,
        dropout: float = 0.1,
        device: str = 'auto',
    ):
        if batch_key not in adata.obs:
            raise ValueError(f"batch_key '{batch_key}' not in adata.obs")

        self.adata = adata
        self.batch_key = batch_key
        self.n_latent = n_latent
        self.n_hidden = n_hidden
        self.n_layers = n_layers
        self.dropout = dropout

        # Initialize teacher (default: HarmonyTeacher)
        self.teacher = teacher if teacher is not None else HarmonyTeacher()

        # Device selection (supports cuda, mps, cpu)
        self.device = get_device(device)

        # Models (student)
        self.encoder: Optional[Encoder] = None
        self.decoder: Optional[Decoder] = None

        # Internal state (can hold sparse matrices)
        self._X_input: Optional[Union[np.ndarray, sp.spmatrix]] = None
        self._X_counts: Optional[Union[np.ndarray, sp.spmatrix]] = None
        self._library_size: Optional[np.ndarray] = None
        self._gene_names: Optional[np.ndarray] = None
        self._batch_labels: Optional[np.ndarray] = None
        self._Z_teacher: Optional[np.ndarray] = None  # Z* from Teacher
        self.is_trained: bool = False
        self.history: dict = {}

    def _prepare_input_data(self, adata: AnnData) -> tuple:
        """Prepare input data: raw counts → log2(CPM + 1).

        Keeps sparse matrices as sparse for memory efficiency.
        Conversion to dense happens on-the-fly during training.
        """
        if 'counts' in adata.layers:
            X_raw = adata.layers['counts']
        else:
            X_raw = adata.X

        # Keep sparse if input is sparse
        is_sparse = sp.issparse(X_raw)

        if is_sparse:
            # Convert to CSR for efficient row operations
            X_counts = sp.csr_matrix(X_raw, dtype=np.float32)
            # Library size calculation works on sparse
            library_size = np.array(X_counts.sum(axis=1)).flatten().astype(np.float32)
            # For sparse: normalize row-wise
            # Use diag matrix multiplication for efficiency
            norm_factors = sp.diags(1e6 / (library_size + 1e-8))
            X_cpm = norm_factors @ X_counts
            # log2(X + 1) = log1p(X) / log(2)
            # Copy data to avoid modifying original, apply log1p in-place
            X_norm = X_cpm.copy()
            X_norm.data = np.log1p(X_norm.data) / np.log(2)
            # Ensure CSR format
            X_norm = sp.csr_matrix(X_norm, dtype=np.float32)
            X_counts = sp.csr_matrix(X_counts, dtype=np.float32)
        else:
            X_counts = np.asarray(X_raw).astype(np.float32)
            library_size = X_counts.sum(axis=1).astype(np.float32)
            X_cpm = X_counts / (library_size[:, np.newaxis] + 1e-8) * 1e6
            X_norm = np.log2(X_cpm + 1).astype(np.float32)

        return X_norm, X_counts, library_size

    def _to_dense(self, X: Union[np.ndarray, sp.spmatrix]) -> np.ndarray:
        """Convert to dense array if sparse."""
        if sp.issparse(X):
            return X.toarray()
        return np.asarray(X)

    def _apply_teacher(
        self,
        Z: np.ndarray,
        batch_labels: np.ndarray,
        verbose: bool = True,
    ) -> np.ndarray:
        """Step 2: Apply Teacher to get Z*."""
        # Convert batch labels to string for compatibility
        batch_str = np.array([f"batch_{b}" for b in batch_labels])

        # Call teacher's fit_transform
        Z_corrected = self.teacher.fit_transform(
            X_pca=Z,
            batch_labels=batch_str,
            obs=self.adata.obs,
            verbose=verbose,
            adata=self.adata,
            batch_key=self.batch_key,
        )

        return Z_corrected  # (N, n_latent)

    def train(
        self,
        n_epochs_encoder: int = 100,
        n_epochs_decoder: int = 100,
        lr: float = 1e-3,
        batch_size: int = 512,
        early_stopping: bool = True,
        patience: int = 10,
        verbose: bool = True,
    ):
        """Train the 3-step model.

        Parameters
        ----------
        n_epochs_encoder : int, default=100
            Epochs for Step 2 (Encoder Distillation).
        n_epochs_decoder : int, default=100
            Epochs for Step 3 (Decoder Training).
        lr : float, default=1e-3
            Learning rate.
        batch_size : int, default=512
            Mini-batch size.
        early_stopping : bool, default=True
            Enable early stopping.
        patience : int, default=10
            Epochs to wait for improvement.
        verbose : bool, default=True
            Print progress.
        """
        # === Prepare data ===
        if verbose:
            logger.info("=" * 60)
            logger.info("Preparing data...")
            logger.info("=" * 60)

        self._gene_names = self.adata.var_names.values
        self._X_input, self._X_counts, self._library_size = self._prepare_input_data(self.adata)
        self._batch_labels = pd.Categorical(self.adata.obs[self.batch_key]).codes

        # Get shape (works for both sparse and dense)
        n_cells = self._X_input.shape[0]
        n_genes = self._X_input.shape[1]

        if verbose:
            is_sparse = sp.issparse(self._X_input)
            logger.info(f"  Cells: {n_cells}")
            logger.info(f"  Genes: {n_genes}")
            logger.info(f"  Batches: {len(np.unique(self._batch_labels))}")
            logger.info(f"  Sparse: {is_sparse}")
            logger.info(f"  Device: {self.device}")

        # === Step 1: PCA + Teacher (Harmony) ===
        if verbose:
            logger.info("=" * 60)
            logger.info("Step 1: Computing PCA and applying Teacher")
            logger.info("=" * 60)

        # Compute PCA on normalized data
        from sklearn.decomposition import PCA
        X_dense = self._to_dense(self._X_input)
        pca = PCA(n_components=self.n_latent, random_state=42)
        Z_pca = pca.fit_transform(X_dense)

        if verbose:
            logger.info(f"  PCA variance explained: {pca.explained_variance_ratio_.sum():.3f}")
            logger.info(f"  Z_pca shape: {Z_pca.shape}")

        # Apply Teacher (Harmony) to PCA
        if verbose:
            logger.info(f"  Applying {self.teacher.name}...")

        Z_harmony = self._apply_teacher(Z_pca, self._batch_labels, verbose=verbose)

        # Apply LayerNorm-style normalization to Z_teacher
        # This matches the encoder's LayerNorm output format
        eps = 1e-5
        Z_mean = Z_harmony.mean(axis=1, keepdims=True)
        Z_std = Z_harmony.std(axis=1, keepdims=True)
        self._Z_teacher = (Z_harmony - Z_mean) / (Z_std + eps)

        if verbose:
            logger.info(f"  Z* shape: {self._Z_teacher.shape}")
            logger.info(f"  Z* normalized (LayerNorm-style): mean={self._Z_teacher.mean():.4f}, std={self._Z_teacher.std():.4f}")

        # === Step 2: Encoder Distillation ===
        if verbose:
            logger.info("=" * 60)
            logger.info("Step 2: Encoder Distillation (X → Z*)")
            logger.info("=" * 60)

        self.encoder = Encoder(
            n_input=n_genes,
            n_latent=self.n_latent,
            n_hidden=self.n_hidden,
            n_layers=self.n_layers,
            dropout=self.dropout,
        )

        history_step3 = train_step3_encoder(
            encoder=self.encoder,
            X_norm=self._X_input,
            Z_teacher=self._Z_teacher,
            n_epochs=n_epochs_encoder,
            batch_size=batch_size,
            lr=lr,
            device=self.device,
            verbose=verbose,
            early_stopping=early_stopping,
            patience=patience,
        )

        # === Step 3: Decoder Training ===
        if verbose:
            logger.info("=" * 60)
            logger.info("Step 3: Decoder Training (Z* → X)")
            logger.info("=" * 60)

        # Create NEW decoder (not reusing decoder_pre!)
        self.decoder = Decoder(
            n_latent=self.n_latent,
            n_output=n_genes,
            n_hidden=self.n_hidden,
            n_layers=self.n_layers,
            dropout=self.dropout,
        )

        history_step4 = train_step4_decoder(
            encoder=self.encoder,
            decoder=self.decoder,
            X_norm=self._X_input,
            X_counts=self._X_counts,
            library_size=self._library_size,
            n_epochs=n_epochs_decoder,
            batch_size=batch_size,
            lr=lr,
            device=self.device,
            verbose=verbose,
            early_stopping=early_stopping,
            patience=patience,
        )

        # Store history
        self.history = {
            'step2_encoder': history_step3,
            'step3_decoder': history_step4,
        }
        self.is_trained = True

        if verbose:
            logger.info("=" * 60)
            logger.info("Training Complete!")
            logger.info("=" * 60)
            logger.info(f"  Step 2 final loss: {history_step3['loss'][-1]:.4f}")
            logger.info(f"  Step 3 final loss: {history_step4['loss'][-1]:.4f}")

    def get_teacher_representation(self) -> np.ndarray:
        """Get Z* (Teacher-corrected latent from Step 2)."""
        if self._Z_teacher is None:
            raise ValueError("Model not trained. Run train() first.")
        return self._Z_teacher.copy()

    def get_latent_representation(
        self,
        cell_idx: Optional[np.ndarray] = None,
        batch_size: int = 2048,
    ) -> np.ndarray:
        """Get batch-corrected latent Z from student Encoder.

        Parameters
        ----------
        cell_idx : np.ndarray, optional
            Indices of cells to process. Default is all cells.
        batch_size : int, default=2048
            Batch size for inference (for memory efficiency).

        Returns
        -------
        Z : np.ndarray
            Latent representation (n_cells, n_latent).
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Run train() first.")

        self.encoder.to(self.device)
        self.encoder.eval()

        if cell_idx is None:
            X_input = self._X_input
            n_cells = X_input.shape[0]
        else:
            X_input = self._X_input[cell_idx]
            n_cells = len(cell_idx)

        # Process in batches for memory efficiency
        Z_list = []
        for i in range(0, n_cells, batch_size):
            end_idx = min(i + batch_size, n_cells)
            X_batch = self._to_dense(X_input[i:end_idx])
            X_tensor = torch.FloatTensor(X_batch).to(self.device)

            with torch.no_grad():
                Z_batch = self.encoder(X_tensor)
            Z_list.append(Z_batch.cpu().numpy())

        return np.vstack(Z_list)

    def get_corrected_expression(
        self,
        cell_idx: Optional[np.ndarray] = None,
        genes: Optional[List[str]] = None,
        return_scale: Literal["log_cpm", "cpm", "rho"] = "log_cpm",
        batch_size: int = 2048,
    ) -> np.ndarray:
        """Get batch-corrected expression from Decoder.

        Parameters
        ----------
        cell_idx : np.ndarray, optional
            Indices of cells to process.
        genes : list of str, optional
            Gene names to return. Default is all genes.
        return_scale : str, default="log_cpm"
            Output scale: "log_cpm", "cpm", or "rho".
        batch_size : int, default=2048
            Batch size for inference.

        Returns
        -------
        X_corrected : np.ndarray
            Batch-corrected expression.
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Run train() first.")

        self.encoder.to(self.device)
        self.decoder.to(self.device)
        self.encoder.eval()
        self.decoder.eval()

        if cell_idx is None:
            X_input = self._X_input
            n_cells = X_input.shape[0]
        else:
            X_input = self._X_input[cell_idx]
            n_cells = len(cell_idx)

        # Process in batches
        rho_list = []
        for i in range(0, n_cells, batch_size):
            end_idx = min(i + batch_size, n_cells)
            X_batch = self._to_dense(X_input[i:end_idx])
            X_tensor = torch.FloatTensor(X_batch).to(self.device)

            with torch.no_grad():
                Z = self.encoder(X_tensor)
                rho = self.decoder.get_rho(Z)
            rho_list.append(rho.cpu().numpy())

        rho_np = np.vstack(rho_list)

        # Convert to requested scale
        if return_scale == "rho":
            result = rho_np
        elif return_scale == "cpm":
            result = rho_np * 1e6
        else:  # log_cpm
            result = np.log2(rho_np * 1e6 + 1)

        # Filter genes if requested
        if genes is not None:
            gene_idx = [np.where(self._gene_names == g)[0][0] for g in genes if g in self._gene_names]
            result = result[:, gene_idx]

        return result

    def get_gene_names(self) -> np.ndarray:
        """Get gene names."""
        if self._gene_names is None:
            raise ValueError("Model not prepared. Run train() first.")
        return self._gene_names.copy()

    def differential_expression(
        self,
        groupby: str = "condition",
        group1: Optional[str] = None,
        group2: Optional[str] = None,
        n_samples: int = 100,
        delta: Optional[float] = None,
        fdr_threshold: float = 0.05,
        batch_size: int = 512,
    ) -> pd.DataFrame:
        """Bayesian differential expression analysis using MC Dropout.

        Parameters
        ----------
        groupby : str, default="condition"
            Column in adata.obs to group cells.
        group1 : str, optional
            First group name. Auto-detected if not provided.
        group2 : str, optional
            Second group name. Auto-detected if not provided.
        n_samples : int, default=100
            Number of posterior samples.
        delta : float, optional
            LFC threshold for DE. Auto-estimated if not provided.
        fdr_threshold : float, default=0.05
            FDR threshold for DE calling.
        batch_size : int, default=512
            Batch size for processing.

        Returns
        -------
        results : pd.DataFrame
            DE results with columns: gene, lfc_mean, lfc_std, proba_de, is_de, etc.
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Run train() first.")

        group_labels = self.adata.obs[groupby].values
        if group1 is None or group2 is None:
            unique_groups = np.unique(group_labels)
            if len(unique_groups) != 2:
                raise ValueError(f"Expected 2 groups, got {len(unique_groups)}")
            group1, group2 = unique_groups[0], unique_groups[1]

        mask1 = group_labels == group1
        mask2 = group_labels == group2

        scales1 = self._sample_posterior_rates(
            np.where(mask1)[0], n_samples, batch_size
        )
        scales2 = self._sample_posterior_rates(
            np.where(mask2)[0], n_samples, batch_size
        )

        eps = 1e-8
        lfc_samples = np.log2(scales2 + eps) - np.log2(scales1 + eps)

        lfc_mean = lfc_samples.mean(axis=0)
        lfc_std = lfc_samples.std(axis=0)
        lfc_median = np.median(lfc_samples, axis=0)

        if delta is None:
            delta = self._estimate_delta(lfc_mean)

        is_de_samples = np.abs(lfc_samples) > delta
        proba_de = is_de_samples.mean(axis=0)
        is_de = self._fdr_de_prediction(proba_de, fdr=fdr_threshold)

        scale1_mean = scales1.mean(axis=0)
        scale2_mean = scales2.mean(axis=0)
        lfc_ci_low = np.percentile(lfc_samples, 2.5, axis=0)
        lfc_ci_high = np.percentile(lfc_samples, 97.5, axis=0)

        direction = np.where(lfc_mean > 0, "up", "down")
        direction = np.where(is_de, direction, "none")

        results = pd.DataFrame({
            "gene": self._gene_names,
            "lfc_mean": lfc_mean,
            "lfc_std": lfc_std,
            "lfc_median": lfc_median,
            "lfc_ci_low": lfc_ci_low,
            "lfc_ci_high": lfc_ci_high,
            "proba_de": proba_de,
            "is_de": is_de,
            "delta": delta,
            "scale1": scale1_mean,
            "scale2": scale2_mean,
            "direction": direction,
        })

        return results.sort_values("proba_de", ascending=False)

    def _sample_posterior_rates(
        self,
        indices: np.ndarray,
        n_samples: int,
        batch_size: int,
    ) -> np.ndarray:
        """Sample rates from posterior using MC dropout.

        Parameters
        ----------
        indices : np.ndarray
            Cell indices for this group.
        n_samples : int
            Number of posterior samples.
        batch_size : int
            Batch size for processing.

        Returns
        -------
        scales : np.ndarray
            Posterior samples of mean rates (n_samples, n_genes).
        """
        self.encoder.to(self.device)
        self.decoder.to(self.device)

        # Enable dropout for MC sampling
        self.encoder.train()
        self.decoder.train()

        X_subset = self._X_input[indices]
        n_cells = len(indices)

        all_scales = []

        for _ in range(n_samples):
            # Use all cells with MC dropout
            rho_sum = None
            count = 0

            for i in range(0, n_cells, batch_size):
                end_idx = min(i + batch_size, n_cells)
                X_batch = self._to_dense(X_subset[i:end_idx])
                X_tensor = torch.FloatTensor(X_batch).to(self.device)

                with torch.no_grad():
                    z = self.encoder(X_tensor)
                    rho = self.decoder.get_rho(z)

                if rho_sum is None:
                    rho_sum = rho.sum(dim=0).cpu().numpy()
                else:
                    rho_sum += rho.sum(dim=0).cpu().numpy()
                count += len(X_batch)

            scale = rho_sum / count
            all_scales.append(scale)

        self.encoder.eval()
        self.decoder.eval()

        return np.array(all_scales)

    def _estimate_delta(self, lfc_means: np.ndarray, coef: float = 0.6, min_thres: float = 0.3) -> float:
        """Estimate LFC threshold using GMM."""
        from sklearn.mixture import GaussianMixture
        gmm = GaussianMixture(n_components=3, random_state=42)
        gmm.fit(lfc_means.reshape(-1, 1))
        modes = np.sort(gmm.means_.flatten())
        delta = coef * np.abs(modes[[0, -1]]).mean()
        return max(min_thres, delta)

    def _fdr_de_prediction(self, proba_de: np.ndarray, fdr: float = 0.05) -> np.ndarray:
        """Compute posterior expected FDR."""
        sorted_idx = np.argsort(proba_de)[::-1]
        sorted_proba = proba_de[sorted_idx]
        cumulative_fdr = np.cumsum(1.0 - sorted_proba) / (1.0 + np.arange(len(sorted_proba)))
        n_de = np.sum(cumulative_fdr <= fdr)
        is_de = np.zeros(len(proba_de), dtype=bool)
        if n_de > 0:
            is_de[sorted_idx[:n_de]] = True
        return is_de

    def save(self, dir_path: str, overwrite: bool = False):
        """Save the model."""
        import os
        import pickle

        if os.path.exists(dir_path) and not overwrite:
            raise FileExistsError(f"{dir_path} exists. Use overwrite=True.")

        os.makedirs(dir_path, exist_ok=True)

        torch.save(self.encoder.state_dict(), os.path.join(dir_path, 'encoder.pt'))
        torch.save(self.decoder.state_dict(), os.path.join(dir_path, 'decoder.pt'))

        config = {
            'n_latent': self.n_latent,
            'n_hidden': self.n_hidden,
            'n_layers': self.n_layers,
            'dropout': self.dropout,
            'batch_key': self.batch_key,
            'gene_names': self._gene_names.tolist(),
        }
        with open(os.path.join(dir_path, 'config.pkl'), 'wb') as f:
            pickle.dump(config, f)

        # Save Z_teacher for reference
        np.save(os.path.join(dir_path, 'Z_teacher.npy'), self._Z_teacher)

        logger.info(f"Model saved to {dir_path}")

    @classmethod
    def load(cls, dir_path: str, adata: Optional[AnnData] = None) -> "Distiller":
        """Load a saved model."""
        import os
        import pickle

        with open(os.path.join(dir_path, 'config.pkl'), 'rb') as f:
            config = pickle.load(f)

        gene_names = np.array(config['gene_names'])
        n_genes = len(gene_names)

        if adata is None:
            adata = AnnData(np.zeros((1, n_genes)))
            adata.var_names = gene_names
            adata.obs['batch'] = ['A']

        instance = cls(
            adata=adata,
            batch_key=config.get('batch_key', 'batch'),
            n_latent=config['n_latent'],
            n_hidden=config['n_hidden'],
            n_layers=config['n_layers'],
            dropout=config['dropout'],
        )

        instance._gene_names = gene_names
        instance._X_input, instance._X_counts, instance._library_size = instance._prepare_input_data(adata)

        instance.encoder = Encoder(
            n_input=n_genes,
            n_latent=config['n_latent'],
            n_hidden=config['n_hidden'],
            n_layers=config['n_layers'],
            dropout=config['dropout'],
        )
        instance.decoder = Decoder(
            n_latent=config['n_latent'],
            n_output=n_genes,
            n_hidden=config['n_hidden'],
            n_layers=config['n_layers'],
            dropout=config['dropout'],
        )

        instance.encoder.load_state_dict(
            torch.load(os.path.join(dir_path, 'encoder.pt'), map_location='cpu', weights_only=True)
        )
        instance.decoder.load_state_dict(
            torch.load(os.path.join(dir_path, 'decoder.pt'), map_location='cpu', weights_only=True)
        )

        instance._Z_teacher = np.load(os.path.join(dir_path, 'Z_teacher.npy'))
        instance.is_trained = True

        logger.info(f"Model loaded from {dir_path}")
        return instance

    def __repr__(self) -> str:
        status = "trained" if self.is_trained else "not trained"
        return f"Distiller(teacher={self.teacher.name}, n_latent={self.n_latent}, {status})"
