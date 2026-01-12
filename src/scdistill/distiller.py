"""scDistill: Two-phase batch correction via knowledge distillation.

Architecture:
    Phase 1: PCA + Teacher (Harmony) → Z* (batch-corrected teacher signal)
    Phase 2a: Train Encoder: X → Z*
    Phase 2b: Train Decoder: Z* → X (with batch conditioning)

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
    train_encoder,
    train_decoder,
)
from .teachers.base import BaseTeacher
from .teachers import HarmonyTeacher


class Distiller:
    """Two-phase batch correction via knowledge distillation.

    Phase 1: PCA + Teacher (Harmony) to get batch-corrected Z*
    Phase 2: Train Encoder (X → Z*) and Decoder (Z* → X)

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
    pca_method : str, default='standard'
        PCA method: 'standard' (log2CPM+1 → PCA) or 'pearson_residuals'
        (Pearson residuals normalization → PCA, better for count data).
    use_batch_conditioning : bool, default=True
        If True, use conditional decoder that takes batch information as input.
        This allows proper batch correction at inference time by specifying
        target_batch. Recommended for most use cases.
    n_batch_embedding : int, default=10
        Dimension of batch embedding in decoder. Uses nn.Embedding for
        scalability when n_batches is large (atlas integration scenarios).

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

    >>> # Use Pearson Residuals PCA (better for ZINB/count data)
    >>> model = Distiller(adata, batch_key="batch", pca_method="pearson_residuals")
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
        pca_method: Literal["standard", "pearson_residuals"] = "standard",
        use_batch_conditioning: bool = True,
        n_batch_embedding: int = 10,
    ):
        if batch_key not in adata.obs:
            raise ValueError(f"batch_key '{batch_key}' not in adata.obs")

        self.adata = adata
        self.batch_key = batch_key
        self.n_latent = n_latent
        self.n_hidden = n_hidden
        self.n_layers = n_layers
        self.dropout = dropout
        self.pca_method = pca_method
        self.use_batch_conditioning = use_batch_conditioning
        self.n_batch_embedding = n_batch_embedding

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
        """Apply Teacher to get Z*."""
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
            Epochs for encoder training.
        n_epochs_decoder : int, default=100
            Epochs for decoder training.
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

        # === Phase 1: PCA + Teacher (Harmony) ===
        if verbose:
            logger.info("=" * 60)
            logger.info("Phase 1: Computing PCA and applying Teacher")
            logger.info("=" * 60)
            logger.info(f"  PCA method: {self.pca_method}")

        # Compute PCA (standard or Pearson residuals)
        if self.pca_method == "pearson_residuals":
            # Pearson Residuals PCA (better for count data)
            import scanpy as sc
            adata_tmp = self.adata.copy()
            # Ensure we have raw counts
            if 'counts' in adata_tmp.layers:
                adata_tmp.X = adata_tmp.layers['counts']
            # Normalize using Pearson residuals
            sc.experimental.pp.normalize_pearson_residuals(adata_tmp)
            # PCA on Pearson residuals
            sc.pp.pca(adata_tmp, n_comps=self.n_latent, random_state=42)
            Z_pca = adata_tmp.obsm['X_pca']
            var_explained = adata_tmp.uns['pca']['variance_ratio'].sum()
        else:
            # Standard PCA on log2(CPM+1) normalized data
            from sklearn.decomposition import PCA
            X_dense = self._to_dense(self._X_input)
            pca = PCA(n_components=self.n_latent, random_state=42)
            Z_pca = pca.fit_transform(X_dense)
            var_explained = pca.explained_variance_ratio_.sum()

        if verbose:
            logger.info(f"  PCA variance explained: {var_explained:.3f}")
            logger.info(f"  Z_pca shape: {Z_pca.shape}")

        # Apply Teacher (Harmony) to PCA
        if verbose:
            logger.info(f"  Applying {self.teacher.name}...")

        Z_harmony = self._apply_teacher(Z_pca, self._batch_labels, verbose=verbose)

        # Apply per-sample LayerNorm-style normalization to Z_teacher
        # This matches the encoder's LayerNorm output format
        eps = 1e-5
        Z_mean = Z_harmony.mean(axis=1, keepdims=True)
        Z_std = Z_harmony.std(axis=1, keepdims=True)
        self._Z_teacher = (Z_harmony - Z_mean) / (Z_std + eps)

        # Update n_latent to match teacher output dimension
        # Some teachers (Symphony, LIGER) may output different dimensions
        actual_latent_dim = self._Z_teacher.shape[1]
        if actual_latent_dim != self.n_latent:
            if verbose:
                logger.info(f"  Teacher output dim ({actual_latent_dim}) differs from n_latent ({self.n_latent})")
                logger.info(f"  Adjusting n_latent to {actual_latent_dim}")
            self.n_latent = actual_latent_dim

        if verbose:
            logger.info(f"  Z* shape: {self._Z_teacher.shape}")
            logger.info(f"  Z* mean={self._Z_teacher.mean():.4f}, std={self._Z_teacher.std():.4f}")

        # === Phase 2a: Encoder Training ===
        if verbose:
            logger.info("=" * 60)
            logger.info("Phase 2a: Encoder Training (X → Z*)")
            logger.info("=" * 60)

        self.encoder = Encoder(
            n_input=n_genes,
            n_latent=self.n_latent,
            n_hidden=self.n_hidden,
            n_layers=self.n_layers,
            dropout=self.dropout,
        )

        history_encoder = train_encoder(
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

        # === Phase 2b: Decoder Training ===
        if verbose:
            logger.info("=" * 60)
            logger.info("Phase 2b: Decoder Training (Z* → X)")
            logger.info("=" * 60)

        # Create NEW decoder with batch conditioning
        n_batches = len(np.unique(self._batch_labels))
        self.decoder = Decoder(
            n_latent=self.n_latent,
            n_output=n_genes,
            n_hidden=self.n_hidden,
            n_layers=self.n_layers,
            dropout=self.dropout,
            n_batches=n_batches,
            n_batch_embedding=self.n_batch_embedding,
            use_batch_conditioning=self.use_batch_conditioning,
        )

        history_decoder = train_decoder(
            encoder=self.encoder,
            decoder=self.decoder,
            X_norm=self._X_input,
            X_counts=self._X_counts,
            library_size=self._library_size,
            batch_labels=self._batch_labels if self.use_batch_conditioning else None,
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
            'encoder': history_encoder,
            'decoder': history_decoder,
        }
        self.is_trained = True

        if verbose:
            logger.info("=" * 60)
            logger.info("Training Complete!")
            logger.info("=" * 60)
            logger.info(f"  Encoder final loss: {history_encoder['loss'][-1]:.4f}")
            logger.info(f"  Decoder final loss: {history_decoder['loss'][-1]:.4f}")

    def get_teacher_representation(self) -> np.ndarray:
        """Get Z* (Teacher-corrected latent from Phase 1)."""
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
        target_batch: Optional[int] = None,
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
        target_batch : int, optional
            Target batch index for correction. If None, uses first batch (0).
            All cells will be decoded as if they belong to this batch,
            effectively removing batch effects.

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

        # Default target batch
        if target_batch is None:
            target_batch = 0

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

            # Create batch override tensor (all cells use target_batch)
            if self.use_batch_conditioning:
                batch_override = torch.full(
                    (X_tensor.shape[0],), target_batch, dtype=torch.long, device=self.device
                )
            else:
                batch_override = None

            with torch.no_grad():
                Z = self.encoder(X_tensor)
                rho = self.decoder.get_rho(Z, batch=batch_override)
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
        idx: Optional[np.ndarray] = None,
        use_data_variance: bool = True,
    ) -> pd.DataFrame:
        """Bayesian differential expression analysis using MC Dropout.

        Computes log2 fold change (LFC) as: LFC = log2(group1 / group2).
        **group2 is the reference (baseline) group.**

        - Positive LFC: gene is up-regulated in group1 (higher than group2)
        - Negative LFC: gene is down-regulated in group1 (lower than group2)

        Parameters
        ----------
        groupby : str, default="condition"
            Column in adata.obs to group cells.
        group1 : str, optional
            Target group for comparison (numerator in fold change).
            Auto-detected if not provided.
        group2 : str, optional
            Reference/baseline group (denominator in fold change).
            Auto-detected if not provided.
        n_samples : int, default=100
            Number of posterior samples for MC Dropout.
        delta : float, optional
            LFC threshold for DE calling. Auto-estimated via GMM if not provided.
        fdr_threshold : float, default=0.05
            FDR threshold for DE calling.
        batch_size : int, default=512
            Batch size for processing.
        idx : np.ndarray, optional
            Cell indices to use for DE analysis. If None, uses all cells.
            Useful for per-celltype DE analysis.
        use_data_variance : bool, default=True
            If True, incorporate cell-level expression variance into LFC uncertainty.
            This combines model uncertainty (MC Dropout) with data uncertainty
            (cell-to-cell variability), providing more conservative DE calls.
            Recommended for proper FDR control.

        Returns
        -------
        results : pd.DataFrame
            DE results sorted by proba_de (descending). Columns:
            - gene: gene name
            - lfc_mean: mean LFC (log2(group1/group2))
            - lfc_std: standard deviation of LFC (combined model + data uncertainty)
            - lfc_median: median LFC
            - lfc_ci_low, lfc_ci_high: 95% credible interval
            - proba_de: posterior probability of being DE
            - is_de: boolean DE call (FDR-controlled)
            - delta: LFC threshold used
            - scale1, scale2: mean expression rates for each group
            - direction: "up" (group1 > group2), "down" (group1 < group2), or "none"

        Examples
        --------
        >>> # Compare treated vs control (control as reference)
        >>> de_results = model.differential_expression(
        ...     groupby="condition",
        ...     group1="treated",   # numerator
        ...     group2="control",   # denominator (reference)
        ... )
        >>> # Positive LFC means higher in treated than control
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Run train() first.")

        # If idx is provided, subset to those cells
        if idx is not None:
            group_labels = self.adata.obs[groupby].values[idx]
        else:
            group_labels = self.adata.obs[groupby].values
            idx = np.arange(len(self.adata))
        if group1 is None or group2 is None:
            unique_groups = np.unique(group_labels)
            if len(unique_groups) != 2:
                raise ValueError(f"Expected 2 groups, got {len(unique_groups)}")
            group1, group2 = unique_groups[0], unique_groups[1]

        # Create masks within the subset
        mask1 = group_labels == group1
        mask2 = group_labels == group2

        # Get original indices for each group
        indices1 = idx[mask1]
        indices2 = idx[mask2]

        if use_data_variance:
            # New method: incorporate cell-level variance
            lfc_mean, lfc_std, scale1_mean, scale2_mean = self._compute_lfc_with_data_variance(
                indices1, indices2, n_samples, batch_size, target_batch=0
            )
            # Generate pseudo-samples for proba_de calculation
            # Using normal approximation with combined uncertainty
            n_pseudo_samples = 1000
            lfc_samples = np.random.normal(
                loc=lfc_mean,
                scale=lfc_std,
                size=(n_pseudo_samples, len(lfc_mean))
            )
        else:
            # Original method: MC Dropout only
            scales1 = self._sample_posterior_rates(
                indices1, n_samples, batch_size, target_batch=0
            )
            scales2 = self._sample_posterior_rates(
                indices2, n_samples, batch_size, target_batch=0
            )

            # LFC: log2(group1 / group2) - positive = higher in group1
            eps = 1e-8
            lfc_samples = np.log2(scales1 + eps) - np.log2(scales2 + eps)

            lfc_mean = lfc_samples.mean(axis=0)
            lfc_std = lfc_samples.std(axis=0)
            scale1_mean = scales1.mean(axis=0)
            scale2_mean = scales2.mean(axis=0)

        lfc_median = np.median(lfc_samples, axis=0)

        if delta is None:
            delta = self._estimate_delta(lfc_mean)

        is_de_samples = np.abs(lfc_samples) > delta
        proba_de = is_de_samples.mean(axis=0)
        is_de = self._fdr_de_prediction(proba_de, fdr=fdr_threshold)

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

    def _compute_lfc_with_data_variance(
        self,
        indices1: np.ndarray,
        indices2: np.ndarray,
        n_samples: int,
        batch_size: int,
        target_batch: int = 0,
    ) -> tuple:
        """Compute LFC with combined model and data variance.

        Uses delta method to propagate cell-level variance to LFC uncertainty:
        Var(log2(μ1/μ2)) ≈ Var(μ1)/(μ1²·ln²2) + Var(μ2)/(μ2²·ln²2)

        Parameters
        ----------
        indices1 : np.ndarray
            Cell indices for group 1.
        indices2 : np.ndarray
            Cell indices for group 2.
        n_samples : int
            Number of MC Dropout samples.
        batch_size : int
            Batch size for processing.
        target_batch : int
            Target batch for correction.

        Returns
        -------
        lfc_mean : np.ndarray
            Mean LFC for each gene.
        lfc_std : np.ndarray
            Combined uncertainty (model + data) for each gene.
        scale1_mean : np.ndarray
            Mean expression rate for group 1.
        scale2_mean : np.ndarray
            Mean expression rate for group 2.
        """
        # Get cell-level rates for both groups
        rates1_samples = self._sample_cell_level_rates(
            indices1, n_samples, batch_size, target_batch
        )  # (n_samples, n_cells1, n_genes)
        rates2_samples = self._sample_cell_level_rates(
            indices2, n_samples, batch_size, target_batch
        )  # (n_samples, n_cells2, n_genes)

        # Compute per-sample group means
        mean1_samples = rates1_samples.mean(axis=1)  # (n_samples, n_genes)
        mean2_samples = rates2_samples.mean(axis=1)  # (n_samples, n_genes)

        # Model uncertainty: variance across MC samples
        model_var1 = mean1_samples.var(axis=0)  # (n_genes,)
        model_var2 = mean2_samples.var(axis=0)  # (n_genes,)

        # Data uncertainty: mean of within-group variance across samples
        # For each sample, compute variance across cells, then average
        data_var1 = rates1_samples.var(axis=1).mean(axis=0)  # (n_genes,)
        data_var2 = rates2_samples.var(axis=1).mean(axis=0)  # (n_genes,)

        # Total variance for each group's mean estimate
        # Var(sample mean) = Var(population) / n + model_var
        n1, n2 = len(indices1), len(indices2)
        total_var1 = data_var1 / n1 + model_var1  # (n_genes,)
        total_var2 = data_var2 / n2 + model_var2  # (n_genes,)

        # Group means (averaged across MC samples)
        scale1_mean = mean1_samples.mean(axis=0)  # (n_genes,)
        scale2_mean = mean2_samples.mean(axis=0)  # (n_genes,)

        # LFC mean
        eps = 1e-8
        lfc_mean = np.log2(scale1_mean + eps) - np.log2(scale2_mean + eps)

        # LFC variance using delta method
        # Var(log2(μ)) ≈ Var(μ) / (μ² · ln²(2))
        ln2_sq = np.log(2) ** 2
        lfc_var = (
            total_var1 / ((scale1_mean + eps) ** 2 * ln2_sq)
            + total_var2 / ((scale2_mean + eps) ** 2 * ln2_sq)
        )
        lfc_std = np.sqrt(lfc_var)

        return lfc_mean, lfc_std, scale1_mean, scale2_mean

    def _sample_cell_level_rates(
        self,
        indices: np.ndarray,
        n_samples: int,
        batch_size: int,
        target_batch: int = 0,
    ) -> np.ndarray:
        """Sample cell-level expression rates using MC Dropout.

        Parameters
        ----------
        indices : np.ndarray
            Cell indices to sample.
        n_samples : int
            Number of MC Dropout samples.
        batch_size : int
            Batch size for processing.
        target_batch : int
            Target batch for correction.

        Returns
        -------
        rates : np.ndarray
            Cell-level rates (n_samples, n_cells, n_genes).
        """
        self.encoder.to(self.device)
        self.decoder.to(self.device)

        # Enable dropout for MC sampling
        self.encoder.train()
        self.decoder.train()

        X_subset = self._X_input[indices]
        n_cells = len(indices)
        n_genes = self._X_input.shape[1]

        all_rates = np.zeros((n_samples, n_cells, n_genes), dtype=np.float32)

        for s in range(n_samples):
            cell_rates = []

            for i in range(0, n_cells, batch_size):
                end_idx = min(i + batch_size, n_cells)
                X_batch = self._to_dense(X_subset[i:end_idx])
                X_tensor = torch.FloatTensor(X_batch).to(self.device)

                # Create batch override tensor
                if self.use_batch_conditioning:
                    batch_override = torch.full(
                        (X_tensor.shape[0],), target_batch, dtype=torch.long, device=self.device
                    )
                else:
                    batch_override = None

                with torch.no_grad():
                    z = self.encoder(X_tensor)
                    rho = self.decoder.get_rho(z, batch=batch_override)

                cell_rates.append(rho.cpu().numpy())

            all_rates[s] = np.vstack(cell_rates)

        self.encoder.eval()
        self.decoder.eval()

        return all_rates

    def _sample_posterior_rates(
        self,
        indices: np.ndarray,
        n_samples: int,
        batch_size: int,
        target_batch: Optional[int] = None,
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
        target_batch : int, optional
            Target batch index for correction. If None, uses first batch (0).
            All cells will be decoded as if they belong to this batch.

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

        # Default target batch
        if target_batch is None:
            target_batch = 0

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

                # Create batch override tensor (all cells use target_batch)
                if self.use_batch_conditioning:
                    batch_override = torch.full(
                        (X_tensor.shape[0],), target_batch, dtype=torch.long, device=self.device
                    )
                else:
                    batch_override = None

                with torch.no_grad():
                    z = self.encoder(X_tensor)
                    rho = self.decoder.get_rho(z, batch=batch_override)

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
            'pca_method': self.pca_method,
            'use_batch_conditioning': self.use_batch_conditioning,
            'n_batch_embedding': self.n_batch_embedding,
            'n_batches': len(np.unique(self._batch_labels)) if self._batch_labels is not None else 1,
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

        # Get batch conditioning settings (default False for backwards compatibility)
        use_batch_conditioning = config.get('use_batch_conditioning', False)
        n_batch_embedding = config.get('n_batch_embedding', 10)
        n_batches = config.get('n_batches', 1)

        instance = cls(
            adata=adata,
            batch_key=config.get('batch_key', 'batch'),
            n_latent=config['n_latent'],
            n_hidden=config['n_hidden'],
            n_layers=config['n_layers'],
            dropout=config['dropout'],
            pca_method=config.get('pca_method', 'standard'),
            use_batch_conditioning=use_batch_conditioning,
            n_batch_embedding=n_batch_embedding,
        )

        instance._gene_names = gene_names
        instance._X_input, instance._X_counts, instance._library_size = instance._prepare_input_data(adata)
        instance._batch_labels = pd.Categorical(adata.obs[config.get('batch_key', 'batch')]).codes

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
            n_batches=n_batches,
            n_batch_embedding=n_batch_embedding,
            use_batch_conditioning=use_batch_conditioning,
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
