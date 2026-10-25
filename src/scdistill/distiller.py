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
>>> Z_teacher = model.latent.teacher
>>> Z_student = model.latent.student
>>> X_corrected = model.corrected_expression(
...     condition_key="condition", sample_key="sample"
... )
>>> genes = model.gene_names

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
from typing import Optional, Literal, List, Union, TYPE_CHECKING
from anndata import AnnData

if TYPE_CHECKING:
    from .de import PseudobulkConfig
    from .cache import CacheConfig

from .nn.encoder import Encoder

logger = logging.getLogger(__name__)
from .nn.decoder import Decoder
from .nn.training import (
    get_device,
    train_encoder,
    train_decoder,
)
from .nn.inference import (
    get_corrected_expression as _get_corrected_expression,
    _to_dense,
    _validate_sample_metadata,
)
from .teachers.base import BaseTeacher
from .teachers import HarmonyTeacher


class LatentRepresentation:
    """Container for latent representations.

    Provides access to teacher and student latent representations
    via property accessors.

    Attributes
    ----------
    teacher : np.ndarray
        Teacher's batch-corrected latent representation Z* (from Harmony).
    student : np.ndarray
        Student encoder's latent representation Z.

    Examples
    --------
    >>> model.train()
    >>> Z_teacher = model.latent.teacher
    >>> Z_student = model.latent.student
    """

    def __init__(self, distiller: "Distiller"):
        self._distiller = distiller

    @property
    def teacher(self) -> np.ndarray:
        """Teacher's batch-corrected latent representation Z*.

        Returns
        -------
        Z_teacher : np.ndarray
            Latent representation from teacher (N, n_latent).
        """
        if self._distiller._Z_teacher is None:
            raise ValueError("Model not trained. Run train() first.")
        return self._distiller._Z_teacher.copy()

    @property
    def student(self) -> np.ndarray:
        """Student encoder's latent representation Z.

        Returns
        -------
        Z_student : np.ndarray
            Latent representation from encoder (N, n_latent).
        """
        return self._compute(batch_size=2048)

    def _compute(self, batch_size: int = 2048) -> np.ndarray:
        """Compute student encoder's latent representation.

        Parameters
        ----------
        batch_size : int, default=2048
            Batch size for inference.

        Returns
        -------
        Z : np.ndarray
            Latent representation (n_cells, n_latent).
        """
        d = self._distiller
        if not d.is_trained:
            raise ValueError("Model not trained. Run train() first.")

        d.encoder.to(d.device)
        d.encoder.eval()

        X_input = d._X_input
        n_cells = X_input.shape[0]
        use_cuda = d.device != "cpu"

        result = np.empty((n_cells, d.n_latent), dtype=np.float32)

        with torch.inference_mode():
            for i in range(0, n_cells, batch_size):
                end_idx = min(i + batch_size, n_cells)
                X_batch = d._to_dense(X_input[i:end_idx])
                X_tensor = torch.from_numpy(np.asarray(X_batch, dtype=np.float32))
                X_tensor = X_tensor.to(d.device, non_blocking=use_cuda)
                Z_batch = d.encoder(X_tensor)
                result[i:end_idx] = Z_batch.cpu().numpy()

        return result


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

        # Lazy-initialized latent representation container
        self._latent_repr: Optional[LatentRepresentation] = None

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
        return _to_dense(X)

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
        cache_config: Optional["CacheConfig"] = None,
    ) -> "Distiller":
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
        cache_config : CacheConfig, optional
            Configuration for checkpoint caching. If provided, saves model
            checkpoints at specified intervals during training.
            Example: CacheConfig(cache_dir="./checkpoints", save_every_n_epochs=10)

        Returns
        -------
        self : Distiller
            Returns self to enable method chaining (e.g., model.train().save()).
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
        import time as _time
        _t_teacher_start = _time.perf_counter()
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

        # Record Phase 1 (PCA + teacher) wall time so callers can isolate the
        # student-only training time (e.g. scalability benchmarks).
        self._teacher_time_s = _time.perf_counter() - _t_teacher_start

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

        # Create cache config for encoder phase
        encoder_cache_config = None
        if cache_config is not None:
            from dataclasses import replace
            encoder_cache_config = replace(cache_config, _phase='encoder')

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
            cache_config=encoder_cache_config,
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

        # Create cache config for decoder phase
        decoder_cache_config = None
        if cache_config is not None:
            from dataclasses import replace
            decoder_cache_config = replace(cache_config, _phase='decoder')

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
            cache_config=decoder_cache_config,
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

        return self

    @property
    def latent(self) -> LatentRepresentation:
        """Access latent representations.

        Returns
        -------
        LatentRepresentation
            Container with `.teacher` and `.student` properties.

        Examples
        --------
        >>> model.train()
        >>> Z_teacher = model.latent.teacher
        >>> Z_student = model.latent.student
        """
        if self._latent_repr is None:
            self._latent_repr = LatentRepresentation(self)
        return self._latent_repr

    def corrected_expression(
        self,
        cell_idx: Optional[np.ndarray] = None,
        genes: Optional[List[str]] = None,
        batch_size: int = 2048,
        condition_key: Optional[str] = None,
        sample_key: Optional[str] = None,
    ) -> np.ndarray:
        """Batch-correct expression while retaining observed gene-level signal.

        The student-predicted translation from the observed batch to the
        average batch prediction is applied to the observed log2(CPM+1)
        expression for every design. Rows are then normalized back to the CPM
        simplex. Both ``condition_key`` and ``sample_key`` are required to
        validate the design metadata; overlap does not change the correction.

        Parameters
        ----------
        cell_idx : np.ndarray, optional
            Indices of cells to process.
        genes : list of str, optional
            Gene names to return. Default is all genes.
        batch_size : int, default=2048
            Batch size for inference.
        condition_key : str
            Required observation column identifying biological conditions.
        sample_key : str
            Required observation column identifying biological samples.

        Returns
        -------
        X_corrected : np.ndarray
            Batch-corrected expression in log2(CPM+1) scale.
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Run train() first.")
        if condition_key is None or sample_key is None:
            raise ValueError(
                "condition_key and sample_key are required to assess "
                "the experiment design"
            )
        if condition_key not in self.adata.obs:
            raise KeyError(f"condition_key {condition_key!r} is not in adata.obs")
        if sample_key not in self.adata.obs:
            raise KeyError(f"sample_key {sample_key!r} is not in adata.obs")

        X_input = self._X_input
        batch_labels = self._batch_labels
        sample_labels = self.adata.obs[sample_key].to_numpy()
        condition_labels = self.adata.obs[condition_key].to_numpy()
        if cell_idx is not None:
            selected = np.asarray(cell_idx)
            if selected.dtype == bool:
                if selected.shape != (len(self.adata),):
                    raise ValueError("cell_idx boolean mask must have one entry per cell")
                selected = np.flatnonzero(selected)
            else:
                selected = selected.astype(int)
            if np.any(selected < 0) or np.any(selected >= len(self.adata)):
                raise IndexError("cell_idx contains an out-of-range cell index")
            # Validate the full design even when only a cell subset is
            # requested, then run inference on the requested cells only.
            _validate_sample_metadata(
                batch_labels, sample_labels, condition_labels, len(self.adata)
            )
            X_input = X_input[selected]
            batch_labels = batch_labels[selected]
            sample_labels = sample_labels[selected]
            condition_labels = condition_labels[selected]

        # Call inference function
        result = _get_corrected_expression(
            encoder=self.encoder,
            decoder=self.decoder,
            X_input=X_input,
            device=self.device,
            batch_size=batch_size,
            batch_labels=batch_labels,
            sample_labels=sample_labels,
            condition_labels=condition_labels,
        )

        # Filter genes if requested
        if genes is not None:
            gene_idx = [np.where(self._gene_names == g)[0][0] for g in genes if g in self._gene_names]
            result = result[:, gene_idx]

        return result

    @property
    def gene_names(self) -> np.ndarray:
        """Gene names from training data.

        Returns
        -------
        gene_names : np.ndarray
            Array of gene names.
        """
        if self._gene_names is None:
            raise ValueError("Model not prepared. Run train() first.")
        return self._gene_names.copy()

    def differential_expression(
        self,
        groupby: str,
        group1: str,
        group2: str,
        sample_key: Optional[str] = None,
        how: Optional["PseudobulkConfig"] = None,
        fdr_threshold: float = 0.05,
        idx: Optional[np.ndarray] = None,
        mode: str = "bayesian",
    ) -> pd.DataFrame:
        """Differential expression analysis on corrected expression.

        Wrapper around scdistill.de.differential_expression. Both modes compare
        independent sample-level profiles and apply Benjamini-Hochberg FDR.

        ``mode='bayesian'`` (the default) blends decoder-predicted and
        condition-adjusted sample-level batch shifts with empirical-Bayes
        weights over the cells selected for this comparison. If the selected
        cells contain only one batch, it retains observed expression because
        no between-batch contrast is available. When multiple batches are
        present but batch and condition are not separately estimable, it
        retains the decoder's sample-level shifts. It then rounds reconstructed
        expected count sums and fits DESeq2. ``mode='wilcoxon'`` uses the
        standard decoder correction and tests sample means of corrected
        log2(CPM+1).

        Parameters
        ----------
        groupby : str
            Column in adata.obs to group cells.
        group1 : str
            Target group (numerator in fold change).
        group2 : str
            Reference group (denominator in fold change).
        sample_key : str
            Column for sample/donor IDs. Required for sample-level DE.
        how : PseudobulkConfig, optional
            DE configuration. If None, uses PseudobulkConfig().
        fdr_threshold : float, default=0.05
            FDR threshold for DE calling.
        idx : np.ndarray, optional
            Cell indices subset. If None, uses all cells.
        mode : {'bayesian', 'wilcoxon'}, default='bayesian'
            Correction and sample-profile construction used before the test.

        Returns
        -------
        pd.DataFrame
            DE results: gene, lfc, lfc_std, pval, fdr, is_de, direction.

        Examples
        --------
        >>> de_results = model.differential_expression(
        ...     groupby="condition",
        ...     group1="treated",
        ...     group2="control",
        ...     sample_key="patient_id",
        ... )
        >>> wilcoxon_results = model.differential_expression(
        ...     groupby="condition",
        ...     group1="treated",
        ...     group2="control",
        ...     sample_key="patient_id",
        ...     mode="wilcoxon",
        ... )
        """
        from scdistill.de import differential_expression as de_func
        from scdistill.de import PseudobulkConfig

        if not self.is_trained:
            raise ValueError("Model not trained. Run train() first.")

        # Get cell indices
        if idx is None:
            idx = np.arange(len(self.adata))

        # Get group labels
        group_labels = self.adata.obs[groupby].values[idx]

        # Get indices for each group
        mask1 = group_labels == group1
        mask2 = group_labels == group2
        idx1 = idx[mask1]
        idx2 = idx[mask2]

        # Build config object
        if how is None:
            config = PseudobulkConfig()
        elif isinstance(how, PseudobulkConfig):
            config = how
        else:
            raise TypeError(
                f"how must be a PseudobulkConfig or None. Got {type(how).__name__}"
            )

        # Sample labels are required for sample-level DE
        if sample_key is None:
            raise ValueError("sample_key is required for sample-level DE")
        sample_labels = self.adata.obs[sample_key].values

        # Call de.differential_expression
        return de_func(
            idx1=idx1,
            idx2=idx2,
            gene_names=self._gene_names,
            encoder=self.encoder,
            decoder=self.decoder,
            X_input=self._X_input,
            sample_labels=sample_labels,
            how=config,
            fdr_threshold=fdr_threshold,
            device=self.device,
            batch_labels=self._batch_labels,
            condition_labels=self.adata.obs[groupby].to_numpy(),
            library_size=self._library_size,
            mode=mode,
        )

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
