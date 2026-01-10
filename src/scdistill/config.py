"""Configuration classes for scDistill.

This module provides dataclass-based configuration for cleaner API.

Usage
-----
# Simple usage (recommended defaults)
>>> model = Distiller(adata, batch_key="batch")

# With config object
>>> config = DistillerConfig(
...     teacher="Harmony",
...     covariate_key="age",
...     n_latent=50,
... )
>>> model = Distiller(adata, batch_key="batch", config=config)
"""

from dataclasses import dataclass, field
from typing import Optional, Union, Literal, List
import warnings


@dataclass
class DistillerConfig:
    """Configuration for Distiller model.

    Groups all model parameters into a single configuration object
    for cleaner initialization and better discoverability.

    Parameters
    ----------
    teacher : str, default="Harmony"
        Teacher method for batch correction. Options:
        - "Harmony": HarmonyTeacher (default, recommended)
        - "ComBat": CombatTeacher
        - "Scanorama": ScanoramaTeacher
        Or pass a BaseTeacher instance directly to Distiller.

    covariate_key : str, optional
        Key in adata.obs for covariate to protect (e.g., "age", "condition").
        When specified, the teacher will preserve this biological signal.

    covariate_keys : list of str, optional
        List of covariate keys to protect. Alternative to covariate_key
        for protecting multiple covariates.

    n_latent : int, default=50
        Latent space dimension. Matches PCA components.

    n_hidden : int, default=128
        Hidden layer size in MLP encoder/decoder.

    n_layers_encoder : int, default=2
        Number of layers in encoder MLP.

    n_layers_decoder : int, default=2
        Number of layers in decoder MLP.

    dropout_rate : float, default=0.1
        Dropout rate for encoder.

    reconstruction_loss : str, default="mse"
        Reconstruction loss type:
        - "mse": Mean squared error (default, for log-normalized data)
        - "nb": Negative binomial (for count data)
        - "zinb": Zero-inflated NB (requires 2-stage training)

    decoder : str, default="ridge"
        Decoder type:
        - "ridge": Ridge regression decoder (default, recommended)
        - "mlp": MLP decoder

    normalize : str, default="cpm"
        Normalization method:
        - "cpm": CPM + log2 (default)
        - "log1p": Assume data is already log-normalized

    t_latent_method : str, default="pretrain"
        Teacher latent space method:
        - "pretrain": Use pre-trained covariate-preserving encoder
        - "pca": Standard PCA

    use_layernorm : bool, default=True
        Use LayerNorm at encoder output.

    Examples
    --------
    >>> # Default config (recommended)
    >>> config = DistillerConfig()
    >>>
    >>> # With covariate protection
    >>> config = DistillerConfig(
    ...     teacher="Harmony",
    ...     covariate_key="age",
    ... )
    >>>
    >>> # For sparse count data
    >>> config = DistillerConfig(
    ...     reconstruction_loss="nb",
    ...     normalize="cpm",
    ... )
    """

    # Teacher settings
    teacher: str = "Harmony"
    covariate_key: Optional[str] = None
    covariate_keys: Optional[List[str]] = None

    # Architecture
    n_latent: int = 50
    n_hidden: int = 128
    n_layers_encoder: int = 2
    n_layers_decoder: int = 2
    dropout_rate: float = 0.1

    # Reconstruction
    reconstruction_loss: Literal["mse", "nb", "zinb"] = "mse"
    decoder: Literal["mlp", "ridge"] = "ridge"

    # Normalization
    normalize: Literal["log1p", "cpm"] = "cpm"
    t_latent_method: Literal["pca", "pretrain"] = "pretrain"

    # Other
    use_layernorm: bool = True

    def __post_init__(self):
        """Validate configuration."""
        # Handle covariate_key / covariate_keys consistency
        if self.covariate_key is not None and self.covariate_keys is not None:
            warnings.warn(
                "Both covariate_key and covariate_keys specified. "
                "Using covariate_keys.",
                UserWarning,
            )
        elif self.covariate_key is not None:
            # Convert single key to list for internal use
            self._covariate_keys_resolved = [self.covariate_key]
        elif self.covariate_keys is not None:
            self._covariate_keys_resolved = self.covariate_keys
        else:
            self._covariate_keys_resolved = None

    def get_covariate_keys(self) -> Optional[List[str]]:
        """Get resolved covariate keys as a list."""
        return self._covariate_keys_resolved


@dataclass
class SubsampleConfig:
    """Configuration for subsampling.

    Parameters
    ----------
    enabled : bool, default=False
        Whether to subsample cells for training.

    n_cells : int, optional
        Number of cells to use. If None, uses ratio.

    ratio : float, default=0.1
        Fraction of cells to use if n_cells is None.

    method : str, default="geosketch"
        Subsampling method:
        - "geosketch": Geometric sketching (recommended)
        - "kmeans_medoid": K-means medoid selection

    celltype_key : str, default="cell_type"
        Key in adata.obs for cell type (used for stratification).

    condition_key : str, optional
        Key for continuous condition to stratify by.

    condition_bins : int, default=6
        Number of bins for continuous condition.
    """

    enabled: bool = False
    n_cells: Optional[int] = None
    ratio: float = 0.1
    method: Literal["geosketch", "kmeans_medoid"] = "geosketch"
    celltype_key: str = "cell_type"
    condition_key: Optional[str] = None
    condition_bins: int = 6


@dataclass
class TrainingConfig:
    """Configuration for training.

    Parameters
    ----------
    max_epochs : int, default=200
        Maximum training epochs.

    lr : float, default=1e-3
        Learning rate.

    lambda_cosine : float, default=2.0
        Cosine similarity loss weight.

    lambda_corr : float, default=1.0
        Gene correlation loss weight.

    early_stopping : bool, default=True
        Enable early stopping.

    patience : int, default=10
        Early stopping patience (epochs without improvement).
    """

    max_epochs: int = 200
    lr: float = 1e-3
    lambda_cosine: float = 2.0
    lambda_corr: float = 1.0
    early_stopping: bool = True
    patience: int = 10
