"""Base configuration class for benchmarks.

Provides a dataclass-based configuration with sensible defaults for
batch correction benchmarking.
"""

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import List, Dict, Any, Optional
import json


@dataclass
class BenchmarkConfigBase:
    """Base configuration for batch correction benchmarks.

    This class provides common configuration options. Subclass it to add
    benchmark-specific options.

    Parameters
    ----------
    data_dir : Path, optional
        Directory containing input data.
    results_dir : Path, optional
        Directory for output results.
    batch_key : str, default="batch"
        Column name for batch labels in adata.obs.
    condition_key : str, default="condition"
        Column name for condition labels (e.g., treatment vs control).
    celltype_key : str, default="celltype"
        Column name for cell type labels.
    sample_key : str, default="sample"
        Column name for sample IDs (for pseudobulk DE).
    max_epochs : int, default=200
        Maximum training epochs for deep learning methods.
    learning_rate : float, default=1e-3
        Learning rate for training.
    early_stopping : bool, default=True
        Enable early stopping.
    patience : int, default=10
        Patience for early stopping.
    n_hidden : int, default=128
        Hidden layer size.
    n_layers : int, default=2
        Number of hidden layers.
    n_latent : int, default=50
        Latent dimension.
    fdr_threshold : float, default=0.05
        FDR threshold for DE detection.
    use_cache : bool, default=True
        Use cached models if available.
    n_jobs : int, default=4
        Number of parallel jobs for metrics computation.
    random_seed : int, default=42
        Random seed for reproducibility.

    Examples
    --------
    >>> config = BenchmarkConfigBase(
    ...     data_dir=Path("data"),
    ...     results_dir=Path("results"),
    ...     max_epochs=100,
    ... )
    >>> config.to_dict()
    {'data_dir': 'data', 'results_dir': 'results', ...}
    """

    # Paths
    data_dir: Optional[Path] = None
    results_dir: Optional[Path] = None

    # Data keys
    batch_key: str = "batch"
    condition_key: str = "condition"
    celltype_key: str = "celltype"
    sample_key: str = "sample"

    # Training
    max_epochs: int = 200
    learning_rate: float = 1e-3
    early_stopping: bool = True
    patience: int = 10

    # Architecture
    n_hidden: int = 128
    n_layers: int = 2
    n_latent: int = 50
    pca_method: str = "standard"  # "standard" or "pearson_residuals"

    # DE detection
    fdr_threshold: float = 0.05
    lfc_threshold: float = 0.20  # Minimum |LFC| for DE calling
    min_cells_per_sample: int = 5

    # Per-celltype DE detection
    run_per_celltype_de: bool = False
    celltype_major_key: str = "celltype_major"  # Column with harmonized cell types
    major_celltypes: List[str] = field(default_factory=lambda: [
        "Monocyte", "CD8_T", "NK", "CD4_T", "B"
    ])
    min_cells_per_celltype: int = 50  # Minimum cells per celltype x condition

    # Caching
    use_cache: bool = True

    # Computation
    n_jobs: int = 4
    random_seed: int = 42
    compute_metrics: bool = True  # scib-metrics computation (enabled by default)
    de_only: bool = False  # Only recompute DE (skip training and scib-metrics)

    # Methods to run (default empty, override in subclass)
    methods: List[str] = field(default_factory=list)

    def __post_init__(self):
        """Convert paths to Path objects."""
        if self.data_dir is not None:
            self.data_dir = Path(self.data_dir)
        if self.results_dir is not None:
            self.results_dir = Path(self.results_dir)

    def get_cache_dir(self, method_name: str) -> Path:
        """Get cache directory for a specific method.

        Parameters
        ----------
        method_name : str
            Name of the method.

        Returns
        -------
        Path
            Cache directory path.
        """
        if self.results_dir is None:
            raise ValueError("results_dir must be set")
        return self.results_dir / "cache" / method_name

    def get_model_cache_dir(self, method_name: str) -> Path:
        """Get model cache directory for a specific method.

        Parameters
        ----------
        method_name : str
            Name of the method.

        Returns
        -------
        Path
            Model cache directory path.
        """
        return self.get_cache_dir(method_name) / "model"

    def get_results_cache_path(self, method_name: str) -> Path:
        """Get results cache path for a specific method.

        Parameters
        ----------
        method_name : str
            Name of the method.

        Returns
        -------
        Path
            Results JSON file path.
        """
        return self.get_cache_dir(method_name) / "results.json"

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary.

        Returns
        -------
        Dict[str, Any]
            Configuration as dictionary.
        """
        d = asdict(self)
        # Convert Path objects to strings
        for key, value in d.items():
            if isinstance(value, Path):
                d[key] = str(value)
        return d

    def to_json(self, path: Path) -> None:
        """Save config to JSON file.

        Parameters
        ----------
        path : Path
            Output file path.
        """
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_json(cls, path: Path) -> "BenchmarkConfigBase":
        """Load config from JSON file.

        Parameters
        ----------
        path : Path
            Input file path.

        Returns
        -------
        BenchmarkConfigBase
            Loaded configuration.
        """
        with open(path) as f:
            data = json.load(f)
        return cls(**data)

    def get_training_config(self) -> Dict[str, Any]:
        """Get training-related configuration for model caching.

        Returns
        -------
        Dict[str, Any]
            Training configuration dictionary.
        """
        return {
            "max_epochs": self.max_epochs,
            "learning_rate": self.learning_rate,
            "n_hidden": self.n_hidden,
            "n_layers": self.n_layers,
            "n_latent": self.n_latent,
            "early_stopping": self.early_stopping,
            "patience": self.patience,
        }


# Metric directions for visualization (True = higher is better)
METRIC_DIRECTIONS = {
    # DE Detection
    "de_precision": True,
    "de_recall": True,
    "de_f1": True,
    "de_accuracy": True,
    "de_direction": True,
    # Latent Space (scib-metrics)
    "batch_correction": True,
    "bio_conservation": True,
    "total": True,
    "silhouette_batch": False,  # Lower = better batch mixing
    "ilisi": True,  # Higher = better batch mixing
    "graph_connectivity": True,
    "nmi": True,
    "ari": True,
    "silhouette_label": True,
    "clisi": False,  # Lower = better label purity
    "condition_asw": True,
    # Effect Size
    "effect_correlation_all": True,
    "effect_correlation_de": True,
    "effect_correlation_non_de": True,
    "effect_mae": False,
    "effect_rmse": False,
}
