"""Benchmark configuration and constants."""
from dataclasses import dataclass, field
from typing import List
from pathlib import Path


@dataclass
class BenchmarkConfig:
    """Configuration for the benchmarking suite."""

    # Data paths
    simulation_base_dir: Path = field(
        default_factory=lambda: Path(__file__).parent.parent.parent / "simulation" / "results"
    )
    output_base_dir: Path = field(
        default_factory=lambda: Path(__file__).parent / "results"
    )
    scenarios: List[str] = field(
        default_factory=lambda: [
            "scenario1",
            "scenario2",
            "scenario3",
            "scenario4",
            "scenario5",
            "scenario6",
        ]
    )

    # Model training
    max_epochs: int = 200
    learning_rate: float = 1e-3
    early_stopping: bool = True
    patience: int = 10
    n_hidden: int = 128
    n_layers_encoder: int = 2
    n_layers_decoder: int = 2

    # DE detection
    lfc_threshold: float = 0.25
    fdr_threshold: float = 0.05
    min_cells_per_sample: int = 5
    de_method: str = "wilcox"

    # Latent space evaluation
    n_neighbors_lisi: int = 30

    # Caching
    use_cached_models: bool = True
    overwrite_cache: bool = False


# Metric directions for visualization (True = higher is better)
METRIC_DIRECTIONS = {
    # DE Detection
    "precision": True,
    "recall": True,
    "f1": True,
    "accuracy": True,
    # Latent Space (scib-metrics)
    "silhouette_batch": False,  # Lower = better batch mixing
    "ilisi": True,  # Higher = better batch mixing
    "graph_connectivity": True,
    "nmi": True,
    "ari": True,
    "silhouette_label": True,
    "clisi": False,  # Lower = better label purity
    # Effect Size
    "effect_correlation_all": True,
    "effect_correlation_de": True,
    "effect_correlation_non_de": True,
    "effect_mae": False,
    "effect_rmse": False,
}
