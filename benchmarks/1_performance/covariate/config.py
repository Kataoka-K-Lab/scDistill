"""Covariate benchmark configuration.

This config uses the refactored Distiller API with covariate protection.
All metrics are oriented so that higher values are better (scib standard).
"""
from dataclasses import dataclass, field
from typing import List
from pathlib import Path


@dataclass
class CovariateBenchmarkConfig:
    """Configuration for the covariate benchmarking suite."""

    # Data paths
    simulation_base_dir: Path = field(
        default_factory=lambda: Path(__file__).parent.parent.parent.parent / "simulation" / "results"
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

    # Distiller settings (new refactored API)
    teacher: str = "Harmony"
    covariate_key: str = "condition"  # Protect condition during batch correction
    decoder: str = "ridge"
    normalize: str = "cpm"
    t_latent_method: str = "pretrain"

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

    # scib-metrics settings
    n_neighbors: int = 15
    n_jobs: int = -1  # Use all available cores

    # Caching
    use_cached_models: bool = True
    overwrite_cache: bool = False


# Default config instance
CONFIG = CovariateBenchmarkConfig()


# scib-metrics names (all higher = better)
SCIB_BATCH_METRICS = [
    "Silhouette batch",
    "iLISI",
    "Graph connectivity",
    "kBET",
    "PCR batch",
]

SCIB_BIO_METRICS = [
    "NMI cluster/label",
    "ARI cluster/label",
    "Silhouette label",
    "cLISI",
    "Isolated labels F1",
    "Isolated labels ASW",
]

# DE detection metric names
DE_METRICS = [
    "precision",
    "recall",
    "f1",
    "accuracy",
    "direction_agreement",
]

# Effect size metric names
EFFECT_METRICS = [
    "pearson_r_all",
    "pearson_r_de",
    "spearman_rho_de",
    "mae",
    "rmse",
]
