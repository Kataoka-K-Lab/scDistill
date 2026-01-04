"""Benchmark configuration for scDistill vs scVI comparison."""
from dataclasses import dataclass, field
from typing import List
from pathlib import Path


@dataclass
class ComparisonConfig:
    """Configuration for the comparison benchmark suite."""

    # Data paths
    simulation_base_dir: Path = field(
        default_factory=lambda: Path(__file__).parent.parent.parent / "simulation" / "results"
    )
    output_base_dir: Path = field(
        default_factory=lambda: Path(__file__).parent / "results"
    )
    scdistill_cache_dir: Path = field(
        default_factory=lambda: Path(__file__).parent.parent / "1_performance" / "results" / "cached_models"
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

    # scVI training
    scvi_max_epochs: int = 200
    scvi_n_latent: int = 10
    scvi_n_hidden: int = 128
    scvi_n_layers: int = 2

    # scDistill training (should match 1_performance config)
    scdistill_max_epochs: int = 200
    scdistill_learning_rate: float = 1e-3
    scdistill_n_hidden: int = 128
    scdistill_n_layers_encoder: int = 2
    scdistill_n_layers_decoder: int = 2

    # DE detection
    fdr_threshold: float = 0.05
    de_method: str = "wilcox"

    # Caching
    use_cached_models: bool = True
