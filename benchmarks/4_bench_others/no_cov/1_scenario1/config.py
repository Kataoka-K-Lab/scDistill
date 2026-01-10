"""Configuration for multi-method benchmark (Scenario 1)."""
from dataclasses import dataclass, field
from typing import List
from pathlib import Path


@dataclass
class BenchmarkConfig:
    """Configuration for the multi-method benchmark."""

    # Paths
    data_path: Path = field(
        default_factory=lambda: Path(__file__).parent.parent.parent.parent
        / "simulation" / "results" / "scenario1" / "data.h5ad"
    )
    results_dir: Path = field(
        default_factory=lambda: Path(__file__).parent / "results"
    )
    wrappers_dir: Path = field(
        default_factory=lambda: Path(__file__).parent.parent / "wrappers"
    )

    # Methods to run (in order)
    # All methods now working
    methods: List[str] = field(
        default_factory=lambda: [
            # Python methods (main env)
            "scdistill",
            "scvi",
            "harmonypy",
            "bbknn",
            "scanvi",       # Requires cell type labels
            # External Python methods
            # "scgen",        # Excluded from benchmark
            "scdisinfact",  # Fixed: Categorical squeeze workaround
            # R methods
            "fastmnn",
            "liger",
        ]
    )

    # Cache settings
    use_cache: bool = True

    # Common data keys
    batch_key: str = "batch"
    condition_key: str = "condition"
    celltype_key: str = "celltype"
    sample_key: str = "sample"

    # Model hyperparameters
    n_latent: int = 10
    n_hidden: int = 128
    n_layers: int = 2
    max_epochs: int = 200

    # DE detection thresholds
    fdr_threshold: float = 0.05
    lfc_threshold: float = 0.25

    # scIB evaluation
    n_jobs: int = 4

    def get_cache_dir(self, method_name: str) -> Path:
        """Get cache directory for a method (contains model/ and results.json)."""
        return self.results_dir / "cache" / method_name.lower()

    def get_model_cache_dir(self, method_name: str) -> Path:
        """Get model cache directory for a method."""
        return self.get_cache_dir(method_name) / "model"

    def get_results_cache_path(self, method_name: str) -> Path:
        """Get results cache file path for a method."""
        return self.get_cache_dir(method_name) / "results.json"

    def cache_exists(self, method_name: str) -> bool:
        """Check if model cache exists for a method."""
        return self.get_model_cache_dir(method_name).exists()

    def results_cache_exists(self, method_name: str) -> bool:
        """Check if results cache exists for a method."""
        return self.get_results_cache_path(method_name).exists()
