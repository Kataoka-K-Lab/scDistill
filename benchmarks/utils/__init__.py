"""Generic benchmark utilities for scDistill.

This module provides reusable components for benchmarking batch correction methods:
- Logger: Enhanced logging with timestamps and file output
- Config: Base configuration class for benchmarks
- ModelCache: Generic model caching with config validation
- DataLoader: Data loading and ground truth extraction
- Metrics: Latent space and DE detection evaluation
- WrapperBase: Base class for method wrappers
- Runner: Generic benchmark orchestration
"""

from .logger import setup_logging, get_logger
from .config import BenchmarkConfigBase
from .model_cache import ModelCache
from .data_loader import (
    load_scenario_data,
    get_ground_truth_de,
    prepare_adata,
    prepare_adata_for_scdistill,
)
from .metrics import (
    evaluate_latent_space,
    evaluate_de_detection,
    find_optimal_threshold,
)
from .wrapper_base import BatchCorrectionWrapper
from .methods import scDistillWrapper, scVIWrapper, scANVIWrapper
from .runner import BenchmarkRunner

__all__ = [
    # Logger
    "setup_logging",
    "get_logger",
    # Config
    "BenchmarkConfigBase",
    # Model Cache
    "ModelCache",
    # Data Loader
    "load_scenario_data",
    "get_ground_truth_de",
    "prepare_adata",
    "prepare_adata_for_scdistill",
    # Metrics
    "evaluate_latent_space",
    "evaluate_de_detection",
    "find_optimal_threshold",
    # Wrappers
    "BatchCorrectionWrapper",
    "scDistillWrapper",
    "scVIWrapper",
    "scANVIWrapper",
    # Runner
    "BenchmarkRunner",
]
