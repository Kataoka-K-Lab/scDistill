#!/usr/bin/env python
"""CLI entry point for running batch correction benchmarks."""

import os
import sys

# Force unbuffered stdout/stderr for real-time log and tqdm display
os.environ["PYTHONUNBUFFERED"] = "1"
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

from benchmarks.utils import BenchmarkConfigBase, BenchmarkRunner
from benchmarks.utils.methods import (
    scDistillWrapper,
    scVIWrapper,
    scANVIWrapper,
    HarmonypyWrapper,
    BBKNNWrapper,
    scDisInFactWrapper,
    fastMNNWrapper,
    LIGERWrapper,
    SymphonyWrapper,
)
from benchmarks.utils.runner import run_benchmark_cli


# Available method wrappers
# Note: scgen, scarches, seurat_harmony are excluded due to environment issues
WRAPPERS = {
    # Python-based methods
    "scdistill": scDistillWrapper,
    "scvi": scVIWrapper,
    "scanvi": scANVIWrapper,
    "harmonypy": HarmonypyWrapper,
    "bbknn": BBKNNWrapper,
    # Python subprocess-based methods
    "scdisinfact": scDisInFactWrapper,
    # R-based methods
    "fastmnn": fastMNNWrapper,
    "liger": LIGERWrapper,
    "symphony": SymphonyWrapper,
}


class BenchmarkConfig(BenchmarkConfigBase):
    """Benchmark configuration with default methods."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if not self.methods:
            self.methods = ["scdistill"]


if __name__ == "__main__":
    run_benchmark_cli(
        config_cls=BenchmarkConfig,
        wrappers=WRAPPERS,
    )
