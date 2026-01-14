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
    RawWrapper,
)
from benchmarks.utils.runner import run_benchmark_cli

# Import teacher wrapper factory for scDistill variants
import importlib.util
import sys
from pathlib import Path

_teachers_module_path = Path(__file__).parent / "2_Teachers" / "run_benchmark.py"
_spec = importlib.util.spec_from_file_location("teachers_benchmark", _teachers_module_path)
_teachers_module = importlib.util.module_from_spec(_spec)
sys.modules["teachers_benchmark"] = _teachers_module
_spec.loader.exec_module(_teachers_module)
create_scdistill_teacher_wrapper = _teachers_module.create_scdistill_teacher_wrapper


# Available method wrappers
# Note: scgen, scarches, seurat_harmony are excluded due to environment issues
WRAPPERS = {
    # Baseline (no batch correction)
    "raw": RawWrapper,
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
    # scDistill with alternative teachers
    "scdistill_fastmnn": create_scdistill_teacher_wrapper("fastmnn"),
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
