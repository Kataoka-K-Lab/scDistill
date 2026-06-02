#!/usr/bin/env python
"""Run real data benchmark (COVID PBMC): scDistill vs scVI/scANVI/scDisInFact.

This benchmark compares batch correction methods on real COVID-19 PBMC data
from Wilk (GSE150728) and Stephenson (E-MTAB-10026) datasets.

Usage:
    PYTHONPATH=. uv run python benchmarks/3_RealData/run_benchmark.py \
        --input benchmarks/__depr/v1/3_real_data/data/processed/combined_covid.h5ad \
        --output-dir benchmarks/3_RealData/results/covid \
        --methods scdistill scvi scanvi scdisinfact
"""

import os
import sys

# Force unbuffered stdout/stderr for real-time log and tqdm display
os.environ["PYTHONUNBUFFERED"] = "1"
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

from benchmarks.utils import BenchmarkConfigBase
from benchmarks.utils.methods import (
    scDistillWrapper,
    scVIWrapper,
    scANVIWrapper,
    scDisInFactWrapper,
)
from benchmarks.utils.runner import run_benchmark_cli


# 4 target methods for real data comparison
WRAPPERS = {
    "scdistill": scDistillWrapper,
    # Canonical scDistill variant used by the COVID figures/DE: Pearson-residuals
    # PCA teacher input. Run with --pca-method pearson_residuals so it writes to
    # results/.../scdistill_pearson/.
    "scdistill_pearson": scDistillWrapper,
    "scvi": scVIWrapper,
    "scanvi": scANVIWrapper,
    "scdisinfact": scDisInFactWrapper,
}


class RealDataConfig(BenchmarkConfigBase):
    """Real data benchmark configuration.

    Default keys for COVID PBMC data:
    - batch_key: "study" (Wilk vs Stephenson)
    - condition_key: "condition" (covid vs healthy)
    - celltype_key: "celltype" (original fine-grained labels)
    - celltype_major_key: "celltype_major" (harmonized labels for DE)
    - sample_key: "sample" (individual patient/donor)

    Per-celltype DE is enabled by default for real data analysis.
    """

    def __init__(self, **kwargs):
        # Default keys for COVID PBMC data
        kwargs.setdefault("batch_key", "study")
        kwargs.setdefault("condition_key", "condition")
        kwargs.setdefault("celltype_key", "celltype_major")
        kwargs.setdefault("sample_key", "sample")

        # Enable per-celltype DE by default for real data
        kwargs.setdefault("run_per_celltype_de", True)
        kwargs.setdefault("celltype_major_key", "celltype_major")
        kwargs.setdefault("major_celltypes", ["Monocyte", "CD8_T", "NK", "CD4_T", "B"])

        super().__init__(**kwargs)
        if not self.methods:
            self.methods = ["scdistill", "scvi", "scanvi", "scdisinfact"]


if __name__ == "__main__":
    run_benchmark_cli(
        config_cls=RealDataConfig,
        wrappers=WRAPPERS,
    )
