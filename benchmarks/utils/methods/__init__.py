"""Method wrappers for batch correction benchmarks.

Each wrapper provides a unified interface for a specific batch correction method.
"""

from .scdistill import scDistillWrapper
from .scvi import scVIWrapper
from .scanvi import scANVIWrapper
from .harmonypy import HarmonypyWrapper
from .bbknn import BBKNNWrapper
from .scgen import scGenWrapper
from .scarches import scArchesWrapper
from .scdisinfact import scDisInFactWrapper
from .seurat_harmony import SeuratHarmonyWrapper
from .fastmnn import fastMNNWrapper
from .liger import LIGERWrapper
from .symphony import SymphonyWrapper
from .raw import RawWrapper

__all__ = [
    # Python-based methods
    "scDistillWrapper",
    "scVIWrapper",
    "scANVIWrapper",
    "HarmonypyWrapper",
    "BBKNNWrapper",
    # Python subprocess-based methods
    "scGenWrapper",
    "scArchesWrapper",
    "scDisInFactWrapper",
    # R-based methods
    "SeuratHarmonyWrapper",
    "fastMNNWrapper",
    "LIGERWrapper",
    "SymphonyWrapper",
    # Baseline
    "RawWrapper",
]
