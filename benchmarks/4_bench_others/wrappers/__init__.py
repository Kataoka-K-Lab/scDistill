"""
バッチ補正手法ラッパーモジュール

全ての手法ラッパーをインポートして使いやすくする。
"""

# 基底クラス
from .base import BatchCorrectionMethod

# Python手法（メイン環境）
from .scvi_wrapper import scVIWrapper
from .scdistill_wrapper import scDistillWrapper
from .scanvi_wrapper import scANVIWrapper
from .bbknn_wrapper import BBKNNWrapper

# Python手法（外部環境）
from .scgen_wrapper import scGenWrapper
from .scarches_wrapper import scArchesWrapper

# Python手法（ローカルパッケージ）
from .scdisinfact_wrapper import scDisInFactWrapper

# Python手法（harmonypy）
from .harmonypy_wrapper import HarmonypyWrapper

# R手法（Rscript経由）
from .seurat_harmony_wrapper import SeuratHarmonyWrapper
from .fastmnn_wrapper import fastMNNWrapper
from .liger_wrapper import LIGERWrapper
from .symphony_wrapper import SymphonyWrapper

__all__ = [
    # 基底クラス
    "BatchCorrectionMethod",

    # Python手法
    "scVIWrapper",
    "scDistillWrapper",
    "scANVIWrapper",
    "BBKNNWrapper",
    "scGenWrapper",
    "scArchesWrapper",
    "scDisInFactWrapper",
    "HarmonypyWrapper",

    # R手法
    "SeuratHarmonyWrapper",
    "fastMNNWrapper",
    "LIGERWrapper",
    "SymphonyWrapper",
]
