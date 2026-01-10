"""
バッチ補正手法の統一ラッパー基底クラス

全ての手法がこのインターフェースを実装することで、
一貫した評価パイプラインを構築できる。
"""

from abc import ABC, abstractmethod
from typing import Optional, Dict, Any
import anndata as ad
import numpy as np
from pathlib import Path


class BatchCorrectionMethod(ABC):
    """バッチ補正手法の基底クラス"""

    def __init__(self, method_name: str, **kwargs):
        """
        Args:
            method_name: 手法名（例: "GraphVI", "scVI", "Seurat-Harmony"）
            **kwargs: 手法固有のハイパーパラメータ
        """
        self.method_name = method_name
        self.hyperparameters = kwargs
        self.model = None
        self.is_trained = False

    @abstractmethod
    def train(
        self,
        adata: ad.AnnData,
        batch_key: str = "batch",
        labels_key: Optional[str] = None,
        **kwargs
    ) -> None:
        """
        モデルを訓練する

        Args:
            adata: 訓練データ（AnnData形式）
            batch_key: バッチ情報のカラム名
            labels_key: 細胞タイプラベルのカラム名（オプション、教師あり手法のみ）
            **kwargs: 手法固有のパラメータ
        """
        pass

    @abstractmethod
    def correct(
        self,
        adata: ad.AnnData,
        **kwargs
    ) -> ad.AnnData:
        """
        バッチ補正を実行する

        Args:
            adata: 補正するデータ
            **kwargs: 手法固有のパラメータ

        Returns:
            補正後のAnnDataオブジェクト
            - 発現行列出力手法: .Xに補正後の発現行列
            - 埋め込み出力手法: .obsm['X_emb']に埋め込み
            - グラフ出力手法: .obsp['connectivities']にグラフ
        """
        pass

    def get_corrected_expression(
        self,
        adata: ad.AnnData,
        **kwargs
    ) -> Optional[np.ndarray]:
        """
        補正後の発現行列を取得する（可能な場合のみ）

        Args:
            adata: 補正後のデータ

        Returns:
            補正後の発現行列、または None（発現行列を出力しない手法の場合）
        """
        if hasattr(adata, 'X') and adata.X is not None:
            return adata.X
        return None

    def get_embedding(
        self,
        adata: ad.AnnData,
        embedding_key: str = "X_emb"
    ) -> Optional[np.ndarray]:
        """
        埋め込みを取得する（可能な場合のみ）

        Args:
            adata: 補正後のデータ
            embedding_key: 埋め込みのキー

        Returns:
            埋め込み行列、または None
        """
        if hasattr(adata, 'obsm') and embedding_key in adata.obsm:
            return adata.obsm[embedding_key]
        return None

    def get_graph(
        self,
        adata: ad.AnnData,
        graph_key: str = "connectivities"
    ) -> Optional[Any]:
        """
        k-NNグラフを取得する（可能な場合のみ）

        Args:
            adata: 補正後のデータ
            graph_key: グラフのキー

        Returns:
            グラフ、または None
        """
        if hasattr(adata, 'obsp') and graph_key in adata.obsp:
            return adata.obsp[graph_key]
        return None

    def save(self, path: Path) -> None:
        """
        モデルを保存する

        Args:
            path: 保存先パス
        """
        raise NotImplementedError(
            f"{self.method_name} does not implement save method"
        )

    @classmethod
    def load(cls, path: Path) -> "BatchCorrectionMethod":
        """
        モデルを読み込む

        Args:
            path: 読み込み元パス

        Returns:
            読み込まれたモデル
        """
        raise NotImplementedError(
            f"{cls.__name__} does not implement load method"
        )

    @property
    def outputs_expression_matrix(self) -> bool:
        """発現行列を出力するかどうか"""
        return True  # デフォルトはTrue、手法ごとにオーバーライド

    @property
    def outputs_embedding(self) -> bool:
        """埋め込みを出力するかどうか"""
        return False  # デフォルトはFalse、手法ごとにオーバーライド

    @property
    def outputs_graph(self) -> bool:
        """グラフを出力するかどうか"""
        return False  # デフォルトはFalse、手法ごとにオーバーライド

    @property
    def requires_labels(self) -> bool:
        """細胞タイプラベルが必要かどうか"""
        return False  # デフォルトはFalse、教師あり手法でオーバーライド

    @property
    def native_space(self) -> str:
        """
        ネイティブな評価空間

        Returns:
            "count", "log", "embedding", "graph" のいずれか
        """
        return "log"  # デフォルトはlog空間、手法ごとにオーバーライド

    def get_info(self) -> Dict[str, Any]:
        """
        手法の情報を取得する

        Returns:
            手法の詳細情報
        """
        return {
            "method_name": self.method_name,
            "hyperparameters": self.hyperparameters,
            "is_trained": self.is_trained,
            "outputs_expression_matrix": self.outputs_expression_matrix,
            "outputs_embedding": self.outputs_embedding,
            "outputs_graph": self.outputs_graph,
            "requires_labels": self.requires_labels,
            "native_space": self.native_space
        }

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"method_name='{self.method_name}', "
            f"is_trained={self.is_trained})"
        )
