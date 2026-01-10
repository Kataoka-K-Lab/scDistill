"""
BBKNNラッパー

BBKNNはグラフベースの手法で、k-NNグラフのみを出力する。
発現行列は変更しないため、DE解析には使用できない。
"""

from typing import Optional
import anndata as ad
import numpy as np
from pathlib import Path
import scanpy as sc

from .base import BatchCorrectionMethod


class BBKNNWrapper(BatchCorrectionMethod):
    """BBKNNのラッパークラス"""

    def __init__(
        self,
        neighbors_within_batch: int = 3,
        n_pcs: int = 50,
        **kwargs
    ):
        """
        Args:
            neighbors_within_batch: バッチ内の近傍数
            n_pcs: 使用するPC数
            **kwargs: その他のハイパーパラメータ
        """
        super().__init__(
            method_name="BBKNN",
            neighbors_within_batch=neighbors_within_batch,
            n_pcs=n_pcs,
            **kwargs
        )
        self.neighbors_within_batch = neighbors_within_batch
        self.n_pcs = n_pcs
        self.pca_result = None

    def train(
        self,
        adata: ad.AnnData,
        batch_key: str = "batch",
        labels_key: Optional[str] = None,
        **kwargs
    ) -> None:
        """
        BBKNNは訓練不要（グラフ構築のみ）

        Args:
            adata: データ
            batch_key: バッチ情報のカラム名
            labels_key: 使用しない
            **kwargs: 追加パラメータ
        """
        # BBKNNは訓練不要
        # PCAを事前計算して保存
        if 'X_pca' not in adata.obsm:
            # n_compsはn_featuresより小さくする必要がある
            n_comps = min(self.n_pcs, adata.shape[1] - 1)
            sc.tl.pca(adata, n_comps=n_comps)

        self.pca_result = adata.obsm['X_pca'].copy()
        self.is_trained = True

    def correct(
        self,
        adata: ad.AnnData,
        batch_key: str = "batch",
        **kwargs
    ) -> ad.AnnData:
        """
        バッチ補正を実行する（k-NNグラフを構築）

        Args:
            adata: 補正するデータ
            batch_key: バッチ情報のカラム名
            **kwargs: 追加パラメータ

        Returns:
            グラフ情報が追加されたAnnDataオブジェクト
            注意: .Xは変更されない（元のデータのまま）
        """
        import bbknn

        # コピーを作成
        adata_corrected = adata.copy()

        # PCAが存在しない場合は計算
        if 'X_pca' not in adata_corrected.obsm:
            if self.pca_result is not None:
                adata_corrected.obsm['X_pca'] = self.pca_result
            else:
                sc.tl.pca(adata_corrected, n_comps=self.n_pcs)

        # BBKNNでグラフを構築
        bbknn.bbknn(
            adata_corrected,
            batch_key=batch_key,
            neighbors_within_batch=self.neighbors_within_batch,
            n_pcs=self.n_pcs,
            **kwargs
        )

        # UMAPを計算（可視化用）
        sc.tl.umap(adata_corrected)

        return adata_corrected

    def get_corrected_expression(
        self,
        adata: ad.AnnData,
        **kwargs
    ) -> Optional[np.ndarray]:
        """
        BBKNNは発現行列を出力しない

        Returns:
            None
        """
        return None

    def get_embedding(
        self,
        adata: ad.AnnData,
        embedding_key: str = "X_umap"
    ) -> Optional[np.ndarray]:
        """
        UMAP埋め込みを取得する

        Args:
            adata: 補正後のデータ
            embedding_key: 埋め込みのキー

        Returns:
            UMAP埋め込み
        """
        if hasattr(adata, 'obsm') and embedding_key in adata.obsm:
            return adata.obsm[embedding_key]

        # PCA埋め込みをフォールバック
        if 'X_pca' in adata.obsm:
            return adata.obsm['X_pca']

        return None

    def get_graph(
        self,
        adata: ad.AnnData,
        graph_key: str = "connectivities"
    ) -> Optional[np.ndarray]:
        """
        k-NNグラフを取得する

        Args:
            adata: 補正後のデータ
            graph_key: グラフのキー

        Returns:
            k-NNグラフ
        """
        return super().get_graph(adata, graph_key)

    @property
    def outputs_expression_matrix(self) -> bool:
        """発現行列を出力しない"""
        return False

    @property
    def outputs_embedding(self) -> bool:
        """埋め込み（UMAP/PCA）を出力する"""
        return True

    @property
    def outputs_graph(self) -> bool:
        """グラフを出力する"""
        return True

    @property
    def requires_labels(self) -> bool:
        """ラベル不要"""
        return False

    @property
    def native_space(self) -> str:
        """グラフ空間で評価"""
        return "graph"
