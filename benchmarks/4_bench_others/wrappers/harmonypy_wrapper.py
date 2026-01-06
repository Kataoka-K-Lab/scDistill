"""
Harmonypyラッパー

harmonypy（Pythonネイティブ実装）を使用したバッチ補正。
PCA埋め込みに対してHarmonyアルゴリズムを適用する。
埋め込み空間で評価される。
"""

from typing import Optional
import anndata as ad
import numpy as np
import scanpy as sc
import harmonypy

from .base import BatchCorrectionMethod


class HarmonypyWrapper(BatchCorrectionMethod):
    """harmonypy（Pythonネイティブ）のラッパークラス"""

    def __init__(
        self,
        n_pcs: int = 50,
        theta: float = 2.0,
        max_iter_harmony: int = 10,
        **kwargs
    ):
        """
        Args:
            n_pcs: PCAの次元数
            theta: Harmonyのダイバーシティペナルティパラメータ
            max_iter_harmony: Harmonyの最大イテレーション数
            **kwargs: その他のパラメータ
        """
        super().__init__(
            method_name="Harmonypy",
            n_pcs=n_pcs,
            theta=theta,
            max_iter_harmony=max_iter_harmony,
            **kwargs
        )
        self.n_pcs = n_pcs
        self.theta = theta
        self.max_iter_harmony = max_iter_harmony
        self.harmony_result = None
        self.adata_train = None

    def train(
        self,
        adata: ad.AnnData,
        batch_key: str = "batch",
        labels_key: Optional[str] = None,
        **kwargs
    ) -> None:
        """
        Harmonyを実行する

        Args:
            adata: 訓練データ（log-normalized）
            batch_key: バッチ情報のカラム名
            labels_key: 使用しない
            **kwargs: 追加パラメータ
        """
        # データをコピーして保存
        self.adata_train = adata.copy()
        self.batch_key = batch_key

        # PCA計算（HVG選択なし、全遺伝子使用）
        # 既にPCAがある場合はそれを使用
        if 'X_pca' not in self.adata_train.obsm:
            sc.pp.pca(self.adata_train, n_comps=min(self.n_pcs, adata.n_vars - 1, adata.n_obs - 1))

        # PCA結果を取得
        pca_result = self.adata_train.obsm['X_pca']
        batch_labels = self.adata_train.obs[batch_key].values

        # Harmony実行
        self.harmony_result = harmonypy.run_harmony(
            pca_result,
            self.adata_train.obs,
            batch_key,
            theta=self.theta,
            max_iter_harmony=self.max_iter_harmony
        )

        self.is_trained = True

    def correct(
        self,
        adata: ad.AnnData,
        **kwargs
    ) -> ad.AnnData:
        """
        Harmony補正後のデータを返す

        Args:
            adata: 元のデータ
            **kwargs: 追加パラメータ

        Returns:
            補正後のAnnDataオブジェクト（.obsm['X_emb']にHarmony補正済み埋め込み）
        """
        if not self.is_trained:
            raise RuntimeError("Model must be trained before correction")

        # 新しいAnnDataを作成
        adata_corrected = adata.copy()

        # Harmony補正済み埋め込みを保存
        adata_corrected.obsm['X_emb'] = self.harmony_result.Z_corr.T

        return adata_corrected

    def get_corrected_expression(
        self,
        adata: ad.AnnData,
        **kwargs
    ) -> Optional[np.ndarray]:
        """
        Harmonyは発現行列を直接補正しない（埋め込みのみ）

        Args:
            adata: 補正後のデータ

        Returns:
            None（発現行列は出力しない）
        """
        return None

    def get_embedding(
        self,
        adata: ad.AnnData,
        embedding_key: str = "X_emb"
    ) -> Optional[np.ndarray]:
        """
        埋め込みを取得する

        Args:
            adata: 補正後のデータ
            embedding_key: 埋め込みのキー

        Returns:
            埋め込み
        """
        if hasattr(adata, 'obsm') and embedding_key in adata.obsm:
            return adata.obsm[embedding_key]
        return None

    @property
    def outputs_expression_matrix(self) -> bool:
        """発現行列は出力しない（埋め込みのみ）"""
        return False

    @property
    def outputs_embedding(self) -> bool:
        """埋め込みを出力する"""
        return True

    @property
    def outputs_graph(self) -> bool:
        """グラフは出力しない"""
        return False

    @property
    def requires_labels(self) -> bool:
        """ラベル不要"""
        return False

    @property
    def native_space(self) -> str:
        """埋め込み空間で評価"""
        return "embedding"
