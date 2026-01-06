"""
scANVIラッパー

scANVIはscVIの拡張で、細胞タイプラベルを使用する教師あり手法。
COUNT空間で評価される。
"""

from typing import Optional
import anndata as ad
import numpy as np
from pathlib import Path

from .base import BatchCorrectionMethod


class scANVIWrapper(BatchCorrectionMethod):
    """scANVIのラッパークラス"""

    def __init__(
        self,
        n_latent: int = 10,
        n_epochs: int = 400,
        early_stopping: bool = True,
        **kwargs
    ):
        """
        Args:
            n_latent: 潜在次元数
            n_epochs: 最大エポック数
            early_stopping: 早期停止を使用するか
            **kwargs: その他のハイパーパラメータ
        """
        super().__init__(
            method_name="scANVI",
            n_latent=n_latent,
            n_epochs=n_epochs,
            early_stopping=early_stopping,
            **kwargs
        )
        self.n_latent = n_latent
        self.n_epochs = n_epochs
        self.early_stopping = early_stopping

    def train(
        self,
        adata: ad.AnnData,
        batch_key: str = "batch",
        labels_key: str = "cell_type",
        unlabeled_category: str = "Unknown",
        **kwargs
    ) -> None:
        """
        scANVIモデルを訓練する

        Args:
            adata: 訓練データ
            batch_key: バッチ情報のカラム名
            labels_key: 細胞タイプラベルのカラム名（必須）
            unlabeled_category: ラベルなしカテゴリの名前
            **kwargs: 追加パラメータ
        """
        import scvi

        # データセットアップ
        scvi.model.SCANVI.setup_anndata(
            adata,
            batch_key=batch_key,
            labels_key=labels_key,
            unlabeled_category=unlabeled_category
        )

        # モデル作成
        self.model = scvi.model.SCANVI(
            adata,
            n_latent=self.n_latent,
            **kwargs
        )

        # 訓練
        self.model.train(
            max_epochs=self.n_epochs,
            early_stopping=self.early_stopping
        )

        self.is_trained = True

    def correct(
        self,
        adata: ad.AnnData,
        **kwargs
    ) -> ad.AnnData:
        """
        バッチ補正を実行する

        Args:
            adata: 補正するデータ
            **kwargs: 追加パラメータ

        Returns:
            補正後のAnnDataオブジェクト（.Xに補正後のCOUNT空間発現行列）
        """
        if not self.is_trained:
            raise RuntimeError("Model must be trained before correction")

        # 補正後の発現行列を取得（library-size normalized, LINEAR scale）
        # NOTE: scANVIのget_normalized_expression()は比率（各細胞で合計1）を返す
        # 公平な比較のため target_sum=1e4 にスケーリング
        corrected_expression = self.model.get_normalized_expression(
            adata,
            return_numpy=True
        )
        # Scale to target_sum=1e4 to match X_original normalization
        TARGET_SUM = 1e4
        corrected_expression = corrected_expression * TARGET_SUM

        # 新しいAnnDataオブジェクトを作成
        adata_corrected = ad.AnnData(
            X=corrected_expression,
            obs=adata.obs.copy(),
            var=adata.var.copy()
        )

        # 潜在表現も保存
        latent = self.model.get_latent_representation(adata)
        adata_corrected.obsm['X_emb'] = latent

        return adata_corrected

    def get_corrected_expression(
        self,
        adata: ad.AnnData,
        **kwargs
    ) -> np.ndarray:
        """
        補正後の発現行列を取得する（COUNT空間）

        Args:
            adata: 補正後のデータ

        Returns:
            補正後の発現行列（COUNT空間、normalized）
        """
        return adata.X

    def save(self, path: Path) -> None:
        """
        モデルを保存する

        Args:
            path: 保存先ディレクトリ
        """
        if not self.is_trained:
            raise RuntimeError("Model must be trained before saving")

        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save(str(path / "scanvi_model"), overwrite=True)

    @classmethod
    def load(cls, path: Path) -> "scANVIWrapper":
        """
        モデルを読み込む

        Args:
            path: 読み込み元ディレクトリ

        Returns:
            読み込まれたモデル
        """
        import scvi

        path = Path(path)
        model = scvi.model.SCANVI.load(str(path / "scanvi_model"))

        # ラッパーインスタンス作成
        wrapper = cls()
        wrapper.model = model
        wrapper.is_trained = True

        return wrapper

    @property
    def outputs_expression_matrix(self) -> bool:
        """発現行列を出力する"""
        return True

    @property
    def outputs_embedding(self) -> bool:
        """埋め込みも出力する"""
        return True

    @property
    def outputs_graph(self) -> bool:
        """グラフは出力しない"""
        return False

    @property
    def requires_labels(self) -> bool:
        """ラベル必要（教師あり）"""
        return True

    @property
    def native_space(self) -> str:
        """COUNT空間で評価"""
        return "count"
