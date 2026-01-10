"""
scDistillラッパー

scDistillはHarmonyを教師として使用する蒸留ベースの手法で、
LOG空間の発現行列と埋め込みを出力する。
"""

from typing import Optional
import anndata as ad
import numpy as np
import scanpy as sc
from pathlib import Path

from .base import BatchCorrectionMethod


class scDistillWrapper(BatchCorrectionMethod):
    """scDistillのラッパークラス"""

    def __init__(
        self,
        n_hidden: int = 128,
        n_layers_encoder: int = 2,
        n_layers_decoder: int = 2,
        n_epochs: int = 200,
        reconstruction_loss: str = "mse",
        **kwargs
    ):
        """
        Args:
            n_hidden: 隠れ層のサイズ
            n_layers_encoder: エンコーダの層数
            n_layers_decoder: デコーダの層数
            n_epochs: エポック数
            reconstruction_loss: 再構成損失 ('mse' or 'zinb')
            **kwargs: その他のハイパーパラメータ
        """
        super().__init__(
            method_name="scDistill",
            n_hidden=n_hidden,
            n_layers_encoder=n_layers_encoder,
            n_layers_decoder=n_layers_decoder,
            n_epochs=n_epochs,
            reconstruction_loss=reconstruction_loss,
            **kwargs
        )
        self.n_hidden = n_hidden
        self.n_layers_encoder = n_layers_encoder
        self.n_layers_decoder = n_layers_decoder
        self.n_epochs = n_epochs
        self.reconstruction_loss = reconstruction_loss
        self.model = None
        self.adata_train = None

    def train(
        self,
        adata: ad.AnnData,
        batch_key: str = "batch",
        labels_key: Optional[str] = None,
        condition_key: Optional[str] = None,
        **kwargs
    ) -> None:
        """
        scDistillモデルを訓練する

        Args:
            adata: 訓練データ（log-normalized）
            batch_key: バッチ情報のカラム名
            labels_key: 使用しない（scDistillは教師なし）
            condition_key: condition情報のカラム名（オプション）
            **kwargs: 追加パラメータ
        """
        import sys
        sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent / "src"))
        from scdistill import Distiller

        # Keep reference to training data
        self.adata_train = adata.copy()

        # Create and train model
        # scDistill expects raw counts and handles normalization internally (CPM + log2)
        # Note: covariate_key enables covariate protection in Teacher (Harmony)
        #       condition_key is used for DE detection (separate purpose)
        self.model = Distiller(
            adata,
            batch_key=batch_key,
            n_hidden=self.n_hidden,
            n_layers_encoder=self.n_layers_encoder,
            n_layers_decoder=self.n_layers_decoder,
            reconstruction_loss=self.reconstruction_loss,
            covariate_key=condition_key,  # Enable covariate protection in Teacher
            condition_key=condition_key,   # Also set for DE detection
            normalize='cpm',  # scDistill handles CPM + log2 internally
        )

        self.model.train(
            max_epochs=self.n_epochs,
            verbose=True,
            **kwargs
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
            補正後のAnnDataオブジェクト（.Xに補正後のLOG空間発現行列）
        """
        if not self.is_trained:
            raise RuntimeError("Model must be trained before correction")

        # Get corrected expression (LOG space)
        corrected_expression = self.model.get_normalized_expression()

        # Get gene names from model
        gene_names = self.model.get_gene_names()

        # Create new AnnData
        adata_corrected = ad.AnnData(
            X=corrected_expression,
            obs=adata.obs.copy(),
        )
        adata_corrected.var_names = gene_names

        # Get latent representation
        latent = self.model.get_latent_representation()
        adata_corrected.obsm['X_emb'] = latent

        return adata_corrected

    def get_corrected_expression(
        self,
        adata: ad.AnnData,
        **kwargs
    ) -> np.ndarray:
        """
        補正後の発現行列を取得する（LOG空間）

        Args:
            adata: 補正後のデータ

        Returns:
            補正後の発現行列（LOG空間）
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
        self.model.save(str(path), overwrite=True)

    @classmethod
    def load(cls, path: Path, adata: Optional[ad.AnnData] = None) -> "scDistillWrapper":
        """
        モデルを読み込む

        Args:
            path: 読み込み元ディレクトリ
            adata: 関連付けるAnnDataオブジェクト

        Returns:
            読み込まれたモデル
        """
        import sys
        sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent / "src"))
        from scdistill import Distiller

        path = Path(path)
        model = Distiller.load(str(path), adata=adata)

        # Create wrapper instance
        wrapper = cls()
        wrapper.model = model
        wrapper.is_trained = True
        wrapper.adata_train = adata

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
        """ラベル不要（教師なし）"""
        return False

    @property
    def native_space(self) -> str:
        """LOG空間で評価"""
        return "log"
