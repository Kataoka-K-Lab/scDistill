"""
scArchesラッパー

scArchesはtransfer learningベースの手法。TRVAEを使用。
外部環境で実行するため、subprocess経由で呼び出す。
主に埋め込み(latent representation)を提供。
"""

from typing import Optional
import anndata as ad
import numpy as np
from pathlib import Path
import tempfile
import subprocess

from .base import BatchCorrectionMethod


class scArchesWrapper(BatchCorrectionMethod):
    """scArches (TRVAE) のラッパークラス（外部環境使用）"""

    def __init__(
        self,
        n_latent: int = 10,
        n_epochs: int = 100,
        hidden_layer_sizes: list = None,
        env_path: str = "/work3/yuyasato/micromamba/envs/scarches/bin/python",
        **kwargs
    ):
        """
        Args:
            n_latent: 潜在次元数
            n_epochs: エポック数
            hidden_layer_sizes: 隠れ層のサイズリスト
            env_path: scArches環境のPythonパス
            **kwargs: その他のハイパーパラメータ
        """
        if hidden_layer_sizes is None:
            hidden_layer_sizes = [256, 64]

        super().__init__(
            method_name="scArches",
            n_latent=n_latent,
            n_epochs=n_epochs,
            hidden_layer_sizes=hidden_layer_sizes,
            **kwargs
        )
        self.n_latent = n_latent
        self.n_epochs = n_epochs
        self.hidden_layer_sizes = hidden_layer_sizes
        self.env_path = env_path
        self.temp_dir = None

    def train(
        self,
        adata: ad.AnnData,
        batch_key: str = "batch",
        labels_key: Optional[str] = None,
        **kwargs
    ) -> None:
        """
        scArchesモデルを訓練する（外部環境で実行）

        Args:
            adata: 訓練データ
            batch_key: バッチ情報のカラム名
            labels_key: 使用しない（scArchesは教師なし）
            **kwargs: 追加パラメータ
        """
        # 一時ディレクトリを作成
        self.temp_dir = Path(tempfile.mkdtemp(prefix="scarches_"))

        # データを保存（外部環境との互換性のためunsをクリア）
        adata_clean = adata.copy()
        adata_clean.uns = {}  # unsをクリアして古いanndataでも読めるようにする
        adata_path = self.temp_dir / "input.h5ad"
        adata_clean.write_h5ad(adata_path)

        # 訓練スクリプトを作成
        train_script = self.temp_dir / "train_scarches.py"
        train_script.write_text(f'''
import anndata as ad
import scarches

# データ読み込み
adata = ad.read_h5ad("{adata_path}")

# モデル作成
model = scarches.models.TRVAE(
    adata,
    condition_key="{batch_key}",
    latent_dim={self.n_latent},
    hidden_layer_sizes={self.hidden_layer_sizes}
)

# 訓練
model.train(n_epochs={self.n_epochs})

# モデル保存
model.save("{self.temp_dir}/scarches_model", overwrite=True)

print("Training completed successfully")
''')

        # 訓練実行
        result = subprocess.run(
            [self.env_path, str(train_script)],
            capture_output=True,
            text=True,
            timeout=600
        )

        if result.returncode != 0:
            raise RuntimeError(f"scArches training failed:\n{result.stderr}")

        self.is_trained = True

    def correct(
        self,
        adata: ad.AnnData,
        **kwargs
    ) -> ad.AnnData:
        """
        バッチ補正を実行する（外部環境で実行）

        Args:
            adata: 補正するデータ
            **kwargs: 追加パラメータ

        Returns:
            補正後のAnnDataオブジェクト（主に.obsm['X_emb']に埋め込み）
        """
        if not self.is_trained:
            raise RuntimeError("Model must be trained before correction")

        # データを保存（外部環境との互換性のためunsをクリア）
        adata_clean = adata.copy()
        adata_clean.uns = {}
        adata_path = self.temp_dir / "correct_input.h5ad"
        output_path = self.temp_dir / "corrected.h5ad"
        adata_clean.write_h5ad(adata_path)

        # 補正スクリプトを作成
        correct_script = self.temp_dir / "correct_scarches.py"
        correct_script.write_text(f'''
import anndata as ad
import scarches

# データ読み込み
adata = ad.read_h5ad("{adata_path}")

# モデル読み込み
model = scarches.models.TRVAE.load("{self.temp_dir}/scarches_model", adata)

# 潜在表現を取得
latent = model.get_latent()

# 新しいAnnDataオブジェクトを作成（元のデータ + 埋め込み）
adata_corrected = adata.copy()
adata_corrected.obsm['X_emb'] = latent

# 保存
adata_corrected.write_h5ad("{output_path}")

print("Correction completed successfully")
''')

        # 補正実行
        result = subprocess.run(
            [self.env_path, str(correct_script)],
            capture_output=True,
            text=True,
            timeout=600
        )

        if result.returncode != 0:
            raise RuntimeError(f"scArches correction failed:\n{result.stderr}")

        # 補正結果を読み込み
        adata_corrected = ad.read_h5ad(output_path)

        return adata_corrected

    def get_corrected_expression(
        self,
        adata: ad.AnnData,
        **kwargs
    ) -> Optional[np.ndarray]:
        """
        scArchesは主に埋め込みを出力（発現行列は元のまま）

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

    def cleanup(self):
        """一時ファイルを削除"""
        if self.temp_dir and self.temp_dir.exists():
            import shutil
            shutil.rmtree(self.temp_dir)

    @property
    def outputs_expression_matrix(self) -> bool:
        """発現行列は出力しない（主に埋め込みのみ）"""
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
        """ラベル不要（教師なし）"""
        return False

    @property
    def native_space(self) -> str:
        """埋め込み空間で評価"""
        return "embedding"
