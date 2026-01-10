"""
scGenラッパー

scGenはVAEベースの手法で、細胞タイプラベルを使用してバッチ補正を行う。
外部環境で実行するため、subprocess経由で呼び出す。
scgen 1.1.5 (TensorFlow backend) を使用。
COUNT空間で評価される。
"""

from typing import Optional
import anndata as ad
import numpy as np
from pathlib import Path
import tempfile
import subprocess
import sys

from .base import BatchCorrectionMethod


class scGenWrapper(BatchCorrectionMethod):
    """scGenのラッパークラス（外部環境使用、scgen 1.x API）"""

    def __init__(
        self,
        n_latent: int = 100,
        n_epochs: int = 100,
        n_hidden: int = 800,
        n_layers: int = 2,
        env_path: str = "/home/yuyasato/micromamba/envs/scgen-env/bin/python",
        **kwargs
    ):
        """
        Args:
            n_latent: 潜在次元数
            n_epochs: エポック数
            n_hidden: 隠れ層のノード数
            n_layers: 隠れ層の数
            env_path: scGen環境のPythonパス
            **kwargs: その他のハイパーパラメータ
        """
        super().__init__(
            method_name="scGen",
            n_latent=n_latent,
            n_epochs=n_epochs,
            n_hidden=n_hidden,
            n_layers=n_layers,
            **kwargs
        )
        self.n_latent = n_latent
        self.n_epochs = n_epochs
        self.n_hidden = n_hidden
        self.n_layers = n_layers
        self.env_path = env_path
        self.temp_dir = None
        self.batch_key = None
        self.labels_key = None

    def train(
        self,
        adata: ad.AnnData,
        batch_key: str = "batch",
        labels_key: str = "celltype",
        **kwargs
    ) -> None:
        """
        scGenモデルを訓練する（外部環境で実行）

        Args:
            adata: 訓練データ
            batch_key: バッチ情報のカラム名
            labels_key: 細胞タイプラベルのカラム名（必須）
            **kwargs: 追加パラメータ
        """
        self.batch_key = batch_key
        self.labels_key = labels_key

        # 一時ディレクトリを作成
        self.temp_dir = Path(tempfile.mkdtemp(prefix="scgen_"))

        # データを保存（外部環境との互換性のためunsをクリア）
        adata_clean = adata.copy()
        adata_clean.uns = {}  # unsをクリアして古いanndataでも読めるようにする
        adata_path = self.temp_dir / "input.h5ad"
        adata_clean.write_h5ad(adata_path)

        # 訓練スクリプトを作成 (scgen 1.x API)
        train_script = self.temp_dir / "train_scgen.py"
        train_script.write_text(f'''
import anndata as ad
import numpy as np
import scgen
import os

# データ読み込み
print("Loading data...")
adata = ad.read_h5ad("{adata_path}")

# Ensure X is dense numpy array
X = adata.X
if hasattr(X, "toarray"):
    X = X.toarray()
adata.X = X.astype(np.float32)

# Model path
model_path = "{self.temp_dir}/scgen_model"
os.makedirs(model_path, exist_ok=True)

# Create model (scgen 1.x uses VAEArith)
print("Creating model...")
network = scgen.VAEArith(
    x_dimension=adata.n_vars,
    z_dimension={self.n_latent},
    model_path=model_path
)

# Train
print("Training model...")
network.train(adata, n_epochs={self.n_epochs}, batch_size=32, verbose=1)

# Model is saved automatically during training to model_path

# Get latent representation
print("Getting latent representation...")
latent = network.to_latent(adata.X)
np.save("{self.temp_dir}/latent.npy", latent)

print(f"Latent shape: {{latent.shape}}")
print("Training completed successfully")
''')

        # 訓練実行
        print(f"  Running scGen in external environment...")
        result = subprocess.run(
            [self.env_path, str(train_script)],
            capture_output=True,
            text=True,
            timeout=1200  # 20分タイムアウト
        )

        if result.returncode != 0:
            print(f"  STDOUT: {result.stdout}")
            print(f"  STDERR: {result.stderr}")
            raise RuntimeError(f"scGen training failed:\n{result.stderr}")

        print(result.stdout)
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
            補正後のAnnDataオブジェクト（.Xに補正後のCOUNT空間発現行列）
        """
        if not self.is_trained:
            raise RuntimeError("Model must be trained before correction")

        # データを保存（外部環境との互換性のためunsをクリア）
        adata_clean = adata.copy()
        adata_clean.uns = {}
        adata_path = self.temp_dir / "correct_input.h5ad"
        adata_clean.write_h5ad(adata_path)

        # 補正スクリプトを作成 (scgen 1.x batch_removal)
        correct_script = self.temp_dir / "correct_scgen.py"
        correct_script.write_text(f'''
import anndata as ad
import numpy as np
import scgen

# データ読み込み
print("Loading data...")
adata = ad.read_h5ad("{adata_path}")

# Ensure X is dense numpy array
X = adata.X
if hasattr(X, "toarray"):
    X = X.toarray()
adata.X = X.astype(np.float32)

# Model path
model_path = "{self.temp_dir}/scgen_model"

# Load model (scgen 1.x)
print("Loading model...")
network = scgen.VAEArith(
    x_dimension=adata.n_vars,
    z_dimension={self.n_latent},
    model_path=model_path
)
network.restore_model()

# Batch removal using scgen.batch_removal function
print("Performing batch removal...")
batch_key = "{self.batch_key}"
labels_key = "{self.labels_key}"

# Get unique batches
batches = adata.obs[batch_key].unique().tolist()
print(f"Batches: {{batches}}")

# Use the first batch as reference
ref_batch = batches[0]
other_batches = batches[1:]

# Perform batch correction
# scgen.batch_removal corrects cells to a reference batch
corrected_adata = scgen.batch_removal(
    network,
    adata,
    batch_key=batch_key,
    cell_label_key=labels_key
)

# Save corrected expression
np.save("{self.temp_dir}/corrected.npy", corrected_adata.X)

# Get latent representation from corrected data
latent = network.to_latent(corrected_adata.X)
np.save("{self.temp_dir}/embedding.npy", latent)

print(f"Corrected shape: {{corrected_adata.X.shape}}")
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
            print(f"  STDOUT: {result.stdout}")
            print(f"  STDERR: {result.stderr}")
            raise RuntimeError(f"scGen correction failed:\n{result.stderr}")

        print(result.stdout)

        # 補正結果を読み込み
        corrected_expression = np.load(self.temp_dir / "corrected.npy")
        embedding = np.load(self.temp_dir / "embedding.npy")

        # 新しいAnnDataオブジェクトを作成
        adata_corrected = ad.AnnData(
            X=corrected_expression,
            obs=adata.obs.copy(),
            var=adata.var.copy()
        )
        adata_corrected.obsm["X_emb"] = embedding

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
            補正後の発現行列（COUNT空間）
        """
        return adata.X

    def cleanup(self):
        """一時ファイルを削除"""
        if self.temp_dir and self.temp_dir.exists():
            import shutil
            shutil.rmtree(self.temp_dir)

    def save(self, path: Path) -> None:
        """
        モデルを保存する

        Args:
            path: 保存先ディレクトリ
        """
        if not self.is_trained:
            raise RuntimeError("Model must be trained before saving")

        import shutil
        import json
        import glob

        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        # scgen saves checkpoint files as:
        #   {model_path}.index, {model_path}.data-*, {model_path}.meta, checkpoint
        # These are in the parent dir of model_path, not inside it
        src_prefix = self.temp_dir / "scgen_model"
        dst_prefix = path / "scgen_model"

        # Copy checkpoint files (scgen_model.*)
        for src_file in glob.glob(str(src_prefix) + ".*"):
            src_path = Path(src_file)
            dst_path = path / src_path.name
            shutil.copy2(src_path, dst_path)
            print(f"    Copied {src_path.name}")

        # Update and copy checkpoint file with new path
        checkpoint_file = self.temp_dir / "checkpoint"
        if checkpoint_file.exists():
            # Update checkpoint to point to new location
            new_checkpoint_content = f'model_checkpoint_path: "{path / "scgen_model"}"\n'
            new_checkpoint_content += f'all_model_checkpoint_paths: "{path / "scgen_model"}"\n'
            with open(path / "checkpoint", "w") as f:
                f.write(new_checkpoint_content)
            print(f"    Updated checkpoint")

        # Save metadata
        metadata = {
            "n_latent": self.n_latent,
            "n_epochs": self.n_epochs,
            "n_hidden": self.n_hidden,
            "n_layers": self.n_layers,
            "batch_key": self.batch_key,
            "labels_key": self.labels_key,
        }
        with open(path / "metadata.json", "w") as f:
            json.dump(metadata, f)

    @classmethod
    def load(cls, path: Path, adata: ad.AnnData = None) -> "scGenWrapper":
        """
        モデルを読み込む

        Args:
            path: 読み込み元ディレクトリ
            adata: AnnDataオブジェクト（n_varsの取得に使用）

        Returns:
            読み込まれたモデル
        """
        import json
        import shutil
        import glob

        path = Path(path)

        # Load metadata
        with open(path / "metadata.json", "r") as f:
            metadata = json.load(f)

        # Create wrapper instance
        wrapper = cls(
            n_latent=metadata["n_latent"],
            n_epochs=metadata["n_epochs"],
            n_hidden=metadata["n_hidden"],
            n_layers=metadata["n_layers"],
        )
        wrapper.batch_key = metadata["batch_key"]
        wrapper.labels_key = metadata["labels_key"]

        # Create temp_dir and copy model files
        # scgen checkpoint files: scgen_model.*, checkpoint
        wrapper.temp_dir = Path(tempfile.mkdtemp(prefix="scgen_"))

        # Copy checkpoint files (scgen_model.*)
        for src_file in glob.glob(str(path / "scgen_model") + ".*"):
            src_path = Path(src_file)
            dst_path = wrapper.temp_dir / src_path.name
            shutil.copy2(src_path, dst_path)

        # Update and copy checkpoint file with new temp path
        checkpoint_file = path / "checkpoint"
        if checkpoint_file.exists():
            # Update checkpoint to point to temp_dir location
            new_checkpoint_content = f'model_checkpoint_path: "{wrapper.temp_dir / "scgen_model"}"\n'
            new_checkpoint_content += f'all_model_checkpoint_paths: "{wrapper.temp_dir / "scgen_model"}"\n'
            with open(wrapper.temp_dir / "checkpoint", "w") as f:
                f.write(new_checkpoint_content)

        # Create empty scgen_model directory (required by wrapper's train script pattern)
        (wrapper.temp_dir / "scgen_model").mkdir(exist_ok=True)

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
        """ラベル必要（細胞タイプごとに補正）"""
        return True

    @property
    def native_space(self) -> str:
        """COUNT空間で評価"""
        return "count"
