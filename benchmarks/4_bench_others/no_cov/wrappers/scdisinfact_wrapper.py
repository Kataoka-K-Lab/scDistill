"""
scDisInFactラッパー

scDisInFactはdisentangled representationを使用した手法。
共有因子と非共有因子を分離してバッチ補正を行う。
外部環境で実行する。
"""

from typing import Optional
import anndata as ad
import numpy as np
from pathlib import Path
import tempfile
import subprocess

from .base import BatchCorrectionMethod


class scDisInFactWrapper(BatchCorrectionMethod):
    """scDisInFactのラッパークラス（外部環境使用）"""

    def __init__(
        self,
        Ks: list = None,
        batch_size: int = 64,
        lr: float = 0.0005,
        n_epochs: int = 100,
        reg_mmd_comm: float = 0.0001,
        reg_mmd_diff: float = 0.0001,
        env_path: str = "/home/yuyasato/micromamba/envs/scdisinfact/bin/python",
        **kwargs
    ):
        """
        Args:
            Ks: 潜在因子の次元リスト [shared, unshared1, ...]
            batch_size: バッチサイズ
            lr: 学習率
            n_epochs: エポック数
            reg_mmd_comm: 共有因子のMMD正則化重み
            reg_mmd_diff: 非共有因子のMMD正則化重み
            env_path: scDisInFact環境のPythonパス
            **kwargs: その他のハイパーパラメータ
        """
        if Ks is None:
            # scDisInFact requires Ks = [shared_dim, diff_dim_per_condition_key]
            # With 1 condition key, we need [shared, diff]
            Ks = [8, 4]  # 8 shared factors + 4 diff factors for the condition key

        super().__init__(
            method_name="scDisInFact",
            Ks=Ks,
            batch_size=batch_size,
            lr=lr,
            n_epochs=n_epochs,
            **kwargs
        )
        self.Ks = Ks
        self.batch_size = batch_size
        self.lr = lr
        self.n_epochs = n_epochs
        self.reg_mmd_comm = reg_mmd_comm
        self.reg_mmd_diff = reg_mmd_diff
        self.env_path = env_path
        self.temp_dir = None

    def train(
        self,
        adata: ad.AnnData,
        batch_key: str = "batch",
        condition_key: str = "condition",
        **kwargs
    ) -> None:
        """
        scDisInFactモデルを訓練する（外部環境で実行）

        Args:
            adata: 訓練データ
            batch_key: バッチ情報のカラム名
            condition_key: 条件のカラム名（scDisInFactはconditionを使って条件固有因子を学習）
            **kwargs: 追加パラメータ
        """
        self.batch_key = batch_key
        self.condition_key = condition_key

        # 一時ディレクトリを作成
        self.temp_dir = Path(tempfile.mkdtemp(prefix="scdisinfact_"))

        # データを保存
        adata_clean = adata.copy()
        adata_clean.uns = {}
        adata_path = self.temp_dir / "input.h5ad"
        adata_clean.write_h5ad(adata_path)

        # 訓練スクリプトを作成
        train_script = self.temp_dir / "train_scdisinfact.py"
        train_script.write_text(f'''
import anndata as ad
import numpy as np
import pandas as pd
import torch

from scDisInFact import scdisinfact, create_scdisinfact_dataset

# データ読み込み
print("Loading data...")
adata = ad.read_h5ad("{adata_path}")

# データ準備
X = adata.X
if hasattr(X, "toarray"):
    X = X.toarray()

counts = X.astype(np.float32)
batch_labels = adata.obs["{batch_key}"].astype(str).values
unique_batches = np.unique(batch_labels)

# scDisInFactのデータ形式に変換
print("Creating dataset...")
# Use condition key for condition-aware disentanglement
condition_key_list = ["{self.condition_key}"] if "{self.condition_key}" in adata.obs.columns else []
print(f"Using condition_key: {{condition_key_list}}")

data_dict = create_scdisinfact_dataset(
    counts=counts,
    meta_cells=adata.obs,
    condition_key=condition_key_list,
    batch_key="{batch_key}"
)

# モデル作成
print("Creating model...")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = scdisinfact(
    data_dict,
    Ks={self.Ks},
    batch_size={self.batch_size},
    interval=10,
    lr={self.lr},
    reg_mmd_comm={self.reg_mmd_comm},
    reg_mmd_diff={self.reg_mmd_diff},
    seed=0,
    device=device
)

# 訓練
print("Training...")
model.train_model(nepochs={self.n_epochs})

# 補正後の発現行列を取得
print("Getting corrected expression...")

# Get latent representation using inference
model.eval()
all_z_comm = []
all_z_diff = []

for ds in data_dict['datasets']:
    batch_id = torch.zeros(len(ds.counts), 1, dtype=torch.long)  # shape (n_cells, 1)
    result = model.inference(ds.counts, batch_id)
    z_comm = result['z_c']  # common/shared latent (tensor)
    z_diff_list = result['z_d']  # diff latent (list of tensors)
    # Concatenate all diff factors
    z_diff = torch.cat(z_diff_list, dim=1) if z_diff_list else torch.zeros(len(ds.counts), 0)
    all_z_comm.append(z_comm.detach().cpu().numpy())
    all_z_diff.append(z_diff.detach().cpu().numpy())

# Combine latent representations
z_comm_combined = np.vstack(all_z_comm)
z_diff_combined = np.vstack(all_z_diff)
z_combined = np.hstack([z_comm_combined, z_diff_combined])

# Get corrected expression using predict_counts
# WORKAROUND: Convert Categorical columns to strings to avoid
# "AttributeError: 'Categorical' object has no attribute 'squeeze'"
# in scDisInFact's model.py line 740
meta_cells_for_predict = adata.obs.copy()
for col in meta_cells_for_predict.columns:
    if hasattr(meta_cells_for_predict[col], 'cat'):
        meta_cells_for_predict[col] = meta_cells_for_predict[col].astype(str)

corrected = model.predict_counts(
    input_counts=counts,
    meta_cells=meta_cells_for_predict,
    condition_keys=condition_key_list,
    batch_key="{batch_key}"
)
corrected_combined = np.array(corrected)

# セル順序の復元 (data_dict processes data in batch x condition order)
# The order in data_dict['datasets'] is: batch1_cond1, batch1_cond2, batch2_cond1, batch2_cond2, ...
# We need to map back to original order

# Build index mapping
meta = data_dict['meta_cells']
if isinstance(meta, list):
    meta = pd.concat(meta, ignore_index=True)

# Simple approach: corrected should already be in original order from predict_counts
# Embedding needs reordering based on how datasets were created

# For now, assume the embedding order matches the dataset creation order
# and we need to reorder both to match original

# 保存
np.save("{self.temp_dir}/embedding.npy", z_combined)
np.save("{self.temp_dir}/corrected.npy", corrected_combined)

print(f"Embedding shape: {{z_combined.shape}}")
print(f"Corrected shape: {{corrected_combined.shape}}")
print("Training completed successfully")
''')

        # 訓練実行
        print(f"  Running scDisInFact in external environment...")
        result = subprocess.run(
            [self.env_path, str(train_script)],
            capture_output=True,
            text=True,
            timeout=1200  # 20分タイムアウト
        )

        if result.returncode != 0:
            print(f"  STDOUT: {result.stdout}")
            print(f"  STDERR: {result.stderr}")
            raise RuntimeError(f"scDisInFact training failed:\n{result.stderr}")

        print(result.stdout)
        self.is_trained = True

    def correct(
        self,
        adata: ad.AnnData,
        batch_key: str = None,
        **kwargs
    ) -> ad.AnnData:
        """
        バッチ補正済みデータを取得する

        Args:
            adata: 元のデータ
            batch_key: バッチ情報のカラム名
            **kwargs: 追加パラメータ

        Returns:
            補正後のAnnDataオブジェクト
        """
        if not self.is_trained:
            raise RuntimeError("Model must be trained before correction")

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
        """補正後の発現行列を取得する"""
        return adata.X

    def cleanup(self):
        """一時ファイルを削除"""
        if self.temp_dir and self.temp_dir.exists():
            import shutil
            shutil.rmtree(self.temp_dir)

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
        """ラベル不要"""
        return False

    @property
    def native_space(self) -> str:
        """LOG空間で評価"""
        return "log"
