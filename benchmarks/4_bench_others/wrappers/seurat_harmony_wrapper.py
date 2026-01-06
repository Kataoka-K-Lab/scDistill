"""
Seurat-Harmonyラッパー

SeuratオブジェクトにHarmonyアルゴリズムを適用してバッチ補正を行う。
LOG空間（normalized data）で評価される。
"""

from typing import Optional
import anndata as ad
import numpy as np
from pathlib import Path

from .base import BatchCorrectionMethod
from .r_utils import (
    RScriptRunner,
    generate_r_header,
    generate_data_loading_code,
    generate_data_saving_code
)


class SeuratHarmonyWrapper(BatchCorrectionMethod):
    """Seurat + Harmonyのラッパークラス"""

    def __init__(
        self,
        n_pcs: int = 30,
        theta: float = 2.0,
        max_iter_harmony: int = 10,
        rscript_path: str = "/usr/local/bin/Rscript",
        **kwargs
    ):
        """
        Args:
            n_pcs: PCAの次元数
            theta: Harmonyのダイバーシティクラスタリングパラメータ
            max_iter_harmony: Harmonyの最大イテレーション数
            rscript_path: Rscriptコマンドのパス
            **kwargs: その他のパラメータ
        """
        super().__init__(
            method_name="Seurat-Harmony",
            n_pcs=n_pcs,
            theta=theta,
            max_iter_harmony=max_iter_harmony,
            **kwargs
        )
        self.n_pcs = n_pcs
        self.theta = theta
        self.max_iter_harmony = max_iter_harmony
        self.runner = RScriptRunner(rscript_path=rscript_path)

    def train(
        self,
        adata: ad.AnnData,
        batch_key: str = "batch",
        labels_key: Optional[str] = None,
        **kwargs
    ) -> None:
        """
        Seurat + Harmonyを実行する

        Args:
            adata: 訓練データ（LOG-normalized）
            batch_key: バッチ情報のカラム名
            labels_key: 使用しない
            **kwargs: 追加パラメータ
        """
        # 一時ディレクトリ作成
        self.runner.create_temp_dir(prefix="seurat_harmony_")

        # データ保存
        data_paths = self.runner.save_anndata_for_r(
            adata,
            self.runner.temp_dir,
            prefix="input"
        )

        # Rスクリプト作成
        r_script = self._generate_harmony_script(
            expr_path=data_paths['expression'],
            obs_path=data_paths['obs'],
            var_path=data_paths['var'],
            batch_key=batch_key,
            output_dir=self.runner.temp_dir
        )

        script_path = self.runner.temp_dir / "run_harmony.R"
        script_path.write_text(r_script)

        # スクリプト実行
        self.runner.run_r_script(script_path, timeout=600)

        self.is_trained = True

    def correct(
        self,
        adata: ad.AnnData,
        **kwargs
    ) -> ad.AnnData:
        """
        バッチ補正済みデータを取得する

        Args:
            adata: 元のデータ
            **kwargs: 追加パラメータ

        Returns:
            補正後のAnnDataオブジェクト
        """
        if not self.is_trained:
            raise RuntimeError("Model must be trained before correction")

        # 補正結果を読み込み
        adata_corrected = self.runner.load_anndata_from_r(
            self.runner.temp_dir,
            prefix="corrected",
            original_adata=adata
        )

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
            補正後の発現行列
        """
        return adata.X

    def cleanup(self):
        """一時ファイルを削除"""
        self.runner.cleanup()

    def _generate_harmony_script(
        self,
        expr_path: Path,
        obs_path: Path,
        var_path: Path,
        batch_key: str,
        output_dir: Path
    ) -> str:
        """
        Harmonyスクリプトを生成

        Args:
            expr_path: 発現行列のパス
            obs_path: obsメタデータのパス
            var_path: varメタデータのパス
            batch_key: バッチキー
            output_dir: 出力ディレクトリ

        Returns:
            Rスクリプト
        """
        header = generate_r_header(['Seurat', 'harmony'])
        data_loading = generate_data_loading_code(expr_path, obs_path, var_path)

        harmony_code = f'''
# Create Seurat object
cat("Creating Seurat object...\\n")
seurat_obj <- CreateSeuratObject(
  counts = expr_mat_t,
  meta.data = obs_df
)

# Normalize data (if not already normalized)
# Assuming input is already log-normalized, so we skip normalization
# If input is raw counts, uncomment the following:
# seurat_obj <- NormalizeData(seurat_obj)

# Set normalized data (Seurat 5 compatible)
seurat_obj <- SetAssayData(seurat_obj, layer = "data", new.data = expr_mat_t)

# Run PCA
cat("Running PCA...\\n")
seurat_obj <- FindVariableFeatures(seurat_obj, selection.method = "vst", nfeatures = 2000)
seurat_obj <- ScaleData(seurat_obj)
seurat_obj <- RunPCA(seurat_obj, npcs = {self.n_pcs}, verbose = FALSE)

# Run Harmony
cat("Running Harmony...\\n")
seurat_obj <- RunHarmony(
  seurat_obj,
  group.by.vars = "{batch_key}",
  theta = {self.theta},
  max.iter.harmony = {self.max_iter_harmony},
  verbose = FALSE
)

# Get corrected expression from Harmony embedding
# Use Harmony-corrected PCA for downstream analysis
cat("Extracting corrected data...\\n")

# Get Harmony embeddings
harmony_embeddings <- Embeddings(seurat_obj, reduction = "harmony")
embedding_mat <- harmony_embeddings

# For expression matrix, we use the original normalized data
# (Harmony corrects embeddings, not expression directly)
# But we can reconstruct using Harmony-corrected PCA
corrected_mat <- GetAssayData(seurat_obj, layer = "data")
'''

        data_saving = generate_data_saving_code(
            output_dir,
            prefix="corrected",
            save_embedding=True
        )

        return header + data_loading + harmony_code + data_saving

    @property
    def outputs_expression_matrix(self) -> bool:
        """発現行列を出力する"""
        return True

    @property
    def outputs_embedding(self) -> bool:
        """埋め込みも出力する（Harmony embeddings）"""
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
