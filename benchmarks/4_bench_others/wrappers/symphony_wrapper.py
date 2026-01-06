"""
Symphonyラッパー

symphonyパッケージを使用してreference-basedバッチ補正を行う。
Harmonyベースのreference mapping手法。
LOG空間で評価される。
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


class SymphonyWrapper(BatchCorrectionMethod):
    """Symphonyのラッパークラス"""

    def __init__(
        self,
        n_pcs: int = 20,
        theta: float = 2.0,
        rscript_path: str = "/usr/local/bin/Rscript",
        **kwargs
    ):
        """
        Args:
            n_pcs: PCA次元数
            theta: Harmonyのthetaパラメータ
            rscript_path: Rscriptコマンドのパス
            **kwargs: その他のパラメータ
        """
        super().__init__(
            method_name="Symphony",
            n_pcs=n_pcs,
            theta=theta,
            **kwargs
        )
        self.n_pcs = n_pcs
        self.theta = theta
        self.runner = RScriptRunner(rscript_path=rscript_path)

    def train(
        self,
        adata: ad.AnnData,
        batch_key: str = "batch",
        labels_key: Optional[str] = None,
        **kwargs
    ) -> None:
        """
        Symphonyを実行する

        注: Symphonyはreference-based手法だが、ここではreference/queryを
        バッチで分けずに全データを統合する簡易版として実装

        Args:
            adata: 訓練データ（LOG-normalized）
            batch_key: バッチ情報のカラム名
            labels_key: 使用しない
            **kwargs: 追加パラメータ
        """
        # 一時ディレクトリ作成
        self.runner.create_temp_dir(prefix="symphony_")

        # データ保存
        data_paths = self.runner.save_anndata_for_r(
            adata,
            self.runner.temp_dir,
            prefix="input"
        )

        # Rスクリプト作成
        r_script = self._generate_symphony_script(
            expr_path=data_paths['expression'],
            obs_path=data_paths['obs'],
            var_path=data_paths['var'],
            batch_key=batch_key,
            output_dir=self.runner.temp_dir
        )

        script_path = self.runner.temp_dir / "run_symphony.R"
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

    def _generate_symphony_script(
        self,
        expr_path: Path,
        obs_path: Path,
        var_path: Path,
        batch_key: str,
        output_dir: Path
    ) -> str:
        """
        Symphonyスクリプトを生成

        Args:
            expr_path: 発現行列のパス
            obs_path: obsメタデータのパス
            var_path: varメタデータのパス
            batch_key: バッチキー
            output_dir: 出力ディレクトリ

        Returns:
            Rスクリプト
        """
        header = generate_r_header(['symphony', 'harmony', 'Seurat'])
        data_loading = generate_data_loading_code(expr_path, obs_path, var_path)

        symphony_code = f'''
# Build Symphony reference directly (skip Seurat preprocessing to avoid compatibility issues)
cat("Building Symphony reference...\\n")

# Load Matrix package for sparse matrix conversion
library(Matrix)

# Convert to sparse matrix for Symphony
expr_mat_sparse <- as(expr_mat_t, "dgCMatrix")

# Build reference using buildReference
# For small test datasets, use all genes and handle batch correction internally
batch_labels <- obs_df[["{batch_key}"]]
unique_batches <- unique(batch_labels)

# Set vars parameter based on batch count
vars_param <- if (length(unique_batches) > 1) "{batch_key}" else NULL

# Adjust parameters for small datasets
n_genes <- nrow(expr_mat_sparse)
n_cells <- ncol(expr_mat_sparse)
d_param <- min({self.n_pcs}, n_genes - 1, n_cells - 1)  # Ensure PCA dims are valid

reference <- symphony::buildReference(
  exp_ref = expr_mat_sparse,
  metadata_ref = obs_df,
  vars = vars_param,
  verbose = TRUE,
  do_umap = FALSE,
  do_normalize = FALSE,  # Data is already log-normalized
  vargenes_method = "vst",
  topn = min(2000, n_genes),  # Handle small datasets
  d = d_param,
  K = max(1, min(10, n_cells %/% 10)),  # Adjust cluster number for small datasets
  theta = {self.theta}
)

# Use reference embeddings for all cells
embedding_mat <- t(reference$Z_corr)
rownames(embedding_mat) <- rownames(obs_df)

# For expression, use original normalized data
# Symphony primarily provides corrected embeddings
corrected_mat <- expr_mat_t
'''

        data_saving = generate_data_saving_code(
            output_dir,
            prefix="corrected",
            save_embedding=True
        )

        return header + data_loading + symphony_code + data_saving

    @property
    def outputs_expression_matrix(self) -> bool:
        """発現行列を出力する（元のまま）"""
        return True

    @property
    def outputs_embedding(self) -> bool:
        """埋め込みを出力する（Symphony-corrected）"""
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
