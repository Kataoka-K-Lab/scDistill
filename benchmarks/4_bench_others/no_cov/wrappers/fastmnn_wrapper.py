"""
fastMNNラッパー

batchelorパッケージのfastMNN関数を直接使用してバッチ補正を行う。
Mutual Nearest Neighborsアルゴリズムによる補正。
LOG空間で評価される。
"""

from typing import Optional
import anndata as ad
import numpy as np
import pandas as pd
from pathlib import Path
import tempfile
import subprocess

from .base import BatchCorrectionMethod


class fastMNNWrapper(BatchCorrectionMethod):
    """fastMNNのラッパークラス（batchelor直接使用）"""

    def __init__(
        self,
        k: int = 20,
        d: int = 50,
        rscript_path: str = "/usr/local/bin/Rscript",
        **kwargs
    ):
        """
        Args:
            k: k-nearest neighbors数
            d: PCA次元数
            rscript_path: Rscriptコマンドのパス
            **kwargs: その他のパラメータ
        """
        super().__init__(
            method_name="fastMNN",
            k=k,
            d=d,
            **kwargs
        )
        self.k = k
        self.d = d
        self.rscript_path = rscript_path
        self.temp_dir = None

    def train(
        self,
        adata: ad.AnnData,
        batch_key: str = "batch",
        labels_key: Optional[str] = None,
        **kwargs
    ) -> None:
        """
        fastMNNを実行する

        Args:
            adata: 訓練データ（LOG-normalized）
            batch_key: バッチ情報のカラム名
            labels_key: 使用しない
            **kwargs: 追加パラメータ
        """
        self.batch_key = batch_key
        self.temp_dir = Path(tempfile.mkdtemp(prefix="fastmnn_"))

        # データを保存
        expr_path = self.temp_dir / "expression.csv"
        obs_path = self.temp_dir / "obs.csv"

        # 発現行列を保存
        X = adata.X
        if hasattr(X, "toarray"):
            X = X.toarray()
        expr_df = pd.DataFrame(X, index=adata.obs_names, columns=adata.var_names)
        expr_df.to_csv(expr_path)

        # メタデータを保存
        adata.obs.to_csv(obs_path)

        # Rスクリプトを作成（batchelorを直接使用）
        r_script = self.temp_dir / "run_fastmnn.R"
        r_script.write_text(f'''
suppressPackageStartupMessages({{
    library(batchelor)
    library(SingleCellExperiment)
}})

cat("Loading data...\\n")
expr <- read.csv("{expr_path}", row.names=1, check.names=FALSE)
obs <- read.csv("{obs_path}", row.names=1, stringsAsFactors=FALSE)

# Transpose: genes x cells
expr_t <- t(as.matrix(expr))

cat("Creating SingleCellExperiment...\\n")
sce <- SingleCellExperiment(assays=list(logcounts=expr_t))
colData(sce) <- DataFrame(obs)

# Get batch labels
batch_labels <- obs[["{batch_key}"]]
unique_batches <- unique(batch_labels)

cat("Running fastMNN on", length(unique_batches), "batches...\\n")

# Run fastMNN
mnn_result <- fastMNN(sce, batch=batch_labels, k={self.k}, d={self.d})

cat("Extracting results...\\n")
# Get MNN corrected embeddings
mnn_embedding <- reducedDim(mnn_result, "corrected")

# Get reconstructed expression
# fastMNN provides reconstructed matrix
if ("reconstructed" %in% assayNames(mnn_result)) {{
    corrected_expr <- t(as.matrix(assay(mnn_result, "reconstructed")))
}} else {{
    # Use original expression as fallback
    corrected_expr <- t(as.matrix(assay(mnn_result, "logcounts")))
}}

# Ensure correct cell order (fastMNN preserves order)
rownames(corrected_expr) <- rownames(obs)
rownames(mnn_embedding) <- rownames(obs)

cat("Saving results...\\n")
write.csv(corrected_expr, "{self.temp_dir}/corrected.csv", row.names=TRUE)
write.csv(mnn_embedding, "{self.temp_dir}/embedding.csv", row.names=TRUE)

cat("fastMNN completed successfully\\n")
''')

        # スクリプト実行
        print(f"  Running fastMNN via batchelor...")
        result = subprocess.run(
            [self.rscript_path, str(r_script)],
            capture_output=True,
            text=True,
            timeout=600
        )

        if result.returncode != 0:
            print(f"  STDOUT: {result.stdout}")
            print(f"  STDERR: {result.stderr}")
            raise RuntimeError(f"fastMNN failed:\n{result.stderr}")

        print(result.stdout)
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
        corrected_df = pd.read_csv(self.temp_dir / "corrected.csv", index_col=0)
        embedding_df = pd.read_csv(self.temp_dir / "embedding.csv", index_col=0)

        # セル順序を確認して並べ替え（Rからのセル名がadata.obs_namesと一致するはず）
        # 一致しない場合は、インデックスで並べ替える
        if not all(idx in corrected_df.index for idx in adata.obs_names):
            # Rからの出力はobs.csvの順序を保持しているはず
            # インデックスをadata.obs_namesに置き換える
            corrected_df.index = adata.obs_names
            embedding_df.index = adata.obs_names
        else:
            corrected_df = corrected_df.loc[adata.obs_names]
            embedding_df = embedding_df.loc[adata.obs_names]

        # 新しいAnnDataオブジェクトを作成
        adata_corrected = ad.AnnData(
            X=corrected_df.values,
            obs=adata.obs.copy(),
            var=adata.var.copy()
        )
        adata_corrected.obsm["X_emb"] = embedding_df.values

        return adata_corrected

    def get_corrected_expression(
        self,
        adata: ad.AnnData,
        **kwargs
    ) -> np.ndarray:
        """補正後の発現行列を取得する（LOG空間）"""
        return adata.X

    def cleanup(self):
        """一時ファイルを削除"""
        if self.temp_dir and self.temp_dir.exists():
            import shutil
            shutil.rmtree(self.temp_dir)

    @property
    def outputs_expression_matrix(self) -> bool:
        """発現行列を出力する（reconstructed）"""
        return True

    @property
    def outputs_embedding(self) -> bool:
        """埋め込みも出力する（MNN-corrected）"""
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
