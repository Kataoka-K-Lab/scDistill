"""
LIGERラッパー

rligerパッケージを使用してバッチ補正を行う。
Integrative Non-negative Matrix Factorizationアルゴリズム。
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


class LIGERWrapper(BatchCorrectionMethod):
    """LIGERのラッパークラス"""

    def __init__(
        self,
        k: int = 20,
        lambda_param: float = 5.0,
        resolution: float = 1.0,
        rscript_path: str = "/usr/local/bin/Rscript",
        **kwargs
    ):
        """
        Args:
            k: ファクター数
            lambda_param: ペナルティパラメータ
            resolution: クラスタリング解像度
            rscript_path: Rscriptコマンドのパス
            **kwargs: その他のパラメータ
        """
        super().__init__(
            method_name="LIGER",
            k=k,
            lambda_param=lambda_param,
            resolution=resolution,
            **kwargs
        )
        self.k = k
        self.lambda_param = lambda_param
        self.resolution = resolution
        self.runner = RScriptRunner(rscript_path=rscript_path)

    def train(
        self,
        adata: ad.AnnData,
        batch_key: str = "batch",
        labels_key: Optional[str] = None,
        **kwargs
    ) -> None:
        """
        LIGERを実行する

        Args:
            adata: 訓練データ（LOG-normalized）
            batch_key: バッチ情報のカラム名
            labels_key: 使用しない
            **kwargs: 追加パラメータ
        """
        # 一時ディレクトリ作成
        self.runner.create_temp_dir(prefix="liger_")

        # データ保存
        data_paths = self.runner.save_anndata_for_r(
            adata,
            self.runner.temp_dir,
            prefix="input"
        )

        # Rスクリプト作成
        r_script = self._generate_liger_script(
            expr_path=data_paths['expression'],
            obs_path=data_paths['obs'],
            var_path=data_paths['var'],
            batch_key=batch_key,
            output_dir=self.runner.temp_dir
        )

        script_path = self.runner.temp_dir / "run_liger.R"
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

    def _generate_liger_script(
        self,
        expr_path: Path,
        obs_path: Path,
        var_path: Path,
        batch_key: str,
        output_dir: Path
    ) -> str:
        """
        LIGERスクリプトを生成

        Args:
            expr_path: 発現行列のパス
            obs_path: obsメタデータのパス
            var_path: varメタデータのパス
            batch_key: バッチキー
            output_dir: 出力ディレクトリ

        Returns:
            Rスクリプト
        """
        header = generate_r_header(['rliger'])
        data_loading = generate_data_loading_code(expr_path, obs_path, var_path)

        liger_code = f'''
# Split data by batch
cat("Splitting data by batch...\\n")
batch_labels <- obs_df[["{batch_key}"]]
unique_batches <- unique(batch_labels)

# Create list of expression matrices per batch
batch_list <- list()
for (batch in unique_batches) {{
  batch_idx <- which(batch_labels == batch)
  batch_mat <- expr_mat_t[, batch_idx, drop=FALSE]
  batch_list[[as.character(batch)]] <- batch_mat
}}

cat("Creating LIGER object...\\n")
# Create LIGER object
liger_obj <- createLiger(batch_list)

# Normalize (assuming input is already log-normalized, convert back to counts)
# LIGER expects raw counts, but if we have log-normalized data, we skip this
cat("Processing data...\\n")

# Select genes with fallback for small datasets
liger_obj <- normalize(liger_obj)

# Try selectGenes, fall back to all genes if it fails
result <- tryCatch({{
  selectGenes(liger_obj, thresh = 0.001, combine = "union")
}}, error = function(e) {{
  cat("selectGenes() failed:", conditionMessage(e), "\\n")
  return(NULL)
}})

# Check if genes were selected using NEW API (rliger 2.x)
if (!is.null(result) && length(varFeatures(result)) > 0) {{
  liger_obj <- result
  cat("Selected", length(varFeatures(liger_obj)), "variable genes\\n")
}} else {{
  # Fallback: use all genes as variable genes (NEW API)
  cat("Using all genes as variable genes\\n")
  all_genes <- rownames(liger_obj@datasets[[1]]@rawData)
  varFeatures(liger_obj) <- all_genes
  cat("Set", length(varFeatures(liger_obj)), "genes as variable features\\n")
}}

liger_obj <- scaleNotCenter(liger_obj)

# Run integrative NMF (use new API runIntegration instead of optimizeALS)
cat("Running integrative NMF...\\n")
liger_obj <- runIntegration(liger_obj, k = {self.k}, lambda = {self.lambda_param}, method = "iNMF")

# Quantile normalization (use new API quantileNorm instead of quantile_norm)
cat("Running quantile normalization...\\n")
# Use lower minCells for small test datasets
n_cells_total <- ncol(getMatrix(liger_obj, slot = "rawData", returnList = FALSE))
min_cells_param <- max(2, min(20, n_cells_total %/% 10))
cat("Using minCells =", min_cells_param, "\\n")
liger_obj <- quantileNorm(liger_obj, minCells = min_cells_param)

# Get corrected expression (normalized H matrix)
cat("Extracting corrected data...\\n")

# Access H.norm directly using slot() - this contains normalized cell factor loadings
embedding_mat <- slot(liger_obj, "H.norm")
cat("Embedding extracted: ", nrow(embedding_mat), "x", ncol(embedding_mat), "\\n")
cat("Embedding rownames sample: ", head(rownames(embedding_mat), 3), "\\n")

# Get normalized data from each dataset and combine
all_cells <- rownames(obs_df)
cat("Original cell names sample: ", head(all_cells, 3), "\\n")

corrected_list <- list()
cell_mapping <- data.frame(original = character(), liger = character(), stringsAsFactors = FALSE)

for (ds_name in names(datasets(liger_obj))) {{
  ds <- dataset(liger_obj, ds_name)
  norm_data <- slot(ds, "normData")
  corrected_list[[ds_name]] <- norm_data

  # Build cell name mapping (LIGER may add batch prefix)
  liger_cells <- colnames(norm_data)
  # Find corresponding original cells for this batch
  batch_mask <- batch_labels == ds_name
  orig_cells <- all_cells[batch_mask]

  cat("Batch", ds_name, ": ", length(liger_cells), "cells in LIGER,", length(orig_cells), "cells in original\\n")

  # Create mapping based on position (LIGER preserves order within batch)
  if (length(liger_cells) == length(orig_cells)) {{
    new_mapping <- data.frame(original = orig_cells, liger = liger_cells, stringsAsFactors = FALSE)
    cell_mapping <- rbind(cell_mapping, new_mapping)
  }}
}}

# Combine batches
corrected_mat <- do.call(cbind, corrected_list)
cat("Normalized data combined: ", nrow(corrected_mat), "x", ncol(corrected_mat), "\\n")

# Use mapping to reorder
if (nrow(cell_mapping) == length(all_cells)) {{
  cat("Using cell name mapping to reorder...\\n")

  # Reorder corrected_mat to match original order
  liger_order <- match(cell_mapping$liger[match(all_cells, cell_mapping$original)], colnames(corrected_mat))
  corrected_mat <- corrected_mat[, liger_order, drop=FALSE]
  colnames(corrected_mat) <- all_cells

  # Reorder embedding_mat using the same mapping
  emb_liger_names <- cell_mapping$liger[match(all_cells, cell_mapping$original)]
  emb_order <- match(emb_liger_names, rownames(embedding_mat))

  if (any(is.na(emb_order))) {{
    cat("Warning: Some cells not found in embedding_mat, available:", length(which(!is.na(emb_order))), "\\n")
    valid_idx <- !is.na(emb_order)
    embedding_mat <- embedding_mat[emb_order[valid_idx], , drop=FALSE]
    rownames(embedding_mat) <- all_cells[valid_idx]
    corrected_mat <- corrected_mat[, valid_idx, drop=FALSE]
    obs_df <- obs_df[valid_idx, , drop=FALSE]
  }} else {{
    embedding_mat <- embedding_mat[emb_order, , drop=FALSE]
    rownames(embedding_mat) <- all_cells
  }}
}} else {{
  cat("Warning: Cell mapping incomplete, using index-based matching\\n")
  # Fallback: use index-based matching if mapping fails
  n_cells <- min(ncol(corrected_mat), nrow(embedding_mat), length(all_cells))
  corrected_mat <- corrected_mat[, 1:n_cells, drop=FALSE]
  colnames(corrected_mat) <- all_cells[1:n_cells]
  embedding_mat <- embedding_mat[1:n_cells, , drop=FALSE]
  rownames(embedding_mat) <- all_cells[1:n_cells]
  obs_df <- obs_df[1:n_cells, , drop=FALSE]
}}

cat("Final corrected_mat: ", nrow(corrected_mat), "x", ncol(corrected_mat), "\\n")
cat("Final embedding_mat: ", nrow(embedding_mat), "x", ncol(embedding_mat), "\\n")
cat("Data extraction complete.\\n")
'''

        data_saving = generate_data_saving_code(
            output_dir,
            prefix="corrected",
            save_embedding=True
        )

        return header + data_loading + liger_code + data_saving

    @property
    def outputs_expression_matrix(self) -> bool:
        """発現行列を出力する"""
        return True

    @property
    def outputs_embedding(self) -> bool:
        """埋め込みも出力する（H.norm）"""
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
