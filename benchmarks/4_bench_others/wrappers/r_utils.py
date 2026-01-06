"""
R実行用ヘルパーモジュール

AnnDataとR間のデータ変換、Rスクリプト実行を提供。
"""

from typing import Optional, Dict, Any
import anndata as ad
import numpy as np
import pandas as pd
from pathlib import Path
import subprocess
import tempfile
import shutil


class RScriptRunner:
    """Rスクリプトを実行するためのヘルパークラス"""

    def __init__(
        self,
        rscript_path: str = "/usr/local/bin/Rscript"
    ):
        """
        Args:
            rscript_path: Rscriptコマンドのパス
        """
        self.rscript_path = rscript_path
        self.temp_dir = None

    def create_temp_dir(self, prefix: str = "r_wrapper_") -> Path:
        """一時ディレクトリを作成"""
        self.temp_dir = Path(tempfile.mkdtemp(prefix=prefix))
        return self.temp_dir

    def cleanup(self):
        """一時ディレクトリを削除"""
        if self.temp_dir and self.temp_dir.exists():
            shutil.rmtree(self.temp_dir)
            self.temp_dir = None

    def save_anndata_for_r(
        self,
        adata: ad.AnnData,
        output_dir: Path,
        prefix: str = "data"
    ) -> Dict[str, Path]:
        """
        AnnDataをR用に保存する

        Args:
            adata: AnnDataオブジェクト
            output_dir: 出力ディレクトリ
            prefix: ファイル名プレフィックス

        Returns:
            保存されたファイルのパス辞書
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        paths = {}

        # 発現行列をCSVで保存
        expr_path = output_dir / f"{prefix}_expression.csv"
        if isinstance(adata.X, np.ndarray):
            expr_df = pd.DataFrame(
                adata.X,
                index=adata.obs_names,
                columns=adata.var_names
            )
        else:  # sparse matrix
            expr_df = pd.DataFrame(
                adata.X.toarray(),
                index=adata.obs_names,
                columns=adata.var_names
            )
        expr_df.to_csv(expr_path)
        paths['expression'] = expr_path

        # メタデータを保存
        obs_path = output_dir / f"{prefix}_obs.csv"
        adata.obs.to_csv(obs_path)
        paths['obs'] = obs_path

        var_path = output_dir / f"{prefix}_var.csv"
        adata.var.to_csv(var_path)
        paths['var'] = var_path

        return paths

    def load_anndata_from_r(
        self,
        input_dir: Path,
        prefix: str = "corrected",
        original_adata: Optional[ad.AnnData] = None
    ) -> ad.AnnData:
        """
        R出力からAnnDataを読み込む

        Args:
            input_dir: 入力ディレクトリ
            prefix: ファイル名プレフィックス
            original_adata: 元のAnnData（メタデータ参照用）

        Returns:
            AnnDataオブジェクト
        """
        input_dir = Path(input_dir)

        # 発現行列を読み込み
        expr_path = input_dir / f"{prefix}_expression.csv"
        expr_df = pd.read_csv(expr_path, index_col=0)

        # AnnDataオブジェクト作成
        adata = ad.AnnData(X=expr_df.values)
        adata.obs_names = expr_df.index
        adata.var_names = expr_df.columns

        # メタデータを読み込み（存在する場合）
        obs_path = input_dir / f"{prefix}_obs.csv"
        if obs_path.exists():
            adata.obs = pd.read_csv(obs_path, index_col=0)
        elif original_adata is not None:
            adata.obs = original_adata.obs.copy()

        var_path = input_dir / f"{prefix}_var.csv"
        if var_path.exists():
            adata.var = pd.read_csv(var_path, index_col=0)
        elif original_adata is not None:
            adata.var = original_adata.var.copy()

        # 埋め込みを読み込み（存在する場合）
        emb_path = input_dir / f"{prefix}_embedding.csv"
        if emb_path.exists():
            emb_df = pd.read_csv(emb_path, index_col=0)
            adata.obsm['X_emb'] = emb_df.values

        return adata

    def run_r_script(
        self,
        script_path: Path,
        timeout: int = 600,
        verbose: bool = True
    ) -> subprocess.CompletedProcess:
        """
        Rスクリプトを実行する

        Args:
            script_path: Rスクリプトのパス
            timeout: タイムアウト（秒）
            verbose: 標準出力を表示するか

        Returns:
            subprocess.CompletedProcess

        Raises:
            RuntimeError: スクリプト実行が失敗した場合
        """
        result = subprocess.run(
            [self.rscript_path, str(script_path)],
            capture_output=True,
            text=True,
            timeout=timeout
        )

        if verbose and result.stdout:
            print(result.stdout)

        if result.returncode != 0:
            error_msg = f"R script execution failed:\n{result.stderr}"
            if result.stdout:
                error_msg += f"\nStdout:\n{result.stdout}"
            raise RuntimeError(error_msg)

        return result


class RMethodWrapper:
    """R手法用の基底ラッパークラス"""

    def __init__(
        self,
        method_name: str,
        rscript_path: str = "/usr/local/bin/Rscript",
        **kwargs
    ):
        """
        Args:
            method_name: 手法名
            rscript_path: Rscriptコマンドのパス
            **kwargs: その他のパラメータ
        """
        self.method_name = method_name
        self.runner = RScriptRunner(rscript_path=rscript_path)
        self.is_trained = False
        self.params = kwargs

    def create_r_script(
        self,
        script_content: str,
        script_name: str = "script.R"
    ) -> Path:
        """
        Rスクリプトを作成する

        Args:
            script_content: スクリプトの内容
            script_name: スクリプトファイル名

        Returns:
            スクリプトファイルのパス
        """
        if self.runner.temp_dir is None:
            raise RuntimeError("Temporary directory not created. Call create_temp_dir() first.")

        script_path = self.runner.temp_dir / script_name
        script_path.write_text(script_content)
        return script_path

    def cleanup(self):
        """一時ファイルを削除"""
        self.runner.cleanup()

    def __del__(self):
        """デストラクタで自動クリーンアップ"""
        try:
            self.cleanup()
        except:
            pass


def generate_r_header(packages: list) -> str:
    """
    Rスクリプトのヘッダー（パッケージ読み込み）を生成

    Args:
        packages: 読み込むパッケージのリスト

    Returns:
        Rコード
    """
    lines = [
        "# Auto-generated R script",
        "suppressPackageStartupMessages({",
    ]

    for pkg in packages:
        lines.append(f"  library({pkg})")

    lines.append("})")
    lines.append("")

    return "\n".join(lines)


def generate_data_loading_code(
    expr_path: Path,
    obs_path: Path,
    var_path: Path
) -> str:
    """
    データ読み込みコードを生成

    Args:
        expr_path: 発現行列のパス
        obs_path: obsメタデータのパス
        var_path: varメタデータのパス

    Returns:
        Rコード
    """
    return f'''
# Load data
cat("Loading data...\\n")
expr_mat <- as.matrix(read.csv("{expr_path}", row.names=1))
obs_df <- read.csv("{obs_path}", row.names=1)
var_df <- read.csv("{var_path}", row.names=1)

# Transpose for Seurat (genes × cells)
expr_mat_t <- t(expr_mat)

cat("Data loaded: ", nrow(expr_mat), " cells x ", ncol(expr_mat), " genes\\n")
'''


def generate_data_saving_code(
    output_dir: Path,
    prefix: str = "corrected",
    save_embedding: bool = True
) -> str:
    """
    データ保存コードを生成

    Args:
        output_dir: 出力ディレクトリ
        prefix: ファイル名プレフィックス
        save_embedding: 埋め込みを保存するか

    Returns:
        Rコード
    """
    code = f'''
# Save corrected data
cat("Saving corrected data...\\n")

# Save expression matrix (cells × genes)
corrected_expr <- t(as.matrix(corrected_mat))
write.csv(corrected_expr, "{output_dir}/{prefix}_expression.csv")

# Save metadata
write.csv(obs_df, "{output_dir}/{prefix}_obs.csv")
write.csv(var_df, "{output_dir}/{prefix}_var.csv")
'''

    if save_embedding:
        code += f'''
# Save embedding if available
if (exists("embedding_mat")) {{
  write.csv(embedding_mat, "{output_dir}/{prefix}_embedding.csv")
}}
'''

    code += '\ncat("Data saved successfully\\n")\n'

    return code
