#!/usr/bin/env python
"""Raw baseline for Teacher Ablation Study.

Evaluates raw data (no batch correction, no normalization, no HVG selection)
using scib-metrics and DE detection.

Usage:
    # Run raw baseline on all scenarios
    for i in 1 2 3 4 5 6; do
        uv run python benchmarks/2_Teachers/run_raw_baseline.py \
            --input simulation/results/scenario${i}/data.h5ad \
            --output-dir benchmarks/2_Teachers/results/scenario${i}
    done
"""

import os
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Force unbuffered stdout/stderr
os.environ["PYTHONUNBUFFERED"] = "1"
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

import json
import logging
import time
from datetime import datetime
from typing import Optional, Dict, Any

import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData
from scipy import sparse

from benchmarks.utils import BenchmarkConfigBase
from benchmarks.utils.wrapper_base import BatchCorrectionWrapper
from benchmarks.utils.metrics import evaluate_latent_space, evaluate_de_detection
from benchmarks.utils.data_loader import get_ground_truth_de, set_random_seed
from benchmarks.utils.logger import setup_logging

logger = logging.getLogger("benchmark")


class RawWrapper(BatchCorrectionWrapper):
    """Raw data baseline wrapper - no batch correction, no normalization.

    This wrapper provides a baseline by:
    1. Using raw counts without any normalization or scaling
    2. Not selecting HVGs - using all genes
    3. Computing PCA on raw (or minimally processed) data for embedding
    4. Using Wilcoxon test for DE detection
    """

    def __init__(self, n_pcs: int = 50, **kwargs):
        super().__init__(method_name="raw", **kwargs)
        self.n_pcs = n_pcs
        self._adata = None

    def train(
        self,
        adata: AnnData,
        batch_key: str = "batch",
        labels_key: Optional[str] = None,
        condition_key: Optional[str] = None,
        **kwargs,
    ) -> None:
        """No training needed for raw baseline."""
        # Store reference to data
        self._adata = adata.copy()
        self._batch_key = batch_key
        self._condition_key = condition_key
        self.is_trained = True
        logger.info("  Raw baseline: no training needed")

    def correct(self, adata: AnnData, **kwargs) -> AnnData:
        """Return raw data with PCA embedding computed.

        For scib-metrics, we need an embedding. We compute PCA on the raw counts
        after minimal preprocessing (just to make PCA work on count data).
        """
        if self._adata is None:
            self._adata = adata.copy()

        adata_raw = self._adata.copy()

        # Store raw counts
        adata_raw.layers["counts"] = adata_raw.X.copy()

        # For PCA embedding: apply log1p transform (but NOT normalize)
        # This is just to make PCA numerically stable on count data
        # We do NOT do library size normalization
        X_for_pca = adata_raw.X.copy()
        if sparse.issparse(X_for_pca):
            X_for_pca = X_for_pca.toarray()
        X_log = np.log1p(X_for_pca)

        # Compute PCA on log-transformed raw counts
        from sklearn.decomposition import PCA
        n_pcs = min(self.n_pcs, X_log.shape[1] - 1, X_log.shape[0] - 1)
        pca = PCA(n_components=n_pcs, random_state=42)
        embedding = pca.fit_transform(X_log)

        adata_raw.obsm["X_emb"] = embedding
        adata_raw.obsm["X_pca"] = embedding

        logger.info(f"  Raw baseline: computed PCA embedding (n_pcs={n_pcs})")

        return adata_raw

    def get_embedding(self, adata: AnnData) -> Optional[np.ndarray]:
        """Get embedding."""
        if "X_emb" in adata.obsm:
            return adata.obsm["X_emb"]
        return None

    def get_umap(self, adata: AnnData, n_neighbors: int = 15) -> dict:
        """Compute UMAP for raw data."""
        result = {}

        adata_copy = adata.copy()
        if "X_emb" in adata_copy.obsm:
            sc.pp.neighbors(adata_copy, use_rep="X_emb", n_neighbors=n_neighbors)
            sc.tl.umap(adata_copy)
            result["latent"] = adata_copy.obsm["X_umap"]

        return result

    def save(self, path: Path) -> None:
        """Nothing to save for raw baseline."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        # Save a marker file
        (path / "raw_baseline.txt").write_text("Raw baseline - no model to save")

    @classmethod
    def load(cls, path: Path, adata: AnnData = None, **kwargs) -> "RawWrapper":
        """Load raw baseline."""
        instance = cls(**kwargs)
        instance.is_trained = True
        if adata is not None:
            instance._adata = adata.copy()
        return instance

    @property
    def outputs_embedding(self) -> bool:
        return True

    @property
    def has_native_de(self) -> bool:
        return False  # Use standard Wilcoxon test

    @property
    def needs_raw_counts(self) -> bool:
        return True

    @property
    def requires_labels(self) -> bool:
        return False


def run_de_pseudobulk(
    adata: AnnData,
    sample_key: str = "sample",
    condition_key: str = "condition",
    control_label: str = "control",
    treated_label: str = "treated",
) -> pd.DataFrame:
    """Run Pseudobulk DE detection using pyDESeq2 on raw counts.

    Parameters
    ----------
    adata : AnnData
        Data with raw counts in X or layers['counts'].
    sample_key : str
        Column for sample labels (for pseudobulk aggregation).
    condition_key : str
        Column for condition labels.
    control_label, treated_label : str
        Labels for control and treated conditions.

    Returns
    -------
    pd.DataFrame
        DE results with columns: gene, lfc_mean, pval, fdr, is_de
    """
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds import DeseqStats

    # Get raw counts
    if "counts" in adata.layers:
        X = adata.layers["counts"]
    else:
        X = adata.X

    if sparse.issparse(X):
        X = X.toarray()

    # Create pseudobulk counts per sample
    samples = adata.obs[sample_key].unique()
    pseudobulk_counts = []
    sample_metadata = []

    for sample in samples:
        mask = adata.obs[sample_key] == sample
        # Sum counts per sample
        counts_sum = X[mask].sum(axis=0)
        pseudobulk_counts.append(counts_sum)

        # Get condition for this sample
        condition = adata.obs.loc[mask, condition_key].iloc[0]
        sample_metadata.append({
            "sample": sample,
            "condition": condition,
        })

    # Create count matrix (samples x genes)
    count_matrix = np.array(pseudobulk_counts).astype(int)
    metadata_df = pd.DataFrame(sample_metadata).set_index("sample")

    # Create AnnData for pyDESeq2
    adata_pb = AnnData(
        X=count_matrix,
        obs=metadata_df,
        var=pd.DataFrame(index=adata.var_names),
    )

    logger.info(f"  Pseudobulk: {len(samples)} samples, {adata_pb.n_vars} genes")

    # Run DESeq2
    try:
        dds = DeseqDataSet(
            adata=adata_pb,
            design="~condition",
            ref_level=["condition", control_label],
        )
        dds.deseq2()

        stat_res = DeseqStats(dds, contrast=["condition", treated_label, control_label])
        stat_res.summary()

        results_df = stat_res.results_df.reset_index()
        results_df.columns = ["gene"] + list(results_df.columns[1:])

        # Rename columns to standard format
        results_df = results_df.rename(columns={
            "log2FoldChange": "lfc_mean",
            "pvalue": "pval",
            "padj": "fdr",
        })

        # Call DE genes (FDR < 0.05 and |LFC| > 0.5)
        results_df["is_de"] = (
            (results_df["fdr"] < 0.05) &
            (np.abs(results_df["lfc_mean"]) > 0.5) &
            results_df["fdr"].notna()
        )
        results_df["direction"] = np.sign(results_df["lfc_mean"]).astype(int)

        return results_df[["gene", "lfc_mean", "pval", "fdr", "is_de", "direction"]]

    except Exception as e:
        logger.error(f"  pyDESeq2 failed: {e}")
        # Fallback to simple fold change calculation
        logger.info("  Falling back to simple fold change calculation...")

        # Calculate mean per condition
        ctrl_samples = metadata_df[metadata_df["condition"] == control_label].index
        treat_samples = metadata_df[metadata_df["condition"] == treated_label].index

        ctrl_idx = [list(samples).index(s) for s in ctrl_samples]
        treat_idx = [list(samples).index(s) for s in treat_samples]

        mean_ctrl = count_matrix[ctrl_idx].mean(axis=0) + 1
        mean_treat = count_matrix[treat_idx].mean(axis=0) + 1
        lfc = np.log2(mean_treat / mean_ctrl)

        results_df = pd.DataFrame({
            "gene": adata.var_names,
            "lfc_mean": lfc,
            "pval": np.nan,
            "fdr": np.nan,
            "is_de": np.abs(lfc) > 0.5,
            "direction": np.sign(lfc).astype(int),
        })
        return results_df


def run_raw_benchmark(
    adata: AnnData,
    output_dir: Path,
    batch_key: str = "batch",
    condition_key: str = "condition",
    celltype_key: str = "celltype",
) -> Dict[str, Any]:
    """Run raw baseline benchmark.

    Parameters
    ----------
    adata : AnnData
        Input data with raw counts.
    output_dir : Path
        Output directory for results.
    batch_key, condition_key, celltype_key : str
        Column names for batch, condition, and cell type labels.

    Returns
    -------
    Dict
        Benchmark results.
    """
    method_dir = output_dir / "raw"
    method_dir.mkdir(parents=True, exist_ok=True)

    log = setup_logging(method_dir, name="raw_benchmark", console=True)

    log.info("=" * 60)
    log.info("Raw Baseline Benchmark")
    log.info("=" * 60)
    log.info(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log.info(f"Data shape: {adata.shape}")
    log.info(f"No normalization, no HVG selection, no batch correction")

    set_random_seed(42)

    result = {"method": "raw"}

    # Create wrapper and "train" (no-op)
    wrapper = RawWrapper()

    train_start = time.time()
    wrapper.train(adata, batch_key=batch_key, condition_key=condition_key)
    training_time = time.time() - train_start
    result["training_time"] = training_time
    log.info(f"Training time: {training_time:.1f}s")

    # Get "corrected" data (raw with PCA embedding)
    adata_raw = wrapper.correct(adata)

    # Save model marker
    wrapper.save(method_dir / "model")

    # Compute and save UMAP
    log.info("Computing UMAP...")
    figures_dir = method_dir / "figures"
    figures_dir.mkdir(exist_ok=True)

    umap_result = wrapper.get_umap(adata_raw)
    if "latent" in umap_result:
        umap_df = pd.DataFrame(
            umap_result["latent"],
            columns=["UMAP1", "UMAP2"],
        )
        umap_df["batch"] = adata_raw.obs[batch_key].values
        umap_df["celltype"] = adata_raw.obs[celltype_key].values
        umap_df["condition"] = adata_raw.obs[condition_key].values
        umap_df.to_csv(figures_dir / "raw_latent.csv", index=False)
        log.info(f"Saved UMAP to {figures_dir / 'raw_latent.csv'}")

    # Evaluate latent space (scib-metrics)
    log.info("Evaluating latent space (scib-metrics)...")
    try:
        latent_metrics = evaluate_latent_space(
            adata_raw,
            embedding_key="X_emb",
            batch_key=batch_key,
            label_key=celltype_key,
        )
        result.update(latent_metrics)
        log.info(f"  Batch correction score: {latent_metrics.get('batch_correction', 'N/A'):.4f}")
        log.info(f"  Bio conservation score: {latent_metrics.get('bio_conservation', 'N/A'):.4f}")
        log.info(f"  Total score: {latent_metrics.get('total', 'N/A'):.4f}")
    except Exception as e:
        log.error(f"Latent space evaluation failed: {e}")

    # Run DE detection
    log.info("Running DE detection (Pseudobulk DESeq2 on raw counts)...")
    try:
        de_results = run_de_pseudobulk(
            adata_raw,
            sample_key="sample",
            condition_key=condition_key,
        )

        # Save DE results
        de_results.to_csv(method_dir / "de_results.csv", index=False)
        log.info(f"Saved DE results to {method_dir / 'de_results.csv'}")

        # Evaluate DE detection
        gt_is_de, gt_lfc = get_ground_truth_de(adata)
        de_metrics = evaluate_de_detection(
            pred_is_de=de_results["is_de"].values,
            pred_lfc=de_results["lfc_mean"].values,
            gt_is_de=gt_is_de,
            gt_lfc=gt_lfc,
        )
        result.update(de_metrics)
        log.info(f"  DE F1 score: {de_metrics.get('de_f1', 'N/A'):.4f}")
        log.info(f"  DE precision: {de_metrics.get('de_precision', 'N/A'):.4f}")
        log.info(f"  DE recall: {de_metrics.get('de_recall', 'N/A'):.4f}")
    except Exception as e:
        log.error(f"DE detection failed: {e}")

    # Save metrics
    metrics_dir = method_dir / "metrics"
    metrics_dir.mkdir(exist_ok=True)

    metrics_output = {
        "timestamp": datetime.now().isoformat(),
        "method": "raw",
        "metrics": result,
    }

    with open(metrics_dir / "metrics.json", "w") as f:
        json.dump(metrics_output, f, indent=2, default=lambda x: float(x) if isinstance(x, np.floating) else x)

    log.info(f"Saved metrics to {metrics_dir / 'metrics.json'}")

    log.info("=" * 60)
    log.info("Raw baseline benchmark complete!")
    log.info("=" * 60)

    return result


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Raw Baseline Benchmark",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--input", type=str, required=True,
                        help="Path to input h5ad file")
    parser.add_argument("--output-dir", type=str, required=True,
                        help="Output directory for results")

    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)

    print(f"Loading data from {input_path}...")
    adata = sc.read_h5ad(input_path)
    print(f"Data shape: {adata.shape}")

    result = run_raw_benchmark(
        adata,
        output_dir=output_dir,
    )

    print("\n" + "=" * 60)
    print("RAW BASELINE RESULTS")
    print("=" * 60)
    for key, value in result.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
