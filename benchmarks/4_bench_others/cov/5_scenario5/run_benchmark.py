#!/usr/bin/env python
"""Multi-method benchmark on Scenario 1 simulation data.

Compares scDistill with other batch correction methods using wrappers.

Usage:
    python benchmarks/4_bench_others/1_scenario1/run_benchmark.py
    python benchmarks/4_bench_others/1_scenario1/run_benchmark.py --methods scvi,scdistill
    python benchmarks/4_bench_others/1_scenario1/run_benchmark.py --no-cache
"""
import argparse
import json
import sys
import random
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional

import numpy as np
import pandas as pd
import scanpy as sc
import torch
from anndata import AnnData


# Set random seeds for reproducibility
def set_seed(seed: int = 42):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

set_seed(42)


class TeeLogger:
    """Write to both stdout and a log file."""

    def __init__(self, log_path: Path):
        self.terminal = sys.stdout
        self.log_path = log_path
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_file = open(log_path, "w")

    def write(self, message):
        self.terminal.write(message)
        self.log_file.write(message)
        self.log_file.flush()

    def flush(self):
        self.terminal.flush()
        self.log_file.flush()

    def close(self):
        self.log_file.close()


# Add project paths
# Path: 1_scenario1 -> cov -> 4_bench_others -> benchmarks -> scDistill (project root)
PROJECT_ROOT = Path(__file__).parent.parent.parent.parent.parent
BENCHMARK_DIR = Path(__file__).parent
COV_DIR = Path(__file__).parent.parent
WRAPPERS_DIR = COV_DIR / "wrappers"
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(COV_DIR))
sys.path.insert(0, str(BENCHMARK_DIR))

from config import BenchmarkConfig


def aggregate_umaps(config: 'BenchmarkConfig', viz_dir: Path):
    """Aggregate all cached UMAP files into combined_umap.csv."""
    cache_dir = config.results_dir / "cache"
    if not cache_dir.exists():
        print("  No cache directory found")
        return

    # Start with metadata from the data file
    adata = sc.read_h5ad(config.data_path)
    combined = pd.DataFrame({
        "index": adata.obs_names.tolist(),
        "batch": adata.obs[config.batch_key].values,
        "condition": adata.obs[config.condition_key].values,
        "celltype": adata.obs[config.celltype_key].values,
    })

    # Find all cached UMAP files
    umap_files = list(cache_dir.glob("*/umap.csv"))
    if not umap_files:
        print("  No cached UMAP files found")
        return

    for umap_file in umap_files:
        method_name = umap_file.parent.name
        try:
            umap_df = pd.read_csv(umap_file)
            # Get UMAP columns (exclude 'index')
            umap_cols = [c for c in umap_df.columns if c != "index"]
            for col in umap_cols:
                combined[col] = umap_df[col].values
            print(f"    Added {method_name} UMAP")
        except Exception as e:
            print(f"    Warning: Could not load {method_name} UMAP: {e}")

    combined.to_csv(viz_dir / "combined_umap.csv", index=False)
    print(f"  Saved combined UMAP to {viz_dir / 'combined_umap.csv'}")


def aggregate_metrics(config: 'BenchmarkConfig', viz_dir: Path):
    """Aggregate all cached results.json files into metrics_data.csv."""
    cache_dir = config.results_dir / "cache"
    if not cache_dir.exists():
        print("  No cache directory found")
        return

    # Find all cached results files
    results_files = list(cache_dir.glob("*/results.json"))
    if not results_files:
        print("  No cached results files found")
        return

    # Collect all metrics from all methods
    all_results = {}
    all_metrics = set()

    for results_file in results_files:
        method_name = results_file.parent.name
        try:
            with open(results_file) as f:
                data = json.load(f)
            all_results[method_name] = data
            for key, value in data.items():
                if key != "method" and isinstance(value, (int, float)):
                    all_metrics.add(key)
            print(f"    Loaded {method_name} results")
        except Exception as e:
            print(f"    Warning: Could not load {method_name} results: {e}")

    # Build metrics DataFrame
    metrics_data = []
    for metric in sorted(all_metrics):
        row = {"metric": metric}
        for method_name, data in all_results.items():
            row[method_name] = data.get(metric, np.nan)
        metrics_data.append(row)

    metrics_df = pd.DataFrame(metrics_data)
    metrics_df.to_csv(viz_dir / "metrics_data.csv", index=False)
    print(f"  Saved metrics to {viz_dir / 'metrics_data.csv'}")


# Method registry
METHOD_REGISTRY = {
    "scvi": {
        "wrapper_class": "scVIWrapper",
        "needs_raw_counts": True,
        "outputs_expression": True,
        "has_native_de": True,
    },
    "harmonypy": {
        "wrapper_class": "HarmonypyWrapper",
        "needs_raw_counts": False,
        "outputs_expression": False,  # Only embedding
        "has_native_de": False,
    },
    "scdistill": {
        "wrapper_class": "scDistillWrapper",
        "needs_raw_counts": True,  # scDistill handles CPM + log2 normalization internally
        "outputs_expression": True,
        "has_native_de": True,
    },
    "fastmnn": {
        "wrapper_class": "fastMNNWrapper",
        "needs_raw_counts": False,
        "outputs_expression": False,  # reconstructed is not log-expression
        "has_native_de": False,
        "requires_r": True,
    },
    "liger": {
        "wrapper_class": "LIGERWrapper",
        "needs_raw_counts": False,
        "outputs_expression": False,  # quantile-normalized, not log-expression
        "has_native_de": False,
        "requires_r": True,
    },
    "scanvi": {
        "wrapper_class": "scANVIWrapper",
        "needs_raw_counts": True,
        "outputs_expression": True,
        "has_native_de": True,
        "requires_labels": True,
    },
    "bbknn": {
        "wrapper_class": "BBKNNWrapper",
        "needs_raw_counts": False,
        "outputs_expression": False,  # Only graph
        "has_native_de": False,
    },
    "scgen": {
        "wrapper_class": "scGenWrapper",
        "needs_raw_counts": False,  # Uses log-normalized
        "outputs_expression": True,
        "has_native_de": False,
        "requires_labels": True,
    },
    "scdisinfact": {
        "wrapper_class": "scDisInFactWrapper",
        "needs_raw_counts": False,  # Uses log-normalized
        "outputs_expression": True,
        "has_native_de": False,
    },
    "scarches": {
        "wrapper_class": "scArchesWrapper",
        "needs_raw_counts": True,
        "outputs_expression": True,
        "has_native_de": False,
    },
}


def get_wrapper_class(method_name: str):
    """Dynamically import and return wrapper class."""
    if method_name.lower() not in METHOD_REGISTRY:
        raise ValueError(f"Unknown method: {method_name}. Available: {list(METHOD_REGISTRY.keys())}")

    # Import from wrappers package
    method = method_name.lower()
    if method == "scvi":
        from wrappers.scvi_wrapper import scVIWrapper
        return scVIWrapper
    elif method == "harmonypy":
        from wrappers.harmonypy_wrapper import HarmonypyWrapper
        return HarmonypyWrapper
    elif method == "scdistill":
        from wrappers.scdistill_wrapper import scDistillWrapper
        return scDistillWrapper
    elif method == "fastmnn":
        from wrappers.fastmnn_wrapper import fastMNNWrapper
        return fastMNNWrapper
    elif method == "liger":
        from wrappers.liger_wrapper import LIGERWrapper
        return LIGERWrapper
    elif method == "scanvi":
        from wrappers.scanvi_wrapper import scANVIWrapper
        return scANVIWrapper
    elif method == "bbknn":
        from wrappers.bbknn_wrapper import BBKNNWrapper
        return BBKNNWrapper
    elif method == "scgen":
        from wrappers.scgen_wrapper import scGenWrapper
        return scGenWrapper
    elif method == "scdisinfact":
        from wrappers.scdisinfact_wrapper import scDisInFactWrapper
        return scDisInFactWrapper
    elif method == "scarches":
        from wrappers.scarches_wrapper import scArchesWrapper
        return scArchesWrapper
    else:
        raise ValueError(f"Unknown method: {method_name}")


def prepare_adata(
    adata: AnnData,
    needs_raw_counts: bool = False,
) -> AnnData:
    """Prepare AnnData for a specific method."""
    if needs_raw_counts:
        # Use raw counts for scVI, scDistill, etc.
        if "counts" in adata.layers:
            X = adata.layers["counts"]
        else:
            X = adata.X

        adata_prep = AnnData(
            X=X.copy() if hasattr(X, 'copy') else X,
            obs=adata.obs.copy(),
            var=adata.var.copy(),
        )
        # Keep raw counts in layers for methods that need it (e.g., scDistill)
        adata_prep.layers["counts"] = adata_prep.X.copy()
    else:
        # Use log-normalized for other methods
        if "counts" in adata.layers:
            X = adata.layers["counts"]
        else:
            X = adata.X

        adata_prep = AnnData(
            X=X.copy() if hasattr(X, 'copy') else X,
            obs=adata.obs.copy(),
            var=adata.var.copy(),
        )
        sc.pp.normalize_total(adata_prep, target_sum=1e4)
        sc.pp.log1p(adata_prep)

    return adata_prep


def evaluate_latent_space(
    embedding: np.ndarray,
    adata: AnnData,
    batch_key: str = "batch",
    condition_key: str = "condition",
    celltype_key: str = "celltype",
    n_jobs: int = 4,
) -> Dict[str, float]:
    """Evaluate latent space quality using scIB metrics."""
    from sklearn.metrics import silhouette_score

    embedding = np.asarray(embedding)
    metrics = {}

    try:
        from scib_metrics.benchmark import Benchmarker, BioConservation, BatchCorrection

        # Create temporary AnnData with embedding
        adata_eval = adata.copy()
        adata_eval.obsm["X_emb"] = embedding

        # Run benchmarker
        bm = Benchmarker(
            adata_eval,
            batch_key=batch_key,
            label_key=celltype_key,
            embedding_obsm_keys=["X_emb"],
            bio_conservation_metrics=BioConservation(),
            batch_correction_metrics=BatchCorrection(),
            n_jobs=n_jobs,
        )
        bm.benchmark()

        # Get results
        df = bm.get_results(min_max_scale=False)

        if "X_emb" in df.index:
            row = df.loc["X_emb"]
            for metric_name in row.index:
                if metric_name not in ["Metric Type"]:
                    value = row[metric_name]
                    clean_name = metric_name.lower().replace(" ", "_")
                    metrics[clean_name] = float(value) if pd.notna(value) else np.nan

        print(f"  scIB metrics: {len(metrics)} metrics calculated")

    except Exception as e:
        print(f"  Warning: scIB benchmark failed: {e}")
        import traceback
        traceback.print_exc()

    # Condition preservation (custom metric)
    try:
        condition_labels = adata.obs[condition_key].values
        cond_asw = silhouette_score(embedding, condition_labels)
        metrics["condition_asw"] = float((cond_asw + 1) / 2)
    except Exception as e:
        print(f"  Warning: condition_asw failed: {e}")
        metrics["condition_asw"] = np.nan

    return metrics


def find_optimal_lfc_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
    method: str = "youden",
) -> float:
    """Find optimal LFC threshold using ROC-AUC (Youden's J statistic)."""
    from sklearn.metrics import roc_curve

    if method == "youden":
        fpr, tpr, thresholds = roc_curve(y_true, y_score)
        j_scores = tpr - fpr
        optimal_idx = np.argmax(j_scores)
        return thresholds[optimal_idx]
    else:
        raise ValueError(f"Unknown method: {method}")


def run_de_on_corrected(
    adata_corrected: AnnData,
    condition_key: str = "condition",
    sample_key: str = "sample",
    fdr_threshold: float = 0.05,
    ground_truth_de: np.ndarray = None,  # For optimal threshold detection
) -> pd.DataFrame:
    """Run pseudobulk DE analysis on corrected expression matrix.

    Uses Wilcoxon rank-sum test on pseudobulk samples.
    If ground_truth_de is provided, uses ROC-AUC to find optimal LFC threshold.
    """
    from scipy.stats import ranksums
    from statsmodels.stats.multitest import multipletests

    conditions = adata_corrected.obs[condition_key].unique()
    if len(conditions) != 2:
        raise ValueError(f"Expected 2 conditions, got {len(conditions)}")

    cond1, cond2 = conditions[0], conditions[1]

    # Create pseudobulk samples
    samples = adata_corrected.obs[sample_key].unique()
    pseudobulk = {}

    for sample in samples:
        mask = adata_corrected.obs[sample_key] == sample
        if mask.sum() > 0:
            X_sample = adata_corrected.X[mask]
            if hasattr(X_sample, 'toarray'):
                X_sample = X_sample.toarray()
            pseudobulk[sample] = X_sample.mean(axis=0)

    # Split by condition
    cond1_samples = [s for s in samples if adata_corrected.obs.loc[adata_corrected.obs[sample_key] == s, condition_key].iloc[0] == cond1]
    cond2_samples = [s for s in samples if adata_corrected.obs.loc[adata_corrected.obs[sample_key] == s, condition_key].iloc[0] == cond2]

    # Calculate LFC and p-values for each gene
    results = []
    for i, gene in enumerate(adata_corrected.var_names):
        vals1 = [pseudobulk[s][i] for s in cond1_samples if s in pseudobulk]
        vals2 = [pseudobulk[s][i] for s in cond2_samples if s in pseudobulk]

        if len(vals1) < 2 or len(vals2) < 2:
            continue

        mean1, mean2 = np.mean(vals1), np.mean(vals2)
        lfc = mean2 - mean1  # Already log-scale

        try:
            stat, pval = ranksums(vals1, vals2)
        except Exception:
            pval = 1.0

        results.append({
            "gene": gene,
            "lfc": lfc,
            "pval": pval,
            "mean1": mean1,
            "mean2": mean2,
        })

    df = pd.DataFrame(results)
    if len(df) == 0:
        return df

    # FDR correction
    _, fdr, _, _ = multipletests(df["pval"].values, method="fdr_bh")
    df["fdr"] = fdr

    # Find optimal LFC threshold using ROC-AUC if ground truth provided
    if ground_truth_de is not None:
        try:
            # Map to gene order
            gene_to_idx = {g: i for i, g in enumerate(df["gene"])}
            y_true = np.array([ground_truth_de[i] for i, g in enumerate(adata_corrected.var_names) if g in gene_to_idx])
            y_score = np.abs(df["lfc"].values)

            optimal_lfc = find_optimal_lfc_threshold(y_true.astype(int), y_score)
            lfc_threshold = max(0.1, optimal_lfc)  # Minimum 0.1
            print(f"    Optimal LFC threshold (ROC-AUC): {lfc_threshold:.3f}")
        except Exception as e:
            print(f"    Warning: Could not find optimal threshold: {e}, using 0.25")
            lfc_threshold = 0.25
    else:
        lfc_threshold = 0.25

    # Determine DE status
    df["is_de"] = (df["fdr"] < fdr_threshold) & (np.abs(df["lfc"]) > lfc_threshold)
    df["lfc_threshold_used"] = lfc_threshold

    return df


def evaluate_de_detection(
    de_results: pd.DataFrame,
    ground_truth_var: pd.DataFrame,
    fdr_threshold: float = 0.05,
    lfc_threshold: float = 0.25,
) -> Dict[str, float]:
    """Evaluate DE detection against ground truth."""
    from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score

    metrics = {}

    if "is_de_gene" not in ground_truth_var.columns:
        print("  Warning: No ground truth DE genes found")
        return metrics

    if len(de_results) == 0:
        print("  Warning: No DE results")
        return metrics

    # Map ground truth to gene order
    gt_de = ground_truth_var["is_de_gene"].values
    gt_lfc = ground_truth_var.get("de_log2fc", pd.Series(0, index=ground_truth_var.index)).values

    # Map predictions to gene order
    gene_to_de = dict(zip(de_results["gene"], de_results["is_de"]))
    gene_to_lfc = dict(zip(de_results["gene"], de_results["lfc"]))

    pred_de = np.array([gene_to_de.get(g, False) for g in ground_truth_var.index])
    pred_lfc = np.array([gene_to_lfc.get(g, 0.0) for g in ground_truth_var.index])

    # Calculate metrics
    metrics["de_precision"] = float(precision_score(gt_de, pred_de, zero_division=0))
    metrics["de_recall"] = float(recall_score(gt_de, pred_de, zero_division=0))
    metrics["de_f1"] = float(f1_score(gt_de, pred_de, zero_division=0))
    metrics["de_accuracy"] = float(accuracy_score(gt_de, pred_de))

    # Direction agreement for true positives
    # Standard: positive LFC = group2 > group1 (treated > control)
    tp_mask = gt_de & pred_de
    if tp_mask.sum() > 0:
        direction_match = np.sign(pred_lfc[tp_mask]) == np.sign(gt_lfc[tp_mask])
        metrics["de_direction"] = float(direction_match.mean())
    else:
        metrics["de_direction"] = np.nan

    metrics["de_n_pred"] = int(pred_de.sum())
    metrics["de_n_true"] = int(gt_de.sum())
    metrics["de_n_tp"] = int(tp_mask.sum())

    return metrics


def run_method(
    method_name: str,
    adata: AnnData,
    config: BenchmarkConfig,
    use_cache: bool = True,
) -> Dict[str, Any]:
    """Run a single method and return results."""
    import time

    print(f"\n{'='*60}")
    print(f"Running {method_name}")
    print("=" * 60)

    method_info = METHOD_REGISTRY[method_name.lower()]
    wrapper_class = get_wrapper_class(method_name)
    cache_dir = config.get_cache_dir(method_name)
    model_cache_dir = config.get_model_cache_dir(method_name)

    results = {"method": method_name}
    cached_execution_time = None  # Track cached execution time
    training_time = None  # Track actual training time

    # Prepare data
    adata_prep = prepare_adata(adata, needs_raw_counts=method_info["needs_raw_counts"])

    # Train or load from cache
    if use_cache and model_cache_dir.exists():
        print(f"  Loading cached model from {model_cache_dir}")
        # Load cached execution_time from results.json if available
        results_cache_path = config.get_results_cache_path(method_name)
        if results_cache_path.exists():
            try:
                with open(results_cache_path, "r") as f:
                    cached_results = json.load(f)
                    cached_execution_time = cached_results.get("execution_time")
                    if cached_execution_time:
                        print(f"  Using cached execution_time: {cached_execution_time:.1f}s")
            except Exception:
                pass
        try:
            if method_name.lower() == "scdistill":
                wrapper = wrapper_class.load(model_cache_dir, adata=adata_prep)
            elif method_name.lower() == "scvi":
                import scvi
                scvi.model.SCVI.setup_anndata(adata_prep, batch_key=config.batch_key)
                wrapper = wrapper_class()
                wrapper.model = scvi.model.SCVI.load(str(model_cache_dir / "scvi_model"), adata=adata_prep)
                wrapper.is_trained = True
            elif method_name.lower() == "scanvi":
                import scvi
                scvi.model.SCANVI.setup_anndata(
                    adata_prep, batch_key=config.batch_key,
                    labels_key=config.celltype_key, unlabeled_category="Unknown"
                )
                wrapper = wrapper_class()
                wrapper.model = scvi.model.SCANVI.load(str(model_cache_dir / "scanvi_model"), adata=adata_prep)
                wrapper.is_trained = True
            elif method_name.lower() == "scgen":
                wrapper = wrapper_class.load(model_cache_dir, adata=adata_prep)
            else:
                # Methods without persistent cache - retrain
                wrapper = wrapper_class()
                wrapper.train(adata_prep, batch_key=config.batch_key)
                cached_execution_time = None  # Retrained, so measure time
        except Exception as e:
            print(f"  Warning: Failed to load cache, retraining: {e}")
            import traceback
            traceback.print_exc()
            wrapper = wrapper_class(n_epochs=config.max_epochs)
            wrapper.train(adata_prep, batch_key=config.batch_key)
            model_cache_dir.mkdir(parents=True, exist_ok=True)
            cached_execution_time = None  # Retrained, so measure time
            try:
                wrapper.save(model_cache_dir)
            except Exception:
                pass
    else:
        print(f"  Training new model...")
        train_start_time = time.time()  # Start timing training

        if method_name.lower() == "scdistill":
            wrapper = wrapper_class(
                n_hidden=config.n_hidden,
                n_layers_encoder=config.n_layers,
                n_layers_decoder=config.n_layers,
                n_epochs=config.max_epochs,
            )
            wrapper.train(
                adata_prep,
                batch_key=config.batch_key,
                condition_key=config.condition_key,
            )
        elif method_name.lower() == "scvi":
            wrapper = wrapper_class(
                n_latent=config.n_latent,
                n_epochs=config.max_epochs,
            )
            wrapper.train(adata_prep, batch_key=config.batch_key)
        elif method_name.lower() == "scanvi":
            wrapper = wrapper_class(
                n_latent=config.n_latent,
                n_epochs=config.max_epochs,
            )
            wrapper.train(
                adata_prep,
                batch_key=config.batch_key,
                labels_key=config.celltype_key,
            )
        elif method_name.lower() == "scgen":
            wrapper = wrapper_class(n_epochs=config.max_epochs)
            wrapper.train(
                adata_prep,
                batch_key=config.batch_key,
                labels_key=config.celltype_key,
            )
        elif method_name.lower() == "scdisinfact":
            wrapper = wrapper_class(n_epochs=config.max_epochs)
            wrapper.train(
                adata_prep,
                batch_key=config.batch_key,
                condition_key=config.condition_key,
            )
        else:
            wrapper = wrapper_class()
            wrapper.train(adata_prep, batch_key=config.batch_key)

        # Record training time (before saving)
        training_time = time.time() - train_start_time
        print(f"  Training completed in {training_time:.1f} seconds")

        # Save model to cache (not included in training time)
        model_cache_dir.mkdir(parents=True, exist_ok=True)
        try:
            wrapper.save(model_cache_dir)
            print(f"  Model saved to {model_cache_dir}")
        except Exception as e:
            print(f"  Warning: Could not save model: {e}")

    # Get corrected data
    adata_corrected = wrapper.correct(adata_prep)

    # Debug: print corrected expression scale
    X_corr = adata_corrected.X
    if hasattr(X_corr, 'toarray'):
        X_corr = X_corr.toarray()
    print(f"  Corrected X: range=[{X_corr.min():.3f}, {X_corr.max():.3f}], mean={X_corr.mean():.3f}")

    # Get embedding
    if wrapper.outputs_embedding and "X_emb" in adata_corrected.obsm:
        embedding = adata_corrected.obsm["X_emb"]
    else:
        # Compute PCA on corrected expression
        sc.pp.pca(adata_corrected, n_comps=min(50, adata_corrected.n_vars - 1))
        embedding = adata_corrected.obsm["X_pca"]

    # Evaluate latent space
    print(f"\n  Evaluating latent space...")
    latent_metrics = evaluate_latent_space(
        embedding,
        adata_prep,
        batch_key=config.batch_key,
        condition_key=config.condition_key,
        celltype_key=config.celltype_key,
        n_jobs=config.n_jobs,
    )
    results.update(latent_metrics)

    # DE detection evaluation
    print(f"\n  Evaluating DE detection...")
    try:
        method_info = METHOD_REGISTRY[method_name.lower()]

        if method_info.get("has_native_de", False) and method_name.lower() == "scdistill":
            # Use scDistill's native DE method with optimal threshold detection
            conditions = adata.obs[config.condition_key].unique()

            # First pass: get all LFCs without threshold
            de_results_raw = wrapper.model.differential_expression(
                adata=adata_prep,
                groupby=config.condition_key,
                group1=str(conditions[0]),
                group2=str(conditions[1]),
                sample_key="sample",
                how="pseudobulk",
                min_cells_per_sample=5,
                lfc_threshold=0.0,
                fdr_threshold=1.0,
            )

            # Find optimal LFC threshold using ROC-AUC
            gt_de = adata.var["is_de_gene"].values if "is_de_gene" in adata.var.columns else None
            if gt_de is not None:
                gene_to_lfc = dict(zip(de_results_raw["gene"], de_results_raw["lfc"]))
                # scDistill LFC is log2(group1/group2), negate for standard convention
                pred_lfc_all = np.array([-gene_to_lfc.get(g, 0.0) for g in adata.var_names])

                try:
                    optimal_lfc = find_optimal_lfc_threshold(gt_de.astype(int), np.abs(pred_lfc_all))
                    lfc_threshold = max(0.1, optimal_lfc)
                    print(f"    Optimal LFC threshold (ROC-AUC): {lfc_threshold:.3f}")
                except Exception as e:
                    print(f"    Warning: Could not find optimal threshold: {e}, using 0.25")
                    lfc_threshold = 0.25
            else:
                lfc_threshold = 0.25

            # Second pass: apply optimal threshold
            de_results = wrapper.model.differential_expression(
                adata=adata_prep,
                groupby=config.condition_key,
                group1=str(conditions[0]),
                group2=str(conditions[1]),
                sample_key="sample",
                how="pseudobulk",
                min_cells_per_sample=5,
                lfc_threshold=lfc_threshold,
                fdr_threshold=0.05,
            )
            # scDistill LFC is log2(group1/group2), negate to get standard convention
            de_results["lfc"] = -de_results["lfc"]

        elif method_info.get("has_native_de", False) and method_name.lower() == "scvi":
            # Use scVI's native Bayesian DE method (same as benchmarks/2_bench_other)
            conditions = adata.obs[config.condition_key].unique()
            print(f"    Using scVI native Bayesian DE method")

            # scVI's differential_expression returns Bayesian DE results
            de_df = wrapper.model.differential_expression(
                groupby=config.condition_key,
                group1=str(conditions[0]),
                group2=str(conditions[1]),
            )

            # Compute LFC from normalized means
            # group1 = control (reference), group2 = treated (comparison)
            # LFC = log2(treated / control) = log2(mean2 / mean1)
            mean1 = de_df["raw_normalized_mean1"].values  # group1
            mean2 = de_df["raw_normalized_mean2"].values  # group2
            lfc = np.log2((mean2 + 1e-10) / (mean1 + 1e-10))

            # proba_m1 is probability that gene is DE
            proba_de = de_df["proba_m1"].values if "proba_m1" in de_df.columns else np.zeros(len(de_df))

            # Find optimal threshold using ROC-AUC on proba_de
            gt_de = adata.var["is_de_gene"].values if "is_de_gene" in adata.var.columns else None
            if gt_de is not None:
                # Map genes to adata order
                gene_to_idx = {g: i for i, g in enumerate(de_df.index)}
                proba_ordered = np.array([proba_de[gene_to_idx[g]] if g in gene_to_idx else 0.0
                                          for g in adata.var_names])
                lfc_ordered = np.array([lfc[gene_to_idx[g]] if g in gene_to_idx else 0.0
                                        for g in adata.var_names])

                try:
                    # Use proba_de * |LFC| as score for optimal threshold
                    combined_score = proba_ordered * np.abs(lfc_ordered)
                    optimal_threshold = find_optimal_lfc_threshold(gt_de.astype(int), combined_score)
                    print(f"    Optimal combined threshold: {optimal_threshold:.3f}")
                except Exception as e:
                    print(f"    Warning: Could not find optimal threshold: {e}")

            # Standard scVI threshold: proba_m1 > 0.95 (i.e., fdr < 0.05)
            fdr_threshold = config.fdr_threshold
            proba_threshold = 1.0 - fdr_threshold  # e.g., fdr=0.05 -> proba=0.95

            # Find optimal LFC threshold
            if gt_de is not None:
                try:
                    optimal_lfc = find_optimal_lfc_threshold(gt_de.astype(int), np.abs(lfc_ordered))
                    lfc_threshold = max(0.1, optimal_lfc)
                    print(f"    Optimal LFC threshold (ROC-AUC): {lfc_threshold:.3f}")
                except Exception as e:
                    print(f"    Warning: Could not find optimal threshold: {e}, using 0.25")
                    lfc_threshold = 0.25
            else:
                lfc_threshold = 0.25

            de_results = pd.DataFrame({
                "gene": de_df.index.values,
                "lfc": lfc,
                "lfc_std": np.nan,
                "pval": proba_de,  # Use proba_m1 as probability of DE
                "fdr": 1.0 - proba_de,  # Convert to FDR-like value
                "is_de": (proba_de > proba_threshold) & (np.abs(lfc) > lfc_threshold),
            })

            n_de = de_results["is_de"].sum()
            print(f"    scVI native DE: {n_de} genes (proba > {proba_threshold:.2f}, |LFC| > {lfc_threshold:.3f})")

        elif method_info.get("has_native_de", False) and method_name.lower() == "scanvi":
            # Use scANVI's native Bayesian DE method (same as scVI)
            conditions = adata.obs[config.condition_key].unique()
            print(f"    Using scANVI native Bayesian DE method")

            # scANVI's differential_expression returns Bayesian DE results
            de_df = wrapper.model.differential_expression(
                groupby=config.condition_key,
                group1=str(conditions[0]),
                group2=str(conditions[1]),
            )

            # Compute LFC from normalized means
            mean1 = de_df["raw_normalized_mean1"].values
            mean2 = de_df["raw_normalized_mean2"].values
            lfc = np.log2((mean2 + 1e-10) / (mean1 + 1e-10))

            # proba_m1 is probability that gene is DE
            proba_de = de_df["proba_m1"].values if "proba_m1" in de_df.columns else np.zeros(len(de_df))

            # Find optimal threshold using ROC-AUC
            gt_de = adata.var["is_de_gene"].values if "is_de_gene" in adata.var.columns else None
            lfc_threshold = 0.25
            if gt_de is not None:
                gene_to_idx = {g: i for i, g in enumerate(de_df.index)}
                lfc_ordered = np.array([lfc[gene_to_idx[g]] if g in gene_to_idx else 0.0
                                        for g in adata.var_names])
                try:
                    optimal_lfc = find_optimal_lfc_threshold(gt_de.astype(int), np.abs(lfc_ordered))
                    lfc_threshold = max(0.1, optimal_lfc)
                    print(f"    Optimal LFC threshold (ROC-AUC): {lfc_threshold:.3f}")
                except Exception as e:
                    print(f"    Warning: Could not find optimal threshold: {e}, using 0.25")

            # Standard threshold: proba_m1 > 0.95
            fdr_threshold = config.fdr_threshold
            proba_threshold = 1.0 - fdr_threshold

            de_results = pd.DataFrame({
                "gene": de_df.index.values,
                "lfc": lfc,
                "lfc_std": np.nan,
                "pval": proba_de,
                "fdr": 1.0 - proba_de,
                "is_de": (proba_de > proba_threshold) & (np.abs(lfc) > lfc_threshold),
            })

            n_de = de_results["is_de"].sum()
            print(f"    scANVI native DE: {n_de} genes (proba > {proba_threshold:.2f}, |LFC| > {lfc_threshold:.3f})")

        elif method_info.get("outputs_expression", False):
            # Run DE on corrected expression with optimal threshold detection
            # (fallback for methods without native DE)
            gt_de = adata.var["is_de_gene"].values if "is_de_gene" in adata.var.columns else None
            de_results = run_de_on_corrected(
                adata_corrected,
                condition_key=config.condition_key,
                sample_key="sample",
                fdr_threshold=0.05,
                ground_truth_de=gt_de,
            )
        else:
            print(f"  Skipping DE evaluation (method does not output expression)")
            de_results = pd.DataFrame()

        if len(de_results) > 0:
            de_metrics = evaluate_de_detection(de_results, adata.var)
            results.update(de_metrics)
            print(f"  DE metrics: precision={de_metrics.get('de_precision', 0):.3f}, "
                  f"recall={de_metrics.get('de_recall', 0):.3f}, "
                  f"F1={de_metrics.get('de_f1', 0):.3f}")

    except Exception as e:
        print(f"  Warning: DE evaluation failed: {e}")
        import traceback
        traceback.print_exc()

    # Store embedding and corrected data for visualization
    results["embedding"] = embedding
    results["adata_corrected"] = adata_corrected
    results["wrapper"] = wrapper

    # Record execution time (training only, excluding model save and evaluation)
    if cached_execution_time is not None:
        results["execution_time"] = cached_execution_time
        print(f"\n  Training time (cached): {cached_execution_time:.1f} seconds")
    elif training_time is not None:
        results["execution_time"] = training_time
        print(f"\n  Training time: {training_time:.1f} seconds")
    else:
        # Fallback (should not happen)
        results["execution_time"] = 0.0
        print(f"\n  Warning: No training time recorded")

    # Save results to cache (metrics only, not arrays)
    results_cache_path = config.get_results_cache_path(method_name)
    results_cache_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        # Filter out non-serializable objects
        results_to_cache = {
            k: v for k, v in results.items()
            if k not in ["embedding", "adata_corrected", "wrapper"]
            and isinstance(v, (int, float, str, bool, type(None)))
        }
        with open(results_cache_path, "w") as f:
            json.dump(results_to_cache, f, indent=2)
        print(f"  Results cached to {results_cache_path}")
    except Exception as e:
        print(f"  Warning: Could not cache results: {e}")

    return results


def run_benchmark(config: BenchmarkConfig, methods: list, use_cache: bool = True) -> Dict[str, Any]:
    """Run the multi-method benchmark."""
    print("=" * 60)
    print("Multi-Method Benchmark: Scenario 1")
    print("=" * 60)

    # Load data
    print(f"\n[1/3] Loading data from {config.data_path}...")
    adata = sc.read_h5ad(config.data_path)
    print(f"  Shape: {adata.shape}")
    print(f"  Batches: {adata.obs[config.batch_key].value_counts().to_dict()}")
    print(f"  Conditions: {adata.obs[config.condition_key].value_counts().to_dict()}")
    print(f"  Cell types: {adata.obs[config.celltype_key].value_counts().to_dict()}")

    # Check for ground truth
    if "is_de_gene" in adata.var.columns:
        n_de = adata.var["is_de_gene"].sum()
        print(f"  Ground truth DE genes: {n_de} ({100*n_de/adata.n_vars:.1f}%)")

    results = {
        "timestamp": datetime.now().isoformat(),
        "data_shape": list(adata.shape),
        "methods": methods,
    }
    all_method_results = []

    # Run each method
    print(f"\n[2/3] Running {len(methods)} methods...")
    for i, method_name in enumerate(methods, 1):
        print(f"\n[{i}/{len(methods)}] {method_name}")
        try:
            method_results = run_method(
                method_name,
                adata,
                config,
                use_cache=use_cache,
            )
            all_method_results.append(method_results)
        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()
            all_method_results.append({"method": method_name, "error": str(e)})

    # Prepare output directories
    results_dir = config.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    viz_dir = results_dir / "visualization"
    viz_dir.mkdir(parents=True, exist_ok=True)

    # Generate and cache UMAP for each method
    print(f"\n[3/3] Generating visualizations...")
    try:
        import umap as umap_lib

        for method_result in all_method_results:
            if "embedding" in method_result:
                method_name = method_result["method"]
                embedding = method_result["embedding"]

                # Check for cached UMAP
                umap_cache_path = config.get_cache_dir(method_name) / "umap.csv"

                if umap_cache_path.exists() and use_cache:
                    print(f"  {method_name}: Loading cached UMAP from {umap_cache_path}")
                else:
                    print(f"  {method_name}: Computing UMAP...")
                    reducer = umap_lib.UMAP(n_neighbors=30, min_dist=0.3, random_state=42)
                    umap_coords = reducer.fit_transform(embedding)

                    # Save to cache
                    umap_cache_path.parent.mkdir(parents=True, exist_ok=True)
                    umap_df = pd.DataFrame({
                        "index": adata.obs_names.tolist(),
                        f"{method_name}_UMAP1": umap_coords[:, 0],
                        f"{method_name}_UMAP2": umap_coords[:, 1],
                    })
                    umap_df.to_csv(umap_cache_path, index=False)
                    print(f"    Saved to {umap_cache_path}")

        # Aggregate all cached UMAPs into combined_umap.csv
        print(f"\n  Aggregating all cached UMAPs...")
        aggregate_umaps(config, viz_dir)

    except Exception as e:
        print(f"  Warning: UMAP generation failed: {e}")
        import traceback
        traceback.print_exc()

    # Aggregate all cached metrics into metrics_data.csv
    print(f"\n  Aggregating all cached metrics...")
    aggregate_metrics(config, viz_dir)

    # Load the aggregated metrics for display
    metrics_df = pd.read_csv(viz_dir / "metrics_data.csv") if (viz_dir / "metrics_data.csv").exists() else pd.DataFrame()

    # Save detailed results
    detailed_results = []
    for method_result in all_method_results:
        row = {k: v for k, v in method_result.items()
               if k not in ["embedding", "adata_corrected", "wrapper"]}
        detailed_results.append(row)

    with open(results_dir / "benchmark_results.json", "w") as f:
        json.dump({"meta": results, "results": detailed_results}, f, indent=2, default=str)

    # Print summary
    print("\n" + "=" * 60)
    print("BENCHMARK SUMMARY")
    print("=" * 60)

    # Get key metrics to display (integration + DE + time)
    key_metrics = [
        # Integration
        "batch_correction", "bio_conservation", "total", "condition_asw",
        # DE detection
        "de_precision", "de_recall", "de_f1", "de_direction",
        # Timing
        "execution_time",
    ]

    header = f"{'Metric':<25}"
    for method_result in all_method_results:
        header += f" {method_result['method']:>12}"
    print(header)
    print("-" * (25 + 13 * len(all_method_results)))

    if len(metrics_df) > 0 and "metric" in metrics_df.columns:
        for metric in key_metrics:
            row_data = metrics_df[metrics_df["metric"] == metric]
            if len(row_data) > 0:
                row = f"{metric:<25}"
                for method_result in all_method_results:
                    method_name = method_result["method"]
                    val = row_data[method_name].values[0] if method_name in row_data.columns else np.nan
                    if pd.notna(val):
                        row += f" {val:>12.3f}"
                    else:
                        row += f" {'N/A':>12}"
                print(row)
    else:
        print("No metrics available")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Multi-method benchmark on Scenario 1 simulation data"
    )
    parser.add_argument(
        "--methods",
        type=str,
        default=None,
        help="Comma-separated list of methods to run (default: all)",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Force retrain all models",
    )

    args = parser.parse_args()
    config = BenchmarkConfig()

    # Determine methods to run
    if args.methods:
        methods = [m.strip().lower() for m in args.methods.split(",")]
    else:
        methods = config.methods

    # Set up logging
    log_dir = config.results_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = log_dir / f"benchmark_{timestamp}.log"

    tee = TeeLogger(log_path)
    sys.stdout = tee
    sys.stderr = tee

    try:
        print(f"Log file: {log_path}")
        print(f"Methods: {methods}")
        results = run_benchmark(config, methods, use_cache=not args.no_cache)
    finally:
        sys.stdout = tee.terminal
        sys.stderr = tee.terminal
        tee.close()
        print(f"\nLog saved to: {log_path}")

    return 0


if __name__ == "__main__":
    exit(main())
