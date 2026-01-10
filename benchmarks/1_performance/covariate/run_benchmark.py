#!/usr/bin/env python
"""Covariate benchmark with scib-metrics evaluation.

This benchmark uses the refactored Distiller API with covariate protection
and evaluates using scib-metrics Benchmarker.

Usage:
    python benchmarks/1_performance/covariate/run_benchmark.py
    python benchmarks/1_performance/covariate/run_benchmark.py --scenarios scenario1,scenario2
    python benchmarks/1_performance/covariate/run_benchmark.py --no-cache
"""
import argparse
import json
import sys
import warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import scanpy as sc
import torch
import random

warnings.filterwarnings("ignore")

# Set random seeds for reproducibility
def set_seed(seed=42):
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

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from config import CovariateBenchmarkConfig, CONFIG


def load_scenario_data(scenario_dir: Path):
    """Load scenario data with proper normalization."""
    adata = sc.read_h5ad(scenario_dir / "data.h5ad")

    # Ensure sample column exists
    if "sample" not in adata.obs.columns:
        # Create sample from batch + condition
        adata.obs["sample"] = adata.obs["batch"].astype(str) + "_" + adata.obs["condition"].astype(str)

    # Log-normalize if needed
    if adata.X.max() > 50:  # Likely raw counts
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)

    return adata


def get_ground_truth_de(adata):
    """Extract ground truth DE information."""
    if "is_de_gene" in adata.var.columns:
        gt_de = adata.var["is_de_gene"].values.astype(bool)
    else:
        gt_de = np.zeros(adata.n_vars, dtype=bool)

    if "de_log2fc" in adata.var.columns:
        gt_lfc = adata.var["de_log2fc"].values.astype(float)
    else:
        gt_lfc = np.zeros(adata.n_vars)

    return gt_de, gt_lfc


def train_distiller(adata, config: CovariateBenchmarkConfig):
    """Train Distiller with the new refactored API."""
    from scdistill import Distiller

    # Use the new simplified API
    model = Distiller(
        adata,
        batch_key="batch",
        teacher=config.teacher,
        covariate_key=config.covariate_key,
        normalize=config.normalize,
        s_method=config.decoder,
        t_latent_method=config.t_latent_method,
        n_hidden=config.n_hidden,
        n_layers_encoder=config.n_layers_encoder,
        n_layers_decoder=config.n_layers_decoder,
    )

    model.train(
        max_epochs=config.max_epochs,
        lr=config.learning_rate,
        early_stopping=config.early_stopping,
        patience=config.patience,
        verbose=True,
    )

    return model


def evaluate_with_scib(adata, model, n_neighbors=15, n_jobs=-1):
    """Evaluate using scib-metrics Benchmarker.

    All metrics are oriented so that higher = better.
    """
    from scib_metrics.benchmark import Benchmarker

    # Get embeddings
    Z_teacher = model.get_teacher_representation()
    Z_student = model.get_latent_representation()

    # Store in adata.obsm
    adata.obsm["X_teacher"] = Z_teacher
    adata.obsm["X_student"] = Z_student

    # Run scib-metrics Benchmarker
    bm = Benchmarker(
        adata,
        batch_key="batch",
        label_key="cell_type" if "cell_type" in adata.obs.columns else "condition",
        embedding_obsm_keys=["X_teacher", "X_student"],
        n_jobs=n_jobs,
    )
    bm.benchmark()

    # Get results (higher = better for all metrics)
    df = bm.get_results(min_max_scale=False)

    # Parse results into dict
    # Note: scib-metrics uses embedding names as index, not as column
    metrics = {}

    for embedding_key in ["X_teacher", "X_student"]:
        prefix = "teacher" if "teacher" in embedding_key else "student"

        # Access row by index (embedding name)
        if embedding_key in df.index:
            row = df.loc[embedding_key]
        else:
            print(f"  Warning: {embedding_key} not found in results")
            continue

        for col in df.columns:
            value = row[col]
            if pd.notna(value) and isinstance(value, (int, float)):
                # Clean metric name
                metric_name = col.lower().replace(" ", "_").replace("/", "_")
                metrics[f"{prefix}_{metric_name}"] = float(value)

    return metrics


def evaluate_de_detection(model, adata, gt_de, gt_lfc, config):
    """Evaluate DE detection performance."""
    # Get predicted LFC
    # Note: Use treated as group1, control as group2 to match ground truth convention
    # Ground truth: positive LFC = higher in treated
    # Our calculation: LFC = log2(group1 / group2) = log2(treated / control)
    de_results = model.differential_expression(
        adata=adata,
        groupby="condition",
        group1="treated",
        group2="control",
        how="pseudobulk",
        method=config.de_method,
        lfc_threshold=config.lfc_threshold,
        fdr_threshold=config.fdr_threshold,
    )

    # Map results back to gene order
    gene_to_lfc = dict(zip(de_results["gene"], de_results["lfc"]))
    gene_to_pval = dict(zip(de_results["gene"], de_results["pval"]))
    gene_to_fdr = dict(zip(de_results["gene"], de_results["fdr"]))
    gene_to_is_de = dict(zip(de_results["gene"], de_results["is_de"]))

    pred_lfc = np.array([gene_to_lfc.get(g, 0) for g in adata.var_names])
    pred_pval = np.array([gene_to_pval.get(g, 1) for g in adata.var_names])
    pred_fdr = np.array([gene_to_fdr.get(g, 1) for g in adata.var_names])
    pred_de = np.array([gene_to_is_de.get(g, False) for g in adata.var_names])

    # Calculate metrics
    tp = np.sum(pred_de & gt_de)
    fp = np.sum(pred_de & ~gt_de)
    fn = np.sum(~pred_de & gt_de)
    tn = np.sum(~pred_de & ~gt_de)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    accuracy = (tp + tn) / len(gt_de)

    # Direction agreement
    both_de = pred_de & gt_de
    if both_de.sum() > 0:
        same_direction = np.sign(pred_lfc[both_de]) == np.sign(gt_lfc[both_de])
        direction_agreement = same_direction.mean()
    else:
        direction_agreement = np.nan

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "direction_agreement": direction_agreement,
        "n_detected": int(pred_de.sum()),
        "n_true_de": int(gt_de.sum()),
        "_pred_lfc": pred_lfc,
        "_pred_de": pred_de,
    }


def evaluate_effect_size(pred_lfc, gt_lfc, gt_de):
    """Evaluate effect size correlation."""
    from scipy.stats import pearsonr, spearmanr

    # All genes
    valid_mask = ~np.isnan(pred_lfc) & ~np.isnan(gt_lfc)
    if valid_mask.sum() > 2:
        r_all, _ = pearsonr(pred_lfc[valid_mask], gt_lfc[valid_mask])
    else:
        r_all = np.nan

    # DE genes only
    de_mask = gt_de & valid_mask
    if de_mask.sum() > 2:
        r_de, _ = pearsonr(pred_lfc[de_mask], gt_lfc[de_mask])
        rho_de, _ = spearmanr(pred_lfc[de_mask], gt_lfc[de_mask])
    else:
        r_de = np.nan
        rho_de = np.nan

    # MAE and RMSE
    mae = np.mean(np.abs(pred_lfc[valid_mask] - gt_lfc[valid_mask]))
    rmse = np.sqrt(np.mean((pred_lfc[valid_mask] - gt_lfc[valid_mask]) ** 2))

    return {
        "pearson_r_all": r_all,
        "pearson_r_de": r_de,
        "spearman_rho_de": rho_de,
        "mae": mae,
        "rmse": rmse,
    }


def run_scenario(scenario_name: str, config: CovariateBenchmarkConfig):
    """Run benchmark for a single scenario."""
    print(f"\n{'='*60}")
    print(f"Benchmarking: {scenario_name}")
    print(f"{'='*60}")

    # Paths
    scenario_dir = config.simulation_base_dir / scenario_name
    output_dir = config.output_base_dir / scenario_name
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    print(f"\n[1/5] Loading data...")
    adata = load_scenario_data(scenario_dir)
    print(f"  Shape: {adata.shape}")
    print(f"  Batches: {adata.obs['batch'].nunique()}")
    print(f"  Conditions: {list(adata.obs['condition'].unique())}")

    # Get ground truth
    gt_de, gt_lfc = get_ground_truth_de(adata)
    print(f"  Ground truth DE genes: {gt_de.sum()} ({100*gt_de.mean():.1f}%)")

    # Check cache
    cache_dir = config.output_base_dir / "cached_models" / scenario_name
    model_path = cache_dir / "model"

    if config.use_cached_models and model_path.exists():
        print(f"\n[2/5] Loading cached model from {cache_dir}...")
        from scdistill import Distiller
        model = Distiller.load(str(model_path), adata)
    else:
        print(f"\n[2/5] Training model...")
        model = train_distiller(adata, config)

        # Save model
        cache_dir.mkdir(parents=True, exist_ok=True)
        model.save(str(model_path), overwrite=True)
        print(f"  Saved model to {model_path}")

    results = {"scenario": scenario_name}

    # Task 1: scib-metrics evaluation
    print(f"\n[3/5] Evaluating with scib-metrics...")
    try:
        scib_metrics = evaluate_with_scib(adata, model, n_neighbors=config.n_neighbors, n_jobs=config.n_jobs)
        results.update(scib_metrics)

        # Print key metrics
        for key in ["student_silhouette_batch", "student_ilisi", "student_nmi_cluster_label", "student_ari_cluster_label"]:
            if key in scib_metrics:
                print(f"  {key}: {scib_metrics[key]:.3f}")
    except Exception as e:
        print(f"  Error in scib-metrics: {e}")
        import traceback
        traceback.print_exc()

    # Task 2: DE Detection
    print(f"\n[4/5] Evaluating DE detection...")
    try:
        de_metrics = evaluate_de_detection(model, adata, gt_de, gt_lfc, config)
        pred_lfc = de_metrics.pop("_pred_lfc")
        pred_de = de_metrics.pop("_pred_de")

        results.update({f"de_{k}": v for k, v in de_metrics.items()})
        print(f"  Precision: {de_metrics['precision']:.3f}")
        print(f"  Recall: {de_metrics['recall']:.3f}")
        print(f"  F1: {de_metrics['f1']:.3f}")
        print(f"  Direction agreement: {de_metrics['direction_agreement']:.3f}")
    except Exception as e:
        print(f"  Error in DE detection: {e}")
        import traceback
        traceback.print_exc()
        pred_lfc = np.zeros(adata.n_vars)
        pred_de = np.zeros(adata.n_vars, dtype=bool)

    # Task 3: Effect Size
    print(f"\n[5/5] Evaluating effect size correlation...")
    try:
        effect_metrics = evaluate_effect_size(pred_lfc, gt_lfc, gt_de)
        results.update({f"effect_{k}": v for k, v in effect_metrics.items()})
        print(f"  Pearson r (all): {effect_metrics['pearson_r_all']:.3f}")
        print(f"  Pearson r (DE): {effect_metrics['pearson_r_de']:.3f}")
    except Exception as e:
        print(f"  Error in effect size: {e}")
        import traceback
        traceback.print_exc()

    # Save LFC data for R visualization
    lfc_df = pd.DataFrame({
        "gene": adata.var_names,
        "gt_lfc": gt_lfc,
        "gt_is_de": gt_de,
        "pred_lfc": pred_lfc,
        "pred_lfc_std": np.zeros(len(pred_lfc)),  # Placeholder
    })
    lfc_path = output_dir / "lfc_data.csv"
    lfc_df.to_csv(lfc_path, index=False)
    print(f"\n  Saved LFC data: {lfc_path}")

    # Save metrics
    metrics_dir = output_dir / "metrics"
    metrics_dir.mkdir(exist_ok=True)

    # Clean results for JSON
    clean_results = {}
    for k, v in results.items():
        if isinstance(v, (np.integer, np.floating)):
            v = float(v)
        if isinstance(v, float) and np.isnan(v):
            v = None
        if isinstance(v, np.bool_):
            v = bool(v)
        clean_results[k] = v

    with open(metrics_dir / "all_metrics.json", "w") as f:
        json.dump(clean_results, f, indent=2)

    print(f"  Results saved to {output_dir}")

    return results


def run_all_benchmarks(scenarios: list, config: CovariateBenchmarkConfig) -> pd.DataFrame:
    """Run benchmarks for all scenarios."""
    all_results = []

    for scenario in scenarios:
        try:
            results = run_scenario(scenario, config)
            all_results.append(results)
        except Exception as e:
            print(f"\nError in {scenario}: {e}")
            import traceback
            traceback.print_exc()
            all_results.append({"scenario": scenario, "error": str(e)})

    # Create summary DataFrame
    results_df = pd.DataFrame(all_results)

    # Save summary
    summary_path = config.output_base_dir / "benchmark_summary.csv"
    results_df.to_csv(summary_path, index=False)
    print(f"\n{'='*60}")
    print(f"Summary saved to {summary_path}")

    # Print summary table
    print(f"\n{'='*60}")
    print("BENCHMARK SUMMARY")
    print(f"{'='*60}")

    # Select key columns for display
    display_cols = ["scenario"]
    key_metrics = [
        "de_precision",
        "de_recall",
        "de_f1",
        "student_ilisi",
        "student_nmi_cluster_label",
        "effect_pearson_r_de",
    ]
    display_cols.extend([c for c in key_metrics if c in results_df.columns])

    if len(display_cols) > 1:
        print(results_df[display_cols].to_string(index=False))
    else:
        print(results_df.to_string())

    return results_df


def main():
    parser = argparse.ArgumentParser(description="Run covariate benchmark")
    parser.add_argument(
        "--scenarios",
        type=str,
        default=None,
        help="Comma-separated list of scenarios (default: all)",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable model caching (force retrain)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for results",
    )

    args = parser.parse_args()

    # Configuration
    config = CONFIG

    if args.no_cache:
        config.use_cached_models = False

    if args.output_dir:
        config.output_base_dir = Path(args.output_dir)

    # Ensure output directory exists
    config.output_base_dir.mkdir(parents=True, exist_ok=True)

    # Determine scenarios
    if args.scenarios:
        scenarios = [s.strip() for s in args.scenarios.split(",")]
    else:
        scenarios = config.scenarios

    print("=" * 60)
    print("scDistill Covariate Benchmark")
    print("=" * 60)
    print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Scenarios: {scenarios}")
    print(f"Teacher: {config.teacher}")
    print(f"Covariate key: {config.covariate_key}")
    print(f"Output: {config.output_base_dir}")
    print(f"Use cache: {config.use_cached_models}")
    print("=" * 60)

    # Run benchmarks
    results_df = run_all_benchmarks(scenarios, config)

    print(f"\nBenchmark complete!")
    return results_df


if __name__ == "__main__":
    main()
