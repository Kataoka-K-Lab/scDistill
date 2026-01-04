#!/usr/bin/env python
"""Main benchmark orchestration script.

Usage:
    python benchmarks/1_performance/run_benchmark.py [--scenarios scenario1,scenario2]
    python benchmarks/1_performance/run_benchmark.py --all
    python benchmarks/1_performance/run_benchmark.py --no-cache  # Force retrain
"""
import argparse
import json
import sys
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from config import BenchmarkConfig
from data_loader import load_scenario_data, get_ground_truth_de, load_scenario_info
from model_cache import ModelCache
from evaluators.de_detection import evaluate_de_detection
from evaluators.latent_space import evaluate_latent_space
from evaluators.effect_size import evaluate_effect_size
from visualizations.effect_scatter import plot_effect_size_scatter
from visualizations.summary_dashboard import create_summary_dashboard


def run_scenario(
    scenario_name: str,
    config: BenchmarkConfig,
    model_cache: ModelCache,
) -> dict:
    """Run complete benchmark for a single scenario.

    Returns
    -------
    results : dict
        All metrics for this scenario
    """
    print(f"\n{'='*60}")
    print(f"Benchmarking: {scenario_name}")
    print(f"{'='*60}")

    # Load data
    scenario_dir = config.simulation_base_dir / scenario_name
    output_dir = config.output_base_dir / scenario_name
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[1/5] Loading data from {scenario_dir}...")
    adata = load_scenario_data(scenario_dir)
    print(f"  Shape: {adata.shape}")
    print(f"  Batches: {adata.obs['batch'].nunique()}")
    print(f"  Conditions: {list(adata.obs['condition'].unique())}")
    print(f"  Samples: {adata.obs['sample'].nunique()}")

    # Get ground truth
    gt_de, gt_lfc = get_ground_truth_de(adata)
    print(f"  Ground truth DE genes: {gt_de.sum()} ({100*gt_de.mean():.1f}%)")

    # Train or load model
    print(f"\n[2/5] Preparing model...")
    model = model_cache.train_or_load(
        scenario_name,
        adata,
        use_cache=config.use_cached_models,
    )

    results = {"scenario": scenario_name}

    # Task 1: DE Detection
    print(f"\n[3/5] Evaluating DE detection...")
    try:
        de_metrics = evaluate_de_detection(
            model,
            adata,
            gt_de,
            gt_lfc,
            lfc_threshold=None,  # Use ROC-AUC optimal threshold
            fdr_threshold=config.fdr_threshold,
            method=config.de_method,
            use_optimal_threshold=True,
        )
        results.update({f"de_{k}": v for k, v in de_metrics.items()})
        print(f"  LFC threshold used: {de_metrics['lfc_threshold_used']:.3f}")
        print(f"  Precision: {de_metrics['precision']:.3f}")
        print(f"  Recall: {de_metrics['recall']:.3f}")
        print(f"  F1: {de_metrics['f1']:.3f}")
        print(f"  Accuracy: {de_metrics['accuracy']:.3f}")
        direction_agr = de_metrics.get('direction_agreement', np.nan)
        sign_agr = de_metrics.get('sign_agreement', np.nan)
        print(f"  Direction agreement: {direction_agr:.3f}" if not np.isnan(direction_agr) else "  Direction agreement: N/A")
        print(f"  Sign agreement: {sign_agr:.3f}" if not np.isnan(sign_agr) else "  Sign agreement: N/A")
    except Exception as e:
        print(f"  Error in DE detection: {e}")
        import traceback
        traceback.print_exc()

    # Task 2: Latent Space
    print(f"\n[4/5] Evaluating latent space...")
    try:
        latent_metrics = evaluate_latent_space(model, adata)
        results.update(latent_metrics)
        print(f"  Student iLISI: {latent_metrics.get('student_ilisi', np.nan):.3f}")
        print(f"  Student NMI: {latent_metrics.get('student_nmi', np.nan):.3f}")
        print(f"  Student ARI: {latent_metrics.get('student_ari', np.nan):.3f}")
    except Exception as e:
        print(f"  Error in latent space evaluation: {e}")
        import traceback
        traceback.print_exc()

    # Task 3: Effect Size
    print(f"\n[5/5] Evaluating effect size correlation...")
    try:
        effect_metrics = evaluate_effect_size(model, adata, gt_de, gt_lfc)

        # Store metrics (excluding internal arrays)
        for k, v in effect_metrics.items():
            if not k.startswith("_"):
                results[k] = v

        print(f"  Correlation (all genes): {effect_metrics['effect_correlation_all']:.3f}")
        print(f"  Correlation (DE genes): {effect_metrics['effect_correlation_de']:.3f}")
        print(f"  Correlation (non-DE): {effect_metrics.get('effect_correlation_non_de', np.nan):.3f}")
        weighted_corr = effect_metrics.get('effect_correlation_weighted', np.nan)
        calibration = effect_metrics.get('effect_uncertainty_calibration', np.nan)
        print(f"  Correlation (weighted): {weighted_corr:.3f}" if not np.isnan(weighted_corr) else "  Correlation (weighted): N/A")
        print(f"  Uncertainty calibration: {calibration:.3f}" if not np.isnan(calibration) else "  Uncertainty calibration: N/A")

        # Generate scatter plot
        fig_path = output_dir / "figures"
        fig_path.mkdir(exist_ok=True)

        plot_effect_size_scatter(
            effect_metrics["_ground_truth_lfc"],
            effect_metrics["_predicted_lfc"],
            effect_metrics["_is_de"],
            scenario_name,
            save_path=fig_path / "effect_size_scatter.png",
        )

        # Save per-gene LFC data for R visualization
        lfc_df = pd.DataFrame({
            'gene': adata.var_names,
            'gt_lfc': effect_metrics["_ground_truth_lfc"],
            'gt_is_de': effect_metrics["_is_de"],
            'pred_lfc': effect_metrics["_predicted_lfc"],
            'pred_lfc_std': effect_metrics["_predicted_lfc_std"],
        })
        lfc_path = output_dir / "lfc_data.csv"
        lfc_df.to_csv(lfc_path, index=False)
        print(f"  Saved LFC data: {lfc_path}")

    except Exception as e:
        print(f"  Error in effect size evaluation: {e}")
        import traceback
        traceback.print_exc()

    # Save metrics
    metrics_path = output_dir / "metrics"
    metrics_path.mkdir(exist_ok=True)

    # Clean results for JSON (remove nan, convert numpy types)
    clean_results = {}
    for k, v in results.items():
        if isinstance(v, (np.integer, np.floating)):
            v = float(v)
        if isinstance(v, float) and np.isnan(v):
            v = None
        if isinstance(v, (np.bool_,)):
            v = bool(v)
        clean_results[k] = v

    with open(metrics_path / "all_metrics.json", "w") as f:
        json.dump(clean_results, f, indent=2)

    print(f"\n  Results saved to {output_dir}")

    return results


def run_all_benchmarks(
    scenarios: list,
    config: BenchmarkConfig,
) -> pd.DataFrame:
    """Run benchmarks for all scenarios.

    Returns
    -------
    results_df : pd.DataFrame
        Combined results for all scenarios
    """
    # Model cache configuration
    cache_config = {
        "max_epochs": config.max_epochs,
        "learning_rate": config.learning_rate,
        "n_hidden": config.n_hidden,
        "n_layers_encoder": config.n_layers_encoder,
        "n_layers_decoder": config.n_layers_decoder,
    }

    model_cache = ModelCache(
        cache_dir=config.output_base_dir / "cached_models",
        config=cache_config,
    )

    all_results = []

    for scenario in scenarios:
        try:
            results = run_scenario(scenario, config, model_cache)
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

    # Create summary dashboard
    try:
        dashboard_path = config.output_base_dir / "summary_dashboard.png"
        create_summary_dashboard(results_df, save_path=dashboard_path)
    except Exception as e:
        print(f"Warning: Could not create dashboard: {e}")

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
        "student_nmi",
        "student_ilisi",
        "effect_correlation_de",
    ]
    display_cols.extend([c for c in key_metrics if c in results_df.columns])

    if len(display_cols) > 1:
        print(results_df[display_cols].to_string(index=False))
    else:
        print(results_df.to_string())

    return results_df


def main():
    parser = argparse.ArgumentParser(description="Run scDistill benchmarks")
    parser.add_argument(
        "--scenarios",
        type=str,
        default=None,
        help="Comma-separated list of scenarios (default: all)",
    )
    parser.add_argument(
        "--all", action="store_true", help="Run all scenarios"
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
    config = BenchmarkConfig()

    if args.no_cache:
        config.use_cached_models = False

    if args.output_dir:
        config.output_base_dir = Path(args.output_dir)

    # Determine scenarios
    if args.scenarios:
        scenarios = [s.strip() for s in args.scenarios.split(",")]
    else:
        scenarios = config.scenarios

    print("=" * 60)
    print("scDistill Benchmark Suite")
    print("=" * 60)
    print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Scenarios: {scenarios}")
    print(f"Output: {config.output_base_dir}")
    print(f"Use cache: {config.use_cached_models}")
    print("=" * 60)

    # Run benchmarks
    results_df = run_all_benchmarks(scenarios, config)

    print(f"\nBenchmark complete!")
    return results_df


if __name__ == "__main__":
    main()
