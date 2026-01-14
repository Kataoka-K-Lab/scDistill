#!/usr/bin/env python
"""Recompute DE results and update metrics for methods with native DE support."""

import json
import sys
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData

# Add benchmarks to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from benchmarks.utils.methods import (
    scDistillWrapper,
    scVIWrapper,
    scANVIWrapper,
    scDisInFactWrapper,
)
from benchmarks.utils.data_loader import get_ground_truth_de


# Methods with native DE support
NATIVE_DE_METHODS = {
    "scdistill": scDistillWrapper,
    "scvi": scVIWrapper,
    "scanvi": scANVIWrapper,
    "scdisinfact": scDisInFactWrapper,
}


def compute_de_metrics(
    de_results: pd.DataFrame,
    true_is_de: np.ndarray,
    true_lfc: np.ndarray,
    gene_names: np.ndarray,
) -> dict:
    """Compute DE detection metrics."""
    # Create ground truth DataFrame for easier matching
    ground_truth = pd.DataFrame({
        "gene": gene_names,
        "is_de": true_is_de,
        "lfc": true_lfc,
    })

    # Get predicted DE genes
    pred_de_genes = set(de_results[de_results["is_de"]]["gene"].values)

    # Get true DE genes
    true_de_genes = set(ground_truth[ground_truth["is_de"]]["gene"].values)

    # Compute metrics
    tp = len(pred_de_genes & true_de_genes)
    fp = len(pred_de_genes - true_de_genes)
    fn = len(true_de_genes - pred_de_genes)
    tn = len(set(de_results["gene"]) - pred_de_genes - true_de_genes)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    accuracy = (tp + tn) / len(de_results) if len(de_results) > 0 else 0

    # Check direction accuracy for true positives
    direction_correct = 0
    if tp > 0:
        # Use lfc_mean column (standardized name)
        lfc_col = "lfc_mean" if "lfc_mean" in de_results.columns else "lfc"
        for gene in pred_de_genes & true_de_genes:
            pred_dir = de_results[de_results["gene"] == gene][lfc_col].values[0]
            true_dir = ground_truth[ground_truth["gene"] == gene]["lfc"].values[0]
            if (pred_dir > 0) == (true_dir > 0):
                direction_correct += 1
        direction_accuracy = direction_correct / tp
    else:
        direction_accuracy = 0

    return {
        "de_precision": precision,
        "de_recall": recall,
        "de_f1": f1,
        "de_accuracy": accuracy,
        "de_direction": direction_accuracy,
        "de_n_pred": int(len(pred_de_genes)),
        "de_n_true": int(len(true_de_genes)),
        "de_n_tp": int(tp),
    }


def run_de_for_method(
    method_name: str,
    scenario: int,
    results_dir: Path,
    data_dir: Path,
) -> dict:
    """Run DE for a single method and scenario."""
    print(f"  Processing {method_name} scenario {scenario}...")

    method_dir = results_dir / f"scenario{scenario}" / method_name
    model_dir = method_dir / "model"
    metrics_path = method_dir / "metrics" / "metrics.json"

    if not model_dir.exists():
        print(f"    No model found at {model_dir}")
        return None

    if not metrics_path.exists():
        print(f"    No metrics found at {metrics_path}")
        return None

    # Load data
    adata_path = data_dir / f"scenario{scenario}" / "data.h5ad"
    adata = sc.read_h5ad(adata_path)

    # Load wrapper
    wrapper_cls = NATIVE_DE_METHODS[method_name]
    try:
        wrapper = wrapper_cls.load(model_dir, adata=adata)
    except Exception as e:
        print(f"    Failed to load model: {e}")
        return None

    # Get corrected data
    adata_corrected = wrapper.correct(adata)

    # Get condition groups dynamically
    conditions = sorted(adata.obs["condition"].unique())
    if len(conditions) != 2:
        print(f"    Expected 2 conditions, got {len(conditions)}")
        return None
    group1, group2 = str(conditions[0]), str(conditions[1])
    print(f"    Comparing {group1} vs {group2}")

    # Run DE
    try:
        if method_name == "scdistill":
            de_results = wrapper.model.differential_expression(
                groupby="condition",
                group1=group1,
                group2=group2,
                fdr_threshold=0.05,
            )
            # Already has gene, lfc_mean, is_de columns
            de_results = pd.DataFrame({
                "gene": de_results["gene"].values,
                "lfc_mean": de_results["lfc_mean"].values,
                "is_de": de_results["is_de"].values,
            })

        elif method_name in ["scvi", "scanvi"]:
            # scVI/scANVI DE with mode='vanilla'
            de_df = wrapper.model.differential_expression(
                adata,
                groupby="condition",
                group1=group1,
                group2=group2,
                mode='vanilla',
            )

            # Use ABSOLUTE Bayes factor > 3 for DE detection (strong evidence)
            # Note: BF sign indicates direction (positive BF = higher in group1, negative BF = higher in group2)
            bf_threshold = 3.0
            abs_bf = np.abs(de_df["bayes_factor"].values)
            is_de = abs_bf > bf_threshold

            # Compute LFC from scale values: log2(scale2/scale1) = log2(treated/control)
            eps = 1e-8
            lfc = np.log2((de_df["scale2"].values + eps) / (de_df["scale1"].values + eps))

            # Get confidence metrics: use absolute bayes_factor
            bayes_factor_abs = abs_bf

            de_results = pd.DataFrame({
                "gene": de_df.index.values,
                "lfc_mean": lfc,
                "bayes_factor": bayes_factor_abs,  # Store absolute value
                "is_de": is_de,
            })

            print(f"    DE genes detected: {is_de.sum()} (|BF| > {bf_threshold})")

        elif method_name == "scdisinfact":
            # scDisInFact DE using gene scores
            gene_scores = wrapper.get_gene_scores()

            if gene_scores is None:
                print("    Gene scores not available, skipping")
                return None

            # Determine DE threshold using top percentile
            threshold = np.percentile(gene_scores, 95)  # Top 5% as DE
            is_de = gene_scores > threshold

            # Get corrected expression for LFC computation
            adata_corrected = wrapper.correct(adata)

            # Compute LFC from corrected expression
            control_mask = adata.obs["condition"] == group1
            treatment_mask = adata.obs["condition"] == group2

            X_corr = adata_corrected.X
            if hasattr(X_corr, 'toarray'):
                X_corr = X_corr.toarray()

            control_mean = X_corr[control_mask].mean(axis=0) + 1e-8
            treatment_mean = X_corr[treatment_mask].mean(axis=0) + 1e-8
            lfc = np.log2(treatment_mean / control_mean)

            de_results = pd.DataFrame({
                "gene": adata.var_names.values,
                "lfc_mean": lfc,
                "gene_score": gene_scores,  # Confidence metric for scDisInFact
                "is_de": is_de,
            })
            print(f"    DE genes detected: {is_de.sum()} (score > {threshold:.4f})")

    except Exception as e:
        print(f"    Failed to run DE: {e}")
        import traceback
        traceback.print_exc()
        return None

    # Get ground truth
    try:
        true_is_de, true_lfc = get_ground_truth_de(adata)
    except Exception as e:
        print(f"    No ground truth DE found: {e}")
        return None

    gene_names = adata.var_names.values

    # Compute metrics
    de_metrics = compute_de_metrics(de_results, true_is_de, true_lfc, gene_names)

    # Save raw DE results
    de_output_path = method_dir / "de_results.csv"
    de_results.to_csv(de_output_path, index=False)
    print(f"    Saved DE results to {de_output_path}")

    # Update metrics.json (only DE fields)
    with open(metrics_path) as f:
        metrics_data = json.load(f)

    # Update only DE-related fields
    for key, value in de_metrics.items():
        metrics_data["metrics"][key] = value

    with open(metrics_path, "w") as f:
        json.dump(metrics_data, f, indent=2)
    print(f"    Updated metrics at {metrics_path}")

    return de_metrics


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Recompute DE for native DE methods")
    parser.add_argument("--scenarios", type=str, default="1,2,3,4,5,6",
                        help="Comma-separated list of scenarios")
    parser.add_argument("--methods", type=str, default="scdistill",
                        help="Comma-separated list of methods")
    parser.add_argument("--results-dir", type=str,
                        default="benchmarks/1_Method_Comparison/results",
                        help="Results directory")
    parser.add_argument("--data-dir", type=str,
                        default="simulation/results",
                        help="Data directory")

    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    data_dir = Path(args.data_dir)
    scenarios = [int(s.strip()) for s in args.scenarios.split(",")]
    methods = [m.strip().lower() for m in args.methods.split(",")]

    print(f"Recomputing DE for scenarios {scenarios}, methods {methods}")
    print(f"Results dir: {results_dir}")
    print(f"Data dir: {data_dir}")
    print()

    for method in methods:
        if method not in NATIVE_DE_METHODS:
            print(f"Skipping {method} (no native DE support)")
            continue

        print(f"Processing {method}...")
        for scenario in scenarios:
            run_de_for_method(method, scenario, results_dir, data_dir)
        print()

    print("Done!")


if __name__ == "__main__":
    main()
