#!/usr/bin/env python
"""Recompute DE for scVI/scANVI with mode='change' and FDR control."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import scvi


def compute_de_metrics(pred_is_de: np.ndarray, pred_lfc: np.ndarray,
                       gt_is_de: np.ndarray, gt_lfc: np.ndarray,
                       lfc_threshold: float = 0.2) -> dict:
    """Compute DE detection metrics."""
    # Apply LFC threshold to predictions
    pred_is_de_filtered = pred_is_de & (np.abs(pred_lfc) >= lfc_threshold)

    # True positives, false positives, false negatives
    tp = np.sum(pred_is_de_filtered & gt_is_de)
    fp = np.sum(pred_is_de_filtered & ~gt_is_de)
    fn = np.sum(~pred_is_de_filtered & gt_is_de)
    tn = np.sum(~pred_is_de_filtered & ~gt_is_de)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    accuracy = (tp + tn) / len(pred_is_de)

    # Direction accuracy (among true positives)
    if tp > 0:
        tp_mask = pred_is_de_filtered & gt_is_de
        direction_correct = np.sum(np.sign(pred_lfc[tp_mask]) == np.sign(gt_lfc[tp_mask]))
        direction_accuracy = direction_correct / tp
    else:
        direction_accuracy = 0

    return {
        "de_precision": precision,
        "de_recall": recall,
        "de_f1": f1,
        "de_accuracy": accuracy,
        "de_direction": direction_accuracy,
        "de_n_pred": int(np.sum(pred_is_de_filtered)),
        "de_n_true": int(np.sum(gt_is_de)),
        "de_n_tp": int(tp),
    }


def recompute_de(scenario_dir: Path, method: str, data_path: Path,
                 fdr_target: float = 0.05, lfc_threshold: float = 0.2):
    """Recompute DE for a single method in a scenario."""
    method_dir = scenario_dir / method
    model_dir = method_dir / "model"

    # Find model subdirectory
    model_subdir = model_dir / f"{method}_model"
    if not model_subdir.exists():
        # Try alternative naming
        subdirs = list(model_dir.glob("*_model"))
        if subdirs:
            model_subdir = subdirs[0]
        else:
            print(f"  Model not found in {model_dir}")
            return None

    # Load data
    adata = sc.read_h5ad(data_path)

    # Load model
    if method == "scvi":
        model = scvi.model.SCVI.load(str(model_subdir), adata=adata)
    elif method == "scanvi":
        model = scvi.model.SCANVI.load(str(model_subdir), adata=adata)
    else:
        raise ValueError(f"Unknown method: {method}")

    # Run DE with mode='change' and FDR control
    de_df = model.differential_expression(
        adata,
        groupby="condition",
        group1="treated",
        group2="control",
        mode='change',
        fdr_target=fdr_target,
        silent=True,
    )

    # Find is_de column
    is_de_col = f'is_de_fdr_{fdr_target}'
    if is_de_col not in de_df.columns:
        is_de_cols = [c for c in de_df.columns if 'is_de' in c]
        is_de_col = is_de_cols[0] if is_de_cols else None

    if is_de_col is None:
        print(f"  No is_de column found")
        return None

    # Get predictions
    pred_is_de = de_df[is_de_col].values

    # Compute LFC from scale values
    eps = 1e-8
    if 'scale1' in de_df.columns and 'scale2' in de_df.columns:
        pred_lfc = np.log2((de_df['scale1'].values + eps) / (de_df['scale2'].values + eps))
    elif 'lfc_mean' in de_df.columns:
        pred_lfc = de_df['lfc_mean'].values
    else:
        print(f"  No LFC column found")
        return None

    # Apply LFC threshold
    pred_is_de_filtered = pred_is_de & (np.abs(pred_lfc) >= lfc_threshold)

    # Get ground truth
    gt_is_de = adata.var["is_de_gene"].values if "is_de_gene" in adata.var else None
    gt_lfc = adata.var["de_log2fc"].values if "de_log2fc" in adata.var else None

    if gt_is_de is None:
        print(f"  No ground truth found")
        return None

    # Compute metrics
    metrics = compute_de_metrics(pred_is_de, pred_lfc, gt_is_de, gt_lfc, lfc_threshold)

    # Save updated DE results
    result_df = pd.DataFrame({
        "gene": de_df.index.values,
        "lfc_mean": pred_lfc,
        "is_de": pred_is_de_filtered,
        "is_de_fdr": pred_is_de,
        "fdr_target": fdr_target,
    })
    result_df.to_csv(method_dir / "de_results.csv", index=False)

    # Update metrics.json
    metrics_path = method_dir / "metrics" / "metrics.json"
    if metrics_path.exists():
        with open(metrics_path) as f:
            full_metrics = json.load(f)

        # Update DE metrics
        full_metrics["metrics"].update(metrics)

        with open(metrics_path, "w") as f:
            json.dump(full_metrics, f, indent=2)

    return metrics


def update_benchmark_summary(scenario_dir: Path):
    """Update benchmark_summary.csv with new DE metrics."""
    summary_path = scenario_dir / "benchmark_summary.csv"
    if not summary_path.exists():
        print(f"  Summary not found: {summary_path}")
        return

    df = pd.read_csv(summary_path)

    for method in ["scvi", "scanvi"]:
        metrics_path = scenario_dir / method / "metrics" / "metrics.json"
        if metrics_path.exists():
            with open(metrics_path) as f:
                metrics = json.load(f)["metrics"]

            # Update row
            idx = df[df["method"] == method].index
            if len(idx) > 0:
                for col in ["de_precision", "de_recall", "de_f1", "de_accuracy",
                           "de_direction", "de_n_pred", "de_n_true", "de_n_tp"]:
                    if col in metrics:
                        df.loc[idx[0], col] = metrics[col]

    df.to_csv(summary_path, index=False)
    print(f"  Updated {summary_path}")


def main():
    parser = argparse.ArgumentParser(description="Recompute DE for scVI/scANVI")
    parser.add_argument("--scenarios", type=str, default="all",
                       help="Comma-separated scenario numbers or 'all'")
    parser.add_argument("--methods", type=str, default="scvi,scanvi",
                       help="Comma-separated methods")
    parser.add_argument("--fdr", type=float, default=0.05,
                       help="FDR target")
    parser.add_argument("--lfc-threshold", type=float, default=0.2,
                       help="LFC threshold for DE")
    args = parser.parse_args()

    base_dir = Path("benchmarks/1_Method_Comparison/results")
    sim_dir = Path("simulation/results")

    # Get scenarios
    if args.scenarios == "all":
        scenario_dirs = sorted(base_dir.glob("scenario*"))
    else:
        scenario_dirs = [base_dir / f"scenario{s}" for s in args.scenarios.split(",")]

    methods = args.methods.split(",")

    print(f"Recomputing DE with mode='change', FDR={args.fdr}")
    print(f"Methods: {methods}")
    print(f"Scenarios: {len(scenario_dirs)}")
    print("=" * 60)

    for scenario_dir in scenario_dirs:
        scenario_name = scenario_dir.name

        # Map benchmark scenario to simulation scenario
        # scenario7 in benchmark uses scenario8 simulation data
        if scenario_name == "scenario7":
            sim_scenario = "scenario8"
        else:
            sim_scenario = scenario_name

        data_path = sim_dir / sim_scenario / "data.h5ad"

        if not data_path.exists():
            print(f"\n{scenario_name}: Data not found at {data_path}, skipping")
            continue

        print(f"\n{scenario_name}:")

        for method in methods:
            method_dir = scenario_dir / method
            if not method_dir.exists():
                print(f"  {method}: not found, skipping")
                continue

            print(f"  {method}:", end=" ")
            try:
                metrics = recompute_de(scenario_dir, method, data_path,
                                      args.fdr, args.lfc_threshold)
                if metrics:
                    print(f"F1={metrics['de_f1']:.3f}, P={metrics['de_precision']:.3f}, R={metrics['de_recall']:.3f}")
                else:
                    print("failed")
            except Exception as e:
                print(f"error: {e}")

        # Update summary
        update_benchmark_summary(scenario_dir)

    print("\n" + "=" * 60)
    print("Done!")


if __name__ == "__main__":
    main()
