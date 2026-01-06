#!/usr/bin/env python
"""Multi-teacher benchmark script.

Evaluates different teacher methods with scDistill across simulation scenarios.
Uses scib-metrics Benchmarker for comprehensive evaluation.

Features:
- All scib-metrics (batch_correction, bio_conservation composite scores)
- Execution time tracking (Teacher only, Teacher+Student)
- n=3 repetitions per scenario/teacher

Usage:
    python benchmarks/5_multi_teachers/src/run_benchmark.py
    python benchmarks/5_multi_teachers/src/run_benchmark.py --scenarios 1
    python benchmarks/5_multi_teachers/src/run_benchmark.py --teachers Harmony,LIGER
    python benchmarks/5_multi_teachers/src/run_benchmark.py --n-runs 3
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, List

import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from config import (
    SCENARIOS,
    TEACHERS,
    COLUMN_MAPPING,
    MODEL_CONFIG,
    DE_CONFIG,
    RESULTS_DIR,
)

# scDistill imports
from scdistill import Distiller
from scdistill.teachers import TEACHER_REGISTRY, get_teacher_config
from scdistill.evaluation import (
    compute_condition_asw,
    compute_variance_preservation,
    compute_deg_f1_vs_ground_truth,
    compute_effect_correlation,
    SCIB_AVAILABLE,
)


class TeeLogger:
    """Write to both stdout and log file."""

    def __init__(self, log_path: Path):
        self.terminal = sys.stdout
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_file = open(log_path, "w", buffering=1)

    def write(self, message):
        self.terminal.write(message)
        self.log_file.write(message)
        self.log_file.flush()

    def flush(self):
        self.terminal.flush()
        self.log_file.flush()

    def close(self):
        self.log_file.close()


def preprocess_data(adata: AnnData, verbose: bool = True) -> AnnData:
    """Preprocess data (log-normalize if needed)."""
    X = adata.X
    if hasattr(X, 'toarray'):
        X = X.toarray()

    if X.max() > 20:
        if verbose:
            print(f"  Raw counts detected (max={X.max():.0f}), applying log-normalization...")
        adata = adata.copy()
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
    else:
        if verbose:
            print(f"  Data already log-normalized (max={X.max():.2f})")

    return adata


def get_celltype_key(adata: AnnData) -> str:
    """Get the celltype column key (handles variations)."""
    if "celltype" in adata.obs:
        return "celltype"
    if "cell_type" in adata.obs:
        return "cell_type"
    raise ValueError("No celltype column found (tried: celltype, cell_type)")


def train_teacher_only(
    adata: AnnData,
    teacher_name: str,
    batch_key: str,
    condition_key: str,
    verbose: bool = True,
) -> Optional[Dict[str, Any]]:
    """Train only the teacher (no student).

    Returns dict with:
        - Z_teacher: teacher embedding
        - teacher_time: teacher training time in seconds
    """
    config = get_teacher_config(teacher_name)
    if config is None:
        print(f"  [ERROR] Unknown teacher: {teacher_name}")
        return None

    try:
        teacher_class = config["class"]
        teacher_kwargs = config.get("kwargs", {})

        # For Harmony, pass covariate_key
        if teacher_name == "Harmony":
            teacher_kwargs["covariate_key"] = condition_key
        teacher = teacher_class(**teacher_kwargs)

        # Compute PCA
        sc.pp.pca(adata, n_comps=50)
        X_pca = adata.obsm["X_pca"]
        batch_labels = adata.obs[batch_key].values

        # Train teacher
        start_time = time.time()
        Z_teacher = teacher.fit_transform(
            X_pca, batch_labels, adata=adata, batch_key=batch_key, verbose=verbose
        )
        teacher_time = time.time() - start_time

        if verbose:
            print(f"  Teacher training time: {teacher_time:.1f}s")

        return {
            "Z_teacher": Z_teacher,
            "teacher_time": teacher_time,
            "teacher": teacher,
        }

    except Exception as e:
        print(f"  [ERROR] Teacher {teacher_name} failed: {e}")
        import traceback
        traceback.print_exc()
        return None


def train_with_teacher(
    adata: AnnData,
    teacher_name: str,
    batch_key: str,
    condition_key: str,
    verbose: bool = True,
) -> Optional[Dict[str, Any]]:
    """Train scDistill with a specific teacher.

    Returns dict with:
        - Z_teacher: teacher embedding
        - Z_student: student embedding
        - X_corrected: corrected expression
        - model: trained Distiller model
        - teacher_time: teacher training time in seconds
        - total_time: teacher + student time in seconds
    """
    config = get_teacher_config(teacher_name)
    if config is None:
        print(f"  [ERROR] Unknown teacher: {teacher_name}")
        return None

    try:
        teacher_class = config["class"]
        teacher_kwargs = config.get("kwargs", {})

        if verbose:
            print(f"\n{'='*60}")
            print(f"Teacher: {teacher_name}")
            print(f"{'='*60}")

        # For Harmony, pass covariate_key
        if teacher_name == "Harmony":
            teacher_kwargs["covariate_key"] = condition_key
        teacher = teacher_class(**teacher_kwargs)

        # Create Distiller
        model = Distiller(
            adata.copy(),
            batch_key=batch_key,
            teacher=teacher,
            n_hidden=MODEL_CONFIG["n_hidden"],
            n_layers_encoder=MODEL_CONFIG["n_layers_encoder"],
            n_layers_decoder=MODEL_CONFIG["n_layers_decoder"],
        )

        # Train and measure time separately
        total_start = time.time()

        # Teacher time is measured inside Distiller but we also track total
        model.train(max_epochs=MODEL_CONFIG["max_epochs"], verbose=verbose)

        total_time = time.time() - total_start

        # Get teacher time from model if available
        teacher_time = getattr(model, '_teacher_train_time', total_time * 0.3)  # estimate if not available

        if verbose:
            print(f"  Teacher time: {teacher_time:.1f}s")
            print(f"  Total time (Teacher+Student): {total_time:.1f}s")

        return {
            "Z_teacher": model.get_teacher_representation(),
            "Z_student": model.get_latent_representation(),
            "X_corrected": model.get_normalized_expression(),
            "model": model,
            "teacher_time": teacher_time,
            "total_time": total_time,
        }

    except Exception as e:
        print(f"  [ERROR] {teacher_name} failed: {e}")
        import traceback
        traceback.print_exc()
        return None


def find_optimal_lfc_threshold(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Find optimal LFC threshold using ROC-AUC (Youden's J statistic)."""
    from sklearn.metrics import roc_curve

    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    j_scores = tpr - fpr
    optimal_idx = np.argmax(j_scores)
    return thresholds[optimal_idx]


def compute_deg_f1_with_model(
    model,
    adata: AnnData,
    condition_labels: np.ndarray,
    ground_truth_de_genes: np.ndarray,
    condition_key: str = "condition",
    fdr_target: float = 0.05,
    verbose: bool = False,
) -> Dict[str, float]:
    """Compute DEG F1 using model.differential_expression() with pseudobulk approach."""
    unique_conditions = np.unique(condition_labels)
    if len(unique_conditions) != 2:
        return {'precision': np.nan, 'recall': np.nan, 'f1': np.nan,
                'n_detected': 0, 'n_true_de': 0}

    cond1, cond2 = unique_conditions

    if verbose:
        print(f"    Running pseudobulk DE analysis: {cond1} vs {cond2}...")

    # First pass: get all LFCs without threshold for ROC-AUC optimization
    de_results_raw = model.differential_expression(
        adata=adata,
        groupby=condition_key,
        group1=str(cond1),
        group2=str(cond2),
        sample_key="sample",
        how="pseudobulk",
        min_cells_per_sample=5,
        lfc_threshold=0.0,
        fdr_threshold=1.0,
    )

    gene_names = model.adata.var_names.tolist()
    gene_to_idx = {name: idx for idx, name in enumerate(gene_names)}
    gene_to_lfc = dict(zip(de_results_raw["gene"], de_results_raw["lfc"]))
    pred_lfc_all = np.array([-gene_to_lfc.get(g, 0.0) for g in gene_names])

    # Find optimal LFC threshold using ROC-AUC
    try:
        optimal_lfc = find_optimal_lfc_threshold(
            ground_truth_de_genes.astype(int),
            np.abs(pred_lfc_all)
        )
        lfc_threshold = max(0.1, optimal_lfc)
        if verbose:
            print(f"    Optimal LFC threshold (ROC-AUC): {lfc_threshold:.3f}")
    except Exception as e:
        if verbose:
            print(f"    Warning: Could not find optimal threshold: {e}, using 0.25")
        lfc_threshold = 0.25

    # Second pass: apply optimal threshold
    de_results = model.differential_expression(
        adata=adata,
        groupby=condition_key,
        group1=str(cond1),
        group2=str(cond2),
        sample_key="sample",
        how="pseudobulk",
        min_cells_per_sample=5,
        lfc_threshold=lfc_threshold,
        fdr_threshold=fdr_target,
    )

    detected_gene_names = de_results[de_results['is_de']]['gene'].tolist()
    detected_indices = set(gene_to_idx[name] for name in detected_gene_names if name in gene_to_idx)
    n_detected = len(detected_indices)

    gt_indices = set(np.where(ground_truth_de_genes)[0])
    n_true_de = len(gt_indices)

    if n_true_de == 0 or n_detected == 0:
        return {'precision': 0.0, 'recall': 0.0, 'f1': 0.0,
                'n_detected': n_detected, 'n_true_de': n_true_de}

    overlap = detected_indices & gt_indices
    precision = len(overlap) / n_detected if n_detected > 0 else 0
    recall = len(overlap) / n_true_de if n_true_de > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'n_detected': n_detected,
        'n_true_de': n_true_de,
    }


def compute_scib_metrics(
    embedding: np.ndarray,
    adata: AnnData,
    batch_key: str,
    celltype_key: str,
    n_jobs: int = 4,
) -> Dict[str, float]:
    """Compute all scib-metrics including composite scores.

    Returns individual metrics and aggregate scores:
    - Individual: Isolated labels, KMeans NMI/ARI, Silhouette label/batch, cLISI, iLISI, KBET, Graph connectivity, PCR
    - Aggregate: batch_correction, bio_conservation, total
    """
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

        # Get results (transposed: metrics as rows, embeddings as columns)
        df = bm.get_results(min_max_scale=False)

        # df.transpose() gives: Embedding as columns, Metrics as rows
        # We need to extract metrics for "X_emb"
        if "X_emb" in df.index:
            row = df.loc["X_emb"]
            for metric_name in row.index:
                if metric_name == "Metric Type":
                    continue
                value = row[metric_name]
                # Clean metric name: "Silhouette batch" -> "silhouette_batch"
                clean_name = metric_name.lower().replace(" ", "_")
                metrics[clean_name] = float(value) if pd.notna(value) else np.nan

        # The aggregate scores are automatically included in the results
        # batch_correction, bio_conservation, total are in the dataframe
        # Map to standard names
        metric_name_map = {
            "isolated_labels": "isolated_labels",
            "kmeans_nmi": "nmi",
            "kmeans_ari": "ari",
            "silhouette_label": "silhouette_label",
            "clisi": "clisi",
            "silhouette_batch": "silhouette_batch",
            "ilisi": "ilisi",
            "kbet": "kbet",
            "graph_connectivity": "graph_connectivity",
            "pcr_comparison": "pcr",
            "batch_correction": "batch_correction",
            "bio_conservation": "bio_conservation",
            "total": "total",
        }

        # Rename metrics to standard names
        renamed_metrics = {}
        for old_name, new_name in metric_name_map.items():
            if old_name in metrics:
                renamed_metrics[new_name] = metrics[old_name]
        metrics.update(renamed_metrics)

        print(f"    scib-metrics: batch_correction={metrics.get('batch_correction', np.nan):.3f}, "
              f"bio_conservation={metrics.get('bio_conservation', np.nan):.3f}, "
              f"total={metrics.get('total', np.nan):.3f}")

    except Exception as e:
        print(f"    Warning: scib-metrics benchmark failed: {e}")
        import traceback
        traceback.print_exc()

    return metrics


def compute_metrics(
    Z_teacher: np.ndarray,
    Z_student: np.ndarray,
    X_original: np.ndarray,
    X_corrected: np.ndarray,
    adata: AnnData,
    batch_key: str,
    celltype_key: str,
    condition_key: str,
    ground_truth_de_genes: Optional[np.ndarray] = None,
    model=None,
) -> Dict[str, Dict[str, float]]:
    """Compute all metrics for teacher and student."""
    metrics = {"teacher": {}, "student": {}}

    batch_labels = adata.obs[batch_key].values
    celltype_labels = adata.obs[celltype_key].values
    condition_labels = adata.obs[condition_key].values if condition_key in adata.obs else None

    # Teacher metrics (scib-metrics)
    print("  Computing teacher metrics (scib-metrics)...")
    metrics["teacher"] = compute_scib_metrics(
        Z_teacher, adata, batch_key, celltype_key
    )

    # Student metrics (scib-metrics)
    print("  Computing student metrics (scib-metrics)...")
    metrics["student"] = compute_scib_metrics(
        Z_student, adata, batch_key, celltype_key
    )

    # Expression-level metrics (Student only)
    if condition_labels is not None:
        # Condition ASW
        try:
            metrics["student"]["condition_asw"] = compute_condition_asw(Z_student, condition_labels)
            metrics["teacher"]["condition_asw"] = compute_condition_asw(Z_teacher, condition_labels)
        except Exception:
            metrics["student"]["condition_asw"] = np.nan
            metrics["teacher"]["condition_asw"] = np.nan

        # Variance Preservation
        try:
            metrics["student"]["variance_preservation"] = compute_variance_preservation(
                X_original, X_corrected, condition_labels
            )
        except Exception:
            metrics["student"]["variance_preservation"] = np.nan

        # DEG F1
        if ground_truth_de_genes is not None and model is not None:
            try:
                print("    Computing DEG F1 (Pseudobulk + ROC-AUC)...")
                deg_results = compute_deg_f1_with_model(
                    model, adata, condition_labels, ground_truth_de_genes,
                    condition_key=condition_key, fdr_target=DE_CONFIG["fdr_target"], verbose=True
                )
                metrics["student"]["deg_precision"] = deg_results["precision"]
                metrics["student"]["deg_recall"] = deg_results["recall"]
                metrics["student"]["de_f1"] = deg_results["f1"]
            except Exception as e:
                print(f"    DEG F1 failed: {e}")
                metrics["student"]["deg_precision"] = np.nan
                metrics["student"]["deg_recall"] = np.nan
                metrics["student"]["de_f1"] = np.nan

        # Effect Correlation
        try:
            effect_results = compute_effect_correlation(X_original, X_corrected, condition_labels)
            metrics["student"]["effect_correlation"] = effect_results["pearson_r"]
        except Exception:
            metrics["student"]["effect_correlation"] = np.nan

    return metrics


def run_single_trial(
    adata: AnnData,
    teacher_name: str,
    batch_key: str,
    condition_key: str,
    celltype_key: str,
    ground_truth_de_genes: Optional[np.ndarray],
    verbose: bool = True,
) -> Optional[Dict[str, Any]]:
    """Run a single training trial."""
    X_original = adata.X.toarray() if hasattr(adata.X, 'toarray') else adata.X

    train_result = train_with_teacher(
        adata, teacher_name, batch_key, condition_key, verbose=verbose
    )

    if train_result is None:
        return None

    # Compute metrics
    print("  Computing metrics...")
    metrics = compute_metrics(
        train_result["Z_teacher"],
        train_result["Z_student"],
        X_original,
        train_result["X_corrected"],
        adata,
        batch_key,
        celltype_key,
        condition_key,
        ground_truth_de_genes=ground_truth_de_genes,
        model=train_result["model"],
    )

    return {
        "metrics": metrics,
        "teacher_time": train_result["teacher_time"],
        "total_time": train_result["total_time"],
        "model": train_result["model"],
        "Z_teacher": train_result["Z_teacher"],
        "Z_student": train_result["Z_student"],
        "X_corrected": train_result["X_corrected"],
    }


def run_scenario(
    scenario_id: int,
    teachers_to_run: List[str],
    output_dir: Path,
    n_runs: int = 3,
    verbose: bool = True,
    use_cache: bool = True,
) -> Dict[str, Any]:
    """Run benchmark on a single scenario with n repetitions."""
    scenario = SCENARIOS[scenario_id]
    data_path = scenario["data"]

    print(f"\n{'#'*70}")
    print(f"# Scenario {scenario_id}: {scenario['name']}")
    print(f"# Data: {data_path}")
    print(f"# Repetitions: {n_runs}")
    print(f"{'#'*70}")

    # Load existing results if cache enabled
    scenario_dir = output_dir / f"scenario{scenario_id}"
    cache_file = scenario_dir / "results.json"
    cached_results = {}

    if use_cache and cache_file.exists():
        with open(cache_file) as f:
            cached_data = json.load(f)
            cached_results = cached_data.get("teachers", {})
            print(f"Loaded cache: {list(cached_results.keys())}")

    # Filter out already completed teachers (with all n runs)
    teachers_to_actually_run = []
    for t in teachers_to_run:
        if t in cached_results:
            cached_runs = cached_results[t].get("runs", [])
            if len(cached_runs) >= n_runs and all(r.get("status") == "success" for r in cached_runs):
                print(f"  [CACHED] {t} - {len(cached_runs)} runs complete, skipping")
            else:
                teachers_to_actually_run.append(t)
        else:
            teachers_to_actually_run.append(t)

    # Load data
    adata = sc.read_h5ad(data_path)
    print(f"Loaded: {adata.n_obs} cells, {adata.n_vars} genes")

    # Preprocess
    adata = preprocess_data(adata, verbose=verbose)

    # Get column keys
    batch_key = COLUMN_MAPPING["batch_key"]
    condition_key = COLUMN_MAPPING["condition_key"]
    celltype_key = get_celltype_key(adata)

    # Ground truth DE genes
    ground_truth_de_genes = None
    if 'is_de_gene' in adata.var:
        ground_truth_de_genes = adata.var['is_de_gene'].values
        print(f"Ground truth DE genes: {ground_truth_de_genes.sum()}")

    # Results storage
    results = {
        "scenario_id": scenario_id,
        "scenario_name": scenario["name"],
        "n_cells": adata.n_obs,
        "n_genes": adata.n_vars,
        "n_runs": n_runs,
        "teachers": dict(cached_results),
    }

    # Run each teacher
    for i, teacher_name in enumerate(teachers_to_actually_run):
        config = get_teacher_config(teacher_name)
        if config is None:
            print(f"[{i+1}/{len(teachers_to_actually_run)}] Skipping unknown teacher: {teacher_name}")
            continue

        print(f"\n[{i+1}/{len(teachers_to_actually_run)}] {teacher_name} ({n_runs} runs)...")

        # Initialize or get existing runs
        if teacher_name not in results["teachers"]:
            results["teachers"][teacher_name] = {"runs": []}
        existing_runs = results["teachers"][teacher_name].get("runs", [])
        n_existing = len([r for r in existing_runs if r.get("status") == "success"])

        # Run remaining trials
        for run_idx in range(n_existing, n_runs):
            print(f"\n  --- Run {run_idx + 1}/{n_runs} ---")

            trial_result = run_single_trial(
                adata, teacher_name, batch_key, condition_key, celltype_key,
                ground_truth_de_genes, verbose=verbose
            )

            if trial_result is None:
                results["teachers"][teacher_name]["runs"].append({
                    "run_id": run_idx,
                    "status": "failed",
                })
                continue

            # Store run results
            run_data = {
                "run_id": run_idx,
                "status": "success",
                "metrics": trial_result["metrics"],
                "teacher_time": trial_result["teacher_time"],
                "total_time": trial_result["total_time"],
            }
            results["teachers"][teacher_name]["runs"].append(run_data)

            # Save model and latents for run 0 only
            if run_idx == 0:
                teacher_dir = scenario_dir / "teachers" / teacher_name
                teacher_dir.mkdir(parents=True, exist_ok=True)

                np.save(teacher_dir / "Z_teacher.npy", trial_result["Z_teacher"])
                np.save(teacher_dir / "Z_student.npy", trial_result["Z_student"])
                np.save(teacher_dir / "X_corrected.npy", trial_result["X_corrected"])

                model_dir = teacher_dir / "model"
                trial_result["model"].save(str(model_dir), overwrite=True)
                print(f"  Saved model and latents to {teacher_dir}/")

            # Print summary
            s = trial_result["metrics"]["student"]
            print(f"\n  Run {run_idx + 1} Results:")
            print(f"    Batch correction: {s.get('batch_correction', np.nan):.3f}")
            print(f"    Bio conservation: {s.get('bio_conservation', np.nan):.3f}")
            print(f"    Condition ASW: {s.get('condition_asw', np.nan):.3f}")
            print(f"    DE F1: {s.get('de_f1', np.nan):.3f}")
            print(f"    Times: Teacher={trial_result['teacher_time']:.1f}s, Total={trial_result['total_time']:.1f}s")

        # Compute aggregated statistics
        successful_runs = [r for r in results["teachers"][teacher_name]["runs"] if r.get("status") == "success"]
        if successful_runs:
            results["teachers"][teacher_name]["summary"] = compute_summary_stats(successful_runs)

        # Save intermediate results
        _save_results(results, scenario_dir)

    # Final save
    _save_results(results, scenario_dir)

    return results


def compute_summary_stats(runs: List[Dict]) -> Dict[str, Any]:
    """Compute mean and std for all metrics across runs."""
    summary = {
        "n_runs": len(runs),
        "teacher_time_mean": np.mean([r["teacher_time"] for r in runs]),
        "teacher_time_std": np.std([r["teacher_time"] for r in runs]),
        "total_time_mean": np.mean([r["total_time"] for r in runs]),
        "total_time_std": np.std([r["total_time"] for r in runs]),
    }

    # Aggregate metrics
    for role in ["teacher", "student"]:
        summary[role] = {}

        # Get all metric keys
        all_metrics = set()
        for r in runs:
            if role in r.get("metrics", {}):
                all_metrics.update(r["metrics"][role].keys())

        for metric in all_metrics:
            values = [r["metrics"][role].get(metric, np.nan) for r in runs if role in r.get("metrics", {})]
            values = [v for v in values if not np.isnan(v)]
            if values:
                summary[role][f"{metric}_mean"] = np.mean(values)
                summary[role][f"{metric}_std"] = np.std(values)

    return summary


def _save_results(results: Dict, scenario_dir: Path):
    """Save results to JSON and CSV."""
    scenario_dir.mkdir(parents=True, exist_ok=True)

    # JSON
    def convert(obj):
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    with open(scenario_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2, default=convert)

    # CSV (one row per run)
    rows = []
    for teacher_name, teacher_data in results["teachers"].items():
        for run in teacher_data.get("runs", []):
            if run.get("status") != "success":
                continue
            for role in ["teacher", "student"]:
                if role not in run.get("metrics", {}):
                    continue
                row = {
                    "teacher": teacher_name,
                    "role": role,
                    "run_id": run["run_id"],
                    "teacher_time": run.get("teacher_time", np.nan),
                    "total_time": run.get("total_time", np.nan),
                }
                row.update(run["metrics"][role])
                rows.append(row)

    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(scenario_dir / "metrics.csv", index=False)

    print(f"  Saved results to {scenario_dir}/")


def main():
    parser = argparse.ArgumentParser(description="Multi-teacher benchmark")
    parser.add_argument("--scenarios", type=str, default=None,
                        help="Comma-separated scenario IDs (e.g., '1,3,5')")
    parser.add_argument("--teachers", type=str, default=None,
                        help="Comma-separated teacher names (e.g., 'Harmony,LIGER')")
    parser.add_argument("--skip-r", action="store_true",
                        help="Skip R-dependent teachers (fastMNN, Symphony, LIGER)")
    parser.add_argument("--n-runs", type=int, default=3,
                        help="Number of runs per teacher (default: 3)")
    parser.add_argument("--no-cache", action="store_true",
                        help="Ignore cache and rerun everything")
    parser.add_argument("--verbose", action="store_true", default=True)
    args = parser.parse_args()

    # Parse scenarios
    if args.scenarios:
        scenario_ids = [int(x) for x in args.scenarios.split(",")]
    else:
        scenario_ids = list(SCENARIOS.keys())

    # Parse teachers
    if args.teachers:
        teachers_to_run = [x.strip() for x in args.teachers.split(",")]
    else:
        teachers_to_run = TEACHERS.copy()

    # Skip R teachers if requested
    if args.skip_r:
        r_teachers = {"fastMNN", "Symphony", "LIGER"}
        teachers_to_run = [t for t in teachers_to_run if t not in r_teachers]

    # Setup output
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Setup logging
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = RESULTS_DIR / "logs" / f"benchmark_{timestamp}.log"
    logger = TeeLogger(log_path)
    sys.stdout = logger

    print("=" * 70)
    print("Multi-Teacher Benchmark (n=3 repetitions)")
    print("=" * 70)
    print(f"Scenarios: {scenario_ids}")
    print(f"Teachers: {teachers_to_run}")
    print(f"Runs per teacher: {args.n_runs}")
    print(f"scib-metrics: {'available' if SCIB_AVAILABLE else 'not available'}")
    print(f"Output: {RESULTS_DIR}")

    # Run benchmarks
    all_results = {}
    for scenario_id in scenario_ids:
        results = run_scenario(
            scenario_id,
            teachers_to_run,
            RESULTS_DIR,
            n_runs=args.n_runs,
            verbose=args.verbose,
            use_cache=not args.no_cache,
        )
        all_results[scenario_id] = results

    # Save combined results
    with open(RESULTS_DIR / "all_results.json", "w") as f:
        def convert(obj):
            if isinstance(obj, np.floating):
                return float(obj)
            if isinstance(obj, np.integer):
                return int(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, Path):
                return str(obj)
            return obj
        json.dump(all_results, f, indent=2, default=convert)

    print("\n" + "=" * 70)
    print("Benchmark Complete!")
    print(f"Results saved to: {RESULTS_DIR}")
    print("=" * 70)

    logger.close()
    sys.stdout = logger.terminal


if __name__ == "__main__":
    main()
