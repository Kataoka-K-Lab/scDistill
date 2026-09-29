#!/usr/bin/env python
"""Test Harmony and ComBat teachers against benchmark results.

Verifies that the teachers module produces similar results to
benchmarks/5_multi_teachers/results/scenario1.

Usage:
    python tests/exec_test/test_teachers_benchmark.py
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np
import scanpy as sc

from scdistill import Distiller
from scdistill.teachers import HarmonyTeacher, CombatTeacher
from scdistill.evaluation import DistillBenchmarker, compute_condition_asw

DATA_PATH = PROJECT_ROOT / "simulation/results/scenario1/data.h5ad"

# Expected ranges from benchmark (mean ± tolerance, wider for single run)
EXPECTED = {
    "Harmony": {
        "batch_correction": (0.75, 0.92),
        "bio_conservation": (0.85, 0.95),
        "de_f1": (0.95, 1.0),
    },
    "ComBat": {
        "batch_correction": (0.72, 0.92),  # Wider tolerance for ComBat variance
        "bio_conservation": (0.70, 0.95),
        "de_f1": (0.95, 1.0),
    },
}


def compute_de_f1(model, adata, condition_key, ground_truth_de_genes):
    """Compute DE F1 using ROC-AUC optimal threshold (like benchmark)."""
    from sklearn.metrics import roc_curve

    conditions = adata.obs[condition_key].unique()
    if len(conditions) != 2:
        return np.nan

    # First pass: get all LFCs without threshold
    de_raw = model.differential_expression(
        adata=adata,
        groupby=condition_key,
        group1=str(conditions[0]),
        group2=str(conditions[1]),
        sample_key="sample",
        how="pseudobulk",
        min_cells_per_sample=5,
        lfc_threshold=0.0,
        fdr_threshold=1.0,
    )

    # Build gene LFC map
    gene_names = model.adata.var_names.tolist()
    gene_to_idx = {g: i for i, g in enumerate(gene_names)}
    gene_to_lfc = dict(zip(de_raw["gene"], de_raw["lfc"]))
    pred_lfc = np.array([np.abs(gene_to_lfc.get(g, 0.0)) for g in gene_names])

    # Find optimal threshold via ROC-AUC (Youden's J)
    try:
        fpr, tpr, thresholds = roc_curve(ground_truth_de_genes.astype(int), pred_lfc)
        j_scores = tpr - fpr
        optimal_lfc = max(0.1, thresholds[np.argmax(j_scores)])
    except Exception:
        optimal_lfc = 0.25

    # Second pass: apply optimal threshold
    de_results = model.differential_expression(
        adata=adata,
        groupby=condition_key,
        group1=str(conditions[0]),
        group2=str(conditions[1]),
        sample_key="sample",
        how="pseudobulk",
        min_cells_per_sample=5,
        lfc_threshold=optimal_lfc,
        fdr_threshold=0.05,
    )

    # Compute F1
    detected = set(gene_to_idx[g] for g in de_results[de_results['is_de']]['gene'] if g in gene_to_idx)
    ground_truth = set(np.where(ground_truth_de_genes)[0])

    if len(ground_truth) == 0 or len(detected) == 0:
        return 0.0

    overlap = detected & ground_truth
    precision = len(overlap) / len(detected)
    recall = len(overlap) / len(ground_truth)
    return 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0


def run_test(teacher_name, teacher, adata, batch_key, condition_key, celltype_key, gt_de_genes):
    """Run test for a single teacher."""
    print(f"\n{'='*60}")
    print(f"Testing: {teacher_name}")
    print(f"{'='*60}")

    model = Distiller(adata.copy(), batch_key=batch_key, teacher=teacher)
    model.train(max_epochs=200, verbose=True)

    # Get embeddings
    Z_student = model.get_latent_representation()
    adata_eval = adata.copy()
    adata_eval.obsm["X_student"] = Z_student

    # scIB metrics via DistillBenchmarker
    bm = DistillBenchmarker(
        adata_eval,
        batch_key=batch_key,
        label_key=celltype_key,
        embedding_obsm_keys=["X_student"],
    )
    bm.benchmark()
    df = bm.get_results()

    metrics = {
        "batch_correction": float(df.loc["X_student", "Batch correction"]),
        "bio_conservation": float(df.loc["X_student", "Bio conservation"]),
    }

    # DE F1
    if gt_de_genes is not None:
        metrics["de_f1"] = compute_de_f1(model, adata, condition_key, gt_de_genes)

    return metrics


def check_metrics(teacher_name, metrics):
    """Check if metrics are within expected ranges."""
    expected = EXPECTED.get(teacher_name, {})
    all_passed = True

    print(f"\n  Checking {teacher_name}:")
    for name, (low, high) in expected.items():
        value = metrics.get(name, np.nan)
        if np.isnan(value):
            print(f"    [WARN] {name}: NaN")
            all_passed = False
        elif low <= value <= high:
            print(f"    [PASS] {name}: {value:.4f}")
        else:
            print(f"    [FAIL] {name}: {value:.4f} (expected {low:.2f}-{high:.2f})")
            all_passed = False

    return all_passed


def main():
    print("=" * 70)
    print("Teacher Benchmark Test")
    print("=" * 70)

    if not DATA_PATH.exists():
        print(f"ERROR: Data not found at {DATA_PATH}")
        sys.exit(1)

    # Load and preprocess
    adata = sc.read_h5ad(DATA_PATH)
    print(f"Loaded: {adata.n_obs} cells x {adata.n_vars} genes")

    if adata.X.max() > 20:
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)

    batch_key = "batch"
    condition_key = "condition"
    celltype_key = "celltype" if "celltype" in adata.obs else "cell_type"
    gt_de_genes = adata.var.get('is_de_gene', None)
    if gt_de_genes is not None:
        gt_de_genes = gt_de_genes.values

    # Test teachers
    teachers = {
        "Harmony": HarmonyTeacher(covariate_key=condition_key),
        "ComBat": CombatTeacher(),
    }

    all_passed = True
    for name, teacher in teachers.items():
        metrics = run_test(name, teacher, adata, batch_key, condition_key, celltype_key, gt_de_genes)
        if not check_metrics(name, metrics):
            all_passed = False

    print("\n" + "=" * 70)
    print("ALL TESTS PASSED" if all_passed else "SOME TESTS FAILED")
    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
