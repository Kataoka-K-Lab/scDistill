#!/usr/bin/env python
"""Test different teachers' impact on Null DEG False Positive Rate.

Train scDistill with ComBat and Symphony teachers, then evaluate FP rate
on Healthy (Wilk) vs Healthy (Stephenson) null comparison.

Usage:
    PYTHONPATH=. uv run python benchmarks/3_RealData/test_teacher_fp.py
"""

import os
import sys

os.environ["PYTHONUNBUFFERED"] = "1"
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc

from scdistill import Distiller
from scdistill.teachers import CombatTeacher, HarmonyTeacher, SymphonyTeacher

# Paths
DATA_PATH = Path("benchmarks/3_RealData/data/covid/combined_qc.h5ad")
OUTPUT_DIR = Path("benchmarks/3_RealData/results/covid/test")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# DE thresholds (same as 08_null_deg_evaluation.py)
LFC_THRESHOLD = 0.5
FDR_THRESHOLD = 0.05

TEACHERS = {
    "combat": CombatTeacher(),
    "symphony": SymphonyTeacher(),
}


def compute_null_deg_wilcoxon(adata_corrected, method_name):
    """Compute Null DEG FP rate using Wilcoxon (Healthy vs Healthy)."""
    healthy = adata_corrected[adata_corrected.obs["condition"] == "healthy"].copy()

    study_counts = healthy.obs["study"].value_counts()
    print(f"  {method_name} healthy cells by study: {study_counts.to_dict()}")

    sc.tl.rank_genes_groups(healthy, groupby="study", method="wilcoxon", use_raw=False)
    result = sc.get.rank_genes_groups_df(healthy, group="wilk")

    result["is_fp"] = (
        (result["pvals_adj"] < FDR_THRESHOLD)
        & (result["logfoldchanges"].abs() >= LFC_THRESHOLD)
    )
    n_fp = result["is_fp"].sum()
    pct_fp = 100 * n_fp / len(result)
    return n_fp, len(result), pct_fp


def main():
    print("=" * 60)
    print("Teacher Comparison: Null DEG False Positive Rate")
    print("=" * 60)

    # Load data
    print("\nLoading data...")
    adata = sc.read_h5ad(DATA_PATH)
    print(f"  Data: {adata.n_obs} cells, {adata.n_vars} genes")

    results = []

    for teacher_name, teacher in TEACHERS.items():
        print(f"\n{'='*60}")
        print(f"Training scDistill with {teacher_name} teacher...")
        print(f"{'='*60}")

        model_dir = OUTPUT_DIR / f"scdistill_{teacher_name}" / "model"
        model_dir.mkdir(parents=True, exist_ok=True)

        # Train model
        model = Distiller(
            adata,
            batch_key="study",
            teacher=teacher,
            n_hidden=128,
            n_layers=2,
            n_latent=50,
            pca_method="pearson_residuals",
        )
        model.train(
            n_epochs_encoder=100,
            n_epochs_decoder=100,
        )
        model.save(str(model_dir), overwrite=True)

        # Get corrected expression
        X_corrected = model.corrected_expression()
        adata_corrected = sc.AnnData(X_corrected, obs=adata.obs.copy())
        adata_corrected.var_names = model.gene_names
        sc.pp.normalize_total(adata_corrected, target_sum=1e4)
        sc.pp.log1p(adata_corrected)

        # Compute FP rate
        print(f"\nComputing Null DEG FP rate ({teacher_name})...")
        n_fp, n_genes, pct_fp = compute_null_deg_wilcoxon(
            adata_corrected, f"scDistill_{teacher_name}"
        )
        print(f"  FP: {n_fp}/{n_genes} ({pct_fp:.1f}%)")

        results.append({
            "teacher": teacher_name,
            "n_genes": n_genes,
            "n_fp": n_fp,
            "pct_fp": pct_fp,
        })

    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    summary_df = pd.DataFrame(results)
    print(summary_df.to_string(index=False))

    summary_df.to_csv(OUTPUT_DIR / "teacher_fp_comparison.csv", index=False)
    print(f"\nSaved: {OUTPUT_DIR / 'teacher_fp_comparison.csv'}")


if __name__ == "__main__":
    main()
