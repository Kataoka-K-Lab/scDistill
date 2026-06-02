#!/usr/bin/env python
"""Per-celltype Null DEG FP rate for ComBat vs Harmony teachers.

Load saved ComBat model and existing Harmony model,
compute per-celltype FP rates for comparison.

Usage:
    PYTHONPATH=. uv run python benchmarks/3_RealData/test_teacher_fp_celltype.py
"""

import os
import sys

os.environ["PYTHONUNBUFFERED"] = "1"
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

from pathlib import Path

import pandas as pd
import scanpy as sc

from scdistill import Distiller

# Paths
DATA_PATH = Path("benchmarks/3_RealData/data/covid/combined_qc.h5ad")
COMBAT_MODEL_DIR = Path("benchmarks/3_RealData/results/covid/test/scdistill_combat/model")
HARMONY_MODEL_DIR = Path("benchmarks/3_RealData/results/covid/scdistill_pearson/model")
OUTPUT_DIR = Path("benchmarks/3_RealData/results/covid/test")

# DE thresholds
LFC_THRESHOLD = 0.5
FDR_THRESHOLD = 0.05


def compute_fp_by_celltype(adata_corrected, method_name):
    """Compute per-celltype Null DEG FP rate (Healthy vs Healthy)."""
    healthy = adata_corrected[adata_corrected.obs["condition"] == "healthy"].copy()

    results = []
    for ct in sorted(healthy.obs["celltype_major"].unique()):
        ct_data = healthy[healthy.obs["celltype_major"] == ct].copy()

        study_counts = ct_data.obs["study"].value_counts()
        if len(study_counts) < 2 or study_counts.min() < 10:
            print(f"  {ct}: skipped (insufficient cells: {study_counts.to_dict()})")
            continue

        sc.tl.rank_genes_groups(ct_data, groupby="study", method="wilcoxon", use_raw=False)
        result = sc.get.rank_genes_groups_df(ct_data, group="wilk")

        is_fp = (result["pvals_adj"] < FDR_THRESHOLD) & (result["logfoldchanges"].abs() >= LFC_THRESHOLD)
        n_fp = is_fp.sum()
        n_genes = len(result)
        pct_fp = 100 * n_fp / n_genes

        n_wilk = study_counts.get("wilk", 0)
        n_steph = study_counts.get("stephenson", 0)

        print(f"  {ct}: FP={n_fp}/{n_genes} ({pct_fp:.1f}%) [wilk={n_wilk}, steph={n_steph}]")
        results.append({
            "method": method_name,
            "celltype": ct,
            "n_genes": n_genes,
            "n_fp": n_fp,
            "pct_fp": pct_fp,
            "n_wilk": n_wilk,
            "n_steph": n_steph,
        })

    return pd.DataFrame(results)


def load_and_prepare(model_path, adata, name):
    """Load model and prepare corrected expression."""
    print(f"\nLoading {name} model from {model_path}...")
    model = Distiller.load(str(model_path), adata=adata)

    X_corrected = model.corrected_expression()
    adata_corrected = sc.AnnData(X_corrected, obs=adata.obs.copy())
    adata_corrected.var_names = model.gene_names
    sc.pp.normalize_total(adata_corrected, target_sum=1e4)
    sc.pp.log1p(adata_corrected)
    return adata_corrected


def main():
    print("=" * 60)
    print("Per-Celltype Null DEG FP Rate: ComBat vs Harmony")
    print("=" * 60)

    # Load data
    print("\nLoading data...")
    adata = sc.read_h5ad(DATA_PATH)
    print(f"  Data: {adata.n_obs} cells, {adata.n_vars} genes")

    all_results = []

    # Harmony (existing model)
    if HARMONY_MODEL_DIR.exists():
        adata_harmony = load_and_prepare(HARMONY_MODEL_DIR, adata, "Harmony")
        print(f"\n--- Harmony (per celltype) ---")
        df_harmony = compute_fp_by_celltype(adata_harmony, "Harmony")
        all_results.append(df_harmony)
    else:
        print(f"\nHarmony model not found at {HARMONY_MODEL_DIR}")

    # ComBat
    if COMBAT_MODEL_DIR.exists():
        adata_combat = load_and_prepare(COMBAT_MODEL_DIR, adata, "ComBat")
        print(f"\n--- ComBat (per celltype) ---")
        df_combat = compute_fp_by_celltype(adata_combat, "ComBat")
        all_results.append(df_combat)
    else:
        print(f"\nComBat model not found at {COMBAT_MODEL_DIR}")

    # Combine and display comparison
    if all_results:
        combined = pd.concat(all_results, ignore_index=True)

        print(f"\n{'='*60}")
        print("COMPARISON: Per-Celltype FP Rate")
        print(f"{'='*60}")

        pivot = combined.pivot_table(
            index="celltype", columns="method", values="pct_fp"
        )
        if "Harmony" in pivot.columns and "ComBat" in pivot.columns:
            pivot["diff"] = pivot["Harmony"] - pivot["ComBat"]
            pivot = pivot.sort_values("diff", ascending=False)

        print(pivot.round(1).to_string())

        # Save
        output_path = OUTPUT_DIR / "teacher_fp_by_celltype.csv"
        combined.to_csv(output_path, index=False)
        print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()
