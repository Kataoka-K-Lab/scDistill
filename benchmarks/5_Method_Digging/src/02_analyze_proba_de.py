#!/usr/bin/env python
"""
02_analyze_proba_de.py

Analyze why scVI's proba_de results in low recall despite accurate LFC estimates.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import scvi

# Add src to path
sys.path.insert(0, str(Path(__file__).parents[2] / "src"))

# Paths
SCENARIO_DIR = Path("simulation/results/scenario1")
RESULTS_DIR = Path("benchmarks/1_Method_Comparison/results/scenario1")
OUTPUT_DIR = Path("benchmarks/5_Method_Digging/data")


def main():
    print("=" * 60)
    print("Analyzing scVI proba_de distribution")
    print("=" * 60)

    # Load gene info
    gene_info = pd.read_csv(OUTPUT_DIR / "gene_info.csv")
    true_de_genes = set(gene_info[gene_info["is_de"]]["gene"].values)
    print(f"True DE genes: {len(true_de_genes)}")

    # Load scVI DE results
    de_scvi = pd.read_csv(RESULTS_DIR / "scvi" / "de_results.csv")
    print(f"scVI DE results: {len(de_scvi)} genes")

    # Merge with true DE status
    de_scvi["true_de"] = de_scvi["gene"].isin(true_de_genes)
    de_scvi["abs_lfc"] = de_scvi["lfc_mean"].abs()

    # === 1. Basic statistics ===
    print("\n" + "=" * 60)
    print("1. Basic Statistics")
    print("=" * 60)

    true_de_df = de_scvi[de_scvi["true_de"]]
    non_de_df = de_scvi[~de_scvi["true_de"]]

    print(f"\nTrue DE genes (n={len(true_de_df)}):")
    print(f"  proba_de: mean={true_de_df['proba_de'].mean():.3f}, "
          f"median={true_de_df['proba_de'].median():.3f}, "
          f"std={true_de_df['proba_de'].std():.3f}")
    print(f"  |LFC|: mean={true_de_df['abs_lfc'].mean():.3f}, "
          f"median={true_de_df['abs_lfc'].median():.3f}")

    print(f"\nNon-DE genes (n={len(non_de_df)}):")
    print(f"  proba_de: mean={non_de_df['proba_de'].mean():.3f}, "
          f"median={non_de_df['proba_de'].median():.3f}, "
          f"std={non_de_df['proba_de'].std():.3f}")
    print(f"  |LFC|: mean={non_de_df['abs_lfc'].mean():.3f}, "
          f"median={non_de_df['abs_lfc'].median():.3f}")

    # === 2. proba_de distribution ===
    print("\n" + "=" * 60)
    print("2. proba_de Distribution")
    print("=" * 60)

    # Percentiles for true DE genes
    print("\nTrue DE genes proba_de percentiles:")
    for p in [10, 25, 50, 75, 90, 95, 99]:
        val = np.percentile(true_de_df["proba_de"], p)
        print(f"  {p}th: {val:.3f}")

    # How many true DE genes have proba_de above various thresholds
    print("\nTrue DE genes above proba_de thresholds:")
    for thresh in [0.5, 0.7, 0.8, 0.9, 0.95, 0.99]:
        count = (true_de_df["proba_de"] >= thresh).sum()
        pct = 100 * count / len(true_de_df)
        print(f"  >= {thresh}: {count}/{len(true_de_df)} ({pct:.1f}%)")

    # === 3. False positive analysis ===
    print("\n" + "=" * 60)
    print("3. False Positive Analysis (Non-DE genes)")
    print("=" * 60)

    print("\nNon-DE genes above proba_de thresholds:")
    for thresh in [0.5, 0.7, 0.8, 0.9, 0.95, 0.99]:
        count = (non_de_df["proba_de"] >= thresh).sum()
        pct = 100 * count / len(non_de_df)
        print(f"  >= {thresh}: {count}/{len(non_de_df)} ({pct:.2f}%)")

    # === 4. Performance at different thresholds ===
    print("\n" + "=" * 60)
    print("4. Performance at Different Thresholds")
    print("=" * 60)

    results = []
    for proba_thresh in [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]:
        for lfc_thresh in [0.0, 0.25, 0.5]:
            predicted_de = (de_scvi["proba_de"] >= proba_thresh) & (de_scvi["abs_lfc"] >= lfc_thresh)
            tp = (predicted_de & de_scvi["true_de"]).sum()
            fp = (predicted_de & ~de_scvi["true_de"]).sum()
            fn = (~predicted_de & de_scvi["true_de"]).sum()

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

            results.append({
                "proba_thresh": proba_thresh,
                "lfc_thresh": lfc_thresh,
                "TP": tp,
                "FP": fp,
                "FN": fn,
                "Precision": precision,
                "Recall": recall,
                "F1": f1,
            })

    results_df = pd.DataFrame(results)
    print("\nPrecision/Recall/F1 at different thresholds:")
    print(results_df.to_string(index=False))

    # Best F1
    best_idx = results_df["F1"].idxmax()
    best_row = results_df.loc[best_idx]
    print(f"\nBest F1: {best_row['F1']:.3f} "
          f"(proba_de>={best_row['proba_thresh']}, |LFC|>={best_row['lfc_thresh']})")

    # === 5. Why low proba_de despite high LFC? ===
    print("\n" + "=" * 60)
    print("5. Genes with High LFC but Low proba_de")
    print("=" * 60)

    # True DE genes with |LFC| >= 0.5 but proba_de < 0.9
    high_lfc_low_proba = true_de_df[(true_de_df["abs_lfc"] >= 0.5) & (true_de_df["proba_de"] < 0.9)]
    print(f"\nTrue DE genes with |LFC| >= 0.5 but proba_de < 0.9: {len(high_lfc_low_proba)}")

    if len(high_lfc_low_proba) > 0:
        print("\nTop 10 examples:")
        for _, row in high_lfc_low_proba.nlargest(10, "abs_lfc").iterrows():
            print(f"  {row['gene']}: LFC={row['lfc_mean']:.3f}, proba_de={row['proba_de']:.3f}, BF={row['bayes_factor']:.3f}")

    # === 6. Load original data and check cell-level variance ===
    print("\n" + "=" * 60)
    print("6. Loading original data to check variance")
    print("=" * 60)

    # Load original data
    adata = sc.read_h5ad(SCENARIO_DIR / "data.h5ad")
    print(f"Data: {adata.n_obs} cells, {adata.n_vars} genes")

    # Load scVI model
    scvi.model.SCVI.setup_anndata(adata, batch_key="batch")
    scvi_model = scvi.model.SCVI.load(str(RESULTS_DIR / "scvi" / "model" / "scvi_model"), adata=adata)

    # Get normalized expression (library_size=1e4)
    print("Getting normalized expression...")
    normalized_expr = scvi_model.get_normalized_expression(library_size=1e4)
    normalized_expr_log = np.log1p(normalized_expr)

    # Calculate coefficient of variation for each gene
    gene_cv = {}
    for cond in ["condition_A", "condition_B"]:
        mask = adata.obs["condition"] == cond
        expr_cond = normalized_expr_log.values[mask.values, :] if hasattr(mask, 'values') else normalized_expr_log[mask, :]
        mean_expr = expr_cond.mean(axis=0)
        std_expr = expr_cond.std(axis=0)
        cv = std_expr / (mean_expr + 1e-8)
        gene_cv[cond] = cv

    # Add CV to de_scvi
    gene_to_idx = {g: i for i, g in enumerate(adata.var_names)}
    de_scvi["cv_A"] = de_scvi["gene"].apply(lambda g: gene_cv["condition_A"][gene_to_idx[g]])
    de_scvi["cv_B"] = de_scvi["gene"].apply(lambda g: gene_cv["condition_B"][gene_to_idx[g]])
    de_scvi["avg_cv"] = (de_scvi["cv_A"] + de_scvi["cv_B"]) / 2

    # Check CV correlation with proba_de
    print("\nCV correlation with proba_de (for true DE genes):")
    merged_df = de_scvi[de_scvi["true_de"]]
    corr = merged_df["avg_cv"].corr(merged_df["proba_de"])
    print(f"  Correlation: {corr:.3f}")

    # === 7. Check if it's related to effect size ===
    print("\n" + "=" * 60)
    print("7. Effect Size vs proba_de Relationship")
    print("=" * 60)

    # Merge with true LFC
    true_lfc = gene_info[["gene", "true_lfc"]].copy()
    de_scvi_with_true = de_scvi.merge(true_lfc, on="gene", how="left")
    de_scvi_with_true["true_abs_lfc"] = de_scvi_with_true["true_lfc"].abs()

    # For true DE genes
    true_de_with_true = de_scvi_with_true[de_scvi_with_true["true_de"]]

    # Correlation between true effect size and proba_de
    corr_effect = true_de_with_true["true_abs_lfc"].corr(true_de_with_true["proba_de"])
    print(f"Correlation between |true_lfc| and proba_de: {corr_effect:.3f}")

    # Also check correlation with estimated LFC
    corr_est_lfc = true_de_with_true["abs_lfc"].corr(true_de_with_true["proba_de"])
    print(f"Correlation between |estimated_lfc| and proba_de: {corr_est_lfc:.3f}")

    # Bins by true effect size
    print("\nProba_de by true |LFC| bins:")
    bins = [0, 0.5, 1.0, 1.5, 2.0, float('inf')]
    labels = ["0-0.5", "0.5-1", "1-1.5", "1.5-2", "2+"]
    true_de_with_true["lfc_bin"] = pd.cut(true_de_with_true["true_abs_lfc"], bins=bins, labels=labels)

    for label in labels:
        subset = true_de_with_true[true_de_with_true["lfc_bin"] == label]
        if len(subset) > 0:
            print(f"  {label}: n={len(subset)}, mean_proba_de={subset['proba_de'].mean():.3f}, "
                  f"recall@0.9={100*(subset['proba_de'] >= 0.9).sum()/len(subset):.1f}%")

    # === 8. Save analysis results ===
    print("\n" + "=" * 60)
    print("Saving results")
    print("=" * 60)

    results_df.to_csv(OUTPUT_DIR / "proba_de_threshold_analysis.csv", index=False)
    print(f"Saved: proba_de_threshold_analysis.csv")

    # Save summary
    summary = {
        "true_de_count": len(true_de_genes),
        "true_de_mean_proba_de": true_de_df["proba_de"].mean(),
        "true_de_recall_at_0.9": (true_de_df["proba_de"] >= 0.9).sum() / len(true_de_df),
        "non_de_fp_rate_at_0.9": (non_de_df["proba_de"] >= 0.9).sum() / len(non_de_df),
        "corr_effect_proba": corr_effect,
        "best_f1": best_row["F1"],
        "best_proba_thresh": best_row["proba_thresh"],
        "best_lfc_thresh": best_row["lfc_thresh"],
    }
    pd.DataFrame([summary]).to_csv(OUTPUT_DIR / "proba_de_analysis_summary.csv", index=False)
    print(f"Saved: proba_de_analysis_summary.csv")

    print("\nDone!")


if __name__ == "__main__":
    main()
