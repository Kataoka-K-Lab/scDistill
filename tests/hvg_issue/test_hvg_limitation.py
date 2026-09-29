#!/usr/bin/env python
"""Test script to demonstrate HVG/PCA limitation in scDistill.

This script uses Scenario 7 simulation data to show that:
1. Low-baseline DE genes (near-zero in control, high in treated) are not captured well in PCA
2. Harmony teacher operates in PCA space, so it cannot preserve these genes' information
3. scDistill's differential_expression() fails to detect these genes

Usage:
    uv run python tests/hvg_issue/test_hvg_limitation.py

Output:
    - tests/hvg_issue/results/ contains analysis results and figures
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, precision_recall_curve

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from scdistill import Distiller
from scdistill.teachers import HarmonyTeacher

# Paths
DATA_PATH = PROJECT_ROOT / "simulation/results/scenario7/data.h5ad"
RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def analyze_hvg_selection(adata):
    """Analyze which DE genes are selected as HVGs."""
    print("\n" + "=" * 70)
    print("1. HVG Selection Analysis")
    print("=" * 70)

    low_baseline_idx = adata.var["is_low_baseline_de"].values
    standard_de_idx = adata.var["is_de_gene"].values & ~low_baseline_idx
    non_de_idx = ~adata.var["is_de_gene"].values

    n_low_baseline = low_baseline_idx.sum()
    n_standard_de = standard_de_idx.sum()
    n_non_de = non_de_idx.sum()

    # Normalize and compute HVGs
    adata_temp = adata.copy()
    sc.pp.normalize_total(adata_temp, target_sum=1e4)
    sc.pp.log1p(adata_temp)
    sc.pp.highly_variable_genes(adata_temp, n_top_genes=500)

    hvg_mask = adata_temp.var["highly_variable"].values

    # HVG selection rates
    low_baseline_hvg = (hvg_mask & low_baseline_idx).sum()
    standard_de_hvg = (hvg_mask & standard_de_idx).sum()
    non_de_hvg = (hvg_mask & non_de_idx).sum()

    print(f"\nHVG Selection Rates (n_top_genes=500):")
    print(f"  Low-baseline DE: {low_baseline_hvg}/{n_low_baseline} ({100*low_baseline_hvg/n_low_baseline:.1f}%)")
    print(f"  Standard DE:     {standard_de_hvg}/{n_standard_de} ({100*standard_de_hvg/n_standard_de:.1f}%)")
    print(f"  Non-DE genes:    {non_de_hvg}/{n_non_de} ({100*non_de_hvg/n_non_de:.1f}%)")

    # Compute variance per gene group
    X = adata_temp.X
    var_all = np.var(X, axis=0)

    print(f"\nVariance (log-normalized):")
    print(f"  Low-baseline DE: {var_all[low_baseline_idx].mean():.4f}")
    print(f"  Standard DE:     {var_all[standard_de_idx].mean():.4f}")
    print(f"  Non-DE genes:    {var_all[non_de_idx].mean():.4f}")

    # Variance in control condition only (critical for HVG selection bias)
    control_mask = adata.obs["condition"] == "control"
    var_control = np.var(X[control_mask], axis=0)

    print(f"\nVariance in CONTROL condition only:")
    print(f"  Low-baseline DE: {var_control[low_baseline_idx].mean():.6f}  <-- Very low!")
    print(f"  Standard DE:     {var_control[standard_de_idx].mean():.4f}")
    print(f"  Non-DE genes:    {var_control[non_de_idx].mean():.4f}")

    return {
        "hvg_mask": hvg_mask,
        "low_baseline_hvg_rate": low_baseline_hvg / n_low_baseline,
        "standard_de_hvg_rate": standard_de_hvg / n_standard_de,
        "low_baseline_var_control": var_control[low_baseline_idx].mean(),
        "standard_de_var_control": var_control[standard_de_idx].mean(),
    }


def analyze_pca_representation(adata):
    """Analyze how much DE gene information is captured in PCA space."""
    print("\n" + "=" * 70)
    print("2. PCA Representation Analysis")
    print("=" * 70)

    low_baseline_idx = adata.var["is_low_baseline_de"].values
    standard_de_idx = adata.var["is_de_gene"].values & ~low_baseline_idx

    # Preprocess
    adata_temp = adata.copy()
    sc.pp.normalize_total(adata_temp, target_sum=1e4)
    sc.pp.log1p(adata_temp)
    sc.pp.highly_variable_genes(adata_temp, n_top_genes=500)
    sc.pp.pca(adata_temp, n_comps=50, mask_var="highly_variable")

    X_pca = adata_temp.obsm["X_pca"]
    loadings = adata_temp.varm["PCs"]  # genes x PCs

    # Compute variance explained by each gene type
    # Sum of squared loadings for top 10 PCs
    top_pcs = 10
    loading_sq = np.sum(loadings[:, :top_pcs] ** 2, axis=1)

    print(f"\nMean squared loading (contribution to top {top_pcs} PCs):")
    print(f"  Low-baseline DE: {loading_sq[low_baseline_idx].mean():.6f}")
    print(f"  Standard DE:     {loading_sq[standard_de_idx].mean():.6f}")
    print(f"  Non-DE genes:    {loading_sq[~adata.var['is_de_gene'].values].mean():.6f}")

    # Check if conditions are separable in PCA space
    # Using silhouette score or simple class separation
    conditions = adata.obs["condition"].values
    control_mask = conditions == "control"
    treated_mask = conditions == "treated"

    # Mean separation in PC space
    mean_control = X_pca[control_mask].mean(axis=0)
    mean_treated = X_pca[treated_mask].mean(axis=0)
    separation = np.linalg.norm(mean_treated - mean_control)

    print(f"\nCondition separation in PCA space:")
    print(f"  Mean distance (L2): {separation:.4f}")

    # Variance explained
    variance_ratio = adata_temp.uns["pca"]["variance_ratio"]
    print(f"  Variance explained by top 10 PCs: {variance_ratio[:10].sum()*100:.1f}%")

    return {
        "X_pca": X_pca,
        "loadings": loadings,
        "separation": separation,
        "low_baseline_loading": loading_sq[low_baseline_idx].mean(),
        "standard_de_loading": loading_sq[standard_de_idx].mean(),
    }


def analyze_hvg_per_condition(adata):
    """Analyze HVG selection when done per-condition (realistic scenario).

    This demonstrates the core problem: when HVG selection is done on
    control samples only (as might happen in reference-based workflows),
    low-baseline DE genes are completely missed.
    """
    print("\n" + "=" * 70)
    print("2.5. HVG Selection Per-Condition Analysis (Key Issue)")
    print("=" * 70)

    low_baseline_idx = adata.var["is_low_baseline_de"].values
    standard_de_idx = adata.var["is_de_gene"].values & ~low_baseline_idx

    n_low_baseline = low_baseline_idx.sum()
    n_standard_de = standard_de_idx.sum()

    # Split data by condition
    adata_control = adata[adata.obs["condition"] == "control"].copy()
    adata_treated = adata[adata.obs["condition"] == "treated"].copy()

    # Normalize each condition separately
    sc.pp.normalize_total(adata_control, target_sum=1e4)
    sc.pp.log1p(adata_control)
    sc.pp.normalize_total(adata_treated, target_sum=1e4)
    sc.pp.log1p(adata_treated)

    # Compute HVGs on control only
    sc.pp.highly_variable_genes(adata_control, n_top_genes=500)
    hvg_control = adata_control.var["highly_variable"].values

    # Compute HVGs on treated only
    sc.pp.highly_variable_genes(adata_treated, n_top_genes=500)
    hvg_treated = adata_treated.var["highly_variable"].values

    print("\nHVG selection on CONTROL condition only:")
    low_in_hvg_ctrl = (hvg_control & low_baseline_idx).sum()
    std_in_hvg_ctrl = (hvg_control & standard_de_idx).sum()
    print(f"  Low-baseline DE: {low_in_hvg_ctrl}/{n_low_baseline} ({100*low_in_hvg_ctrl/n_low_baseline:.1f}%)")
    print(f"  Standard DE:     {std_in_hvg_ctrl}/{n_standard_de} ({100*std_in_hvg_ctrl/n_standard_de:.1f}%)")

    print("\nHVG selection on TREATED condition only:")
    low_in_hvg_treat = (hvg_treated & low_baseline_idx).sum()
    std_in_hvg_treat = (hvg_treated & standard_de_idx).sum()
    print(f"  Low-baseline DE: {low_in_hvg_treat}/{n_low_baseline} ({100*low_in_hvg_treat/n_low_baseline:.1f}%)")
    print(f"  Standard DE:     {std_in_hvg_treat}/{n_standard_de} ({100*std_in_hvg_treat/n_standard_de:.1f}%)")

    # Key insight: genes that are HVG in control but not in treated (or vice versa)
    control_only_hvg = hvg_control & ~hvg_treated
    treated_only_hvg = hvg_treated & ~hvg_control

    print(f"\n==> CRITICAL: If a reference workflow uses CONTROL HVGs,")
    print(f"    {n_low_baseline - low_in_hvg_ctrl} of {n_low_baseline} low-baseline DE genes will be MISSED!")
    print(f"    This is {100*(1 - low_in_hvg_ctrl/n_low_baseline):.1f}% of biologically important genes.")

    return {
        "hvg_control": hvg_control,
        "hvg_treated": hvg_treated,
        "low_in_hvg_control": low_in_hvg_ctrl / n_low_baseline,
        "std_in_hvg_control": std_in_hvg_ctrl / n_standard_de,
    }


def train_and_analyze_distiller(adata):
    """Train scDistill with Harmony teacher and analyze DE detection."""
    print("\n" + "=" * 70)
    print("3. scDistill Training with Harmony Teacher")
    print("=" * 70)

    low_baseline_idx = adata.var["is_low_baseline_de"].values
    standard_de_idx = adata.var["is_de_gene"].values & ~low_baseline_idx
    de_gene_idx = adata.var["is_de_gene"].values

    # Preprocess
    adata_proc = adata.copy()
    sc.pp.normalize_total(adata_proc, target_sum=1e4)
    sc.pp.log1p(adata_proc)

    # Create teacher with covariate protection
    teacher = HarmonyTeacher(covariate_key="condition")

    # Train model
    print("\nTraining Distiller with Harmony teacher...")
    model = Distiller(
        adata_proc,
        batch_key="batch",
        teacher=teacher,
        n_hidden=128,
        n_layers_encoder=2,
        n_layers_decoder=1,
    )
    model.train(max_epochs=200, verbose=True)

    # Get representations
    Z_student = model.get_latent_representation()
    X_corrected = model.get_normalized_expression()

    print(f"\nStudent embedding shape: {Z_student.shape}")
    print(f"Corrected expression shape: {X_corrected.shape}")

    return model, Z_student, X_corrected


def analyze_de_detection(model, adata):
    """Analyze differential expression detection for low-baseline vs standard DE genes."""
    print("\n" + "=" * 70)
    print("4. Differential Expression Detection Analysis")
    print("=" * 70)

    low_baseline_idx = adata.var["is_low_baseline_de"].values
    standard_de_idx = adata.var["is_de_gene"].values & ~low_baseline_idx
    de_gene_idx = adata.var["is_de_gene"].values

    n_low_baseline = low_baseline_idx.sum()
    n_standard_de = standard_de_idx.sum()

    # Run DE analysis
    print("\nRunning model.differential_expression()...")
    de_results = model.differential_expression(
        adata=None,  # Use model's internal adata
        groupby="condition",
        group1="control",
        group2="treated",
        sample_key="sample",
        how="pseudobulk",
        min_cells_per_sample=5,
        lfc_threshold=0.0,  # Get all genes first
        fdr_threshold=1.0,
    )

    # Build gene to result mapping
    gene_names = model.adata.var_names.tolist()
    gene_to_idx = {name: idx for idx, name in enumerate(gene_names)}
    gene_to_lfc = dict(zip(de_results["gene"], de_results["lfc"]))
    gene_to_pval = dict(zip(de_results["gene"], de_results["pval"]))
    gene_to_fdr = dict(zip(de_results["gene"], de_results["fdr"]))

    # Get LFC and pvalues for all genes
    pred_lfc = np.array([abs(gene_to_lfc.get(g, 0.0)) for g in gene_names])
    pred_pval = np.array([gene_to_pval.get(g, 1.0) for g in gene_names])
    pred_fdr = np.array([gene_to_fdr.get(g, 1.0) for g in gene_names])

    # True labels
    y_true = de_gene_idx.astype(int)
    y_true_low = low_baseline_idx.astype(int)
    y_true_std = standard_de_idx.astype(int)

    # Compute ROC-AUC
    fpr_all, tpr_all, _ = roc_curve(y_true, pred_lfc)
    auc_all = auc(fpr_all, tpr_all)

    fpr_low, tpr_low, _ = roc_curve(y_true_low, pred_lfc)
    auc_low = auc(fpr_low, tpr_low)

    fpr_std, tpr_std, _ = roc_curve(y_true_std, pred_lfc)
    auc_std = auc(fpr_std, tpr_std)

    print(f"\nROC-AUC for DE Detection (using |LFC| as score):")
    print(f"  All DE genes:        {auc_all:.3f}")
    print(f"  Low-baseline DE:     {auc_low:.3f}  <-- Lower!")
    print(f"  Standard DE:         {auc_std:.3f}")

    # Apply threshold and compute F1
    lfc_threshold = 0.25
    fdr_threshold = 0.05

    detected_all = (pred_lfc > lfc_threshold) & (pred_fdr < fdr_threshold)
    detected_low = detected_all & low_baseline_idx
    detected_std = detected_all & standard_de_idx

    # Detection rates
    low_detection_rate = detected_low.sum() / n_low_baseline
    std_detection_rate = detected_std.sum() / n_standard_de

    print(f"\nDetection Rates (LFC>{lfc_threshold}, FDR<{fdr_threshold}):")
    print(f"  Low-baseline DE: {detected_low.sum()}/{n_low_baseline} ({100*low_detection_rate:.1f}%)")
    print(f"  Standard DE:     {detected_std.sum()}/{n_standard_de} ({100*std_detection_rate:.1f}%)")

    # Mean LFC for each group
    low_lfc = np.array([abs(gene_to_lfc.get(g, 0)) for i, g in enumerate(gene_names) if low_baseline_idx[i]])
    std_lfc = np.array([abs(gene_to_lfc.get(g, 0)) for i, g in enumerate(gene_names) if standard_de_idx[i]])

    print(f"\nMean |LFC| from model (should reflect true fold change):")
    print(f"  Low-baseline DE: {low_lfc.mean():.3f} (true ~6.6)")
    print(f"  Standard DE:     {std_lfc.mean():.3f} (true ~0.5-1.0)")

    return {
        "de_results": de_results,
        "auc_all": auc_all,
        "auc_low_baseline": auc_low,
        "auc_standard": auc_std,
        "detection_rate_low": low_detection_rate,
        "detection_rate_std": std_detection_rate,
        "pred_lfc": pred_lfc,
        "pred_fdr": pred_fdr,
        "roc_curves": {
            "all": (fpr_all, tpr_all),
            "low": (fpr_low, tpr_low),
            "std": (fpr_std, tpr_std),
        },
    }


def create_visualizations(adata, pca_results, de_results):
    """Create visualization figures."""
    print("\n" + "=" * 70)
    print("5. Creating Visualizations")
    print("=" * 70)

    low_baseline_idx = adata.var["is_low_baseline_de"].values
    standard_de_idx = adata.var["is_de_gene"].values & ~low_baseline_idx

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # 1. PCA loadings comparison
    ax = axes[0, 0]
    loadings = pca_results["loadings"]
    loading_sq = np.sum(loadings[:, :10] ** 2, axis=1)

    data_loading = pd.DataFrame({
        "Gene Type": (
            ["Low-baseline DE"] * low_baseline_idx.sum() +
            ["Standard DE"] * standard_de_idx.sum() +
            ["Non-DE"] * (~adata.var["is_de_gene"].values).sum()
        ),
        "Loading^2": np.concatenate([
            loading_sq[low_baseline_idx],
            loading_sq[standard_de_idx],
            loading_sq[~adata.var["is_de_gene"].values],
        ]),
    })
    sns.boxplot(data=data_loading, x="Gene Type", y="Loading^2", ax=ax, palette="Set2")
    ax.set_title("PCA Loading Contribution (Top 10 PCs)")
    ax.set_ylabel("Sum of Squared Loadings")

    # 2. ROC curves
    ax = axes[0, 1]
    fpr_all, tpr_all = de_results["roc_curves"]["all"]
    fpr_low, tpr_low = de_results["roc_curves"]["low"]
    fpr_std, tpr_std = de_results["roc_curves"]["std"]

    ax.plot(fpr_all, tpr_all, label=f"All DE (AUC={de_results['auc_all']:.2f})", linewidth=2)
    ax.plot(fpr_low, tpr_low, label=f"Low-baseline (AUC={de_results['auc_low_baseline']:.2f})", linewidth=2)
    ax.plot(fpr_std, tpr_std, label=f"Standard (AUC={de_results['auc_standard']:.2f})", linewidth=2)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves for DE Detection")
    ax.legend(loc="lower right")

    # 3. LFC distribution
    ax = axes[1, 0]
    pred_lfc = de_results["pred_lfc"]

    data_lfc = pd.DataFrame({
        "Gene Type": (
            ["Low-baseline DE"] * low_baseline_idx.sum() +
            ["Standard DE"] * standard_de_idx.sum() +
            ["Non-DE"] * (~adata.var["is_de_gene"].values).sum()
        ),
        "|LFC|": np.concatenate([
            pred_lfc[low_baseline_idx],
            pred_lfc[standard_de_idx],
            pred_lfc[~adata.var["is_de_gene"].values],
        ]),
    })
    sns.boxplot(data=data_lfc, x="Gene Type", y="|LFC|", ax=ax, palette="Set2")
    ax.set_title("Detected |LFC| by Gene Type")
    ax.axhline(y=0.25, color="r", linestyle="--", label="LFC threshold")

    # 4. Detection rates summary
    ax = axes[1, 1]
    detection_data = {
        "Low-baseline DE": de_results["detection_rate_low"] * 100,
        "Standard DE": de_results["detection_rate_std"] * 100,
    }
    bars = ax.bar(detection_data.keys(), detection_data.values(), color=["#ff7f0e", "#2ca02c"])
    ax.set_ylabel("Detection Rate (%)")
    ax.set_title("DE Gene Detection Rates\n(LFC>0.25, FDR<0.05)")
    ax.set_ylim(0, 100)
    for bar, val in zip(bars, detection_data.values()):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2,
                f"{val:.1f}%", ha="center", fontsize=12)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "hvg_limitation_analysis.pdf", dpi=150)
    plt.savefig(RESULTS_DIR / "hvg_limitation_analysis.png", dpi=150)
    print(f"  Saved: {RESULTS_DIR / 'hvg_limitation_analysis.pdf'}")
    plt.close()


def summarize_results(hvg_results, pca_results, de_results, hvg_per_cond):
    """Print summary and save to file."""
    print("\n" + "=" * 70)
    print("SUMMARY: HVG/PCA Limitation in scDistill")
    print("=" * 70)

    summary = f"""
HVG/PCA Limitation Analysis Summary
===================================

Problem Statement:
- Low-baseline DE genes: Near-zero expression in control, high in treated
- These genes have huge biological significance (log2FC ~6.6, ~100x change)
- But they have very low variance in control condition

Key Findings:

1. HVG Selection Bias (Whole Dataset):
   - Low-baseline DE genes in HVGs: {hvg_results['low_baseline_hvg_rate']*100:.1f}%
   - Standard DE genes in HVGs: {hvg_results['standard_de_hvg_rate']*100:.1f}%
   - Variance in control condition:
     * Low-baseline DE: {hvg_results['low_baseline_var_control']:.6f}
     * Standard DE: {hvg_results['standard_de_var_control']:.4f}

2. HVG Selection Per-Condition (CRITICAL):
   - Low-baseline DE in CONTROL HVGs: {hvg_per_cond['low_in_hvg_control']*100:.1f}%
   - Standard DE in CONTROL HVGs: {hvg_per_cond['std_in_hvg_control']*100:.1f}%
   ==> {100*(1-hvg_per_cond['low_in_hvg_control']):.1f}% of low-baseline DE genes missed!

3. PCA Representation:
   - Low-baseline DE contribution to PCA: {pca_results['low_baseline_loading']:.6f}
   - Standard DE contribution to PCA: {pca_results['standard_de_loading']:.6f}

4. DE Detection Performance (Current scDistill):
   - ROC-AUC for low-baseline DE: {de_results['auc_low_baseline']:.3f}
   - ROC-AUC for standard DE: {de_results['auc_standard']:.3f}
   - Detection rate for low-baseline DE: {de_results['detection_rate_low']*100:.1f}%
   - Detection rate for standard DE: {de_results['detection_rate_std']*100:.1f}%

Conclusion:
When HVG selection is performed on the CONTROL condition alone (as in many
reference-based workflows), low-baseline DE genes are severely underrepresented:
- Only {hvg_per_cond['low_in_hvg_control']*100:.1f}% of low-baseline DE genes selected as HVGs
- This is because they have near-zero variance in control (all cells ~0 expression)

The current scDistill implementation uses HVGs from the combined dataset,
which mitigates this issue. However, in real-world scenarios where:
1. Reference data is from healthy/control samples only
2. HVG selection is done before batch correction
3. New samples (e.g., disease) are projected onto existing PCA space

...these biologically critical genes will be completely missed.

Recommendation:
Consider gene selection strategies that account for condition-specific
expression patterns, not just overall variance.
"""
    print(summary)

    with open(RESULTS_DIR / "summary.txt", "w") as f:
        f.write(summary)
    print(f"\nSaved: {RESULTS_DIR / 'summary.txt'}")


def main():
    print("=" * 70)
    print("HVG/PCA Limitation Test for scDistill")
    print("Using Scenario 7: Low-baseline DE genes")
    print("=" * 70)

    # Check data exists
    if not DATA_PATH.exists():
        print(f"ERROR: Data not found at {DATA_PATH}")
        print("Please run: Rscript simulation/generate_data.R scenario7")
        sys.exit(1)

    # Load data
    print(f"\nLoading data from: {DATA_PATH}")
    adata = sc.read_h5ad(DATA_PATH)
    print(f"Loaded: {adata.n_obs} cells × {adata.n_vars} genes")
    print(f"DE genes: {adata.var['is_de_gene'].sum()}")
    print(f"  - Low-baseline DE: {adata.var['is_low_baseline_de'].sum()}")
    print(f"  - Standard DE: {(adata.var['is_de_gene'] & ~adata.var['is_low_baseline_de']).sum()}")

    # Run analyses
    hvg_results = analyze_hvg_selection(adata)
    pca_results = analyze_pca_representation(adata)
    hvg_per_cond = analyze_hvg_per_condition(adata)
    model, Z_student, X_corrected = train_and_analyze_distiller(adata)
    de_results = analyze_de_detection(model, adata)

    # Create visualizations
    create_visualizations(adata, pca_results, de_results)

    # Summary
    summarize_results(hvg_results, pca_results, de_results, hvg_per_cond)

    # Save results as CSV
    results_df = pd.DataFrame({
        "Metric": [
            "HVG Rate (All) - Low-baseline DE",
            "HVG Rate (All) - Standard DE",
            "HVG Rate (Control Only) - Low-baseline DE",
            "HVG Rate (Control Only) - Standard DE",
            "Variance Control - Low-baseline DE",
            "Variance Control - Standard DE",
            "PCA Loading - Low-baseline DE",
            "PCA Loading - Standard DE",
            "ROC-AUC - Low-baseline DE",
            "ROC-AUC - Standard DE",
            "Detection Rate - Low-baseline DE",
            "Detection Rate - Standard DE",
        ],
        "Value": [
            hvg_results["low_baseline_hvg_rate"],
            hvg_results["standard_de_hvg_rate"],
            hvg_per_cond["low_in_hvg_control"],
            hvg_per_cond["std_in_hvg_control"],
            hvg_results["low_baseline_var_control"],
            hvg_results["standard_de_var_control"],
            pca_results["low_baseline_loading"],
            pca_results["standard_de_loading"],
            de_results["auc_low_baseline"],
            de_results["auc_standard"],
            de_results["detection_rate_low"],
            de_results["detection_rate_std"],
        ],
    })
    results_df.to_csv(RESULTS_DIR / "metrics.csv", index=False)
    print(f"\nSaved: {RESULTS_DIR / 'metrics.csv'}")

    print("\n" + "=" * 70)
    print("Test Complete!")
    print(f"Results saved to: {RESULTS_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
