"""Test: Expression Reconstruction and DE Detection Preservation

Verify that the dropout placement fix preserves:
1. Reconstructed expression correlation with original
2. Differential expression detection ability

Uses the EXACT SAME API as benchmarks/1_performance:
- scDistill class with setup_anndata + train
- model.differential_expression() for DE detection
"""

import sys
import numpy as np
from pathlib import Path
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

import scanpy as sc
from scdistill import scDistill

# Paths
DATA_DIR = Path(__file__).parent.parent.parent / "simulation" / "results" / "scenario1"


def load_data():
    """Load simulation data."""
    print("Loading data...")
    adata = sc.read_h5ad(DATA_DIR / "data.h5ad")

    # Apply SAME normalization as benchmark (normalize_total + log1p)
    X = adata.X
    if hasattr(X, 'toarray'):
        X = X.toarray()

    if X.max() > 100:
        print(f"  Data appears to be raw counts (max={X.max():.0f})")
        print("  Applying normalize_total + log1p (SAME AS BENCHMARK)...")
        adata.X = X  # Ensure dense
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        print(f"  After normalization: max={adata.X.max():.2f}, mean={adata.X.mean():.2f}")

    # Get ground truth DE genes
    de_genes = None
    for col in ['is_de', 'de_gene', 'is_de_gene']:
        if col in adata.var.columns:
            de_genes = adata.var[col].values.astype(bool)
            break

    # Get ground truth LFC
    gt_lfc = None
    for col in ['true_lfc', 'lfc', 'de_log2fc']:
        if col in adata.var.columns:
            gt_lfc = adata.var[col].values
            break

    return adata, de_genes, gt_lfc


def train_model(adata, max_epochs=200):
    """Train scDistill model (same config as benchmark)."""
    print("\nSetting up scDistill...")

    scDistill.setup_anndata(
        adata,
        batch_key="batch",
        covariate_key=None,
    )

    model = scDistill(
        adata,
        n_hidden=128,
        n_layers_encoder=2,
        n_layers_decoder=2,
    )

    print("Training model...")
    model.train(
        max_epochs=max_epochs,
        lr=1e-3,
        early_stopping=True,
        patience=10,
        verbose=True,
    )

    return model


def evaluate_de_detection(model, adata, gt_de, gt_lfc):
    """Evaluate DE detection using model.differential_expression()."""

    print("\n" + "=" * 70)
    print("DE DETECTION EVALUATION (using model.differential_expression)")
    print("=" * 70)

    results = {}

    # Get conditions
    conditions = adata.obs["condition"].unique()
    if len(conditions) != 2:
        raise ValueError(f"Expected 2 conditions, got {len(conditions)}")

    # Perform DE analysis using model's method (SAME AS BENCHMARK)
    print(f"\nRunning model.differential_expression()...")
    de_results = model.differential_expression(
        adata=adata,
        groupby="condition",
        group1=str(conditions[0]),
        group2=str(conditions[1]),
        sample_key="sample",
        how="pseudobulk",
        min_cells_per_sample=5,
        lfc_threshold=0.25,  # Match benchmark config
        fdr_threshold=0.05,
        method="wilcox",
    )

    # Map results back to gene order
    gene_to_is_de = dict(zip(de_results["gene"], de_results["is_de"]))
    gene_to_lfc = dict(zip(de_results["gene"], de_results["lfc"]))
    gene_to_direction = dict(zip(de_results["gene"], de_results["direction"]))

    predicted_de = np.array([gene_to_is_de.get(g, False) for g in adata.var_names])
    predicted_lfc = np.array([gene_to_lfc.get(g, 0.0) for g in adata.var_names])
    predicted_direction = np.array([gene_to_direction.get(g, "none") for g in adata.var_names])

    # Compute metrics (SAME AS BENCHMARK)
    precision = precision_score(gt_de, predicted_de, zero_division=0)
    recall = recall_score(gt_de, predicted_de, zero_division=0)
    f1 = f1_score(gt_de, predicted_de, zero_division=0)
    accuracy = accuracy_score(gt_de, predicted_de)

    n_true_de = int(gt_de.sum())
    n_predicted_de = int(predicted_de.sum())
    n_true_positive = int((gt_de & predicted_de).sum())

    # Direction agreement (same as benchmark)
    gt_direction = np.where(gt_lfc > 0, "up", "down")
    tp_mask = gt_de & predicted_de
    if tp_mask.sum() > 0:
        direction_match = predicted_direction[tp_mask] == gt_direction[tp_mask]
        direction_agreement = float(direction_match.mean())
    else:
        direction_agreement = np.nan

    # Sign agreement
    if tp_mask.sum() > 0:
        sign_match = np.sign(predicted_lfc[tp_mask]) == np.sign(gt_lfc[tp_mask])
        sign_agreement = float(sign_match.mean())
    else:
        sign_agreement = np.nan

    # LFC correlation
    lfc_corr = np.corrcoef(gt_lfc, predicted_lfc)[0, 1]

    print(f"\n  Precision: {precision:.4f}")
    print(f"  Recall: {recall:.4f}")
    print(f"  F1: {f1:.4f}")
    print(f"  Accuracy: {accuracy:.4f}")
    print(f"  True DE genes: {n_true_de}")
    print(f"  Predicted DE genes: {n_predicted_de}")
    print(f"  True Positives: {n_true_positive}")
    print(f"  Direction Agreement: {direction_agreement:.4f}" if not np.isnan(direction_agreement) else "  Direction Agreement: N/A")
    print(f"  Sign Agreement: {sign_agreement:.4f}" if not np.isnan(sign_agreement) else "  Sign Agreement: N/A")
    print(f"  LFC Correlation: {lfc_corr:.4f}")

    results = {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "n_true_de": n_true_de,
        "n_predicted_de": n_predicted_de,
        "n_true_positive": n_true_positive,
        "direction_agreement": direction_agreement,
        "sign_agreement": sign_agreement,
        "lfc_corr": lfc_corr,
    }

    return results


def evaluate_expression_correlation(model, adata):
    """Evaluate expression reconstruction quality."""

    print("\n" + "=" * 70)
    print("EXPRESSION RECONSTRUCTION EVALUATION")
    print("=" * 70)

    # Get original and reconstructed expression
    X_orig = adata.X
    if hasattr(X_orig, 'toarray'):
        X_orig = X_orig.toarray()

    X_recon = model.get_normalized_expression()

    results = {}

    # Gene-wise correlation
    gene_corrs = []
    for g in range(X_orig.shape[1]):
        if X_orig[:, g].std() > 1e-6 and X_recon[:, g].std() > 1e-6:
            c = np.corrcoef(X_orig[:, g], X_recon[:, g])[0, 1]
            gene_corrs.append(c)
    gene_corrs = np.array(gene_corrs)

    print(f"\n  Gene-wise correlation mean: {np.mean(gene_corrs):.4f}")
    print(f"  Gene-wise correlation median: {np.median(gene_corrs):.4f}")
    print(f"  Genes with corr > 0.8: {(gene_corrs > 0.8).sum()}/{len(gene_corrs)}")

    # Variance preservation
    var_orig = X_orig.var(axis=0)
    var_recon = X_recon.var(axis=0)
    var_ratio = var_recon.sum() / var_orig.sum()

    print(f"  Variance ratio: {var_ratio:.2%}")

    results['expr_corr_mean'] = np.mean(gene_corrs)
    results['expr_corr_median'] = np.median(gene_corrs)
    results['variance_ratio'] = var_ratio

    return results


def main():
    # Load data
    adata, gt_de, gt_lfc = load_data()

    print(f"Data shape: {adata.shape}")
    print(f"Batches: {adata.obs['batch'].nunique()}")
    print(f"Conditions: {list(adata.obs['condition'].unique())}")
    print(f"Samples: {adata.obs['sample'].nunique()}")
    if gt_de is not None:
        print(f"Ground truth DE genes: {gt_de.sum()}")

    # Train model
    model = train_model(adata, max_epochs=200)

    # Evaluate expression reconstruction
    expr_results = evaluate_expression_correlation(model, adata)

    # Evaluate DE detection (USING model.differential_expression())
    de_results = evaluate_de_detection(model, adata, gt_de, gt_lfc)

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    print(f"\n{'Metric':<35} {'Value':<15} {'Status'}")
    print("-" * 60)

    # Expression correlation
    val = expr_results['expr_corr_mean']
    status = "✓ GOOD" if val >= 0.8 else ("○ OK" if val >= 0.6 else "✗ LOW")
    print(f"{'Gene-wise expression correlation':<35} {val:.4f}          {status}")

    # Variance ratio
    val = expr_results['variance_ratio']
    status = "✓ GOOD" if val >= 0.5 else ("○ OK" if val >= 0.3 else "✗ LOW")
    print(f"{'Variance preservation':<35} {val:.2%}         {status}")

    # DE Precision
    val = de_results['precision']
    status = "✓ GOOD" if val >= 0.7 else ("○ OK" if val >= 0.5 else "✗ LOW")
    print(f"{'DE Precision':<35} {val:.4f}          {status}")

    # DE Recall
    val = de_results['recall']
    status = "✓ GOOD" if val >= 0.7 else ("○ OK" if val >= 0.5 else "✗ LOW")
    print(f"{'DE Recall':<35} {val:.4f}          {status}")

    # DE F1
    val = de_results['f1']
    status = "✓ GOOD" if val >= 0.6 else ("○ OK" if val >= 0.4 else "✗ LOW")
    print(f"{'DE F1':<35} {val:.4f}          {status}")

    # LFC correlation
    val = de_results['lfc_corr']
    status = "✓ GOOD" if val >= 0.8 else ("○ OK" if val >= 0.6 else "✗ LOW")
    print(f"{'LFC correlation':<35} {val:.4f}          {status}")

    # Direction agreement
    val = de_results['direction_agreement']
    if not np.isnan(val):
        status = "✓ GOOD" if val >= 0.9 else ("○ OK" if val >= 0.8 else "✗ LOW")
        print(f"{'Direction agreement':<35} {val:.4f}          {status}")


if __name__ == "__main__":
    main()
