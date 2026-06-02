"""
Test scVI/scANVI DE with weights="importance" for proper FDR calibration.

Uses existing trained models. Does NOT overwrite current benchmark results.
Compares DE detection accuracy and S/N ratio with current (weights="uniform") results.
"""

import pandas as pd
import numpy as np
import scanpy as sc
import scvi
import warnings
from pathlib import Path
from sklearn.metrics import precision_score, recall_score, f1_score

warnings.filterwarnings("ignore")

RESULTS_DIR = Path("benchmarks/1_Method_Comparison/results")
OUTPUT_DIR = Path("benchmarks/5_Method_Digging/data")
SCENARIOS = list(range(1, 7))


def load_model_and_run_de(scenario, method, weights="importance"):
    """Load trained model and run DE with specified weights."""
    scenario_dir = RESULTS_DIR / f"scenario{scenario}"
    model_dir = scenario_dir / method / "model"

    # Load adata
    adata = sc.read_h5ad(f"simulation/results/scenario{scenario}/data.h5ad")

    if method == "scvi":
        scvi.model.SCVI.setup_anndata(adata, batch_key="batch")
        model = scvi.model.SCVI.load(str(model_dir / "scvi_model"), adata=adata)
    elif method == "scanvi":
        scvi.model.SCANVI.setup_anndata(
            adata, batch_key="batch", labels_key="celltype",
            unlabeled_category="Unknown"
        )
        model = scvi.model.SCANVI.load(str(model_dir / "scanvi_model"), adata=adata)

    # Run DE with weights="importance" (FDR-calibrated)
    de_df = model.differential_expression(
        adata,
        groupby="condition",
        group1=sorted(adata.obs["condition"].unique())[0],
        group2=sorted(adata.obs["condition"].unique())[1],
        mode="change",
        fdr_target=0.05,
        weights=weights,
        silent=True,
    )

    # Extract results
    is_de_col = "is_de_fdr_0.05"
    if is_de_col not in de_df.columns:
        is_de_cols = [c for c in de_df.columns if "is_de" in c]
        is_de_col = is_de_cols[0] if is_de_cols else None

    result = pd.DataFrame({
        "gene": de_df.index.values,
        "lfc_mean": de_df["lfc_mean"].values if "lfc_mean" in de_df.columns else np.zeros(len(de_df)),
        "proba_de": de_df["proba_de"].values if "proba_de" in de_df.columns else np.full(len(de_df), 0.5),
        "is_de": de_df[is_de_col].values if is_de_col else np.zeros(len(de_df), dtype=bool),
    })

    return result, adata


def evaluate_de(de_df, adata):
    """Evaluate DE detection against ground truth."""
    gt_de = set(adata.var_names[adata.var["is_de_gene"].values.astype(bool)])

    de_df["true_de"] = de_df["gene"].isin(gt_de)

    pred = de_df["is_de"].values.astype(bool)
    true = de_df["true_de"].values.astype(bool)

    prec = precision_score(true, pred, zero_division=0)
    rec = recall_score(true, pred, zero_division=0)
    f1 = f1_score(true, pred, zero_division=0)

    # proba_de threshold for is_de=True
    if pred.sum() > 0:
        min_proba = de_df.loc[pred, "proba_de"].min()
    else:
        min_proba = float("nan")

    return {
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "n_called": int(pred.sum()),
        "n_tp": int((pred & true).sum()),
        "n_fp": int((pred & ~true).sum()),
        "min_proba_de": min_proba,
    }


def compute_snr(de_df):
    """Compute S/N ratio for proba_de (confidence metric)."""
    signal = de_df.loc[de_df["true_de"], "proba_de"]
    noise = de_df.loc[~de_df["true_de"], "proba_de"]

    signal_mean = signal.mean()
    noise_mean = noise.mean()

    pooled_std = np.sqrt(
        (signal.var() * len(signal) + noise.var() * len(noise))
        / (len(signal) + len(noise))
    )

    snr = (signal_mean - noise_mean) / pooled_std if pooled_std > 0 else 0

    return {
        "signal_mean": signal_mean,
        "noise_mean": noise_mean,
        "pooled_std": pooled_std,
        "snr": snr,
    }


# ==============================================================================
# Main
# ==============================================================================

print("=" * 70)
print("weights='importance' vs weights='uniform' 比較実験")
print("=" * 70)

all_results = []

for method in ["scvi", "scanvi"]:
    print(f"\n{'=' * 70}")
    print(f"Method: {method.upper()}")
    print(f"{'=' * 70}")

    for scenario in SCENARIOS:
        print(f"\n  Scenario {scenario}...")

        # Run with importance weights
        try:
            de_importance, adata = load_model_and_run_de(scenario, method, weights="importance")
        except Exception as e:
            print(f"    ERROR (importance): {e}")
            continue

        # Run with uniform weights (for comparison)
        try:
            de_uniform, _ = load_model_and_run_de(scenario, method, weights="uniform")
        except Exception as e:
            print(f"    ERROR (uniform): {e}")
            continue

        # Add ground truth
        gt_de = set(adata.var_names[adata.var["is_de_gene"].values.astype(bool)])
        de_importance["true_de"] = de_importance["gene"].isin(gt_de)
        de_uniform["true_de"] = de_uniform["gene"].isin(gt_de)

        # Evaluate
        eval_imp = evaluate_de(de_importance, adata)
        eval_uni = evaluate_de(de_uniform, adata)

        # S/N ratio
        snr_imp = compute_snr(de_importance)
        snr_uni = compute_snr(de_uniform)

        print(f"    [uniform]    F1={eval_uni['f1']:.3f} (TP={eval_uni['n_tp']}, FP={eval_uni['n_fp']}, "
              f"proba_de>={eval_uni['min_proba_de']:.4f})")
        print(f"    [importance] F1={eval_imp['f1']:.3f} (TP={eval_imp['n_tp']}, FP={eval_imp['n_fp']}, "
              f"proba_de>={eval_imp['min_proba_de']:.4f})")

        all_results.append({
            "method": method,
            "scenario": scenario,
            "weights": "uniform",
            **{f"de_{k}": v for k, v in eval_uni.items()},
            **{f"snr_{k}": v for k, v in snr_uni.items()},
        })
        all_results.append({
            "method": method,
            "scenario": scenario,
            "weights": "importance",
            **{f"de_{k}": v for k, v in eval_imp.items()},
            **{f"snr_{k}": v for k, v in snr_imp.items()},
        })

# ==============================================================================
# Summary
# ==============================================================================

df = pd.DataFrame(all_results)

print("\n" + "=" * 70)
print("サマリー: weights='uniform' vs 'importance'")
print("=" * 70)

summary = df.groupby(["method", "weights"]).agg(
    f1_mean=("de_f1", "mean"),
    f1_std=("de_f1", "std"),
    recall_mean=("de_recall", "mean"),
    precision_mean=("de_precision", "mean"),
    n_called_mean=("de_n_called", "mean"),
    n_tp_mean=("de_n_tp", "mean"),
    n_fp_mean=("de_n_fp", "mean"),
    snr_mean=("snr_snr", "mean"),
    signal_mean=("snr_signal_mean", "mean"),
    noise_mean=("snr_noise_mean", "mean"),
).reset_index()

print("\n" + summary.to_string(index=False))

# Save detailed results
output_path = OUTPUT_DIR / "importance_weights_comparison.csv"
df.to_csv(output_path, index=False)
print(f"\nSaved detailed results to: {output_path}")

# Per-scenario comparison table
print("\n" + "=" * 70)
print("シナリオ別 F1 比較")
print("=" * 70)

for method in ["scvi", "scanvi"]:
    print(f"\n{method.upper()}:")
    print(f"  {'Scenario':<12} {'uniform':>10} {'importance':>12} {'diff':>8}")
    print(f"  {'-'*45}")
    for sc in SCENARIOS:
        uni = df[(df["method"] == method) & (df["scenario"] == sc) & (df["weights"] == "uniform")]
        imp = df[(df["method"] == method) & (df["scenario"] == sc) & (df["weights"] == "importance")]
        if len(uni) > 0 and len(imp) > 0:
            f1_uni = uni["de_f1"].values[0]
            f1_imp = imp["de_f1"].values[0]
            diff = f1_imp - f1_uni
            marker = "▲" if diff > 0.01 else ("▼" if diff < -0.01 else "=")
            print(f"  S{sc:<11} {f1_uni:>10.3f} {f1_imp:>12.3f} {diff:>+8.3f} {marker}")

print("\nDone!")
