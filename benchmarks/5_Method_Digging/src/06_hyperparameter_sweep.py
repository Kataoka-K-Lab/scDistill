#!/usr/bin/env python
"""Hyperparameter sensitivity sweep for scDistill (Supplementary Figure 7).

Uses the same pipeline as the official benchmarks
(tests/exec_test/test_teachers_benchmark.py):
  - normalize_total(1e4) + log1p
  - HarmonyTeacher(covariate_key='condition')
  - Distiller (not scDistill wrapper)
  - ROC-AUC optimal LFC threshold (Youden's J) for DE F1

Sweeps over:
  - n_hidden: [64, 128, 256, 512]
  - n_layers (encoder + decoder): [1, 2, 3, 4]
  - dropout_rate: [0.0, 0.1, 0.2, 0.3]
  - PCA components / latent dim: [20, 30, 50, 100]

Usage:
    PYTHONUNBUFFERED=1 uv run python benchmarks/5_Method_Digging/src/06_hyperparameter_sweep.py
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.metrics import roc_curve

# Paths
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
SIM_DIR = BASE_DIR.parent.parent / "simulation" / "results" / "scenario1"

DATA_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    """Load and preprocess scenario1 data (same as benchmarks)."""
    adata = sc.read_h5ad(SIM_DIR / "data.h5ad")
    print(f"Loaded data: {adata.shape}")

    # Normalize + log1p (same as test_teachers_benchmark.py:170-172)
    if adata.X.max() > 20:
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        print(f"  Normalized + log1p: X range [{adata.X.min():.2f}, {adata.X.max():.2f}]")

    return adata


def compute_de_f1(model, adata, gt_de_genes):
    """Compute DE F1 using ROC-AUC optimal threshold (same as benchmarks).

    Follows test_teachers_benchmark.py:compute_de_f1 exactly.
    """
    condition_key = "condition"
    conditions = adata.obs[condition_key].unique()

    try:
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
            fpr, tpr, thresholds = roc_curve(gt_de_genes.astype(int), pred_lfc)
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
        detected = set(
            gene_to_idx[g]
            for g in de_results[de_results["is_de"]]["gene"]
            if g in gene_to_idx
        )
        ground_truth = set(np.where(gt_de_genes)[0])

        if len(ground_truth) == 0 or len(detected) == 0:
            return {"de_f1": 0.0, "de_precision": 0.0, "de_recall": 0.0,
                    "optimal_lfc": float(optimal_lfc)}

        overlap = detected & ground_truth
        precision = len(overlap) / len(detected)
        recall = len(overlap) / len(ground_truth)
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        return {"de_f1": float(f1), "de_precision": float(precision),
                "de_recall": float(recall), "optimal_lfc": float(optimal_lfc)}
    except Exception as e:
        print(f"  DE evaluation failed: {e}")
        import traceback
        traceback.print_exc()
        return {"de_f1": np.nan, "de_precision": np.nan, "de_recall": np.nan,
                "optimal_lfc": np.nan}


def compute_batch_metrics(model, adata):
    """Compute batch correction and bio conservation metrics."""
    try:
        from scdistill.evaluation import DistillBenchmarker

        Z_student = model.get_latent_representation()
        adata_eval = adata.copy()
        adata_eval.obsm["X_student"] = Z_student

        bm = DistillBenchmarker(
            adata_eval,
            batch_key="batch",
            label_key="celltype",
            embedding_obsm_keys=["X_student"],
        )
        bm.benchmark()
        results = bm.get_results()

        row = results.loc["X_student"] if "X_student" in results.index else results.iloc[0]

        return {
            "batch_correction": float(row.get("Batch correction", np.nan)),
            "bio_conservation": float(row.get("Bio conservation", np.nan)),
            "total": float(row.get("Total", np.nan)),
        }
    except Exception as e:
        print(f"  Batch metrics failed: {e}")
        return {"batch_correction": np.nan, "bio_conservation": np.nan, "total": np.nan}


def run_single_config(adata_orig, config, gt_de_genes):
    """Train and evaluate with a specific hyperparameter config."""
    from scdistill import Distiller
    from scdistill.teachers import HarmonyTeacher

    # Fresh copy
    adata = adata_orig.copy()

    # Remove pre-existing PCA
    if "X_pca" in adata.obsm:
        del adata.obsm["X_pca"]

    # PCA with specified n_components
    n_pca = config.get("n_pca", 50)
    n_comps = min(n_pca, min(adata.n_obs, adata.n_vars) - 1)
    sc.pp.pca(adata, n_comps=n_comps)

    # Use Distiller + HarmonyTeacher with covariate protection (same as benchmarks)
    teacher = HarmonyTeacher(covariate_key="condition")
    model = Distiller(
        adata,
        batch_key="batch",
        teacher=teacher,
        n_hidden=config["n_hidden"],
        n_layers_encoder=config["n_layers"],
        n_layers_decoder=config["n_layers"],
        dropout_rate=config["dropout_rate"],
    )

    t0 = time.time()
    model.train(max_epochs=200, verbose=False)
    train_time = time.time() - t0

    # Evaluate
    de_metrics = compute_de_f1(model, adata, gt_de_genes)
    batch_metrics = compute_batch_metrics(model, adata)

    return {
        **config,
        "training_time": train_time,
        **de_metrics,
        **batch_metrics,
    }


def main():
    print("=" * 60)
    print("Hyperparameter Sensitivity Sweep")
    print("  (Same pipeline as test_teachers_benchmark.py)")
    print("=" * 60)

    adata = load_data()

    gt_de_genes = adata.var["is_de_gene"].values.astype(bool)
    print(f"  Ground truth DE genes: {gt_de_genes.sum()}")

    # Default config
    defaults = {
        "n_hidden": 128,
        "n_layers": 2,
        "dropout_rate": 0.1,
        "n_pca": 50,
    }

    # Sweep: vary one parameter at a time
    sweep_configs = []

    for val in [64, 128, 256, 512]:
        sweep_configs.append({**defaults, "n_hidden": val,
                              "sweep_param": "n_hidden", "sweep_value": val})

    for val in [1, 2, 3, 4]:
        sweep_configs.append({**defaults, "n_layers": val,
                              "sweep_param": "n_layers", "sweep_value": val})

    for val in [0.0, 0.1, 0.2, 0.3]:
        sweep_configs.append({**defaults, "dropout_rate": val,
                              "sweep_param": "dropout_rate", "sweep_value": val})

    for val in [20, 30, 50, 100]:
        sweep_configs.append({**defaults, "n_pca": val,
                              "sweep_param": "n_pca", "sweep_value": val})

    # Remove duplicates
    seen = set()
    unique_configs = []
    for cfg in sweep_configs:
        key = (cfg["n_hidden"], cfg["n_layers"], cfg["dropout_rate"], cfg["n_pca"])
        if key not in seen:
            seen.add(key)
            unique_configs.append(cfg)

    print(f"\nTotal configurations: {len(unique_configs)}")

    results = []
    for i, config in enumerate(unique_configs):
        print(f"\n[{i+1}/{len(unique_configs)}] {config['sweep_param']}={config['sweep_value']} "
              f"(h={config['n_hidden']}, L={config['n_layers']}, "
              f"d={config['dropout_rate']}, pca={config['n_pca']})")

        try:
            result = run_single_config(adata, config, gt_de_genes)
            results.append(result)
            print(f"  DE F1={result['de_f1']:.3f}, "
                  f"Batch={result['batch_correction']:.3f}, "
                  f"Bio={result['bio_conservation']:.3f}, "
                  f"Time={result['training_time']:.1f}s")
        except Exception as e:
            print(f"  FAILED: {e}")
            import traceback
            traceback.print_exc()
            results.append({**config, "de_f1": np.nan, "batch_correction": np.nan,
                            "bio_conservation": np.nan, "training_time": np.nan})

    # Save
    df = pd.DataFrame(results)
    output_path = DATA_DIR / "hyperparameter_sweep.csv"
    df.to_csv(output_path, index=False)
    print(f"\nResults saved to {output_path}")
    print(f"\nSummary:")
    print(df[["sweep_param", "sweep_value", "de_f1", "batch_correction",
              "bio_conservation", "training_time"]].to_string())


if __name__ == "__main__":
    main()
