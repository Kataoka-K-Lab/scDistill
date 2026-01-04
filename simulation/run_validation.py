"""Run GraphVI and baseline comparisons on simulation data.

Usage:
    python tests/simulation/run_validation.py scenario1 [--methods graphvi,scvi]
"""

import sys
import json
import numpy as np
import torch
import scanpy as sc
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional

# Add src and tests to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from scdistill import GraphVI
from tests.simulation.baselines import scVIBaseline
from tests.simulation.metrics import (
    compute_all_metrics,
    print_metrics_summary,
    compute_deg_preservation,
    compute_variance_decomposition
)


def run_graphvi(
    adata,
    covariate_keys: Optional[List[str]],
    result_dir: Path,
    device: str = "cpu"
) -> Dict:
    """Run GraphVI on the data.

    Args:
        adata: AnnData object with simulation data
        covariate_keys: List of covariate column names
        result_dir: Directory to save results
        device: Device to use for training

    Returns:
        Dictionary with metrics
    """
    print("\n" + "=" * 60)
    print("Running GraphVI")
    print("=" * 60)

    # Initialize model
    print("\n[1] Initializing GraphVI model...")
    n_covariates = len(covariate_keys) if covariate_keys else 0

    model = GraphVI(
        n_genes=adata.n_vars,
        n_covariates=n_covariates,
        latent_dim=10,
        hidden_dims=(128, 128),
        dropout_rate=0.1,
        device=device
    )

    # Train
    print("\n[2] Training GraphVI (3 stages)...")
    model.fit(
        adata,
        batch_key="batch",
        covariate_keys=covariate_keys,
        epochs_stage1=20,
        epochs_stage3=10,
        batch_size=128,
        learning_rate_stage1=1e-3,
        learning_rate_stage3=1e-3,
        kl_warmup_epochs=10,
        harmony_theta=2.0,
        train_ratio=0.9,
        use_log1p=True,
        random_state=42,
        verbose=True
    )

    # Extract embeddings and expression
    print("\n[3] Extracting embeddings and corrected expression...")

    from scdistill.data.preprocessing import preprocess_anndata, create_full_dataloader
    from scdistill.training.stage1 import Stage1Trainer

    data = preprocess_anndata(
        adata,
        batch_key="batch",
        covariate_keys=covariate_keys,
        use_log1p=True
    )

    x = data["x"]
    covariates = data["covariates"]
    batch_labels = data["batch_labels"]

    # Get raw embeddings (before Harmony)
    full_loader = create_full_dataloader(x, covariates, batch_size=128)
    stage1_trainer = Stage1Trainer(model.vae, device=device)
    Z_raw = stage1_trainer.extract_latent(full_loader, use_mean=True).numpy()

    # Get corrected embeddings (after Harmony)
    Z_corrected = model._get_corrected_latent(
        adata,
        batch_key="batch",
        covariate_keys=covariate_keys,
        use_log1p=True
    )

    # Get reconstructed expression
    X_recon = model.get_corrected_expression(
        adata,
        batch_key="batch",
        covariate_keys=covariate_keys,
        use_log1p=True,
        normalized=False
    )

    # Compute metrics
    print("\n[4] Computing metrics...")
    metrics = compute_method_metrics(
        x, X_recon, Z_raw, Z_corrected,
        batch_labels, adata, covariate_keys
    )

    # Save results
    print("\n[5] Saving GraphVI results...")
    save_method_results(
        method_name="graphvi",
        metrics=metrics,
        Z_raw=Z_raw,
        Z_corrected=Z_corrected,
        X_recon=X_recon,
        batch_labels=batch_labels,
        result_dir=result_dir,
        adata=adata,
        covariate_keys=covariate_keys
    )

    return metrics


def run_scvi(
    adata,
    covariate_keys: Optional[List[str]],
    result_dir: Path,
    device: str = "cpu"
) -> Dict:
    """Run scVI baseline on the data.

    Args:
        adata: AnnData object with simulation data
        covariate_keys: List of covariate column names
        result_dir: Directory to save results
        device: Device to use for training

    Returns:
        Dictionary with metrics
    """
    print("\n" + "=" * 60)
    print("Running scVI Baseline")
    print("=" * 60)

    # Initialize model
    print("\n[1] Initializing scVI model...")
    n_covariates = len(covariate_keys) if covariate_keys else 0
    n_batches = adata.obs["batch"].nunique()

    model = scVIBaseline(
        n_genes=adata.n_vars,
        n_batches=n_batches,
        n_covariates=n_covariates,
        latent_dim=10,
        hidden_dims=(128, 128),
        dropout_rate=0.1,
        device=device
    )

    # Train
    print("\n[2] Training scVI...")
    model.fit(
        adata,
        batch_key="batch",
        covariate_keys=covariate_keys,
        epochs=20,
        batch_size=128,
        learning_rate=1e-3,
        kl_warmup_epochs=10,
        verbose=True
    )

    # Extract corrected expression
    print("\n[3] Extracting corrected expression...")
    X_recon = model.get_corrected_expression(
        adata,
        batch_key="batch",
        covariate_keys=covariate_keys,
        reference_batch=0,
        use_log1p=True
    )

    # Get preprocessed data for metrics
    from scdistill.data.preprocessing import preprocess_anndata

    data = preprocess_anndata(
        adata,
        batch_key="batch",
        covariate_keys=covariate_keys,
        use_log1p=True
    )

    x = data["x"]
    batch_labels = data["batch_labels"]

    # Compute metrics
    print("\n[4] Computing metrics...")
    metrics = compute_method_metrics(
        x, X_recon, None, None,
        batch_labels, adata, covariate_keys
    )

    # Save results
    print("\n[5] Saving scVI results...")
    save_method_results(
        method_name="scvi",
        metrics=metrics,
        Z_raw=None,
        Z_corrected=None,
        X_recon=X_recon,
        batch_labels=batch_labels,
        result_dir=result_dir,
        adata=adata,
        covariate_keys=covariate_keys
    )

    return metrics


def compute_method_metrics(
    x: np.ndarray,
    X_recon: np.ndarray,
    Z_raw: Optional[np.ndarray],
    Z_corrected: Optional[np.ndarray],
    batch_labels: np.ndarray,
    adata,
    covariate_keys: Optional[List[str]]
) -> Dict:
    """Compute all metrics for a method.

    Args:
        x: Original preprocessed expression
        X_recon: Reconstructed expression
        Z_raw: Raw latent embeddings (optional)
        Z_corrected: Corrected latent embeddings (optional)
        batch_labels: Batch labels
        adata: AnnData object
        covariate_keys: List of covariate keys

    Returns:
        Dictionary with all metrics
    """
    # Get biological labels
    bio_labels_str = adata.obs[covariate_keys[0]].values if covariate_keys else adata.obs['celltype'].values
    bio_labels = pd.Categorical(bio_labels_str).codes

    # Basic metrics (only if embeddings available)
    if Z_raw is not None and Z_corrected is not None:
        metrics = compute_all_metrics(
            Z_raw=Z_raw,
            Z_corrected=Z_corrected,
            batch_labels=batch_labels,
            bio_labels=bio_labels,
            X_true=x,
            X_recon=X_recon
        )
    else:
        # For scVI, we don't have separate raw/corrected embeddings
        metrics = {}

    # DEG preservation metrics (gene-level)
    true_de_genes = None
    if 'is_de_gene' in adata.var.columns:
        true_de_genes = adata.var['is_de_gene'].values.astype(bool)

    deg_metrics = compute_deg_preservation(
        X_true=x,
        X_corrected=X_recon,
        condition_labels=bio_labels,
        true_de_genes=true_de_genes,
        top_n=100
    )
    metrics.update(deg_metrics)

    # Variance decomposition
    var_decomp_raw = compute_variance_decomposition(
        X=x,
        batch_labels=batch_labels,
        condition_labels=bio_labels
    )
    for k, v in var_decomp_raw.items():
        metrics[k] = v

    var_decomp_corrected = compute_variance_decomposition(
        X=X_recon,
        batch_labels=batch_labels,
        condition_labels=bio_labels
    )
    for k, v in var_decomp_corrected.items():
        metrics[k + "_corrected"] = v

    return metrics


def save_method_results(
    method_name: str,
    metrics: Dict,
    Z_raw: Optional[np.ndarray],
    Z_corrected: Optional[np.ndarray],
    X_recon: np.ndarray,
    batch_labels: np.ndarray,
    result_dir: Path,
    adata,
    covariate_keys: Optional[List[str]]
):
    """Save results for a method.

    Args:
        method_name: Name of the method (e.g., 'graphvi', 'scvi')
        metrics: Dictionary with metrics
        Z_raw: Raw embeddings (optional)
        Z_corrected: Corrected embeddings (optional)
        X_recon: Reconstructed expression
        batch_labels: Batch labels
        result_dir: Directory to save results
        adata: AnnData object
        covariate_keys: List of covariate keys
    """
    method_dir = result_dir / method_name
    method_dir.mkdir(exist_ok=True)

    # Save metrics
    metrics_json = {k: float(v) if hasattr(v, 'item') else v
                   for k, v in metrics.items()}

    with open(method_dir / "metrics.json", 'w') as f:
        json.dump(metrics_json, f, indent=2)

    print(f"  ✓ Metrics saved to: {method_dir / 'metrics.json'}")

    # Save embeddings if available
    if Z_raw is not None and Z_corrected is not None:
        bio_labels_str = adata.obs[covariate_keys[0]].values if covariate_keys else adata.obs['celltype'].values
        bio_labels = pd.Categorical(bio_labels_str).codes

        np.savez(
            method_dir / "embeddings.npz",
            Z_raw=Z_raw,
            Z_corrected=Z_corrected,
            batch_labels=batch_labels,
            bio_labels=bio_labels
        )
        print(f"  ✓ Embeddings saved to: {method_dir / 'embeddings.npz'}")

    # Save corrected expression
    np.save(method_dir / "corrected_expression.npy", X_recon)
    print(f"  ✓ Corrected expression saved to: {method_dir / 'corrected_expression.npy'}")


def run_validation(scenario_name: str, methods: List[str] = None):
    """Run validation for a specific scenario.

    Args:
        scenario_name: Name of scenario (e.g., 'scenario1')
        methods: List of methods to run (default: ['graphvi', 'scvi'])
    """
    if methods is None:
        methods = ['graphvi', 'scvi']

    print(f"\n{'=' * 80}")
    print(f"Validation: {scenario_name}")
    print(f"Methods: {', '.join(methods)}")
    print(f"{'=' * 80}\n")

    # Paths
    result_dir = Path(f"tests/simulation/results/{scenario_name}")
    data_path = result_dir / "data.h5ad"
    scenario_info_path = result_dir / "scenario_info.json"

    if not data_path.exists():
        raise FileNotFoundError(
            f"Data not found: {data_path}\n"
            f"Please run: Rscript tests/simulation/generate_data.R {scenario_name}"
        )

    # Load data
    print("[Step 0] Loading simulation data...")
    adata = sc.read_h5ad(data_path)

    # Load scenario info
    with open(scenario_info_path, 'r') as f:
        scenario_info = json.load(f)

    print(f"  Scenario: {scenario_info['name']}")
    print(f"  Description: {scenario_info['description']}")
    print(f"  Shape: {adata.shape[0]} cells × {adata.shape[1]} genes")
    print(f"  Batches: {adata.obs['batch'].nunique()}")

    # Determine covariate keys
    covariate_keys = []
    if 'condition' in adata.obs.columns:
        covariate_keys.append('condition')
    if 'age_group' in adata.obs.columns:
        covariate_keys.append('age_group')

    print(f"  Covariates: {covariate_keys if covariate_keys else 'None'}")

    # Run methods
    all_metrics = {}

    if 'graphvi' in methods:
        graphvi_metrics = run_graphvi(
            adata=adata.copy(),
            covariate_keys=covariate_keys if covariate_keys else None,
            result_dir=result_dir,
            device="cpu"
        )
        all_metrics['graphvi'] = graphvi_metrics
        print("\n✓ GraphVI completed")
        print_metrics_summary(graphvi_metrics)

    if 'scvi' in methods:
        scvi_metrics = run_scvi(
            adata=adata.copy(),
            covariate_keys=covariate_keys if covariate_keys else None,
            result_dir=result_dir,
            device="cpu"
        )
        all_metrics['scvi'] = scvi_metrics
        print("\n✓ scVI completed")
        print_metrics_summary(scvi_metrics)

    # Print comparison summary
    if len(all_metrics) > 1:
        print("\n" + "=" * 80)
        print("Comparison Summary")
        print("=" * 80)
        print_comparison_summary(all_metrics)

    print(f"\n{'=' * 80}")
    print(f"✓ Validation complete for {scenario_name}")
    print(f"{'=' * 80}\n")

    return all_metrics


def print_comparison_summary(all_metrics: Dict[str, Dict]):
    """Print comparison summary between methods with variance-aware metrics.

    Args:
        all_metrics: Dictionary mapping method names to their metrics
    """
    # Display variance collapse warnings first
    print("\n⚠️  Variance Collapse Detection:")
    print("-" * 80)
    for method in all_metrics.keys():
        collapse_detected = all_metrics[method].get("variance_collapse_detected", False)
        if collapse_detected:
            print(f"  {method:>12}: ⚠️  VARIANCE COLLAPSE DETECTED")
        else:
            print(f"  {method:>12}: ✓  No collapse")

    # Key metrics to compare (UPDATED: removed misleading Log FC correlation)
    key_metrics = [
        # Variance preservation (MOST IMPORTANT)
        ("within_condition_variance_preservation", "Within-Cond Var Preservation ⭐"),
        ("condition_variance_preservation", "Condition Var Preservation ⭐"),
        ("snr_change", "SNR Change"),

        # Absolute error (NOT correlation!)
        ("log_fc_mae", "Log FC MAE"),
        ("log_fc_rmse", "Log FC RMSE"),

        # DEG recovery
        ("top_deg_overlap", "Top DEG Overlap (raw)"),
        ("top_deg_recovery_weighted", "Top DEG Recovery (weighted)"),

        # Batch correction (from variance decomposition)
        ("variance_batch_mean", "Batch Variance (raw)"),
        ("variance_batch_mean_corrected", "Batch Variance (corrected)"),
        ("variance_condition_mean", "Condition Variance (raw)"),
        ("variance_condition_mean_corrected", "Condition Variance (corrected)"),
    ]

    print("\n\nKey Metrics Comparison:")
    print(f"{'Metric':<45} " + "  ".join(f"{m:>12}" for m in all_metrics.keys()))
    print("-" * 85)

    for metric_key, metric_name in key_metrics:
        values = []
        for method in all_metrics.keys():
            val = all_metrics[method].get(metric_key, None)
            if val is not None:
                if isinstance(val, bool):
                    values.append(f"{'YES' if val else 'NO':>12}")
                else:
                    values.append(f"{val:>12.4f}")
            else:
                values.append(f"{'N/A':>12}")

        print(f"{metric_name:<45} " + "  ".join(values))

    # Summary interpretation
    print("\n" + "=" * 85)
    print("Interpretation Guide:")
    print("  Within-Cond Var Preservation: >0.5 = good, 0.3-0.5 = acceptable, <0.1 = collapse")
    print("  Condition Var Preservation:   >0.7 = good, 0.5-0.7 = acceptable, <0.1 = collapse")
    print("  SNR Change:                   >1.0 = improved (but check for collapse!)")
    print("  Log FC MAE/RMSE:              Lower = better (absolute error)")
    print("=" * 85)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Run GraphVI and baseline comparisons on simulation data"
    )
    parser.add_argument(
        "scenario",
        type=str,
        help="Scenario name (e.g., scenario1)"
    )
    parser.add_argument(
        "--methods",
        type=str,
        default="graphvi,scvi",
        help="Comma-separated list of methods to run (default: graphvi,scvi)"
    )

    args = parser.parse_args()

    scenario_name = args.scenario
    methods = [m.strip() for m in args.methods.split(",")]

    # Validate methods
    valid_methods = ['graphvi', 'scvi']
    for method in methods:
        if method not in valid_methods:
            print(f"Error: Invalid method '{method}'")
            print(f"Valid methods: {', '.join(valid_methods)}")
            sys.exit(1)

    try:
        all_metrics = run_validation(scenario_name, methods=methods)
    except Exception as e:
        print(f"\n✗ Error during validation: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
