"""Visualize GraphVI validation results.

Usage:
    python tests/simulation/visualize.py scenario1
"""

import sys
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import scanpy as sc
from pathlib import Path


def visualize_results(scenario_name: str):
    """Create visualizations for validation results.

    Args:
        scenario_name: Name of scenario (e.g., 'scenario1')
    """
    print(f"\n{'=' * 60}")
    print(f"Visualizing results: {scenario_name}")
    print(f"{'=' * 60}\n")

    # Paths
    result_dir = Path(f"tests/simulation/results/{scenario_name}")
    data_path = result_dir / "data_with_results.h5ad"
    metrics_path = result_dir / "metrics.json"
    plot_dir = result_dir / "plots"

    plot_dir.mkdir(exist_ok=True)

    if not data_path.exists():
        raise FileNotFoundError(
            f"Results not found: {data_path}\n"
            f"Please run: python tests/simulation/run_validation.py {scenario_name}"
        )

    # Load data and metrics
    print("[1] Loading data...")
    adata = sc.read_h5ad(data_path)

    with open(metrics_path, 'r') as f:
        metrics = json.load(f)

    print(f"  Shape: {adata.shape[0]} cells × {adata.shape[1]} genes")

    # Set style
    sns.set_style("whitegrid")
    plt.rcParams['figure.dpi'] = 100

    # ==================== UMAP Comparisons ====================
    print("\n[2] Creating UMAP comparisons...")

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    # Raw - Batch
    sc.pl.embedding(
        adata,
        basis="umap_raw",
        color="batch",
        ax=axes[0, 0],
        show=False,
        title="Raw Embeddings (Batch)"
    )

    # Corrected - Batch
    sc.pl.embedding(
        adata,
        basis="umap_corrected",
        color="batch",
        ax=axes[0, 1],
        show=False,
        title="Corrected Embeddings (Batch)"
    )

    # Raw - Condition
    covariate_key = "condition" if "condition" in adata.obs.columns else "celltype"
    sc.pl.embedding(
        adata,
        basis="umap_raw",
        color=covariate_key,
        ax=axes[1, 0],
        show=False,
        title=f"Raw Embeddings ({covariate_key})"
    )

    # Corrected - Condition
    sc.pl.embedding(
        adata,
        basis="umap_corrected",
        color=covariate_key,
        ax=axes[1, 1],
        show=False,
        title=f"Corrected Embeddings ({covariate_key})"
    )

    plt.tight_layout()
    umap_path = plot_dir / "umap_comparison.png"
    plt.savefig(umap_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"  ✓ Saved: {umap_path}")

    # ==================== Metrics Comparison ====================
    print("\n[3] Creating metrics comparison plot...")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # Batch removal metrics
    batch_metrics = {
        'ASW\n(batch)': [metrics['asw_batch_raw'], metrics['asw_batch_corrected']],
        'LISI': [metrics['lisi_raw'], metrics['lisi_corrected']],
        'kBET': [metrics['kbet_acceptance_raw'], metrics['kbet_acceptance_corrected']]
    }

    x_pos = np.arange(len(batch_metrics))
    width = 0.35

    raw_values = [v[0] for v in batch_metrics.values()]
    corrected_values = [v[1] for v in batch_metrics.values()]

    axes[0].bar(x_pos - width/2, raw_values, width, label='Raw', alpha=0.8, color='steelblue')
    axes[0].bar(x_pos + width/2, corrected_values, width, label='Corrected', alpha=0.8, color='coral')
    axes[0].set_ylabel('Score')
    axes[0].set_title('Batch Effect Removal\n(Lower ASW, Higher LISI/kBET = Better)')
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(batch_metrics.keys())
    axes[0].legend()
    axes[0].grid(axis='y', alpha=0.3)

    # Biological conservation metrics
    bio_metrics = {
        'ASW\n(bio)': [metrics['asw_bio_raw'], metrics['asw_bio_corrected']],
        'NMI': [metrics['nmi_raw'], metrics['nmi_corrected']],
        'ARI': [metrics['ari_raw'], metrics['ari_corrected']]
    }

    x_pos = np.arange(len(bio_metrics))
    raw_values = [v[0] for v in bio_metrics.values()]
    corrected_values = [v[1] for v in bio_metrics.values()]

    axes[1].bar(x_pos - width/2, raw_values, width, label='Raw', alpha=0.8, color='steelblue')
    axes[1].bar(x_pos + width/2, corrected_values, width, label='Corrected', alpha=0.8, color='coral')
    axes[1].set_ylabel('Score')
    axes[1].set_title('Biological Conservation\n(Higher = Better, Preserve Signal)')
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(bio_metrics.keys())
    axes[1].legend()
    axes[1].grid(axis='y', alpha=0.3)

    # Reconstruction metrics
    if 'pearson_global' in metrics:
        recon_metrics = {
            'Pearson\n(global)': metrics['pearson_global'],
            'Pearson\n(gene)': metrics['pearson_gene_median'],
        }

        x_pos = np.arange(len(recon_metrics))
        values = list(recon_metrics.values())

        axes[2].bar(x_pos, values, alpha=0.8, color='mediumseagreen')
        axes[2].set_ylabel('Correlation')
        axes[2].set_title('Reconstruction Quality\n(Higher = Better)')
        axes[2].set_xticks(x_pos)
        axes[2].set_xticklabels(recon_metrics.keys())
        axes[2].set_ylim([0, 1])
        axes[2].grid(axis='y', alpha=0.3)

        # Add RMSE as text
        axes[2].text(0.5, 0.95, f"RMSE: {metrics['rmse']:.4f}",
                    transform=axes[2].transAxes,
                    ha='center', va='top',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    metrics_path = plot_dir / "metrics_comparison.png"
    plt.savefig(metrics_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"  ✓ Saved: {metrics_path}")

    # ==================== Batch Mixing Visualization ====================
    print("\n[4] Creating batch mixing visualization...")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Extract embeddings
    Z_raw = adata.obsm["X_raw"]
    Z_corrected = adata.obsm["X_corrected"]
    batch_labels = adata.obs["batch"].values

    # PCA for 2D visualization
    from sklearn.decomposition import PCA
    pca = PCA(n_components=2, random_state=42)

    Z_raw_2d = pca.fit_transform(Z_raw)
    Z_corrected_2d = pca.fit_transform(Z_corrected)

    # Plot raw
    for batch in np.unique(batch_labels):
        mask = batch_labels == batch
        axes[0].scatter(Z_raw_2d[mask, 0], Z_raw_2d[mask, 1],
                       label=f"Batch {batch}", alpha=0.6, s=20)
    axes[0].set_title("Raw Embeddings (PCA)")
    axes[0].set_xlabel("PC1")
    axes[0].set_ylabel("PC2")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Plot corrected
    for batch in np.unique(batch_labels):
        mask = batch_labels == batch
        axes[1].scatter(Z_corrected_2d[mask, 0], Z_corrected_2d[mask, 1],
                       label=f"Batch {batch}", alpha=0.6, s=20)
    axes[1].set_title("Corrected Embeddings (PCA)")
    axes[1].set_xlabel("PC1")
    axes[1].set_ylabel("PC2")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    batch_mix_path = plot_dir / "batch_mixing_pca.png"
    plt.savefig(batch_mix_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"  ✓ Saved: {batch_mix_path}")

    # ==================== Summary Report ====================
    print("\n[5] Creating summary report...")

    fig = plt.figure(figsize=(12, 8))
    gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)

    # Title
    ax_title = fig.add_subplot(gs[0, :])
    ax_title.axis('off')
    ax_title.text(0.5, 0.5, f"GraphVI Validation: {scenario_name}",
                 ha='center', va='center',
                 fontsize=20, fontweight='bold')

    # Metrics table
    ax_metrics = fig.add_subplot(gs[1:, 0])
    ax_metrics.axis('off')

    table_data = [
        ["Metric", "Raw", "Corrected", "Change"],
        ["", "", "", ""],
        ["Batch Removal", "", "", ""],
        ["  ASW (batch)", f"{metrics['asw_batch_raw']:.3f}",
         f"{metrics['asw_batch_corrected']:.3f}",
         f"{metrics['asw_batch_corrected'] - metrics['asw_batch_raw']:.3f} ↓"],
        ["  LISI", f"{metrics['lisi_raw']:.3f}",
         f"{metrics['lisi_corrected']:.3f}",
         f"{metrics['lisi_corrected'] - metrics['lisi_raw']:.3f} ↑"],
        ["  kBET", f"{metrics['kbet_acceptance_raw']:.3f}",
         f"{metrics['kbet_acceptance_corrected']:.3f}",
         f"{metrics['kbet_acceptance_corrected'] - metrics['kbet_acceptance_raw']:.3f} ↑"],
        ["", "", "", ""],
        ["Biological Conservation", "", "", ""],
        ["  ASW (bio)", f"{metrics['asw_bio_raw']:.3f}",
         f"{metrics['asw_bio_corrected']:.3f}",
         f"{metrics['asw_bio_corrected'] - metrics['asw_bio_raw']:.3f}"],
        ["  NMI", f"{metrics['nmi_raw']:.3f}",
         f"{metrics['nmi_corrected']:.3f}",
         f"{metrics['nmi_corrected'] - metrics['nmi_raw']:.3f}"],
        ["  ARI", f"{metrics['ari_raw']:.3f}",
         f"{metrics['ari_corrected']:.3f}",
         f"{metrics['ari_corrected'] - metrics['ari_raw']:.3f}"],
    ]

    if 'pearson_global' in metrics:
        table_data.extend([
            ["", "", "", ""],
            ["Reconstruction", "", "", ""],
            ["  Pearson (global)", "", f"{metrics['pearson_global']:.3f}", ""],
            ["  Pearson (gene)", "", f"{metrics['pearson_gene_median']:.3f}", ""],
            ["  RMSE", "", f"{metrics['rmse']:.3f}", ""],
        ])

    table = ax_metrics.table(cellText=table_data, cellLoc='left',
                            loc='center', bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(10)

    # Style header
    for i in range(4):
        table[(0, i)].set_facecolor('#4CAF50')
        table[(0, i)].set_text_props(weight='bold', color='white')

    # UMAP preview
    ax_umap = fig.add_subplot(gs[1:, 1])
    sc.pl.embedding(adata, basis="umap_corrected", color="batch",
                    ax=ax_umap, show=False, title="Corrected UMAP (Batch)")

    plt.tight_layout()
    summary_path = plot_dir / "summary_report.png"
    plt.savefig(summary_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"  ✓ Saved: {summary_path}")

    print(f"\n{'=' * 60}")
    print(f"✓ Visualization complete for {scenario_name}")
    print(f"  Plots saved to: {plot_dir}")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python tests/simulation/visualize.py <scenario_name>")
        print("Example: python tests/simulation/visualize.py scenario1")
        sys.exit(1)

    scenario_name = sys.argv[1]

    try:
        visualize_results(scenario_name)
    except Exception as e:
        print(f"\n✗ Error during visualization: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
