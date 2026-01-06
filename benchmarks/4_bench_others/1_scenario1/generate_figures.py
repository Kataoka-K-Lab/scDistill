"""Generate benchmark figures from metrics_data.csv"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

def main():
    # Paths
    results_dir = Path(__file__).parent / "results"
    viz_dir = results_dir / "visualization"
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Load metrics
    metrics_df = pd.read_csv(viz_dir / "metrics_data.csv")

    # Get methods (exclude bbknn if all NaN)
    methods = [col for col in metrics_df.columns if col != "metric"]
    methods = [m for m in methods if not metrics_df[m].isna().all()]

    print(f"Methods: {methods}")

    # Pivot for heatmap
    metrics_pivot = metrics_df.set_index("metric")[methods]

    # Define metric groups
    scib_metrics = [
        "batch_correction", "bio_conservation", "total",
        "bras", "ilisi", "kbet", "graph_connectivity", "pcr_comparison",
        "isolated_labels", "kmeans_nmi", "kmeans_ari", "silhouette_label", "clisi"
    ]
    de_metrics = ["de_precision", "de_recall", "de_f1", "de_direction", "condition_asw"]

    # Filter to available metrics
    available_scib = [m for m in scib_metrics if m in metrics_pivot.index]
    available_de = [m for m in de_metrics if m in metrics_pivot.index]

    # ========== Figure 1: Metrics Heatmap ==========
    fig, ax = plt.subplots(figsize=(12, 10))

    # Select key metrics for heatmap
    key_metrics = ["total", "batch_correction", "bio_conservation",
                   "de_f1", "de_precision", "de_recall", "condition_asw"]
    key_metrics = [m for m in key_metrics if m in metrics_pivot.index]

    heatmap_data = metrics_pivot.loc[key_metrics]

    sns.heatmap(heatmap_data, annot=True, fmt=".3f", cmap="RdYlGn",
                vmin=0, vmax=1, ax=ax, cbar_kws={"label": "Score"})
    ax.set_title("Benchmark Metrics Comparison", fontsize=14)
    ax.set_xlabel("Method")
    ax.set_ylabel("Metric")

    plt.tight_layout()
    fig.savefig(fig_dir / "fig1_metrics_heatmap.png", dpi=150, bbox_inches="tight")
    fig.savefig(fig_dir / "fig1_metrics_heatmap.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig1_metrics_heatmap")

    # ========== Figure 2: Aggregate Scores ==========
    fig, ax = plt.subplots(figsize=(10, 6))

    aggregate_metrics = ["total", "batch_correction", "bio_conservation", "de_f1"]
    aggregate_metrics = [m for m in aggregate_metrics if m in metrics_pivot.index]

    agg_data = metrics_pivot.loc[aggregate_metrics].T

    x = np.arange(len(methods))
    width = 0.2

    for i, metric in enumerate(aggregate_metrics):
        offset = (i - len(aggregate_metrics)/2 + 0.5) * width
        bars = ax.bar(x + offset, agg_data[metric], width, label=metric, alpha=0.8)

    ax.set_ylabel("Score")
    ax.set_title("Aggregate Performance Scores")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=45, ha="right")
    ax.legend(loc="upper right")
    ax.set_ylim(0, 1.1)
    ax.axhline(y=1.0, color='gray', linestyle='--', alpha=0.3)

    plt.tight_layout()
    fig.savefig(fig_dir / "fig2_aggregate_scores.png", dpi=150, bbox_inches="tight")
    fig.savefig(fig_dir / "fig2_aggregate_scores.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig2_aggregate_scores")

    # ========== Figure 3: UMAP (if available) ==========
    umap_path = viz_dir / "combined_umap.csv"
    if umap_path.exists():
        umap_df = pd.read_csv(umap_path)

        # Get available methods in UMAP data
        umap_methods = [m for m in methods if f"{m}_UMAP1" in umap_df.columns]

        if umap_methods:
            n_methods = len(umap_methods)
            n_cols = min(4, n_methods)
            n_rows = (n_methods + n_cols - 1) // n_cols

            fig, axes = plt.subplots(n_rows, n_cols, figsize=(4*n_cols, 4*n_rows))
            if n_methods == 1:
                axes = np.array([[axes]])
            elif n_rows == 1:
                axes = axes.reshape(1, -1)

            for idx, method in enumerate(umap_methods):
                row, col = idx // n_cols, idx % n_cols
                ax = axes[row, col]

                x_col = f"{method}_UMAP1"
                y_col = f"{method}_UMAP2"

                scatter = ax.scatter(
                    umap_df[x_col], umap_df[y_col],
                    c=umap_df["batch"].astype("category").cat.codes,
                    cmap="Set1", s=1, alpha=0.5
                )
                ax.set_title(method)
                ax.set_xticks([])
                ax.set_yticks([])

            # Hide empty subplots
            for idx in range(len(umap_methods), n_rows * n_cols):
                row, col = idx // n_cols, idx % n_cols
                axes[row, col].axis("off")

            plt.tight_layout()
            fig.savefig(fig_dir / "fig3_umap_comparison.png", dpi=150, bbox_inches="tight")
            fig.savefig(fig_dir / "fig3_umap_comparison.pdf", bbox_inches="tight")
            plt.close(fig)
            print("Saved fig3_umap_comparison")

    # ========== Figure 4: DE Performance ==========
    fig, ax = plt.subplots(figsize=(10, 6))

    de_plot_metrics = ["de_precision", "de_recall", "de_f1"]
    de_plot_metrics = [m for m in de_plot_metrics if m in metrics_pivot.index]

    if de_plot_metrics:
        de_data = metrics_pivot.loc[de_plot_metrics].T
        de_data = de_data.dropna()

        if len(de_data) > 0:
            x = np.arange(len(de_data))
            width = 0.25

            for i, metric in enumerate(de_plot_metrics):
                offset = (i - 1) * width
                ax.bar(x + offset, de_data[metric], width, label=metric.replace("de_", ""), alpha=0.8)

            ax.set_ylabel("Score")
            ax.set_title("DE Detection Performance")
            ax.set_xticks(x)
            ax.set_xticklabels(de_data.index, rotation=45, ha="right")
            ax.legend()
            ax.set_ylim(0, 1.1)
            ax.axhline(y=1.0, color='gray', linestyle='--', alpha=0.3)

            plt.tight_layout()
            fig.savefig(fig_dir / "fig4_de_performance.png", dpi=150, bbox_inches="tight")
            fig.savefig(fig_dir / "fig4_de_performance.pdf", bbox_inches="tight")
            plt.close(fig)
            print("Saved fig4_de_performance")

    # ========== Figure 5: Execution Time ==========
    if "execution_time" in metrics_pivot.index:
        fig, ax = plt.subplots(figsize=(10, 5))

        times = metrics_pivot.loc["execution_time"].dropna()
        times_sorted = times.sort_values()

        colors = plt.cm.viridis(np.linspace(0, 1, len(times_sorted)))
        ax.barh(range(len(times_sorted)), times_sorted.values, color=colors)
        ax.set_yticks(range(len(times_sorted)))
        ax.set_yticklabels(times_sorted.index)
        ax.set_xlabel("Execution Time (seconds)")
        ax.set_title("Method Execution Time Comparison")

        # Add time labels
        for i, (method, time) in enumerate(times_sorted.items()):
            ax.text(time + 5, i, f"{time:.1f}s", va="center", fontsize=9)

        plt.tight_layout()
        fig.savefig(fig_dir / "fig5_execution_time.png", dpi=150, bbox_inches="tight")
        fig.savefig(fig_dir / "fig5_execution_time.pdf", bbox_inches="tight")
        plt.close(fig)
        print("Saved fig5_execution_time")

    print(f"\nAll figures saved to {fig_dir}")


if __name__ == "__main__":
    main()
