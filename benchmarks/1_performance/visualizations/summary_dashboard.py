"""Summary dashboard visualization."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Optional, List
from pathlib import Path


def create_summary_dashboard(
    results_df: pd.DataFrame,
    save_path: Optional[Path] = None,
    figsize: tuple = (18, 14),
) -> plt.Figure:
    """Create multi-panel summary dashboard.

    Parameters
    ----------
    results_df : pd.DataFrame
        DataFrame with benchmark results for all scenarios
    save_path : Path, optional
        Path to save figure
    figsize : tuple
        Figure size

    Returns
    -------
    fig : matplotlib.Figure
    """
    fig, axes = plt.subplots(2, 3, figsize=figsize)

    # Panel 1: DE Detection metrics (precision/recall/f1)
    ax1 = axes[0, 0]
    de_metrics = ["de_precision", "de_recall", "de_f1"]
    de_data = results_df[["scenario"] + [m for m in de_metrics if m in results_df.columns]]

    if len(de_data.columns) > 1:
        de_melted = de_data.melt(id_vars=["scenario"], var_name="Metric", value_name="Score")
        de_melted["Metric"] = de_melted["Metric"].str.replace("de_", "")
        sns.barplot(data=de_melted, x="scenario", y="Score", hue="Metric", ax=ax1)
        ax1.set_title("DE Detection Performance", fontsize=12, fontweight="bold")
        ax1.set_xlabel("Scenario")
        ax1.set_ylabel("Score")
        ax1.set_ylim(0, 1)
        ax1.legend(title="Metric", loc="upper right")
        ax1.tick_params(axis="x", rotation=45)
    else:
        ax1.text(0.5, 0.5, "No DE metrics available", ha="center", va="center")
        ax1.set_title("DE Detection Performance")

    # Panel 2: Direction Agreement
    ax2 = axes[0, 1]
    dir_metrics = ["de_direction_agreement", "de_sign_agreement"]
    dir_cols = [m for m in dir_metrics if m in results_df.columns]

    if dir_cols:
        dir_data = results_df[["scenario"] + dir_cols].copy()
        dir_melted = dir_data.melt(
            id_vars=["scenario"], var_name="Metric", value_name="Score"
        )
        dir_melted["Metric"] = (
            dir_melted["Metric"]
            .str.replace("de_", "")
            .str.replace("_", " ")
            .str.title()
        )
        sns.barplot(data=dir_melted, x="scenario", y="Score", hue="Metric", ax=ax2)
        ax2.set_title("Direction Agreement (True Positives)", fontsize=12, fontweight="bold")
        ax2.set_xlabel("Scenario")
        ax2.set_ylabel("Agreement Rate")
        ax2.set_ylim(0.9, 1.01)  # Focus on high values
        ax2.legend(title="Metric", loc="lower right")
        ax2.tick_params(axis="x", rotation=45)
    else:
        ax2.text(0.5, 0.5, "No direction metrics available", ha="center", va="center")
        ax2.set_title("Direction Agreement")

    # Panel 3: Latent Space metrics (Student)
    ax3 = axes[0, 2]
    latent_metrics = ["student_nmi", "student_ari", "student_ilisi"]
    latent_cols = [m for m in latent_metrics if m in results_df.columns]

    if latent_cols:
        latent_data = results_df[["scenario"] + latent_cols]
        latent_melted = latent_data.melt(
            id_vars=["scenario"], var_name="Metric", value_name="Score"
        )
        latent_melted["Metric"] = latent_melted["Metric"].str.replace("student_", "")
        sns.barplot(data=latent_melted, x="scenario", y="Score", hue="Metric", ax=ax3)
        ax3.set_title("Latent Space Quality (Student)", fontsize=12, fontweight="bold")
        ax3.set_xlabel("Scenario")
        ax3.set_ylabel("Score")
        ax3.legend(title="Metric", loc="lower right")
        ax3.tick_params(axis="x", rotation=45)
    else:
        ax3.text(0.5, 0.5, "No latent metrics available", ha="center", va="center")
        ax3.set_title("Latent Space Quality")

    # Panel 4: Effect Size Correlations (including weighted)
    ax4 = axes[1, 0]
    effect_metrics = [
        "effect_correlation_all",
        "effect_correlation_de",
        "effect_correlation_weighted",
    ]
    effect_cols = [m for m in effect_metrics if m in results_df.columns]

    if effect_cols:
        effect_data = results_df[["scenario"] + effect_cols]
        effect_melted = effect_data.melt(
            id_vars=["scenario"], var_name="Metric", value_name="Correlation"
        )
        effect_melted["Metric"] = (
            effect_melted["Metric"]
            .str.replace("effect_correlation_", "")
            .str.replace("_", " ")
            .str.title()
        )
        sns.barplot(
            data=effect_melted, x="scenario", y="Correlation", hue="Metric", ax=ax4
        )
        ax4.set_title("Effect Size Correlation", fontsize=12, fontweight="bold")
        ax4.set_xlabel("Scenario")
        ax4.set_ylabel("Pearson R")
        ax4.set_ylim(0, 1.05)
        ax4.axhline(y=0.8, color="gray", linestyle="--", alpha=0.5, label="_")
        ax4.legend(title="Gene Set", loc="lower right")
        ax4.tick_params(axis="x", rotation=45)
    else:
        ax4.text(0.5, 0.5, "No effect metrics available", ha="center", va="center")
        ax4.set_title("Effect Size Correlation")

    # Panel 5: Uncertainty Calibration
    ax5 = axes[1, 1]
    uncertainty_metrics = ["effect_uncertainty_calibration", "effect_mean_lfc_std"]
    unc_cols = [m for m in uncertainty_metrics if m in results_df.columns]

    if unc_cols:
        unc_data = results_df[["scenario"] + unc_cols].copy()
        unc_melted = unc_data.melt(
            id_vars=["scenario"], var_name="Metric", value_name="Value"
        )
        unc_melted["Metric"] = (
            unc_melted["Metric"]
            .str.replace("effect_", "")
            .str.replace("_", " ")
            .str.title()
        )
        sns.barplot(data=unc_melted, x="scenario", y="Value", hue="Metric", ax=ax5)
        ax5.set_title("Uncertainty Metrics", fontsize=12, fontweight="bold")
        ax5.set_xlabel("Scenario")
        ax5.set_ylabel("Value")
        ax5.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
        ax5.legend(title="Metric", loc="upper right")
        ax5.tick_params(axis="x", rotation=45)
    else:
        ax5.text(0.5, 0.5, "No uncertainty metrics available", ha="center", va="center")
        ax5.set_title("Uncertainty Metrics")

    # Panel 6: Summary heatmap (updated with new metrics)
    ax6 = axes[1, 2]
    summary_cols = [
        "de_f1",
        "de_direction_agreement",
        "student_ilisi",
        "effect_correlation_de",
        "effect_correlation_weighted",
    ]
    available_cols = [c for c in summary_cols if c in results_df.columns]

    if available_cols:
        summary_data = results_df.set_index("scenario")[available_cols].copy()
        # Rename columns for display
        col_names = {
            "de_f1": "DE F1",
            "de_direction_agreement": "Direction",
            "student_ilisi": "iLISI",
            "effect_correlation_de": "Corr (DE)",
            "effect_correlation_weighted": "Corr (Wt)",
        }
        summary_data.columns = [col_names.get(c, c) for c in summary_data.columns]

        sns.heatmap(
            summary_data,
            annot=True,
            fmt=".2f",
            cmap="RdYlGn",
            ax=ax6,
            vmin=0,
            vmax=1,
            cbar_kws={"label": "Score"},
        )
        ax6.set_title("Summary Metrics Heatmap", fontsize=12, fontweight="bold")
        ax6.set_xlabel("Metric")
        ax6.set_ylabel("Scenario")
    else:
        ax6.text(0.5, 0.5, "Insufficient data for heatmap", ha="center", va="center")
        ax6.set_title("Summary Metrics")

    plt.suptitle("scDistill Benchmark Summary", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved dashboard to {save_path}")

    return fig
