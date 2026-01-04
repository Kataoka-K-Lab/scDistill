"""Effect size correlation scatter plots."""
import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, Tuple
from pathlib import Path
from scipy.stats import pearsonr


def plot_effect_size_scatter(
    gt_lfc: np.ndarray,
    pred_lfc: np.ndarray,
    is_de: np.ndarray,
    scenario_name: str,
    save_path: Optional[Path] = None,
    figsize: Tuple[int, int] = (10, 8),
) -> plt.Figure:
    """Create scatter plot of ground truth vs predicted log2FC.

    Separates DE and non-DE genes with different colors.

    Parameters
    ----------
    gt_lfc : np.ndarray
        Ground truth log2 fold changes
    pred_lfc : np.ndarray
        Predicted log2 fold changes
    is_de : np.ndarray
        Boolean array indicating DE genes
    scenario_name : str
        Scenario name for title
    save_path : Path, optional
        Path to save figure
    figsize : tuple
        Figure size

    Returns
    -------
    fig : matplotlib.Figure
    """
    fig, ax = plt.subplots(figsize=figsize)

    # Filter valid values
    valid = ~np.isnan(gt_lfc) & ~np.isnan(pred_lfc)

    # Plot non-DE genes (gray, background)
    non_de = ~is_de & valid
    ax.scatter(
        gt_lfc[non_de],
        pred_lfc[non_de],
        c="#CCCCCC",
        alpha=0.3,
        s=20,
        label=f"Non-DE ({non_de.sum()} genes)",
        edgecolors="none",
    )

    # Plot DE genes (red, foreground)
    de = is_de & valid
    ax.scatter(
        gt_lfc[de],
        pred_lfc[de],
        c="#E74C3C",
        alpha=0.7,
        s=40,
        label=f"DE ({de.sum()} genes)",
        edgecolors="white",
        linewidths=0.5,
    )

    # Add diagonal line (perfect correlation)
    all_valid = gt_lfc[valid]
    all_pred = pred_lfc[valid]
    lim_min = min(all_valid.min(), all_pred.min())
    lim_max = max(all_valid.max(), all_pred.max())
    margin = (lim_max - lim_min) * 0.1
    ax.plot(
        [lim_min - margin, lim_max + margin],
        [lim_min - margin, lim_max + margin],
        "k--",
        alpha=0.5,
        linewidth=1.5,
        label="Perfect correlation",
    )

    # Compute correlations
    r_all, _ = pearsonr(gt_lfc[valid], pred_lfc[valid])
    r_de = np.nan
    if de.sum() > 3:
        r_de, _ = pearsonr(gt_lfc[de], pred_lfc[de])

    # Annotations
    ax.set_xlabel("Ground Truth Log2 Fold Change", fontsize=12)
    ax.set_ylabel("Predicted Log2 Fold Change", fontsize=12)
    ax.set_title(
        f"{scenario_name}: Effect Size Correlation", fontsize=14, fontweight="bold"
    )

    # Add correlation text
    text = f"All genes: r = {r_all:.3f}\nDE genes: r = {r_de:.3f}"
    ax.text(
        0.05,
        0.95,
        text,
        transform=ax.transAxes,
        fontsize=11,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
    )

    ax.legend(loc="lower right")
    ax.set_xlim(lim_min - margin, lim_max + margin)
    ax.set_ylim(lim_min - margin, lim_max + margin)
    ax.set_aspect("equal")

    # Grid
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved plot to {save_path}")

    return fig
