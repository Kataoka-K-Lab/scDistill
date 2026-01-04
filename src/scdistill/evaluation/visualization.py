"""Visualization functions for benchmark results.

This module provides functions to visualize benchmark results
in table and plot formats.
"""

import numpy as np
import pandas as pd
from typing import Optional, List, Dict, Tuple
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap


def plot_results_table(
    results: pd.DataFrame,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (16, 10),
    title: str = "scDistill Benchmark Results",
    highlight_best: bool = True,
    show_categories: bool = True,
) -> plt.Figure:
    """Plot benchmark results as a formatted table with heatmap colors.

    Parameters
    ----------
    results : pd.DataFrame
        Results DataFrame from DistillBenchmarker.
    save_path : str, optional
        Path to save figure.
    figsize : tuple, default=(16, 10)
        Figure size.
    title : str, default="scDistill Benchmark Results"
        Plot title.
    highlight_best : bool, default=True
        Highlight best values in each column.
    show_categories : bool, default=True
        Show category headers (Batch, Bio, Covariate).

    Returns
    -------
    fig : matplotlib.Figure
        The figure object.
    """
    fig, ax = plt.subplots(figsize=figsize)
    ax.axis('off')

    # Define metric categories and directions
    batch_metrics = ['silhouette_batch', 'ilisi', 'kbet', 'graph_connectivity', 'pcr']
    bio_metrics = ['nmi', 'ari', 'silhouette_label', 'clisi', 'isolated_labels']
    cov_metrics = ['condition_asw', 'variance_preservation', 'deg_f1', 'effect_correlation']

    # Higher is better (True) or lower is better (False)
    metric_direction = {
        'silhouette_batch': False,  # Lower is better (less batch effect)
        'ilisi': True,              # Higher is better (more mixing)
        'kbet': True,               # Higher is better
        'graph_connectivity': True, # Higher is better
        'pcr': False,               # Lower is better
        'nmi': True,                # Higher is better
        'ari': True,                # Higher is better
        'silhouette_label': True,   # Higher is better
        'clisi': False,             # Lower is better (more pure)
        'isolated_labels': True,    # Higher is better
        'condition_asw': True,      # Higher is better (preserve conditions)
        'variance_preservation': True,  # Closer to 1.0 is better
        'deg_f1': True,             # Higher is better
        'effect_correlation': True, # Higher is better
    }

    # Get available columns
    available_batch = [c for c in batch_metrics if c in results.columns]
    available_bio = [c for c in bio_metrics if c in results.columns]
    available_cov = [c for c in cov_metrics if c in results.columns]

    all_metrics = available_batch + available_bio + available_cov

    if len(all_metrics) == 0:
        ax.text(0.5, 0.5, "No metrics to display", ha='center', va='center', fontsize=14)
        return fig

    # Prepare data
    methods = results['method'].values
    n_methods = len(methods)
    n_metrics = len(all_metrics)

    # Create table data
    cell_text = []
    cell_colors = []

    # Color maps
    cmap_good = plt.cm.Greens
    cmap_bad = plt.cm.Reds

    for _, row in results.iterrows():
        row_text = []
        row_colors = []
        for metric in all_metrics:
            val = row.get(metric, np.nan)
            if pd.isna(val):
                row_text.append('N/A')
                row_colors.append('#f0f0f0')
            else:
                # Format value
                if metric == 'variance_preservation':
                    row_text.append(f'{val*100:.1f}%')
                else:
                    row_text.append(f'{val:.3f}')

                # Color based on value (normalized 0-1)
                higher_better = metric_direction.get(metric, True)
                col_vals = results[metric].dropna()
                if len(col_vals) > 1:
                    vmin, vmax = col_vals.min(), col_vals.max()
                    if vmax > vmin:
                        norm_val = (val - vmin) / (vmax - vmin)
                    else:
                        norm_val = 0.5
                else:
                    norm_val = 0.5

                if higher_better:
                    color = cmap_good(0.2 + 0.6 * norm_val)
                else:
                    color = cmap_good(0.2 + 0.6 * (1 - norm_val))

                row_colors.append(color)

        cell_text.append(row_text)
        cell_colors.append(row_colors)

    # Create column labels with category headers
    col_labels = []
    for metric in all_metrics:
        # Shorten names
        short_names = {
            'silhouette_batch': 'S.Batch',
            'silhouette_label': 'S.Label',
            'graph_connectivity': 'Graph',
            'isolated_labels': 'Isolated',
            'condition_asw': 'Cond.ASW',
            'variance_preservation': 'VarPres',
            'deg_f1': 'DEG-F1',
            'effect_correlation': 'EffCorr',
        }
        col_labels.append(short_names.get(metric, metric.upper()))

    # Create table
    table = ax.table(
        cellText=cell_text,
        cellColours=cell_colors,
        rowLabels=methods,
        colLabels=col_labels,
        loc='center',
        cellLoc='center',
    )

    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.2, 1.8)

    # Style header row
    for j, key in enumerate(table.get_celld().keys()):
        cell = table.get_celld()[key]
        if key[0] == 0:  # Header row
            cell.set_text_props(weight='bold', color='white')
            # Color by category
            if j < len(available_batch):
                cell.set_facecolor('#2E86AB')  # Blue for batch
            elif j < len(available_batch) + len(available_bio):
                cell.set_facecolor('#A23B72')  # Purple for bio
            else:
                cell.set_facecolor('#F18F01')  # Orange for covariate
        if key[1] == -1:  # Row labels
            cell.set_text_props(weight='bold')
            cell.set_facecolor('#E8E8E8')

    # Add category headers
    if show_categories:
        # Calculate positions for category labels
        y_pos = 0.92
        x_start = 0.15

        # Batch correction header
        if len(available_batch) > 0:
            ax.text(
                x_start + len(available_batch) * 0.05,
                y_pos,
                'Batch Correction',
                ha='center', va='bottom',
                fontsize=11, fontweight='bold',
                color='#2E86AB',
                transform=ax.transAxes,
            )

        # Bio conservation header
        if len(available_bio) > 0:
            ax.text(
                x_start + len(available_batch) * 0.1 + len(available_bio) * 0.05,
                y_pos,
                'Bio Conservation',
                ha='center', va='bottom',
                fontsize=11, fontweight='bold',
                color='#A23B72',
                transform=ax.transAxes,
            )

        # Covariate conservation header
        if len(available_cov) > 0:
            ax.text(
                x_start + (len(available_batch) + len(available_bio)) * 0.1 + len(available_cov) * 0.05,
                y_pos,
                'Covariate Conservation',
                ha='center', va='bottom',
                fontsize=11, fontweight='bold',
                color='#F18F01',
                transform=ax.transAxes,
            )

    # Title
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)

    # Legend for directions
    legend_text = (
        "Colors: Darker green = better performance\n"
        "Batch: Lower S.Batch/PCR is better, Higher iLISI/KBET/Graph is better\n"
        "Bio: Higher NMI/ARI/S.Label is better, Lower cLISI is better\n"
        "Covariate: Higher is better (VarPres: 100% = perfect preservation)"
    )
    ax.text(
        0.5, 0.02, legend_text,
        ha='center', va='bottom',
        fontsize=8, style='italic',
        transform=ax.transAxes,
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
    )

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved to {save_path}")

    return fig


def plot_teacher_student_comparison(
    results: pd.DataFrame,
    teacher_suffix: str = '_Teacher',
    student_suffix: str = '_Student',
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (16, 12),
) -> plt.Figure:
    """Plot Teacher vs Student comparison as grouped bar charts.

    Parameters
    ----------
    results : pd.DataFrame
        Results DataFrame with Teacher and Student rows.
    teacher_suffix : str, default='_Teacher'
        Suffix identifying teacher rows.
    student_suffix : str, default='_Student'
        Suffix identifying student rows.
    save_path : str, optional
        Path to save figure.
    figsize : tuple, default=(16, 12)
        Figure size.

    Returns
    -------
    fig : matplotlib.Figure
        The figure object.
    """
    # Identify teacher and student pairs
    methods = results['method'].values
    teachers = [m for m in methods if teacher_suffix in m]
    base_names = [m.replace(teacher_suffix, '') for m in teachers]

    # Create 2x2 subplot layout
    fig, axes = plt.subplots(2, 2, figsize=figsize)

    # Define metric groups
    metric_groups = {
        'Batch Removal\n(lower is better)': ['silhouette_batch'],
        'Cell Type Preservation\n(higher is better)': ['silhouette_label', 'nmi'],
        'Covariate Preservation\n(Embedding Space)': ['condition_asw'],
        'Covariate Preservation\n(Expression Space)': ['variance_preservation'],
    }

    colors = {'Teacher': '#2E86AB', 'Student': '#E8505B'}

    for idx, (title, metrics) in enumerate(metric_groups.items()):
        ax = axes.flat[idx]

        # Get available metrics
        available = [m for m in metrics if m in results.columns]
        if not available:
            ax.text(0.5, 0.5, 'No data', ha='center', va='center')
            ax.set_title(title)
            continue

        metric = available[0]  # Use first available

        teacher_vals = []
        student_vals = []

        for base in base_names:
            teacher_name = f"{base}{teacher_suffix}"
            student_name = f"{base}{student_suffix}"

            t_row = results[results['method'] == teacher_name]
            s_row = results[results['method'] == student_name]

            if len(t_row) > 0:
                teacher_vals.append(t_row[metric].values[0])
            else:
                teacher_vals.append(np.nan)

            if len(s_row) > 0:
                student_vals.append(s_row[metric].values[0])
            else:
                student_vals.append(np.nan)

        x = np.arange(len(base_names))
        width = 0.35

        bars1 = ax.bar(x - width/2, teacher_vals, width, label='Teacher', color=colors['Teacher'])
        bars2 = ax.bar(x + width/2, student_vals, width, label='Student', color=colors['Student'])

        ax.set_ylabel(metric)
        ax.set_title(title, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(base_names, rotation=45, ha='right')
        ax.legend()

        # Add value labels
        for bar, val in zip(bars1, teacher_vals):
            if not np.isnan(val):
                ax.annotate(f'{val:.2f}',
                           xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                           xytext=(0, 3), textcoords='offset points',
                           ha='center', va='bottom', fontsize=8)

        for bar, val in zip(bars2, student_vals):
            if not np.isnan(val):
                ax.annotate(f'{val:.2f}',
                           xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                           xytext=(0, 3), textcoords='offset points',
                           ha='center', va='bottom', fontsize=8)

    fig.suptitle('scDistill: Teacher vs Student Comparison', fontsize=14, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved to {save_path}")

    return fig


def create_summary_figure(
    results: pd.DataFrame,
    expression_metrics: Optional[Dict[str, Dict[str, float]]] = None,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (16, 12),
) -> plt.Figure:
    """Create a comprehensive summary figure with all metrics.

    Parameters
    ----------
    results : pd.DataFrame
        Results DataFrame.
    expression_metrics : dict, optional
        Expression-level metrics for each method.
    save_path : str, optional
        Path to save figure.
    figsize : tuple, default=(16, 12)
        Figure size.

    Returns
    -------
    fig : matplotlib.Figure
        The figure object.
    """
    fig = plt.figure(figsize=figsize)

    # Create grid
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)

    # Panel 1: Batch correction comparison
    ax1 = fig.add_subplot(gs[0, 0])
    _plot_metric_bars(ax1, results, 'silhouette_batch',
                      'Batch Removal (Silhouette)', lower_better=True)

    # Panel 2: Bio conservation (NMI)
    ax2 = fig.add_subplot(gs[0, 1])
    _plot_metric_bars(ax2, results, 'nmi',
                      'Cell Type Preservation (NMI)', lower_better=False)

    # Panel 3: Bio conservation (ARI)
    ax3 = fig.add_subplot(gs[0, 2])
    _plot_metric_bars(ax3, results, 'ari',
                      'Cell Type Preservation (ARI)', lower_better=False)

    # Panel 4: Condition ASW
    ax4 = fig.add_subplot(gs[1, 0])
    _plot_metric_bars(ax4, results, 'condition_asw',
                      'Covariate Preservation (Condition ASW)', lower_better=False)

    # Panel 5: Variance preservation
    ax5 = fig.add_subplot(gs[1, 1])
    if 'variance_preservation' in results.columns:
        _plot_metric_bars(ax5, results, 'variance_preservation',
                          'Variance Preservation (%)', lower_better=False,
                          multiply=100)
    else:
        ax5.text(0.5, 0.5, 'N/A', ha='center', va='center')
        ax5.set_title('Variance Preservation')

    # Panel 6: DEG F1
    ax6 = fig.add_subplot(gs[1, 2])
    if 'deg_f1' in results.columns:
        _plot_metric_bars(ax6, results, 'deg_f1',
                          'DEG Overlap (F1 Score)', lower_better=False)
    else:
        ax6.text(0.5, 0.5, 'N/A', ha='center', va='center')
        ax6.set_title('DEG Overlap')

    fig.suptitle('scDistill Comprehensive Benchmark Results',
                 fontsize=14, fontweight='bold', y=1.02)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved to {save_path}")

    return fig


def _plot_metric_bars(
    ax: plt.Axes,
    results: pd.DataFrame,
    metric: str,
    title: str,
    lower_better: bool = False,
    multiply: float = 1.0,
):
    """Helper function to plot metric as bar chart."""
    if metric not in results.columns:
        ax.text(0.5, 0.5, 'N/A', ha='center', va='center')
        ax.set_title(title)
        return

    methods = results['method'].values
    values = results[metric].values * multiply

    # Color based on whether it's Teacher or Student
    colors = []
    for m in methods:
        if 'Teacher' in m or '_T' in m:
            colors.append('#2E86AB')  # Blue for teacher
        elif 'Student' in m or '_S' in m:
            colors.append('#E8505B')  # Red for student
        else:
            colors.append('#7C7C7C')  # Gray for others

    bars = ax.bar(range(len(methods)), values, color=colors)

    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(methods, rotation=45, ha='right', fontsize=8)
    ax.set_title(title, fontweight='bold')

    # Add value labels
    for bar, val in zip(bars, values):
        if not np.isnan(val):
            ax.annotate(f'{val:.2f}',
                       xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                       xytext=(0, 3), textcoords='offset points',
                       ha='center', va='bottom', fontsize=7)

    # Add legend
    teacher_patch = mpatches.Patch(color='#2E86AB', label='Teacher')
    student_patch = mpatches.Patch(color='#E8505B', label='Student')
    ax.legend(handles=[teacher_patch, student_patch], loc='upper right', fontsize=8)

    # Add "better" direction indicator
    direction = "lower is better" if lower_better else "higher is better"
    ax.text(0.02, 0.98, f"({direction})", transform=ax.transAxes,
            fontsize=7, va='top', style='italic', color='gray')
