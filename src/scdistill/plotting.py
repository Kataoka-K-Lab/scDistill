"""Visualization functions for single-cell RNA-seq data.

This module provides ggplot2-styled plotting functions for visualizing
gene expression and embeddings. All functions are designed to work with
AnnData objects directly, independent of any specific model.

Functions
---------
plot_gene_expression
    Plot gene expression against a covariate (discrete or continuous)
plot_gene_comparison
    Compare expression before and after correction
plot_umap
    Plot UMAP embeddings with annotations
plot_umap_comparison
    Compare UMAP embeddings before and after correction

Examples
--------
Basic usage with AnnData:

    >>> import scanpy as sc
    >>> from scdistill.plotting import plot_gene_expression, plot_umap_comparison
    >>>
    >>> adata = sc.read_h5ad('data.h5ad')
    >>>
    >>> # Plot gene expression by condition
    >>> plot_gene_expression(adata, gene='IL6', covariate_key='condition')
    >>>
    >>> # Compare UMAP before/after correction
    >>> plot_umap_comparison(
    ...     adata,
    ...     obsm_before='X_pca',
    ...     obsm_after='X_corrected',
    ...     color_by=['batch', 'cell_type']
    ... )
"""

import numpy as np
import pandas as pd
from typing import Optional, Union, List
from anndata import AnnData


# =============================================================================
# ggplot2 Style Utilities
# =============================================================================

def apply_ggplot_style(ax, title: Optional[str] = None):
    """Apply ggplot2-style theme to a matplotlib axes.

    Mimics the clean aesthetic of R's ggplot2 with:
    - Light gray background (#EBEBEB)
    - White grid lines
    - Minimal axis styling

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The axes to style
    title : str, optional
        Title to set on the axes
    """
    # Set background color (ggplot2's panel.background)
    ax.set_facecolor('#EBEBEB')

    # White grid lines (ggplot2's panel.grid.major)
    ax.grid(True, color='white', linewidth=1.0, zorder=0)
    ax.set_axisbelow(True)

    # Remove top and right spines
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#333333')
    ax.spines['bottom'].set_color('#333333')

    # Tick styling
    ax.tick_params(colors='#333333', which='both')

    # Title styling
    if title:
        ax.set_title(title, fontweight='bold', fontsize=12, color='#333333')


def get_ggplot_palette(n_colors: int = 8) -> List[str]:
    """Get ggplot2-style color palette.

    Returns colors similar to ggplot2's default discrete palette.

    Parameters
    ----------
    n_colors : int, default=8
        Number of colors to return

    Returns
    -------
    colors : list of str
        List of hex color codes
    """
    ggplot_colors = [
        '#F8766D',  # red
        '#00BA38',  # green
        '#619CFF',  # blue
        '#F564E3',  # magenta
        '#00BFC4',  # cyan
        '#B79F00',  # olive
        '#DE8C00',  # orange
        '#7CAE00',  # lime
    ]
    # Cycle if more colors needed
    if n_colors <= len(ggplot_colors):
        return ggplot_colors[:n_colors]
    else:
        return [ggplot_colors[i % len(ggplot_colors)] for i in range(n_colors)]


# =============================================================================
# Gene Expression Plotting
# =============================================================================

def plot_gene_expression(
    adata: AnnData,
    gene: str,
    covariate_key: str,
    layer: Optional[str] = None,
    use_raw: bool = False,
    ax=None,
    figsize: tuple = (8, 6),
    title: Optional[str] = None,
    ribbon_style: str = 'quantile',
    summary_stat: str = 'median',
    ci: float = 0.80,
    n_quantile_bands: int = 5,
    save: Optional[str] = None
):
    """Plot gene expression against a covariate.

    Automatically detects whether the covariate is discrete (categorical)
    or continuous (numeric) and creates appropriate visualization.

    For discrete covariates: Violin plots with overlaid points
    For continuous covariates: Line plots with quantile/CI ribbons

    Parameters
    ----------
    adata : AnnData
        Annotated data matrix
    gene : str
        Gene name to plot (must be in adata.var_names)
    covariate_key : str
        Column name in adata.obs containing the covariate
    layer : str, optional
        Layer to use for expression values. If None, uses adata.X
    use_raw : bool, default=False
        If True, use adata.raw for expression values
    ax : matplotlib.axes.Axes, optional
        Axes to plot on. If None, creates new figure
    figsize : tuple, default=(8, 6)
        Figure size if creating new figure
    title : str, optional
        Plot title. If None, auto-generated
    ribbon_style : str, default='quantile'
        For continuous covariates:
        - 'quantile': Gradient bands showing data distribution
        - 'ci': Single confidence interval band
        - 'regression': Simple regression with prediction band
    summary_stat : str, default='median'
        Central statistic: 'median' or 'mean'
    ci : float, default=0.80
        Confidence level for ribbons (e.g., 0.80 = 80%)
    n_quantile_bands : int, default=5
        Number of quantile bands for gradient style
    save : str, optional
        Path to save figure

    Returns
    -------
    ax : matplotlib.axes.Axes
        The axes with the plot

    Examples
    --------
    >>> # Discrete covariate
    >>> plot_gene_expression(adata, 'IL6', 'condition')

    >>> # Continuous covariate with quantile ribbons
    >>> plot_gene_expression(adata, 'CDKN1A', 'age', ribbon_style='quantile')

    >>> # Using a specific layer with CI ribbons
    >>> plot_gene_expression(adata, 'IL6', 'age', layer='corrected', ribbon_style='ci')
    """
    import matplotlib.pyplot as plt

    # Get expression values
    expression = _get_gene_expression(adata, gene, layer, use_raw)

    # Get covariate values
    if covariate_key not in adata.obs.columns:
        raise ValueError(f"Covariate '{covariate_key}' not found in adata.obs")
    covariate = adata.obs[covariate_key].values

    # Detect if covariate is discrete or continuous
    is_discrete = _is_discrete(covariate, adata.obs[covariate_key])

    # Create figure if needed
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)

    # Determine expression label
    if layer:
        expr_label = f"Expression ({layer})"
    elif use_raw:
        expr_label = "Expression (raw)"
    else:
        expr_label = "Expression"

    if is_discrete:
        _plot_discrete(ax, expression, covariate, gene, covariate_key,
                      expr_label, title)
    else:
        _plot_continuous(ax, expression, covariate, gene, covariate_key,
                        expr_label, title,
                        ribbon_style=ribbon_style,
                        summary_stat=summary_stat,
                        ci=ci,
                        n_quantile_bands=n_quantile_bands)

    if save:
        plt.savefig(save, dpi=150, bbox_inches='tight')
        print(f"Figure saved to {save}")

    return ax


def plot_genes_expression(
    adata: AnnData,
    genes: List[str],
    covariate_key: str,
    model=None,
    layer: Optional[str] = None,
    raw: bool = False,
    ncols: int = 3,
    figsize_per_panel: tuple = (5, 4),
    ribbon_style: str = 'quantile',
    summary_stat: str = 'median',
    ci: float = 0.80,
    n_quantile_bands: int = 5,
    correct_pvalue: bool = True,
    save: Optional[str] = None
):
    """Plot expression of multiple genes against a covariate.

    For efficient gene-specific decoding, provide a trained model.
    Only the specified genes will be decoded (not all genes).

    Parameters
    ----------
    adata : AnnData
        Annotated data matrix
    genes : list of str
        Gene names to plot
    covariate_key : str
        Column name in adata.obs containing the covariate
    model : Distiller, optional
        Trained scDistill/Distiller model. If provided, uses efficient
        gene-specific decoding to get corrected expression.
    layer : str, optional
        Layer to use for expression. Ignored if model is provided.
    raw : bool, default=False
        If True, plot raw (uncorrected) expression instead of corrected.
        When True, model parameter is ignored.
    ncols : int, default=3
        Number of columns in plot grid
    figsize_per_panel : tuple, default=(5, 4)
        Size of each panel
    ribbon_style : str, default='quantile'
        'quantile', 'ci', or 'regression'
    summary_stat : str, default='median'
        'median' or 'mean'
    ci : float, default=0.80
        Confidence level for ribbons
    n_quantile_bands : int, default=5
        Number of quantile bands
    correct_pvalue : bool, default=True
        Apply Bonferroni correction for multiple testing
    save : str, optional
        Path to save figure

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure object

    Examples
    --------
    >>> # Using model for efficient decoding (corrected expression)
    >>> from scdistill import scDistill
    >>> model = scDistill(adata)
    >>> model.train()
    >>> plot_genes_expression(adata, ['IL6', 'TNF', 'IL1B'], 'age', model=model)

    >>> # Plot raw (uncorrected) expression
    >>> plot_genes_expression(adata, ['IL6', 'TNF'], 'age', model=model, raw=True)

    >>> # Using a layer directly
    >>> plot_genes_expression(adata, ['IL6', 'TNF'], 'age', layer='corrected')
    """
    import matplotlib.pyplot as plt
    import math

    n_genes = len(genes)
    nrows = math.ceil(n_genes / ncols)
    figsize = (figsize_per_panel[0] * ncols, figsize_per_panel[1] * nrows)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    axes = axes.flatten()

    # Get covariate
    if covariate_key not in adata.obs.columns:
        raise ValueError(f"Covariate '{covariate_key}' not in adata.obs")
    covariate = adata.obs[covariate_key].values
    is_discrete = _is_discrete(covariate, adata.obs[covariate_key])

    # Get expression: raw vs corrected
    if raw:
        # Use raw (uncorrected) expression from adata.X
        expr_matrix = np.column_stack([
            _get_gene_expression(adata, g, layer=None) for g in genes
        ])
        gene_names = genes
        expr_label = "Raw Expression"
    elif model is not None:
        # Efficient gene-specific decoding (corrected)
        expr_matrix = model.get_normalized_expression(gene_list=genes)
        gene_names = model.get_gene_names(gene_list=genes)
        expr_label = "Corrected Expression"
    elif layer is not None:
        expr_matrix = np.column_stack([
            _get_gene_expression(adata, g, layer) for g in genes
        ])
        gene_names = genes
        expr_label = f"Expression ({layer})"
    else:
        expr_matrix = np.column_stack([
            _get_gene_expression(adata, g, None) for g in genes
        ])
        gene_names = genes
        expr_label = "Expression"

    # Number of tests for Bonferroni correction
    n_tests = n_genes if correct_pvalue else 1

    # Plot each gene
    for i, (gene, ax) in enumerate(zip(gene_names, axes[:n_genes])):
        expression = expr_matrix[:, i]

        if is_discrete:
            _plot_discrete(ax, expression, covariate, gene, covariate_key,
                          expr_label, title=gene, n_tests=n_tests)
        else:
            _plot_continuous(ax, expression, covariate, gene, covariate_key,
                            expr_label, title=gene,
                            ribbon_style=ribbon_style,
                            summary_stat=summary_stat,
                            ci=ci,
                            n_quantile_bands=n_quantile_bands,
                            n_tests=n_tests)

    # Hide unused axes
    for i in range(n_genes, len(axes)):
        axes[i].set_visible(False)

    plt.tight_layout()

    if save:
        plt.savefig(save, dpi=150, bbox_inches='tight')
        print(f"Figure saved to {save}")

    return fig


def plot_gene_comparison(
    adata: AnnData,
    gene: str,
    covariate_key: str,
    layer_before: Optional[str] = None,
    layer_after: str = 'corrected',
    figsize: tuple = (14, 5),
    save: Optional[str] = None
):
    """Compare gene expression before and after correction.

    Creates side-by-side plots showing gene expression against a covariate,
    comparing original and corrected expression.

    Parameters
    ----------
    adata : AnnData
        Annotated data matrix
    gene : str
        Gene name to plot
    covariate_key : str
        Column name in adata.obs containing the covariate
    layer_before : str, optional
        Layer for "before" expression. If None, uses adata.X
    layer_after : str, default='corrected'
        Layer for "after" expression
    figsize : tuple, default=(14, 5)
        Figure size
    save : str, optional
        Path to save figure

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure object

    Examples
    --------
    >>> # Compare original vs corrected
    >>> plot_gene_comparison(adata, 'IL6', 'condition',
    ...                      layer_before=None, layer_after='corrected')
    """
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # Before
    before_title = f"{gene} - {'Original' if layer_before is None else layer_before}"
    plot_gene_expression(
        adata, gene, covariate_key,
        layer=layer_before, ax=axes[0], title=before_title
    )

    # After
    after_title = f"{gene} - {layer_after}"
    plot_gene_expression(
        adata, gene, covariate_key,
        layer=layer_after, ax=axes[1], title=after_title
    )

    plt.tight_layout()

    if save:
        plt.savefig(save, dpi=150, bbox_inches='tight')
        print(f"Figure saved to {save}")

    return fig


def _get_gene_expression(
    adata: AnnData,
    gene: str,
    layer: Optional[str] = None,
    use_raw: bool = False
) -> np.ndarray:
    """Get expression values for a gene."""
    # Determine data source
    if use_raw and adata.raw is not None:
        data = adata.raw
    else:
        data = adata

    # Check gene exists
    if gene not in data.var_names:
        raise ValueError(f"Gene '{gene}' not found. Available: {data.var_names[:5].tolist()}...")

    # Get expression
    if layer is not None:
        if layer not in adata.layers:
            raise ValueError(f"Layer '{layer}' not found. Available: {list(adata.layers.keys())}")
        X = adata.layers[layer]
    else:
        X = data.X

    gene_idx = np.where(data.var_names == gene)[0][0]

    if hasattr(X, 'toarray'):
        expression = X[:, gene_idx].toarray().flatten()
    else:
        expression = X[:, gene_idx].flatten()

    return expression


def _is_discrete(values: np.ndarray, series: pd.Series) -> bool:
    """Determine if values are discrete/categorical."""
    return (
        isinstance(values[0], str) or
        pd.api.types.is_categorical_dtype(series) or
        len(np.unique(values)) <= 10
    )


def _plot_discrete(
    ax,
    expression: np.ndarray,
    covariate: np.ndarray,
    gene: str,
    covariate_key: str,
    expr_label: str,
    title: Optional[str],
    n_tests: int = 1
):
    """Plot gene expression for discrete covariate (ggplot2 style).

    Parameters
    ----------
    n_tests : int, default=1
        Number of tests for Bonferroni correction. If > 1, displays
        both raw and corrected p-values.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    # Create DataFrame
    df = pd.DataFrame({
        'Expression': expression,
        covariate_key: covariate
    })

    # Get colors
    categories = df[covariate_key].unique()
    n_cats = len(categories)
    colors = get_ggplot_palette(n_cats)

    # Violin plot
    sns.violinplot(
        data=df, x=covariate_key, y='Expression',
        palette=colors, ax=ax, inner=None, linewidth=0.5
    )

    # Overlay points
    sns.stripplot(
        data=df, x=covariate_key, y='Expression',
        color='#333333', alpha=0.4, size=2, ax=ax, zorder=10
    )

    # Mean markers
    means = df.groupby(covariate_key)['Expression'].mean()
    for i, cat in enumerate(categories):
        ax.scatter(i, means[cat], color='black', s=60, zorder=15,
                  marker='D', edgecolors='white', linewidths=1)

    ax.set_ylabel(expr_label, fontsize=11, color='#333333')
    ax.set_xlabel(covariate_key.capitalize(), fontsize=11, color='#333333')

    # Apply style
    if title is None:
        title = f"{gene} Expression by {covariate_key.capitalize()}"
    apply_ggplot_style(ax, title)

    # Statistics for 2 groups
    groups = [df[df[covariate_key] == cat]['Expression'].values for cat in categories]
    if len(groups) == 2:
        from scipy.stats import mannwhitneyu
        stat, pval = mannwhitneyu(groups[0], groups[1], alternative='two-sided')

        # Bonferroni correction
        pval_corrected = min(pval * n_tests, 1.0)

        if n_tests > 1:
            pval_text = f'p = {pval_corrected:.2e}\n(Bonferroni, n={n_tests})'
        else:
            pval_text = f'p = {pval:.2e}'

        ax.annotate(pval_text,
                   xy=(0.5, 0.98), xycoords='axes fraction',
                   ha='center', va='top', fontsize=9, color='#333333',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                            edgecolor='#CCCCCC', alpha=0.9))


def _plot_continuous(
    ax,
    expression: np.ndarray,
    covariate: np.ndarray,
    gene: str,
    covariate_key: str,
    expr_label: str,
    title: Optional[str],
    ribbon_style: str = 'quantile',
    summary_stat: str = 'median',
    ci: float = 0.80,
    n_quantile_bands: int = 5,
    line_color: str = '#F8766D',
    cmap_name: str = 'viridis',
    n_tests: int = 1
):
    """Plot gene expression for continuous covariate (ggplot2 style).

    Parameters
    ----------
    ribbon_style : str, default='quantile'
        Style of ribbon: 'quantile' (gradient bands), 'ci' (confidence interval),
        or 'regression' (simple regression band)
    summary_stat : str, default='median'
        Central statistic: 'median' or 'mean'
    ci : float, default=0.80
        Confidence level for ribbons
    n_quantile_bands : int, default=5
        Number of quantile bands for gradient style
    n_tests : int, default=1
        Number of tests for Bonferroni correction
    """
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    from scipy.stats import pearsonr

    point_color = '#619CFF'

    # Group by unique covariate values and compute statistics
    unique_x = np.sort(np.unique(covariate))
    alpha = 1 - ci
    q_low, q_high = alpha / 2, 1 - alpha / 2

    central, low, high = [], [], []
    band_probs = np.linspace(q_low, 0.5, n_quantile_bands, endpoint=False)

    if ribbon_style == 'quantile':
        lower_grid = np.empty((n_quantile_bands, unique_x.size))
        upper_grid = np.empty_like(lower_grid)

    for j, xv in enumerate(unique_x):
        subset = expression[covariate == xv]
        if subset.size > 0:
            cen = np.median(subset) if summary_stat == 'median' else np.mean(subset)
            lo, hi = np.quantile(subset, [q_low, q_high])

            if ribbon_style == 'quantile':
                for b, p in enumerate(band_probs):
                    lower_grid[b, j], upper_grid[b, j] = np.quantile(subset, [p, 1 - p])
        else:
            cen = lo = hi = np.nan
            if ribbon_style == 'quantile':
                lower_grid[:, j] = upper_grid[:, j] = np.nan

        central.append(cen)
        low.append(lo)
        high.append(hi)

    central = np.array(central)
    low = np.array(low)
    high = np.array(high)

    # Draw ribbons
    if ribbon_style == 'quantile':
        cmap = mpl.cm.get_cmap(cmap_name, 2 * n_quantile_bands + 1)
        for b in range(n_quantile_bands - 1, -1, -1):
            ax.fill_between(unique_x, lower_grid[b], upper_grid[b],
                          color=cmap(b + n_quantile_bands + 1), alpha=0.70, zorder=1 + b)
    elif ribbon_style == 'ci':
        ax.fill_between(unique_x, low, high, alpha=0.30, color='grey', zorder=1)
    else:  # regression
        z = np.polyfit(covariate, expression, 1)
        p = np.poly1d(z)
        x_line = np.linspace(covariate.min(), covariate.max(), 100)
        y_line = p(x_line)
        residuals = expression - p(covariate)
        se = np.std(residuals)
        ax.fill_between(x_line, y_line - 1.96*se, y_line + 1.96*se,
                       color=line_color, alpha=0.15, zorder=3)
        ax.plot(x_line, y_line, color=line_color, linewidth=2, zorder=10)

    # Central line (for quantile/ci styles)
    if ribbon_style in ('quantile', 'ci'):
        ax.plot(unique_x, central, color=line_color, linewidth=2.5, zorder=5,
               path_effects=[plt.matplotlib.patheffects.withStroke(linewidth=4, foreground='white')])
        ax.scatter(unique_x, central, s=40, color=line_color, zorder=6,
                  edgecolors='white', linewidths=1)

    # Correlations
    r_pearson, p_pearson = pearsonr(covariate, expression)

    # Bonferroni correction
    p_corrected = min(p_pearson * n_tests, 1.0)

    ax.set_xlabel(covariate_key.capitalize(), fontsize=11, color='#333333')
    ax.set_ylabel(expr_label, fontsize=11, color='#333333')

    if title is None:
        title = f"{gene} Expression vs {covariate_key.capitalize()}"
    apply_ggplot_style(ax, title)

    # Annotation
    stat_label = summary_stat.capitalize()
    if n_tests > 1:
        pval_text = f'r = {r_pearson:.3f}, p = {p_corrected:.2e}\n({stat_label}, {int(ci*100)}% CI, Bonferroni n={n_tests})'
    else:
        pval_text = f'r = {r_pearson:.3f}, p = {p_pearson:.2e}\n({stat_label}, {int(ci*100)}% CI)'

    ax.annotate(pval_text,
               xy=(0.02, 0.98), xycoords='axes fraction',
               ha='left', va='top', fontsize=9, color='#333333',
               bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                        edgecolor='#CCCCCC', alpha=0.9))


# =============================================================================
# UMAP Plotting
# =============================================================================

def plot_umap(
    adata: AnnData,
    color_by: Union[str, List[str]],
    obsm_key: str = 'X_umap',
    compute_umap: bool = False,
    use_rep: Optional[str] = None,
    n_neighbors: int = 15,
    min_dist: float = 0.5,
    point_size: float = 10,
    ncols: int = 3,
    figsize_per_panel: tuple = (4, 4),
    save: Optional[str] = None
):
    """Plot UMAP embeddings colored by annotations.

    Parameters
    ----------
    adata : AnnData
        Annotated data matrix
    color_by : str or list of str
        Column names in adata.obs to color by
    obsm_key : str, default='X_umap'
        Key in adata.obsm containing UMAP coordinates
    compute_umap : bool, default=False
        If True, compute UMAP if not present
    use_rep : str, optional
        Representation to use for UMAP computation (e.g., 'X_pca')
    n_neighbors : int, default=15
        Number of neighbors for UMAP
    min_dist : float, default=0.5
        Minimum distance for UMAP
    point_size : float, default=10
        Size of points
    ncols : int, default=3
        Number of columns in plot grid
    figsize_per_panel : tuple, default=(4, 4)
        Size of each panel
    save : str, optional
        Path to save figure

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure object

    Examples
    --------
    >>> # Plot existing UMAP
    >>> plot_umap(adata, color_by=['batch', 'cell_type'])

    >>> # Compute and plot UMAP from corrected embedding
    >>> plot_umap(adata, color_by='cell_type',
    ...           compute_umap=True, use_rep='X_corrected')
    """
    import matplotlib.pyplot as plt

    if isinstance(color_by, str):
        color_by = [color_by]

    # Get or compute UMAP
    if obsm_key not in adata.obsm:
        if compute_umap:
            coords = _compute_umap(adata, use_rep, n_neighbors, min_dist)
        else:
            raise ValueError(f"'{obsm_key}' not found. Set compute_umap=True or provide use_rep")
    else:
        coords = adata.obsm[obsm_key]

    # Create figure
    n_plots = len(color_by)
    nrows = (n_plots + ncols - 1) // ncols
    figsize = (figsize_per_panel[0] * ncols, figsize_per_panel[1] * nrows)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    axes = axes.flatten()

    for i, col in enumerate(color_by):
        if col not in adata.obs.columns:
            raise ValueError(f"Column '{col}' not found in adata.obs")

        values = adata.obs[col].values
        is_categorical = _is_discrete(values, adata.obs[col])

        _plot_umap_single(
            ax=axes[i],
            coords=coords,
            values=values,
            is_categorical=is_categorical,
            title=col,
            point_size=point_size
        )

    # Hide unused axes
    for i in range(n_plots, len(axes)):
        axes[i].set_visible(False)

    plt.tight_layout()

    if save:
        plt.savefig(save, dpi=150, bbox_inches='tight')
        print(f"Figure saved to {save}")

    return fig


def plot_umap_comparison(
    adata: AnnData,
    color_by: Union[str, List[str]],
    obsm_before: str = 'X_pca',
    obsm_after: str = 'X_corrected',
    n_neighbors: int = 15,
    min_dist: float = 0.5,
    point_size: float = 10,
    figsize: Optional[tuple] = None,
    save: Optional[str] = None
):
    """Compare UMAP embeddings before and after correction.

    Creates a grid of UMAP plots:
    - Columns: Before correction vs After correction
    - Rows: Different color annotations

    Parameters
    ----------
    adata : AnnData
        Annotated data matrix
    color_by : str or list of str
        Column names in adata.obs to color by
    obsm_before : str, default='X_pca'
        Key in adata.obsm for "before" embeddings
    obsm_after : str, default='X_corrected'
        Key in adata.obsm for "after" embeddings
    n_neighbors : int, default=15
        Number of neighbors for UMAP
    min_dist : float, default=0.5
        Minimum distance for UMAP
    point_size : float, default=10
        Size of points
    figsize : tuple, optional
        Figure size. If None, auto-calculated
    save : str, optional
        Path to save figure

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure object

    Examples
    --------
    >>> # Compare PCA vs corrected embeddings
    >>> plot_umap_comparison(
    ...     adata,
    ...     color_by=['batch', 'cell_type', 'condition'],
    ...     obsm_before='X_pca',
    ...     obsm_after='X_corrected'
    ... )
    """
    import matplotlib.pyplot as plt
    from umap import UMAP

    if isinstance(color_by, str):
        color_by = [color_by]

    # Validate
    for key in [obsm_before, obsm_after]:
        if key not in adata.obsm:
            raise ValueError(f"'{key}' not found in adata.obsm")

    n_rows = len(color_by)
    n_cols = 2

    if figsize is None:
        figsize = (5 * n_cols, 4 * n_rows)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    if n_rows == 1:
        axes = axes.reshape(1, -1)

    # Compute UMAPs
    umap_before = UMAP(n_neighbors=n_neighbors, min_dist=min_dist,
                      random_state=42).fit_transform(adata.obsm[obsm_before])
    umap_after = UMAP(n_neighbors=n_neighbors, min_dist=min_dist,
                     random_state=42).fit_transform(adata.obsm[obsm_after])

    # Plot
    for row_idx, col in enumerate(color_by):
        values = adata.obs[col].values
        is_categorical = _is_discrete(values, adata.obs[col])

        _plot_umap_single(
            ax=axes[row_idx, 0],
            coords=umap_before,
            values=values,
            is_categorical=is_categorical,
            title=f"Before\n{col}",
            point_size=point_size
        )

        _plot_umap_single(
            ax=axes[row_idx, 1],
            coords=umap_after,
            values=values,
            is_categorical=is_categorical,
            title=f"After\n{col}",
            point_size=point_size
        )

    plt.tight_layout()

    if save:
        plt.savefig(save, dpi=150, bbox_inches='tight')
        print(f"Figure saved to {save}")

    return fig


def plot_umap_genes(
    adata: AnnData,
    genes: Union[str, List[str]],
    obsm_key: str = 'X_umap',
    layer: Optional[str] = None,
    compute_umap: bool = False,
    use_rep: Optional[str] = None,
    n_neighbors: int = 15,
    min_dist: float = 0.5,
    point_size: float = 10,
    ncols: int = 3,
    figsize_per_panel: tuple = (4, 4),
    save: Optional[str] = None
):
    """Plot gene expression on UMAP.

    Parameters
    ----------
    adata : AnnData
        Annotated data matrix
    genes : str or list of str
        Gene names to plot
    obsm_key : str, default='X_umap'
        Key in adata.obsm containing UMAP coordinates
    layer : str, optional
        Layer to use for expression. If None, uses adata.X
    compute_umap : bool, default=False
        If True, compute UMAP if not present
    use_rep : str, optional
        Representation for UMAP computation
    n_neighbors : int, default=15
        Number of neighbors for UMAP
    min_dist : float, default=0.5
        Minimum distance for UMAP
    point_size : float, default=10
        Size of points
    ncols : int, default=3
        Number of columns
    figsize_per_panel : tuple, default=(4, 4)
        Size per panel
    save : str, optional
        Path to save figure

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure object
    """
    import matplotlib.pyplot as plt

    if isinstance(genes, str):
        genes = [genes]

    # Get or compute UMAP
    if obsm_key not in adata.obsm:
        if compute_umap:
            coords = _compute_umap(adata, use_rep, n_neighbors, min_dist)
        else:
            raise ValueError(f"'{obsm_key}' not found")
    else:
        coords = adata.obsm[obsm_key]

    # Create figure
    n_plots = len(genes)
    nrows = (n_plots + ncols - 1) // ncols
    figsize = (figsize_per_panel[0] * ncols, figsize_per_panel[1] * nrows)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    axes = axes.flatten()

    for i, gene in enumerate(genes):
        expression = _get_gene_expression(adata, gene, layer)
        _plot_umap_single(
            ax=axes[i],
            coords=coords,
            values=expression,
            is_categorical=False,
            title=gene,
            point_size=point_size
        )

    for i in range(n_plots, len(axes)):
        axes[i].set_visible(False)

    plt.tight_layout()

    if save:
        plt.savefig(save, dpi=150, bbox_inches='tight')
        print(f"Figure saved to {save}")

    return fig


def _compute_umap(
    adata: AnnData,
    use_rep: Optional[str],
    n_neighbors: int,
    min_dist: float
) -> np.ndarray:
    """Compute UMAP coordinates."""
    from umap import UMAP

    if use_rep is None:
        if 'X_pca' in adata.obsm:
            X = adata.obsm['X_pca']
        else:
            raise ValueError("Specify use_rep or compute PCA first")
    else:
        if use_rep not in adata.obsm:
            raise ValueError(f"'{use_rep}' not found in adata.obsm")
        X = adata.obsm[use_rep]

    umap = UMAP(n_neighbors=n_neighbors, min_dist=min_dist, random_state=42)
    return umap.fit_transform(X)


def _plot_umap_single(
    ax,
    coords: np.ndarray,
    values: np.ndarray,
    is_categorical: bool,
    title: str,
    point_size: float,
    show_legend: bool = True
):
    """Plot single UMAP panel (ggplot2 style)."""
    import matplotlib.pyplot as plt

    if is_categorical:
        categories = np.unique(values)
        n_cats = len(categories)
        colors = get_ggplot_palette(n_cats)
        color_map = {cat: colors[i % len(colors)] for i, cat in enumerate(categories)}

        for cat in categories:
            mask = values == cat
            ax.scatter(
                coords[mask, 0], coords[mask, 1],
                c=color_map[cat], s=point_size, alpha=0.7,
                label=str(cat), edgecolors='white', linewidths=0.2, zorder=5
            )

        if show_legend and n_cats <= 10:
            legend = ax.legend(
                loc='upper right', framealpha=0.9, fontsize=8,
                markerscale=1.5, frameon=True, facecolor='white',
                edgecolor='#CCCCCC'
            )
            legend.get_frame().set_linewidth(0.5)
    else:
        scatter = ax.scatter(
            coords[:, 0], coords[:, 1],
            c=values.astype(float), s=point_size, alpha=0.7,
            cmap='viridis', edgecolors='white', linewidths=0.2, zorder=5
        )
        cbar = plt.colorbar(scatter, ax=ax, shrink=0.6, pad=0.02)
        cbar.ax.tick_params(labelsize=8)

    ax.set_xlabel('UMAP1', fontsize=10, color='#333333')
    ax.set_ylabel('UMAP2', fontsize=10, color='#333333')

    apply_ggplot_style(ax, title)
    ax.grid(False)  # No grid for UMAP
