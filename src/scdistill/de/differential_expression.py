"""Differential Expression Analysis.

This module provides two DE analysis methods:

1. **pseudobulk** (default): Sample-level pseudobulk DE analysis with proper
   statistical testing. Groups cells by sample (biological replicate) and
   performs statistical tests at sample level. Recommended for most use cases.

2. **bayesian**: Bayesian DE detection using MC Dropout.
   Not recommended due to inflated significance with large cell numbers.

Example
-------
>>> # Using pseudobulk (default, recommended)
>>> de_results = model.differential_expression(
...     groupby="condition",
...     group1="treated",
...     group2="control",
...     sample_key="patient_id",
... )

>>> # With custom pseudobulk config
>>> from scdistill.de import PseudobulkConfig
>>> de_results = model.differential_expression(
...     groupby="condition",
...     sample_key="patient_id",
...     how=PseudobulkConfig(method='deseq2', min_cells_per_sample=20),
... )

References
----------
- DESeq2: Anders & Huber (2010)
- scVI differential expression guide
"""

import logging
import warnings
from dataclasses import dataclass, field
from typing import Optional, Literal, Union

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind, false_discovery_control, ranksums

logger = logging.getLogger(__name__)


# =============================================================================
# Configuration Classes
# =============================================================================

@dataclass
class PseudobulkConfig:
    """Configuration for pseudobulk DE analysis.

    Parameters
    ----------
    method : str, default='wilcox'
        Statistical test method:
        - 'wilcox': Wilcoxon rank-sum test (robust, non-parametric)
        - 'ttest': Student's t-test (parametric)
        - 'deseq2': DESeq2-style negative binomial test (requires pydeseq2)
    min_cells_per_sample : int, default=10
        Minimum cells required per sample to include in analysis.
    center_lfc : bool, default=False
        If True, center LFC values by subtracting the median LFC
        of non-significant genes.
    """
    method: Literal['wilcox', 'ttest', 'deseq2'] = 'wilcox'
    min_cells_per_sample: int = 10
    center_lfc: bool = False


@dataclass
class BayesianConfig:
    """Configuration for Bayesian DE analysis (legacy, not recommended).

    Parameters
    ----------
    n_samples : int, default=100
        Number of MC Dropout samples.
    delta : float, optional
        LFC threshold for DE probability calculation.
        If None, auto-estimated.
    use_data_variance : bool, default=True
        If True, incorporate cell-level variance into uncertainty.

    Warning
    -------
    Bayesian DE is not recommended for single-cell data due to
    inflated significance with large cell numbers.
    """
    n_samples: int = 100
    delta: Optional[float] = None
    use_data_variance: bool = True


# =============================================================================
# Main API Function
# =============================================================================

def differential_expression(
    X_corrected: np.ndarray,
    idx1: np.ndarray,
    idx2: np.ndarray,
    gene_names: np.ndarray,
    sample_labels: Optional[np.ndarray] = None,
    how: Optional[Union[PseudobulkConfig, BayesianConfig]] = None,
    fdr_threshold: float = 0.05,
    lfc_threshold: Union[float, Literal['auto']] = 'auto',
) -> pd.DataFrame:
    """Perform differential expression analysis.

    Parameters
    ----------
    X_corrected : np.ndarray
        Batch-corrected expression matrix (n_cells, n_genes).
        Should be in log scale (e.g., log2(CPM+1) or log1p).
    idx1 : np.ndarray
        Boolean mask or indices for group 1 cells (reference group).
    idx2 : np.ndarray
        Boolean mask or indices for group 2 cells (comparison group).
    gene_names : np.ndarray
        Gene names array (n_genes,).
    sample_labels : np.ndarray, optional
        Sample ID for each cell (n_cells,). Required for pseudobulk method.
        Used to group cells into biological replicates.
    how : PseudobulkConfig or BayesianConfig, optional
        DE method configuration. If None, uses PseudobulkConfig() (default).
        - PseudobulkConfig: Sample-level pseudobulk analysis (recommended)
        - BayesianConfig: MC Dropout-based Bayesian analysis (legacy)
    fdr_threshold : float, default=0.05
        FDR threshold for calling DE genes.
    lfc_threshold : float or 'auto', default='auto'
        Minimum |LFC| to consider as DE.
        - 'auto': Dynamically determine based on null gene distribution
        - float: Fixed threshold value

    Returns
    -------
    results : pd.DataFrame
        DE results sorted by |LFC| descending. Columns:
        - gene: Gene name
        - lfc: Log2 fold-change (group1 / group2)
        - lfc_std: Standard deviation of LFC
        - pval: P-value (pseudobulk) or proba_de (bayesian)
        - fdr: FDR-corrected p-value
        - is_de: Boolean DE call
        - direction: 'up' (group1 > group2) or 'down' (group1 < group2)

    Notes
    -----
    LFC Convention:
        LFC = log2(group1 / group2)
        - Positive LFC: higher in group1
        - Negative LFC: higher in group2 (lower in group1)

    Examples
    --------
    >>> # Default pseudobulk analysis
    >>> results = differential_expression(
    ...     X_corrected=X,
    ...     idx1=healthy_mask,
    ...     idx2=disease_mask,
    ...     gene_names=genes,
    ...     sample_labels=samples,
    ... )

    >>> # Custom pseudobulk with DESeq2
    >>> results = differential_expression(
    ...     X_corrected=X,
    ...     idx1=healthy_mask,
    ...     idx2=disease_mask,
    ...     gene_names=genes,
    ...     sample_labels=samples,
    ...     how=PseudobulkConfig(method='deseq2'),
    ... )
    """
    # Default to pseudobulk
    if how is None:
        how = PseudobulkConfig()

    # Dispatch to appropriate method
    if isinstance(how, PseudobulkConfig):
        if sample_labels is None:
            raise ValueError(
                "sample_labels is required for pseudobulk DE analysis. "
                "Provide the sample/donor ID for each cell."
            )
        return _differential_expression_pseudobulk(
            X_corrected=X_corrected,
            idx1=idx1,
            idx2=idx2,
            sample_labels=sample_labels,
            gene_names=gene_names,
            fdr_threshold=fdr_threshold,
            lfc_threshold=lfc_threshold,
            config=how,
        )

    elif isinstance(how, BayesianConfig):
        warnings.warn(
            "BayesianConfig is not recommended for single-cell DE due to "
            "inflated significance with large N. Use PseudobulkConfig instead.",
            UserWarning
        )
        return _differential_expression_bayesian(
            X_corrected=X_corrected,
            idx1=idx1,
            idx2=idx2,
            gene_names=gene_names,
            fdr_threshold=fdr_threshold,
            lfc_threshold=lfc_threshold,
            config=how,
        )

    else:
        raise ValueError(
            f"how must be PseudobulkConfig, BayesianConfig, or None. "
            f"Got {type(how).__name__}"
        )


# =============================================================================
# Internal Implementation: Pseudobulk
# =============================================================================

def _differential_expression_pseudobulk(
    X_corrected: np.ndarray,
    idx1: np.ndarray,
    idx2: np.ndarray,
    sample_labels: np.ndarray,
    gene_names: np.ndarray,
    fdr_threshold: float,
    lfc_threshold: Union[float, Literal['auto']],
    config: PseudobulkConfig,
) -> pd.DataFrame:
    """Internal: Sample-level pseudobulk DE analysis."""
    n_genes = X_corrected.shape[1]

    # Convert to boolean masks if needed
    if idx1.dtype != bool:
        mask1 = np.zeros(len(sample_labels), dtype=bool)
        mask1[idx1] = True
        idx1 = mask1
    if idx2.dtype != bool:
        mask2 = np.zeros(len(sample_labels), dtype=bool)
        mask2[idx2] = True
        idx2 = mask2

    # Find samples with enough cells in each group
    unique_samples = np.unique(sample_labels)
    samples_group1 = []
    samples_group2 = []

    for sample in unique_samples:
        sample_mask = sample_labels == sample
        n_cells_g1 = np.sum(sample_mask & idx1)
        n_cells_g2 = np.sum(sample_mask & idx2)

        if n_cells_g1 >= config.min_cells_per_sample:
            samples_group1.append(sample)
        if n_cells_g2 >= config.min_cells_per_sample:
            samples_group2.append(sample)

    n_samples_g1 = len(samples_group1)
    n_samples_g2 = len(samples_group2)

    logger.info("=" * 70)
    logger.info("DIFFERENTIAL EXPRESSION (Pseudobulk)")
    logger.info("=" * 70)
    logger.info(f"  Group 1: {n_samples_g1} samples (min {config.min_cells_per_sample} cells)")
    logger.info(f"  Group 2: {n_samples_g2} samples (min {config.min_cells_per_sample} cells)")

    if n_samples_g1 < 2 or n_samples_g2 < 2:
        raise ValueError(
            f"Insufficient samples for DE. Group 1: {n_samples_g1}, Group 2: {n_samples_g2}. "
            f"Need at least 2 samples per group."
        )

    # Fall back to t-test if too few samples for Wilcoxon
    method = config.method
    if (n_samples_g1 < 3 or n_samples_g2 < 3) and method == 'wilcox':
        logger.warning("  <3 samples per group, falling back to t-test")
        method = 'ttest'

    # Compute pseudobulk per sample
    def compute_pseudobulk(samples, group_mask):
        pseudobulk = []
        for sample in samples:
            mask = (sample_labels == sample) & group_mask
            if mask.sum() > 0:
                counts = np.expm1(X_corrected[mask])  # Convert from log1p
                pseudobulk.append(counts.mean(axis=0))
        return np.array(pseudobulk)

    logger.info("  Computing pseudobulk...")
    pb_g1 = compute_pseudobulk(samples_group1, idx1)
    pb_g2 = compute_pseudobulk(samples_group2, idx2)

    # Compute LFC: log2(group1 / group2)
    eps = 1.0
    mean_g1 = pb_g1.mean(axis=0)
    mean_g2 = pb_g2.mean(axis=0)
    lfc = np.log2((mean_g1 + eps) / (mean_g2 + eps))

    # LFC std
    sample_lfc_g1 = np.log2(pb_g1 + eps)
    sample_lfc_g2 = np.log2(pb_g2 + eps)
    lfc_std = np.sqrt(
        np.var(sample_lfc_g2.mean(axis=0) - sample_lfc_g1, axis=0) / n_samples_g1 +
        np.var(sample_lfc_g2 - sample_lfc_g1.mean(axis=0), axis=0) / n_samples_g2
    )

    # P-values
    logger.info(f"  Computing p-values (method={method})...")
    pvals = np.ones(n_genes)

    if method == 'wilcox':
        for g in range(n_genes):
            try:
                _, pvals[g] = ranksums(pb_g1[:, g], pb_g2[:, g])
            except Exception:
                pass

    elif method == 'ttest':
        for g in range(n_genes):
            try:
                _, pvals[g] = ttest_ind(pb_g1[:, g], pb_g2[:, g])
            except Exception:
                pass

    elif method == 'deseq2':
        pvals, lfc = _run_deseq2(pb_g1, pb_g2, gene_names, n_samples_g1, n_samples_g2)

    # Handle NaN
    pvals = np.nan_to_num(pvals, nan=1.0)

    # FDR correction
    try:
        fdr = false_discovery_control(pvals, method='bh')
    except Exception:
        fdr = _bh_correction(pvals)

    # LFC centering
    if config.center_lfc:
        null_mask = fdr >= 0.5
        if null_mask.sum() > 10:
            offset = np.median(lfc[null_mask])
            lfc = lfc - offset
            logger.info(f"  LFC centering: offset = {offset:.4f}")

    # Determine LFC threshold
    if lfc_threshold == 'auto':
        null_mask = fdr >= 0.5
        if null_mask.sum() > 10:
            lfc_threshold_used = max(np.percentile(np.abs(lfc[null_mask]), 95), 0.1)
            logger.info(f"  Auto LFC threshold: {lfc_threshold_used:.4f}")
        else:
            lfc_threshold_used = 0.25
    else:
        lfc_threshold_used = lfc_threshold

    # DE calling
    is_de = (np.abs(lfc) > lfc_threshold_used) & (fdr < fdr_threshold)

    # Results DataFrame
    results = pd.DataFrame({
        'gene': gene_names,
        'lfc': lfc,
        'lfc_std': lfc_std,
        'pval': pvals,
        'fdr': fdr,
        'is_de': is_de,
        'direction': np.where(is_de, np.where(lfc > 0, 'up', 'down'), 'none'),
    })

    results = results.sort_values('fdr').reset_index(drop=True)

    # Summary
    n_de = is_de.sum()
    n_up = ((lfc > lfc_threshold_used) & (fdr < fdr_threshold)).sum()
    n_down = ((lfc < -lfc_threshold_used) & (fdr < fdr_threshold)).sum()

    logger.info(f"  DE genes: {n_de} ({n_up} up, {n_down} down)")
    logger.info("=" * 70)

    return results


def _run_deseq2(pb_g1, pb_g2, gene_names, n_g1, n_g2):
    """Run DESeq2 analysis."""
    try:
        from pydeseq2.dds import DeseqDataSet
        from pydeseq2.ds import DeseqStats

        counts = np.vstack([pb_g1, pb_g2]).astype(int)
        counts = np.maximum(counts, 0)

        conditions = ['group1'] * n_g1 + ['group2'] * n_g2
        metadata = pd.DataFrame({'condition': conditions})
        metadata.index = [f'sample_{i}' for i in range(len(conditions))]

        count_df = pd.DataFrame(counts, columns=gene_names)
        count_df.index = metadata.index

        dds = DeseqDataSet(counts=count_df, metadata=metadata, design_factors='condition')
        dds.deseq2()

        stat_res = DeseqStats(dds, contrast=['condition', 'group1', 'group2'])
        stat_res.summary()

        results = stat_res.results_df
        return results['pvalue'].values, results['log2FoldChange'].values

    except ImportError:
        raise ImportError("pydeseq2 required for method='deseq2'. Install: pip install pydeseq2")


def _bh_correction(pvals):
    """Benjamini-Hochberg FDR correction."""
    n = len(pvals)
    sorted_idx = np.argsort(pvals)
    fdr = np.zeros(n)
    for i, idx in enumerate(sorted_idx):
        fdr[idx] = pvals[idx] * n / (i + 1)
    fdr = np.minimum.accumulate(fdr[np.argsort(sorted_idx)[::-1]])[::-1]
    return np.clip(fdr, 0, 1)


# =============================================================================
# Internal Implementation: Bayesian (Legacy)
# =============================================================================

def _differential_expression_bayesian(
    X_corrected: np.ndarray,
    idx1: np.ndarray,
    idx2: np.ndarray,
    gene_names: np.ndarray,
    fdr_threshold: float,
    lfc_threshold: Union[float, Literal['auto']],
    config: BayesianConfig,
) -> pd.DataFrame:
    """Internal: Bayesian DE using cell-level variance (legacy).

    Note: This is a simplified version that doesn't use MC Dropout.
    For full MC Dropout, use the Distiller.differential_expression() method.
    """
    logger.info("=" * 70)
    logger.info("DIFFERENTIAL EXPRESSION (Bayesian - Cell-level)")
    logger.warning("Not recommended - use pseudobulk for proper statistics")
    logger.info("=" * 70)

    n_genes = X_corrected.shape[1]

    # Convert to boolean masks if needed
    if idx1.dtype != bool:
        mask1 = np.zeros(X_corrected.shape[0], dtype=bool)
        mask1[idx1] = True
        idx1 = mask1
    if idx2.dtype != bool:
        mask2 = np.zeros(X_corrected.shape[0], dtype=bool)
        mask2[idx2] = True
        idx2 = mask2

    # Get expression for each group
    X_g1 = X_corrected[idx1]
    X_g2 = X_corrected[idx2]

    n1, n2 = X_g1.shape[0], X_g2.shape[0]
    logger.info(f"  Group 1: {n1} cells")
    logger.info(f"  Group 2: {n2} cells")

    # Compute means and variances
    mean_g1 = X_g1.mean(axis=0)
    mean_g2 = X_g2.mean(axis=0)
    var_g1 = X_g1.var(axis=0)
    var_g2 = X_g2.var(axis=0)

    # LFC (already in log scale)
    eps = 1e-8
    lfc = mean_g1 - mean_g2  # Since X is log-transformed

    # LFC std using delta method
    if config.use_data_variance:
        lfc_std = np.sqrt(var_g1 / n1 + var_g2 / n2)
    else:
        lfc_std = np.full(n_genes, 0.01)

    # Determine delta threshold
    delta = config.delta
    if delta is None:
        if lfc_threshold == 'auto':
            delta = max(np.percentile(np.abs(lfc), 50), 0.25)
        else:
            delta = lfc_threshold

    # Compute P(DE) using normal approximation
    # P(|LFC| > delta) ≈ 2 * (1 - Φ(delta / lfc_std))
    from scipy.stats import norm
    z_score = delta / (lfc_std + eps)
    proba_de = 2 * (1 - norm.cdf(z_score))
    proba_de = np.clip(proba_de, 0, 1)

    # For genes with large |LFC|, boost proba_de
    large_lfc_mask = np.abs(lfc) > delta
    proba_de[large_lfc_mask] = np.maximum(
        proba_de[large_lfc_mask],
        1 - norm.cdf((delta - np.abs(lfc[large_lfc_mask])) / (lfc_std[large_lfc_mask] + eps))
    )

    # FDR control (posterior expected FDR)
    sorted_idx = np.argsort(proba_de)[::-1]
    sorted_proba = proba_de[sorted_idx]
    cumulative_fdr = np.cumsum(1.0 - sorted_proba) / (1.0 + np.arange(len(sorted_proba)))

    fdr = np.zeros(n_genes)
    fdr[sorted_idx] = cumulative_fdr

    # DE calling
    n_de = np.sum(cumulative_fdr <= fdr_threshold)
    is_de = np.zeros(n_genes, dtype=bool)
    if n_de > 0:
        is_de[sorted_idx[:n_de]] = True

    # Results DataFrame
    results = pd.DataFrame({
        'gene': gene_names,
        'lfc': lfc,
        'lfc_std': lfc_std,
        'pval': 1 - proba_de,  # Convert to p-value-like
        'proba_de': proba_de,
        'fdr': fdr,
        'is_de': is_de,
        'direction': np.where(is_de, np.where(lfc > 0, 'up', 'down'), 'none'),
    })

    results = results.sort_values('proba_de', ascending=False).reset_index(drop=True)

    logger.info(f"  DE genes: {is_de.sum()}")
    logger.info("=" * 70)

    return results


# =============================================================================
# Legacy exports (for backward compatibility)
# =============================================================================

# Keep old function names as aliases
differential_expression_pseudobulk = _differential_expression_pseudobulk
differential_expression_bayesian = _differential_expression_bayesian
