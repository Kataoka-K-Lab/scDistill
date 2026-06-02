"""Differential Expression Analysis.

This module provides a single, consolidated DE method:

**pseudobulk + DESeq2**: Sample-level pseudobulk differential expression with
DESeq2 (negative-binomial) testing. Cells are aggregated into per-sample
pseudobulk profiles (biological replicates) using corrected expression from the
decoder, then DESeq2 is applied at the sample level. This is the statistically
correct approach for single-cell DE and the only method scDistill ships, after
benchmarking showed pseudobulk-DESeq2 to be the most reliable.

The legacy ``method='wilcox'``/``'ttest'`` and Bayesian MC-Dropout paths have
been removed; ``PseudobulkConfig`` is retained for backward compatibility but
only ``method='deseq2'`` is supported.

Example
-------
>>> # Using Distiller's wrapper (recommended)
>>> de_results = model.differential_expression(
...     groupby="condition",
...     group1="treated",
...     group2="control",
...     sample_key="patient_id",
... )

>>> # Direct API
>>> from scdistill.de import differential_expression, PseudobulkConfig
>>> de_results = differential_expression(
...     idx1=treated_idx, idx2=control_idx,
...     gene_names=gene_names,
...     encoder=model.encoder, decoder=model.decoder,
...     X_input=X_input, sample_labels=sample_labels,
...     how=PseudobulkConfig(),
... )

References
----------
- DESeq2: Anders & Huber (2010)
"""

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import torch.nn as nn
from scipy.stats import false_discovery_control

from ..nn.inference import get_corrected_expression as _get_corrected_expression

logger = logging.getLogger(__name__)


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class PseudobulkConfig:
    """Configuration for pseudobulk DESeq2 differential expression.

    Parameters
    ----------
    method : str, default='deseq2'
        Statistical test. Only ``'deseq2'`` is supported; the value is kept for
        backward compatibility and validated at construction time.
    min_cells_per_sample : int, default=10
        Minimum cells required per sample to include that sample in analysis.
    lfc_threshold : float, default=0.2
        Minimum absolute log2 fold-change for a gene to be called DE. A gene is
        DE when ``fdr < fdr_threshold AND |lfc| >= lfc_threshold``. The default
        of 0.2 matches the threshold used throughout the manuscript figures.
    center_lfc : bool, default=False
        If True, center LFC values by subtracting the median LFC of
        non-significant (null) genes to correct composition bias.
    """
    method: str = 'deseq2'
    min_cells_per_sample: int = 10
    lfc_threshold: float = 0.2
    center_lfc: bool = False

    def __post_init__(self):
        if self.method != 'deseq2':
            raise ValueError(
                f"Only method='deseq2' is supported (got {self.method!r}). "
                "scDistill consolidated DE to pseudobulk-DESeq2 only."
            )


# =============================================================================
# Main API
# =============================================================================

def differential_expression(
    idx1: np.ndarray,
    idx2: np.ndarray,
    gene_names: np.ndarray,
    encoder: nn.Module,
    decoder: nn.Module,
    X_input: np.ndarray,
    sample_labels: Optional[np.ndarray] = None,
    how: Optional[PseudobulkConfig] = None,
    fdr_threshold: float = 0.05,
    device: str = 'cpu',
    use_batch_conditioning: bool = True,
    target_batch: int = 0,
) -> pd.DataFrame:
    """Perform pseudobulk DESeq2 differential expression using a trained model.

    Parameters
    ----------
    idx1 : np.ndarray
        Cell indices (or boolean mask) for the case group (numerator).
    idx2 : np.ndarray
        Cell indices (or boolean mask) for the reference group (denominator).
    gene_names : np.ndarray
        Gene names array (n_genes,).
    encoder, decoder : nn.Module
        Trained encoder / decoder.
    X_input : np.ndarray
        Normalized expression matrix for encoder input (n_cells, n_genes).
    sample_labels : np.ndarray
        Sample/donor ID for each cell (n_cells,). Required.
    how : PseudobulkConfig, optional
        Configuration. If None, uses ``PseudobulkConfig()``.
    fdr_threshold : float, default=0.05
        FDR threshold for calling DE genes.
    device : str, default='cpu'
        Device for model inference.
    use_batch_conditioning : bool, default=True
        Whether decoder uses batch conditioning. Should match the decoder.
    target_batch : int, default=0
        Target batch index for batch correction.

    Returns
    -------
    results : pd.DataFrame
        Columns: gene, lfc, lfc_std, pval, fdr, is_de, direction.

    Notes
    -----
    LFC Convention: LFC = log2(idx1 / idx2)
        - Positive LFC: higher in idx1 (group1)
        - Negative LFC: higher in idx2 (group2)
    A gene is DE when ``fdr < fdr_threshold AND |lfc| >= how.lfc_threshold``.
    """
    if how is None:
        how = PseudobulkConfig()
    if not isinstance(how, PseudobulkConfig):
        raise TypeError(
            f"how must be a PseudobulkConfig or None. Got {type(how).__name__}"
        )
    if sample_labels is None:
        raise ValueError(
            "sample_labels is required for pseudobulk DE. "
            "Provide the sample/donor ID for each cell."
        )

    return _differential_expression_pseudobulk(
        idx1=idx1,
        idx2=idx2,
        gene_names=gene_names,
        encoder=encoder,
        decoder=decoder,
        X_input=X_input,
        sample_labels=sample_labels,
        fdr_threshold=fdr_threshold,
        device=device,
        use_batch_conditioning=use_batch_conditioning,
        target_batch=target_batch,
        config=how,
    )


# =============================================================================
# Internal: Pseudobulk DESeq2 DE
# =============================================================================

def _differential_expression_pseudobulk(
    idx1: np.ndarray,
    idx2: np.ndarray,
    gene_names: np.ndarray,
    encoder: nn.Module,
    decoder: nn.Module,
    X_input: np.ndarray,
    sample_labels: np.ndarray,
    fdr_threshold: float,
    device: str,
    use_batch_conditioning: bool,
    target_batch: int,
    config: PseudobulkConfig,
) -> pd.DataFrame:
    """Pseudobulk DESeq2 DE using corrected expression from the decoder."""
    logger.info("=" * 70)
    logger.info("DIFFERENTIAL EXPRESSION (Pseudobulk DESeq2)")
    logger.info("=" * 70)

    # Corrected expression from decoder (log2(CPM+1) scale)
    logger.info("  Computing corrected expression from decoder...")
    X_corrected = _get_corrected_expression(
        encoder=encoder,
        decoder=decoder,
        X_input=X_input,
        use_batch_conditioning=use_batch_conditioning,
        target_batch=target_batch,
        device=device,
    )

    # Convert to boolean masks if needed
    n_cells = len(sample_labels)
    if idx1.dtype != bool:
        mask1 = np.zeros(n_cells, dtype=bool)
        mask1[idx1] = True
        idx1 = mask1
    if idx2.dtype != bool:
        mask2 = np.zeros(n_cells, dtype=bool)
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

    logger.info(f"  Group 1: {n_samples_g1} samples (min {config.min_cells_per_sample} cells)")
    logger.info(f"  Group 2: {n_samples_g2} samples (min {config.min_cells_per_sample} cells)")

    if n_samples_g1 < 2 or n_samples_g2 < 2:
        raise ValueError(
            f"Insufficient samples for DESeq2 DE. Group 1: {n_samples_g1}, "
            f"Group 2: {n_samples_g2}. Need at least 2 samples per group."
        )

    # Compute pseudobulk (mean of decoder counts per sample)
    def compute_pseudobulk(samples, group_mask):
        pseudobulk = []
        for sample in samples:
            mask = (sample_labels == sample) & group_mask
            if mask.sum() > 0:
                counts = np.power(2, X_corrected[mask]) - 1
                pseudobulk.append(counts.mean(axis=0))
        return np.array(pseudobulk)

    logger.info("  Computing pseudobulk...")
    pb_g1 = compute_pseudobulk(samples_group1, idx1)
    pb_g2 = compute_pseudobulk(samples_group2, idx2)

    # LFC std across samples (uncertainty estimate)
    eps = 1.0
    sample_lfc_g1 = np.log2(pb_g1 + eps)
    sample_lfc_g2 = np.log2(pb_g2 + eps)
    lfc_std = np.sqrt(
        np.var(sample_lfc_g2.mean(axis=0) - sample_lfc_g1, axis=0) / n_samples_g1 +
        np.var(sample_lfc_g2 - sample_lfc_g1.mean(axis=0), axis=0) / n_samples_g2
    )

    # DESeq2 p-values and LFC
    n_genes = X_corrected.shape[1]
    logger.info("  Computing p-values (DESeq2)...")
    pvals, lfc = _run_deseq2(pb_g1, pb_g2, gene_names, n_samples_g1, n_samples_g2)

    # Sanitize: DESeq2 emits NaN for filtered / all-zero genes -> treat as non-DE
    pvals = np.nan_to_num(pvals, nan=1.0)
    lfc = np.nan_to_num(lfc, nan=0.0)

    # FDR correction (Benjamini-Hochberg)
    try:
        fdr = false_discovery_control(pvals, method='bh')
    except Exception:
        fdr = _bh_correction(pvals)

    # Optional LFC centering (composition-bias correction)
    if config.center_lfc:
        null_mask = fdr >= 0.5
        if null_mask.sum() > 10:
            offset = np.median(lfc[null_mask])
            lfc = lfc - offset
            logger.info(f"  LFC centering: offset = {offset:.4f}")

    # DE calling: FDR AND |LFC| threshold (manuscript default lfc_threshold=0.2)
    is_de = (fdr < fdr_threshold) & (np.abs(lfc) >= config.lfc_threshold)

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

    n_de = int(is_de.sum())
    n_up = int((is_de & (lfc > 0)).sum())
    n_down = int((is_de & (lfc < 0)).sum())

    logger.info(f"  Threshold: FDR < {fdr_threshold} AND |LFC| >= {config.lfc_threshold}")
    logger.info(f"  DE genes: {n_de} ({n_up} up, {n_down} down)")
    logger.info("=" * 70)

    return results


def _run_deseq2(pb_g1, pb_g2, gene_names, n_g1, n_g2):
    """Run DESeq2 on pseudobulk counts.

    Returns (pvalues, log2FoldChange) with LFC = log2(group1 / group2),
    i.e. positive = higher in group1 (idx1), matching the module convention.
    """
    try:
        from pydeseq2.dds import DeseqDataSet
        from pydeseq2.ds import DeseqStats

        # DESeq2 expects integer counts; round (do NOT truncate) to preserve
        # sub-1 signal in low/medium-expressed genes.
        counts = np.rint(np.vstack([pb_g1, pb_g2])).astype(int)
        counts = np.maximum(counts, 0)

        conditions = ['group1'] * n_g1 + ['group2'] * n_g2
        metadata = pd.DataFrame({'condition': conditions})
        metadata.index = [f'sample_{i}' for i in range(len(conditions))]

        count_df = pd.DataFrame(counts, columns=gene_names)
        count_df.index = metadata.index

        dds = DeseqDataSet(counts=count_df, metadata=metadata, design_factors='condition')
        dds.deseq2()

        # contrast=['factor', A, B] -> log2(A / B); group1=idx1 numerator.
        stat_res = DeseqStats(dds, contrast=['condition', 'group1', 'group2'])
        stat_res.summary()

        results = stat_res.results_df
        return results['pvalue'].values, results['log2FoldChange'].values

    except ImportError:
        raise ImportError("pydeseq2 required for DESeq2 DE. Install: pip install pydeseq2")


def _bh_correction(pvals):
    """Benjamini-Hochberg FDR correction (fallback for scipy < 1.11)."""
    pvals = np.asarray(pvals, dtype=float)
    n = len(pvals)
    order = np.argsort(pvals)                       # ascending p-value
    ranked = pvals[order] * n / (np.arange(n) + 1)  # BH-adjusted in sorted order
    # Enforce monotonicity from largest to smallest p-value, then unsort.
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    fdr = np.empty(n, dtype=float)
    fdr[order] = ranked
    return np.clip(fdr, 0, 1)
