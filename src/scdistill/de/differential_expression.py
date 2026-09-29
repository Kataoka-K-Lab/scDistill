"""Differential expression testing on scDistill-corrected expression.

Cells are summarized by their mean corrected log2(CPM+1) expression within
each biological sample. Independent sample-level profiles are compared with a
two-sided Wilcoxon rank-sum (Mann-Whitney U) test and Benjamini-Hochberg FDR.
The corrected expression is tested directly; it is not inverse-transformed to
CPM or count space.
"""

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, mannwhitneyu
import torch.nn as nn

from ..nn.inference import get_corrected_expression as _get_corrected_expression

logger = logging.getLogger(__name__)


@dataclass
class PseudobulkConfig:
    """Options for sample-level differential expression.

    ``PseudobulkConfig`` is retained as the public configuration name for
    compatibility. The current test summarizes corrected expression by the
    sample mean; it does not construct count-sum pseudobulks.

    Parameters
    ----------
    method : str, default='wilcoxon'
        The supported test is ``'wilcoxon'`` (two-sided rank-sum test).
    min_cells_per_sample : int, default=10
        Minimum number of cells from a sample and group required to include
        that sample-level mean.
    lfc_threshold : float, default=0.2
        Minimum absolute difference between the two groups' mean corrected
        log2(CPM+1) profiles for a gene to be called DE.
    center_lfc : bool, default=False
        Retained for compatibility. Effect differences are not centered.
    """

    method: str = "wilcoxon"
    min_cells_per_sample: int = 10
    lfc_threshold: float = 0.2
    center_lfc: bool = False

    def __post_init__(self):
        if self.min_cells_per_sample < 1:
            raise ValueError("min_cells_per_sample must be >= 1")
        if self.lfc_threshold < 0:
            raise ValueError("lfc_threshold must be >= 0")
        if self.method not in {"wilcoxon", "wilcox", "mannwhitney", "mann-whitney"}:
            raise ValueError(
                f"Unsupported DE method {self.method!r}; use method='wilcoxon'."
            )
        self.method = "wilcoxon"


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
    device: str = "cpu",
    use_batch_conditioning: bool = True,
    target_batch: int = 0,
) -> pd.DataFrame:
    """Test group differences in corrected expression at the sample level.

    Corrected cell-level ``log2(CPM+1)`` values are averaged within each
    sample and group. The independent sample profiles are tested gene by gene
    using a two-sided Wilcoxon rank-sum test (Mann-Whitney U), followed by
    Benjamini-Hochberg correction.

    Parameters
    ----------
    idx1, idx2 : np.ndarray
        Cell indices or boolean masks for the case and reference groups.
    gene_names : np.ndarray
        Gene names, one per column of the corrected expression matrix.
    encoder, decoder : nn.Module
        Trained scDistill encoder and decoder.
    X_input : np.ndarray
        Normalized expression supplied to the trained model.
    sample_labels : np.ndarray, optional
        Biological sample/donor ID for each cell. Required.
    how : PseudobulkConfig, optional
        Minimum-cell and effect-size thresholds. Defaults to
        ``PseudobulkConfig(method='wilcoxon')``.
    fdr_threshold : float, default=0.05
        Benjamini-Hochberg adjusted p-value threshold.
    device : str, default='cpu'
        Device used for model inference.
    use_batch_conditioning : bool, default=True
        Whether the decoder uses batch conditioning.
    target_batch : int, default=0
        Batch index used for corrected-expression inference.

    Returns
    -------
    pandas.DataFrame
        Columns: ``gene``, ``lfc``, ``lfc_std``, ``pval``, ``fdr``,
        ``is_de``, and ``direction``. Here ``lfc`` is the difference in mean
        corrected log2(CPM+1) expression (group 1 minus group 2).
    """
    if how is None:
        how = PseudobulkConfig()
    if not isinstance(how, PseudobulkConfig):
        raise TypeError(f"how must be a PseudobulkConfig or None, got {type(how).__name__}")
    if sample_labels is None:
        raise ValueError("sample_labels is required for sample-level DE")
    if not 0 < fdr_threshold <= 1:
        raise ValueError("fdr_threshold must be in (0, 1]")

    corrected = _get_corrected_expression(
        encoder=encoder,
        decoder=decoder,
        X_input=X_input,
        use_batch_conditioning=use_batch_conditioning,
        target_batch=target_batch,
        device=device,
    )
    corrected = np.asarray(corrected, dtype=float)
    sample_labels = np.asarray(sample_labels)
    gene_names = np.asarray(gene_names)
    if corrected.ndim != 2:
        raise ValueError("corrected expression must be a 2D cells-by-genes matrix")
    if corrected.shape != (len(sample_labels), len(gene_names)):
        raise ValueError(
            "corrected expression shape must match sample_labels and gene_names; "
            f"got {corrected.shape}, expected ({len(sample_labels)}, {len(gene_names)})"
        )

    idx1 = _to_cell_mask(idx1, len(sample_labels), "idx1")
    idx2 = _to_cell_mask(idx2, len(sample_labels), "idx2")
    profiles1 = _sample_mean_profiles(
        corrected, idx1, sample_labels, how.min_cells_per_sample
    )
    profiles2 = _sample_mean_profiles(
        corrected, idx2, sample_labels, how.min_cells_per_sample
    )
    if len(profiles1) < 2 or len(profiles2) < 2:
        raise ValueError(
            "Wilcoxon rank-sum DE requires at least two qualifying samples per group; "
            f"got {len(profiles1)} and {len(profiles2)}"
        )

    group1 = np.stack([item[1] for item in profiles1])
    group2 = np.stack([item[1] for item in profiles2])
    effect = group1.mean(axis=0) - group2.mean(axis=0)
    lfc_std = np.sqrt(
        np.var(group1, axis=0, ddof=1) / len(group1)
        + np.var(group2, axis=0, ddof=1) / len(group2)
    )

    pvals = mannwhitneyu(
        group1,
        group2,
        axis=0,
        alternative="two-sided",
        method="asymptotic",
        use_continuity=True,
    ).pvalue
    pvals = _clean_pvalues(pvals, group1, group2)
    fdr = false_discovery_control(pvals, method="bh")
    is_de = (fdr < fdr_threshold) & (np.abs(effect) >= how.lfc_threshold)

    results = pd.DataFrame({
        "gene": gene_names,
        "lfc": effect,
        "lfc_std": lfc_std,
        "pval": pvals,
        "fdr": fdr,
        "is_de": is_de,
        "direction": np.where(is_de, np.where(effect > 0, "up", "down"), "none"),
    })
    return results.sort_values("fdr", kind="stable").reset_index(drop=True)


def _to_cell_mask(indices: np.ndarray, n_cells: int, name: str) -> np.ndarray:
    values = np.asarray(indices)
    if values.dtype == bool:
        if values.size != n_cells:
            raise ValueError(f"{name} boolean mask must have {n_cells} entries")
        return values
    mask = np.zeros(n_cells, dtype=bool)
    if np.any(values < 0) or np.any(values >= n_cells):
        raise IndexError(f"{name} contains an out-of-range cell index")
    mask[values.astype(int)] = True
    return mask


def _sample_mean_profiles(
    corrected: np.ndarray,
    group_mask: np.ndarray,
    sample_labels: np.ndarray,
    min_cells: int,
) -> list[tuple[object, np.ndarray]]:
    profiles = []
    for sample in np.unique(sample_labels):
        mask = group_mask & (sample_labels == sample)
        if mask.sum() >= min_cells:
            profiles.append((sample, corrected[mask].mean(axis=0)))
    return profiles


def _clean_pvalues(
    pvalues: np.ndarray, group1: np.ndarray, group2: np.ndarray
) -> np.ndarray:
    pvalues = np.asarray(pvalues, dtype=float)
    invalid = ~np.isfinite(pvalues)
    if invalid.any():
        same_mean = np.isclose(group1.mean(axis=0), group2.mean(axis=0), atol=1e-12)
        pvalues[invalid] = np.where(same_mean[invalid], 1.0, 0.0)
    return np.clip(np.nan_to_num(pvalues, nan=1.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
