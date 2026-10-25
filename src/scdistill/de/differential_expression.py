"""Sample-level differential expression on scDistill-corrected expression."""

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, mannwhitneyu
import torch.nn as nn
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats

from ..nn.inference import (
    get_corrected_expression as _get_corrected_expression,
    get_decoder_translation as _get_decoder_translation,
    _close_log_cpm_simplex,
    _to_dense,
    _validate_sample_metadata,
)

logger = logging.getLogger(__name__)


@dataclass
class PseudobulkConfig:
    """Options shared by the sample-level differential-expression modes.

    Parameters
    ----------
    min_cells_per_sample : int, default=10
        Minimum number of cells from a sample and group required to include
        that sample in the empirical-Bayes fit and sample profile.
    lfc_threshold : float, default=0.2
        Minimum absolute log2 fold change for a gene to be called DE.
    center_lfc : bool, default=False
        Retained for compatibility. Effect differences are not centered.
    """

    min_cells_per_sample: int = 10
    lfc_threshold: float = 0.2
    center_lfc: bool = False

    def __post_init__(self):
        if self.min_cells_per_sample < 1:
            raise ValueError("min_cells_per_sample must be >= 1")
        if self.lfc_threshold < 0:
            raise ValueError("lfc_threshold must be >= 0")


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
    batch_labels: Optional[np.ndarray] = None,
    condition_labels: Optional[np.ndarray] = None,
    library_size: Optional[np.ndarray] = None,
    mode: str = "bayesian",
) -> pd.DataFrame:
    """Test group differences in corrected expression at the sample level.

    ``mode='bayesian'`` (the default) combines scDistill's decoder-predicted
    batch translation with a condition-adjusted sample-level batch estimate,
    using gene-wise empirical-Bayes weights. The fit uses only selected samples
    meeting ``how.min_cells_per_sample``, matching the downstream sample
    profiles. If the selected comparison contains only one batch, no batch
    translation is applied. If multiple batches are present but batch and
    condition are not separately estimable, the decoder's sample-level shifts
    are retained.
    The corrected CPM proportions are reconstructed as expected counts,
    summed within samples, and tested with a negative-binomial DESeq2 model.
    ``mode='wilcoxon'`` retains the standard full-dose decoder correction and
    tests sample means of corrected ``log2(CPM+1)`` values.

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
    sample_labels : np.ndarray
        Biological sample/donor ID for each cell.
    how : PseudobulkConfig, optional
        Minimum-cell and effect-size thresholds. Defaults to
        ``PseudobulkConfig()``.
    fdr_threshold : float, default=0.05
        Benjamini-Hochberg adjusted p-value threshold.
    device : str, default='cpu'
        Device used for model inference.
    batch_labels, condition_labels : np.ndarray
        Encoded batch and condition label per cell. Required to validate the
        experiment metadata passed to corrected-expression inference.
    library_size : np.ndarray, optional
        Original count total for each cell. Required when ``mode='bayesian'``.
    mode : {'bayesian', 'wilcoxon'}, default='bayesian'
        Correction and sample-profile construction used for DE. ``bayesian``
        applies the empirical-Bayes batch-shift blend, reconstructs expected
        counts, sums by sample, rounds the estimated sums to integers, and
        fits DESeq2 with a condition-only design. Samples below
        ``how.min_cells_per_sample`` are excluded from both correction fitting
        and DE. ``wilcoxon`` uses the
        standard decoder correction and compares sample means of corrected
        log2(CPM+1) with the Wilcoxon rank-sum test.

    Returns
    -------
    pandas.DataFrame
        Columns: ``gene``, ``lfc``, ``lfc_std``, ``pval``, ``fdr``,
        ``is_de``, and ``direction``. ``lfc`` is the DESeq2 coefficient in
        ``bayesian`` mode and the difference in group mean sample profiles in
        ``wilcoxon`` mode (group 1 minus group 2).
    """
    if how is None:
        how = PseudobulkConfig()
    if not isinstance(how, PseudobulkConfig):
        raise TypeError(f"how must be a PseudobulkConfig or None, got {type(how).__name__}")
    if mode not in {"wilcoxon", "bayesian"}:
        raise ValueError("mode must be 'wilcoxon' or 'bayesian'")
    if sample_labels is None:
        raise ValueError("sample_labels is required for sample-level DE")
    if batch_labels is None or condition_labels is None:
        raise ValueError(
            "batch_labels and condition_labels are required to validate "
            "the experiment design"
        )
    if not 0 < fdr_threshold <= 1:
        raise ValueError("fdr_threshold must be in (0, 1]")
    if mode == "bayesian":
        if library_size is None:
            raise ValueError("library_size is required when mode='bayesian'")
        library_size = np.asarray(library_size, dtype=float)
        if library_size.shape != (len(sample_labels),):
            raise ValueError("library_size must have one value per input cell")
        if not np.all(np.isfinite(library_size)) or np.any(library_size < 0):
            raise ValueError("library_size must contain finite non-negative values")

    sample_labels = np.asarray(sample_labels)
    batch_labels = np.asarray(batch_labels)
    condition_labels = np.asarray(condition_labels)
    n_cells = X_input.shape[0]
    idx1 = _to_cell_mask(idx1, n_cells, "idx1")
    idx2 = _to_cell_mask(idx2, n_cells, "idx2")
    if mode == "bayesian":
        # Estimate the correction from the cells participating in this DE
        # comparison. This keeps cell-type or other idx-restricted analyses
        # from borrowing batch estimates from unrelated cells.
        analysis_indices = np.flatnonzero(idx1 | idx2)
        corrected = _empirical_bayes_corrected_expression(
            encoder=encoder,
            decoder=decoder,
            X_input=X_input[analysis_indices],
            batch_labels=batch_labels[analysis_indices],
            sample_labels=sample_labels[analysis_indices],
            condition_labels=condition_labels[analysis_indices],
            device=device,
            min_cells_per_sample=how.min_cells_per_sample,
        )
        library_size = library_size[analysis_indices]
        sample_labels = sample_labels[analysis_indices]
        idx1 = idx1[analysis_indices]
        idx2 = idx2[analysis_indices]
        condition_labels = condition_labels[analysis_indices]
    else:
        corrected = _get_corrected_expression(
            encoder=encoder,
            decoder=decoder,
            X_input=X_input,
            device=device,
            batch_labels=batch_labels,
            sample_labels=sample_labels,
            condition_labels=condition_labels,
        )
    corrected = np.asarray(corrected, dtype=float)
    gene_names = np.asarray(gene_names)
    if corrected.ndim != 2:
        raise ValueError("corrected expression must be a 2D cells-by-genes matrix")
    if corrected.shape != (len(sample_labels), len(gene_names)):
        raise ValueError(
            "corrected expression shape must match sample_labels and gene_names; "
            f"got {corrected.shape}, expected ({len(sample_labels)}, {len(gene_names)})"
        )

    if mode == "wilcoxon":
        values, aggregate = corrected, np.mean
    else:
        # Reconstruct cell expected counts and sum them within each sample.
        corrected_cpm = np.maximum(np.exp2(corrected) - 1.0, 0.0)
        values, aggregate = corrected_cpm * (library_size[:, None] / 1e6), np.sum
    profiles1 = _sample_profiles(
        values, idx1, sample_labels, how.min_cells_per_sample, aggregate
    )
    profiles2 = _sample_profiles(
        values, idx2, sample_labels, how.min_cells_per_sample, aggregate
    )
    if len(profiles1) < 2 or len(profiles2) < 2:
        raise ValueError(
            "Sample-level DE requires at least two qualifying samples per group; "
            f"got {len(profiles1)} and {len(profiles2)}"
        )

    if mode == "bayesian":
        return _deseq2_sample_profiles(
            profiles1=profiles1,
            profiles2=profiles2,
            condition_labels=condition_labels,
            idx1=idx1,
            idx2=idx2,
            gene_names=gene_names,
            how=how,
            fdr_threshold=fdr_threshold,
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
    return _build_results(gene_names, effect, lfc_std, pvals, fdr, how, fdr_threshold)


def _build_results(
    gene_names: np.ndarray,
    effect: np.ndarray,
    lfc_std: np.ndarray,
    pvals: np.ndarray,
    fdr: np.ndarray,
    how: PseudobulkConfig,
    fdr_threshold: float,
) -> pd.DataFrame:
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


def _deseq2_sample_profiles(
    profiles1: list[tuple[object, np.ndarray]],
    profiles2: list[tuple[object, np.ndarray]],
    condition_labels: np.ndarray,
    idx1: np.ndarray,
    idx2: np.ndarray,
    gene_names: np.ndarray,
    how: PseudobulkConfig,
    fdr_threshold: float,
) -> pd.DataFrame:
    """Fit DESeq2 to rounded reconstructed expected-count sample sums."""
    conditions = np.asarray(condition_labels).astype(str)
    group1_values = np.unique(conditions[idx1])
    group2_values = np.unique(conditions[idx2])
    if len(group1_values) != 1 or len(group2_values) != 1:
        raise ValueError("each DE group must contain exactly one condition label")
    group1_condition = group1_values[0]
    group2_condition = group2_values[0]
    if group1_condition == group2_condition:
        raise ValueError("group1 and group2 must have different condition labels")

    profiles = profiles1 + profiles2
    samples = [sample for sample, _ in profiles]
    sample_conditions = (
        [group1_condition] * len(profiles1) + [group2_condition] * len(profiles2)
    )

    counts = np.rint(np.maximum(np.stack([profile for _, profile in profiles]), 0.0))
    count_data = pd.DataFrame(
        counts.astype(np.int64), index=pd.Index(samples, name="sample"),
        columns=gene_names,
    )
    metadata = pd.DataFrame(
        {"condition": pd.Categorical(sample_conditions)}, index=count_data.index
    )
    dds = DeseqDataSet(
        counts=count_data,
        metadata=metadata,
        design="~condition",
        refit_cooks=True,
        n_cpus=1,
        quiet=True,
        low_memory=True,
    )
    dds.deseq2()
    stats = DeseqStats(
        dds,
        contrast=["condition", group1_condition, group2_condition],
        n_cpus=1,
        quiet=True,
    )
    stats.summary()
    fitted = stats.results_df.reindex(gene_names)
    pvalues = fitted["pvalue"].fillna(1.0).to_numpy(dtype=float)
    fdr = fitted["padj"].fillna(1.0).to_numpy(dtype=float)
    effect = fitted["log2FoldChange"].fillna(0.0).to_numpy(dtype=float)
    lfc_std = fitted["lfcSE"].fillna(np.inf).to_numpy(dtype=float)
    return _build_results(gene_names, effect, lfc_std, pvalues, fdr, how, fdr_threshold)


def _empirical_bayes_corrected_expression(
    encoder: nn.Module,
    decoder: nn.Module,
    X_input: np.ndarray,
    batch_labels: np.ndarray,
    sample_labels: np.ndarray,
    condition_labels: np.ndarray,
    device: str,
    min_cells_per_sample: int = 1,
) -> np.ndarray:
    """Blend decoder batch shifts with condition-adjusted sample estimates."""
    raw = np.asarray(_to_dense(X_input), dtype=np.float64)
    batches = np.asarray(batch_labels, dtype=np.int64)
    conditions = np.asarray(condition_labels).astype(str)
    samples = np.asarray(sample_labels).astype(str)
    _validate_sample_metadata(batches, samples, conditions, raw.shape[0])

    # A comparison containing one observed batch has no between-batch contrast
    # to correct. Applying the decoder's neutral-batch translation in this
    # case can change the biological profile without any batch evidence in the
    # selected cells, so retain the observed expression on the CPM simplex.
    if np.unique(batches).size == 1:
        return _close_log_cpm_simplex(raw)

    translation = _get_decoder_translation(
        encoder=encoder,
        decoder=decoder,
        X_input=X_input,
        device=device,
        batch_labels=batches,
        sample_labels=samples,
        condition_labels=conditions,
    )

    # Each sample has one batch and condition, so its first cell carries both.
    sample_codes, sample_ids = pd.factorize(samples)
    first_cells = np.unique(sample_codes, return_index=True)[1]
    sample_masks = [sample_codes == code for code in range(len(sample_ids))]
    raw_profiles = np.stack([raw[mask].mean(axis=0) for mask in sample_masks])
    model_profiles = np.stack([
        translation[mask].mean(axis=0, dtype=np.float64) for mask in sample_masks
    ])

    # Estimate batch shifts from the same biological samples that can enter
    # the downstream sample-level test. Samples below the configured cell
    # minimum are excluded from both steps, so they cannot alter the EB fit
    # while contributing no DE profile of their own.
    fit_indices = np.flatnonzero(np.bincount(sample_codes) >= min_cells_per_sample)
    fit_condition = conditions[first_cells][fit_indices]
    fit_batch = batches[first_cells][fit_indices]
    fit_raw_profiles = raw_profiles[fit_indices]
    fit_model_profiles = model_profiles[fit_indices]

    condition_levels = sorted(set(fit_condition))
    batch_levels = sorted(set(fit_batch))
    columns = [np.ones(len(fit_indices), dtype=np.float64)]
    for level in condition_levels[1:]:
        columns.append((fit_condition == level).astype(float))
    for level in batch_levels[1:]:
        columns.append((fit_batch == level).astype(float))
    design = np.column_stack(columns)
    estimable = (
        len(batch_levels) > 1
        and np.linalg.matrix_rank(design) == design.shape[1]
    )
    # A batch coefficient cannot be identified when batch and condition are
    # confounded. Keep the decoder's sample-level shift in that case.
    shifts = model_profiles.copy()
    if estimable:
        beta = np.linalg.lstsq(design, fit_raw_profiles, rcond=None)[0]
        residual = fit_raw_profiles - design @ beta
        dof = max(1, len(fit_indices) - design.shape[1])
        sigma2 = np.sum(residual ** 2, axis=0) / dof
        covariance = np.linalg.pinv(design.T @ design)
        shifts[fit_indices] = 0.0
        reference_model = fit_model_profiles[fit_batch == batch_levels[0]].mean(axis=0)

        for coefficient_index, batch in enumerate(
            batch_levels[1:], start=len(condition_levels)
        ):
            empirical = -beta[coefficient_index]
            sampling_variance = np.maximum(
                covariance[coefficient_index, coefficient_index] * sigma2,
                1e-12,
            )
            in_batch = fit_batch == batch
            model_shift = fit_model_profiles[in_batch].mean(axis=0) - reference_model
            discrepancy = empirical - model_shift
            discrepancy_variance = max(
                float(np.var(discrepancy, ddof=1) - np.mean(sampling_variance)),
                0.0,
            )
            weight = discrepancy_variance / (
                discrepancy_variance + sampling_variance
            )
            shifts[fit_indices[in_batch]] = model_shift + weight * discrepancy

    return _close_log_cpm_simplex(raw + shifts[sample_codes])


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


def _sample_profiles(
    values: np.ndarray,
    group_mask: np.ndarray,
    sample_labels: np.ndarray,
    min_cells: int,
    aggregate=np.mean,
) -> list[tuple[object, np.ndarray]]:
    """Aggregate cells-by-genes values within each qualifying sample of a group."""
    profiles = []
    for sample in np.unique(sample_labels[group_mask]):
        mask = group_mask & (sample_labels == sample)
        if mask.sum() >= min_cells:
            profiles.append((sample, aggregate(values[mask], axis=0)))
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
