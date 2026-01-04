"""Task 3: Effect Size Correlation Evaluation."""
import numpy as np
import pandas as pd
from typing import Dict, Tuple
from scipy.stats import pearsonr, spearmanr
from anndata import AnnData


def evaluate_effect_size(
    model,
    adata: AnnData,
    ground_truth_de: np.ndarray,
    ground_truth_lfc: np.ndarray,
    method: str = "wilcox",
) -> Dict[str, float]:
    """Evaluate effect size correlation between ground truth and predicted.

    Parameters
    ----------
    model : scDistill
        Trained scDistill model
    adata : AnnData
        Data with condition and sample columns
    ground_truth_de : np.ndarray
        Boolean array of true DE genes
    ground_truth_lfc : np.ndarray
        True log2 fold changes
    method : str
        DE method for predicted LFCs

    Returns
    -------
    metrics : dict
        Dictionary with correlation metrics for all/DE/non-DE genes
    """
    # Get conditions
    conditions = adata.obs["condition"].unique()
    if len(conditions) != 2:
        raise ValueError(
            f"Effect size evaluation requires exactly 2 conditions, got {len(conditions)}"
        )

    # Perform DE analysis to get predicted LFCs
    de_results = model.differential_expression(
        adata=adata,
        groupby="condition",
        group1=str(conditions[0]),
        group2=str(conditions[1]),
        sample_key="sample",
        how="pseudobulk",
        method=method,
    )

    # Map predicted LFCs and uncertainties back to gene order
    gene_to_lfc = dict(zip(de_results["gene"], de_results["lfc"]))
    gene_to_lfc_std = dict(zip(de_results["gene"], de_results["lfc_std"]))
    gene_to_fdr = dict(zip(de_results["gene"], de_results["fdr"]))

    predicted_lfc = np.array([gene_to_lfc.get(g, 0.0) for g in adata.var_names])
    predicted_lfc_std = np.array([gene_to_lfc_std.get(g, np.nan) for g in adata.var_names])
    predicted_fdr = np.array([gene_to_fdr.get(g, 1.0) for g in adata.var_names])

    # Compute correlations
    metrics = {}

    # All genes
    valid_mask = ~np.isnan(predicted_lfc) & ~np.isnan(ground_truth_lfc)
    if valid_mask.sum() > 10:
        r_all, p_all = pearsonr(ground_truth_lfc[valid_mask], predicted_lfc[valid_mask])
        r_spearman_all, _ = spearmanr(
            ground_truth_lfc[valid_mask], predicted_lfc[valid_mask]
        )
        metrics["effect_correlation_all"] = float(r_all)
        metrics["effect_spearman_all"] = float(r_spearman_all)
        metrics["effect_pvalue_all"] = float(p_all)

        # MAE and RMSE
        diff = ground_truth_lfc[valid_mask] - predicted_lfc[valid_mask]
        metrics["effect_mae"] = float(np.mean(np.abs(diff)))
        metrics["effect_rmse"] = float(np.sqrt(np.mean(diff**2)))
    else:
        metrics["effect_correlation_all"] = np.nan
        metrics["effect_spearman_all"] = np.nan
        metrics["effect_pvalue_all"] = np.nan
        metrics["effect_mae"] = np.nan
        metrics["effect_rmse"] = np.nan

    # DE genes only
    de_mask = ground_truth_de & valid_mask
    if de_mask.sum() > 10:
        r_de, p_de = pearsonr(ground_truth_lfc[de_mask], predicted_lfc[de_mask])
        metrics["effect_correlation_de"] = float(r_de)
        metrics["effect_pvalue_de"] = float(p_de)

        # MAE for DE genes
        diff_de = ground_truth_lfc[de_mask] - predicted_lfc[de_mask]
        metrics["effect_mae_de"] = float(np.mean(np.abs(diff_de)))
    else:
        metrics["effect_correlation_de"] = np.nan
        metrics["effect_pvalue_de"] = np.nan
        metrics["effect_mae_de"] = np.nan

    # Non-DE genes only
    non_de_mask = ~ground_truth_de & valid_mask
    if non_de_mask.sum() > 10:
        r_non_de, p_non_de = pearsonr(
            ground_truth_lfc[non_de_mask], predicted_lfc[non_de_mask]
        )
        metrics["effect_correlation_non_de"] = float(r_non_de)

        # For non-DE genes, we want low absolute predictions
        metrics["effect_mean_abs_non_de"] = float(
            np.mean(np.abs(predicted_lfc[non_de_mask]))
        )
    else:
        metrics["effect_correlation_non_de"] = np.nan
        metrics["effect_mean_abs_non_de"] = np.nan

    # Uncertainty-weighted correlation (using lfc_std)
    # Weight by inverse variance (1/std^2) - genes with lower uncertainty get more weight
    uncertainty_mask = valid_mask & ~np.isnan(predicted_lfc_std) & (predicted_lfc_std > 0)
    if uncertainty_mask.sum() > 10:
        weights = 1.0 / (predicted_lfc_std[uncertainty_mask] ** 2)
        weights = weights / weights.sum()  # Normalize

        # Weighted correlation
        gt_weighted = ground_truth_lfc[uncertainty_mask]
        pred_weighted = predicted_lfc[uncertainty_mask]

        # Weighted means
        gt_wmean = np.sum(weights * gt_weighted)
        pred_wmean = np.sum(weights * pred_weighted)

        # Weighted covariance and variances
        cov_weighted = np.sum(weights * (gt_weighted - gt_wmean) * (pred_weighted - pred_wmean))
        var_gt = np.sum(weights * (gt_weighted - gt_wmean) ** 2)
        var_pred = np.sum(weights * (pred_weighted - pred_wmean) ** 2)

        if var_gt > 0 and var_pred > 0:
            r_weighted = cov_weighted / np.sqrt(var_gt * var_pred)
            metrics["effect_correlation_weighted"] = float(r_weighted)
        else:
            metrics["effect_correlation_weighted"] = np.nan

        # Weighted MAE
        metrics["effect_mae_weighted"] = float(
            np.sum(weights * np.abs(gt_weighted - pred_weighted))
        )

        # Mean uncertainty (lfc_std)
        metrics["effect_mean_lfc_std"] = float(np.mean(predicted_lfc_std[uncertainty_mask]))

        # Correlation between |error| and uncertainty
        # High correlation = model knows when it's uncertain
        errors = np.abs(gt_weighted - pred_weighted)
        r_calibration, _ = pearsonr(errors, predicted_lfc_std[uncertainty_mask])
        metrics["effect_uncertainty_calibration"] = float(r_calibration)
    else:
        metrics["effect_correlation_weighted"] = np.nan
        metrics["effect_mae_weighted"] = np.nan
        metrics["effect_mean_lfc_std"] = np.nan
        metrics["effect_uncertainty_calibration"] = np.nan

    # High-confidence gene metrics (low FDR genes)
    high_conf_mask = valid_mask & (predicted_fdr < 0.01)
    if high_conf_mask.sum() > 10:
        r_high_conf, _ = pearsonr(
            ground_truth_lfc[high_conf_mask], predicted_lfc[high_conf_mask]
        )
        metrics["effect_correlation_high_conf"] = float(r_high_conf)
        metrics["n_high_conf_genes"] = int(high_conf_mask.sum())
    else:
        metrics["effect_correlation_high_conf"] = np.nan
        metrics["n_high_conf_genes"] = 0

    # Store for visualization
    metrics["_ground_truth_lfc"] = ground_truth_lfc
    metrics["_predicted_lfc"] = predicted_lfc
    metrics["_predicted_lfc_std"] = predicted_lfc_std
    metrics["_is_de"] = ground_truth_de

    return metrics


def get_effect_size_dataframe(
    ground_truth_lfc: np.ndarray,
    predicted_lfc: np.ndarray,
    is_de: np.ndarray,
    gene_names: np.ndarray,
) -> pd.DataFrame:
    """Create DataFrame for effect size scatter plot.

    Returns DataFrame with columns: gene, gt_lfc, pred_lfc, is_de
    """
    return pd.DataFrame(
        {
            "gene": gene_names,
            "gt_lfc": ground_truth_lfc,
            "pred_lfc": predicted_lfc,
            "is_de": is_de,
        }
    )
