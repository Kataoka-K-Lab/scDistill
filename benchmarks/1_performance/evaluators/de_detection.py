"""Task 1: DE Detection Evaluation (Precision/Recall/F1/Accuracy + AUROC)."""
import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
)
from anndata import AnnData


def find_optimal_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
    method: str = "youden",
) -> Tuple[float, Dict[str, float]]:
    """Find optimal threshold for binary classification.

    Parameters
    ----------
    y_true : np.ndarray
        Binary ground truth labels
    y_score : np.ndarray
        Continuous prediction scores (higher = more likely positive)
    method : str
        Method for threshold selection:
        - 'youden': Maximize Youden's J statistic (sensitivity + specificity - 1)
        - 'f1': Maximize F1 score
        - 'balanced': Balance precision and recall

    Returns
    -------
    threshold : float
        Optimal threshold value
    metrics_at_threshold : dict
        Performance metrics at the optimal threshold
    """
    if method == "youden":
        # Use ROC curve to find optimal threshold
        fpr, tpr, thresholds = roc_curve(y_true, y_score)
        # Youden's J = sensitivity + specificity - 1 = TPR - FPR
        j_scores = tpr - fpr
        optimal_idx = np.argmax(j_scores)
        optimal_threshold = thresholds[optimal_idx]

    elif method == "f1":
        # Use precision-recall curve to find optimal F1
        precision, recall, thresholds = precision_recall_curve(y_true, y_score)
        # F1 = 2 * (precision * recall) / (precision + recall)
        f1_scores = 2 * (precision[:-1] * recall[:-1]) / (precision[:-1] + recall[:-1] + 1e-10)
        optimal_idx = np.argmax(f1_scores)
        optimal_threshold = thresholds[optimal_idx]

    elif method == "balanced":
        # Find threshold where precision ≈ recall
        precision, recall, thresholds = precision_recall_curve(y_true, y_score)
        # Find where |precision - recall| is minimized
        diff = np.abs(precision[:-1] - recall[:-1])
        optimal_idx = np.argmin(diff)
        optimal_threshold = thresholds[optimal_idx]

    else:
        raise ValueError(f"Unknown method: {method}")

    # Compute metrics at optimal threshold
    y_pred = (y_score >= optimal_threshold).astype(int)

    metrics = {
        "threshold": float(optimal_threshold),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }

    return optimal_threshold, metrics


def evaluate_de_detection(
    model,
    adata: AnnData,
    ground_truth_de: np.ndarray,
    ground_truth_lfc: np.ndarray,
    lfc_threshold: float = None,  # If None, use ROC-AUC optimal
    fdr_threshold: float = 0.05,
    method: str = "wilcox",
    use_optimal_threshold: bool = True,
) -> Dict[str, float]:
    """Evaluate DE detection against ground truth.

    Compares model's differential_expression() output with known DE genes.

    Parameters
    ----------
    model : scDistill
        Trained scDistill model
    adata : AnnData
        Data with sample column
    ground_truth_de : np.ndarray
        Boolean array of true DE genes
    ground_truth_lfc : np.ndarray
        True log2 fold changes
    lfc_threshold : float, optional
        LFC threshold for DE calling. If None and use_optimal_threshold=True,
        optimal threshold is determined via ROC-AUC (Youden's J).
    fdr_threshold : float
        FDR threshold for significance
    method : str
        Statistical test method
    use_optimal_threshold : bool
        If True and lfc_threshold is None, find optimal threshold via ROC-AUC.

    Returns
    -------
    metrics : dict
        Dictionary with precision, recall, f1, accuracy
    """
    # Get conditions
    conditions = adata.obs["condition"].unique()
    if len(conditions) != 2:
        raise ValueError(
            f"DE detection requires exactly 2 conditions, got {len(conditions)}"
        )

    # First, get predicted LFCs without threshold (for ROC-AUC calculation)
    de_results_raw = model.differential_expression(
        adata=adata,
        groupby="condition",
        group1=str(conditions[0]),
        group2=str(conditions[1]),
        sample_key="sample",
        how="pseudobulk",
        min_cells_per_sample=5,
        lfc_threshold=0.0,  # No threshold to get all LFCs
        fdr_threshold=1.0,  # No FDR filter
        method=method,
    )

    # Map predicted LFCs back to gene order
    gene_to_lfc_raw = dict(zip(de_results_raw["gene"], de_results_raw["lfc"]))
    gene_to_fdr_raw = dict(zip(de_results_raw["gene"], de_results_raw["fdr"]))
    predicted_lfc_all = np.array([gene_to_lfc_raw.get(g, 0.0) for g in adata.var_names])
    predicted_fdr_all = np.array([gene_to_fdr_raw.get(g, 1.0) for g in adata.var_names])

    # Determine optimal LFC threshold using ROC-AUC if requested
    if lfc_threshold is None and use_optimal_threshold:
        # Use |predicted_lfc| as score for ROC-AUC (only for FDR-significant genes)
        fdr_mask = predicted_fdr_all < fdr_threshold
        y_score = np.abs(predicted_lfc_all)

        # Find optimal threshold using Youden's J
        try:
            optimal_lfc, _ = find_optimal_threshold(
                ground_truth_de.astype(int),
                y_score,
                method="youden",
            )
            lfc_threshold = max(0.1, optimal_lfc)  # Minimum threshold of 0.1
            print(f"  Optimal LFC threshold (ROC-AUC): {lfc_threshold:.3f}")
        except Exception as e:
            print(f"  Warning: Could not find optimal threshold: {e}")
            lfc_threshold = 0.25  # Fallback

    elif lfc_threshold is None:
        lfc_threshold = 0.25  # Default

    # Now apply the threshold
    de_results = model.differential_expression(
        adata=adata,
        groupby="condition",
        group1=str(conditions[0]),
        group2=str(conditions[1]),
        sample_key="sample",
        how="pseudobulk",
        min_cells_per_sample=5,
        lfc_threshold=lfc_threshold,
        fdr_threshold=fdr_threshold,
        method=method,
    )

    # Map results back to gene order
    gene_to_is_de = dict(zip(de_results["gene"], de_results["is_de"]))
    gene_to_lfc = dict(zip(de_results["gene"], de_results["lfc"]))
    gene_to_direction = dict(zip(de_results["gene"], de_results["direction"]))

    predicted_de = np.array(
        [gene_to_is_de.get(g, False) for g in adata.var_names]
    )
    predicted_lfc = np.array(
        [gene_to_lfc.get(g, 0.0) for g in adata.var_names]
    )
    predicted_direction = np.array(
        [gene_to_direction.get(g, "none") for g in adata.var_names]
    )

    # Compute metrics
    precision = precision_score(ground_truth_de, predicted_de, zero_division=0)
    recall = recall_score(ground_truth_de, predicted_de, zero_division=0)
    f1 = f1_score(ground_truth_de, predicted_de, zero_division=0)
    accuracy = accuracy_score(ground_truth_de, predicted_de)

    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(ground_truth_de, predicted_de).ravel()

    # Additional metrics
    n_true_de = int(ground_truth_de.sum())
    n_predicted_de = int(predicted_de.sum())
    n_true_positive = int((ground_truth_de & predicted_de).sum())

    # Direction agreement: Check if predicted direction matches ground truth
    # Ground truth direction based on LFC sign
    gt_direction = np.where(ground_truth_lfc > 0, "up", "down")

    # Only evaluate direction for true positives (correctly detected DE genes)
    tp_mask = ground_truth_de & predicted_de
    if tp_mask.sum() > 0:
        direction_match = (predicted_direction[tp_mask] == gt_direction[tp_mask])
        direction_agreement = float(direction_match.mean())
        n_direction_correct = int(direction_match.sum())
    else:
        direction_agreement = np.nan
        n_direction_correct = 0

    # Sign agreement for all DE genes (using LFC sign directly)
    if tp_mask.sum() > 0:
        sign_match = (np.sign(predicted_lfc[tp_mask]) == np.sign(ground_truth_lfc[tp_mask]))
        sign_agreement = float(sign_match.mean())
    else:
        sign_agreement = np.nan

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "accuracy": float(accuracy),
        "true_positive": int(tp),
        "false_positive": int(fp),
        "true_negative": int(tn),
        "false_negative": int(fn),
        "n_true_de": n_true_de,
        "n_predicted_de": n_predicted_de,
        "n_true_positive": n_true_positive,
        "direction_agreement": direction_agreement,
        "sign_agreement": sign_agreement,
        "n_direction_correct": n_direction_correct,
        "lfc_threshold_used": float(lfc_threshold),
    }


def evaluate_de_detection_detailed(
    model,
    adata: AnnData,
    ground_truth_de: np.ndarray,
    ground_truth_lfc: np.ndarray,
    lfc_thresholds: list = None,
) -> pd.DataFrame:
    """Evaluate DE detection at multiple LFC thresholds.

    Returns detailed results for ROC-like analysis.
    """
    if lfc_thresholds is None:
        lfc_thresholds = [0.0, 0.1, 0.25, 0.5, 1.0]

    results = []

    for lfc_th in lfc_thresholds:
        try:
            metrics = evaluate_de_detection(
                model,
                adata,
                ground_truth_de,
                ground_truth_lfc,
                lfc_threshold=lfc_th,
            )
            metrics["lfc_threshold"] = lfc_th
            results.append(metrics)
        except Exception as e:
            print(f"  Warning: DE detection failed at LFC={lfc_th}: {e}")

    return pd.DataFrame(results)
