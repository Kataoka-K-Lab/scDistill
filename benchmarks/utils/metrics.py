"""Evaluation metrics for batch correction benchmarks.

Uses scib-metrics for latent space evaluation.
"""

import logging
from typing import Dict, Optional
import numpy as np
import pandas as pd
from anndata import AnnData

logger = logging.getLogger("benchmark")


def _run_benchmarker(
    adata: AnnData,
    embedding_key: str,
    batch_key: str,
    label_key: str,
    n_jobs: int,
) -> Dict[str, float]:
    """Run scib-metrics Benchmarker and extract metrics."""
    from scib_metrics.benchmark import Benchmarker, BioConservation, BatchCorrection

    bm = Benchmarker(
        adata,
        batch_key=batch_key,
        label_key=label_key,
        embedding_obsm_keys=[embedding_key],
        bio_conservation_metrics=BioConservation(),
        batch_correction_metrics=BatchCorrection(),
        n_jobs=n_jobs,
    )
    bm.benchmark()

    df = bm.get_results(min_max_scale=False)
    row = df.loc[embedding_key]

    metrics = {}
    for metric_name in row.index:
        if metric_name != "Metric Type":
            clean_name = metric_name.lower().replace(" ", "_")
            value = row[metric_name]
            metrics[clean_name] = float(value) if pd.notna(value) else np.nan

    return metrics


def evaluate_latent_space(
    adata: AnnData,
    embedding_key: str = "X_emb",
    batch_key: str = "batch",
    label_key: str = "celltype",
    n_jobs: int = 4,
) -> Dict[str, float]:
    """Evaluate latent space quality using scib-metrics.

    Parameters
    ----------
    adata : AnnData
        AnnData with embedding in obsm.
    embedding_key : str, default="X_emb"
        Key in adata.obsm for the embedding.
    batch_key : str, default="batch"
        Key for batch labels.
    label_key : str, default="celltype"
        Key for cell type labels.
    n_jobs : int, default=4
        Number of parallel jobs.

    Returns
    -------
    Dict[str, float]
        Dictionary of metric names to values.
    """
    # First try with requested n_jobs
    try:
        return _run_benchmarker(adata, embedding_key, batch_key, label_key, n_jobs)
    except (BrokenPipeError, OSError) as e:
        # Multiprocessing can fail after subprocess-based methods (e.g., scDisInFact)
        # Fall back to single-threaded execution
        if n_jobs != 1:
            logger.warning(f"  Multiprocessing failed ({e}), retrying with n_jobs=1...")
            return _run_benchmarker(adata, embedding_key, batch_key, label_key, n_jobs=1)
        raise


def evaluate_de_detection(
    pred_is_de: np.ndarray,
    pred_lfc: np.ndarray,
    gt_is_de: np.ndarray,
    gt_lfc: np.ndarray,
) -> Dict[str, float]:
    """Evaluate DE detection against ground truth.

    Parameters
    ----------
    pred_is_de : np.ndarray
        Predicted DE status (boolean).
    pred_lfc : np.ndarray
        Predicted log2 fold-changes.
    gt_is_de : np.ndarray
        Ground truth DE status (boolean).
    gt_lfc : np.ndarray
        Ground truth log2 fold-changes.

    Returns
    -------
    Dict[str, float]
        DE detection metrics.
    """
    from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score

    pred_is_de = np.asarray(pred_is_de).astype(bool)
    gt_is_de = np.asarray(gt_is_de).astype(bool)
    pred_lfc = np.asarray(pred_lfc)
    gt_lfc = np.asarray(gt_lfc)

    metrics = {
        "de_precision": float(precision_score(gt_is_de, pred_is_de, zero_division=0)),
        "de_recall": float(recall_score(gt_is_de, pred_is_de, zero_division=0)),
        "de_f1": float(f1_score(gt_is_de, pred_is_de, zero_division=0)),
        "de_accuracy": float(accuracy_score(gt_is_de, pred_is_de)),
    }

    # Direction agreement for true positives
    tp_mask = gt_is_de & pred_is_de
    if tp_mask.sum() > 0:
        direction_match = np.sign(pred_lfc[tp_mask]) == np.sign(gt_lfc[tp_mask])
        metrics["de_direction"] = float(direction_match.mean())
    else:
        metrics["de_direction"] = np.nan

    metrics["de_n_pred"] = int(pred_is_de.sum())
    metrics["de_n_true"] = int(gt_is_de.sum())
    metrics["de_n_tp"] = int(tp_mask.sum())

    return metrics


def find_optimal_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
) -> float:
    """Find optimal threshold using Youden's J statistic.

    Parameters
    ----------
    y_true : np.ndarray
        True binary labels.
    y_score : np.ndarray
        Prediction scores (higher = more likely positive).

    Returns
    -------
    float
        Optimal threshold.
    """
    from sklearn.metrics import roc_curve

    fpr, tpr, thresholds = roc_curve(y_true.astype(int), y_score)
    j_scores = tpr - fpr
    return float(thresholds[np.argmax(j_scores)])
