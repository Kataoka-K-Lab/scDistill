"""Evaluation metrics for batch correction and biological signal preservation.

Metrics implemented:
- Batch effect removal: kBET, LISI, ASW (batch)
- Biological conservation: ASW (bio), NMI, ARI
- Reconstruction: Pearson correlation, RMSE
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional
from sklearn.metrics import silhouette_score, normalized_mutual_info_score, adjusted_rand_score
from sklearn.neighbors import NearestNeighbors
from scipy.stats import pearsonr
from sklearn.cluster import KMeans


def compute_asw_batch(
    X: np.ndarray,
    batch_labels: np.ndarray
) -> float:
    """Compute Average Silhouette Width for batch labels.

    Lower ASW (batch) = better batch mixing (batches less separated).

    Args:
        X: Embeddings (N, D)
        batch_labels: Batch labels (N,)

    Returns:
        ASW score (lower is better for batch removal)
    """
    if len(np.unique(batch_labels)) < 2:
        return 0.0

    asw = silhouette_score(X, batch_labels, metric='euclidean')
    return asw


def compute_asw_bio(
    X: np.ndarray,
    bio_labels: np.ndarray
) -> float:
    """Compute Average Silhouette Width for biological labels.

    Higher ASW (bio) = better biological separation (preserved structure).

    Args:
        X: Embeddings (N, D)
        bio_labels: Biological labels (N,) - e.g., condition, cell type

    Returns:
        ASW score (higher is better for bio conservation)
    """
    if len(np.unique(bio_labels)) < 2:
        return 0.0

    asw = silhouette_score(X, bio_labels, metric='euclidean')
    return asw


def compute_lisi(
    X: np.ndarray,
    batch_labels: np.ndarray,
    perplexity: int = 30
) -> float:
    """Compute Local Inverse Simpson's Index (LISI).

    LISI measures local batch diversity. Higher LISI = better batch mixing.
    LISI = 1 means no mixing, LISI = n_batches means perfect mixing.

    Args:
        X: Embeddings (N, D)
        batch_labels: Batch labels (N,)
        perplexity: Number of neighbors (default: 30)

    Returns:
        Mean LISI score (higher is better, max = n_batches)
    """
    n_batches = len(np.unique(batch_labels))
    if n_batches < 2:
        return float(n_batches)

    # Find k-nearest neighbors
    k = min(perplexity, len(X) - 1)
    nbrs = NearestNeighbors(n_neighbors=k, metric='euclidean').fit(X)
    indices = nbrs.kneighbors(X, return_distance=False)

    # Compute LISI for each cell
    lisi_scores = []
    for i in range(len(X)):
        neighbor_batches = batch_labels[indices[i]]

        # Compute Simpson's Index
        batch_counts = pd.Series(neighbor_batches).value_counts(normalize=True)
        simpson = (batch_counts ** 2).sum()

        # Inverse Simpson's Index
        lisi = 1.0 / simpson if simpson > 0 else 1.0
        lisi_scores.append(lisi)

    return np.mean(lisi_scores)


def compute_kbet(
    X: np.ndarray,
    batch_labels: np.ndarray,
    k: int = 25,
    n_samples: int = 500,
    alpha: float = 0.05
) -> float:
    """Compute k-nearest neighbor Batch Effect Test (kBET) acceptance rate.

    kBET tests if the batch composition in k-neighborhoods matches
    the global batch distribution. Higher acceptance rate = better mixing.

    Args:
        X: Embeddings (N, D)
        batch_labels: Batch labels (N,)
        k: Number of neighbors
        n_samples: Number of cells to test
        alpha: Significance level

    Returns:
        Acceptance rate (higher is better, max = 1.0)
    """
    n_batches = len(np.unique(batch_labels))
    if n_batches < 2:
        return 1.0

    # Global batch distribution
    batch_counts = pd.Series(batch_labels).value_counts()
    global_freq = batch_counts / len(batch_labels)

    # Sample cells for testing
    n_test = min(n_samples, len(X))
    test_indices = np.random.choice(len(X), n_test, replace=False)

    # Find k-nearest neighbors
    k_actual = min(k, len(X) - 1)
    nbrs = NearestNeighbors(n_neighbors=k_actual, metric='euclidean').fit(X)
    indices = nbrs.kneighbors(X[test_indices], return_distance=False)

    # Chi-square test for each neighborhood
    from scipy.stats import chi2

    n_accepted = 0
    for i in range(n_test):
        neighbor_batches = batch_labels[indices[i]]
        observed = pd.Series(neighbor_batches).value_counts()

        # Expected counts
        expected = global_freq * k_actual

        # Fill missing batches with 0
        for batch in global_freq.index:
            if batch not in observed.index:
                observed[batch] = 0

        # Chi-square statistic
        chi_sq = ((observed - expected) ** 2 / expected).sum()

        # Degrees of freedom
        df = n_batches - 1

        # p-value
        p_value = 1 - chi2.cdf(chi_sq, df)

        if p_value > alpha:
            n_accepted += 1

    acceptance_rate = n_accepted / n_test
    return acceptance_rate


def compute_nmi(
    true_labels: np.ndarray,
    pred_labels: np.ndarray
) -> float:
    """Compute Normalized Mutual Information.

    Measures agreement between true and predicted labels.

    Args:
        true_labels: Ground truth labels (N,)
        pred_labels: Predicted labels (N,)

    Returns:
        NMI score in [0, 1] (higher is better)
    """
    return normalized_mutual_info_score(true_labels, pred_labels)


def compute_ari(
    true_labels: np.ndarray,
    pred_labels: np.ndarray
) -> float:
    """Compute Adjusted Rand Index.

    Measures clustering accuracy.

    Args:
        true_labels: Ground truth labels (N,)
        pred_labels: Predicted labels (N,)

    Returns:
        ARI score (higher is better, max = 1.0)
    """
    return adjusted_rand_score(true_labels, pred_labels)


def compute_reconstruction_metrics(
    X_true: np.ndarray,
    X_recon: np.ndarray
) -> Dict[str, float]:
    """Compute reconstruction quality metrics.

    Args:
        X_true: Original expression (N, G)
        X_recon: Reconstructed expression (N, G)

    Returns:
        Dictionary with Pearson correlation and RMSE
    """
    # Flatten for global correlation
    corr, _ = pearsonr(X_true.flatten(), X_recon.flatten())

    # RMSE
    rmse = np.sqrt(np.mean((X_true - X_recon) ** 2))

    # Per-gene correlation (median)
    gene_corrs = []
    for g in range(X_true.shape[1]):
        if np.std(X_true[:, g]) > 0 and np.std(X_recon[:, g]) > 0:
            corr_g, _ = pearsonr(X_true[:, g], X_recon[:, g])
            gene_corrs.append(corr_g)

    median_gene_corr = np.median(gene_corrs) if gene_corrs else 0.0

    return {
        "pearson_global": corr,
        "pearson_gene_median": median_gene_corr,
        "rmse": rmse
    }


def compute_all_metrics(
    Z_raw: np.ndarray,
    Z_corrected: np.ndarray,
    batch_labels: np.ndarray,
    bio_labels: np.ndarray,
    X_true: Optional[np.ndarray] = None,
    X_recon: Optional[np.ndarray] = None
) -> Dict[str, float]:
    """Compute all evaluation metrics.

    Args:
        Z_raw: Raw latent embeddings before correction (N, D)
        Z_corrected: Corrected latent embeddings (N, D)
        batch_labels: Batch labels (N,)
        bio_labels: Biological labels (N,) - e.g., condition
        X_true: Original expression (N, G) - optional
        X_recon: Reconstructed expression (N, G) - optional

    Returns:
        Dictionary of all metrics
    """
    metrics = {}

    # Batch effect removal (on corrected embeddings)
    print("Computing batch effect removal metrics...")
    metrics["asw_batch_raw"] = compute_asw_batch(Z_raw, batch_labels)
    metrics["asw_batch_corrected"] = compute_asw_batch(Z_corrected, batch_labels)
    metrics["lisi_raw"] = compute_lisi(Z_raw, batch_labels)
    metrics["lisi_corrected"] = compute_lisi(Z_corrected, batch_labels)
    metrics["kbet_acceptance_raw"] = compute_kbet(Z_raw, batch_labels)
    metrics["kbet_acceptance_corrected"] = compute_kbet(Z_corrected, batch_labels)

    # Biological conservation
    print("Computing biological conservation metrics...")
    metrics["asw_bio_raw"] = compute_asw_bio(Z_raw, bio_labels)
    metrics["asw_bio_corrected"] = compute_asw_bio(Z_corrected, bio_labels)

    # Clustering-based metrics (k-means)
    n_clusters = len(np.unique(bio_labels))
    if n_clusters >= 2:
        kmeans_raw = KMeans(n_clusters=n_clusters, random_state=0).fit(Z_raw)
        kmeans_corrected = KMeans(n_clusters=n_clusters, random_state=0).fit(Z_corrected)

        metrics["nmi_raw"] = compute_nmi(bio_labels, kmeans_raw.labels_)
        metrics["nmi_corrected"] = compute_nmi(bio_labels, kmeans_corrected.labels_)
        metrics["ari_raw"] = compute_ari(bio_labels, kmeans_raw.labels_)
        metrics["ari_corrected"] = compute_ari(bio_labels, kmeans_corrected.labels_)

    # Reconstruction quality (if provided)
    if X_true is not None and X_recon is not None:
        print("Computing reconstruction metrics...")
        recon_metrics = compute_reconstruction_metrics(X_true, X_recon)
        metrics.update(recon_metrics)

    return metrics


def compute_deg_preservation(
    X_true: np.ndarray,
    X_corrected: np.ndarray,
    condition_labels: np.ndarray,
    true_de_genes: Optional[np.ndarray] = None,
    top_n: int = 100
) -> Dict[str, float]:
    """Compute variance-aware DEG preservation metrics.

    Measures how well covariate effects on gene expression are preserved
    after batch correction, WITH variance collapse detection.

    Key principle: High Log FC correlation can be MISLEADING if variance
    is collapsed. This function prioritizes variance preservation.

    Args:
        X_true: Original expression (N, G)
        X_corrected: Corrected expression (N, G)
        condition_labels: Condition labels (N,) - e.g., 0=control, 1=treated
        true_de_genes: Ground truth DE genes (G,) boolean mask - optional
        top_n: Number of top DEGs to consider for overlap

    Returns:
        Dictionary with variance-aware metrics:
            - within_condition_variance_preservation: Cell-level heterogeneity preservation
            - condition_variance_preservation: Condition signal preservation
            - snr_change: Signal-to-noise ratio change
            - log_fc_mae: Mean absolute error of log fold changes
            - log_fc_rmse: Root mean squared error of log fold changes
            - variance_collapse_detected: Boolean warning flag
    """
    conditions = np.unique(condition_labels)
    if len(conditions) != 2:
        return {"error": "Need exactly 2 conditions for DEG analysis"}

    cond0_mask = condition_labels == conditions[0]
    cond1_mask = condition_labels == conditions[1]

    # Compute log fold changes
    mean_cond0_true = X_true[cond0_mask].mean(axis=0) + 1e-6
    mean_cond1_true = X_true[cond1_mask].mean(axis=0) + 1e-6
    log_fc_true = np.log2(mean_cond1_true / mean_cond0_true)

    mean_cond0_corr = X_corrected[cond0_mask].mean(axis=0) + 1e-6
    mean_cond1_corr = X_corrected[cond1_mask].mean(axis=0) + 1e-6
    log_fc_corrected = np.log2(mean_cond1_corr / mean_cond0_corr)

    # ========== NEW VARIANCE-AWARE METRICS ==========

    # 1. Within-condition variance preservation
    # Measures cell-level heterogeneity preservation
    var_within_true_cond0 = np.var(X_true[cond0_mask], axis=0).mean()
    var_within_true_cond1 = np.var(X_true[cond1_mask], axis=0).mean()
    var_within_true = (var_within_true_cond0 + var_within_true_cond1) / 2

    var_within_corr_cond0 = np.var(X_corrected[cond0_mask], axis=0).mean()
    var_within_corr_cond1 = np.var(X_corrected[cond1_mask], axis=0).mean()
    var_within_corr = (var_within_corr_cond0 + var_within_corr_cond1) / 2

    within_condition_preservation = var_within_corr / (var_within_true + 1e-10)

    # 2. Condition variance preservation
    # Measures between-condition signal preservation
    # Use the same method as variance_decomposition for consistency
    n_genes = X_true.shape[1]
    var_condition_list_true = []
    var_condition_list_corr = []

    for g in range(n_genes):
        # True data
        gene_expr_true = X_true[:, g]
        cond_means_true = {c: gene_expr_true[condition_labels == c].mean()
                          for c in conditions}
        cond_pred_true = np.array([cond_means_true[c] for c in condition_labels])
        var_condition_list_true.append(np.var(cond_pred_true))

        # Corrected data
        gene_expr_corr = X_corrected[:, g]
        cond_means_corr = {c: gene_expr_corr[condition_labels == c].mean()
                          for c in conditions}
        cond_pred_corr = np.array([cond_means_corr[c] for c in condition_labels])
        var_condition_list_corr.append(np.var(cond_pred_corr))

    var_condition_true = np.mean(var_condition_list_true)
    var_condition_corr = np.mean(var_condition_list_corr)
    condition_preservation = var_condition_corr / (var_condition_true + 1e-10)

    # 3. Signal-to-Noise Ratio (SNR) change
    snr_true = var_condition_true / (var_within_true + 1e-10)
    snr_corr = var_condition_corr / (var_within_corr + 1e-10)
    snr_change = snr_corr / (snr_true + 1e-10)

    # 4. Log FC MAE (absolute error, not correlation)
    log_fc_mae = np.mean(np.abs(log_fc_true - log_fc_corrected))

    # 5. Log FC RMSE
    log_fc_rmse = np.sqrt(np.mean((log_fc_true - log_fc_corrected) ** 2))

    # 6. Variance collapse detection flag
    # Triggers if:
    #  - Within-condition variance reduced by >90% (< 0.1 preservation)
    #  - Condition variance reduced by >90% (< 0.1 preservation)
    #  - SNR improvement >2x while within-var preservation <20% (suspicious)
    variance_collapse_detected = (
        within_condition_preservation < 0.1 or
        condition_preservation < 0.1 or
        (snr_change > 2.0 and within_condition_preservation < 0.2)
    )

    metrics = {
        # Core variance-aware metrics
        "within_condition_variance_preservation": within_condition_preservation,
        "condition_variance_preservation": condition_preservation,
        "snr_change": snr_change,

        # Absolute error metrics (NOT correlation!)
        "log_fc_mae": log_fc_mae,
        "log_fc_rmse": log_fc_rmse,

        # Warning flag
        "variance_collapse_detected": variance_collapse_detected,

        # Raw variance values for diagnostics
        "var_within_original": var_within_true,
        "var_within_corrected": var_within_corr,
        "var_condition_original": var_condition_true,
        "var_condition_corrected": var_condition_corr,
    }

    # 7. Top DEG recovery (if ground truth provided)
    if true_de_genes is not None:
        true_de_indices = np.where(true_de_genes)[0]

        # Weight by whether variance is preserved
        # If variance collapsed, penalize the score
        variance_weight = min(1.0, within_condition_preservation * 10)  # Scale 0-1

        # Detected top DEGs
        top_indices_corr = np.argsort(np.abs(log_fc_corrected))[-top_n:]

        # Overlap
        overlap = len(set(true_de_indices) & set(top_indices_corr))
        overlap_rate = overlap / min(len(true_de_indices), top_n)

        # Variance-weighted recovery
        top_deg_recovery_weighted = overlap_rate * variance_weight

        metrics["top_deg_overlap"] = overlap_rate
        metrics["top_deg_recovery_weighted"] = top_deg_recovery_weighted
        metrics["n_true_de_genes"] = len(true_de_indices)

    return metrics


def compute_variance_decomposition(
    X: np.ndarray,
    batch_labels: np.ndarray,
    condition_labels: np.ndarray
) -> Dict[str, float]:
    """Decompose variance into batch, condition, and residual components.

    Args:
        X: Expression matrix (N, G)
        batch_labels: Batch labels (N,)
        condition_labels: Condition labels (N,)

    Returns:
        Dictionary with variance components (mean across genes)
    """
    n_genes = X.shape[1]

    var_batch_list = []
    var_condition_list = []
    var_residual_list = []

    for g in range(n_genes):
        gene_expr = X[:, g]

        # Total variance
        var_total = np.var(gene_expr)

        # Variance explained by batch
        batch_means = {b: gene_expr[batch_labels == b].mean()
                      for b in np.unique(batch_labels)}
        batch_pred = np.array([batch_means[b] for b in batch_labels])
        var_batch = np.var(batch_pred)

        # Variance explained by condition
        cond_means = {c: gene_expr[condition_labels == c].mean()
                     for c in np.unique(condition_labels)}
        cond_pred = np.array([cond_means[c] for c in condition_labels])
        var_condition = np.var(cond_pred)

        # Residual
        var_residual = max(0, var_total - var_batch - var_condition)

        var_batch_list.append(var_batch)
        var_condition_list.append(var_condition)
        var_residual_list.append(var_residual)

    return {
        "variance_batch_mean": np.mean(var_batch_list),
        "variance_condition_mean": np.mean(var_condition_list),
        "variance_residual_mean": np.mean(var_residual_list),
        "batch_var_fraction": np.mean(var_batch_list) / (np.mean(var_batch_list) + np.mean(var_condition_list) + np.mean(var_residual_list) + 1e-10)
    }


def print_metrics_summary(metrics: Dict[str, float]):
    """Print formatted metrics summary.

    Args:
        metrics: Dictionary of metric values
    """
    print("\n" + "=" * 60)
    print("EVALUATION METRICS SUMMARY")
    print("=" * 60)

    print("\n[Batch Effect Removal]")
    print(f"  ASW (batch) - Raw:       {metrics.get('asw_batch_raw', 0):.4f}")
    print(f"  ASW (batch) - Corrected: {metrics.get('asw_batch_corrected', 0):.4f} ↓")
    print(f"  LISI - Raw:              {metrics.get('lisi_raw', 0):.4f}")
    print(f"  LISI - Corrected:        {metrics.get('lisi_corrected', 0):.4f} ↑")
    print(f"  kBET - Raw:              {metrics.get('kbet_acceptance_raw', 0):.4f}")
    print(f"  kBET - Corrected:        {metrics.get('kbet_acceptance_corrected', 0):.4f} ↑")

    print("\n[Biological Conservation - Latent Space]")
    print(f"  ASW (bio) - Raw:         {metrics.get('asw_bio_raw', 0):.4f}")
    print(f"  ASW (bio) - Corrected:   {metrics.get('asw_bio_corrected', 0):.4f} (preserve)")
    print(f"  NMI - Raw:               {metrics.get('nmi_raw', 0):.4f}")
    print(f"  NMI - Corrected:         {metrics.get('nmi_corrected', 0):.4f} (preserve)")
    print(f"  ARI - Raw:               {metrics.get('ari_raw', 0):.4f}")
    print(f"  ARI - Corrected:         {metrics.get('ari_corrected', 0):.4f} (preserve)")

    # NEW: Variance-Aware DEG Preservation
    if "within_condition_variance_preservation" in metrics:
        print("\n[Variance-Aware DEG Preservation] ⭐ NEW FRAMEWORK!")

        # Variance collapse warning (prominent display)
        if metrics.get("variance_collapse_detected", False):
            print("  " + "=" * 56)
            print("  ⚠️  WARNING: VARIANCE COLLAPSE DETECTED!")
            print("  This method may be over-correcting and destroying")
            print("  biological heterogeneity at the cellular level.")
            print("  " + "=" * 56)

        # Within-condition variance preservation (cell-level heterogeneity)
        within_pres = metrics.get('within_condition_variance_preservation', 0)
        print(f"\n  Within-Condition Variance Preservation: {within_pres:.4f}")
        if within_pres < 0.1:
            print("    ⚠️  < 0.1: Cell-level heterogeneity SEVERELY reduced (>90% loss)!")
        elif within_pres < 0.3:
            print("    ⚠️  < 0.3: Significant heterogeneity loss")
        elif within_pres < 0.5:
            print("    →  Moderate heterogeneity reduction")
        else:
            print("    ✓  Good preservation of cell-level diversity")

        # Condition variance preservation (condition signal)
        cond_pres = metrics.get('condition_variance_preservation', 0)
        print(f"  Condition Variance Preservation:        {cond_pres:.4f}")
        if cond_pres < 0.1:
            print("    ⚠️  < 0.1: Condition signal SEVERELY reduced!")
        elif cond_pres < 0.5:
            print("    ⚠️  < 0.5: Condition signal degraded")
        elif cond_pres < 0.7:
            print("    →  Moderate condition signal preservation")
        else:
            print("    ✓  Good preservation of condition signal")

        # SNR change
        snr_change = metrics.get('snr_change', 1.0)
        print(f"  Signal-to-Noise Ratio Change:           {snr_change:.4f}")
        if snr_change > 2.0 and within_pres < 0.2:
            print("    ⚠️  Suspicious SNR improvement (likely variance collapse)")
        elif snr_change > 1.2:
            print("    ✓  SNR improved")
        elif snr_change > 0.8:
            print("    →  SNR roughly maintained")
        else:
            print("    ↓  SNR degraded")

        # Absolute error metrics
        print(f"\n  Log FC MAE (absolute error):             {metrics.get('log_fc_mae', 0):.4f}")
        print(f"  Log FC RMSE:                             {metrics.get('log_fc_rmse', 0):.4f}")

        # Top DEG recovery
        if "top_deg_overlap" in metrics:
            print(f"\n  Top DEG Overlap (raw):                   {metrics.get('top_deg_overlap', 0):.4f}")
            if "top_deg_recovery_weighted" in metrics:
                print(f"  Top DEG Recovery (variance-weighted):    {metrics.get('top_deg_recovery_weighted', 0):.4f}")
            print(f"  N True DE Genes:                         {metrics.get('n_true_de_genes', 0):.0f}")

    if "variance_batch_mean" in metrics:
        print("\n[Variance Decomposition]")
        print(f"  Batch Variance (Raw):    {metrics.get('variance_batch_mean', 0):.4f}")
        print(f"  Batch Variance (Corr):   {metrics.get('variance_batch_mean_corrected', 0):.4f} ↓")
        print(f"  Condition Variance (Raw):{metrics.get('variance_condition_mean', 0):.4f}")
        print(f"  Condition Variance (Corr):{metrics.get('variance_condition_mean_corrected', 0):.4f} (preserve)")

    if "pearson_global" in metrics:
        print("\n[Reconstruction Quality]")
        print(f"  Pearson (global):        {metrics.get('pearson_global', 0):.4f}")
        print(f"  Pearson (gene median):   {metrics.get('pearson_gene_median', 0):.4f}")
        print(f"  RMSE:                    {metrics.get('rmse', 0):.4f}")

    print("=" * 60 + "\n")
