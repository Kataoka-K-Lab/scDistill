"""Optional / experimental: teacher-derived gene-importance weights (weighted-PCA).

This is an OPT-IN sub-option, not part of the default training path. Benchmarking
showed that weighted-PCA gene weighting is not helpful in most scenarios, so it is
kept here as an explicit, importable utility rather than wired into the encoder/
decoder training. Import it directly when you want to experiment with it::

    from scdistill.nn.gene_weights import compute_loading_weights

It is intentionally NOT exported from ``scdistill.nn`` and has no effect unless
you pass the resulting weights into a custom training loop.

The original MLP-specific weighted gene-wise correlation loss
(``weighted_gene_wise_correlation_loss``) that consumed these weights lived in the
pre-refactor monolith ``nn/distillation.py`` and is preserved on the
``backup/pre-integration-local-master`` branch. It is not ported here because the
current encoder/decoder architecture trains with an NB likelihood and has no
gene-wise correlation-loss hook for the weights to plug into.
"""

import numpy as np


def compute_loading_weights(
    loadings: np.ndarray,
    variance_ratio: np.ndarray,
    n_top_pcs: int = 50,
    floor: float = 0.1,
) -> np.ndarray:
    """Compute gene importance weights from PCA loadings.

    Gene importance is based on how much each gene contributed to the teacher's
    latent space: genes used to build Z* receive higher weights. This differs
    from HVG selection (which targets high-variance "noisy" genes) by instead
    emphasising genes that define the structure, which can help preserve weak but
    consistent biological signals.

    Parameters
    ----------
    loadings : np.ndarray
        PCA loadings (n_genes, n_pcs), e.g. from ``adata.varm['PCs']``.
    variance_ratio : np.ndarray
        Explained variance ratio (n_pcs,), e.g. from
        ``adata.uns['pca']['variance_ratio']``.
    n_top_pcs : int, default=50
        Number of top PCs to use for weighting.
    floor : float, default=0.1
        Minimum (relative) weight so no gene is completely ignored.

    Returns
    -------
    gene_weights : np.ndarray
        Normalized gene importance weights (n_genes,), in (0, 1].
    """
    # Use top PCs only
    n_pcs = min(n_top_pcs, loadings.shape[1], len(variance_ratio))
    loadings_top = loadings[:, :n_pcs]
    var_ratio_top = variance_ratio[:n_pcs]

    # Weight = |Loading| x eigenvalue contribution:  S_g = sum_k |L_{g,k}| * lambda_k
    gene_scores = np.abs(loadings_top) @ var_ratio_top  # (n_genes,)

    # Normalize, apply floor, re-normalize to (0, 1]
    denom = gene_scores.max()
    if denom <= 0:
        # Degenerate PCA (all-zero loadings) -> uniform weights
        return np.ones_like(gene_scores)
    gene_scores = gene_scores / denom
    gene_weights = gene_scores + floor
    gene_weights = gene_weights / gene_weights.max()

    return gene_weights
