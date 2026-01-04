"""Task 2: Latent Space Evaluation using scib-metrics."""
import numpy as np
from typing import Dict
from anndata import AnnData
from sklearn.metrics import silhouette_score
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score

# Check scib-metrics availability
try:
    from scib_metrics.nearest_neighbors import NeighborsResults
    from scib_metrics import ilisi_knn, clisi_knn, silhouette_batch, graph_connectivity

    SCIB_AVAILABLE = True
except ImportError:
    SCIB_AVAILABLE = False


def evaluate_latent_space(
    model,
    adata: AnnData,
    batch_key: str = "batch",
    celltype_key: str = "celltype",
    condition_key: str = "condition",
) -> Dict[str, float]:
    """Evaluate latent space quality using scib-metrics.

    Computes both teacher (Harmony) and student (MLP) embeddings
    and evaluates batch correction and bio conservation.

    Parameters
    ----------
    model : scDistill
        Trained scDistill model
    adata : AnnData
        Data with batch/celltype/condition columns
    batch_key : str
        Column for batch labels
    celltype_key : str
        Column for cell type labels
    condition_key : str
        Column for condition labels

    Returns
    -------
    metrics : dict
        Dictionary with all scib-metrics for teacher and student
    """
    # Get embeddings
    Z_teacher = model.get_teacher_representation()
    Z_student = model.get_latent_representation()

    # Get labels
    batch_labels = adata.obs[batch_key].values
    celltype_labels = adata.obs[celltype_key].values
    condition_labels = adata.obs[condition_key].values

    metrics = {}

    # Evaluate both teacher and student
    for name, embedding in [("teacher", Z_teacher), ("student", Z_student)]:
        prefix = f"{name}_"

        # Convert to proper format
        embedding = np.asarray(embedding)

        # Batch correction metrics
        metrics.update(
            _compute_batch_metrics(embedding, batch_labels, celltype_labels, prefix)
        )

        # Bio conservation metrics
        metrics.update(
            _compute_bio_metrics(embedding, celltype_labels, prefix)
        )

        # Condition preservation (condition ASW)
        try:
            cond_asw = silhouette_score(embedding, condition_labels)
            metrics[f"{prefix}condition_asw"] = (cond_asw + 1) / 2  # Scale to 0-1
        except Exception as e:
            print(f"  Warning: condition_asw failed for {name}: {e}")
            metrics[f"{prefix}condition_asw"] = np.nan

    return metrics


def _compute_batch_metrics(
    embedding: np.ndarray,
    batch_labels: np.ndarray,
    celltype_labels: np.ndarray,
    prefix: str,
) -> Dict[str, float]:
    """Compute batch correction metrics."""
    metrics = {}

    if SCIB_AVAILABLE:
        try:
            # Compute neighbors once
            from pynndescent import NNDescent

            index = NNDescent(embedding, n_neighbors=91, metric="euclidean")
            indices, distances = index.query(embedding, k=91)
            neighbors = NeighborsResults(indices=indices, distances=distances)

            # iLISI
            ilisi = ilisi_knn(neighbors, batch_labels)
            metrics[f"{prefix}ilisi"] = float(np.median(ilisi))

            # Silhouette batch (using scib-metrics)
            sil_batch = silhouette_batch(embedding, batch_labels, celltype_labels)
            metrics[f"{prefix}silhouette_batch"] = float(sil_batch)

            # Graph connectivity
            gc = graph_connectivity(neighbors, celltype_labels)
            metrics[f"{prefix}graph_connectivity"] = float(gc)

        except Exception as e:
            print(f"  Warning: scib-metrics failed for batch: {e}")
            metrics[f"{prefix}ilisi"] = np.nan
            metrics[f"{prefix}silhouette_batch"] = np.nan
            metrics[f"{prefix}graph_connectivity"] = np.nan
    else:
        # Fallback: use sklearn silhouette
        try:
            sil = silhouette_score(embedding, batch_labels)
            # For batch, lower is better, so we invert
            metrics[f"{prefix}silhouette_batch"] = float(sil)
        except Exception:
            metrics[f"{prefix}silhouette_batch"] = np.nan

        metrics[f"{prefix}ilisi"] = np.nan
        metrics[f"{prefix}graph_connectivity"] = np.nan

    return metrics


def _compute_bio_metrics(
    embedding: np.ndarray,
    celltype_labels: np.ndarray,
    prefix: str,
) -> Dict[str, float]:
    """Compute biological conservation metrics."""
    metrics = {}

    # Silhouette for cell types (higher is better)
    try:
        sil_label = silhouette_score(embedding, celltype_labels)
        metrics[f"{prefix}silhouette_label"] = float((sil_label + 1) / 2)  # Scale 0-1
    except Exception as e:
        print(f"  Warning: silhouette_label failed: {e}")
        metrics[f"{prefix}silhouette_label"] = np.nan

    # NMI and ARI using KMeans clustering
    try:
        n_clusters = len(np.unique(celltype_labels))
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(embedding)

        nmi = normalized_mutual_info_score(celltype_labels, cluster_labels)
        ari = adjusted_rand_score(celltype_labels, cluster_labels)

        metrics[f"{prefix}nmi"] = float(nmi)
        metrics[f"{prefix}ari"] = float(ari)
    except Exception as e:
        print(f"  Warning: nmi/ari failed: {e}")
        metrics[f"{prefix}nmi"] = np.nan
        metrics[f"{prefix}ari"] = np.nan

    # cLISI if scib-metrics available
    if SCIB_AVAILABLE:
        try:
            from pynndescent import NNDescent

            index = NNDescent(embedding, n_neighbors=91, metric="euclidean")
            indices, distances = index.query(embedding, k=91)
            neighbors = NeighborsResults(indices=indices, distances=distances)

            clisi = clisi_knn(neighbors, celltype_labels)
            metrics[f"{prefix}clisi"] = float(np.median(clisi))
        except Exception as e:
            print(f"  Warning: clisi failed: {e}")
            metrics[f"{prefix}clisi"] = np.nan
    else:
        metrics[f"{prefix}clisi"] = np.nan

    return metrics
