"""Test: Batch Distance Preservation Loss v3 - Prototype-based

Key improvements:
1. Use K prototypes per batch (not just 1 centroid)
2. K = 16-64 cluster centroids per batch
3. Match inter-batch distances for all K prototype pairs
4. This gives K times more gradient signal
"""

import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from tqdm import tqdm
from sklearn.metrics import silhouette_score
from sklearn.cluster import KMeans

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

import scanpy as sc
from scdistill.nn.distillation import DistillationMLP

# Paths
DATA_DIR = Path(__file__).parent.parent.parent / "simulation" / "results" / "scenario1"
OUTPUT_DIR = Path(__file__).parent / "output"


def load_and_prepare_data():
    """Load data and compute teacher embeddings."""
    print("Loading data...")
    adata = sc.read_h5ad(DATA_DIR / "data.h5ad")

    # Prepare input
    X = adata.X
    if hasattr(X, 'toarray'):
        X = X.toarray()
    X = X.astype(np.float32)

    # Get batch labels
    batch_labels = adata.obs['batch'].values
    unique_batches = np.unique(batch_labels)

    # Create batch indices
    batch_indices = {b: np.where(batch_labels == b)[0] for b in unique_batches}

    # Compute PCA
    print("Computing PCA...")
    sc.pp.pca(adata, n_comps=50)
    X_pca = adata.obsm['X_pca'].copy()

    # Apply Harmony
    print("Applying Harmony...")
    from scdistill.teachers.harmony import HarmonyTeacher
    import pandas as pd

    batch_codes = pd.Categorical(batch_labels).codes
    teacher = HarmonyTeacher()
    Z_teacher = teacher.fit_transform(
        X_pca=X_pca,
        batch_labels=batch_codes,
        obs=adata.obs,
        verbose=True,
        adata=adata,
        batch_key='batch',
    )

    return X, Z_teacher, batch_indices, unique_batches


def compute_prototype_assignments(Z: np.ndarray, batch_indices: dict, n_prototypes: int = 16):
    """Compute K-means prototype assignments for each batch."""
    assignments = {}
    centroids = {}

    for batch, indices in batch_indices.items():
        Z_batch = Z[indices]
        kmeans = KMeans(n_clusters=n_prototypes, random_state=42, n_init=10)
        labels = kmeans.fit_predict(Z_batch)

        assignments[batch] = {
            'indices': indices,
            'labels': labels,
            'n_prototypes': n_prototypes,
        }
        centroids[batch] = kmeans.cluster_centers_

    return assignments, centroids


def compute_prototype_distances(centroids: dict, unique_batches):
    """Compute inter-batch distances between all prototype pairs."""
    b1, b2 = unique_batches[0], unique_batches[1]
    c1 = centroids[b1]  # (K, dim)
    c2 = centroids[b2]  # (K, dim)

    # Pairwise distances: ||c1[i] - c2[i]||
    # Assume prototypes are aligned by index (k-means on mixed data would be better,
    # but this is simpler for now)
    distances = np.linalg.norm(c1 - c2, axis=1)  # (K,)
    return distances


def train_with_prototype_loss(
    X: np.ndarray,
    Z_teacher: np.ndarray,
    batch_indices: dict,
    unique_batches: np.ndarray,
    lambda_batch_dist: float = 1.0,
    n_prototypes: int = 16,
    n_epochs: int = 200,
    lr: float = 1e-3,
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
):
    """Train MLP with prototype-based batch distance preservation loss."""

    print(f"\n{'='*60}")
    print(f"Training with lambda_batch_dist = {lambda_batch_dist}")
    print(f"Using {n_prototypes} prototypes per batch")
    print(f"{'='*60}")

    # Compute teacher prototypes
    print("Computing teacher prototypes...")
    assignments, teacher_centroids = compute_prototype_assignments(
        Z_teacher, batch_indices, n_prototypes
    )

    # Compute teacher inter-batch distances for each prototype pair
    teacher_distances = compute_prototype_distances(teacher_centroids, unique_batches)
    print(f"Teacher prototype distances: mean={teacher_distances.mean():.2f}, "
          f"min={teacher_distances.min():.2f}, max={teacher_distances.max():.2f}")

    # Create model
    model = DistillationMLP(
        input_dim=X.shape[1],
        latent_dim=Z_teacher.shape[1],
        hidden_dim=128,
        n_layers_encoder=2,
        n_layers_decoder=2,
        dropout=0.1,
        reconstruction_loss='mse',
    ).to(device)

    # Tensors
    x = torch.from_numpy(X).float().to(device)
    z_teacher = torch.from_numpy(Z_teacher).float().to(device)

    # Teacher distances as tensor
    teacher_dists_tensor = torch.from_numpy(teacher_distances).float().to(device)

    # Batch info
    b1, b2 = unique_batches[0], unique_batches[1]
    idx_b1 = batch_indices[b1]
    idx_b2 = batch_indices[b2]
    labels_b1 = assignments[b1]['labels']  # (n_cells_b1,)
    labels_b2 = assignments[b2]['labels']  # (n_cells_b2,)

    # Optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # Training
    history = {
        'loss_total': [],
        'loss_distill': [],
        'loss_batch_dist': [],
        'loss_recon': [],
        'mean_dist_ratio': [],
    }

    best_loss = float('inf')
    patience_counter = 0
    patience = 10

    pbar = tqdm(range(n_epochs), desc="Training")
    for epoch in pbar:
        model.train()
        optimizer.zero_grad()

        # Forward
        U = model(x)

        # 1. Distillation loss (MSE)
        loss_distill = F.mse_loss(U, z_teacher)

        # 2. Cosine loss
        cosine_sim = F.cosine_similarity(U, z_teacher, dim=1).mean()
        loss_cosine = 1.0 - cosine_sim

        # 3. Prototype-based batch distance preservation loss
        U_b1 = U[idx_b1]  # (n_cells_b1, dim)
        U_b2 = U[idx_b2]  # (n_cells_b2, dim)

        # Compute student prototypes (centroids per cluster)
        student_centroids_b1 = torch.zeros(n_prototypes, U.shape[1], device=device)
        student_centroids_b2 = torch.zeros(n_prototypes, U.shape[1], device=device)

        for k in range(n_prototypes):
            mask_b1 = torch.tensor(labels_b1 == k, device=device)
            mask_b2 = torch.tensor(labels_b2 == k, device=device)

            if mask_b1.sum() > 0:
                student_centroids_b1[k] = U_b1[mask_b1].mean(dim=0)
            if mask_b2.sum() > 0:
                student_centroids_b2[k] = U_b2[mask_b2].mean(dim=0)

        # Student inter-batch distances per prototype
        student_dists = torch.norm(student_centroids_b1 - student_centroids_b2, dim=1)  # (K,)

        # Relative error for each prototype pair
        eps = 1e-8
        dist_ratios = student_dists / (teacher_dists_tensor + eps)
        loss_batch_dist = ((dist_ratios - 1.0) ** 2).mean()  # Mean over K prototypes

        # 4. Reconstruction loss
        x_recon = model.decode(U, x_input=x)
        loss_recon = F.mse_loss(x_recon, x)

        # Total loss
        loss = loss_distill + 2.0 * loss_cosine + loss_recon + lambda_batch_dist * loss_batch_dist

        # Backward
        loss.backward()
        optimizer.step()

        # Record
        mean_ratio = dist_ratios.mean().item()
        history['loss_total'].append(loss.item())
        history['loss_distill'].append(loss_distill.item())
        history['loss_batch_dist'].append(loss_batch_dist.item())
        history['loss_recon'].append(loss_recon.item())
        history['mean_dist_ratio'].append(mean_ratio)

        pbar.set_postfix({
            'loss': f"{loss.item():.4f}",
            'batch_loss': f"{loss_batch_dist.item():.4f}",
            'mean_ratio': f"{mean_ratio:.2f}",
        })

        # Early stopping
        if loss.item() < best_loss - 1e-4:
            best_loss = loss.item()
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

    # Get final embeddings
    model.eval()
    with torch.no_grad():
        Z_student = model(x).cpu().numpy()

    return model, Z_student, history


def evaluate_results(Z_teacher, Z_student, batch_indices, unique_batches):
    """Evaluate batch mixing and biological signal preservation."""

    # Reconstruct batch labels
    n_cells = Z_teacher.shape[0]
    batch_labels = np.empty(n_cells, dtype=object)
    for b, indices in batch_indices.items():
        batch_labels[indices] = b

    print("\n" + "=" * 60)
    print("EVALUATION")
    print("=" * 60)

    # 1. Inter-batch distance (global)
    teacher_b1 = Z_teacher[batch_indices[unique_batches[0]]].mean(axis=0)
    teacher_b2 = Z_teacher[batch_indices[unique_batches[1]]].mean(axis=0)
    student_b1 = Z_student[batch_indices[unique_batches[0]]].mean(axis=0)
    student_b2 = Z_student[batch_indices[unique_batches[1]]].mean(axis=0)

    teacher_dist = np.linalg.norm(teacher_b1 - teacher_b2)
    student_dist = np.linalg.norm(student_b1 - student_b2)

    print(f"\nInter-batch Distance (Global):")
    print(f"  Teacher: {teacher_dist:.2f}")
    print(f"  Student: {student_dist:.2f}")
    print(f"  Ratio: {student_dist/teacher_dist:.2f}x")

    if abs(student_dist - teacher_dist) / teacher_dist < 0.1:
        print("  ✓ Distance preserved!")
    else:
        print("  ⚠️  Distance not preserved")

    # 2. Silhouette scores
    sil_teacher_batch = silhouette_score(Z_teacher, batch_labels)
    sil_student_batch = silhouette_score(Z_student, batch_labels)

    print(f"\nSilhouette (batch) - lower is better:")
    print(f"  Teacher: {sil_teacher_batch:.4f}")
    print(f"  Student: {sil_student_batch:.4f}")

    # 3. Teacher-Student correlation
    corrs = []
    for i in range(Z_teacher.shape[1]):
        c = np.corrcoef(Z_teacher[:, i], Z_student[:, i])[0, 1]
        corrs.append(c)
    mean_corr = np.mean(corrs)

    print(f"\nTeacher-Student Correlation:")
    print(f"  Mean: {mean_corr:.4f}")
    print(f"  Min: {np.min(corrs):.4f}")

    return {
        'teacher_dist': teacher_dist,
        'student_dist': student_dist,
        'dist_ratio': student_dist / teacher_dist,
        'sil_teacher': sil_teacher_batch,
        'sil_student': sil_student_batch,
        'mean_corr': mean_corr,
    }


def main():
    """Compare training with prototype-based loss."""

    # Load data
    X, Z_teacher, batch_indices, unique_batches = load_and_prepare_data()

    results = {}

    # Test different lambda values with K=16 prototypes
    configs = [
        {'lambda': 0.0, 'K': 16},
        {'lambda': 1.0, 'K': 16},
        {'lambda': 5.0, 'K': 16},
        {'lambda': 10.0, 'K': 16},
        {'lambda': 10.0, 'K': 32},  # More prototypes
    ]

    for cfg in configs:
        lam = cfg['lambda']
        K = cfg['K']
        name = f"lambda_{lam}_K{K}"

        print(f"\n{'='*60}")
        print(f"TESTING {name}")
        print(f"{'='*60}")

        _, Z_student, _ = train_with_prototype_loss(
            X, Z_teacher, batch_indices, unique_batches,
            lambda_batch_dist=lam,
            n_prototypes=K,
            n_epochs=200,
        )
        results[name] = evaluate_results(
            Z_teacher, Z_student, batch_indices, unique_batches
        )

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY (Prototype-based Loss)")
    print("=" * 60)
    print(f"\n{'Setting':<25} {'Dist Ratio':<12} {'Sil(batch)':<12} {'Correlation':<12}")
    print("-" * 61)
    for name, r in results.items():
        print(f"{name:<25} {r['dist_ratio']:.2f}x        {r['sil_student']:.4f}       {r['mean_corr']:.4f}")

    print("\n✓ Dist_ratio close to 1.0 = batch distance preserved")
    print("✓ Lower sil(batch) = better batch mixing")
    print("✓ Higher correlation = better teacher reproduction")


if __name__ == "__main__":
    main()
