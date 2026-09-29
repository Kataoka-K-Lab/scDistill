"""Test: Batch Distance Preservation Loss

Add a loss term that preserves inter-batch distances:
  L_batch_dist = |dist(Z_student_b1, Z_student_b2) - dist(Z_teacher_b1, Z_teacher_b2)|

This should prevent the MLP from changing relative batch positions.
"""

import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from tqdm import tqdm
from sklearn.metrics import silhouette_score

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


def train_with_batch_distance_loss(
    X: np.ndarray,
    Z_teacher: np.ndarray,
    batch_indices: dict,
    unique_batches: np.ndarray,
    lambda_batch_dist: float = 1.0,
    n_epochs: int = 200,
    lr: float = 1e-3,
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
):
    """Train MLP with batch distance preservation loss."""

    print(f"\n{'='*60}")
    print(f"Training with lambda_batch_dist = {lambda_batch_dist}")
    print(f"{'='*60}")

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

    # Batch indices as tensors
    idx_b1 = torch.from_numpy(batch_indices[unique_batches[0]]).to(device)
    idx_b2 = torch.from_numpy(batch_indices[unique_batches[1]]).to(device)

    # Compute teacher inter-batch distance (target)
    teacher_centroid_b1 = z_teacher[idx_b1].mean(dim=0)
    teacher_centroid_b2 = z_teacher[idx_b2].mean(dim=0)
    teacher_inter_dist = torch.norm(teacher_centroid_b1 - teacher_centroid_b2)
    print(f"Teacher inter-batch distance: {teacher_inter_dist.item():.2f}")

    # Optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # Training
    history = {
        'loss_total': [],
        'loss_distill': [],
        'loss_batch_dist': [],
        'loss_recon': [],
        'student_inter_dist': [],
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

        # 3. Batch distance preservation loss
        student_centroid_b1 = U[idx_b1].mean(dim=0)
        student_centroid_b2 = U[idx_b2].mean(dim=0)
        student_inter_dist = torch.norm(student_centroid_b1 - student_centroid_b2)

        # Loss: minimize |student_dist - teacher_dist|
        loss_batch_dist = torch.abs(student_inter_dist - teacher_inter_dist)

        # 4. Reconstruction loss
        x_recon = model.decode(U, x_input=x)
        loss_recon = F.mse_loss(x_recon, x)

        # Total loss
        loss = loss_distill + 2.0 * loss_cosine + loss_recon + lambda_batch_dist * loss_batch_dist

        # Backward
        loss.backward()
        optimizer.step()

        # Record
        history['loss_total'].append(loss.item())
        history['loss_distill'].append(loss_distill.item())
        history['loss_batch_dist'].append(loss_batch_dist.item())
        history['loss_recon'].append(loss_recon.item())
        history['student_inter_dist'].append(student_inter_dist.item())

        pbar.set_postfix({
            'loss': f"{loss.item():.2f}",
            'batch_dist': f"{loss_batch_dist.item():.2f}",
            'student_dist': f"{student_inter_dist.item():.0f}",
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

    # 1. Inter-batch distance
    teacher_b1 = Z_teacher[batch_indices[unique_batches[0]]].mean(axis=0)
    teacher_b2 = Z_teacher[batch_indices[unique_batches[1]]].mean(axis=0)
    student_b1 = Z_student[batch_indices[unique_batches[0]]].mean(axis=0)
    student_b2 = Z_student[batch_indices[unique_batches[1]]].mean(axis=0)

    teacher_dist = np.linalg.norm(teacher_b1 - teacher_b2)
    student_dist = np.linalg.norm(student_b1 - student_b2)

    print(f"\nInter-batch Distance:")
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
    """Compare training with and without batch distance loss."""

    # Load data
    X, Z_teacher, batch_indices, unique_batches = load_and_prepare_data()

    results = {}

    # 1. Baseline (no batch distance loss)
    print("\n" + "=" * 60)
    print("BASELINE (lambda_batch_dist = 0)")
    print("=" * 60)

    _, Z_student_baseline, _ = train_with_batch_distance_loss(
        X, Z_teacher, batch_indices, unique_batches,
        lambda_batch_dist=0.0,
        n_epochs=200,
    )
    results['baseline'] = evaluate_results(
        Z_teacher, Z_student_baseline, batch_indices, unique_batches
    )

    # 2. With batch distance loss (lambda = 0.1)
    print("\n" + "=" * 60)
    print("WITH BATCH DISTANCE LOSS (lambda = 0.1)")
    print("=" * 60)

    _, Z_student_01, _ = train_with_batch_distance_loss(
        X, Z_teacher, batch_indices, unique_batches,
        lambda_batch_dist=0.1,
        n_epochs=200,
    )
    results['lambda_0.1'] = evaluate_results(
        Z_teacher, Z_student_01, batch_indices, unique_batches
    )

    # 3. With batch distance loss (lambda = 1.0)
    print("\n" + "=" * 60)
    print("WITH BATCH DISTANCE LOSS (lambda = 1.0)")
    print("=" * 60)

    _, Z_student_10, _ = train_with_batch_distance_loss(
        X, Z_teacher, batch_indices, unique_batches,
        lambda_batch_dist=1.0,
        n_epochs=200,
    )
    results['lambda_1.0'] = evaluate_results(
        Z_teacher, Z_student_10, batch_indices, unique_batches
    )

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"\n{'Setting':<20} {'Dist Ratio':<12} {'Sil(batch)':<12} {'Correlation':<12}")
    print("-" * 56)
    for name, r in results.items():
        print(f"{name:<20} {r['dist_ratio']:.2f}x        {r['sil_student']:.4f}       {r['mean_corr']:.4f}")

    print("\n✓ Lower dist_ratio (closer to 1.0) = better batch distance preservation")
    print("✓ Lower sil(batch) = better batch mixing")
    print("✓ Higher correlation = better teacher reproduction")


if __name__ == "__main__":
    main()
