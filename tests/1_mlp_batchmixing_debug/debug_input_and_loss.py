"""Debug script: Investigate MLP input (X) and distillation loss per batch.

Key questions:
1. Does input X have batch-specific patterns that MLP can exploit?
2. Is distillation loss uniform across batches?
3. Where does the batch separation come from in Student?
"""

import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from pathlib import Path
from scipy.stats import pearsonr
from sklearn.decomposition import PCA

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from scdistill import scDistill
import scanpy as sc

# Paths
DATA_DIR = Path(__file__).parent.parent.parent / "simulation" / "results" / "scenario1"
OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)


def load_data():
    """Load scenario1 simulation data."""
    print("=" * 60)
    print("Loading data...")
    print("=" * 60)

    adata = sc.read_h5ad(DATA_DIR / "data.h5ad")
    print(f"Data shape: {adata.shape}")

    return adata


def analyze_input_x(adata):
    """Analyze input X for batch-specific patterns."""
    print("\n" + "=" * 60)
    print("Analyzing Input X (gene expression) for batch patterns")
    print("=" * 60)

    # Get X
    X = adata.X
    if hasattr(X, 'toarray'):
        X = X.toarray()
    X = X.astype(np.float32)

    batch_labels = adata.obs['batch'].values
    unique_batches = np.unique(batch_labels)

    print(f"X shape: {X.shape}")
    print(f"X mean: {X.mean():.4f}, std: {X.std():.4f}")

    # 1. PCA on X to visualize batch structure
    print("\n--- PCA on input X ---")
    pca = PCA(n_components=50)
    X_pca = pca.fit_transform(X)

    # Batch centroids in PCA space
    for batch in unique_batches:
        mask = batch_labels == batch
        centroid = X_pca[mask].mean(axis=0)
        print(f"Batch {batch}: n={mask.sum()}, PCA centroid L2 norm: {np.linalg.norm(centroid):.4f}")

    # Inter-batch distance in PCA space
    b1_mask = batch_labels == unique_batches[0]
    b2_mask = batch_labels == unique_batches[1]

    b1_centroid = X_pca[b1_mask].mean(axis=0)
    b2_centroid = X_pca[b2_mask].mean(axis=0)
    pca_inter_dist = np.linalg.norm(b1_centroid - b2_centroid)
    print(f"PCA inter-batch distance: {pca_inter_dist:.4f}")

    # 2. Per-gene mean difference between batches
    print("\n--- Per-gene batch differences ---")
    X_b1 = X[b1_mask]
    X_b2 = X[b2_mask]

    gene_means_b1 = X_b1.mean(axis=0)
    gene_means_b2 = X_b2.mean(axis=0)
    gene_diff = gene_means_b2 - gene_means_b1

    print(f"Mean gene expression diff (B2 - B1): {gene_diff.mean():.4f}")
    print(f"Std of gene diffs: {gene_diff.std():.4f}")
    print(f"Max |diff|: {np.abs(gene_diff).max():.4f}")
    print(f"Genes with |diff| > 0.5: {(np.abs(gene_diff) > 0.5).sum()}")
    print(f"Genes with |diff| > 1.0: {(np.abs(gene_diff) > 1.0).sum()}")

    # 3. Silhouette-like batch separability in input X
    # Using PCA space
    from sklearn.metrics import silhouette_score
    sil_x = silhouette_score(X_pca, batch_labels)
    print(f"\nSilhouette score (batch) in PCA(X): {sil_x:.4f}")
    print("  Note: Higher = more batch-separated input (problematic)")

    return X, X_pca, batch_labels


def train_and_analyze_loss(adata, X):
    """Train model and analyze distillation loss per batch."""
    print("\n" + "=" * 60)
    print("Training model and analyzing loss per batch")
    print("=" * 60)

    batch_labels = adata.obs['batch'].values
    unique_batches = np.unique(batch_labels)

    # Setup and train
    scDistill.setup_anndata(adata, batch_key="batch")
    model = scDistill(
        adata=adata,
        n_hidden=128,
        n_layers_encoder=2,
        n_layers_decoder=2,
    )
    model.train(max_epochs=200, early_stopping=True, patience=10)

    # Get representations
    Z_teacher = model.get_teacher_representation()
    Z_student = model.get_latent_representation()

    print(f"\nZ_teacher shape: {Z_teacher.shape}")
    print(f"Z_student shape: {Z_student.shape}")

    # Analyze per-batch distillation loss
    print("\n--- Per-batch Distillation Loss ---")
    for batch in unique_batches:
        mask = batch_labels == batch
        n_cells = mask.sum()

        Z_t_batch = Z_teacher[mask]
        Z_s_batch = Z_student[mask]

        # MSE loss
        mse = ((Z_s_batch - Z_t_batch) ** 2).mean()

        # Cosine similarity
        Z_t_norm = Z_t_batch / np.linalg.norm(Z_t_batch, axis=1, keepdims=True)
        Z_s_norm = Z_s_batch / np.linalg.norm(Z_s_batch, axis=1, keepdims=True)
        cosine_sim = (Z_t_norm * Z_s_norm).sum(axis=1).mean()

        print(f"Batch {batch} (n={n_cells}):")
        print(f"  MSE loss: {mse:.4f}")
        print(f"  Cosine similarity: {cosine_sim:.4f}")

    # Analyze batch centroid shift
    print("\n--- Batch Centroid Analysis ---")
    for batch in unique_batches:
        mask = batch_labels == batch

        teacher_centroid = Z_teacher[mask].mean(axis=0)
        student_centroid = Z_student[mask].mean(axis=0)

        # Shift vector
        shift = student_centroid - teacher_centroid
        shift_norm = np.linalg.norm(shift)

        print(f"Batch {batch}:")
        print(f"  Teacher centroid L2: {np.linalg.norm(teacher_centroid):.4f}")
        print(f"  Student centroid L2: {np.linalg.norm(student_centroid):.4f}")
        print(f"  Centroid shift (Student - Teacher) L2: {shift_norm:.4f}")

    # Key insight: Are the shifts in the same direction?
    print("\n--- Shift Direction Analysis ---")
    shifts = []
    for batch in unique_batches:
        mask = batch_labels == batch
        teacher_centroid = Z_teacher[mask].mean(axis=0)
        student_centroid = Z_student[mask].mean(axis=0)
        shifts.append(student_centroid - teacher_centroid)

    shift_b1, shift_b2 = shifts
    shift_cosine = np.dot(shift_b1, shift_b2) / (np.linalg.norm(shift_b1) * np.linalg.norm(shift_b2))
    print(f"Cosine similarity between batch shifts: {shift_cosine:.4f}")
    print("  -> If ~1.0: Shifts are parallel (global offset, OK)")
    print("  -> If ~0.0: Shifts are orthogonal (problematic)")
    print("  -> If ~-1.0: Shifts are opposite (increases batch distance!)")

    # Calculate expected vs actual inter-batch distance
    teacher_b1 = Z_teacher[batch_labels == unique_batches[0]].mean(axis=0)
    teacher_b2 = Z_teacher[batch_labels == unique_batches[1]].mean(axis=0)
    student_b1 = Z_student[batch_labels == unique_batches[0]].mean(axis=0)
    student_b2 = Z_student[batch_labels == unique_batches[1]].mean(axis=0)

    teacher_inter = np.linalg.norm(teacher_b1 - teacher_b2)
    student_inter = np.linalg.norm(student_b1 - student_b2)

    print(f"\nTeacher inter-batch distance: {teacher_inter:.4f}")
    print(f"Student inter-batch distance: {student_inter:.4f}")
    print(f"Ratio (Student/Teacher): {student_inter/teacher_inter:.2f}x")

    return model, Z_teacher, Z_student


def plot_analysis(X_pca, Z_teacher, Z_student, batch_labels):
    """Create diagnostic plots."""
    print("\n" + "=" * 60)
    print("Creating diagnostic plots...")
    print("=" * 60)

    unique_batches = np.unique(batch_labels)
    colors = ['blue', 'orange']

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # 1. Input X PCA - batch coloring
    ax = axes[0, 0]
    for i, batch in enumerate(unique_batches):
        mask = batch_labels == batch
        ax.scatter(X_pca[mask, 0], X_pca[mask, 1], c=colors[i], alpha=0.3, s=5, label=f'Batch {batch}')
    ax.set_xlabel('PC1')
    ax.set_ylabel('PC2')
    ax.set_title('Input X (PCA) - Batch Coloring')
    ax.legend()

    # 2. Teacher latent - batch coloring
    ax = axes[0, 1]
    for i, batch in enumerate(unique_batches):
        mask = batch_labels == batch
        ax.scatter(Z_teacher[mask, 0], Z_teacher[mask, 1], c=colors[i], alpha=0.3, s=5, label=f'Batch {batch}')
    ax.set_xlabel('Dim 0')
    ax.set_ylabel('Dim 1')
    ax.set_title('Teacher (Harmony) - Batch Coloring')
    ax.legend()

    # 3. Student latent - batch coloring
    ax = axes[0, 2]
    for i, batch in enumerate(unique_batches):
        mask = batch_labels == batch
        ax.scatter(Z_student[mask, 0], Z_student[mask, 1], c=colors[i], alpha=0.3, s=5, label=f'Batch {batch}')
    ax.set_xlabel('Dim 0')
    ax.set_ylabel('Dim 1')
    ax.set_title('Student (MLP) - Batch Coloring')
    ax.legend()

    # 4. Teacher vs Student scatter (first 2 dims) with batch coloring
    ax = axes[1, 0]
    for i, batch in enumerate(unique_batches):
        mask = batch_labels == batch
        ax.scatter(Z_teacher[mask, 0], Z_student[mask, 0], c=colors[i], alpha=0.3, s=5, label=f'Batch {batch}')
    ax.plot([Z_teacher[:, 0].min(), Z_teacher[:, 0].max()],
            [Z_teacher[:, 0].min(), Z_teacher[:, 0].max()], 'k--', alpha=0.5)
    ax.set_xlabel('Teacher Dim 0')
    ax.set_ylabel('Student Dim 0')
    ax.set_title('Teacher vs Student (Dim 0)')
    ax.legend()

    # 5. Per-batch MSE distribution
    ax = axes[1, 1]
    mse_per_cell = ((Z_student - Z_teacher) ** 2).mean(axis=1)
    for i, batch in enumerate(unique_batches):
        mask = batch_labels == batch
        ax.hist(mse_per_cell[mask], bins=50, alpha=0.5, label=f'Batch {batch}', color=colors[i])
    ax.set_xlabel('MSE (per cell)')
    ax.set_ylabel('Count')
    ax.set_title('Distillation Loss Distribution by Batch')
    ax.legend()

    # 6. Centroid shift visualization
    ax = axes[1, 2]
    for i, batch in enumerate(unique_batches):
        mask = batch_labels == batch
        tc = Z_teacher[mask].mean(axis=0)[:2]
        sc = Z_student[mask].mean(axis=0)[:2]

        ax.scatter(*tc, c=colors[i], marker='o', s=200, edgecolors='black', label=f'Teacher B{batch}')
        ax.scatter(*sc, c=colors[i], marker='s', s=200, edgecolors='black', label=f'Student B{batch}')
        ax.arrow(tc[0], tc[1], sc[0] - tc[0], sc[1] - tc[1],
                 head_width=50, head_length=30, fc='gray', ec='gray', alpha=0.7)

    ax.set_xlabel('Dim 0')
    ax.set_ylabel('Dim 1')
    ax.set_title('Centroid Shifts: Teacher → Student')
    ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'input_and_loss_analysis.png', dpi=150)
    plt.savefig(OUTPUT_DIR / 'input_and_loss_analysis.pdf')
    print(f"Saved: {OUTPUT_DIR / 'input_and_loss_analysis.png'}")

    plt.close()


def main():
    """Main analysis function."""
    print("=" * 60)
    print("MLP Input and Loss Analysis - Scenario 1")
    print("=" * 60)

    # Load data
    adata = load_data()

    # Analyze input X
    X, X_pca, batch_labels = analyze_input_x(adata)

    # Train and analyze loss
    model, Z_teacher, Z_student = train_and_analyze_loss(adata, X)

    # Plot
    plot_analysis(X_pca, Z_teacher, Z_student, batch_labels)

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    # Key question: Is the problem in input X or in the learning?
    from sklearn.metrics import silhouette_score

    sil_x = silhouette_score(X_pca, batch_labels)
    sil_teacher = silhouette_score(Z_teacher, batch_labels)
    sil_student = silhouette_score(Z_student, batch_labels)

    print(f"Batch Silhouette Scores (lower = better mixing):")
    print(f"  Input X (PCA): {sil_x:.4f}")
    print(f"  Teacher (Harmony): {sil_teacher:.4f}")
    print(f"  Student (MLP): {sil_student:.4f}")

    if sil_x > 0.1:
        print("\n⚠️  Input X has significant batch structure!")
        print("   MLP may be exploiting batch-specific patterns in input.")
    elif sil_student > sil_teacher + 0.01:
        print("\n⚠️  Student has worse batch mixing than Teacher!")
        print("   The distillation is not fully transferring batch correction.")


if __name__ == "__main__":
    main()
