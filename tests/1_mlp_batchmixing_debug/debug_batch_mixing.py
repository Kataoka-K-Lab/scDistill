"""Debug script: Why does Student have worse batch mixing than Teacher?

This script investigates:
1. Teacher vs Student latent representation comparison
2. Batch-wise distribution differences
3. Per-dimension Teacher-Student correlation
4. iLISI calculation breakdown
"""

import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import silhouette_score

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from scdistill import scDistill
from scdistill.teachers.harmony import HarmonyTeacher
import scanpy as sc
import anndata as ad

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
    print(f"Batches: {adata.obs['batch'].unique().tolist()}")
    print(f"Conditions: {adata.obs['condition'].unique().tolist()}")

    return adata


def train_model(adata):
    """Train scDistill model and return intermediate representations."""
    print("\n" + "=" * 60)
    print("Training model...")
    print("=" * 60)

    # Setup anndata first
    scDistill.setup_anndata(
        adata,
        batch_key="batch",
    )

    model = scDistill(
        adata=adata,
        n_hidden=128,
        n_layers_encoder=2,
        n_layers_decoder=2,
    )

    model.train(
        max_epochs=200,
        early_stopping=True,
        patience=10,
    )

    return model


def analyze_representations(model, adata):
    """Analyze Teacher vs Student representations."""
    print("\n" + "=" * 60)
    print("Analyzing representations...")
    print("=" * 60)

    Z_teacher = model.get_teacher_representation()
    Z_student = model.get_latent_representation()

    batch_labels = adata.obs['batch'].values
    condition_labels = adata.obs['condition'].values

    results = {}

    # 1. Basic stats
    print("\n--- Basic Statistics ---")
    print(f"Teacher shape: {Z_teacher.shape}")
    print(f"Student shape: {Z_student.shape}")
    print(f"Teacher mean: {Z_teacher.mean():.4f}, std: {Z_teacher.std():.4f}")
    print(f"Student mean: {Z_student.mean():.4f}, std: {Z_student.std():.4f}")

    results['teacher_mean'] = Z_teacher.mean()
    results['student_mean'] = Z_student.mean()
    results['teacher_std'] = Z_teacher.std()
    results['student_std'] = Z_student.std()

    # 2. Per-dimension correlation
    print("\n--- Per-dimension Teacher-Student Correlation ---")
    n_dims = min(Z_teacher.shape[1], Z_student.shape[1])
    dim_correlations = []
    for i in range(n_dims):
        corr, _ = pearsonr(Z_teacher[:, i], Z_student[:, i])
        dim_correlations.append(corr)

    dim_correlations = np.array(dim_correlations)
    print(f"Mean correlation: {np.mean(dim_correlations):.4f}")
    print(f"Min correlation: {np.min(dim_correlations):.4f} (dim {np.argmin(dim_correlations)})")
    print(f"Max correlation: {np.max(dim_correlations):.4f} (dim {np.argmax(dim_correlations)})")

    # Find dimensions with low correlation
    low_corr_dims = np.where(dim_correlations < 0.5)[0]
    print(f"Dimensions with correlation < 0.5: {len(low_corr_dims)}")
    if len(low_corr_dims) > 0:
        print(f"  Indices: {low_corr_dims[:10]}...")

    results['dim_correlations'] = dim_correlations

    # 3. Batch-wise analysis
    print("\n--- Batch-wise Analysis ---")
    unique_batches = np.unique(batch_labels)

    for batch in unique_batches:
        mask = batch_labels == batch
        n_cells = mask.sum()

        teacher_batch = Z_teacher[mask]
        student_batch = Z_student[mask]

        # Centroid
        teacher_centroid = teacher_batch.mean(axis=0)
        student_centroid = student_batch.mean(axis=0)

        # Centroid distance from overall mean
        teacher_dist = np.linalg.norm(teacher_centroid - Z_teacher.mean(axis=0))
        student_dist = np.linalg.norm(student_centroid - Z_student.mean(axis=0))

        print(f"Batch {batch} (n={n_cells}):")
        print(f"  Teacher centroid distance from mean: {teacher_dist:.4f}")
        print(f"  Student centroid distance from mean: {student_dist:.4f}")
        print(f"  Ratio (Student/Teacher): {student_dist/teacher_dist:.4f}")

    # 4. Inter-batch distance
    print("\n--- Inter-batch Distance ---")
    batch1_mask = batch_labels == unique_batches[0]
    batch2_mask = batch_labels == unique_batches[1]

    teacher_b1_centroid = Z_teacher[batch1_mask].mean(axis=0)
    teacher_b2_centroid = Z_teacher[batch2_mask].mean(axis=0)
    teacher_inter_dist = np.linalg.norm(teacher_b1_centroid - teacher_b2_centroid)

    student_b1_centroid = Z_student[batch1_mask].mean(axis=0)
    student_b2_centroid = Z_student[batch2_mask].mean(axis=0)
    student_inter_dist = np.linalg.norm(student_b1_centroid - student_b2_centroid)

    print(f"Teacher inter-batch distance: {teacher_inter_dist:.4f}")
    print(f"Student inter-batch distance: {student_inter_dist:.4f}")
    print(f"Ratio (Student/Teacher): {student_inter_dist/teacher_inter_dist:.4f}")

    results['teacher_inter_batch_dist'] = teacher_inter_dist
    results['student_inter_batch_dist'] = student_inter_dist

    # 5. Silhouette scores (batch)
    print("\n--- Silhouette Scores (Batch) ---")
    teacher_sil_batch = silhouette_score(Z_teacher, batch_labels)
    student_sil_batch = silhouette_score(Z_student, batch_labels)
    print(f"Teacher silhouette (batch): {teacher_sil_batch:.4f}")
    print(f"Student silhouette (batch): {student_sil_batch:.4f}")
    print("Note: For batch, LOWER is better (means better mixing)")

    results['teacher_sil_batch'] = teacher_sil_batch
    results['student_sil_batch'] = student_sil_batch

    # 6. Silhouette scores (condition)
    print("\n--- Silhouette Scores (Condition) ---")
    teacher_sil_cond = silhouette_score(Z_teacher, condition_labels)
    student_sil_cond = silhouette_score(Z_student, condition_labels)
    print(f"Teacher silhouette (condition): {teacher_sil_cond:.4f}")
    print(f"Student silhouette (condition): {student_sil_cond:.4f}")
    print("Note: For condition, HIGHER is better (means better separation)")

    results['teacher_sil_cond'] = teacher_sil_cond
    results['student_sil_cond'] = student_sil_cond

    return Z_teacher, Z_student, results


def analyze_teacher_harmony(adata):
    """Analyze Harmony teacher in detail."""
    print("\n" + "=" * 60)
    print("Analyzing Harmony Teacher in detail...")
    print("=" * 60)

    # Get raw PCA
    adata_copy = adata.copy()
    sc.pp.normalize_total(adata_copy, target_sum=1e4)
    sc.pp.log1p(adata_copy)
    sc.pp.highly_variable_genes(adata_copy, n_top_genes=2000)
    sc.pp.pca(adata_copy, n_comps=50)

    Z_pca = adata_copy.obsm['X_pca']
    batch_labels = adata.obs['batch'].values

    print(f"PCA shape: {Z_pca.shape}")

    # PCA batch separation
    unique_batches = np.unique(batch_labels)
    batch1_mask = batch_labels == unique_batches[0]
    batch2_mask = batch_labels == unique_batches[1]

    pca_b1 = Z_pca[batch1_mask].mean(axis=0)
    pca_b2 = Z_pca[batch2_mask].mean(axis=0)
    pca_inter_dist = np.linalg.norm(pca_b1 - pca_b2)

    print(f"PCA inter-batch distance: {pca_inter_dist:.4f}")

    # Apply Harmony using fit_transform
    teacher = HarmonyTeacher()
    Z_harmony = teacher.fit_transform(Z_pca, batch_labels, verbose=True)

    print(f"Harmony shape: {Z_harmony.shape}")

    harmony_b1 = Z_harmony[batch1_mask].mean(axis=0)
    harmony_b2 = Z_harmony[batch2_mask].mean(axis=0)
    harmony_inter_dist = np.linalg.norm(harmony_b1 - harmony_b2)

    print(f"Harmony inter-batch distance: {harmony_inter_dist:.4f}")
    print(f"Batch correction ratio (Harmony/PCA): {harmony_inter_dist/pca_inter_dist:.4f}")

    return Z_pca, Z_harmony


def plot_diagnostics(Z_teacher, Z_student, adata, dim_correlations):
    """Create diagnostic plots."""
    print("\n" + "=" * 60)
    print("Creating diagnostic plots...")
    print("=" * 60)

    batch_labels = adata.obs['batch'].values
    condition_labels = adata.obs['condition'].values

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # 1. Teacher vs Student first 2 PCs
    ax = axes[0, 0]
    for batch in np.unique(batch_labels):
        mask = batch_labels == batch
        ax.scatter(Z_teacher[mask, 0], Z_teacher[mask, 1],
                   alpha=0.3, s=5, label=f'Batch {batch}')
    ax.set_xlabel('PC1')
    ax.set_ylabel('PC2')
    ax.set_title('Teacher (Harmony) - colored by batch')
    ax.legend()

    ax = axes[0, 1]
    for batch in np.unique(batch_labels):
        mask = batch_labels == batch
        ax.scatter(Z_student[mask, 0], Z_student[mask, 1],
                   alpha=0.3, s=5, label=f'Batch {batch}')
    ax.set_xlabel('PC1')
    ax.set_ylabel('PC2')
    ax.set_title('Student (MLP) - colored by batch')
    ax.legend()

    # 2. Teacher-Student correlation per dimension
    ax = axes[0, 2]
    ax.bar(range(len(dim_correlations)), dim_correlations)
    ax.axhline(y=0.5, color='r', linestyle='--', label='threshold=0.5')
    ax.set_xlabel('Dimension')
    ax.set_ylabel('Pearson Correlation')
    ax.set_title('Teacher-Student Correlation per Dimension')
    ax.legend()

    # 3. Scatter: Teacher vs Student for dimension with lowest correlation
    worst_dim = np.argmin(dim_correlations)
    ax = axes[1, 0]
    ax.scatter(Z_teacher[:, worst_dim], Z_student[:, worst_dim], alpha=0.3, s=5)
    ax.set_xlabel(f'Teacher dim {worst_dim}')
    ax.set_ylabel(f'Student dim {worst_dim}')
    ax.set_title(f'Worst dimension (r={dim_correlations[worst_dim]:.3f})')

    # Add diagonal line
    lims = [min(ax.get_xlim()[0], ax.get_ylim()[0]),
            max(ax.get_xlim()[1], ax.get_ylim()[1])]
    ax.plot(lims, lims, 'r--', alpha=0.5)

    # 4. Batch centroid visualization
    ax = axes[1, 1]
    unique_batches = np.unique(batch_labels)
    colors = ['blue', 'orange']

    for i, batch in enumerate(unique_batches):
        mask = batch_labels == batch
        teacher_centroid = Z_teacher[mask].mean(axis=0)[:2]
        student_centroid = Z_student[mask].mean(axis=0)[:2]

        ax.scatter(*teacher_centroid, c=colors[i], marker='o', s=200,
                   label=f'Teacher B{batch}', edgecolors='black')
        ax.scatter(*student_centroid, c=colors[i], marker='s', s=200,
                   label=f'Student B{batch}', edgecolors='black')
        ax.arrow(teacher_centroid[0], teacher_centroid[1],
                 student_centroid[0] - teacher_centroid[0],
                 student_centroid[1] - teacher_centroid[1],
                 head_width=0.1, head_length=0.05, fc='gray', ec='gray')

    ax.set_xlabel('Dim 0')
    ax.set_ylabel('Dim 1')
    ax.set_title('Batch Centroids: Teacher (o) vs Student (□)')
    ax.legend(fontsize=8)

    # 5. Per-batch variance comparison
    ax = axes[1, 2]
    teacher_vars = []
    student_vars = []
    batch_names = []

    for batch in unique_batches:
        mask = batch_labels == batch
        teacher_vars.append(Z_teacher[mask].var())
        student_vars.append(Z_student[mask].var())
        batch_names.append(f'Batch {batch}')

    x = np.arange(len(batch_names))
    width = 0.35
    ax.bar(x - width/2, teacher_vars, width, label='Teacher')
    ax.bar(x + width/2, student_vars, width, label='Student')
    ax.set_xticks(x)
    ax.set_xticklabels(batch_names)
    ax.set_ylabel('Variance')
    ax.set_title('Per-batch Variance')
    ax.legend()

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'batch_mixing_diagnostics.png', dpi=150)
    plt.savefig(OUTPUT_DIR / 'batch_mixing_diagnostics.pdf')
    print(f"Saved: {OUTPUT_DIR / 'batch_mixing_diagnostics.png'}")

    plt.close()


def main():
    """Main debug function."""
    print("=" * 60)
    print("MLP Batch Mixing Debug - Scenario 1")
    print("=" * 60)

    # Load data
    adata = load_data()

    # Analyze raw Harmony teacher
    Z_pca, Z_harmony = analyze_teacher_harmony(adata)

    # Train model
    model = train_model(adata)

    # Analyze representations
    Z_teacher, Z_student, results = analyze_representations(model, adata)

    # Plot diagnostics
    plot_diagnostics(Z_teacher, Z_student, adata, results['dim_correlations'])

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Inter-batch distance ratio (Student/Teacher): {results['student_inter_batch_dist']/results['teacher_inter_batch_dist']:.4f}")
    print(f"  -> If > 1, Student has MORE batch separation (worse mixing)")
    print(f"Silhouette (batch) - Teacher: {results['teacher_sil_batch']:.4f}, Student: {results['student_sil_batch']:.4f}")
    print(f"  -> Lower is better for batch mixing")
    print(f"Mean Teacher-Student correlation: {np.mean(results['dim_correlations']):.4f}")

    # Save results
    pd.DataFrame([results]).to_csv(OUTPUT_DIR / 'debug_results.csv', index=False)
    print(f"\nResults saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
