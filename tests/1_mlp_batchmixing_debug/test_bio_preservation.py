"""Test: Biological Signal Preservation after Dropout Fix

Verify that the dropout placement fix:
1. Preserves batch distance (already confirmed)
2. Preserves biological signal (cell type separation, correlation with teacher)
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


def load_data():
    """Load data and compute teacher embeddings."""
    print("Loading data...")
    adata = sc.read_h5ad(DATA_DIR / "data.h5ad")

    X = adata.X
    if hasattr(X, 'toarray'):
        X = X.toarray()
    X = X.astype(np.float32)

    batch_labels = adata.obs['batch'].values
    
    # Check for cell type labels
    celltype_labels = None
    if 'cell_type' in adata.obs.columns:
        celltype_labels = adata.obs['cell_type'].values
    elif 'celltype' in adata.obs.columns:
        celltype_labels = adata.obs['celltype'].values
    
    # Check for condition labels
    condition_labels = None
    if 'condition' in adata.obs.columns:
        condition_labels = adata.obs['condition'].values

    unique_batches = np.unique(batch_labels)
    batch_indices = {b: np.where(batch_labels == b)[0] for b in unique_batches}

    # Compute teacher
    print("Computing PCA + Harmony...")
    sc.pp.pca(adata, n_comps=50)
    X_pca = adata.obsm['X_pca'].copy()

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

    return X, Z_teacher, batch_labels, celltype_labels, condition_labels, batch_indices, unique_batches


def train_model(X, Z_teacher, device='cuda', n_epochs=200, lr=1e-3):
    """Train DistillationMLP."""
    
    model = DistillationMLP(
        input_dim=X.shape[1],
        latent_dim=Z_teacher.shape[1],
        hidden_dim=128,
        n_layers_encoder=2,
        n_layers_decoder=2,
        dropout=0.1,
        reconstruction_loss='mse',
    ).to(device)

    x = torch.from_numpy(X).float().to(device)
    z_teacher = torch.from_numpy(Z_teacher).float().to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_loss = float('inf')
    patience_counter = 0

    pbar = tqdm(range(n_epochs), desc="Training")
    for epoch in pbar:
        model.train()
        optimizer.zero_grad()

        U = model(x)

        # Distillation loss
        loss_distill = F.mse_loss(U, z_teacher)

        # Cosine loss
        cosine_sim = F.cosine_similarity(U, z_teacher, dim=1).mean()
        loss_cosine = 1.0 - cosine_sim

        # Reconstruction loss
        x_recon = model.decode(U)
        loss_recon = F.mse_loss(x_recon, x)

        # Total
        loss = loss_distill + 2.0 * loss_cosine + loss_recon

        loss.backward()
        optimizer.step()

        pbar.set_postfix({'loss': f"{loss.item():.4f}"})

        # Early stopping
        if loss.item() < best_loss - 1e-4:
            best_loss = loss.item()
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= 10:
                print(f"Early stopping at epoch {epoch+1}")
                break

    # Get final embeddings
    model.eval()
    with torch.no_grad():
        Z_student = model(x).cpu().numpy()

    return model, Z_student


def evaluate_comprehensive(Z_teacher, Z_student, batch_labels, celltype_labels, condition_labels, batch_indices, unique_batches):
    """Comprehensive evaluation of batch mixing and biological preservation."""
    
    print("\n" + "=" * 70)
    print("COMPREHENSIVE EVALUATION")
    print("=" * 70)
    
    results = {}
    
    # 1. Inter-batch distance ratio
    teacher_b1 = Z_teacher[batch_indices[unique_batches[0]]].mean(axis=0)
    teacher_b2 = Z_teacher[batch_indices[unique_batches[1]]].mean(axis=0)
    student_b1 = Z_student[batch_indices[unique_batches[0]]].mean(axis=0)
    student_b2 = Z_student[batch_indices[unique_batches[1]]].mean(axis=0)
    
    teacher_dist = np.linalg.norm(teacher_b1 - teacher_b2)
    student_dist = np.linalg.norm(student_b1 - student_b2)
    dist_ratio = student_dist / teacher_dist
    
    print(f"\n1. BATCH DISTANCE PRESERVATION")
    print(f"   Teacher inter-batch distance: {teacher_dist:.2f}")
    print(f"   Student inter-batch distance: {student_dist:.2f}")
    print(f"   Ratio (Student/Teacher): {dist_ratio:.2f}x")
    if 0.9 <= dist_ratio <= 1.1:
        print(f"   ✓ GOOD: Distance preserved (within 10%)")
    else:
        print(f"   ⚠ Distance not well preserved")
    
    results['dist_ratio'] = dist_ratio
    
    # 2. Batch silhouette (lower = better mixing)
    sil_teacher_batch = silhouette_score(Z_teacher, batch_labels)
    sil_student_batch = silhouette_score(Z_student, batch_labels)
    
    print(f"\n2. BATCH MIXING (Silhouette - lower is better)")
    print(f"   Teacher: {sil_teacher_batch:.4f}")
    print(f"   Student: {sil_student_batch:.4f}")
    if abs(sil_student_batch - sil_teacher_batch) < 0.05:
        print(f"   ✓ GOOD: Similar batch mixing to Teacher")
    elif sil_student_batch > sil_teacher_batch + 0.05:
        print(f"   ⚠ Student has worse batch mixing")
    else:
        print(f"   ✓ Student has better batch mixing")
    
    results['sil_batch_teacher'] = sil_teacher_batch
    results['sil_batch_student'] = sil_student_batch
    
    # 3. Cell type silhouette (higher = better preservation)
    if celltype_labels is not None:
        sil_teacher_ct = silhouette_score(Z_teacher, celltype_labels)
        sil_student_ct = silhouette_score(Z_student, celltype_labels)
        
        print(f"\n3. CELL TYPE PRESERVATION (Silhouette - higher is better)")
        print(f"   Teacher: {sil_teacher_ct:.4f}")
        print(f"   Student: {sil_student_ct:.4f}")
        if sil_student_ct >= sil_teacher_ct - 0.02:
            print(f"   ✓ GOOD: Cell type structure preserved")
        else:
            print(f"   ⚠ Cell type structure degraded")
        
        results['sil_celltype_teacher'] = sil_teacher_ct
        results['sil_celltype_student'] = sil_student_ct
    else:
        print(f"\n3. CELL TYPE PRESERVATION: No cell type labels available")
    
    # 4. Condition silhouette (if available)
    if condition_labels is not None:
        sil_teacher_cond = silhouette_score(Z_teacher, condition_labels)
        sil_student_cond = silhouette_score(Z_student, condition_labels)
        
        print(f"\n4. CONDITION PRESERVATION (Silhouette - higher is better)")
        print(f"   Teacher: {sil_teacher_cond:.4f}")
        print(f"   Student: {sil_student_cond:.4f}")
        if sil_student_cond >= sil_teacher_cond - 0.02:
            print(f"   ✓ GOOD: Condition structure preserved")
        else:
            print(f"   ⚠ Condition structure degraded")
        
        results['sil_condition_teacher'] = sil_teacher_cond
        results['sil_condition_student'] = sil_student_cond
    
    # 5. Teacher-Student dimension-wise correlation
    corrs = []
    for i in range(Z_teacher.shape[1]):
        c = np.corrcoef(Z_teacher[:, i], Z_student[:, i])[0, 1]
        corrs.append(c)
    mean_corr = np.mean(corrs)
    min_corr = np.min(corrs)
    
    print(f"\n5. TEACHER-STUDENT CORRELATION (per dimension)")
    print(f"   Mean: {mean_corr:.4f}")
    print(f"   Min:  {min_corr:.4f}")
    if mean_corr >= 0.9:
        print(f"   ✓ GOOD: High correlation with Teacher")
    elif mean_corr >= 0.8:
        print(f"   ○ OK: Moderate correlation with Teacher")
    else:
        print(f"   ⚠ Low correlation with Teacher")
    
    results['corr_mean'] = mean_corr
    results['corr_min'] = min_corr
    
    # 6. Overall embedding similarity (cosine)
    from sklearn.metrics.pairwise import cosine_similarity
    
    # Sample 1000 random pairs to compute cosine similarity
    n_samples = min(1000, len(Z_teacher))
    idx = np.random.choice(len(Z_teacher), n_samples, replace=False)
    
    cos_sims = []
    for i in idx:
        cos = cosine_similarity(Z_teacher[i:i+1], Z_student[i:i+1])[0, 0]
        cos_sims.append(cos)
    mean_cos = np.mean(cos_sims)
    
    print(f"\n6. EMBEDDING SIMILARITY (Cosine)")
    print(f"   Mean cosine similarity: {mean_cos:.4f}")
    if mean_cos >= 0.95:
        print(f"   ✓ GOOD: Very high embedding similarity")
    elif mean_cos >= 0.9:
        print(f"   ○ OK: High embedding similarity")
    else:
        print(f"   ⚠ Embedding similarity could be higher")
    
    results['cosine_mean'] = mean_cos
    
    return results


def main():
    X, Z_teacher, batch_labels, celltype_labels, condition_labels, batch_indices, unique_batches = load_data()
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    print(f"Data shape: {X.shape}")
    print(f"Batches: {unique_batches}")
    if celltype_labels is not None:
        print(f"Cell types: {np.unique(celltype_labels)}")
    if condition_labels is not None:
        print(f"Conditions: {np.unique(condition_labels)}")
    
    # Train model
    model, Z_student = train_model(X, Z_teacher, device)
    
    # Evaluate
    results = evaluate_comprehensive(
        Z_teacher, Z_student, 
        batch_labels, celltype_labels, condition_labels,
        batch_indices, unique_batches
    )
    
    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    
    passed = 0
    total = 0
    
    # Check dist ratio
    total += 1
    if 0.9 <= results['dist_ratio'] <= 1.1:
        passed += 1
        print("✓ Batch distance preserved")
    else:
        print("✗ Batch distance NOT preserved")
    
    # Check batch silhouette
    total += 1
    if abs(results['sil_batch_student'] - results['sil_batch_teacher']) < 0.05:
        passed += 1
        print("✓ Batch mixing similar to Teacher")
    else:
        print("✗ Batch mixing differs from Teacher")
    
    # Check correlation
    total += 1
    if results['corr_mean'] >= 0.9:
        passed += 1
        print("✓ High correlation with Teacher")
    else:
        print("✗ Low correlation with Teacher")
    
    # Check cell type if available
    if 'sil_celltype_student' in results:
        total += 1
        if results['sil_celltype_student'] >= results['sil_celltype_teacher'] - 0.02:
            passed += 1
            print("✓ Cell type structure preserved")
        else:
            print("✗ Cell type structure degraded")
    
    # Check condition if available
    if 'sil_condition_student' in results:
        total += 1
        if results['sil_condition_student'] >= results['sil_condition_teacher'] - 0.02:
            passed += 1
            print("✓ Condition structure preserved")
        else:
            print("✗ Condition structure degraded")
    
    print(f"\nPassed: {passed}/{total}")


if __name__ == "__main__":
    main()
