"""Test: LayerNorm at encoder output to normalize batch-specific scaling

Hypothesis: Input X has batch-specific patterns that cause MLP to produce
batch-specific scale differences. LayerNorm at encoder output should
normalize this and reduce inter-batch distance inflation.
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

# Paths
DATA_DIR = Path(__file__).parent.parent.parent / "simulation" / "results" / "scenario1"
OUTPUT_DIR = Path(__file__).parent / "output"


class MLPWithLayerNorm(nn.Module):
    """MLP encoder-decoder with optional LayerNorm at encoder output."""

    def __init__(
        self,
        input_dim: int,
        latent_dim: int = 50,
        hidden_dim: int = 128,
        n_layers: int = 2,
        dropout: float = 0.1,
        use_layernorm: bool = False,  # Key option
    ):
        super().__init__()

        self.use_layernorm = use_layernorm

        # Encoder
        encoder_layers = []
        encoder_layers.append(nn.Linear(input_dim, hidden_dim))
        encoder_layers.append(nn.ReLU())
        encoder_layers.append(nn.Dropout(dropout))

        for _ in range(n_layers - 2):
            encoder_layers.append(nn.Linear(hidden_dim, hidden_dim))
            encoder_layers.append(nn.ReLU())
            encoder_layers.append(nn.Dropout(dropout))

        encoder_layers.append(nn.Linear(hidden_dim, latent_dim))

        self.encoder = nn.Sequential(*encoder_layers)

        # LayerNorm (optional)
        if use_layernorm:
            self.layer_norm = nn.LayerNorm(latent_dim)

        # Decoder
        decoder_layers = []
        decoder_layers.append(nn.Linear(latent_dim, hidden_dim))
        decoder_layers.append(nn.ReLU())

        for _ in range(n_layers - 2):
            decoder_layers.append(nn.Linear(hidden_dim, hidden_dim))
            decoder_layers.append(nn.ReLU())

        decoder_layers.append(nn.Linear(hidden_dim, input_dim))

        self.decoder = nn.Sequential(*decoder_layers)

    def forward(self, x):
        """Encode to latent space."""
        z = self.encoder(x)
        if self.use_layernorm:
            z = self.layer_norm(z)
        return z

    def decode(self, z):
        """Decode from latent space."""
        return self.decoder(z)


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


def train_model(
    X: np.ndarray,
    Z_teacher: np.ndarray,
    batch_indices: dict,
    unique_batches: np.ndarray,
    use_layernorm: bool = False,
    n_epochs: int = 200,
    lr: float = 1e-3,
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
):
    """Train MLP with or without LayerNorm."""

    print(f"\n{'='*60}")
    print(f"Training with LayerNorm = {use_layernorm}")
    print(f"{'='*60}")

    # Normalize teacher to match LayerNorm output scale
    # LayerNorm outputs have mean=0, std=1 per sample
    if use_layernorm:
        # Normalize teacher embeddings per sample
        Z_teacher_norm = (Z_teacher - Z_teacher.mean(axis=1, keepdims=True)) / (Z_teacher.std(axis=1, keepdims=True) + 1e-8)
        z_teacher = torch.from_numpy(Z_teacher_norm).float().to(device)
        print(f"  Teacher normalized: mean={Z_teacher_norm.mean():.4f}, std={Z_teacher_norm.std():.4f}")
    else:
        z_teacher = torch.from_numpy(Z_teacher).float().to(device)

    # Create model
    model = MLPWithLayerNorm(
        input_dim=X.shape[1],
        latent_dim=Z_teacher.shape[1],
        hidden_dim=128,
        n_layers=2,
        dropout=0.1,
        use_layernorm=use_layernorm,
    ).to(device)

    # Tensors
    x = torch.from_numpy(X).float().to(device)

    # Batch indices
    idx_b1 = batch_indices[unique_batches[0]]
    idx_b2 = batch_indices[unique_batches[1]]

    # Teacher inter-batch distance
    teacher_b1 = z_teacher[idx_b1].mean(dim=0)
    teacher_b2 = z_teacher[idx_b2].mean(dim=0)
    teacher_inter_dist = torch.norm(teacher_b1 - teacher_b2).item()
    print(f"  Teacher inter-batch distance: {teacher_inter_dist:.2f}")

    # Optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # Training
    best_loss = float('inf')
    patience_counter = 0
    patience = 10

    pbar = tqdm(range(n_epochs), desc="Training")
    for epoch in pbar:
        model.train()
        optimizer.zero_grad()

        # Forward
        U = model(x)

        # Distillation loss
        loss_distill = F.mse_loss(U, z_teacher)

        # Cosine loss
        cosine_sim = F.cosine_similarity(U, z_teacher, dim=1).mean()
        loss_cosine = 1.0 - cosine_sim

        # Reconstruction loss
        x_recon = model.decode(U)
        loss_recon = F.mse_loss(x_recon, x)

        # Total loss
        loss = loss_distill + 2.0 * loss_cosine + loss_recon

        # Backward
        loss.backward()
        optimizer.step()

        # Monitor inter-batch distance
        with torch.no_grad():
            student_b1 = U[idx_b1].mean(dim=0)
            student_b2 = U[idx_b2].mean(dim=0)
            student_inter_dist = torch.norm(student_b1 - student_b2).item()
            dist_ratio = student_inter_dist / (teacher_inter_dist + 1e-8)

        pbar.set_postfix({
            'loss': f"{loss.item():.4f}",
            'dist_ratio': f"{dist_ratio:.2f}",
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

    return model, Z_student


def evaluate_results(Z_teacher, Z_student, batch_indices, unique_batches, use_layernorm):
    """Evaluate batch mixing and biological signal preservation."""

    # If LayerNorm was used, normalize teacher for fair comparison
    if use_layernorm:
        Z_teacher_eval = (Z_teacher - Z_teacher.mean(axis=1, keepdims=True)) / (Z_teacher.std(axis=1, keepdims=True) + 1e-8)
    else:
        Z_teacher_eval = Z_teacher

    # Reconstruct batch labels
    n_cells = Z_teacher.shape[0]
    batch_labels = np.empty(n_cells, dtype=object)
    for b, indices in batch_indices.items():
        batch_labels[indices] = b

    print("\n" + "=" * 60)
    print("EVALUATION")
    print("=" * 60)

    # 1. Inter-batch distance
    teacher_b1 = Z_teacher_eval[batch_indices[unique_batches[0]]].mean(axis=0)
    teacher_b2 = Z_teacher_eval[batch_indices[unique_batches[1]]].mean(axis=0)
    student_b1 = Z_student[batch_indices[unique_batches[0]]].mean(axis=0)
    student_b2 = Z_student[batch_indices[unique_batches[1]]].mean(axis=0)

    teacher_dist = np.linalg.norm(teacher_b1 - teacher_b2)
    student_dist = np.linalg.norm(student_b1 - student_b2)

    print(f"\nInter-batch Distance:")
    print(f"  Teacher: {teacher_dist:.4f}")
    print(f"  Student: {student_dist:.4f}")
    print(f"  Ratio: {student_dist/teacher_dist:.2f}x")

    if abs(student_dist - teacher_dist) / teacher_dist < 0.1:
        print("  ✓ Distance preserved!")
    else:
        print("  ⚠️  Distance not preserved")

    # 2. Silhouette scores
    sil_teacher_batch = silhouette_score(Z_teacher_eval, batch_labels)
    sil_student_batch = silhouette_score(Z_student, batch_labels)

    print(f"\nSilhouette (batch) - lower is better:")
    print(f"  Teacher: {sil_teacher_batch:.4f}")
    print(f"  Student: {sil_student_batch:.4f}")

    # 3. Teacher-Student correlation
    corrs = []
    for i in range(Z_teacher_eval.shape[1]):
        c = np.corrcoef(Z_teacher_eval[:, i], Z_student[:, i])[0, 1]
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
    """Compare with and without LayerNorm."""

    # Load data
    X, Z_teacher, batch_indices, unique_batches = load_and_prepare_data()

    results = {}

    # 1. Baseline (no LayerNorm)
    print("\n" + "=" * 60)
    print("BASELINE (no LayerNorm)")
    print("=" * 60)

    _, Z_student_baseline = train_model(
        X, Z_teacher, batch_indices, unique_batches,
        use_layernorm=False,
        n_epochs=200,
    )
    results['baseline'] = evaluate_results(
        Z_teacher, Z_student_baseline, batch_indices, unique_batches, use_layernorm=False
    )

    # 2. With LayerNorm
    print("\n" + "=" * 60)
    print("WITH LayerNorm")
    print("=" * 60)

    _, Z_student_ln = train_model(
        X, Z_teacher, batch_indices, unique_batches,
        use_layernorm=True,
        n_epochs=200,
    )
    results['layernorm'] = evaluate_results(
        Z_teacher, Z_student_ln, batch_indices, unique_batches, use_layernorm=True
    )

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"\n{'Setting':<20} {'Dist Ratio':<12} {'Sil(batch)':<12} {'Correlation':<12}")
    print("-" * 56)
    for name, r in results.items():
        print(f"{name:<20} {r['dist_ratio']:.2f}x        {r['sil_student']:.4f}       {r['mean_corr']:.4f}")

    print("\n✓ Dist_ratio close to 1.0 = batch distance preserved")
    print("✓ Lower sil(batch) = better batch mixing")
    print("✓ Higher correlation = better teacher reproduction")


if __name__ == "__main__":
    main()
