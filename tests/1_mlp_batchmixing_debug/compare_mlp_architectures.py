"""Compare: Simple MLP vs DistillationMLP

Why does simple MLP preserve distance (0.97x) while DistillationMLP doesn't (1.84x)?

Key differences to investigate:
1. Dropout placement (input vs between layers)
2. Decoder architecture
3. Skip connection handling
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


class SimpleMLP(nn.Module):
    """Simple MLP that achieved 0.97x ratio."""

    def __init__(self, input_dim, latent_dim, hidden_dim=128, dropout=0.1):
        super().__init__()

        # Encoder: Linear -> ReLU -> Dropout -> Linear
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim),
        )

        # Decoder: Linear -> ReLU -> Linear
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)


class SimpleMLP_InputDropout(nn.Module):
    """Simple MLP with dropout at INPUT (like DistillationMLP)."""

    def __init__(self, input_dim, latent_dim, hidden_dim=128, dropout=0.1):
        super().__init__()

        self.dropout = nn.Dropout(dropout)

        # Encoder: Linear -> ReLU -> Linear (no dropout between)
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, x):
        x = self.dropout(x)  # Dropout at input
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)


def load_data():
    """Load data and compute teacher embeddings."""
    print("Loading data...")
    adata = sc.read_h5ad(DATA_DIR / "data.h5ad")

    X = adata.X
    if hasattr(X, 'toarray'):
        X = X.toarray()
    X = X.astype(np.float32)

    batch_labels = adata.obs['batch'].values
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

    return X, Z_teacher, batch_indices, unique_batches


def train_and_evaluate(model, X, Z_teacher, batch_indices, unique_batches,
                       model_name, device='cuda', n_epochs=200, lr=1e-3):
    """Train model and evaluate distance ratio."""

    print(f"\n{'='*60}")
    print(f"Training: {model_name}")
    print(f"{'='*60}")

    model = model.to(device)
    x = torch.from_numpy(X).float().to(device)
    z_teacher = torch.from_numpy(Z_teacher).float().to(device)

    idx_b1 = batch_indices[unique_batches[0]]
    idx_b2 = batch_indices[unique_batches[1]]

    # Teacher distance
    teacher_b1 = z_teacher[idx_b1].mean(dim=0)
    teacher_b2 = z_teacher[idx_b2].mean(dim=0)
    teacher_dist = torch.norm(teacher_b1 - teacher_b2).item()
    print(f"Teacher inter-batch distance: {teacher_dist:.2f}")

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

        # Monitor
        with torch.no_grad():
            student_b1 = U[idx_b1].mean(dim=0)
            student_b2 = U[idx_b2].mean(dim=0)
            student_dist = torch.norm(student_b1 - student_b2).item()
            dist_ratio = student_dist / teacher_dist

        pbar.set_postfix({
            'loss': f"{loss.item():.4f}",
            'ratio': f"{dist_ratio:.2f}",
        })

        # Early stopping
        if loss.item() < best_loss - 1e-4:
            best_loss = loss.item()
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= 10:
                print(f"Early stopping at epoch {epoch+1}")
                break

    # Final evaluation
    model.eval()
    with torch.no_grad():
        U = model(x)
        student_b1 = U[idx_b1].mean(dim=0)
        student_b2 = U[idx_b2].mean(dim=0)
        student_dist = torch.norm(student_b1 - student_b2).item()
        dist_ratio = student_dist / teacher_dist

        # Correlation
        Z_student = U.cpu().numpy()
        corrs = []
        for i in range(Z_teacher.shape[1]):
            c = np.corrcoef(Z_teacher[:, i], Z_student[:, i])[0, 1]
            corrs.append(c)
        mean_corr = np.mean(corrs)

    print(f"\nResults for {model_name}:")
    print(f"  Teacher dist: {teacher_dist:.2f}")
    print(f"  Student dist: {student_dist:.2f}")
    print(f"  Dist Ratio: {dist_ratio:.2f}x")
    print(f"  Mean Correlation: {mean_corr:.4f}")

    return {
        'model': model_name,
        'teacher_dist': teacher_dist,
        'student_dist': student_dist,
        'dist_ratio': dist_ratio,
        'mean_corr': mean_corr,
    }


def main():
    X, Z_teacher, batch_indices, unique_batches = load_data()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    results = []

    # 1. Simple MLP (dropout between layers) - the one that works
    model1 = SimpleMLP(
        input_dim=X.shape[1],
        latent_dim=Z_teacher.shape[1],
        hidden_dim=128,
        dropout=0.1,
    )
    results.append(train_and_evaluate(
        model1, X, Z_teacher, batch_indices, unique_batches,
        "SimpleMLP (dropout between)", device
    ))

    # 2. Simple MLP with input dropout (like DistillationMLP)
    model2 = SimpleMLP_InputDropout(
        input_dim=X.shape[1],
        latent_dim=Z_teacher.shape[1],
        hidden_dim=128,
        dropout=0.1,
    )
    results.append(train_and_evaluate(
        model2, X, Z_teacher, batch_indices, unique_batches,
        "SimpleMLP (input dropout)", device
    ))

    # 3. DistillationMLP
    model3 = DistillationMLP(
        input_dim=X.shape[1],
        latent_dim=Z_teacher.shape[1],
        hidden_dim=128,
        n_layers_encoder=2,
        n_layers_decoder=2,
        dropout=0.1,
        reconstruction_loss='mse',
    )
    # Need to wrap decode call
    class DistillMLPWrapper(nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model
        def forward(self, x):
            return self.model(x)
        def decode(self, z):
            return self.model.decode(z)

    results.append(train_and_evaluate(
        DistillMLPWrapper(model3), X, Z_teacher, batch_indices, unique_batches,
        "DistillationMLP", device
    ))

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY: Architecture Comparison")
    print("=" * 70)
    print(f"\n{'Model':<30} {'Dist Ratio':<12} {'Correlation':<12}")
    print("-" * 54)
    for r in results:
        print(f"{r['model']:<30} {r['dist_ratio']:.2f}x        {r['mean_corr']:.4f}")

    print("\nConclusion:")
    print("- If 'dropout between' works and 'input dropout' doesn't,")
    print("  the issue is dropout placement.")
    print("- If both simple MLPs work but DistillationMLP doesn't,")
    print("  check decoder structure or other differences.")


if __name__ == "__main__":
    main()
