"""Test LayerNorm effect on iLISI (batch mixing preservation)."""

import numpy as np
import scanpy as sc
from scdistill import Distiller
from scdistill.metrics import calculate_all_metrics


def main():
    # Load scenario1 data
    adata = sc.read_h5ad("benchmarks/1_performance/data/scenario1.h5ad")
    print(f"Data: {adata.shape}")
    print(f"Batches: {adata.obs['batch'].unique().tolist()}")

    # Create and train distiller (with LayerNorm enabled by default now)
    distiller = Distiller(
        n_latent=20,
        n_hidden=128,
        n_layers=2,
        dropout_rate=0.1,
        use_layernorm=True,  # This is the key fix!
    )

    distiller.fit(
        adata,
        batch_key="batch",
        n_epochs=100,
        lr=1e-3,
        lambda_mse=1.0,
        lambda_corr=1.0,
        early_stopping_patience=15,
        verbose=True,
    )

    # Get latent representations
    teacher_latent = distiller.get_teacher_latent(adata)
    student_latent = distiller.get_student_latent(adata)

    # Calculate metrics
    print("\n=== Calculating metrics ===")
    metrics = calculate_all_metrics(
        adata,
        teacher_latent=teacher_latent,
        student_latent=student_latent,
        batch_key="batch",
        label_key="cell_type",
        condition_key="condition",
    )

    print("\n" + "=" * 50)
    print("KEY RESULTS (iLISI comparison)")
    print("=" * 50)
    print(f"Teacher iLISI: {metrics['teacher_ilisi']:.4f}")
    print(f"Student iLISI: {metrics['student_ilisi']:.4f}")
    print(f"iLISI ratio (Student/Teacher): {metrics['student_ilisi']/metrics['teacher_ilisi']:.4f}")

    print("\n=== All metrics ===")
    for k, v in sorted(metrics.items()):
        if isinstance(v, float):
            print(f"{k}: {v:.4f}")
        else:
            print(f"{k}: {v}")


if __name__ == "__main__":
    main()
