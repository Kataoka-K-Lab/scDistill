"""Export benchmark data for R visualization.

This script exports all data needed for R-based visualization:
1. UMAP coordinates (raw/teacher/student) per scenario
2. Per-gene LFC data for scatter plots
3. Long-format metrics for heatmaps
4. Cell metadata

Usage:
    python export_for_r.py [--scenarios scenario1,scenario2,...]
"""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import anndata as ad
from umap import UMAP

# Add parent to path for imports
import sys
sys.path.insert(0, str(Path(__file__).parent))

from config import BenchmarkConfig
from data_loader import load_scenario_data, get_ground_truth_de
from model_cache import ModelCache


def compute_umap(X: np.ndarray, n_neighbors: int = 30, min_dist: float = 0.3,
                 random_state: int = 42) -> np.ndarray:
    """Compute UMAP embedding."""
    reducer = UMAP(n_neighbors=n_neighbors, min_dist=min_dist,
                   n_components=2, random_state=random_state)
    return reducer.fit_transform(X)


def export_scenario_data(
    scenario_name: str,
    config: BenchmarkConfig,
    model_cache: ModelCache,
    output_dir: Path,
) -> dict:
    """Export all data for a single scenario.

    Returns dict with paths to exported files.
    """
    print(f"\n{'='*60}")
    print(f"Exporting: {scenario_name}")
    print(f"{'='*60}")

    # Load data
    data_path = config.simulation_base_dir / scenario_name
    adata = load_scenario_data(data_path)
    gt_de, gt_lfc = get_ground_truth_de(adata)

    print(f"  Loaded: {adata.shape[0]} cells, {adata.shape[1]} genes")

    # Load trained model
    model = model_cache.train_or_load(scenario_name, adata, use_cache=True)

    # Get representations
    print("  Computing representations...")
    raw_X = adata.X if isinstance(adata.X, np.ndarray) else adata.X.toarray()
    teacher_Z = model.get_teacher_representation()
    student_Z = model.get_latent_representation()

    # Compute UMAP for each
    print("  Computing UMAP embeddings...")
    print("    - Raw data (PCA first)...")
    # For raw data, use PCA first then UMAP
    from sklearn.decomposition import PCA
    pca = PCA(n_components=50, random_state=42)
    raw_pca = pca.fit_transform(raw_X)
    raw_umap = compute_umap(raw_pca)

    print("    - Teacher latent...")
    teacher_umap = compute_umap(teacher_Z)

    print("    - Student latent...")
    student_umap = compute_umap(student_Z)

    # Export UMAP coordinates with metadata
    umap_df = pd.DataFrame({
        'cell_id': adata.obs_names,
        'batch': adata.obs['batch'].values,
        'condition': adata.obs['condition'].values,
        'cell_type': adata.obs['cell_type'].values if 'cell_type' in adata.obs else 'unknown',
        'sample': adata.obs['sample'].values if 'sample' in adata.obs else 'unknown',
        'raw_umap1': raw_umap[:, 0],
        'raw_umap2': raw_umap[:, 1],
        'teacher_umap1': teacher_umap[:, 0],
        'teacher_umap2': teacher_umap[:, 1],
        'student_umap1': student_umap[:, 0],
        'student_umap2': student_umap[:, 1],
    })

    umap_path = output_dir / f"{scenario_name}_umap.csv"
    umap_df.to_csv(umap_path, index=False)
    print(f"  Saved UMAP: {umap_path}")

    # Load per-gene LFC data from benchmark results (already computed by run_benchmark.py)
    print("  Loading LFC data from benchmark results...")
    benchmark_lfc_path = config.output_base_dir / scenario_name / "lfc_data.csv"

    if benchmark_lfc_path.exists():
        lfc_df = pd.read_csv(benchmark_lfc_path)
        print(f"  Loaded LFC from: {benchmark_lfc_path}")
    else:
        # Fallback: compute DE if not available (for backward compatibility)
        print(f"  Warning: LFC data not found at {benchmark_lfc_path}, computing...")
        conditions = adata.obs["condition"].unique()
        de_results = model.differential_expression(
            adata=adata,
            groupby="condition",
            group1=str(conditions[0]),
            group2=str(conditions[1]),
            sample_key="sample",
            how="pseudobulk",
            method="wilcox",
        )

        gene_to_lfc = dict(zip(de_results["gene"], de_results["lfc"]))
        gene_to_lfc_std = dict(zip(de_results["gene"], de_results["lfc_std"]))

        lfc_df = pd.DataFrame({
            'gene': adata.var_names,
            'gt_lfc': gt_lfc,
            'gt_is_de': gt_de,
            'pred_lfc': [gene_to_lfc.get(g, 0.0) for g in adata.var_names],
            'pred_lfc_std': [gene_to_lfc_std.get(g, np.nan) for g in adata.var_names],
        })

    # Copy to R viz output directory
    lfc_path = output_dir / f"{scenario_name}_lfc.csv"
    lfc_df.to_csv(lfc_path, index=False)
    print(f"  Saved LFC: {lfc_path}")

    return {
        'umap_path': str(umap_path),
        'lfc_path': str(lfc_path),
        'n_cells': adata.shape[0],
        'n_genes': adata.shape[1],
    }


def export_metrics_long(config: BenchmarkConfig, output_dir: Path) -> Path:
    """Export benchmark_summary.csv in long format for R visualization."""

    summary_path = config.output_base_dir / "benchmark_summary.csv"
    if not summary_path.exists():
        raise FileNotFoundError(f"Summary file not found: {summary_path}")

    df = pd.read_csv(summary_path)

    # Define metric categories
    metric_categories = {
        # DE Detection
        'de_precision': ('DE Detection', 'Precision'),
        'de_recall': ('DE Detection', 'Recall'),
        'de_f1': ('DE Detection', 'F1'),
        'de_accuracy': ('DE Detection', 'Accuracy'),
        'de_direction_agreement': ('DE Detection', 'Direction'),
        # Teacher latent space
        'teacher_ilisi': ('Batch Integration', 'iLISI (Teacher)'),
        'teacher_silhouette_batch': ('Batch Integration', 'Silhouette Batch (Teacher)'),
        'teacher_graph_connectivity': ('Batch Integration', 'Graph Conn (Teacher)'),
        'teacher_nmi': ('Bio Conservation', 'NMI (Teacher)'),
        'teacher_ari': ('Bio Conservation', 'ARI (Teacher)'),
        'teacher_silhouette_label': ('Bio Conservation', 'Silhouette Label (Teacher)'),
        'teacher_condition_asw': ('Condition Preservation', 'ASW (Teacher)'),
        # Student latent space
        'student_ilisi': ('Batch Integration', 'iLISI (Student)'),
        'student_silhouette_batch': ('Batch Integration', 'Silhouette Batch (Student)'),
        'student_graph_connectivity': ('Batch Integration', 'Graph Conn (Student)'),
        'student_nmi': ('Bio Conservation', 'NMI (Student)'),
        'student_ari': ('Bio Conservation', 'ARI (Student)'),
        'student_silhouette_label': ('Bio Conservation', 'Silhouette Label (Student)'),
        'student_condition_asw': ('Condition Preservation', 'ASW (Student)'),
        # Effect size
        'effect_correlation_all': ('Effect Size', 'Correlation (All)'),
        'effect_correlation_de': ('Effect Size', 'Correlation (DE)'),
        'effect_correlation_weighted': ('Effect Size', 'Correlation (Weighted)'),
        'effect_mae': ('Effect Size', 'MAE'),
        'effect_uncertainty_calibration': ('Effect Size', 'Uncertainty Calibration'),
    }

    # Convert to long format
    rows = []
    for _, row in df.iterrows():
        scenario = row['scenario']
        for col, (category, metric_name) in metric_categories.items():
            if col in df.columns:
                value = row[col]
                if pd.notna(value):
                    # Determine if this is teacher or student
                    model_type = 'Teacher' if 'teacher' in col.lower() else (
                        'Student' if 'student' in col.lower() else 'Combined'
                    )
                    rows.append({
                        'scenario': scenario,
                        'category': category,
                        'metric': metric_name,
                        'value': value,
                        'model_type': model_type,
                    })

    long_df = pd.DataFrame(rows)
    long_path = output_dir / "metrics_long.csv"
    long_df.to_csv(long_path, index=False)
    print(f"Saved long-format metrics: {long_path}")

    return long_path


def main():
    parser = argparse.ArgumentParser(description="Export benchmark data for R")
    parser.add_argument(
        "--scenarios",
        type=str,
        default=None,
        help="Comma-separated list of scenarios (default: all)",
    )
    args = parser.parse_args()

    # Setup
    config = BenchmarkConfig()
    output_dir = config.output_base_dir / "for_r_viz"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Determine scenarios
    if args.scenarios:
        scenarios = [s.strip() for s in args.scenarios.split(",")]
    else:
        # Find all available scenarios
        scenarios = sorted([
            d.name for d in config.simulation_base_dir.iterdir()
            if d.is_dir() and d.name.startswith("scenario")
        ])

    print(f"Exporting data for R visualization")
    print(f"Scenarios: {scenarios}")
    print(f"Output: {output_dir}")

    # Model cache
    model_cache = ModelCache(
        cache_dir=config.output_base_dir / "cached_models",
        config={
            "max_epochs": config.max_epochs,
            "learning_rate": config.learning_rate,
            "n_hidden": config.n_hidden,
        },
    )

    # Export each scenario
    export_info = {}
    for scenario in scenarios:
        try:
            info = export_scenario_data(scenario, config, model_cache, output_dir)
            export_info[scenario] = info
        except Exception as e:
            print(f"Error exporting {scenario}: {e}")
            import traceback
            traceback.print_exc()

    # Export long-format metrics
    try:
        metrics_path = export_metrics_long(config, output_dir)
        export_info['metrics_long'] = str(metrics_path)
    except Exception as e:
        print(f"Error exporting metrics: {e}")

    # Save export manifest
    manifest_path = output_dir / "export_manifest.json"
    with open(manifest_path, 'w') as f:
        json.dump(export_info, f, indent=2)
    print(f"\nExport manifest: {manifest_path}")

    print("\n" + "="*60)
    print("Export complete!")
    print("="*60)


if __name__ == "__main__":
    main()
