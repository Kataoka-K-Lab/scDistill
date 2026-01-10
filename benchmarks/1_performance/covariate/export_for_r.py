"""Export covariate benchmark data for R visualization.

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
import scanpy as sc
from umap import UMAP
from sklearn.decomposition import PCA

import sys
sys.path.insert(0, str(Path(__file__).parent))

from config import CovariateBenchmarkConfig, CONFIG


def load_scenario_data(scenario_dir: Path):
    """Load scenario data with proper normalization."""
    adata = sc.read_h5ad(scenario_dir / "data.h5ad")

    if "sample" not in adata.obs.columns:
        adata.obs["sample"] = adata.obs["batch"].astype(str) + "_" + adata.obs["condition"].astype(str)

    if adata.X.max() > 50:
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)

    return adata


def compute_umap(X: np.ndarray, n_neighbors: int = 30, min_dist: float = 0.3,
                 random_state: int = 42) -> np.ndarray:
    """Compute UMAP embedding."""
    reducer = UMAP(n_neighbors=n_neighbors, min_dist=min_dist,
                   n_components=2, random_state=random_state)
    return reducer.fit_transform(X)


def export_scenario_data(
    scenario_name: str,
    config: CovariateBenchmarkConfig,
    output_dir: Path,
) -> dict:
    """Export all data for a single scenario."""
    print(f"\n{'='*60}")
    print(f"Exporting: {scenario_name}")
    print(f"{'='*60}")

    # Load data
    data_path = config.simulation_base_dir / scenario_name
    adata = load_scenario_data(data_path)
    print(f"  Loaded: {adata.shape[0]} cells, {adata.shape[1]} genes")

    # Load trained model
    model_path = config.output_base_dir / "cached_models" / scenario_name / "model"
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}. Run run_benchmark.py first.")

    from scdistill import Distiller
    model = Distiller.load(str(model_path), adata)

    # Get representations
    print("  Computing representations...")
    raw_X = adata.X if isinstance(adata.X, np.ndarray) else adata.X.toarray()
    teacher_Z = model.get_teacher_representation()
    student_Z = model.get_latent_representation()

    # Compute UMAP for each
    print("  Computing UMAP embeddings...")
    print("    - Raw data (PCA first)...")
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

    # Load per-gene LFC data from benchmark results
    print("  Loading LFC data from benchmark results...")
    benchmark_lfc_path = config.output_base_dir / scenario_name / "lfc_data.csv"

    if benchmark_lfc_path.exists():
        lfc_df = pd.read_csv(benchmark_lfc_path)
        print(f"  Loaded LFC from: {benchmark_lfc_path}")
    else:
        raise FileNotFoundError(f"LFC data not found at {benchmark_lfc_path}. Run run_benchmark.py first.")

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


def export_metrics_long(config: CovariateBenchmarkConfig, output_dir: Path) -> Path:
    """Export benchmark_summary.csv in long format for R visualization."""

    summary_path = config.output_base_dir / "benchmark_summary.csv"
    if not summary_path.exists():
        raise FileNotFoundError(f"Summary file not found: {summary_path}")

    df = pd.read_csv(summary_path)

    # Define metric categories (scib-metrics format)
    metric_categories = {
        # DE Detection
        'de_precision': ('DE Detection', 'Precision'),
        'de_recall': ('DE Detection', 'Recall'),
        'de_f1': ('DE Detection', 'F1'),
        'de_accuracy': ('DE Detection', 'Accuracy'),
        'de_direction_agreement': ('DE Detection', 'Direction'),
        # Teacher latent space (scib-metrics)
        'teacher_silhouette_batch': ('Batch Integration', 'Silhouette Batch (Teacher)'),
        'teacher_ilisi': ('Batch Integration', 'iLISI (Teacher)'),
        'teacher_graph_connectivity': ('Batch Integration', 'Graph Conn (Teacher)'),
        'teacher_kbet': ('Batch Integration', 'kBET (Teacher)'),
        'teacher_pcr_batch': ('Batch Integration', 'PCR Batch (Teacher)'),
        'teacher_nmi_cluster_label': ('Bio Conservation', 'NMI (Teacher)'),
        'teacher_ari_cluster_label': ('Bio Conservation', 'ARI (Teacher)'),
        'teacher_silhouette_label': ('Bio Conservation', 'Silhouette Label (Teacher)'),
        'teacher_clisi': ('Bio Conservation', 'cLISI (Teacher)'),
        'teacher_isolated_labels_f1': ('Bio Conservation', 'Isolated Labels F1 (Teacher)'),
        # Student latent space (scib-metrics)
        'student_silhouette_batch': ('Batch Integration', 'Silhouette Batch (Student)'),
        'student_ilisi': ('Batch Integration', 'iLISI (Student)'),
        'student_graph_connectivity': ('Batch Integration', 'Graph Conn (Student)'),
        'student_kbet': ('Batch Integration', 'kBET (Student)'),
        'student_pcr_batch': ('Batch Integration', 'PCR Batch (Student)'),
        'student_nmi_cluster_label': ('Bio Conservation', 'NMI (Student)'),
        'student_ari_cluster_label': ('Bio Conservation', 'ARI (Student)'),
        'student_silhouette_label': ('Bio Conservation', 'Silhouette Label (Student)'),
        'student_clisi': ('Bio Conservation', 'cLISI (Student)'),
        'student_isolated_labels_f1': ('Bio Conservation', 'Isolated Labels F1 (Student)'),
        # Effect size
        'effect_pearson_r_all': ('Effect Size', 'Correlation (All)'),
        'effect_pearson_r_de': ('Effect Size', 'Correlation (DE)'),
        'effect_spearman_rho_de': ('Effect Size', 'Spearman (DE)'),
    }

    # Convert to long format
    rows = []
    for _, row in df.iterrows():
        scenario = row['scenario']
        for col, (category, metric_name) in metric_categories.items():
            if col in df.columns:
                value = row[col]
                if pd.notna(value):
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
    parser = argparse.ArgumentParser(description="Export covariate benchmark data for R")
    parser.add_argument(
        "--scenarios",
        type=str,
        default=None,
        help="Comma-separated list of scenarios (default: all)",
    )
    args = parser.parse_args()

    # Setup
    config = CONFIG
    output_dir = config.output_base_dir / "for_r_viz"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Determine scenarios
    if args.scenarios:
        scenarios = [s.strip() for s in args.scenarios.split(",")]
    else:
        scenarios = config.scenarios

    print(f"Exporting data for R visualization")
    print(f"Scenarios: {scenarios}")
    print(f"Output: {output_dir}")

    # Export each scenario
    export_info = {}
    for scenario in scenarios:
        try:
            info = export_scenario_data(scenario, config, output_dir)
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
