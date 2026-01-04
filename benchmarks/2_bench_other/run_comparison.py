#!/usr/bin/env python
"""Main comparison benchmark: scDistill vs scVI.

Usage:
    python benchmarks/2_bench_other/run_comparison.py [--scenarios scenario1,scenario2]
    python benchmarks/2_bench_other/run_comparison.py --all
    python benchmarks/2_bench_other/run_comparison.py --no-cache  # Force retrain
"""
import argparse
import json
import sys
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.parent
BENCH_OTHER_DIR = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "benchmarks" / "1_performance"))

# Import local modules (config and models)
sys.path.insert(0, str(BENCH_OTHER_DIR))
from config import ComparisonConfig
from models import ScVIWrapper
sys.path.pop(0)  # Remove to avoid conflicts

# Import from 1_performance
from data_loader import load_scenario_data, get_ground_truth_de, load_scenario_info
from evaluators.de_detection import evaluate_de_detection
from evaluators.effect_size import evaluate_effect_size


def evaluate_latent_space_single(
    embedding: np.ndarray,
    adata,
    batch_key: str = "batch",
    celltype_key: str = "celltype",
    condition_key: str = "condition",
) -> dict:
    """Evaluate a single embedding's latent space quality.

    Parameters
    ----------
    embedding : np.ndarray
        Latent representation (n_cells, n_dims)
    adata : AnnData
        Data with batch/celltype/condition columns
    batch_key : str
        Column for batch labels
    celltype_key : str
        Column for cell type labels
    condition_key : str
        Column for condition labels

    Returns
    -------
    metrics : dict
        Dictionary with scib-metrics
    """
    from sklearn.metrics import silhouette_score
    from sklearn.cluster import KMeans
    from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score

    try:
        from scib_metrics.nearest_neighbors import NeighborsResults
        from scib_metrics import ilisi_knn, clisi_knn, silhouette_batch, graph_connectivity
        from pynndescent import NNDescent
        SCIB_AVAILABLE = True
    except ImportError:
        SCIB_AVAILABLE = False

    batch_labels = adata.obs[batch_key].values
    celltype_labels = adata.obs[celltype_key].values
    condition_labels = adata.obs[condition_key].values

    embedding = np.asarray(embedding)
    metrics = {}

    # Batch correction metrics
    if SCIB_AVAILABLE:
        try:
            index = NNDescent(embedding, n_neighbors=91, metric="euclidean")
            indices, distances = index.query(embedding, k=91)
            neighbors = NeighborsResults(indices=indices, distances=distances)

            # iLISI
            ilisi = ilisi_knn(neighbors, batch_labels)
            metrics["ilisi"] = float(np.median(ilisi))

            # Silhouette batch
            sil_batch = silhouette_batch(embedding, batch_labels, celltype_labels)
            metrics["silhouette_batch"] = float(sil_batch)

            # Graph connectivity
            gc = graph_connectivity(neighbors, celltype_labels)
            metrics["graph_connectivity"] = float(gc)

            # cLISI
            clisi = clisi_knn(neighbors, celltype_labels)
            metrics["clisi"] = float(np.median(clisi))

        except Exception as e:
            print(f"  Warning: scib-metrics failed: {e}")
            metrics["ilisi"] = np.nan
            metrics["silhouette_batch"] = np.nan
            metrics["graph_connectivity"] = np.nan
            metrics["clisi"] = np.nan
    else:
        metrics["ilisi"] = np.nan
        metrics["silhouette_batch"] = np.nan
        metrics["graph_connectivity"] = np.nan
        metrics["clisi"] = np.nan

    # Bio conservation metrics
    try:
        sil_label = silhouette_score(embedding, celltype_labels)
        metrics["silhouette_label"] = float((sil_label + 1) / 2)
    except Exception as e:
        print(f"  Warning: silhouette_label failed: {e}")
        metrics["silhouette_label"] = np.nan

    try:
        n_clusters = len(np.unique(celltype_labels))
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(embedding)

        nmi = normalized_mutual_info_score(celltype_labels, cluster_labels)
        ari = adjusted_rand_score(celltype_labels, cluster_labels)

        metrics["nmi"] = float(nmi)
        metrics["ari"] = float(ari)
    except Exception as e:
        print(f"  Warning: nmi/ari failed: {e}")
        metrics["nmi"] = np.nan
        metrics["ari"] = np.nan

    # Condition preservation
    try:
        cond_asw = silhouette_score(embedding, condition_labels)
        metrics["condition_asw"] = (cond_asw + 1) / 2
    except Exception as e:
        print(f"  Warning: condition_asw failed: {e}")
        metrics["condition_asw"] = np.nan

    return metrics


class ScVIModelCache:
    """Cache for scVI models."""

    def __init__(self, cache_dir: Path, config: dict):
        self.cache_dir = cache_dir
        self.config = config
        cache_dir.mkdir(parents=True, exist_ok=True)

    def get_cache_path(self, scenario: str) -> Path:
        return self.cache_dir / scenario

    def train_or_load(
        self,
        scenario: str,
        adata,
        use_cache: bool = True,
    ):
        """Train or load a cached scVI model."""
        import scanpy as sc

        cache_path = self.get_cache_path(scenario)

        if use_cache and cache_path.exists():
            print(f"  Loading cached scVI model from {cache_path}")
            # Need to prepare adata with raw counts for scVI
            adata_raw = self._prepare_raw_adata(adata)
            return ScVIWrapper.load(str(cache_path), adata_raw)

        print(f"  Training new scVI model...")
        # Prepare raw counts for scVI
        adata_raw = self._prepare_raw_adata(adata)

        wrapper = ScVIWrapper(
            adata_raw,
            batch_key="batch",
            n_latent=self.config["n_latent"],
            n_hidden=self.config["n_hidden"],
            n_layers=self.config["n_layers"],
        )

        wrapper.train(
            max_epochs=self.config["max_epochs"],
            early_stopping=True,
        )

        # Save model
        print(f"  Saving scVI model to {cache_path}")
        wrapper.save(str(cache_path))

        return wrapper

    def _prepare_raw_adata(self, adata):
        """Prepare AnnData with raw counts for scVI."""
        import scanpy as sc
        from anndata import AnnData

        # scVI needs raw counts
        if "counts" in adata.layers:
            X_raw = adata.layers["counts"]
        else:
            # Assume X is already raw counts (shouldn't happen in our benchmark)
            X_raw = adata.X

        # Create new AnnData with raw counts
        adata_raw = AnnData(
            X=X_raw.copy() if hasattr(X_raw, 'copy') else X_raw,
            obs=adata.obs.copy(),
            var=adata.var.copy(),
        )

        return adata_raw


class ScDistillModelCache:
    """Cache for scDistill models (loads from 1_performance)."""

    def __init__(self, cache_dir: Path):
        self.cache_dir = cache_dir

    def load(self, scenario: str, adata):
        """Load cached scDistill model from 1_performance."""
        from scdistill import Distiller

        # Model directory is scenario/model/ (contains model.pt, config.pkl, etc.)
        cache_dir = self.cache_dir / scenario / "model"

        if not cache_dir.exists():
            raise FileNotFoundError(
                f"scDistill model not found at {cache_dir}. "
                "Run benchmarks/1_performance/run_benchmark.py first."
            )

        print(f"  Loading cached scDistill model from {cache_dir}")
        model = Distiller.load(cache_dir, adata)
        return model


def run_scenario(
    scenario_name: str,
    config: ComparisonConfig,
    scvi_cache: ScVIModelCache,
    scdistill_cache: ScDistillModelCache,
) -> dict:
    """Run comparison benchmark for a single scenario.

    Returns
    -------
    results : dict
        All metrics for both models in this scenario
    """
    print(f"\n{'='*60}")
    print(f"Comparing: {scenario_name}")
    print(f"{'='*60}")

    # Load data
    scenario_dir = config.simulation_base_dir / scenario_name
    output_dir = config.output_base_dir / scenario_name
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[1/6] Loading data from {scenario_dir}...")
    adata = load_scenario_data(scenario_dir)
    print(f"  Shape: {adata.shape}")
    print(f"  Batches: {adata.obs['batch'].nunique()}")
    print(f"  Conditions: {list(adata.obs['condition'].unique())}")

    # Get ground truth
    gt_de, gt_lfc = get_ground_truth_de(adata)
    print(f"  Ground truth DE genes: {gt_de.sum()} ({100*gt_de.mean():.1f}%)")

    results = {"scenario": scenario_name}

    # Initialize variables for visualization
    scvi_model = None
    scvi_latent = None
    scdistill_model = None
    scdistill_latent = None

    # ========== scVI ==========
    print(f"\n[2/6] Loading/training scVI model...")
    try:
        scvi_model = scvi_cache.train_or_load(
            scenario_name,
            adata,
            use_cache=config.use_cached_models,
        )

        # Latent space
        print(f"  Evaluating scVI latent space...")
        scvi_latent = scvi_model.get_latent_representation()
        adata_raw = scvi_cache._prepare_raw_adata(adata)
        scvi_latent_metrics = evaluate_latent_space_single(scvi_latent, adata_raw)
        for k, v in scvi_latent_metrics.items():
            results[f"scvi_{k}"] = v
        print(f"    iLISI: {scvi_latent_metrics.get('ilisi', np.nan):.3f}")
        print(f"    NMI: {scvi_latent_metrics.get('nmi', np.nan):.3f}")

        # DE detection (using scVI's native method)
        print(f"  Evaluating scVI DE detection...")
        try:
            scvi_de_metrics = evaluate_de_detection(
                scvi_model,
                adata_raw,
                gt_de,
                gt_lfc,
                lfc_threshold=None,
                fdr_threshold=config.fdr_threshold,
                method=config.de_method,
                use_optimal_threshold=True,
            )
            for k, v in scvi_de_metrics.items():
                results[f"scvi_de_{k}"] = v
            print(f"    Precision: {scvi_de_metrics['precision']:.3f}")
            print(f"    Recall: {scvi_de_metrics['recall']:.3f}")
            print(f"    F1: {scvi_de_metrics['f1']:.3f}")
        except Exception as e:
            print(f"    Error in scVI DE detection: {e}")
            import traceback
            traceback.print_exc()

        # Effect size
        print(f"  Evaluating scVI effect size...")
        try:
            scvi_effect_metrics = evaluate_effect_size(
                scvi_model, adata_raw, gt_de, gt_lfc
            )
            for k, v in scvi_effect_metrics.items():
                if not k.startswith("_"):
                    results[f"scvi_{k}"] = v
            print(f"    Correlation (DE): {scvi_effect_metrics.get('effect_correlation_de', np.nan):.3f}")
        except Exception as e:
            print(f"    Error in scVI effect size: {e}")
            import traceback
            traceback.print_exc()

    except Exception as e:
        print(f"  Error loading/training scVI: {e}")
        import traceback
        traceback.print_exc()

    # ========== scDistill ==========
    print(f"\n[3/6] Loading scDistill model...")
    try:
        scdistill_model = scdistill_cache.load(scenario_name, adata)

        # Latent space (Student only)
        print(f"  Evaluating scDistill latent space...")
        scdistill_latent = scdistill_model.get_latent_representation()
        scdistill_latent_metrics = evaluate_latent_space_single(scdistill_latent, adata)
        for k, v in scdistill_latent_metrics.items():
            results[f"scdistill_{k}"] = v
        print(f"    iLISI: {scdistill_latent_metrics.get('ilisi', np.nan):.3f}")
        print(f"    NMI: {scdistill_latent_metrics.get('nmi', np.nan):.3f}")

        # DE detection
        print(f"  Evaluating scDistill DE detection...")
        try:
            scdistill_de_metrics = evaluate_de_detection(
                scdistill_model,
                adata,
                gt_de,
                gt_lfc,
                lfc_threshold=None,
                fdr_threshold=config.fdr_threshold,
                method=config.de_method,
                use_optimal_threshold=True,
            )
            for k, v in scdistill_de_metrics.items():
                results[f"scdistill_de_{k}"] = v
            print(f"    Precision: {scdistill_de_metrics['precision']:.3f}")
            print(f"    Recall: {scdistill_de_metrics['recall']:.3f}")
            print(f"    F1: {scdistill_de_metrics['f1']:.3f}")
        except Exception as e:
            print(f"    Error in scDistill DE detection: {e}")
            import traceback
            traceback.print_exc()

        # Effect size
        print(f"  Evaluating scDistill effect size...")
        try:
            scdistill_effect_metrics = evaluate_effect_size(
                scdistill_model, adata, gt_de, gt_lfc
            )
            for k, v in scdistill_effect_metrics.items():
                if not k.startswith("_"):
                    results[f"scdistill_{k}"] = v
            print(f"    Correlation (DE): {scdistill_effect_metrics.get('effect_correlation_de', np.nan):.3f}")
        except Exception as e:
            print(f"    Error in scDistill effect size: {e}")
            import traceback
            traceback.print_exc()

    except Exception as e:
        print(f"  Error loading scDistill: {e}")
        import traceback
        traceback.print_exc()

    # ========== Save visualization data ==========
    print(f"\n[4/6] Saving visualization data...")
    try:
        import scanpy as sc

        vis_dir = output_dir / "visualization"
        vis_dir.mkdir(exist_ok=True)

        # Collect latent representations
        latents = {}
        if scvi_latent is not None:
            latents['scvi'] = scvi_latent
        if scdistill_latent is not None:
            latents['scdistill'] = scdistill_latent

        # Compute UMAP for each latent space
        umap_results = {}
        for name, latent in latents.items():
            print(f"  Computing UMAP for {name}...")
            # Create temporary AnnData for UMAP computation
            adata_temp = sc.AnnData(X=latent)
            adata_temp.obsm['X_latent'] = latent
            sc.pp.neighbors(adata_temp, use_rep='X_latent', n_neighbors=15)
            sc.tl.umap(adata_temp)
            umap_results[name] = adata_temp.obsm['X_umap']

        # Save latent coordinates
        for name, latent in latents.items():
            latent_df = pd.DataFrame(
                latent,
                columns=[f'latent_{i}' for i in range(latent.shape[1])]
            )
            latent_df.to_csv(vis_dir / f"{name}_latent.csv", index=False)
            print(f"  Saved {name} latent: {vis_dir / f'{name}_latent.csv'}")

        # Save UMAP coordinates
        for name, umap in umap_results.items():
            umap_df = pd.DataFrame(umap, columns=['UMAP1', 'UMAP2'])
            umap_df.to_csv(vis_dir / f"{name}_umap.csv", index=False)
            print(f"  Saved {name} UMAP: {vis_dir / f'{name}_umap.csv'}")

        # Save cell metadata
        meta_df = adata.obs[['batch', 'celltype', 'condition']].copy()
        if 'sample' in adata.obs.columns:
            meta_df['sample'] = adata.obs['sample']
        meta_df.to_csv(vis_dir / "cell_metadata.csv", index=True)
        print(f"  Saved cell metadata: {vis_dir / 'cell_metadata.csv'}")

        # Save combined data for easy R/Python visualization
        combined_df = meta_df.reset_index()
        for name, umap in umap_results.items():
            combined_df[f'{name}_UMAP1'] = umap[:, 0]
            combined_df[f'{name}_UMAP2'] = umap[:, 1]
        combined_df.to_csv(vis_dir / "combined_umap.csv", index=False)
        print(f"  Saved combined UMAP data: {vis_dir / 'combined_umap.csv'}")

    except Exception as e:
        print(f"  Error saving visualization data: {e}")
        import traceback
        traceback.print_exc()

    # Save metrics
    metrics_path = output_dir / "metrics"
    metrics_path.mkdir(exist_ok=True)

    # Clean results for JSON
    clean_results = {}
    for k, v in results.items():
        if isinstance(v, (np.integer, np.floating)):
            v = float(v)
        if isinstance(v, float) and np.isnan(v):
            v = None
        if isinstance(v, (np.bool_,)):
            v = bool(v)
        clean_results[k] = v

    with open(metrics_path / "comparison_metrics.json", "w") as f:
        json.dump(clean_results, f, indent=2)

    print(f"\n  Results saved to {output_dir}")

    return results


def run_all_comparisons(
    scenarios: list,
    config: ComparisonConfig,
) -> pd.DataFrame:
    """Run comparison benchmarks for all scenarios.

    Returns
    -------
    results_df : pd.DataFrame
        Combined results for all scenarios
    """
    # scVI cache config
    scvi_config = {
        "max_epochs": config.scvi_max_epochs,
        "n_latent": config.scvi_n_latent,
        "n_hidden": config.scvi_n_hidden,
        "n_layers": config.scvi_n_layers,
    }

    scvi_cache = ScVIModelCache(
        cache_dir=config.output_base_dir / "scvi" / "cached_models",
        config=scvi_config,
    )

    scdistill_cache = ScDistillModelCache(
        cache_dir=config.scdistill_cache_dir,
    )

    all_results = []

    for scenario in scenarios:
        try:
            results = run_scenario(scenario, config, scvi_cache, scdistill_cache)
            all_results.append(results)
        except Exception as e:
            print(f"\nError in {scenario}: {e}")
            import traceback
            traceback.print_exc()
            all_results.append({"scenario": scenario, "error": str(e)})

    # Create summary DataFrame
    results_df = pd.DataFrame(all_results)

    # Save summary
    summary_path = config.output_base_dir / "comparison_summary.csv"
    results_df.to_csv(summary_path, index=False)
    print(f"\n{'='*60}")
    print(f"Summary saved to {summary_path}")

    # Print summary table
    print(f"\n{'='*60}")
    print("COMPARISON SUMMARY")
    print(f"{'='*60}")

    # Select key columns for display
    key_metrics = [
        "scenario",
        "scvi_de_f1", "scdistill_de_f1",
        "scvi_ilisi", "scdistill_ilisi",
        "scvi_nmi", "scdistill_nmi",
        "scvi_effect_correlation_de", "scdistill_effect_correlation_de",
    ]
    display_cols = [c for c in key_metrics if c in results_df.columns]

    if len(display_cols) > 1:
        print(results_df[display_cols].to_string(index=False))
    else:
        print(results_df.to_string())

    return results_df


def main():
    parser = argparse.ArgumentParser(description="Compare scDistill vs scVI")
    parser.add_argument(
        "--scenarios",
        type=str,
        default=None,
        help="Comma-separated list of scenarios (default: all)",
    )
    parser.add_argument(
        "--all", action="store_true", help="Run all scenarios"
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable model caching (force retrain)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for results",
    )

    args = parser.parse_args()

    # Configuration
    config = ComparisonConfig()

    if args.no_cache:
        config.use_cached_models = False

    if args.output_dir:
        config.output_base_dir = Path(args.output_dir)

    # Determine scenarios
    if args.scenarios:
        scenarios = [s.strip() for s in args.scenarios.split(",")]
    else:
        scenarios = config.scenarios

    print("=" * 60)
    print("scDistill vs scVI Comparison Benchmark")
    print("=" * 60)
    print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Scenarios: {scenarios}")
    print(f"Output: {config.output_base_dir}")
    print(f"Use cache: {config.use_cached_models}")
    print("=" * 60)

    # Run comparisons
    results_df = run_all_comparisons(scenarios, config)

    print(f"\nComparison benchmark complete!")
    return results_df


if __name__ == "__main__":
    main()
