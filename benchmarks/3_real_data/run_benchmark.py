#!/usr/bin/env python
"""Real data benchmark: scVI vs scDistill on mouse hypothalamus data.

Usage:
    python benchmarks/3_real_data/run_benchmark.py
    python benchmarks/3_real_data/run_benchmark.py --no-cache  # Force retrain
"""
import argparse
import json
import sys
from pathlib import Path
from datetime import datetime


class TeeLogger:
    """Write to both stdout and a log file."""

    def __init__(self, log_path: Path):
        self.terminal = sys.stdout
        self.log_path = log_path
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_file = open(log_path, "w")

    def write(self, message):
        self.terminal.write(message)
        self.log_file.write(message)
        self.log_file.flush()

    def flush(self):
        self.terminal.flush()
        self.log_file.flush()

    def close(self):
        self.log_file.close()

import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.parent
REAL_DATA_DIR = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(REAL_DATA_DIR))

from config import RealDataConfig
from scdistill import Distiller


def evaluate_latent_space(
    embedding: np.ndarray,
    adata: AnnData,
    batch_key: str = "study",
    condition_key: str = "condition",
    celltype_key: str = "celltype",
) -> dict:
    """Evaluate latent space quality.

    Parameters
    ----------
    embedding : np.ndarray
        Latent representation (n_cells, n_dims)
    adata : AnnData
        Data with batch/condition/celltype columns
    batch_key, condition_key, celltype_key : str
        Column names

    Returns
    -------
    metrics : dict
        Dictionary with evaluation metrics
    """
    from sklearn.metrics import silhouette_score
    from sklearn.cluster import KMeans
    from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score

    try:
        from scib_metrics.nearest_neighbors import NeighborsResults
        from scib_metrics import ilisi_knn, silhouette_batch
        from pynndescent import NNDescent
        SCIB_AVAILABLE = True
    except ImportError:
        SCIB_AVAILABLE = False

    batch_labels = adata.obs[batch_key].values
    condition_labels = adata.obs[condition_key].values
    celltype_labels = adata.obs[celltype_key].values

    embedding = np.asarray(embedding)
    metrics = {}

    # Batch integration metrics
    if SCIB_AVAILABLE:
        try:
            index = NNDescent(embedding, n_neighbors=91, metric="euclidean")
            indices, distances = index.query(embedding, k=91)
            neighbors = NeighborsResults(indices=indices, distances=distances)

            # iLISI (batch mixing)
            ilisi = ilisi_knn(neighbors, batch_labels)
            metrics["ilisi"] = float(np.median(ilisi))

            # Silhouette batch
            sil_batch = silhouette_batch(embedding, batch_labels, celltype_labels)
            metrics["silhouette_batch"] = float(sil_batch)

        except Exception as e:
            print(f"  Warning: scib-metrics failed: {e}")
            metrics["ilisi"] = np.nan
            metrics["silhouette_batch"] = np.nan
    else:
        metrics["ilisi"] = np.nan
        metrics["silhouette_batch"] = np.nan

    # Condition preservation (how well conditions are separated)
    try:
        cond_asw = silhouette_score(embedding, condition_labels)
        metrics["condition_asw"] = float((cond_asw + 1) / 2)
    except Exception as e:
        print(f"  Warning: condition_asw failed: {e}")
        metrics["condition_asw"] = np.nan

    # Cell type clustering (only for cells with known cell types)
    known_mask = celltype_labels != "unknown"
    if known_mask.sum() > 100:
        try:
            emb_known = embedding[known_mask]
            ct_known = celltype_labels[known_mask]

            n_clusters = len(np.unique(ct_known))
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            cluster_labels = kmeans.fit_predict(emb_known)

            nmi = normalized_mutual_info_score(ct_known, cluster_labels)
            ari = adjusted_rand_score(ct_known, cluster_labels)

            metrics["nmi"] = float(nmi)
            metrics["ari"] = float(ari)
        except Exception as e:
            print(f"  Warning: NMI/ARI failed: {e}")
            metrics["nmi"] = np.nan
            metrics["ari"] = np.nan
    else:
        metrics["nmi"] = np.nan
        metrics["ari"] = np.nan

    return metrics


class ScVIWrapper:
    """Wrapper for scVI model to match scDistill interface."""

    def __init__(
        self,
        adata: AnnData,
        batch_key: str = "study",
        n_latent: int = 10,
        n_hidden: int = 128,
        n_layers: int = 2,
    ):
        import scvi

        self.adata = adata
        self.batch_key = batch_key

        # Setup anndata
        scvi.model.SCVI.setup_anndata(
            adata,
            batch_key=batch_key,
        )

        # Create model
        self.model = scvi.model.SCVI(
            adata,
            n_latent=n_latent,
            n_hidden=n_hidden,
            n_layers=n_layers,
        )

    def train(self, max_epochs: int = 200, early_stopping: bool = True):
        self.model.train(
            max_epochs=max_epochs,
            early_stopping=early_stopping,
        )

    def get_latent_representation(self):
        return self.model.get_latent_representation()

    def differential_expression(
        self,
        groupby: str,
        group1: str,
        group2: str,
        **kwargs,
    ) -> pd.DataFrame:
        """Run differential expression analysis."""
        return self.model.differential_expression(
            groupby=groupby,
            group1=group1,
            group2=group2,
            **kwargs,
        )

    def save(self, path: str):
        self.model.save(path, overwrite=True)

    @classmethod
    def load(cls, path: str, adata: AnnData, batch_key: str = "study"):
        import scvi

        scvi.model.SCVI.setup_anndata(adata, batch_key=batch_key)
        obj = cls.__new__(cls)
        obj.adata = adata
        obj.batch_key = batch_key
        obj.model = scvi.model.SCVI.load(path, adata=adata)
        return obj


def prepare_raw_adata(adata: AnnData) -> AnnData:
    """Prepare AnnData with raw counts for scVI."""
    if "counts" in adata.layers:
        X_raw = adata.layers["counts"]
    else:
        X_raw = adata.X

    adata_raw = AnnData(
        X=X_raw.copy() if hasattr(X_raw, 'copy') else X_raw,
        obs=adata.obs.copy(),
        var=adata.var.copy(),
    )
    return adata_raw


def run_benchmark(config: RealDataConfig, use_cache: bool = True) -> dict:
    """Run the real data benchmark.

    Parameters
    ----------
    config : RealDataConfig
        Configuration
    use_cache : bool
        Whether to use cached models

    Returns
    -------
    results : dict
        Benchmark results
    """
    print("=" * 60)
    print("Real Data Benchmark: scVI vs scDistill")
    print("Mouse Hypothalamus (Campbell + Chen)")
    print("=" * 60)

    # Load data
    data_path = config.data_dir / "processed" / "combined.h5ad"
    print(f"\n[1/7] Loading data from {data_path}...")
    adata = sc.read_h5ad(data_path)
    print(f"  Shape: {adata.shape}")
    print(f"  Studies: {adata.obs['study'].value_counts().to_dict()}")
    print(f"  Conditions: {adata.obs['condition'].value_counts().to_dict()}")

    # Prepare output directories
    results_dir = config.results_dir / "comparison"
    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir = results_dir / "cached_models"
    models_dir.mkdir(parents=True, exist_ok=True)

    results = {"timestamp": datetime.now().isoformat()}

    # Prepare raw counts for scVI
    adata_raw = prepare_raw_adata(adata)

    # ========== scVI ==========
    print(f"\n[2/7] Training/loading scVI model...")
    scvi_path = models_dir / "scvi"

    if use_cache and scvi_path.exists():
        print(f"  Loading cached scVI model from {scvi_path}")
        scvi_model = ScVIWrapper.load(str(scvi_path), adata_raw, batch_key="study")
    else:
        print(f"  Training new scVI model...")
        scvi_model = ScVIWrapper(
            adata_raw,
            batch_key="study",
            n_latent=config.n_latent,
            n_hidden=config.n_hidden,
            n_layers=config.n_layers,
        )
        scvi_model.train(max_epochs=config.max_epochs, early_stopping=True)
        print(f"  Saving scVI model to {scvi_path}")
        scvi_model.save(str(scvi_path))

    # scVI latent space evaluation
    print(f"\n[3/7] Evaluating scVI latent space...")
    scvi_latent = scvi_model.get_latent_representation()
    scvi_metrics = evaluate_latent_space(
        scvi_latent, adata_raw,
        batch_key="study", condition_key="condition", celltype_key="celltype"
    )
    for k, v in scvi_metrics.items():
        results[f"scvi_{k}"] = v
    print(f"  iLISI: {scvi_metrics.get('ilisi', np.nan):.3f}")
    print(f"  Condition ASW: {scvi_metrics.get('condition_asw', np.nan):.3f}")

    # ========== scDistill ==========
    print(f"\n[4/7] Training/loading scDistill model...")
    scdistill_path = models_dir / "scdistill"

    if use_cache and scdistill_path.exists():
        print(f"  Loading cached scDistill model from {scdistill_path}")
        scdistill_model = Distiller.load(scdistill_path, adata)
    else:
        print(f"  Training new scDistill model...")
        scdistill_model = Distiller(
            adata,
            batch_key="study",
            condition_key="condition",
            n_hidden=config.n_hidden,
            n_layers_encoder=config.n_layers,
            n_layers_decoder=config.n_layers,
        )
        scdistill_model.train(max_epochs=config.max_epochs)
        print(f"  Saving scDistill model to {scdistill_path}")
        scdistill_model.save(scdistill_path)

    # scDistill latent space evaluation
    print(f"\n[5/7] Evaluating scDistill latent space...")
    scdistill_latent = scdistill_model.get_latent_representation()
    scdistill_metrics = evaluate_latent_space(
        scdistill_latent, adata,
        batch_key="study", condition_key="condition", celltype_key="celltype"
    )
    for k, v in scdistill_metrics.items():
        results[f"scdistill_{k}"] = v
    print(f"  iLISI: {scdistill_metrics.get('ilisi', np.nan):.3f}")
    print(f"  Condition ASW: {scdistill_metrics.get('condition_asw', np.nan):.3f}")

    # ========== Differential Expression ==========
    # Only on Chen data (has normal vs food_deprived)
    print(f"\n[6/7] Running differential expression analysis...")
    print("  (Comparing normal vs food_deprived in Chen dataset)")

    # Filter to Chen data only for DE
    chen_mask = adata.obs["study"] == "chen"
    adata_chen = adata[chen_mask].copy()
    adata_chen_raw = adata_raw[chen_mask].copy()

    # scVI DE
    # scVI uses Bayesian approach: bayes_factor > 1.0 (log BF) is conventionally significant
    # LFC is computed from raw_mean1 / raw_mean2
    print("\n  scVI DE analysis...")
    try:
        scvi_de = scvi_model.differential_expression(
            groupby="condition",
            group1="food_deprived",
            group2="normal",
        )
        # Compute LFC: log2(mean1 / mean2)
        scvi_de["lfc"] = np.log2(
            (scvi_de["raw_normalized_mean1"] + 1e-6) /
            (scvi_de["raw_normalized_mean2"] + 1e-6)
        )
        # scVI significance: bayes_factor > 1.0 (log BF)
        scvi_de_sig = scvi_de[
            (scvi_de["bayes_factor"] > 1.0) &
            (abs(scvi_de["lfc"]) > config.lfc_threshold)
        ]
        results["scvi_de_total"] = len(scvi_de_sig)
        results["scvi_de_up"] = (scvi_de_sig["lfc"] > 0).sum()
        results["scvi_de_down"] = (scvi_de_sig["lfc"] < 0).sum()
        print(f"    DE genes (BF>1.0, |LFC|>{config.lfc_threshold}): {len(scvi_de_sig)}")
        print(f"    Up in food_deprived: {results['scvi_de_up']}")
        print(f"    Down in food_deprived: {results['scvi_de_down']}")

        # Save DE results
        scvi_de.to_csv(results_dir / "scvi_de_results.csv")
    except Exception as e:
        print(f"    Error in scVI DE: {e}")
        import traceback
        traceback.print_exc()
        results["scvi_de_total"] = np.nan

    # scDistill DE
    # Uses pseudobulk with FDR and LFC thresholds
    print("\n  scDistill DE analysis...")
    try:
        scdistill_de = scdistill_model.differential_expression(
            groupby="condition",
            group1="food_deprived",
            group2="normal",
            sample_key="sample",  # Required for pseudobulk
        )
        # scDistill columns: lfc, fdr, is_de
        scdistill_de_sig = scdistill_de[
            (scdistill_de["fdr"] < config.fdr_threshold) &
            (abs(scdistill_de["lfc"]) > config.lfc_threshold)
        ]
        results["scdistill_de_total"] = len(scdistill_de_sig)
        results["scdistill_de_up"] = (scdistill_de_sig["lfc"] > 0).sum()
        results["scdistill_de_down"] = (scdistill_de_sig["lfc"] < 0).sum()
        print(f"    DE genes (FDR<{config.fdr_threshold}, |LFC|>{config.lfc_threshold}): {len(scdistill_de_sig)}")
        print(f"    Up in food_deprived: {results['scdistill_de_up']}")
        print(f"    Down in food_deprived: {results['scdistill_de_down']}")

        # Save DE results
        scdistill_de.to_csv(results_dir / "scdistill_de_results.csv")
    except Exception as e:
        print(f"    Error in scDistill DE: {e}")
        import traceback
        traceback.print_exc()
        results["scdistill_de_total"] = np.nan

    # ========== DE Overlap Analysis ==========
    if "scvi_de_total" in results and "scdistill_de_total" in results:
        try:
            # scVI uses index for gene names, scDistill uses 'gene' column
            scvi_de_genes = set(scvi_de_sig.index)
            scdistill_de_genes = set(scdistill_de_sig["gene"].values) if "gene" in scdistill_de_sig.columns else set(scdistill_de_sig.index)
            overlap = scvi_de_genes & scdistill_de_genes
            union = scvi_de_genes | scdistill_de_genes
            results["de_overlap"] = len(overlap)
            results["de_jaccard"] = len(overlap) / len(union) if len(union) > 0 else 0
            print(f"\n  DE overlap: {len(overlap)} genes")
            print(f"  Jaccard index: {results['de_jaccard']:.3f}")
        except Exception:
            pass

    # ========== UMAP Visualization ==========
    print(f"\n[7/7] Generating UMAP visualizations...")
    viz_dir = results_dir / "visualization"
    viz_dir.mkdir(parents=True, exist_ok=True)

    try:
        import umap

        # Compute UMAPs
        reducer = umap.UMAP(n_neighbors=30, min_dist=0.3, random_state=42)
        scvi_umap = reducer.fit_transform(scvi_latent)
        scdistill_umap = reducer.fit_transform(scdistill_latent)

        # Save UMAP coordinates
        umap_df = pd.DataFrame({
            "index": adata.obs_names,
            "study": adata.obs["study"].values,
            "condition": adata.obs["condition"].values,
            "celltype": adata.obs["celltype"].values,
            "scvi_UMAP1": scvi_umap[:, 0],
            "scvi_UMAP2": scvi_umap[:, 1],
            "scdistill_UMAP1": scdistill_umap[:, 0],
            "scdistill_UMAP2": scdistill_umap[:, 1],
        })
        umap_df.to_csv(viz_dir / "combined_umap.csv", index=False)
        print(f"  Saved UMAP coordinates to {viz_dir / 'combined_umap.csv'}")

    except Exception as e:
        print(f"  Error generating UMAP: {e}")

    # Save results
    results_file = results_dir / "benchmark_results.json"
    with open(results_file, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to {results_file}")

    # Print summary
    print("\n" + "=" * 60)
    print("BENCHMARK SUMMARY")
    print("=" * 60)
    print(f"\n{'Metric':<25} {'scVI':>12} {'scDistill':>12}")
    print("-" * 50)
    print(f"{'iLISI (batch mixing)':<25} {results.get('scvi_ilisi', np.nan):>12.3f} {results.get('scdistill_ilisi', np.nan):>12.3f}")
    print(f"{'Silhouette (batch)':<25} {results.get('scvi_silhouette_batch', np.nan):>12.3f} {results.get('scdistill_silhouette_batch', np.nan):>12.3f}")
    print(f"{'Condition ASW':<25} {results.get('scvi_condition_asw', np.nan):>12.3f} {results.get('scdistill_condition_asw', np.nan):>12.3f}")
    print(f"{'NMI (cell type)':<25} {results.get('scvi_nmi', np.nan):>12.3f} {results.get('scdistill_nmi', np.nan):>12.3f}")
    print(f"{'ARI (cell type)':<25} {results.get('scvi_ari', np.nan):>12.3f} {results.get('scdistill_ari', np.nan):>12.3f}")
    print("-" * 50)
    print(f"{'DE genes total':<25} {results.get('scvi_de_total', 'N/A'):>12} {results.get('scdistill_de_total', 'N/A'):>12}")
    print(f"{'DE overlap':<25} {results.get('de_overlap', 'N/A'):>12}")
    print(f"{'DE Jaccard':<25} {results.get('de_jaccard', np.nan):>12.3f}")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Real data benchmark: scVI vs scDistill"
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Force retrain models (don't use cache)",
    )

    args = parser.parse_args()
    config = RealDataConfig()

    # Set up logging
    log_dir = config.base_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = log_dir / f"benchmark_{timestamp}.log"

    tee = TeeLogger(log_path)
    sys.stdout = tee
    sys.stderr = tee

    try:
        print(f"Log file: {log_path}")
        results = run_benchmark(config, use_cache=not args.no_cache)
    finally:
        sys.stdout = tee.terminal
        sys.stderr = tee.terminal
        tee.close()
        print(f"\nLog saved to: {log_path}")

    return 0


if __name__ == "__main__":
    exit(main())
