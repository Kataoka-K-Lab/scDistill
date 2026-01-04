#!/usr/bin/env python
"""Real data benchmark: scVI vs scDistill on COVID-19 PBMC data.

Datasets:
- Wilk (GSE150728): Stanford, 5 COVID + 5 Healthy
- Stephenson (E-MTAB-10026): UK multicenter, 5 COVID + 5 Healthy

Usage:
    python benchmarks/3_real_data/run_benchmark_covid.py
    python benchmarks/3_real_data/run_benchmark_covid.py --no-cache  # Force retrain
"""
import argparse
import json
import sys
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData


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
    """Evaluate latent space quality."""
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

    # Condition preservation
    try:
        cond_asw = silhouette_score(embedding, condition_labels)
        metrics["condition_asw"] = float((cond_asw + 1) / 2)
    except Exception as e:
        print(f"  Warning: condition_asw failed: {e}")
        metrics["condition_asw"] = np.nan

    # Cell type clustering
    known_mask = celltype_labels != "unknown"
    if known_mask.sum() > 100:
        try:
            emb_known = embedding[known_mask]
            ct_known = celltype_labels[known_mask]

            n_clusters = min(len(np.unique(ct_known)), 50)  # Cap clusters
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
    """Wrapper for scVI model."""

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

        scvi.model.SCVI.setup_anndata(adata, batch_key=batch_key)
        self.model = scvi.model.SCVI(
            adata,
            n_latent=n_latent,
            n_hidden=n_hidden,
            n_layers=n_layers,
        )

    def train(self, max_epochs: int = 200, early_stopping: bool = True):
        self.model.train(max_epochs=max_epochs, early_stopping=early_stopping)

    def get_latent_representation(self):
        return self.model.get_latent_representation()

    def differential_expression(self, groupby: str, group1: str, group2: str, **kwargs):
        return self.model.differential_expression(
            groupby=groupby, group1=group1, group2=group2, **kwargs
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


def prepare_normalized_adata(adata: AnnData) -> AnnData:
    """Prepare AnnData with normalized log1p for scDistill."""
    if "counts" in adata.layers:
        X_counts = adata.layers["counts"]
    else:
        X_counts = adata.X

    adata_norm = AnnData(
        X=X_counts.copy() if hasattr(X_counts, 'copy') else X_counts,
        obs=adata.obs.copy(),
        var=adata.var.copy(),
    )

    # Normalize and log1p
    sc.pp.normalize_total(adata_norm, target_sum=1e4)
    sc.pp.log1p(adata_norm)

    return adata_norm


def run_benchmark(config: RealDataConfig, use_cache: bool = True) -> dict:
    """Run the COVID-19 PBMC benchmark."""
    print("=" * 60)
    print("Real Data Benchmark: scVI vs scDistill")
    print("COVID-19 PBMC (Wilk + Stephenson)")
    print("=" * 60)

    # Load data
    data_path = config.data_dir / "processed" / "combined_covid.h5ad"
    print(f"\n[1/7] Loading data from {data_path}...")
    adata = sc.read_h5ad(data_path)
    print(f"  Shape: {adata.shape}")
    print(f"  Studies: {adata.obs['study'].value_counts().to_dict()}")
    print(f"  Conditions: {adata.obs['condition'].value_counts().to_dict()}")

    # Check samples per study/condition
    sample_summary = adata.obs.groupby(["study", "condition"], observed=True)["sample"].nunique()
    print(f"  Samples per group:\n{sample_summary}")

    # Prepare output directories
    results_dir = config.results_dir / "comparison_covid"
    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir = results_dir / "cached_models"
    models_dir.mkdir(parents=True, exist_ok=True)

    results = {"timestamp": datetime.now().isoformat()}

    # Prepare datasets
    adata_raw = prepare_raw_adata(adata)
    adata_norm = prepare_normalized_adata(adata)

    # ========== scVI (raw counts) ==========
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

    # scVI evaluation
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

    # ========== scDistill (normalized log1p) ==========
    print(f"\n[4/7] Training/loading scDistill model...")
    scdistill_path = models_dir / "scdistill"

    if use_cache and scdistill_path.exists():
        print(f"  Loading cached scDistill model from {scdistill_path}")
        scdistill_model = Distiller.load(scdistill_path, adata_norm)
    else:
        print(f"  Training new scDistill model...")
        scdistill_model = Distiller(
            adata_norm,
            batch_key="study",
            condition_key="condition",
            n_hidden=config.n_hidden,
            n_layers_encoder=config.n_layers,
            n_layers_decoder=config.n_layers,
        )
        scdistill_model.train(max_epochs=config.max_epochs)
        print(f"  Saving scDistill model to {scdistill_path}")
        scdistill_model.save(scdistill_path)

    # scDistill evaluation
    print(f"\n[5/7] Evaluating scDistill latent space...")
    scdistill_latent = scdistill_model.get_latent_representation()
    scdistill_metrics = evaluate_latent_space(
        scdistill_latent, adata_norm,
        batch_key="study", condition_key="condition", celltype_key="celltype"
    )
    for k, v in scdistill_metrics.items():
        results[f"scdistill_{k}"] = v
    print(f"  iLISI: {scdistill_metrics.get('ilisi', np.nan):.3f}")
    print(f"  Condition ASW: {scdistill_metrics.get('condition_asw', np.nan):.3f}")

    # ========== Differential Expression ==========
    print(f"\n[6/7] Running differential expression analysis...")
    print("  (Comparing covid vs healthy across both studies)")

    # scVI DE
    print("\n  scVI DE analysis...")
    try:
        scvi_de = scvi_model.differential_expression(
            groupby="condition",
            group1="covid",
            group2="healthy",
        )
        # Compute LFC
        scvi_de["lfc"] = np.log2(
            (scvi_de["raw_normalized_mean1"] + 1e-6) /
            (scvi_de["raw_normalized_mean2"] + 1e-6)
        )
        scvi_de_sig = scvi_de[
            (scvi_de["bayes_factor"] > 1.0) &
            (abs(scvi_de["lfc"]) > config.lfc_threshold)
        ]
        results["scvi_de_total"] = len(scvi_de_sig)
        results["scvi_de_up"] = int((scvi_de_sig["lfc"] > 0).sum())
        results["scvi_de_down"] = int((scvi_de_sig["lfc"] < 0).sum())
        print(f"    DE genes (BF>1.0, |LFC|>{config.lfc_threshold}): {len(scvi_de_sig)}")
        print(f"    Up in COVID: {results['scvi_de_up']}")
        print(f"    Down in COVID: {results['scvi_de_down']}")

        scvi_de.to_csv(results_dir / "scvi_de_results.csv")
    except Exception as e:
        print(f"    Error in scVI DE: {e}")
        import traceback
        traceback.print_exc()
        results["scvi_de_total"] = np.nan

    # scDistill DE (using pseudobulk)
    print("\n  scDistill DE analysis...")
    try:
        scdistill_de = scdistill_model.differential_expression(
            groupby="condition",
            group1="covid",
            group2="healthy",
            sample_key="sample",
        )
        scdistill_de_sig = scdistill_de[
            (scdistill_de["fdr"] < config.fdr_threshold) &
            (abs(scdistill_de["lfc"]) > config.lfc_threshold)
        ]
        results["scdistill_de_total"] = len(scdistill_de_sig)
        results["scdistill_de_up"] = int((scdistill_de_sig["lfc"] > 0).sum())
        results["scdistill_de_down"] = int((scdistill_de_sig["lfc"] < 0).sum())
        print(f"    DE genes (FDR<{config.fdr_threshold}, |LFC|>{config.lfc_threshold}): {len(scdistill_de_sig)}")
        print(f"    Up in COVID: {results['scdistill_de_up']}")
        print(f"    Down in COVID: {results['scdistill_de_down']}")

        scdistill_de.to_csv(results_dir / "scdistill_de_results.csv")
    except Exception as e:
        print(f"    Error in scDistill DE: {e}")
        import traceback
        traceback.print_exc()
        results["scdistill_de_total"] = np.nan

    # DE Overlap
    if not np.isnan(results.get("scvi_de_total", np.nan)) and not np.isnan(results.get("scdistill_de_total", np.nan)):
        try:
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

        reducer = umap.UMAP(n_neighbors=30, min_dist=0.3, random_state=42)
        scvi_umap = reducer.fit_transform(scvi_latent)
        scdistill_umap = reducer.fit_transform(scdistill_latent)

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
        description="Real data benchmark: scVI vs scDistill (COVID-19 PBMC)"
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Force retrain models",
    )

    args = parser.parse_args()
    config = RealDataConfig()

    # Set up logging
    log_dir = config.base_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = log_dir / f"benchmark_covid_{timestamp}.log"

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
