#!/usr/bin/env python
"""Compute Bio Detection F1 - Cell type marker gene detection.

This script computes how well each method preserves cell type-specific
marker genes by performing 1-vs-rest DE analysis for each cell type
and comparing with ground truth markers.

Output: benchmarks/1_Method_Comparison/figures/data/bio_detection.csv
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.metrics import precision_score, recall_score, f1_score

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

# Paths
BASE_DIR = Path(__file__).parent
RESULTS_DIR = BASE_DIR / "results"
FIGURES_DATA_DIR = BASE_DIR / "figures" / "data"
SIMULATION_DIR = BASE_DIR.parent.parent / "simulation" / "results"

# Methods to evaluate
METHODS = ["scvi", "scanvi", "scdisinfact", "scdistill", "raw", "scgen"]

# Scenarios
SCENARIOS = list(range(1, 7))

# Thresholds for marker detection
FDR_THRESHOLD = 0.05
LFC_THRESHOLD = 0.5  # Higher threshold for marker genes


def load_scenario_data(scenario: int) -> sc.AnnData:
    """Load scenario data."""
    data_path = SIMULATION_DIR / f"scenario{scenario}" / "data.h5ad"
    if not data_path.exists():
        raise FileNotFoundError(f"Data not found: {data_path}")
    return sc.read_h5ad(data_path)


def get_corrected_expression(
    scenario: int,
    method: str,
    adata: sc.AnnData,
) -> np.ndarray:
    """Get corrected expression from a method.

    Returns
    -------
    np.ndarray
        Corrected expression (n_cells, n_genes) in CPM-like scale.
    """
    if method == "raw":
        # Use original counts
        if "counts" in adata.layers:
            X = adata.layers["counts"]
        else:
            X = adata.X
        if hasattr(X, "toarray"):
            X = X.toarray()
        return X

    elif method in ["scvi", "scanvi"]:
        import scvi

        model_dir = RESULTS_DIR / f"scenario{scenario}" / method / "model"

        # Prepare raw counts
        adata_raw = adata.copy()
        if "counts" in adata.layers:
            adata_raw.X = adata.layers["counts"]

        if method == "scvi":
            model_path = model_dir / "scvi_model"
            scvi.model.SCVI.setup_anndata(adata_raw, batch_key="batch")
            model = scvi.model.SCVI.load(str(model_path), adata=adata_raw)
        else:  # scanvi
            model_path = model_dir / "scanvi_model"
            scvi.model.SCANVI.setup_anndata(
                adata_raw,
                batch_key="batch",
                labels_key="celltype",
                unlabeled_category="Unknown",
            )
            model = scvi.model.SCANVI.load(str(model_path), adata=adata_raw)

        corrected = model.get_normalized_expression(adata_raw, return_numpy=True)
        corrected = corrected * 1e4  # CPM scale
        return corrected

    elif method == "scdisinfact":
        model_dir = RESULTS_DIR / f"scenario{scenario}" / "scdisinfact" / "model"
        corrected_path = model_dir / "corrected.npy"

        if not corrected_path.exists():
            raise FileNotFoundError(f"Corrected expression not found: {corrected_path}")

        corrected = np.load(corrected_path)
        # scDisInFact outputs log1p-transformed values
        corrected_linear = np.expm1(corrected)
        # Scale to CPM
        corrected_cpm = corrected_linear * 1e4 / corrected_linear.sum(axis=1, keepdims=True) * 1e4
        corrected_cpm = np.clip(corrected_cpm, 0, None)
        return corrected_cpm

    elif method == "scdistill":
        from scdistill import Distiller

        model_dir = RESULTS_DIR / f"scenario{scenario}" / "scdistill" / "model"

        # Load scDistill model
        model = Distiller.load(str(model_dir), adata=adata)

        # Get corrected expression (log2(CPM+1) scale)
        corrected_log = model.corrected_expression()

        # Convert to linear scale for DESeq2
        corrected_linear = np.power(2, corrected_log) - 1
        return corrected_linear

    elif method == "scgen":
        model_dir = RESULTS_DIR / f"scenario{scenario}" / "scgen" / "model"
        corrected_path = model_dir / "corrected.npy"

        if not corrected_path.exists():
            raise FileNotFoundError(f"Corrected expression not found: {corrected_path}")

        corrected = np.load(corrected_path)
        # scGen outputs linear count-space → CPM
        lib_sizes = corrected.sum(axis=1, keepdims=True)
        lib_sizes = np.where(lib_sizes == 0, 1, lib_sizes)
        corrected_cpm = corrected / lib_sizes * 1e4
        return np.clip(corrected_cpm, 0, None)

    else:
        raise ValueError(f"Unknown method: {method}")


def run_1_vs_rest_deseq2(
    X: np.ndarray,
    adata: sc.AnnData,
    target_celltype: str,
    celltype_key: str = "celltype",
    sample_key: str = "sample",
    min_cells_per_sample: int = 5,
) -> pd.DataFrame:
    """Run DESeq2 for 1-vs-rest comparison.

    Parameters
    ----------
    X : np.ndarray
        Expression matrix (n_cells, n_genes).
    adata : sc.AnnData
        AnnData with metadata.
    target_celltype : str
        Cell type to compare against all others.
    celltype_key : str
        Cell type column name.
    sample_key : str
        Sample column for pseudobulk aggregation.
    min_cells_per_sample : int
        Minimum cells per sample to include.

    Returns
    -------
    pd.DataFrame
        DE results with columns: gene, lfc, fdr, is_marker.
    """
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds import DeseqStats

    # Create 1-vs-rest labels
    celltype_col = adata.obs[celltype_key].astype(str)
    is_target = (celltype_col == target_celltype).values

    sample_labels = adata.obs[sample_key].values
    unique_samples = np.unique(sample_labels)

    # Find samples with enough cells in each group
    samples_target = []
    samples_other = []

    for sample in unique_samples:
        sample_mask = sample_labels == sample
        n_target = np.sum(sample_mask & is_target)
        n_other = np.sum(sample_mask & ~is_target)
        if n_target >= min_cells_per_sample:
            samples_target.append(sample)
        if n_other >= min_cells_per_sample:
            samples_other.append(sample)

    if len(samples_target) < 2 or len(samples_other) < 2:
        logger.warning(f"    Insufficient samples for {target_celltype} (<2 per group)")
        return pd.DataFrame({
            "gene": adata.var_names.values,
            "lfc": np.zeros(len(adata.var_names)),
            "fdr": np.ones(len(adata.var_names)),
            "is_marker": np.zeros(len(adata.var_names), dtype=bool),
        })

    # Compute pseudobulk (sum-based)
    def compute_pseudobulk(samples, group_mask):
        pseudobulk = []
        for sample in samples:
            mask = (sample_labels == sample) & group_mask
            if mask.sum() > 0:
                pseudobulk.append(X[mask].sum(axis=0))
        return np.array(pseudobulk)

    pb_target = compute_pseudobulk(samples_target, is_target)
    pb_other = compute_pseudobulk(samples_other, ~is_target)

    # Combine for DESeq2
    counts = np.vstack([pb_target, pb_other])
    counts = np.round(counts).astype(int)
    counts = np.maximum(counts, 0)

    sample_ids = [f"target_{s}" for s in samples_target] + [f"other_{s}" for s in samples_other]
    conditions_list = ["target"] * len(samples_target) + ["other"] * len(samples_other)

    counts_df = pd.DataFrame(
        counts,
        index=sample_ids,
        columns=adata.var_names.values,
    )

    metadata = pd.DataFrame({
        "condition": conditions_list,
    }, index=sample_ids)
    metadata["condition"] = metadata["condition"].astype("category")

    # Run DESeq2
    try:
        dds = DeseqDataSet(
            counts=counts_df,
            metadata=metadata,
            design_factors="condition",
            refit_cooks=True,
            quiet=True,
        )
        dds.deseq2()

        stats = DeseqStats(dds, contrast=["condition", "target", "other"], quiet=True)
        stats.summary()

        results = stats.results_df

        lfc = results["log2FoldChange"].fillna(0).values
        pvals = results["padj"].fillna(1).values
        # Marker genes should be UP-regulated in target (positive LFC)
        is_marker = (pvals < FDR_THRESHOLD) & (lfc >= LFC_THRESHOLD)

        return pd.DataFrame({
            "gene": adata.var_names.values,
            "lfc": lfc,
            "fdr": pvals,
            "is_marker": is_marker,
        })

    except Exception as e:
        logger.warning(f"    DESeq2 failed for {target_celltype}: {e}")
        return pd.DataFrame({
            "gene": adata.var_names.values,
            "lfc": np.zeros(len(adata.var_names)),
            "fdr": np.ones(len(adata.var_names)),
            "is_marker": np.zeros(len(adata.var_names), dtype=bool),
        })


def compute_marker_metrics(
    pred_is_marker: np.ndarray,
    gt_is_marker: np.ndarray,
) -> dict:
    """Compute marker detection metrics."""
    precision = precision_score(gt_is_marker, pred_is_marker, zero_division=0)
    recall = recall_score(gt_is_marker, pred_is_marker, zero_division=0)
    f1 = f1_score(gt_is_marker, pred_is_marker, zero_division=0)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "n_pred": pred_is_marker.sum(),
        "n_true": gt_is_marker.sum(),
        "n_tp": (pred_is_marker & gt_is_marker).sum(),
    }


def load_existing_metrics(scenario: int, method: str) -> dict:
    """Load existing metrics from JSON."""
    metrics_path = RESULTS_DIR / f"scenario{scenario}" / method / "metrics" / "metrics.json"
    if not metrics_path.exists():
        return {}

    with open(metrics_path) as f:
        data = json.load(f)

    metrics = data.get("metrics", {})
    return {
        "batch_correction": metrics.get("batch_correction"),
        "bio_conservation": metrics.get("bio_conservation"),
    }


def main():
    parser = argparse.ArgumentParser(description="Compute Bio Detection F1")
    parser.add_argument(
        "--scenarios",
        type=str,
        default=None,
        help="Comma-separated scenario numbers (default: 1-6)",
    )
    parser.add_argument(
        "--methods",
        type=str,
        default=None,
        help="Comma-separated methods",
    )
    args = parser.parse_args()

    scenarios = SCENARIOS
    if args.scenarios:
        scenarios = [int(s.strip()) for s in args.scenarios.split(",")]

    methods = METHODS
    if args.methods:
        methods = [m.strip().lower() for m in args.methods.split(",")]

    logger.info("=" * 60)
    logger.info("Computing Bio Detection F1 (Cell Type Marker Detection)")
    logger.info("=" * 60)
    logger.info(f"Scenarios: {scenarios}")
    logger.info(f"Methods: {methods}")

    # Create output directory
    FIGURES_DATA_DIR.mkdir(parents=True, exist_ok=True)

    records = []

    for scenario in scenarios:
        logger.info(f"\n{'='*40}")
        logger.info(f"Scenario {scenario}")
        logger.info(f"{'='*40}")

        # Load data
        try:
            adata = load_scenario_data(scenario)
            logger.info(f"  Loaded data: {adata.shape}")
        except FileNotFoundError as e:
            logger.error(f"  {e}")
            continue

        # Get cell types and their marker columns
        celltypes = adata.obs["celltype"].unique().tolist()
        marker_cols = {
            ct: f"is_{ct}_marker" for ct in celltypes
            if f"is_{ct}_marker" in adata.var.columns
        }

        if not marker_cols:
            # Try alternative naming
            marker_cols = {}
            for col in adata.var.columns:
                if col.startswith("is_") and col.endswith("_marker"):
                    ct = col.replace("is_", "").replace("_marker", "")
                    # Match with actual celltype names (case-insensitive)
                    for actual_ct in celltypes:
                        if ct.lower() == actual_ct.lower():
                            marker_cols[actual_ct] = col
                            break

        logger.info(f"  Cell types: {celltypes}")
        logger.info(f"  Marker columns: {marker_cols}")

        for method in methods:
            logger.info(f"\n  Processing {method}...")

            try:
                # Get corrected expression
                corrected = get_corrected_expression(scenario, method, adata)
                logger.info(f"    Expression shape: {corrected.shape}")

                # Compute marker detection for each cell type
                celltype_results = []

                for celltype, marker_col in marker_cols.items():
                    logger.info(f"    {celltype} vs rest...")

                    # Ground truth
                    gt_is_marker = adata.var[marker_col].values.astype(bool)
                    n_gt = gt_is_marker.sum()

                    # Run 1-vs-rest DE
                    de_df = run_1_vs_rest_deseq2(corrected, adata, celltype)
                    pred_is_marker = de_df["is_marker"].values

                    # Compute metrics
                    metrics = compute_marker_metrics(pred_is_marker, gt_is_marker)
                    metrics["celltype"] = celltype
                    celltype_results.append(metrics)

                    logger.info(f"      GT: {n_gt}, Pred: {metrics['n_pred']}, "
                               f"TP: {metrics['n_tp']}, F1: {metrics['f1']:.3f}")

                # Average across cell types
                avg_f1 = np.mean([r["f1"] for r in celltype_results])
                avg_precision = np.mean([r["precision"] for r in celltype_results])
                avg_recall = np.mean([r["recall"] for r in celltype_results])

                # Load existing metrics
                existing_metrics = load_existing_metrics(scenario, method)

                record = {
                    "scenario": scenario,
                    "method": method,
                    "bio_f1": avg_f1,
                    "bio_precision": avg_precision,
                    "bio_recall": avg_recall,
                    **existing_metrics,
                }
                records.append(record)

                logger.info(f"    Average Bio F1: {avg_f1:.3f}")

            except Exception as e:
                logger.error(f"    Failed: {e}")
                import traceback
                traceback.print_exc()
                continue

    # Create output DataFrame
    if not records:
        logger.error("No results to save!")
        return

    df = pd.DataFrame(records)

    # Reorder columns
    col_order = [
        "scenario", "method",
        "bio_f1", "bio_precision", "bio_recall",
        "batch_correction", "bio_conservation",
    ]
    col_order = [c for c in col_order if c in df.columns]
    df = df[col_order]

    # Save to CSV
    output_path = FIGURES_DATA_DIR / "bio_detection.csv"
    df.to_csv(output_path, index=False)
    logger.info(f"\n{'='*60}")
    logger.info(f"Saved results to {output_path}")
    logger.info(f"Total records: {len(df)}")

    # Print summary
    logger.info(f"\n{'='*60}")
    logger.info("Summary by method:")
    summary = df.groupby("method")["bio_f1"].agg(["mean", "std", "count"])
    logger.info(f"\n{summary}")


if __name__ == "__main__":
    main()
