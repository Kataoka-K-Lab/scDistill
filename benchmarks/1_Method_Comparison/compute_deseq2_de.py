#!/usr/bin/env python
"""Compute DESeq2-based DE for scVI, scANVI, scDisInFact.

This script computes DE detection using pseudobulk DESeq2 on corrected expression
from scVI, scANVI, and scDisInFact models. This enables fair comparison with
scDistill which uses DESeq2-based pseudobulk DE.

Output: benchmarks/1_Method_Comparison/figures/data/de_comparison.csv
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

# Methods to compute DESeq2 DE for
METHODS = ["scvi", "scanvi", "scdisinfact", "scgen"]

# Scenarios (basic)
SCENARIOS = list(range(1, 7))

# Benchmark configuration
FDR_THRESHOLD = 0.05
LFC_THRESHOLD = 0.2


def load_scenario_data(scenario: int) -> sc.AnnData:
    """Load scenario data."""
    data_path = SIMULATION_DIR / f"scenario{scenario}" / "data.h5ad"
    if not data_path.exists():
        raise FileNotFoundError(f"Data not found: {data_path}")
    return sc.read_h5ad(data_path)


def get_corrected_expression_scvi(
    scenario: int,
    method: str,
    adata: sc.AnnData,
) -> np.ndarray:
    """Get corrected expression from scVI/scANVI model.

    Parameters
    ----------
    scenario : int
        Scenario number.
    method : str
        'scvi' or 'scanvi'.
    adata : sc.AnnData
        Input data (raw counts).

    Returns
    -------
    np.ndarray
        Corrected expression (n_cells, n_genes) in CPM scale.
    """
    import scvi

    model_dir = RESULTS_DIR / f"scenario{scenario}" / method / "model"

    if method == "scvi":
        model_path = model_dir / "scvi_model"
        scvi.model.SCVI.setup_anndata(adata, batch_key="batch")
        model = scvi.model.SCVI.load(str(model_path), adata=adata)
    elif method == "scanvi":
        model_path = model_dir / "scanvi_model"
        scvi.model.SCANVI.setup_anndata(
            adata,
            batch_key="batch",
            labels_key="celltype",
            unlabeled_category="Unknown",
        )
        model = scvi.model.SCANVI.load(str(model_path), adata=adata)
    else:
        raise ValueError(f"Unknown method: {method}")

    # get_normalized_expression returns ratio (sum to 1), scale to 1e4 (CPM)
    corrected = model.get_normalized_expression(adata, return_numpy=True)
    corrected = corrected * 1e4  # CPM scale

    return corrected


def get_corrected_expression_scdisinfact(scenario: int) -> np.ndarray:
    """Load corrected expression from scDisInFact model.

    scDisInFact outputs log1p-transformed expression. We convert back to
    linear scale and rescale to CPM-like values for DESeq2 compatibility.

    Parameters
    ----------
    scenario : int
        Scenario number.

    Returns
    -------
    np.ndarray
        Corrected expression (n_cells, n_genes) in CPM-like scale.
    """
    model_dir = RESULTS_DIR / f"scenario{scenario}" / "scdisinfact" / "model"
    corrected_path = model_dir / "corrected.npy"

    if not corrected_path.exists():
        raise FileNotFoundError(f"Corrected expression not found: {corrected_path}")

    corrected = np.load(corrected_path)

    # scDisInFact outputs log1p-transformed values (natural log)
    # Convert back to linear scale: expm1(x) = exp(x) - 1
    corrected_linear = np.expm1(corrected)

    # Scale to CPM-like values (similar to scVI output range)
    # scVI outputs mean ~5 CPM, scDisInFact log values mean ~1.6
    # After expm1: mean ~4, so scale up to CPM range
    corrected_cpm = corrected_linear * 1e4 / corrected_linear.sum(axis=1, keepdims=True) * 1e4
    corrected_cpm = np.clip(corrected_cpm, 0, None)  # Ensure non-negative

    return corrected_cpm


def run_pseudobulk_deseq2(
    X: np.ndarray,
    adata: sc.AnnData,
    condition_key: str = "condition",
    sample_key: str = "sample",
    min_cells_per_sample: int = 5,
) -> pd.DataFrame:
    """Run DESeq2 on pseudobulk data.

    Parameters
    ----------
    X : np.ndarray
        Expression matrix (n_cells, n_genes). CPM or similar scale.
    adata : sc.AnnData
        AnnData with metadata.
    condition_key : str
        Condition column for DE comparison.
    sample_key : str
        Sample column for pseudobulk aggregation.
    min_cells_per_sample : int
        Minimum cells per sample to include.

    Returns
    -------
    pd.DataFrame
        DE results with columns: gene, lfc, fdr, is_de.
    """
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds import DeseqStats

    # Get condition groups
    conditions = adata.obs[condition_key].astype(str).unique()
    if len(conditions) != 2:
        raise ValueError(f"Expected 2 conditions, got {len(conditions)}")

    # Sort conditions: treatment first (idx1), control second (idx2)
    sorted_conds = sorted([str(c) for c in conditions], reverse=True)
    group1, group2 = sorted_conds[0], sorted_conds[1]  # group1=treated, group2=control

    condition_col = adata.obs[condition_key].astype(str)
    idx1 = (condition_col == group1).values
    idx2 = (condition_col == group2).values

    sample_labels = adata.obs[sample_key].values

    # Find samples with enough cells
    unique_samples = np.unique(sample_labels)
    samples_g1 = []
    samples_g2 = []

    for sample in unique_samples:
        sample_mask = sample_labels == sample
        n_g1 = np.sum(sample_mask & idx1)
        n_g2 = np.sum(sample_mask & idx2)
        if n_g1 >= min_cells_per_sample:
            samples_g1.append(sample)
        if n_g2 >= min_cells_per_sample:
            samples_g2.append(sample)

    logger.info(f"    Group 1 ({group1}): {len(samples_g1)} samples")
    logger.info(f"    Group 2 ({group2}): {len(samples_g2)} samples")

    if len(samples_g1) < 2 or len(samples_g2) < 2:
        logger.warning("    Insufficient samples for DESeq2 (<2 per group)")
        return pd.DataFrame({
            "gene": adata.var_names.values,
            "lfc": np.zeros(len(adata.var_names)),
            "fdr": np.ones(len(adata.var_names)),
            "is_de": np.zeros(len(adata.var_names), dtype=bool),
        })

    # Compute pseudobulk (sum-based, not mean)
    # DESeq2 expects count-like data where variance scales with mean
    # Sum-based pseudobulk preserves this relationship better than mean
    def compute_pseudobulk(samples, group_mask):
        pseudobulk = []
        for sample in samples:
            mask = (sample_labels == sample) & group_mask
            if mask.sum() > 0:
                # Sum across cells in sample (preserves count-like properties)
                pseudobulk.append(X[mask].sum(axis=0))
        return np.array(pseudobulk)

    pb_g1 = compute_pseudobulk(samples_g1, idx1)
    pb_g2 = compute_pseudobulk(samples_g2, idx2)

    # Combine for DESeq2
    counts = np.vstack([pb_g1, pb_g2])
    counts = np.round(counts).astype(int)
    counts = np.maximum(counts, 0)

    sample_ids = [f"g1_{s}" for s in samples_g1] + [f"g2_{s}" for s in samples_g2]
    conditions_list = ["group1"] * len(samples_g1) + ["group2"] * len(samples_g2)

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

        stats = DeseqStats(dds, contrast=["condition", "group1", "group2"], quiet=True)
        stats.summary()

        results = stats.results_df

        lfc = results["log2FoldChange"].fillna(0).values
        pvals = results["padj"].fillna(1).values
        is_de = (pvals < FDR_THRESHOLD) & (np.abs(lfc) >= LFC_THRESHOLD)

        return pd.DataFrame({
            "gene": adata.var_names.values,
            "lfc": lfc,
            "fdr": pvals,
            "is_de": is_de,
        })

    except Exception as e:
        logger.warning(f"    DESeq2 failed: {e}")
        return pd.DataFrame({
            "gene": adata.var_names.values,
            "lfc": np.zeros(len(adata.var_names)),
            "fdr": np.ones(len(adata.var_names)),
            "is_de": np.zeros(len(adata.var_names), dtype=bool),
        })


def compute_de_metrics(
    pred_is_de: np.ndarray,
    gt_is_de: np.ndarray,
    pred_lfc: np.ndarray = None,
    gt_lfc: np.ndarray = None,
) -> dict:
    """Compute DE detection metrics.

    Parameters
    ----------
    pred_is_de : np.ndarray
        Predicted DE status (boolean).
    gt_is_de : np.ndarray
        Ground truth DE status (boolean).
    pred_lfc : np.ndarray, optional
        Predicted LFC values.
    gt_lfc : np.ndarray, optional
        Ground truth LFC values.

    Returns
    -------
    dict
        Dictionary with precision, recall, f1, direction accuracy.
    """
    precision = precision_score(gt_is_de, pred_is_de, zero_division=0)
    recall = recall_score(gt_is_de, pred_is_de, zero_division=0)
    f1 = f1_score(gt_is_de, pred_is_de, zero_division=0)

    # Direction accuracy (on true positives)
    direction_acc = np.nan
    if pred_lfc is not None and gt_lfc is not None:
        tp_mask = pred_is_de & gt_is_de
        if tp_mask.sum() > 0:
            same_direction = np.sign(pred_lfc[tp_mask]) == np.sign(gt_lfc[tp_mask])
            direction_acc = same_direction.mean()

    return {
        "de_precision": precision,
        "de_recall": recall,
        "de_f1": f1,
        "de_direction": direction_acc,
        "de_n_pred": pred_is_de.sum(),
        "de_n_true": gt_is_de.sum(),
        "de_n_tp": (pred_is_de & gt_is_de).sum(),
    }


def get_corrected_expression_scgen(scenario: int) -> np.ndarray:
    """Load corrected expression from scGen model.

    scGen outputs linear count-space expression. Convert to CPM for DESeq2.
    """
    model_dir = RESULTS_DIR / f"scenario{scenario}" / "scgen" / "model"
    corrected_path = model_dir / "corrected.npy"

    if not corrected_path.exists():
        raise FileNotFoundError(f"Corrected expression not found: {corrected_path}")

    corrected = np.load(corrected_path)

    # scGen outputs linear count-space values
    lib_sizes = corrected.sum(axis=1, keepdims=True)
    lib_sizes = np.where(lib_sizes == 0, 1, lib_sizes)
    corrected_cpm = corrected / lib_sizes * 1e4
    corrected_cpm = np.clip(corrected_cpm, 0, None)

    return corrected_cpm


def load_existing_metrics(scenario: int, method: str) -> dict:
    """Load existing metrics (batch_correction, bio_conservation) from JSON."""
    metrics_path = RESULTS_DIR / f"scenario{scenario}" / method / "metrics" / "metrics.json"
    if not metrics_path.exists():
        logger.warning(f"    Metrics not found: {metrics_path}")
        return {}

    with open(metrics_path) as f:
        data = json.load(f)

    metrics = data.get("metrics", {})
    return {
        "batch_correction": metrics.get("batch_correction"),
        "bio_conservation": metrics.get("bio_conservation"),
        "training_time": metrics.get("training_time"),
    }


def load_native_de_metrics(scenario: int, method: str) -> dict:
    """Load native DE metrics from existing results."""
    metrics_path = RESULTS_DIR / f"scenario{scenario}" / method / "metrics" / "metrics.json"
    if not metrics_path.exists():
        return {}

    with open(metrics_path) as f:
        data = json.load(f)

    metrics = data.get("metrics", {})
    return {
        "de_precision": metrics.get("de_precision"),
        "de_recall": metrics.get("de_recall"),
        "de_f1": metrics.get("de_f1"),
        "de_direction": metrics.get("de_direction"),
    }


def main():
    parser = argparse.ArgumentParser(description="Compute DESeq2-based DE for comparison")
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
        help="Comma-separated methods (default: scvi,scanvi,scdisinfact)",
    )
    args = parser.parse_args()

    scenarios = SCENARIOS
    if args.scenarios:
        scenarios = [int(s.strip()) for s in args.scenarios.split(",")]

    methods = METHODS
    if args.methods:
        methods = [m.strip().lower() for m in args.methods.split(",")]

    logger.info("=" * 60)
    logger.info("Computing DESeq2-based DE for Native vs DESeq2 Comparison")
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

        # Get ground truth
        gt_is_de = adata.var["is_de_gene"].values.astype(bool)
        gt_lfc = adata.var["de_log2fc"].values.astype(float)
        logger.info(f"  Ground truth: {gt_is_de.sum()} DE genes")

        for method in methods:
            logger.info(f"\n  Processing {method}...")

            # Load existing metrics
            existing_metrics = load_existing_metrics(scenario, method)
            if not existing_metrics:
                logger.warning(f"    Skipping {method} - no existing metrics")
                continue

            # --- Native DE ---
            native_de_metrics = load_native_de_metrics(scenario, method)
            if native_de_metrics.get("de_f1") is not None:
                native_record = {
                    "scenario": scenario,
                    "method": method,
                    "de_method": "Native",
                    **native_de_metrics,
                    **existing_metrics,
                }
                records.append(native_record)
                logger.info(f"    Native DE F1: {native_de_metrics.get('de_f1', 'N/A'):.3f}")

            # --- DESeq2-based DE ---
            try:
                # Get corrected expression
                if method in ["scvi", "scanvi"]:
                    # Prepare raw counts for scvi/scanvi
                    adata_raw = adata.copy()
                    if "counts" in adata.layers:
                        adata_raw.X = adata.layers["counts"]

                    corrected = get_corrected_expression_scvi(scenario, method, adata_raw)
                elif method == "scdisinfact":
                    corrected = get_corrected_expression_scdisinfact(scenario)
                elif method == "scgen":
                    corrected = get_corrected_expression_scgen(scenario)
                else:
                    logger.warning(f"    Unknown method: {method}")
                    continue

                logger.info(f"    Corrected expression shape: {corrected.shape}")
                logger.info(f"    Corrected expression range: [{corrected.min():.2f}, {corrected.max():.2f}]")

                # Run DESeq2
                de_df = run_pseudobulk_deseq2(corrected, adata)

                # Compute metrics
                pred_is_de = de_df["is_de"].values
                pred_lfc = de_df["lfc"].values
                deseq2_metrics = compute_de_metrics(pred_is_de, gt_is_de, pred_lfc, gt_lfc)

                deseq2_record = {
                    "scenario": scenario,
                    "method": method,
                    "de_method": "DESeq2",
                    **deseq2_metrics,
                    **existing_metrics,
                }
                records.append(deseq2_record)

                logger.info(f"    DESeq2 DE F1: {deseq2_metrics['de_f1']:.3f}")
                logger.info(f"      Precision: {deseq2_metrics['de_precision']:.3f}")
                logger.info(f"      Recall: {deseq2_metrics['de_recall']:.3f}")
                logger.info(f"      N predicted: {deseq2_metrics['de_n_pred']}")

            except Exception as e:
                logger.error(f"    DESeq2 DE failed: {e}")
                import traceback
                traceback.print_exc()
                continue

        # --- scDistill (DESeq2 only) ---
        logger.info(f"\n  Processing scdistill...")
        scdistill_metrics = load_existing_metrics(scenario, "scdistill")
        scdistill_de_metrics = load_native_de_metrics(scenario, "scdistill")
        if scdistill_de_metrics.get("de_f1") is not None:
            scdistill_record = {
                "scenario": scenario,
                "method": "scdistill",
                "de_method": "DESeq2",  # scDistill uses DESeq2-based pseudobulk DE
                **scdistill_de_metrics,
                **scdistill_metrics,
            }
            records.append(scdistill_record)
            logger.info(f"    scDistill DE F1: {scdistill_de_metrics.get('de_f1', 'N/A'):.3f}")

        # --- Raw (no correction, DESeq2 on original counts) ---
        logger.info(f"\n  Processing raw (no correction)...")
        raw_metrics = load_existing_metrics(scenario, "raw")
        try:
            # Use original counts (from layers if available, otherwise X)
            if "counts" in adata.layers:
                raw_X = adata.layers["counts"]
            else:
                raw_X = adata.X

            # Convert to dense array if sparse
            if hasattr(raw_X, "toarray"):
                raw_X = raw_X.toarray()

            logger.info(f"    Raw counts range: [{raw_X.min():.2f}, {raw_X.max():.2f}]")

            # Run DESeq2 on raw counts
            de_df = run_pseudobulk_deseq2(raw_X, adata)

            # Compute metrics
            pred_is_de = de_df["is_de"].values
            pred_lfc = de_df["lfc"].values
            raw_de_metrics = compute_de_metrics(pred_is_de, gt_is_de, pred_lfc, gt_lfc)

            raw_record = {
                "scenario": scenario,
                "method": "raw",
                "de_method": "DESeq2",
                **raw_de_metrics,
                **raw_metrics,
            }
            records.append(raw_record)

            logger.info(f"    Raw DE F1: {raw_de_metrics['de_f1']:.3f}")
            logger.info(f"      Precision: {raw_de_metrics['de_precision']:.3f}")
            logger.info(f"      Recall: {raw_de_metrics['de_recall']:.3f}")
            logger.info(f"      N predicted: {raw_de_metrics['de_n_pred']}")

        except Exception as e:
            logger.error(f"    Raw DE failed: {e}")
            import traceback
            traceback.print_exc()

    # Create output DataFrame
    if not records:
        logger.error("No results to save!")
        return

    df = pd.DataFrame(records)

    # Reorder columns
    col_order = [
        "scenario", "method", "de_method",
        "de_f1", "de_precision", "de_recall", "de_direction",
        "de_n_pred", "de_n_true", "de_n_tp",
        "batch_correction", "bio_conservation", "training_time",
    ]
    col_order = [c for c in col_order if c in df.columns]
    other_cols = [c for c in df.columns if c not in col_order]
    df = df[col_order + other_cols]

    # Save to CSV
    output_path = FIGURES_DATA_DIR / "de_comparison.csv"
    df.to_csv(output_path, index=False)
    logger.info(f"\n{'='*60}")
    logger.info(f"Saved results to {output_path}")
    logger.info(f"Total records: {len(df)}")

    # Print summary
    logger.info(f"\n{'='*60}")
    logger.info("Summary by method and DE method:")
    summary = df.groupby(["method", "de_method"])["de_f1"].agg(["mean", "std", "count"])
    logger.info(f"\n{summary}")


if __name__ == "__main__":
    main()
