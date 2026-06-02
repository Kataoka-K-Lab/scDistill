#!/usr/bin/env python
"""Per-celltype Null DEG FP rate for 5 methods.

Computes false positive rates by comparing Healthy (Wilk) vs Healthy (Stephenson)
- a null comparison where no true DE should exist.

Methods:
  - Raw: Wilcoxon rank-sum on pseudobulk CPM
  - scDistill: pseudobulk DESeq2 on corrected expression
  - scVI: model.differential_expression(mode='change')
  - scANVI: model.differential_expression(mode='change')
  - scDisInFact: LFC from corrected expression + |LFC| threshold

Usage:
    PYTHONPATH=. uv run python benchmarks/3_RealData/src/compute_null_deg_5methods.py
"""

import os
import sys

os.environ["PYTHONUNBUFFERED"] = "1"
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
from scipy.stats import ranksums
from statsmodels.stats.multitest import multipletests

# Paths
DATA_PATH = Path("benchmarks/3_RealData/data/covid/combined_qc.h5ad")
RESULTS_DIR = Path("benchmarks/3_RealData/results/covid")
OUTPUT_DIR = RESULTS_DIR / "null_deg_5methods"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# DE thresholds
LFC_THRESHOLD = 0.5
FDR_THRESHOLD = 0.05

# Cell types with sufficient samples in both studies
TARGET_CELLTYPES = ["B", "CD4_T", "CD8_T"]

MIN_CELLS_PER_SAMPLE = 5


def compute_raw_pseudobulk_fp(adata, celltype, sample_key="sample"):
    """Compute pseudobulk FP on raw data (Wilcoxon rank-sum)."""
    healthy = adata[adata.obs["condition"] == "healthy"]
    ct_data = healthy[healthy.obs["celltype_major"] == celltype].copy()

    X = ct_data.X
    if hasattr(X, "toarray"):
        X = X.toarray()
    X = np.asarray(X, dtype=np.float64)

    sample_labels = ct_data.obs[sample_key].values
    study_labels = ct_data.obs["study"].values
    gene_names = np.array(ct_data.var_names)

    unique_samples = np.unique(sample_labels)
    samples_g1, samples_g2 = [], []

    for s in unique_samples:
        s_mask = sample_labels == s
        s_study = study_labels[s_mask][0]
        if s_mask.sum() < MIN_CELLS_PER_SAMPLE:
            continue
        if s_study == "wilk":
            samples_g1.append(s)
        else:
            samples_g2.append(s)

    if len(samples_g1) < 2 or len(samples_g2) < 2:
        return None

    def make_pseudobulk(samples):
        pb = []
        for s in samples:
            mask = sample_labels == s
            counts = X[mask]
            total = counts.sum(axis=1, keepdims=True)
            total = np.where(total == 0, 1, total)
            cpm = counts / total * 1e6
            log_cpm = np.log2(cpm + 1)
            pb.append(log_cpm.mean(axis=0))
        return np.array(pb)

    pb_g1 = make_pseudobulk(samples_g1)
    pb_g2 = make_pseudobulk(samples_g2)

    eps = 1.0
    lfc = np.log2((pb_g1.mean(axis=0) + eps) / (pb_g2.mean(axis=0) + eps))

    n_genes = X.shape[1]
    pvals = np.ones(n_genes)
    for g in range(n_genes):
        try:
            _, pvals[g] = ranksums(pb_g1[:, g], pb_g2[:, g])
        except Exception:
            pass

    pvals = np.nan_to_num(pvals, nan=1.0)
    _, fdr, _, _ = multipletests(pvals, method="fdr_bh")

    n_fp = ((fdr < FDR_THRESHOLD) & (np.abs(lfc) >= LFC_THRESHOLD)).sum()
    return {"n_genes": n_genes, "n_fp": int(n_fp), "pct_fp": 100 * n_fp / n_genes}


def compute_scdistill_fp(adata, celltype):
    """Compute FP for scDistill using pseudobulk DESeq2."""
    from scdistill import Distiller
    from scdistill.de import PseudobulkConfig

    model_dir = RESULTS_DIR / "scdistill_pearson" / "model"
    if not model_dir.exists():
        return None

    model = Distiller.load(str(model_dir), adata=adata)

    ct_healthy_mask = (
        (adata.obs["condition"] == "healthy")
        & (adata.obs["celltype_major"] == celltype)
    )
    ct_idx = np.where(ct_healthy_mask)[0]

    de_df = model.differential_expression(
        groupby="study",
        group1="wilk",
        group2="stephenson",
        sample_key="sample",
        how=PseudobulkConfig(method="deseq2"),
        idx=ct_idx,
    )

    n_fp = ((de_df["fdr"] < FDR_THRESHOLD) & (de_df["lfc"].abs() >= LFC_THRESHOLD)).sum()
    n_genes = len(de_df)
    return {"n_genes": n_genes, "n_fp": int(n_fp), "pct_fp": 100 * n_fp / n_genes}


def compute_scvi_native_fp(adata, celltype, method_name="scvi"):
    """Compute FP for scVI or scANVI using model.differential_expression(mode='change').

    For null comparison: groupby='study', wilk vs stephenson (healthy only).

    For scANVI, setup_anndata must be called on the FULL adata (to match
    training-time label categories), then the model is loaded, and DE is run
    on the celltype subset.
    """
    import scvi as scvi_lib

    model_dir = RESULTS_DIR / method_name / "model"
    if not model_dir.exists():
        print(f"    Model not found: {model_dir}")
        return None

    # Subset to healthy cells of this celltype
    ct_healthy_mask = (
        (adata.obs["condition"] == "healthy")
        & (adata.obs["celltype_major"] == celltype)
    )
    adata_ct = adata[ct_healthy_mask].copy()

    n_wilk = (adata_ct.obs["study"] == "wilk").sum()
    n_steph = (adata_ct.obs["study"] == "stephenson").sum()
    if n_wilk < 10 or n_steph < 10:
        print(f"    Insufficient cells: wilk={n_wilk}, steph={n_steph}")
        return None

    # Setup and load model
    # NOTE: setup_anndata on FULL adata to match training-time categories,
    # then load model with full adata, and run DE on subset.
    if method_name == "scanvi":
        scvi_lib.model.SCANVI.setup_anndata(
            adata,
            batch_key="study",
            labels_key="celltype_major",
            unlabeled_category="Unknown",
        )
        model = scvi_lib.model.SCANVI.load(
            str(model_dir / "scanvi_model"), adata=adata
        )
    else:
        scvi_lib.model.SCVI.setup_anndata(adata, batch_key="study")
        model = scvi_lib.model.SCVI.load(
            str(model_dir / "scvi_model"), adata=adata
        )

    # Run differential_expression on celltype subset: wilk vs stephenson (null)
    de_df = model.differential_expression(
        adata_ct,
        groupby="study",
        group1="wilk",
        group2="stephenson",
        mode="change",
        fdr_target=FDR_THRESHOLD,
        silent=True,
    )

    # Count FP using is_de + LFC threshold
    is_de_col = f"is_de_fdr_{FDR_THRESHOLD}"
    if is_de_col not in de_df.columns:
        is_de_cols = [c for c in de_df.columns if "is_de" in c]
        is_de_col = is_de_cols[0] if is_de_cols else None

    if is_de_col is None:
        print(f"    No is_de column found")
        return None

    is_de = de_df[is_de_col].values
    lfc = de_df["lfc_mean"].values if "lfc_mean" in de_df.columns else np.zeros(len(de_df))

    n_fp = (is_de & (np.abs(lfc) >= LFC_THRESHOLD)).sum()
    n_genes = len(de_df)
    return {"n_genes": n_genes, "n_fp": int(n_fp), "pct_fp": 100 * n_fp / n_genes}


def compute_scdisinfact_fp(adata, celltype):
    """Compute FP for scDisInFact using gene_score + LFC threshold.

    DE detection combines two criteria (scDisInFact's native mechanism):
    - gene_score > 95th percentile (condition-associated genes, model property)
    - |LFC| >= threshold (actual expression difference from corrected expression)
    """
    from benchmarks.utils.methods.scdisinfact import scDisInFactWrapper

    model_dir = RESULTS_DIR / "scdisinfact" / "model"
    if not model_dir.exists():
        print(f"    Model not found: {model_dir}")
        return None

    wrapper = scDisInFactWrapper.load(model_dir, adata=adata)

    # Get gene scores (model property)
    gene_scores = wrapper.get_gene_scores()
    if gene_scores is None:
        print(f"    gene_scores.npy not found")
        return None

    # Get corrected expression for LFC computation
    corrected_path = wrapper.temp_dir / "corrected.npy"
    if not corrected_path.exists():
        print(f"    corrected.npy not found")
        return None

    corrected = np.load(corrected_path)

    # Subset to healthy cells of this celltype
    ct_healthy_mask = (
        (adata.obs["condition"] == "healthy")
        & (adata.obs["celltype_major"] == celltype)
    )
    ct_idx = np.where(ct_healthy_mask)[0]
    corrected_ct = corrected[ct_idx]

    study_labels = adata.obs.iloc[ct_idx]["study"].values
    wilk_mask = study_labels == "wilk"
    steph_mask = study_labels == "stephenson"

    if wilk_mask.sum() < 10 or steph_mask.sum() < 10:
        return None

    if corrected_ct.max() > 50:
        corrected_ct = np.log1p(corrected_ct)

    mean_wilk = corrected_ct[wilk_mask].mean(axis=0)
    mean_steph = corrected_ct[steph_mask].mean(axis=0)
    eps = 1.0
    lfc = np.log2((mean_wilk + eps) / (mean_steph + eps))

    # DE detection: gene_score > 95th pct AND |LFC| >= threshold
    score_threshold = np.percentile(gene_scores, 95)
    is_de = (gene_scores > score_threshold) & (np.abs(lfc) >= LFC_THRESHOLD)

    n_fp = int(is_de.sum())
    n_genes = len(lfc)
    return {"n_genes": n_genes, "n_fp": n_fp, "pct_fp": 100 * n_fp / n_genes}


def main():
    print("=" * 60)
    print("Null DEG FP Rate: 5 Methods")
    print("Healthy (Wilk) vs Healthy (Stephenson)")
    print(f"Thresholds: |LFC| >= {LFC_THRESHOLD}, FDR < {FDR_THRESHOLD}")
    print("=" * 60)

    print("\nLoading data...")
    adata = sc.read_h5ad(DATA_PATH)
    print(f"  Data: {adata.n_obs} cells, {adata.n_vars} genes")

    # Method name -> (function, extra args)
    methods = {
        "Raw": (compute_raw_pseudobulk_fp, {}),
        "scDistill": (compute_scdistill_fp, {}),
        "scVI": (lambda ad, ct: compute_scvi_native_fp(ad, ct, "scvi"), {}),
        "scANVI": (lambda ad, ct: compute_scvi_native_fp(ad, ct, "scanvi"), {}),
        "scDisInFact": (compute_scdisinfact_fp, {}),
    }

    results = []

    for ct in TARGET_CELLTYPES:
        print(f"\n{'=' * 50}")
        print(f"Cell type: {ct}")
        print(f"{'=' * 50}")

        ct_healthy = (
            (adata.obs["condition"] == "healthy")
            & (adata.obs["celltype_major"] == ct)
        )
        n_wilk = ((ct_healthy) & (adata.obs["study"] == "wilk")).sum()
        n_steph = ((ct_healthy) & (adata.obs["study"] == "stephenson")).sum()
        print(f"  Cells: wilk={n_wilk}, stephenson={n_steph}")

        for method_name, (func, _) in methods.items():
            print(f"  [{method_name}] Computing...")
            try:
                result = func(adata, ct)
                if result is not None:
                    print(
                        f"  [{method_name}] FP: {result['n_fp']}/{result['n_genes']} "
                        f"({result['pct_fp']:.1f}%)"
                    )
                    results.append(
                        {
                            "method": method_name,
                            "celltype": ct,
                            "n_wilk": int(n_wilk),
                            "n_steph": int(n_steph),
                            **result,
                        }
                    )
                else:
                    print(f"  [{method_name}] Skipped (insufficient data)")
            except Exception as e:
                print(f"  [{method_name}] Failed: {e}")

    # Save results
    df = pd.DataFrame(results)
    if len(df) > 0:
        output_path = OUTPUT_DIR / "null_deg_by_celltype.csv"
        df.to_csv(output_path, index=False)
        print(f"\n{'=' * 60}")
        print("SUMMARY")
        print(f"{'=' * 60}")
        pivot = df.pivot_table(index="celltype", columns="method", values="pct_fp")
        pivot = pivot.reindex(
            columns=["Raw", "scDistill", "scVI", "scANVI", "scDisInFact"]
        )
        print(pivot.round(1).to_string())

        # Average
        avg = df.groupby("method")["pct_fp"].mean().reset_index()
        avg.columns = ["method", "pct_fp"]
        avg["celltype"] = "Average"
        df_with_avg = pd.concat([df, avg], ignore_index=True)
        df_with_avg.to_csv(OUTPUT_DIR / "null_deg_with_average.csv", index=False)

        print(f"\nSaved: {output_path}")
        print(f"Saved: {OUTPUT_DIR / 'null_deg_with_average.csv'}")
    else:
        print("No results.")


if __name__ == "__main__":
    main()
