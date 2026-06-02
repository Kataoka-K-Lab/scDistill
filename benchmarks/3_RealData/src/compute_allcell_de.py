#!/usr/bin/env python
"""Run native DE (COVID vs Healthy) on ALL cells combined for each method.

Output: one CSV per method with gene, lfc, fdr/pval, is_de columns.
These are used for downstream GSEA analysis.

Usage:
    PYTHONPATH=. uv run python benchmarks/3_RealData/src/compute_allcell_de.py
"""

import os, sys
os.environ["PYTHONUNBUFFERED"] = "1"
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

from pathlib import Path
import numpy as np
import pandas as pd
import scanpy as sc

DATA_PATH = Path("benchmarks/3_RealData/data/covid/combined_qc.h5ad")
RESULTS_DIR = Path("benchmarks/3_RealData/results/covid")
OUTPUT_DIR = RESULTS_DIR / "de_allcell"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FDR_THRESHOLD = 0.05
LFC_THRESHOLD = 0.5


def run_raw_de(adata):
    """Raw: pseudobulk DESeq2 on raw counts, all cells."""
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds import DeseqStats

    X = adata.X
    if hasattr(X, "toarray"):
        X = X.toarray()
    X = np.asarray(X, dtype=np.float64)

    # CPM normalize then log2
    total = X.sum(axis=1, keepdims=True)
    total = np.where(total == 0, 1, total)
    cpm = X / total * 1e6
    X_log = np.log2(cpm + 1)

    sample_labels = adata.obs["sample"].values
    condition_labels = adata.obs["condition"].astype(str).values
    gene_names = adata.var_names.values

    unique_samples = np.unique(sample_labels)
    samples_covid, samples_healthy = [], []
    for s in unique_samples:
        mask = sample_labels == s
        if mask.sum() < 5:
            continue
        cond = condition_labels[mask][0]
        if cond == "covid":
            samples_covid.append(s)
        else:
            samples_healthy.append(s)

    def make_pseudobulk(samples, cond):
        pb = []
        for s in samples:
            mask = (sample_labels == s) & (condition_labels == cond)
            counts = np.power(2, X_log[mask]) - 1
            pb.append(counts.mean(axis=0))
        return np.array(pb)

    pb_covid = make_pseudobulk(samples_covid, "covid")
    pb_healthy = make_pseudobulk(samples_healthy, "healthy")

    counts = np.vstack([pb_covid, pb_healthy])
    counts = np.round(counts).astype(int)
    counts = np.maximum(counts, 0)

    sample_ids = [f"covid_{s}" for s in samples_covid] + [f"healthy_{s}" for s in samples_healthy]
    conditions = ["covid"] * len(samples_covid) + ["healthy"] * len(samples_healthy)

    counts_df = pd.DataFrame(counts, index=sample_ids, columns=gene_names)
    meta_df = pd.DataFrame({"condition": conditions}, index=sample_ids)

    dds = DeseqDataSet(counts=counts_df, metadata=meta_df, design="~condition", refit_cooks=True, quiet=True)
    dds.deseq2()
    stats = DeseqStats(dds, contrast=["condition", "covid", "healthy"], quiet=True)
    stats.summary()
    res = stats.results_df

    return pd.DataFrame({
        "gene": res.index,
        "lfc": res["log2FoldChange"].values,
        "pval": res["pvalue"].values,
        "fdr": np.nan_to_num(res["padj"].values, nan=1.0),
    })


def run_scdistill_de(adata):
    """scDistill: native pseudobulk DESeq2 via model.differential_expression()."""
    from scdistill import Distiller
    from scdistill.de import PseudobulkConfig

    model_dir = RESULTS_DIR / "scdistill_pearson" / "model"
    model = Distiller.load(str(model_dir), adata=adata)

    de_df = model.differential_expression(
        groupby="condition",
        group1="covid",
        group2="healthy",
        sample_key="sample",
        how=PseudobulkConfig(method="deseq2"),
    )
    return de_df[["gene", "lfc", "pval", "fdr"]].copy()


def run_scvi_de(adata, method_name="scvi"):
    """scVI/scANVI: native model.differential_expression(mode='change')."""
    import scvi as scvi_lib

    model_dir = RESULTS_DIR / method_name / "model"

    if method_name == "scanvi":
        scvi_lib.model.SCANVI.setup_anndata(
            adata, batch_key="study", labels_key="celltype_major",
            unlabeled_category="Unknown",
        )
        model = scvi_lib.model.SCANVI.load(str(model_dir / "scanvi_model"), adata=adata)
    else:
        scvi_lib.model.SCVI.setup_anndata(adata, batch_key="study")
        model = scvi_lib.model.SCVI.load(str(model_dir / "scvi_model"), adata=adata)

    de_df = model.differential_expression(
        adata,
        groupby="condition",
        group1="covid",
        group2="healthy",
        mode="change",
        fdr_target=FDR_THRESHOLD,
        silent=True,
    )

    lfc_col = "lfc_mean" if "lfc_mean" in de_df.columns else "lfc"
    fdr_col = "proba_not_de" if "proba_not_de" in de_df.columns else "fdr"

    result = pd.DataFrame({
        "gene": de_df.index if "gene" not in de_df.columns else de_df["gene"],
        "lfc": de_df[lfc_col].values,
        "fdr": de_df[fdr_col].values,
    })
    result["pval"] = result["fdr"]  # approximate
    return result


def run_scdisinfact_de(adata):
    """scDisInFact: LFC from corrected expression + gene_score."""
    from benchmarks.utils.methods.scdisinfact import scDisInFactWrapper

    model_dir = RESULTS_DIR / "scdisinfact" / "model"
    wrapper = scDisInFactWrapper.load(model_dir, adata=adata)

    gene_scores = wrapper.get_gene_scores()
    corrected = np.load(wrapper.temp_dir / "corrected.npy")

    condition = adata.obs["condition"].astype(str).values
    covid_mask = condition == "covid"
    healthy_mask = condition == "healthy"

    if corrected.max() > 50:
        corrected = np.log1p(corrected)

    mean_covid = corrected[covid_mask].mean(axis=0)
    mean_healthy = corrected[healthy_mask].mean(axis=0)
    eps = 1.0
    lfc = np.log2((mean_covid + eps) / (mean_healthy + eps))

    score_threshold = np.percentile(gene_scores, 95)
    is_de = (gene_scores > score_threshold) & (np.abs(lfc) >= LFC_THRESHOLD)

    # Use gene_score as pseudo-significance
    fdr = 1 / (gene_scores + 1)

    return pd.DataFrame({
        "gene": adata.var_names,
        "lfc": lfc,
        "pval": fdr,
        "fdr": fdr,
    })


def run_scgen_de(adata):
    """scGen: pseudobulk DESeq2 on corrected expression."""
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds import DeseqStats

    corrected_path = RESULTS_DIR / "scgen" / "model" / "corrected.npy"
    corrected = np.load(corrected_path)

    # Convert to log2(CPM+1)
    lib_sizes = corrected.sum(axis=1, keepdims=True)
    lib_sizes = np.where(lib_sizes == 0, 1, lib_sizes)
    cpm = corrected / lib_sizes * 1e6
    X_log = np.log2(cpm + 1)

    sample_labels = adata.obs["sample"].values
    condition_labels = adata.obs["condition"].astype(str).values
    gene_names = adata.var_names.values

    unique_samples = np.unique(sample_labels)
    samples_covid, samples_healthy = [], []
    for s in unique_samples:
        mask = sample_labels == s
        if mask.sum() < 5:
            continue
        cond = condition_labels[mask][0]
        if cond == "covid":
            samples_covid.append(s)
        else:
            samples_healthy.append(s)

    def make_pseudobulk(samples, cond):
        pb = []
        for s in samples:
            mask = (sample_labels == s) & (condition_labels == cond)
            counts = np.power(2, X_log[mask]) - 1
            pb.append(counts.mean(axis=0))
        return np.array(pb)

    pb_covid = make_pseudobulk(samples_covid, "covid")
    pb_healthy = make_pseudobulk(samples_healthy, "healthy")

    counts = np.vstack([pb_covid, pb_healthy])
    counts = np.round(counts).astype(int)
    counts = np.maximum(counts, 0)

    sample_ids = [f"covid_{s}" for s in samples_covid] + [f"healthy_{s}" for s in samples_healthy]
    conditions = ["covid"] * len(samples_covid) + ["healthy"] * len(samples_healthy)

    counts_df = pd.DataFrame(counts, index=sample_ids, columns=gene_names)
    meta_df = pd.DataFrame({"condition": conditions}, index=sample_ids)

    dds = DeseqDataSet(counts=counts_df, metadata=meta_df, design="~condition", refit_cooks=True, quiet=True)
    dds.deseq2()
    stats = DeseqStats(dds, contrast=["condition", "covid", "healthy"], quiet=True)
    stats.summary()
    res = stats.results_df

    return pd.DataFrame({
        "gene": res.index,
        "lfc": res["log2FoldChange"].values,
        "pval": res["pvalue"].values,
        "fdr": np.nan_to_num(res["padj"].values, nan=1.0),
    })


def main():
    print("=" * 60)
    print("All-cell DE: COVID vs Healthy (native methods)")
    print("=" * 60)

    adata = sc.read_h5ad(DATA_PATH)
    print(f"Data: {adata.n_obs} cells, {adata.n_vars} genes")

    tasks = {
        "Raw": run_raw_de,
        "scDistill": run_scdistill_de,
        "scVI": lambda ad: run_scvi_de(ad, "scvi"),
        "scANVI": lambda ad: run_scvi_de(ad, "scanvi"),
        "scDisInFact": run_scdisinfact_de,
        "scGen": run_scgen_de,
    }

    for label, func in tasks.items():
        print(f"\n{'='*40}")
        print(f"Method: {label}")
        print(f"{'='*40}")
        try:
            de = func(adata)
            de["method"] = label
            out_path = OUTPUT_DIR / f"de_{label.lower().replace(' ', '_')}.csv"
            de.to_csv(out_path, index=False)
            n_sig = ((de["fdr"] < FDR_THRESHOLD) & (de["lfc"].abs() >= LFC_THRESHOLD)).sum()
            print(f"  Genes: {len(de)}, Significant: {n_sig}")
            print(f"  Saved: {out_path}")
        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback; traceback.print_exc()

    print("\nDone!")


if __name__ == "__main__":
    main()
