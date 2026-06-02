#!/usr/bin/env python
"""Train scGen on COVID real data and compute per-celltype DE.

Uses scgen 1.x API (VAEArith) via subprocess in scgen-env.

Usage:
    PYTHONPATH=. uv run python benchmarks/3_RealData/train_scgen.py
"""

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc

os.environ["PYTHONUNBUFFERED"] = "1"
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

SCGEN_PYTHON = "/home/yuyasato/micromamba/envs/scgen-env/bin/python"
DATA_PATH = Path("benchmarks/3_RealData/data/covid/combined_qc.h5ad")
RESULTS_DIR = Path("benchmarks/3_RealData/results/covid")
OUTPUT_DIR = RESULTS_DIR / "scgen"

CELLTYPES = ["Monocyte", "CD8_T", "CD4_T", "B", "NK"]
FDR_THRESHOLD = 0.05
LFC_THRESHOLD = 0.5


def train_and_correct(adata, tmpdir, batch_key="study", labels_key="celltype_major",
                      n_epochs=100, n_latent=100):
    """Train scGen and get corrected expression."""
    tmpdir = Path(tmpdir)

    adata_clean = adata.copy()
    adata_clean.uns = {}
    input_path = tmpdir / "input.h5ad"
    adata_clean.write_h5ad(input_path)

    corrected_path = tmpdir / "corrected.npy"
    embedding_path = tmpdir / "embedding.npy"
    model_path = tmpdir / "scgen_model"

    script_path = tmpdir / "run_scgen.py"
    script_path.write_text(f'''
import anndata as ad
import numpy as np
import scgen
import os
import time

print("Loading data...")
adata = ad.read_h5ad("{input_path}")

X = adata.X
if hasattr(X, "toarray"):
    X = X.toarray()
adata.X = X.astype(np.float32)
print(f"Data: {{adata.shape}}")

model_path = "{model_path}"
os.makedirs(model_path, exist_ok=True)

network = scgen.VAEArith(
    x_dimension=adata.n_vars,
    z_dimension={n_latent},
    model_path=model_path
)

print("Training scGen...")
t0 = time.time()
network.train(adata, n_epochs={n_epochs}, batch_size=32, verbose=1)
train_time = time.time() - t0
print(f"Training time: {{train_time:.1f}}s")

print("Batch removal...")
corrected_adata = scgen.batch_removal(
    network,
    adata,
    batch_key="{batch_key}",
    cell_label_key="{labels_key}"
)

corrected_X = corrected_adata.X
if hasattr(corrected_X, "toarray"):
    corrected_X = corrected_X.toarray()
corrected_X = np.clip(corrected_X, 0, None)
np.save("{corrected_path}", corrected_X)

latent = network.to_latent(corrected_X)
np.save("{embedding_path}", latent)

np.save("{tmpdir / 'train_time.npy'}", np.array([train_time]))

print(f"Corrected: {{corrected_X.shape}}, range=[{{corrected_X.min():.2f}}, {{corrected_X.max():.2f}}]")
print("DONE")
''')

    env = {"PYTHONNOUSERSITE": "1", "CUDA_VISIBLE_DEVICES": "", "PATH": os.environ.get("PATH", "")}

    result = subprocess.run(
        [SCGEN_PYTHON, str(script_path)],
        capture_output=True,
        text=True,
        env=env,
    )

    print(result.stdout)
    if result.returncode != 0:
        print("STDERR:", result.stderr)
        raise RuntimeError("scGen training failed")

    corrected = np.load(corrected_path)
    embedding = np.load(embedding_path)
    train_time = float(np.load(tmpdir / "train_time.npy")[0])

    return corrected, embedding, train_time


def run_pseudobulk_deseq2_celltype(X_log, adata, celltype, gene_names):
    """Run pseudobulk DESeq2 for one celltype: COVID vs Healthy."""
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds import DeseqStats

    mask = adata.obs["celltype_major"] == celltype
    X_ct = X_log[mask.values]
    obs_ct = adata.obs[mask].copy()

    sample_labels = obs_ct["sample"].values
    condition_labels = obs_ct["condition"].astype(str).values

    unique_samples = np.unique(sample_labels)
    samples_covid, samples_healthy = [], []
    for s in unique_samples:
        s_mask = sample_labels == s
        if s_mask.sum() < 5:
            continue
        cond = condition_labels[s_mask][0]
        if cond == "covid":
            samples_covid.append(s)
        else:
            samples_healthy.append(s)

    if len(samples_covid) < 2 or len(samples_healthy) < 2:
        print(f"    [{celltype}] Insufficient samples: covid={len(samples_covid)}, healthy={len(samples_healthy)}")
        return None

    def make_pseudobulk(samples, cond):
        pb = []
        for s in samples:
            s_mask = (sample_labels == s) & (condition_labels == cond)
            counts = np.power(2, X_ct[s_mask]) - 1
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

    try:
        dds = DeseqDataSet(counts=counts_df, metadata=meta_df,
                           design="~condition", refit_cooks=True, quiet=True)
        dds.deseq2()

        stats = DeseqStats(dds, contrast=["condition", "covid", "healthy"], quiet=True)
        stats.summary()
        res = stats.results_df

        lfc = res["log2FoldChange"].fillna(0).values
        fdr = np.nan_to_num(res["padj"].values, nan=1.0)
        is_de = (fdr < FDR_THRESHOLD) & (np.abs(lfc) >= LFC_THRESHOLD)

        return pd.DataFrame({
            "gene": gene_names,
            "lfc": lfc,
            "fdr": fdr,
            "is_de": is_de,
        })
    except Exception as e:
        print(f"    [{celltype}] DESeq2 error: {e}")
        return None


def main():
    print("=" * 60)
    print("scGen Training on COVID Real Data")
    print("=" * 60)

    print("\nLoading data...")
    adata = sc.read_h5ad(DATA_PATH)
    print(f"  Data: {adata.n_obs} cells, {adata.n_vars} genes")

    model_dir = OUTPUT_DIR / "model"
    model_dir.mkdir(parents=True, exist_ok=True)

    # Train and correct
    print("\nTraining scGen...")
    with tempfile.TemporaryDirectory(prefix="scgen_covid_") as tmpdir:
        corrected, embedding, train_time = train_and_correct(
            adata, tmpdir, batch_key="study", labels_key="celltype_major",
            n_epochs=100, n_latent=100
        )

    print(f"Training time: {train_time:.1f}s")

    # Save model outputs
    np.save(model_dir / "corrected.npy", corrected)
    np.save(model_dir / "embedding.npy", embedding)
    json.dump({
        "n_latent": 100, "n_epochs": 100,
        "batch_key": "study", "labels_key": "celltype_major",
        "training_time": train_time,
    }, open(model_dir / "metadata.json", "w"))
    print(f"Saved to {model_dir}")

    # Convert to log2(CPM+1) for DE analysis
    print("\nComputing per-celltype DE (COVID vs Healthy)...")
    lib_sizes = corrected.sum(axis=1, keepdims=True)
    lib_sizes = np.where(lib_sizes == 0, 1, lib_sizes)
    cpm = corrected / lib_sizes * 1e6
    X_log = np.log2(cpm + 1)

    gene_names = adata.var_names.values

    de_dir = OUTPUT_DIR / "de_per_celltype"
    de_dir.mkdir(parents=True, exist_ok=True)

    for celltype in CELLTYPES:
        print(f"\n  {celltype}...")
        de_df = run_pseudobulk_deseq2_celltype(X_log, adata, celltype, gene_names)

        if de_df is not None:
            de_df.to_csv(de_dir / f"de_{celltype}.csv", index=False)
            n_sig = de_df["is_de"].sum()
            print(f"    Saved: {len(de_df)} genes, {n_sig} significant")
        else:
            print(f"    SKIPPED")

    # Also compute all-cell DE
    print("\nComputing all-cell DE...")
    all_cell_de = run_pseudobulk_deseq2_allcell(X_log, adata, gene_names)
    if all_cell_de is not None:
        allcell_dir = RESULTS_DIR / "de_allcell"
        allcell_dir.mkdir(parents=True, exist_ok=True)
        all_cell_de.to_csv(allcell_dir / "de_scgen.csv", index=False)
        n_sig = all_cell_de["is_de"].sum() if "is_de" in all_cell_de.columns else "N/A"
        print(f"  Saved all-cell DE: {len(all_cell_de)} genes, {n_sig} significant")

    print(f"\n{'='*60}")
    print("Done!")


def run_pseudobulk_deseq2_allcell(X_log, adata, gene_names):
    """Run pseudobulk DESeq2 on all cells combined: COVID vs Healthy."""
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds import DeseqStats

    sample_labels = adata.obs["sample"].values
    condition_labels = adata.obs["condition"].astype(str).values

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

    if len(samples_covid) < 2 or len(samples_healthy) < 2:
        return None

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

    try:
        dds = DeseqDataSet(counts=counts_df, metadata=meta_df,
                           design="~condition", refit_cooks=True, quiet=True)
        dds.deseq2()

        stats = DeseqStats(dds, contrast=["condition", "covid", "healthy"], quiet=True)
        stats.summary()
        res = stats.results_df

        lfc = res["log2FoldChange"].fillna(0).values
        fdr = np.nan_to_num(res["padj"].values, nan=1.0)

        return pd.DataFrame({
            "gene": gene_names,
            "lfc": lfc,
            "pval": res["pvalue"].values,
            "fdr": fdr,
            "method": "scGen",
        })
    except Exception as e:
        print(f"  All-cell DESeq2 error: {e}")
        return None


if __name__ == "__main__":
    main()
