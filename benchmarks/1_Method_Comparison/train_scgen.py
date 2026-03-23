#!/usr/bin/env python
"""Train scGen on simulation scenarios and compute all metrics.

Uses scgen 1.x API (VAEArith) via subprocess in scgen-env.
Computes: corrected expression, embedding, scIB metrics, pseudobulk DESeq2 DE.

Usage:
    PYTHONPATH=. uv run python benchmarks/1_Method_Comparison/train_scgen.py --scenarios 1,2,3,4,5,6
"""

import argparse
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
from sklearn.metrics import precision_score, recall_score, f1_score

os.environ["PYTHONUNBUFFERED"] = "1"
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

SCGEN_PYTHON = "/home/yuyasato/micromamba/envs/scgen-env/bin/python"
BASE_DIR = Path("benchmarks/1_Method_Comparison")
RESULTS_DIR = BASE_DIR / "results"
SIMULATION_DIR = Path("simulation/results")

FDR_THRESHOLD = 0.05
LFC_THRESHOLD = 0.2


def train_and_correct_scgen(adata, tmpdir, batch_key="batch", labels_key="celltype",
                            n_epochs=100, n_latent=100):
    """Train scGen and get corrected expression via subprocess."""
    tmpdir = Path(tmpdir)

    # Save data for scgen-env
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
corrected_X = np.clip(corrected_X, 0, None)  # Ensure non-negative
np.save("{corrected_path}", corrected_X)

latent = network.to_latent(corrected_X)
np.save("{embedding_path}", latent)

# Save training time
np.save("{tmpdir / 'train_time.npy'}", np.array([train_time]))

print(f"Corrected: {{corrected_X.shape}}, range=[{{corrected_X.min():.2f}}, {{corrected_X.max():.2f}}]")
print(f"Embedding: {{latent.shape}}")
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


def compute_scib_metrics(adata, embedding, batch_key="batch", label_key="celltype"):
    """Compute scIB batch correction and bio conservation metrics."""
    from scib_metrics.benchmark import Benchmarker

    adata_eval = adata.copy()
    adata_eval.obsm["X_emb"] = embedding

    # Compute neighbors on embedding
    sc.pp.neighbors(adata_eval, use_rep="X_emb")

    bm = Benchmarker(
        adata_eval,
        batch_key=batch_key,
        label_key=label_key,
        embedding_obsm_keys=["X_emb"],
    )
    bm.benchmark()
    df = bm.get_results(min_max_scale=False)

    # Extract metrics
    row = df.loc["X_emb"]
    metrics = {}
    for col in row.index:
        if col not in ["Embedding"]:
            metrics[col] = float(row[col]) if not pd.isna(row[col]) else None

    return metrics


def run_pseudobulk_deseq2(X, adata, condition_key="condition", sample_key="sample"):
    """Run DESeq2 on pseudobulk data."""
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds import DeseqStats

    conditions = adata.obs[condition_key].astype(str).unique()
    if len(conditions) != 2:
        raise ValueError(f"Expected 2 conditions, got {len(conditions)}")

    sorted_conds = sorted([str(c) for c in conditions], reverse=True)
    group1, group2 = sorted_conds[0], sorted_conds[1]

    condition_col = adata.obs[condition_key].astype(str)
    idx1 = (condition_col == group1).values
    idx2 = (condition_col == group2).values

    sample_labels = adata.obs[sample_key].values
    unique_samples = np.unique(sample_labels)

    min_cells = 5
    samples_g1, samples_g2 = [], []
    for sample in unique_samples:
        sample_mask = sample_labels == sample
        if np.sum(sample_mask & idx1) >= min_cells:
            samples_g1.append(sample)
        if np.sum(sample_mask & idx2) >= min_cells:
            samples_g2.append(sample)

    if len(samples_g1) < 2 or len(samples_g2) < 2:
        return pd.DataFrame({
            "gene": adata.var_names.values,
            "lfc": np.zeros(len(adata.var_names)),
            "fdr": np.ones(len(adata.var_names)),
            "is_de": np.zeros(len(adata.var_names), dtype=bool),
        })

    def compute_pseudobulk(samples, group_mask):
        pb = []
        for sample in samples:
            mask = (sample_labels == sample) & group_mask
            if mask.sum() > 0:
                pb.append(X[mask].sum(axis=0))
        return np.array(pb)

    pb_g1 = compute_pseudobulk(samples_g1, idx1)
    pb_g2 = compute_pseudobulk(samples_g2, idx2)

    counts = np.vstack([pb_g1, pb_g2])
    counts = np.round(counts).astype(int)
    counts = np.maximum(counts, 0)

    sample_ids = [f"g1_{s}" for s in samples_g1] + [f"g2_{s}" for s in samples_g2]
    conditions_list = ["group1"] * len(samples_g1) + ["group2"] * len(samples_g2)

    counts_df = pd.DataFrame(counts, index=sample_ids, columns=adata.var_names.values)
    metadata = pd.DataFrame({"condition": conditions_list}, index=sample_ids)
    metadata["condition"] = metadata["condition"].astype("category")

    try:
        dds = DeseqDataSet(counts=counts_df, metadata=metadata,
                           design_factors="condition", refit_cooks=True, quiet=True)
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
        print(f"    DESeq2 failed: {e}")
        return pd.DataFrame({
            "gene": adata.var_names.values,
            "lfc": np.zeros(len(adata.var_names)),
            "fdr": np.ones(len(adata.var_names)),
            "is_de": np.zeros(len(adata.var_names), dtype=bool),
        })


def compute_de_metrics(pred_is_de, gt_is_de, pred_lfc=None, gt_lfc=None):
    """Compute DE detection metrics."""
    prec = precision_score(gt_is_de, pred_is_de, zero_division=0)
    rec = recall_score(gt_is_de, pred_is_de, zero_division=0)
    f1 = f1_score(gt_is_de, pred_is_de, zero_division=0)

    direction_acc = np.nan
    if pred_lfc is not None and gt_lfc is not None:
        tp_mask = pred_is_de & gt_is_de
        if tp_mask.sum() > 0:
            same_dir = np.sign(pred_lfc[tp_mask]) == np.sign(gt_lfc[tp_mask])
            direction_acc = same_dir.mean()

    return {
        "de_precision": prec,
        "de_recall": rec,
        "de_f1": f1,
        "de_direction": direction_acc,
        "de_n_pred": int(pred_is_de.sum()),
        "de_n_true": int(gt_is_de.sum()),
        "de_n_tp": int((pred_is_de & gt_is_de).sum()),
    }


def process_scenario(scenario):
    """Process one scenario: train, correct, evaluate."""
    print(f"\n{'='*60}")
    print(f"Scenario {scenario}")
    print(f"{'='*60}")

    data_path = SIMULATION_DIR / f"scenario{scenario}" / "data.h5ad"
    if not data_path.exists():
        print(f"  Data not found: {data_path}")
        return

    adata = sc.read_h5ad(data_path)
    print(f"  Data: {adata.shape}")

    output_dir = RESULTS_DIR / f"scenario{scenario}" / "scgen"
    model_dir = output_dir / "model"
    metrics_dir = output_dir / "metrics"
    model_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    # Train and correct
    with tempfile.TemporaryDirectory(prefix="scgen_") as tmpdir:
        corrected, embedding, train_time = train_and_correct_scgen(
            adata, tmpdir, batch_key="batch", labels_key="celltype",
            n_epochs=100, n_latent=100
        )

    print(f"  Training time: {train_time:.1f}s")

    # Save corrected expression and embedding
    np.save(model_dir / "corrected.npy", corrected)
    np.save(model_dir / "embedding.npy", embedding)
    json.dump({
        "n_latent": 100, "n_epochs": 100,
        "batch_key": "batch", "labels_key": "celltype",
    }, open(model_dir / "metadata.json", "w"))

    # Compute scIB metrics on embedding
    print("  Computing scIB metrics...")
    try:
        scib = compute_scib_metrics(adata, embedding, batch_key="batch", label_key="celltype")
        print(f"    batch_correction: {scib.get('Batch correction', 'N/A')}")
        print(f"    bio_conservation: {scib.get('Bio conservation', 'N/A')}")
    except Exception as e:
        print(f"    scIB failed: {e}")
        scib = {}

    # Convert corrected expression to CPM for DESeq2
    lib_sizes = corrected.sum(axis=1, keepdims=True)
    lib_sizes = np.where(lib_sizes == 0, 1, lib_sizes)
    corrected_cpm = corrected / lib_sizes * 1e4
    corrected_cpm = np.clip(corrected_cpm, 0, None)

    # Run pseudobulk DESeq2
    print("  Computing pseudobulk DE...")
    de_df = run_pseudobulk_deseq2(corrected_cpm, adata)

    # Save DE results
    de_df.to_csv(output_dir / "de_results.csv", index=False)

    # Compute DE metrics against ground truth
    gt_is_de = adata.var["is_de_gene"].values.astype(bool)
    gt_lfc = adata.var["de_log2fc"].values.astype(float)
    pred_is_de = de_df["is_de"].values
    pred_lfc = de_df["lfc"].values

    de_metrics = compute_de_metrics(pred_is_de, gt_is_de, pred_lfc, gt_lfc)
    print(f"    DE F1: {de_metrics['de_f1']:.3f}")
    print(f"    Precision: {de_metrics['de_precision']:.3f}, Recall: {de_metrics['de_recall']:.3f}")

    # Compile all metrics
    all_metrics = {
        "method": "scgen",
        "training_time": train_time,
        **de_metrics,
    }

    # Map scIB metric names
    scib_map = {
        "Isolated labels": "isolated_labels",
        "NMI cluster/label": "kmeans_nmi",
        "ARI cluster/label": "kmeans_ari",
        "Silhouette label": "silhouette_label",
        "cLISI": "clisi",
        "Silhouette batch": "bras",
        "iLISI": "ilisi",
        "kBET": "kbet",
        "Graph connectivity": "graph_connectivity",
        "PCR comparison": "pcr_comparison",
        "Batch correction": "batch_correction",
        "Bio conservation": "bio_conservation",
    }
    for scib_name, metric_name in scib_map.items():
        if scib_name in scib:
            all_metrics[metric_name] = scib[scib_name]

    if "batch_correction" in all_metrics and "bio_conservation" in all_metrics:
        bc = all_metrics.get("batch_correction", 0) or 0
        bio = all_metrics.get("bio_conservation", 0) or 0
        all_metrics["total"] = 0.4 * bc + 0.6 * bio

    # Save metrics JSON
    metrics_json = {
        "timestamp": pd.Timestamp.now().isoformat(),
        "method": "scgen",
        "metrics": all_metrics,
    }
    with open(metrics_dir / "metrics.json", "w") as f:
        json.dump(metrics_json, f, indent=2, default=str)
    print(f"  Saved metrics to {metrics_dir / 'metrics.json'}")

    # Update benchmark_summary.csv
    scenario_dir = RESULTS_DIR / f"scenario{scenario}"
    csv_path = scenario_dir / "benchmark_summary.csv"
    if csv_path.exists():
        df_existing = pd.read_csv(csv_path)
        df_existing = df_existing[df_existing["method"] != "scgen"]
        new_row = pd.DataFrame([all_metrics])
        df_updated = pd.concat([df_existing, new_row], ignore_index=True)
        df_updated.to_csv(csv_path, index=False)
        print(f"  Updated {csv_path}")
    else:
        pd.DataFrame([all_metrics]).to_csv(csv_path, index=False)
        print(f"  Created {csv_path}")


def main():
    parser = argparse.ArgumentParser(description="Train scGen on simulation scenarios")
    parser.add_argument("--scenarios", type=str, default="1,2,3,4,5,6",
                        help="Comma-separated scenario numbers")
    args = parser.parse_args()

    scenarios = [int(s.strip()) for s in args.scenarios.split(",")]

    print("=" * 60)
    print("scGen Training Pipeline (scgen 1.x API)")
    print("=" * 60)
    print(f"Scenarios: {scenarios}")
    print(f"scGen env: {SCGEN_PYTHON}")

    for scenario in scenarios:
        try:
            process_scenario(scenario)
        except Exception as e:
            print(f"  ERROR in scenario {scenario}: {e}")
            import traceback
            traceback.print_exc()

    print(f"\n{'='*60}")
    print("All done!")


if __name__ == "__main__":
    main()
