#!/usr/bin/env python
"""Prepare data for R visualization scripts."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
from umap import UMAP

# Add benchmarks to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from benchmarks.utils.methods import (
    scDistillWrapper,
    scVIWrapper,
    scANVIWrapper,
    scDisInFactWrapper,
    HarmonyPyWrapper,
    BBKNNWrapper,
    FastMNNWrapper,
    LIGERWrapper,
    SymphonyWrapper,
)


RESULTS_DIR = Path("benchmarks/1_Method_Comparison/results")
DATA_DIR = Path("simulation/results")
OUTPUT_DIR = Path("benchmarks/1_Method_Comparison/figures/data")

METHODS = [
    "scdistill", "scvi", "scanvi", "scdisinfact",
    "harmonypy", "bbknn", "fastmnn", "liger", "symphony"
]

WRAPPER_MAP = {
    "scdistill": scDistillWrapper,
    "scvi": scVIWrapper,
    "scanvi": scANVIWrapper,
    "scdisinfact": scDisInFactWrapper,
    "harmonypy": HarmonyPyWrapper,
    "bbknn": BBKNNWrapper,
    "fastmnn": FastMNNWrapper,
    "liger": LIGERWrapper,
    "symphony": SymphonyWrapper,
}

SCENARIOS = [1, 2, 3, 4, 5, 6]

SCENARIO_NAMES = {
    1: "Scenario 1: Balanced",
    2: "Scenario 2: Multiple covariates",
    3: "Scenario 3: Imbalanced batches",
    4: "Scenario 4: Weak confounding",
    5: "Scenario 5: Strong confounding",
    6: "Scenario 6: ZINB",
}


def load_metrics():
    """Load all metrics into a single DataFrame."""
    records = []
    for scenario in SCENARIOS:
        for method in METHODS:
            metrics_path = RESULTS_DIR / f"scenario{scenario}" / method / "metrics" / "metrics.json"
            if metrics_path.exists():
                with open(metrics_path) as f:
                    data = json.load(f)
                metrics = data.get("metrics", {})
                metrics["scenario"] = scenario
                metrics["scenario_name"] = SCENARIO_NAMES[scenario]
                metrics["method"] = method
                records.append(metrics)

    df = pd.DataFrame(records)
    return df


def load_de_results():
    """Load DE results for methods with native DE."""
    de_methods = ["scdistill", "scvi", "scanvi", "scdisinfact"]
    records = []

    for scenario in SCENARIOS:
        # Load ground truth
        adata_path = DATA_DIR / f"scenario{scenario}" / "data.h5ad"
        adata = sc.read_h5ad(adata_path)
        gt_is_de = adata.var["is_de_gene"].values
        gt_lfc = adata.var["de_log2fc"].values
        gene_names = adata.var_names.values

        gt_df = pd.DataFrame({
            "gene": gene_names,
            "gt_is_de": gt_is_de,
            "gt_lfc": gt_lfc,
        })

        for method in de_methods:
            de_path = RESULTS_DIR / f"scenario{scenario}" / method / "de_results.csv"
            if de_path.exists():
                de_df = pd.read_csv(de_path)

                # Merge with ground truth
                merged = gt_df.merge(de_df, on="gene", how="left")
                merged["scenario"] = scenario
                merged["scenario_name"] = SCENARIO_NAMES[scenario]
                merged["method"] = method

                # Standardize confidence column name
                if "proba_de" in merged.columns:
                    merged["confidence"] = merged["proba_de"]
                elif "bayes_factor" in merged.columns:
                    merged["confidence"] = merged["bayes_factor"]
                elif "gene_score" in merged.columns:
                    merged["confidence"] = merged["gene_score"]
                else:
                    merged["confidence"] = np.nan

                records.append(merged)

    if records:
        df = pd.concat(records, ignore_index=True)
        return df
    return pd.DataFrame()


def generate_umap_data():
    """Generate UMAP coordinates for each method/scenario."""
    records = []

    for scenario in SCENARIOS:
        print(f"Processing scenario {scenario}...")

        # Load original data
        adata_path = DATA_DIR / f"scenario{scenario}" / "data.h5ad"
        adata = sc.read_h5ad(adata_path)

        for method in METHODS:
            model_dir = RESULTS_DIR / f"scenario{scenario}" / method / "model"
            if not model_dir.exists():
                print(f"  Skipping {method} (no model)")
                continue

            print(f"  Processing {method}...")

            try:
                wrapper_cls = WRAPPER_MAP[method]
                wrapper = wrapper_cls.load(model_dir, adata=adata)

                # Get latent representation
                latent = wrapper.get_latent(adata)

                if latent is None or len(latent) == 0:
                    print(f"    No latent representation for {method}")
                    continue

                # Compute UMAP
                umap_model = UMAP(n_components=2, random_state=42, n_neighbors=30, min_dist=0.3)
                umap_coords = umap_model.fit_transform(latent)

                # Create DataFrame with cell metadata
                cell_df = pd.DataFrame({
                    "UMAP1": umap_coords[:, 0],
                    "UMAP2": umap_coords[:, 1],
                    "batch": adata.obs["batch"].values,
                    "condition": adata.obs["condition"].values,
                    "celltype": adata.obs["celltype"].values,
                    "scenario": scenario,
                    "scenario_name": SCENARIO_NAMES[scenario],
                    "method": method,
                })
                records.append(cell_df)

            except Exception as e:
                print(f"    Error processing {method}: {e}")
                continue

    if records:
        df = pd.concat(records, ignore_index=True)
        return df
    return pd.DataFrame()


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading metrics...")
    metrics_df = load_metrics()
    metrics_df.to_csv(OUTPUT_DIR / "metrics.csv", index=False)
    print(f"  Saved {len(metrics_df)} records to metrics.csv")

    print("\nLoading DE results...")
    de_df = load_de_results()
    de_df.to_csv(OUTPUT_DIR / "de_results.csv", index=False)
    print(f"  Saved {len(de_df)} records to de_results.csv")

    print("\nGenerating UMAP data...")
    umap_df = generate_umap_data()
    umap_df.to_csv(OUTPUT_DIR / "umap_data.csv", index=False)
    print(f"  Saved {len(umap_df)} records to umap_data.csv")

    print("\nDone!")


if __name__ == "__main__":
    main()
