#!/usr/bin/env python3
"""
01_run_gsea.py - Run GSEA analysis for COVID benchmark comparison

This script runs prerank GSEA on DE results from raw, scDistill, and scVI.
Uses MSigDB Hallmark gene sets to identify COVID-relevant pathways.
"""

import os
from pathlib import Path

import gseapy as gp
import numpy as np
import pandas as pd

# Paths
# __file__ = benchmarks/3_RealData/figures/src/01_run_gsea.py
# .parent = figures/src -> figures -> 3_RealData
BASE_DIR = Path(__file__).parent.parent.parent  # benchmarks/3_RealData
RESULTS_DIR = BASE_DIR / "results" / "covid"
GSEA_DIR = RESULTS_DIR / "gsea_results"

# scGen is intentionally excluded from the COVID GSEA comparison.
METHODS = ["raw", "scdistill_pearson", "scvi", "scanvi", "scdisinfact"]
CELLTYPES = ["Monocyte", "CD8_T", "CD4_T", "B", "NK"]

# COVID-relevant pathway keywords for filtering
COVID_PATHWAYS = [
    "INTERFERON",
    "INFLAMMATORY",
    "IL6",
    "TNF",
    "CYTOKINE",
    "COMPLEMENT",
    "COAGULATION",
    "APOPTOSIS",
    "HYPOXIA",
    "OXIDATIVE",
]


def load_de_results(method: str, celltype: str) -> pd.DataFrame | None:
    """Load DE results for a method and celltype."""
    de_path = RESULTS_DIR / method / "de_per_celltype" / f"de_{celltype}.csv"

    if not de_path.exists():
        print(f"  DE file not found: {de_path}")
        return None

    df = pd.read_csv(de_path)

    # Model-based methods (scDistill/scANVI/scDisInFact) write the LFC column as
    # 'lfc_mean'; standardize to 'lfc' so they aren't silently dropped.
    if "lfc_mean" in df.columns and "lfc" not in df.columns:
        df = df.rename(columns={"lfc_mean": "lfc"})

    # Ensure we have gene and lfc columns
    if "gene" not in df.columns or "lfc" not in df.columns:
        print(f"  Missing required columns in {de_path}")
        return None

    return df


def create_rank_list(df: pd.DataFrame, method: str) -> pd.Series:
    """
    Create a ranked gene list for GSEA prerank.

    Filters to DE genes first, then ranks by LFC.
    - raw: FDR < 0.05 and |LFC| >= 0.2
    - scdistill/scvi: is_de == True
    """
    df = df.copy()

    # Filter to DE genes only
    if method == "raw":
        # Raw uses FDR cutoff
        df = df[(df["fdr"] < 0.05) & (df["lfc"].abs() >= 0.2)]
    else:
        # scdistill and scvi have is_de column
        df = df[df["is_de"] == True]

    # Remove NA values
    df = df.dropna(subset=["lfc"])

    # Use LFC for ranking
    df["rank"] = df["lfc"]

    # Remove inf and nan
    df = df[np.isfinite(df["rank"])]

    # Create series with gene names as index
    rank_series = pd.Series(df["rank"].values, index=df["gene"].values)

    # Sort by rank (high positive LFC first)
    rank_series = rank_series.sort_values(ascending=False)

    return rank_series


def run_gsea_prerank(
    rank_series: pd.Series, method: str, celltype: str, output_dir: Path
) -> pd.DataFrame | None:
    """Run GSEA prerank analysis."""
    if len(rank_series) < 100:
        print(f"  Too few genes ({len(rank_series)}) for GSEA")
        return None

    try:
        # Run prerank with Hallmark gene sets
        results = gp.prerank(
            rnk=rank_series,
            gene_sets="MSigDB_Hallmark_2020",
            outdir=str(output_dir / f"{method}_{celltype}"),
            min_size=15,
            max_size=500,
            permutation_num=1000,
            seed=42,
            verbose=False,
        )

        # Extract results
        res_df = results.res2d

        if res_df.empty:
            print(f"  No significant pathways found")
            return None

        # Add metadata
        res_df["method"] = method
        res_df["celltype"] = celltype

        return res_df

    except Exception as e:
        print(f"  GSEA failed: {e}")
        return None


def main():
    """Main function to run GSEA for all methods and celltypes."""
    print("=" * 60)
    print("Running GSEA Analysis for COVID Benchmark")
    print("=" * 60)

    # Create output directory
    GSEA_DIR.mkdir(parents=True, exist_ok=True)

    all_results = []

    for method in METHODS:
        for celltype in CELLTYPES:
            print(f"\nProcessing: {method} - {celltype}")

            # Load DE results
            de_df = load_de_results(method, celltype)
            if de_df is None:
                continue

            # Create rank list
            rank_series = create_rank_list(de_df, method)
            print(f"  Genes in rank list: {len(rank_series)}")

            # Run GSEA
            gsea_results = run_gsea_prerank(rank_series, method, celltype, GSEA_DIR)

            if gsea_results is not None:
                all_results.append(gsea_results)
                n_sig = (gsea_results["FDR q-val"] < 0.25).sum()
                print(f"  Significant pathways (FDR < 0.25): {n_sig}")

    # Combine all results
    if all_results:
        combined_df = pd.concat(all_results, ignore_index=True)

        # Save combined results
        combined_path = GSEA_DIR / "gsea_combined.csv"
        combined_df.to_csv(combined_path, index=False)
        print(f"\nSaved combined results to: {combined_path}")

        # Create summary for COVID-relevant pathways
        covid_relevant = combined_df[
            combined_df["Term"].str.upper().str.contains("|".join(COVID_PATHWAYS))
        ]

        if not covid_relevant.empty:
            summary_path = GSEA_DIR / "gsea_covid_pathways.csv"
            covid_relevant.to_csv(summary_path, index=False)
            print(f"Saved COVID-relevant pathways to: {summary_path}")

    print("\n" + "=" * 60)
    print("GSEA Analysis Complete")
    print("=" * 60)


if __name__ == "__main__":
    main()
