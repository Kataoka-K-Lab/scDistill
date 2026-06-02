#!/usr/bin/env python
"""Evaluate COVID-related gene detection across methods (Raw, scDistill, scVI, scANVI, scDisInFact).

Reads pre-computed DE results (CSV) for each method and celltype, then evaluates
how well each method recovers known COVID signature genes from the literature.

Inputs:
  - benchmarks/3_RealData/meta/covid_genes.tsv  (celltype, gene, url)
  - benchmarks/3_RealData/results/covid/{method}/de_per_celltype/de_{celltype}.csv

Outputs (in results/covid/covid_gene_detection/):
  - detection_summary.csv
  - gene_ranks.csv
  - topk_enrichment.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd

# =============================================================================
# Paths
# =============================================================================
BASE_DIR = Path("benchmarks/3_RealData")
RESULTS_DIR = BASE_DIR / "results" / "covid"
COVID_GENES_PATH = BASE_DIR / "meta" / "covid_genes.tsv"
OUTPUT_DIR = RESULTS_DIR / "covid_gene_detection"

METHODS = ["raw", "scdistill_pearson", "scvi", "scanvi", "scdisinfact", "scgen"]
METHOD_LABELS = {
    "raw": "Raw",
    "scdistill_pearson": "scDistill",
    "scvi": "scVI",
    "scanvi": "scANVI",
    "scdisinfact": "scDisInFact",
    "scgen": "scGen",
}
CELLTYPES = ["Monocyte", "CD8_T", "CD4_T", "B", "NK"]

# DE thresholds (unified across methods)
FDR_THRESHOLD = 0.05
LFC_THRESHOLD = 0.5

# Top-K values for enrichment analysis
TOP_K_VALUES = [50, 100, 200, 500]


# =============================================================================
# Data loading
# =============================================================================
def load_de_results(method: str, celltype: str) -> pd.DataFrame | None:
    """Load pre-computed DE results for a method and celltype.

    Handles method-specific DE output formats:
    - raw/scdistill_pearson: standard columns (gene, lfc, fdr, is_de)
    - scvi/scanvi: proba_de -> fdr = 1 - proba_de; is_de from is_de column
    - scdisinfact: gene_score -> fdr = 1 / (gene_score + 1); is_de from is_de column
    """
    de_path = RESULTS_DIR / method / "de_per_celltype" / f"de_{celltype}.csv"
    if not de_path.exists():
        print(f"  [WARN] Not found: {de_path}")
        return None

    df = pd.read_csv(de_path)

    # Standardize LFC column
    if "lfc_mean" in df.columns and "lfc" not in df.columns:
        df = df.rename(columns={"lfc_mean": "lfc"})

    # For scVI/scANVI: use proba_de to derive pseudo-FDR
    if method in ("scvi", "scanvi"):
        if "proba_not_de" in df.columns and "fdr" not in df.columns:
            df["fdr"] = df["proba_not_de"]
        elif "proba_de" in df.columns and "fdr" not in df.columns:
            df["fdr"] = 1 - df["proba_de"]

    # For scDisInFact: use gene_score to derive pseudo-FDR
    if method == "scdisinfact":
        if "gene_score" in df.columns and "fdr" not in df.columns:
            # Higher gene_score = more condition-associated = lower pseudo-FDR
            df["fdr"] = 1 / (df["gene_score"] + 1)

    # Ensure required columns
    if "gene" not in df.columns or "lfc" not in df.columns or "fdr" not in df.columns:
        print(f"  [WARN] Missing columns in {de_path}: {df.columns.tolist()}")
        return None

    return df


def apply_de_threshold(df: pd.DataFrame, method: str) -> pd.DataFrame:
    """Apply DE threshold.

    For raw/scdistill_pearson/scvi: unified FDR < 0.05 & |LFC| >= 0.5.
    For scanvi/scdisinfact: use the pre-computed is_de from runner
    (each uses its own native DE framework).
    """
    df = df.copy()
    df["abs_lfc"] = df["lfc"].abs()
    if method in ("scanvi", "scdisinfact") and "is_de" in df.columns:
        df["is_de_unified"] = df["is_de"].astype(bool)
    else:
        df["is_de_unified"] = (df["fdr"] < FDR_THRESHOLD) & (df["abs_lfc"] >= LFC_THRESHOLD)
    return df


def compute_rank(df: pd.DataFrame, method: str) -> pd.DataFrame:
    """Compute gene rank.

    - scDisInFact: rank by gene_score descending (higher = more condition-associated).
    - Others: rank by FDR ascending, then abs_lfc descending for ties.
    """
    df = df.copy()
    df["abs_lfc"] = df["lfc"].abs()
    if method == "scdisinfact" and "gene_score" in df.columns:
        df = df.sort_values(["gene_score", "abs_lfc"], ascending=[False, False])
    else:
        df = df.sort_values(["fdr", "abs_lfc"], ascending=[True, False])
    df["rank"] = np.arange(1, len(df) + 1)
    return df


# =============================================================================
# Main
# =============================================================================
def main():
    print("=" * 60)
    print("COVID Gene Detection Benchmark")
    print("=" * 60)

    # Load COVID gene list
    if not COVID_GENES_PATH.exists():
        print(f"\n[ERROR] COVID gene list not found: {COVID_GENES_PATH}")
        print("Please create the file with columns: celltype, gene, url")
        return

    covid_genes_df = pd.read_csv(COVID_GENES_PATH, sep="\t")
    print(f"\nLoaded COVID gene list: {len(covid_genes_df)} entries")
    print(f"  Columns: {covid_genes_df.columns.tolist()}")
    print(f"  Cell types: {covid_genes_df['celltype'].unique().tolist()}")

    # Prepare output
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    detection_records = []
    rank_records = []
    topk_records = []

    for celltype in CELLTYPES:
        print(f"\n--- {celltype} ---")

        # Get COVID genes for this celltype
        ct_covid = covid_genes_df[covid_genes_df["celltype"] == celltype]
        covid_gene_set = set(ct_covid["gene"].values)

        if len(covid_gene_set) == 0:
            print(f"  No COVID genes defined for {celltype}, skipping")
            continue

        print(f"  COVID genes: {len(covid_gene_set)}")

        for method in METHODS:
            de_df = load_de_results(method, celltype)
            if de_df is None:
                continue

            # Apply threshold
            de_df = apply_de_threshold(de_df, method)

            # Compute ranks
            de_df = compute_rank(de_df, method)

            # Available genes (intersection with DE result genes)
            available_genes = covid_gene_set & set(de_df["gene"].values)
            missing_genes = covid_gene_set - available_genes

            if missing_genes:
                print(f"  [{method}] Missing genes (not in DE output): {missing_genes}")

            # DE-detected COVID genes
            de_detected = set(
                de_df[de_df["is_de_unified"] & de_df["gene"].isin(covid_gene_set)]["gene"]
            )

            # Recall
            recall = len(de_detected) / len(covid_gene_set) if covid_gene_set else 0.0

            print(
                f"  [{method}] Detected: {len(de_detected)}/{len(covid_gene_set)} "
                f"(Recall={recall:.1%})"
            )

            detection_records.append(
                {
                    "celltype": celltype,
                    "method": method,
                    "method_label": METHOD_LABELS[method],
                    "n_covid_genes": len(covid_gene_set),
                    "n_available": len(available_genes),
                    "n_detected": len(de_detected),
                    "recall": recall,
                }
            )

            # Gene-level rank info
            for gene in covid_gene_set:
                gene_row = de_df[de_df["gene"] == gene]
                if len(gene_row) == 0:
                    rank_records.append(
                        {
                            "celltype": celltype,
                            "method": method,
                            "method_label": METHOD_LABELS[method],
                            "gene": gene,
                            "rank": np.nan,
                            "lfc": np.nan,
                            "fdr": np.nan,
                            "is_detected": False,
                        }
                    )
                else:
                    row = gene_row.iloc[0]
                    rank_records.append(
                        {
                            "celltype": celltype,
                            "method": method,
                            "method_label": METHOD_LABELS[method],
                            "gene": gene,
                            "rank": row["rank"],
                            "lfc": row["lfc"],
                            "fdr": row["fdr"],
                            "is_detected": bool(row["is_de_unified"]),
                        }
                    )

            # Top-K enrichment
            for k in TOP_K_VALUES:
                top_k_genes = set(de_df.head(k)["gene"].values)
                n_covid_in_topk = len(covid_gene_set & top_k_genes)
                precision_at_k = n_covid_in_topk / k if k > 0 else 0.0

                topk_records.append(
                    {
                        "celltype": celltype,
                        "method": method,
                        "method_label": METHOD_LABELS[method],
                        "k": k,
                        "n_covid_in_topk": n_covid_in_topk,
                        "n_covid_genes": len(covid_gene_set),
                        "precision_at_k": precision_at_k,
                        "recovery_at_k": (
                            n_covid_in_topk / len(covid_gene_set) if covid_gene_set else 0.0
                        ),
                    }
                )

    # Save results
    detection_df = pd.DataFrame(detection_records)
    rank_df = pd.DataFrame(rank_records)
    topk_df = pd.DataFrame(topk_records)

    # Add average row to detection summary
    if not detection_df.empty:
        avg_records = []
        for method in METHODS:
            m_df = detection_df[detection_df["method"] == method]
            if m_df.empty:
                continue
            avg_records.append(
                {
                    "celltype": "Average",
                    "method": method,
                    "method_label": METHOD_LABELS[method],
                    "n_covid_genes": m_df["n_covid_genes"].sum(),
                    "n_available": m_df["n_available"].sum(),
                    "n_detected": m_df["n_detected"].sum(),
                    "recall": m_df["recall"].mean(),
                }
            )
        detection_df = pd.concat(
            [detection_df, pd.DataFrame(avg_records)], ignore_index=True
        )

    detection_df.to_csv(OUTPUT_DIR / "detection_summary.csv", index=False)
    rank_df.to_csv(OUTPUT_DIR / "gene_ranks.csv", index=False)
    topk_df.to_csv(OUTPUT_DIR / "topk_enrichment.csv", index=False)

    print(f"\n{'=' * 60}")
    print(f"Results saved to: {OUTPUT_DIR}")
    print(f"  detection_summary.csv: {len(detection_df)} rows")
    print(f"  gene_ranks.csv:        {len(rank_df)} rows")
    print(f"  topk_enrichment.csv:   {len(topk_df)} rows")

    # Print summary table
    if not detection_df.empty:
        print(f"\n{'=' * 60}")
        print("Detection Summary")
        print("=" * 60)
        pivot = detection_df.pivot_table(
            index="celltype",
            columns="method_label",
            values="recall",
            aggfunc="first",
        )
        pivot = pivot.reindex(
            columns=["Raw", "scDistill", "scVI", "scANVI", "scDisInFact", "scGen"],
        )
        print(pivot.to_string(float_format="{:.1%}".format))

    print("\nDone!")


if __name__ == "__main__":
    main()
