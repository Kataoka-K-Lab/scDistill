"""Aggregate cached results into metrics_data.csv and combined_umap.csv."""
import json
import sys
import pandas as pd
import numpy as np
import scanpy as sc
from pathlib import Path

# Add project paths
PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from config import BenchmarkConfig


def main():
    base_dir = Path(__file__).parent
    cache_dir = base_dir / "results" / "cache"
    viz_dir = base_dir / "results" / "visualization"
    viz_dir.mkdir(parents=True, exist_ok=True)

    # Load config for data path
    config = BenchmarkConfig()

    print("=" * 60)
    print("Aggregating cached results")
    print("=" * 60)

    # Collect all cached results
    all_results = {}
    for method_dir in sorted(cache_dir.iterdir()):
        if method_dir.is_dir():
            results_file = method_dir / "results.json"
            if results_file.exists():
                with open(results_file) as f:
                    data = json.load(f)
                method = data.get("method", method_dir.name)
                all_results[method] = data
                print(f"  Loaded: {method}")
            else:
                print(f"  Skipped: {method_dir.name} (no results.json)")

    if not all_results:
        print("No cached results found!")
        return

    # Build metrics dataframe
    print(f"\n[1/2] Building metrics_data.csv...")

    # Get all unique metrics
    all_metrics = set()
    for result in all_results.values():
        for key, value in result.items():
            if key != "method" and isinstance(value, (int, float, type(None))):
                all_metrics.add(key)

    # Create rows
    rows = []
    for metric in sorted(all_metrics):
        row = {"metric": metric}
        for method, result in all_results.items():
            value = result.get(metric)
            row[method] = value if value is not None else np.nan
        rows.append(row)

    metrics_df = pd.DataFrame(rows)

    # Reorder columns: metric first, then methods in preferred order
    preferred_order = ["scdistill", "scvi", "harmonypy", "bbknn", "scanvi",
                       "scgen", "scdisinfact", "fastmnn", "liger"]
    method_cols = [m for m in preferred_order if m in metrics_df.columns]
    method_cols += [m for m in metrics_df.columns if m not in ["metric"] + method_cols]
    metrics_df = metrics_df[["metric"] + method_cols]

    metrics_df.to_csv(viz_dir / "metrics_data.csv", index=False)
    print(f"  Saved: {viz_dir / 'metrics_data.csv'}")

    # Aggregate UMAPs from cache
    print(f"\n[2/3] Building combined_umap.csv...")

    # Start with metadata from data file
    adata = sc.read_h5ad(config.data_path)
    combined = pd.DataFrame({
        "index": adata.obs_names.tolist(),
        "batch": adata.obs[config.batch_key].values,
        "condition": adata.obs[config.condition_key].values,
        "celltype": adata.obs[config.celltype_key].values,
    })

    # Find all cached UMAP files
    umap_count = 0
    for method_dir in sorted(cache_dir.iterdir()):
        if method_dir.is_dir():
            umap_file = method_dir / "umap.csv"
            if umap_file.exists():
                try:
                    umap_df = pd.read_csv(umap_file)
                    # Get UMAP columns (exclude 'index')
                    umap_cols = [c for c in umap_df.columns if c != "index"]
                    for col in umap_cols:
                        combined[col] = umap_df[col].values
                    print(f"    Added: {method_dir.name} UMAP")
                    umap_count += 1
                except Exception as e:
                    print(f"    Error loading {method_dir.name} UMAP: {e}")

    if umap_count > 0:
        combined.to_csv(viz_dir / "combined_umap.csv", index=False)
        print(f"  Saved: {viz_dir / 'combined_umap.csv'} ({umap_count} methods)")
    else:
        print("  No cached UMAP files found")

    # Print summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    key_metrics = ["total", "batch_correction", "bio_conservation", "de_f1", "execution_time"]
    for metric in key_metrics:
        row = metrics_df[metrics_df["metric"] == metric]
        if len(row) > 0:
            values = []
            for col in method_cols:
                val = row[col].values[0]
                if pd.notna(val):
                    if metric == "execution_time":
                        values.append(f"{col}={val:.1f}s")
                    else:
                        values.append(f"{col}={val:.3f}")
            print(f"{metric}: {', '.join(values)}")

    print(f"\n[3/3] Regenerating figures...")
    print("  Run: Rscript visualize.R")
    print("  Or:  python generate_figures.py")


if __name__ == "__main__":
    main()
