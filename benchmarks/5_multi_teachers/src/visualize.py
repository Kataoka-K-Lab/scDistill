#!/usr/bin/env python
"""Visualization script for multi-teacher benchmark results."""
import json
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Paths
RESULTS_DIR = Path(__file__).parent.parent / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Metrics to plot
BATCH_METRICS = ["silhouette_batch", "ilisi", "kbet", "pcr"]
BIO_METRICS = ["nmi", "ari", "silhouette_label", "clisi"]
COVARIATE_METRICS = ["condition_asw", "variance_preservation", "deg_f1", "effect_correlation"]

def load_all_results():
    """Load results from all scenarios."""
    all_data = []

    for scenario_dir in sorted(RESULTS_DIR.glob("scenario*")):
        results_file = scenario_dir / "results.json"
        if not results_file.exists():
            continue

        with open(results_file) as f:
            data = json.load(f)

        scenario_id = data["scenario_id"]
        scenario_name = data["scenario_name"]

        for teacher_name, teacher_data in data.get("teachers", {}).items():
            if teacher_data.get("status") != "success":
                continue

            for role in ["teacher", "student"]:
                if role not in teacher_data.get("metrics", {}):
                    continue

                row = {
                    "scenario_id": scenario_id,
                    "scenario_name": scenario_name,
                    "teacher": teacher_name,
                    "role": role,
                }
                row.update(teacher_data["metrics"][role])
                all_data.append(row)

    return pd.DataFrame(all_data)


def plot_deg_f1_comparison(df):
    """Plot DEG F1 comparison across teachers and scenarios."""
    student_df = df[df["role"] == "student"].copy()

    fig, ax = plt.subplots(figsize=(10, 6))

    # Pivot for heatmap
    pivot = student_df.pivot_table(
        values="deg_f1",
        index="teacher",
        columns="scenario_id",
        aggfunc="mean"
    )

    sns.heatmap(pivot, annot=True, fmt=".3f", cmap="RdYlGn",
                vmin=0.5, vmax=1.0, ax=ax)
    ax.set_title("DEG F1 Score by Teacher and Scenario")
    ax.set_xlabel("Scenario")
    ax.set_ylabel("Teacher")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "deg_f1_heatmap.pdf", dpi=300)
    plt.savefig(FIGURES_DIR / "deg_f1_heatmap.png", dpi=150)
    plt.close()
    print(f"Saved: {FIGURES_DIR / 'deg_f1_heatmap.pdf'}")


def plot_metrics_heatmap(df, metrics, title, filename):
    """Plot heatmap for a set of metrics."""
    student_df = df[df["role"] == "student"].copy()

    # Filter to available metrics
    available_metrics = [m for m in metrics if m in student_df.columns]
    if not available_metrics:
        return

    # Average across scenarios
    avg_df = student_df.groupby("teacher")[available_metrics].mean()

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(avg_df, annot=True, fmt=".3f", cmap="RdYlGn", ax=ax)
    ax.set_title(title)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"{filename}.pdf", dpi=300)
    plt.savefig(FIGURES_DIR / f"{filename}.png", dpi=150)
    plt.close()
    print(f"Saved: {FIGURES_DIR / filename}.pdf")


def plot_teacher_comparison_bar(df):
    """Plot bar chart comparing teachers on key metrics."""
    student_df = df[df["role"] == "student"].copy()

    # Key metrics
    key_metrics = ["deg_f1", "effect_correlation", "condition_asw", "ilisi"]
    available = [m for m in key_metrics if m in student_df.columns]

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    for i, metric in enumerate(available):
        ax = axes[i]

        # Group by teacher and scenario
        grouped = student_df.groupby(["teacher", "scenario_id"])[metric].mean().reset_index()

        sns.barplot(data=grouped, x="teacher", y=metric, hue="scenario_id", ax=ax)
        ax.set_title(f"{metric}")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
        ax.legend(title="Scenario", loc="lower right")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "teacher_comparison_bar.pdf", dpi=300)
    plt.savefig(FIGURES_DIR / "teacher_comparison_bar.png", dpi=150)
    plt.close()
    print(f"Saved: {FIGURES_DIR / 'teacher_comparison_bar.pdf'}")


def plot_scenario_comparison(df):
    """Plot scenario comparison for key metrics."""
    student_df = df[df["role"] == "student"].copy()

    # Average across teachers
    scenario_avg = student_df.groupby("scenario_id").agg({
        "deg_f1": ["mean", "std"],
        "effect_correlation": ["mean", "std"],
        "condition_asw": ["mean", "std"],
        "variance_preservation": ["mean", "std"],
    }).reset_index()

    # Flatten columns
    scenario_avg.columns = ['_'.join(col).strip('_') for col in scenario_avg.columns]

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    metrics = [
        ("deg_f1_mean", "deg_f1_std", "DEG F1"),
        ("effect_correlation_mean", "effect_correlation_std", "Effect Correlation"),
        ("condition_asw_mean", "condition_asw_std", "Condition ASW"),
        ("variance_preservation_mean", "variance_preservation_std", "Variance Preservation"),
    ]

    for i, (mean_col, std_col, title) in enumerate(metrics):
        ax = axes[i]
        ax.bar(scenario_avg["scenario_id"], scenario_avg[mean_col],
               yerr=scenario_avg[std_col], capsize=5, color="steelblue")
        ax.set_xlabel("Scenario")
        ax.set_ylabel(title)
        ax.set_title(title)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "scenario_comparison.pdf", dpi=300)
    plt.savefig(FIGURES_DIR / "scenario_comparison.png", dpi=150)
    plt.close()
    print(f"Saved: {FIGURES_DIR / 'scenario_comparison.pdf'}")


def create_summary_table(df):
    """Create summary table."""
    student_df = df[df["role"] == "student"].copy()

    # Key metrics summary
    summary = student_df.groupby("teacher").agg({
        "deg_f1": ["mean", "std"],
        "effect_correlation": ["mean", "std"],
        "condition_asw": ["mean", "std"],
        "variance_preservation": ["mean", "std"],
        "silhouette_batch": ["mean"],
        "ilisi": ["mean"],
        "nmi": ["mean"],
    }).round(3)

    summary.to_csv(FIGURES_DIR / "summary_table.csv")
    print(f"Saved: {FIGURES_DIR / 'summary_table.csv'}")

    return summary


def main():
    print("Loading results...")
    df = load_all_results()

    if df.empty:
        print("No results found!")
        return

    print(f"Loaded {len(df)} rows from {df['scenario_id'].nunique()} scenarios")
    print(f"Teachers: {df['teacher'].unique().tolist()}")

    # Generate plots
    print("\nGenerating visualizations...")
    plot_deg_f1_comparison(df)
    plot_metrics_heatmap(df, BATCH_METRICS, "Batch Correction Metrics (avg across scenarios)", "batch_metrics")
    plot_metrics_heatmap(df, BIO_METRICS, "Bio Conservation Metrics (avg across scenarios)", "bio_metrics")
    plot_metrics_heatmap(df, COVARIATE_METRICS, "Covariate Conservation Metrics (avg across scenarios)", "covariate_metrics")
    plot_teacher_comparison_bar(df)
    plot_scenario_comparison(df)

    # Summary table
    summary = create_summary_table(df)
    print("\nSummary (mean across scenarios):")
    print(summary)

    print(f"\nAll figures saved to: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
