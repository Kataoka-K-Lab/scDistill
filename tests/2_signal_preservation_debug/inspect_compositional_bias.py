"""Inspect CPM-induced null-gene shifts in strong-biology scenarios."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
from scipy.stats import false_discovery_control, mannwhitneyu, ttest_ind
from sklearn.metrics import f1_score, precision_score, recall_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_residual_preservation import log_cpm, sample_profiles  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed43", type=Path, default=Path("/tmp/scdistill_signal_seed43/results"))
    parser.add_argument("--seed44", type=Path, default=Path("/tmp/scdistill_signal_seed44/generator/results"))
    parser.add_argument("--seed45", type=Path, default=None,
                        help="Optional generated results root for independent seed 45")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "output/compositional_bias_diagnostic.csv")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    roots = {42: root / "simulation/results", 43: args.seed43, 44: args.seed44}
    if args.seed45 is not None:
        roots[45] = args.seed45
    rows = []
    for seed, data_root in roots.items():
        for scenario in (15, 16):
            adata = sc.read_h5ad(data_root / f"scenario{scenario}/data.h5ad")
            truth = adata.var["is_de_gene"].to_numpy(bool)
            conditions = adata.obs["condition"].astype(str).to_numpy()
            control = np.flatnonzero(conditions == "control")
            treated = np.flatnonzero(conditions == "treated")
            for variant, layer in (("Raw", "counts"), ("counts_no_batch", "counts_no_batch")):
                counts = adata.layers[layer]
                libraries = np.asarray(counts.sum(axis=1)).reshape(-1)
                log_expression = log_cpm(counts)
                # Test whether the Raw/no-batch ranking depends on the fixed
                # |effect| cutoff, keeping sample units and p-values fixed.
                group_treated, group_control = sample_profiles(log_expression, adata)
                effect = group_treated.mean(axis=0) - group_control.mean(axis=0)
                pvalue_t = ttest_ind(group_treated, group_control, axis=0,
                                     equal_var=True, nan_policy="omit").pvalue
                pvalue_t = np.nan_to_num(pvalue_t, nan=1.0, posinf=1.0,
                                         neginf=0.0).clip(0, 1)
                pvalue_w = mannwhitneyu(
                    group_treated, group_control, axis=0, alternative="two-sided",
                    method="asymptotic", use_continuity=True,
                ).pvalue
                pvalue_w = np.nan_to_num(pvalue_w, nan=1.0, posinf=1.0,
                                         neginf=0.0).clip(0, 1)
                qvalues = {
                    "student_t": false_discovery_control(pvalue_t, method="bh"),
                    "wilcoxon": false_discovery_control(pvalue_w, method="bh"),
                }
                null_pooled_variance = (
                    ((len(group_treated) - 1) * group_treated[:, ~truth].var(axis=0, ddof=1)
                     + (len(group_control) - 1) * group_control[:, ~truth].var(axis=0, ddof=1))
                    / (len(group_treated) + len(group_control) - 2)
                )
                global_shift = float(np.median(effect))
                effect_variants = {
                    "CPM_unadjusted": effect,
                    # Diagnostic robust location normalization: assumes most
                    # genes are not DE, as in median-ratio/TMM approaches.
                    "median_gene_effect_centered": effect - global_shift,
                }
                for normalization, scored_effect in effect_variants.items():
                    null_effect = scored_effect[~truth]
                    for test_name, qvalue in qvalues.items():
                        for cutoff in (0.2, 0.25, 0.3, 0.35, 0.4):
                            called = (qvalue < 0.05) & (np.abs(scored_effect) >= cutoff)
                            rows.append({
                                "seed": seed,
                                "scenario": scenario,
                                "variant": variant,
                                "test": test_name,
                                "normalization": normalization,
                                "estimated_global_shift": global_shift,
                                "effect_cutoff": cutoff,
                                "f1": f1_score(truth, called, zero_division=0),
                                "precision": precision_score(truth, called, zero_division=0),
                                "recall": recall_score(truth, called, zero_division=0),
                                "false_calls": int((called & ~truth).sum()),
                                "null_q05_calls": int(((qvalue < 0.05) & ~truth).sum()),
                                "mean_null_pooled_variance": float(np.mean(null_pooled_variance)),
                                "null_effect_mean": float(np.mean(null_effect)),
                                "null_effect_median": float(np.median(null_effect)),
                                "null_effect_q95_abs": float(np.quantile(np.abs(null_effect), 0.95)),
                                "mean_library_control": float(np.mean(libraries[control])),
                                "mean_library_treated": float(np.mean(libraries[treated])),
                                "library_ratio_treated_control": float(np.mean(libraries[treated]) / np.mean(libraries[control])),
                            })
            del adata
    result = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(result.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
