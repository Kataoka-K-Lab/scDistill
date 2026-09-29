"""Compare Raw and no-batch with summed pseudobulk counts and robust factors.

This diagnostic matches the simulator's absolute count-injection truth more
closely than per-cell CPM. It uses sample-level sum pseudobulks, estimates one
DESeq-style median-ratio size factor per sample, and tests
``log2(normalized_sum + 1)``. No truth labels enter factor estimation.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
from scipy.stats import false_discovery_control, mannwhitneyu, ttest_ind
from sklearn.metrics import f1_score, precision_score, recall_score


def sample_sums(counts, obs: pd.DataFrame):
    sample = obs["sample"].astype(str).to_numpy()
    condition = obs["condition"].astype(str).to_numpy()
    ids = pd.unique(sample)
    sums, groups = [], []
    for sample_id in ids:
        mask = sample == sample_id
        x = counts[mask]
        summed = np.asarray(x.sum(axis=0)).ravel()
        sums.append(summed.astype(np.float64))
        groups.append(str(condition[np.flatnonzero(mask)[0]]))
    return np.stack(sums), np.asarray(groups)


def median_ratio_size_factors(pseudobulk: np.ndarray) -> np.ndarray:
    """DESeq-like median ratios over genes positive in every sample."""
    positive = np.all(pseudobulk > 0, axis=0)
    if positive.sum() < 10:
        raise ValueError(f"Only {positive.sum()} genes are positive in every sample")
    log_geomean = np.log(pseudobulk[:, positive]).mean(axis=0)
    ratios = pseudobulk[:, positive] / np.exp(log_geomean)[None, :]
    factors = np.median(ratios, axis=1)
    return factors / np.exp(np.mean(np.log(factors)))


def score(values: np.ndarray, groups: np.ndarray, truth: np.ndarray,
          test: str, method: str, seed: int, scenario: int):
    g1 = values[groups == "treated"]
    g2 = values[groups == "control"]
    effect = g1.mean(axis=0) - g2.mean(axis=0)
    if test == "student_t":
        p = ttest_ind(g1, g2, axis=0, equal_var=True,
                      nan_policy="omit").pvalue
    else:
        p = mannwhitneyu(g1, g2, axis=0, alternative="two-sided",
                         method="asymptotic", use_continuity=True).pvalue
    p = np.nan_to_num(p, nan=1.0, posinf=1.0, neginf=0.0).clip(0, 1)
    q = false_discovery_control(p, method="bh")
    called = (q < 0.05) & (np.abs(effect) >= 0.2)
    return {
        "seed": seed,
        "scenario": scenario,
        "variant": method,
        "test": test,
        "f1": f1_score(truth, called, zero_division=0),
        "precision": precision_score(truth, called, zero_division=0),
        "recall": recall_score(truth, called, zero_division=0),
        "n_called": int(called.sum()),
        "false_calls": int((called & ~truth).sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed43", type=Path, default=Path("/tmp/scdistill_signal_seed43/results"))
    parser.add_argument("--seed44", type=Path, default=Path("/tmp/scdistill_signal_seed44/generator/results"))
    parser.add_argument("--seed45", type=Path, default=Path("/tmp/scdistill_signal_seed45/generator/results"))
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "output/pseudobulk_sizefactor_diagnostic.csv")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    roots = {
        42: repo_root / "simulation/results",
        43: args.seed43,
        44: args.seed44,
        45: args.seed45,
    }
    rows = []
    for seed, root in roots.items():
        for scenario in (15, 16):
            adata = sc.read_h5ad(root / f"scenario{scenario}/data.h5ad")
            truth = adata.var["is_de_gene"].to_numpy(bool)
            for variant, layer in (("Raw", "counts"), ("counts_no_batch", "counts_no_batch")):
                sums, groups = sample_sums(adata.layers[layer], adata.obs)
                factors = median_ratio_size_factors(sums)
                normalized = np.log2(sums / factors[:, None] + 1.0)
                for test in ("student_t", "wilcoxon"):
                    rows.append(score(normalized, groups, truth, test, variant,
                                      seed, scenario))
            del adata
    result = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    for test in ("student_t", "wilcoxon"):
        part = result[result.test == test]
        pivot = part.pivot(index=["seed", "scenario"], columns="variant", values="f1")
        print(f"\n{test}: no-batch wins "
              f"{int((pivot.counts_no_batch > pivot.Raw).sum())}/{len(pivot)}")
        print(pivot.to_string(float_format=lambda x: f"{x:.3f}"))
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
