"""Paired sample bootstrap for a frozen candidate versus Raw."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from run_pseudobulk_sizefactor_diagnostic import (
    median_ratio_size_factors,
    score as score_pseudobulk,
)


def score_draw(sums, groups, truth, test, seed, scenario):
    factors = median_ratio_size_factors(sums)
    values = np.log2(sums / factors[:, None] + 1)
    return score_pseudobulk(
        values, groups, truth, test, "bootstrap", seed, scenario
    )["f1"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profiles-dir", type=Path,
                        default=Path("/tmp/scdistill_signal_seed46/profiles"))
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260929)
    parser.add_argument("--data-seed", type=int, default=46)
    parser.add_argument("--scenarios", type=int, nargs="+", default=list(range(1, 17)))
    parser.add_argument("--candidate-key", default="v3_sums")
    parser.add_argument("--candidate-name", default="V3")
    parser.add_argument("--output", type=Path, default=Path(
        "tests/2_signal_preservation_debug/output/seed46_v3_paired_bootstrap.csv"
    ))
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    rows = []

    for scenario in args.scenarios:
        profile_path = args.profiles_dir / f"scenario{scenario}.npz"
        with np.load(profile_path) as profile:
            raw_sums = profile["raw_sums"]
            candidate_sums = profile[args.candidate_key]
            groups = profile["groups"].astype(str)
            truth = profile["truth"].astype(bool)

        indices_by_group = {
            group: np.flatnonzero(groups == group)
            for group in np.unique(groups)
        }
        for test in ("student_t", "wilcoxon"):
            raw_scores = np.empty(args.n_boot)
            candidate_scores = np.empty(args.n_boot)
            for b in range(args.n_boot):
                draw = np.concatenate([
                    rng.choice(indices, size=len(indices), replace=True)
                    for indices in indices_by_group.values()
                ])
                draw_groups = groups[draw]
                # Identical sample resamples are used for Raw and V3.
                raw_scores[b] = score_draw(
                    raw_sums[draw], draw_groups, truth, test, args.seed, scenario
                )
                candidate_scores[b] = score_draw(
                    candidate_sums[draw], draw_groups, truth, test, args.seed, scenario
                )
            delta = candidate_scores - raw_scores
            rows.append({
                "seed": args.data_seed,
                "scenario": scenario,
                "test": test,
                "n_boot": args.n_boot,
                "raw_boot_mean_f1": raw_scores.mean(),
                "candidate": args.candidate_name,
                "candidate_boot_mean_f1": candidate_scores.mean(),
                "mean_paired_delta": delta.mean(),
                "delta_ci_low": np.quantile(delta, 0.025),
                "delta_ci_high": np.quantile(delta, 0.975),
                "probability_candidate_gt_raw": np.mean(delta > 0),
                "probability_candidate_ge_raw": np.mean(delta >= 0),
            })
        del raw_sums, candidate_sums

    result = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    for test, part in result.groupby("test", sort=False):
        positive_interval = (part.delta_ci_low > 0).sum()
        print(
            f"{test}: mean paired delta={part.mean_paired_delta.mean():.3f}; "
            f"scenarios with 95% bootstrap CI > 0: "
            f"{positive_interval}/{len(part)}; "
            f"mean P({args.candidate_name} > Raw)="
            f"{part.probability_candidate_gt_raw.mean():.3f}"
        )
        print(part[["scenario", "mean_paired_delta", "delta_ci_low",
                    "delta_ci_high", "probability_candidate_gt_raw"]].to_string(
                        index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
