"""Score Raw and the simulator's no-batch counterfactual identically.

This isolates a benchmark ceiling issue from scDistill: both matrices use the
same sample aggregation, Student t-test, BH adjustment, effect cutoff and DE
truth labels. The optional independent-seed paths are only data inputs.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import scanpy as sc

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_residual_preservation import log_cpm, de_statistics  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed43", type=Path, default=Path("/tmp/scdistill_signal_seed43/results"))
    parser.add_argument("--seed44", type=Path, default=Path("/tmp/scdistill_signal_seed44/generator/results"))
    parser.add_argument("--seed45", type=Path, default=None,
                        help="Optional generated results root for independent seed 45")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "output/raw_vs_no_batch_seeds.csv")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    roots = {
        42: root / "simulation/results",
        43: args.seed43,
        44: args.seed44,
    }
    if args.seed45 is not None:
        roots[45] = args.seed45
    rows = []
    for seed, data_root in roots.items():
        for scenario in (13, 14, 15, 16):
            adata = sc.read_h5ad(data_root / f"scenario{scenario}/data.h5ad")
            candidates = {
                "Raw": log_cpm(adata.layers["counts"]),
                "counts_no_batch": log_cpm(adata.layers["counts_no_batch"]),
            }
            for name, expression in candidates.items():
                _, _, _, metric = de_statistics(expression, adata)
                rows.append({"seed": seed, "scenario": scenario, "variant": name, **metric})
            del adata, candidates
    result = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(result.pivot(index=["seed", "scenario"], columns="variant", values="f1").to_string(float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
