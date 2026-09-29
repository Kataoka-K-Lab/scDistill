"""Score saved seed-42 models with raw and median-centered DE endpoints."""

from __future__ import annotations

import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_residual_preservation import (  # noqa: E402
    MODELS, OUT, decode_log_expression, load_scenario, log_cpm,
    de_statistics, simplex_normalize_log_cpm,
)
from validate_heldout_seed import (  # noqa: E402
    adaptive_v2_frozen, median_centered_de_metrics,
)
from run_pseudobulk_sizefactor_diagnostic import (  # noqa: E402
    median_ratio_size_factors, sample_sums, score as score_pseudobulk,
)


def pseudobulk_expected_count_metrics(expression, adata, variant, scenario):
    """Retain observed depth while applying a corrected CPM composition."""
    raw_counts = adata.layers["counts"]
    library_size = np.asarray(raw_counts.sum(axis=1)).reshape(-1).astype(float)
    corrected_cpm = np.maximum(np.exp2(np.asarray(expression, dtype=float)) - 1, 0)
    expected_counts = corrected_cpm * library_size[:, None] / 1e6
    sums, groups = sample_sums(expected_counts, adata.obs)
    size_factors = median_ratio_size_factors(sums)
    normalized = np.log2(sums / size_factors[:, None] + 1)
    truth = adata.var["is_de_gene"].to_numpy(bool)
    rows = {}
    for test in ("student_t", "wilcoxon"):
        metrics = score_pseudobulk(normalized, groups, truth, test, variant,
                                   seed=42, scenario=scenario)
        rows[f"pseudobulk_{test}_f1"] = metrics["f1"]
        rows[f"pseudobulk_{test}_precision"] = metrics["precision"]
        rows[f"pseudobulk_{test}_recall"] = metrics["recall"]
    return rows


def main() -> None:
    from scdistill import Distiller

    rows = []
    for scenario in range(1, 17):
        print(f"Scoring scenario {scenario}", flush=True)
        adata = load_scenario(scenario)
        model = Distiller.load(
            str(MODELS / f"scenario{scenario}" / "scdistill" / "model"),
            adata=adata,
        )
        raw = log_cpm(adata.layers["counts"])
        codes = np.asarray(model._batch_labels, dtype=np.int64)
        direct = model.corrected_expression(target_batch=0)
        actual = decode_log_expression(model, codes)
        batch_predictions = []
        for batch in range(int(codes.max()) + 1):
            decoded = decode_log_expression(model, np.full(len(codes), batch, dtype=np.int64))
            batch_predictions.append(np.maximum(np.exp2(decoded.astype(np.float64)) - 1, 0))
        neutral_cpm = np.mean(batch_predictions, axis=0)
        neutral = np.log2(neutral_cpm + 1).astype(np.float32)
        adaptive_v2, adaptive_name, _ = adaptive_v2_frozen(raw, adata, actual, neutral)
        if adaptive_name == "neutral_simplex_0.75_lowbaseline":
            adaptive_v3 = simplex_normalize_log_cpm(
                raw + 0.5 * (neutral - actual)
            )
            adaptive_v3_name = "neutral_simplex_0.5_lowbaseline"
        else:
            adaptive_v3, adaptive_v3_name = adaptive_v2, adaptive_name
        candidates = (("Raw", raw), ("current_direct_target0", direct),
                      (f"adaptive_v2_{adaptive_name}", adaptive_v2),
                      (f"adaptive_v3_{adaptive_v3_name}", adaptive_v3))
        for name, expression in candidates:
            _, _, _, metrics = de_statistics(expression, adata)
            rows.append({"scenario": scenario, "variant": name, **metrics,
                         **median_centered_de_metrics(expression, adata),
                         **pseudobulk_expected_count_metrics(
                             expression, adata, name, scenario
                         )})
        del adata, model, raw, direct, actual, batch_predictions, neutral_cpm, neutral
        gc.collect()

    result = pd.DataFrame(rows)
    path = OUT / "seed42_direct_median_centered.csv"
    result.to_csv(path, index=False)
    pivot = result.pivot(index="scenario", columns="variant",
                         values="median_centered_f1")
    pivot["median_centered_delta"] = (
        pivot["current_direct_target0"] - pivot["Raw"]
    )
    print(pivot.to_string(float_format=lambda x: f"{x:.3f}"))
    print(f"wins: {(pivot.median_centered_delta > 0).sum()}/16; "
          f"mean delta={pivot.median_centered_delta.mean():.3f}")
    print(f"saved: {path}")


if __name__ == "__main__":
    main()
