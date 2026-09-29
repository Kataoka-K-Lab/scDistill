"""Probe low-baseline scenario 7 under count-scale pseudobulk DE."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_residual_preservation import (  # noqa: E402
    MODELS, SCENARIO7, decode_log_expression, log_cpm,
    simplex_normalize_log_cpm,
)
from run_gene_reliability_residual_gate import (  # noqa: E402
    profiles_by_sample, reliability_gate,
)
from validate_heldout_seed import pseudobulk_expected_count_metrics  # noqa: E402


def main() -> None:
    from scdistill import Distiller

    adata = sc.read_h5ad(SCENARIO7 / "data.h5ad")
    model = Distiller.load(str(MODELS / "scenario7/scdistill/model"), adata=adata)
    raw = log_cpm(adata.layers["counts"])
    codes = np.asarray(model._batch_labels, dtype=np.int64)
    actual = decode_log_expression(model, codes)
    decoded = []
    for batch in range(int(codes.max()) + 1):
        expression = decode_log_expression(
            model, np.full(len(codes), batch, dtype=np.int64)
        )
        decoded.append(np.maximum(np.exp2(expression.astype(np.float64)) - 1, 0))
    neutral = np.log2(np.mean(decoded, axis=0) + 1).astype(np.float32)
    delta = neutral - actual

    candidates = {"Raw": raw, "current_direct": model.corrected_expression(target_batch=0)}
    for alpha in np.round(np.arange(0.025, 1.001, 0.025), 3):
        candidates[f"neutral_simplex_{alpha:g}"] = simplex_normalize_log_cpm(
            raw + alpha * delta
        )

    residual = raw - actual
    meta, residual_profiles = profiles_by_sample(residual, adata)
    for tau in (0.5, 1, 2, 4, 8, 16, 32):
        gate, _ = reliability_gate(residual_profiles, meta, tau)
        candidates[f"residual_reliability_tau{tau:g}"] = (
            neutral + residual * gate[None, :].astype(np.float32)
        )
        candidates[f"protect_condition_signal_tau{tau:g}"] = simplex_normalize_log_cpm(
            raw + delta * (1 - gate[None, :].astype(np.float32))
        )

    rows = []
    for name, expression in candidates.items():
        row = {"scenario": 7, "variant": name}
        row.update(pseudobulk_expected_count_metrics(
            expression, adata, name, scenario=7, seed=42
        ))
        rows.append(row)
    result = pd.DataFrame(rows)
    output = Path(__file__).resolve().parent / "output/scenario7_pseudobulk_variants.csv"
    result.to_csv(output, index=False)
    print(result.sort_values("pseudobulk_wilcoxon_f1", ascending=False).to_string(
        index=False, float_format=lambda x: f"{x:.3f}"
    ))
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
