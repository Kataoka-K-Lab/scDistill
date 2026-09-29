"""Test a reference batch averaged over the trained batches.

The default correction targets batch 0, so the output can depend on an
arbitrary reference category. This diagnostic replaces that target with the
per-cell mean decoded CPM profile over every trained batch, then retains the
observed gene-space residual and optionally restores the CPM simplex.
"""

from __future__ import annotations

import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_residual_preservation import (  # noqa: E402
    SIM, SCENARIO7, MODELS, log_cpm, decode_log_expression,
    simplex_normalize_log_cpm, de_statistics, evaluate_expression,
)

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(parents=True, exist_ok=True)
ALPHAS = (0.1, 0.25, 0.5, 0.75, 1.0)


def main():
    from scdistill import Distiller

    rows = []
    for scenario in range(1, 17):
        directory = SCENARIO7 if scenario == 7 else SIM / f"scenario{scenario}"
        adata = sc.read_h5ad(directory / "data.h5ad")
        model = Distiller.load(str(MODELS / f"scenario{scenario}" / "scdistill" / "model"), adata=adata)
        codes = np.asarray(model._batch_labels, dtype=np.int64)
        raw = log_cpm(adata.layers["counts"])
        reference = log_cpm(adata.layers["counts_no_batch"])
        rows.append(evaluate_expression(scenario, "Raw", raw, reference, adata))
        actual = decode_log_expression(model, codes)
        n_batches = int(codes.max()) + 1
        predicted_cpm = []
        for batch in range(n_batches):
            log_profile = decode_log_expression(
                model, np.full(len(codes), batch, dtype=np.int64)
            )
            predicted_cpm.append(np.maximum(np.exp2(log_profile.astype(np.float64)) - 1, 0))
        neutral_cpm = np.mean(predicted_cpm, axis=0)
        neutral = np.log2(neutral_cpm + 1).astype(np.float32)
        delta = neutral - actual
        for alpha in ALPHAS:
            unnormalized = raw + alpha * delta
            normalized = simplex_normalize_log_cpm(unnormalized)
            for name, expression in (("neutral_log_add", unnormalized),
                                     ("neutral_simplex", normalized)):
                rows.append(evaluate_expression(scenario, f"{name}_{alpha:g}",
                                                expression.astype(np.float32),
                                                reference, adata))
        del adata, model, codes, raw, reference, actual, predicted_cpm, neutral_cpm, neutral, delta
        gc.collect()
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "neutral_batch_target_by_scenario.csv", index=False)
    print(frame.groupby("variant", sort=False).agg(
        mean_f1=("f1", "mean"), mean_precision=("precision", "mean"),
        mean_recall=("recall", "mean"),
        mean_counterfactual_rmse=("counterfactual_rmse_all", "mean"),
    ).to_string(float_format=lambda x: f"{x:.3f}"))
    raw_f1 = frame[frame.variant == "Raw"].set_index("scenario").f1
    for variant in frame.variant.unique():
        if variant != "Raw":
            v = frame[frame.variant == variant].set_index("scenario").f1
            print(f"{variant}: wins vs Raw={(v > raw_f1).sum()}/16")


if __name__ == "__main__":
    main()
