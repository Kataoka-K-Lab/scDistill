"""Test multiplicative batch translation on the decoder's CPM simplex.

The decoder predicts a composition (rho) whose entries sum to one. This patch
transfers the decoder's target/source batch fold change onto the observed CPM
composition, then closes the simplex. It preserves each gene's observed
relative residual instead of replacing expression with a decoder mean.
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
    evaluate_expression,
)

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(parents=True, exist_ok=True)
ALPHAS = (0.05, 0.125, 0.25, 0.5, 0.75, 1.0)
EPS = 1e-3


def close_simplex(cpm: np.ndarray) -> np.ndarray:
    cpm = np.maximum(cpm, 0)
    total = cpm.sum(axis=1, keepdims=True)
    return np.divide(cpm * 1e6, total, out=np.zeros_like(cpm), where=total > 0)


def main():
    from scdistill import Distiller

    rows = []
    for scenario in range(1, 17):
        directory = SCENARIO7 if scenario == 7 else SIM / f"scenario{scenario}"
        adata = sc.read_h5ad(directory / "data.h5ad")
        raw = log_cpm(adata.layers["counts"])
        raw_cpm = np.maximum(np.exp2(raw.astype(np.float64)) - 1, 0)
        model = Distiller.load(
            str(MODELS / f"scenario{scenario}" / "scdistill" / "model"),
            adata=adata,
        )
        codes = np.asarray(model._batch_labels, dtype=np.int64)
        decoded_by_batch = []
        for batch in range(int(codes.max()) + 1):
            pred = decode_log_expression(
                model, np.full(len(codes), batch, dtype=np.int64)
            )
            decoded_by_batch.append(
                np.maximum(np.exp2(pred.astype(np.float64)) - 1, 0)
            )
        source_cpm = np.stack(decoded_by_batch, axis=0)[codes, np.arange(len(codes))]
        neutral_cpm = np.mean(decoded_by_batch, axis=0)

        targets = {
            "batch0": decoded_by_batch[0],
            "neutral": np.broadcast_to(neutral_cpm, source_cpm.shape),
        }
        for target_name, target_cpm in targets.items():
            fold_change = (target_cpm + EPS) / (source_cpm + EPS)
            for alpha in ALPHAS:
                corrected_cpm = close_simplex(raw_cpm * np.power(fold_change, alpha))
                corrected = np.log2(corrected_cpm + 1).astype(np.float32)
                row = evaluate_expression(
                    scenario,
                    f"ratio_{target_name}_alpha_{alpha:g}",
                    corrected,
                    log_cpm(adata.layers["counts_no_batch"]),
                    adata,
                )
                rows.append(row)

        del adata, raw, raw_cpm, model, codes, decoded_by_batch
        del source_cpm, neutral_cpm, targets, fold_change, corrected_cpm
        gc.collect()

    result = pd.DataFrame(rows)
    result.to_csv(OUT / "compositional_ratio_patch_by_scenario.csv", index=False)
    raw = pd.read_csv(OUT / "residual_preservation_by_scenario.csv")
    raw = raw[raw.variant == "Raw"].set_index("scenario").f1
    result["raw_f1"] = result.scenario.map(raw)
    result["f1_delta_vs_raw"] = result.f1 - result.raw_f1
    result.to_csv(OUT / "compositional_ratio_patch_by_scenario.csv", index=False)
    print(result.groupby("variant", sort=False).agg(
        mean_f1=("f1", "mean"), wins_vs_raw=("f1_delta_vs_raw", lambda x: int((x > 0).sum())),
        minimum_gain=("f1_delta_vs_raw", "min"),
    ).to_string(float_format=lambda x: f"{x:.3f}"))
    print("Best fixed alpha by target, selected on mean F1 only:")
    for target in ("batch0", "neutral"):
        sub = result[result.variant.str.startswith(f"ratio_{target}_")]
        best = sub.groupby("variant").f1.mean().sort_values(ascending=False).head(1)
        row = result[result.variant == best.index[0]]
        print(f"{best.index[0]} mean_F1={best.iloc[0]:.3f}; "
              f"wins={(row.f1_delta_vs_raw > 0).sum()}/16")


if __name__ == "__main__":
    main()
