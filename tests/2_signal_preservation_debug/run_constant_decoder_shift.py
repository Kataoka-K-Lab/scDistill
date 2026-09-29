"""Replace cell-specific decoder translation by a batch-specific gene offset.

The simulator injects one gene-wise multiplicative factor per batch, so its
batch effect does not vary cell by cell. The current nonlinear decoder can
nevertheless predict a different batch delta for each latent vector. This
diagnostic averages the decoded delta within each observed batch, then applies
that fixed offset to the observed matrix. It tests whether biology-dependent
variation in the decoder's batch contrast is a source of DE signal loss.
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
    simplex_normalize_log_cpm, evaluate_expression,
)

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(parents=True, exist_ok=True)
ALPHAS = (0.05, 0.125, 0.25, 0.5, 0.75, 1.0)


def main():
    from scdistill import Distiller

    rows = []
    for scenario in range(1, 17):
        directory = SCENARIO7 if scenario == 7 else SIM / f"scenario{scenario}"
        adata = sc.read_h5ad(directory / "data.h5ad")
        raw = log_cpm(adata.layers["counts"])
        model = Distiller.load(
            str(MODELS / f"scenario{scenario}" / "scdistill" / "model"),
            adata=adata,
        )
        codes = np.asarray(model._batch_labels, dtype=np.int64)
        source = decode_log_expression(model, codes).astype(np.float64)
        deltas_by_target = {}
        for target in (0, "neutral"):
            if target == "neutral":
                predictions = []
                for batch in range(int(codes.max()) + 1):
                    pred = decode_log_expression(
                        model, np.full(len(codes), batch, dtype=np.int64)
                    )
                    predictions.append(np.maximum(np.exp2(pred.astype(np.float64)) - 1, 0))
                neutral = np.log2(np.mean(predictions, axis=0) + 1)
                target_values = neutral
            else:
                target_values = decode_log_expression(
                    model, np.full(len(codes), target, dtype=np.int64)
                )
            cell_delta = target_values.astype(np.float64) - source
            fixed_delta = {}
            for batch in np.unique(codes):
                mask = codes == batch
                fixed_delta[int(batch)] = cell_delta[mask].mean(axis=0).astype(np.float32)
            deltas_by_target[str(target)] = (cell_delta, fixed_delta)

        for target_name, (cell_delta, fixed_delta) in deltas_by_target.items():
            constant = np.stack([fixed_delta[int(batch)] for batch in codes])
            for alpha in ALPHAS:
                for simplex in (False, True):
                    corrected = (raw + alpha * constant).astype(np.float32)
                    if simplex:
                        corrected = simplex_normalize_log_cpm(corrected)
                    row = evaluate_expression(
                        scenario,
                        f"constant_{target_name}_a{alpha:g}_simplex{int(simplex)}",
                        corrected,
                        log_cpm(adata.layers["counts_no_batch"]),
                        adata,
                    )
                    row["mean_within_batch_delta_sd"] = float(np.mean([
                        cell_delta[codes == batch].std(axis=0).mean()
                        for batch in np.unique(codes)
                    ]))
                    rows.append(row)

        del adata, raw, model, codes, source, deltas_by_target
        gc.collect()

    result = pd.DataFrame(rows)
    raw = pd.read_csv(OUT / "residual_preservation_by_scenario.csv")
    raw = raw[raw.variant == "Raw"].set_index("scenario").f1
    result["raw_f1"] = result.scenario.map(raw)
    result["f1_delta_vs_raw"] = result.f1 - result.raw_f1
    result.to_csv(OUT / "constant_decoder_shift_by_scenario.csv", index=False)
    summary = result.groupby("variant", sort=False).agg(
        mean_f1=("f1", "mean"), wins_vs_raw=("f1_delta_vs_raw", lambda x: int((x > 0).sum())),
        minimum_gain=("f1_delta_vs_raw", "min"),
    ).sort_values("mean_f1", ascending=False)
    print(summary.head(16).to_string(float_format=lambda x: f"{x:.3f}"))
    best = summary.index[0]
    print(f"Best fixed variant: {best}")
    print(result[result.variant == best][["scenario", "f1", "raw_f1", "f1_delta_vs_raw"]]
          .to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
