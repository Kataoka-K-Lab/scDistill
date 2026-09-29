"""Oracle diagnostic sweep of correction dose on the four failing scenarios.

The sweep uses ground-truth F1 only to describe the upper bound of this
one-dimensional patch family. No selected dose is proposed for deployment;
choosing it from these labels would be leakage.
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
    SIM, SCENARIO7, MODELS, log_cpm, decode_log_expression, de_statistics,
    condition_centered_delta,
)

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(parents=True, exist_ok=True)
SCENARIOS = (11, 13, 14, 16)
ALPHAS = np.round(np.linspace(0, 1, 41), 3)


def main():
    from scdistill import Distiller

    rows = []
    for scenario in SCENARIOS:
        directory = SCENARIO7 if scenario == 7 else SIM / f"scenario{scenario}"
        adata = sc.read_h5ad(directory / "data.h5ad")
        model = Distiller.load(str(MODELS / f"scenario{scenario}" / "scdistill" / "model"), adata=adata)
        raw = log_cpm(adata.layers["counts"])
        batch_codes = np.asarray(model._batch_labels, dtype=np.int64)
        actual = decode_log_expression(model, batch_codes)
        target = decode_log_expression(model, np.zeros(len(batch_codes), dtype=np.int64))
        delta = target - actual
        centered = condition_centered_delta(delta, adata)
        for mode, candidate_delta in (("dose", delta), ("condition_centered", centered)):
            for alpha in ALPHAS:
                candidate = (raw + alpha * candidate_delta).astype(np.float32)
                _, _, _, metrics = de_statistics(candidate, adata)
                rows.append({"scenario": scenario, "mode": mode,
                             "alpha": alpha, **metrics})
        del adata, model, raw, actual, target, delta, centered
        gc.collect()
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "model_dose_sweep.csv", index=False)
    raw = result[(result["alpha"] == 0) & (result["mode"] == "dose")].set_index("scenario").f1
    for (scenario, mode), group in result.groupby(["scenario", "mode"]):
        best = group.loc[group.f1.idxmax()]
        print(f"scenario={scenario} mode={mode} raw={raw[scenario]:.3f} "
              f"oracle_best={best.f1:.3f} at alpha={best.alpha:.3f} "
              f"strict_win={best.f1 > raw[scenario]}")


if __name__ == "__main__":
    main()
