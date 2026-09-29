"""Fine-dose sensitivity for the variance-floor diagnostic in failure cases."""

from __future__ import annotations

import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_residual_preservation import (  # noqa: E402
    SIM, MODELS, log_cpm, decode_log_expression,
)
from run_variance_floor_patch import student_metrics  # noqa: E402

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(parents=True, exist_ok=True)
SCENARIOS = (11, 13, 14, 16)
ALPHAS = np.round(np.linspace(0, 0.5, 21), 3)


def main():
    from scdistill import Distiller

    rows = []
    for scenario in SCENARIOS:
        adata = sc.read_h5ad(SIM / f"scenario{scenario}" / "data.h5ad")
        raw = log_cpm(adata.layers["counts"])
        model = Distiller.load(str(MODELS / f"scenario{scenario}" / "scdistill" / "model"), adata=adata)
        codes = np.asarray(model._batch_labels, dtype=np.int64)
        actual = decode_log_expression(model, codes)
        target = decode_log_expression(model, np.zeros(len(codes), dtype=np.int64))
        delta = target - actual
        for alpha in ALPHAS:
            corrected = (raw + alpha * delta).astype(np.float32)
            for floor in (False, True):
                _, _, _, metric = student_metrics(corrected, raw, adata, floor)
                rows.append({"scenario": scenario, "alpha": alpha,
                             "mode": "variance_floor" if floor else "ordinary",
                             **metric})
        del adata, model, raw, actual, target, delta, corrected
        gc.collect()
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "variance_floor_dose_sweep.csv", index=False)
    for scenario in SCENARIOS:
        group = result[result.scenario == scenario]
        raw = group[group.alpha == 0].f1.iloc[0]
        print(f"scenario={scenario} Raw={raw:.3f}")
        for mode, part in group.groupby("mode"):
            best = part.loc[part.f1.idxmax()]
            print(f"  {mode}: oracle best={best.f1:.3f} alpha={best.alpha:.3f} "
                  f"win={best.f1 > raw}")


if __name__ == "__main__":
    main()
