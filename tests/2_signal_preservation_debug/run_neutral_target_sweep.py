"""Fine-dose oracle diagnostic for the neutral batch target on failing cases."""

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
    simplex_normalize_log_cpm, de_statistics,
)

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(parents=True, exist_ok=True)
SCENARIOS = (11, 13, 14, 16)
ALPHAS = np.round(np.linspace(0, 1, 41), 3)


def main():
    from scdistill import Distiller

    rows = []
    for scenario in SCENARIOS:
        adata = sc.read_h5ad(SIM / f"scenario{scenario}" / "data.h5ad")
        model = Distiller.load(str(MODELS / f"scenario{scenario}" / "scdistill" / "model"), adata=adata)
        codes = np.asarray(model._batch_labels, dtype=np.int64)
        raw = log_cpm(adata.layers["counts"])
        actual = decode_log_expression(model, codes)
        batch_profiles = []
        for batch in range(int(codes.max()) + 1):
            x = decode_log_expression(model, np.full(len(codes), batch, dtype=np.int64))
            batch_profiles.append(np.maximum(np.exp2(x.astype(np.float64)) - 1, 0))
        neutral = np.log2(np.mean(batch_profiles, axis=0) + 1).astype(np.float32)
        delta = neutral - actual
        for alpha in ALPHAS:
            add = (raw + alpha * delta).astype(np.float32)
            simplex = simplex_normalize_log_cpm(add)
            for mode, x in (("log_add", add), ("simplex", simplex)):
                _, _, _, metrics = de_statistics(x, adata)
                rows.append({"scenario": scenario, "mode": mode,
                             "alpha": alpha, **metrics})
        del adata, model, codes, raw, actual, batch_profiles, neutral, delta
        gc.collect()
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "neutral_target_dose_sweep.csv", index=False)
    for scenario in SCENARIOS:
        part = result[result.scenario == scenario]
        raw = part[part.alpha == 0].f1.iloc[0]
        print(f"scenario={scenario} Raw={raw:.3f}")
        for mode, group in part.groupby("mode"):
            best = group.loc[group.f1.idxmax()]
            print(f"  {mode}: oracle best={best.f1:.3f} alpha={best.alpha:.3f} "
                  f"strict_win={best.f1 > raw}")


if __name__ == "__main__":
    main()
