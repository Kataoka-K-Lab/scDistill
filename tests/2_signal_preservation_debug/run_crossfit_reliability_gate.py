"""Leave one independent sample out when estimating residual reliability gates.

Each held-out sample is corrected with a gene-wise condition-residual gate
estimated from all other sample profiles. This tests whether the reliability
gate's gains survive without using the held-out sample to estimate its own
correction confidence.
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
from run_gene_reliability_residual_gate import (  # noqa: E402
    profiles_by_sample, reliability_gate,
)

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(parents=True, exist_ok=True)
TAUS = (0.5, 1.0, 2.0, 4.0, 8.0)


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
        actual = decode_log_expression(model, codes)
        batch_profiles = []
        for batch in range(int(codes.max()) + 1):
            decoded = decode_log_expression(
                model, np.full(len(codes), batch, dtype=np.int64)
            )
            batch_profiles.append(np.maximum(np.exp2(decoded.astype(np.float64)) - 1, 0))
        neutral = np.log2(np.mean(batch_profiles, axis=0) + 1).astype(np.float32)
        residual = raw - actual
        sample_obs, residual_profiles = profiles_by_sample(residual, adata)
        sample_ids = sample_obs["sample"].astype(str).to_numpy()
        obs_sample_ids = adata.obs["sample"].astype(str).to_numpy()
        n_samples = len(sample_ids)

        for tau in TAUS:
            corrected = np.empty_like(raw, dtype=np.float32)
            for heldout in range(n_samples):
                train = np.arange(n_samples) != heldout
                gate, _ = reliability_gate(
                    residual_profiles[train],
                    sample_obs.iloc[np.flatnonzero(train)].reset_index(drop=True),
                    tau,
                )
                mask = obs_sample_ids == sample_ids[heldout]
                corrected[mask] = (
                    neutral[mask]
                    + residual[mask] * gate[None, :].astype(np.float32)
                )

            result = evaluate_expression(
                scenario,
                f"crossfit_reliable_residual_tau_{tau:g}",
                corrected,
                log_cpm(adata.layers["counts_no_batch"]),
                adata,
            )
            result["n_samples"] = n_samples
            rows.append(result)

        del adata, model, raw, codes, actual, batch_profiles, neutral
        del residual, sample_obs, residual_profiles, corrected
        gc.collect()

    result = pd.DataFrame(rows)
    result.to_csv(OUT / "crossfit_reliability_gate_by_scenario.csv", index=False)
    previous = pd.read_csv(OUT / "gene_reliability_residual_gate_by_scenario.csv")
    previous = previous[previous.variant.str.endswith("tau_8")].set_index("scenario")
    raw = pd.read_csv(OUT / "residual_preservation_by_scenario.csv")
    raw = raw[raw.variant == "Raw"].set_index("scenario")
    chosen = result[result.variant.str.endswith("tau_8")].set_index("scenario")
    comparison = pd.DataFrame({
        "raw_f1": raw.f1,
        "in_sample_gate_f1": previous.f1,
        "crossfit_gate_f1": chosen.f1,
    })
    comparison["crossfit_delta_vs_raw"] = comparison.crossfit_gate_f1 - comparison.raw_f1
    comparison.to_csv(OUT / "crossfit_reliability_gate_tau8_comparison.csv")
    print("LOSO reliability gate by tau:")
    print(result.groupby("variant", sort=False).agg(
        mean_f1=("f1", "mean"), mean_precision=("precision", "mean"),
        mean_recall=("recall", "mean"), scenarios=("scenario", "nunique"),
    ).to_string(float_format=lambda x: f"{x:.3f}"))
    wins = int((comparison.crossfit_gate_f1 > comparison.raw_f1).sum())
    print(f"tau=8 LOSO strict wins vs Raw: {wins}/16")
    print(comparison.to_string(float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
