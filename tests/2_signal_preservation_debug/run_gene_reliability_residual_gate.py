"""Gate the gene-space decoder residual by sample-replicated condition signal.

The decoder provides a low-rank, batch-neutral mean. The raw-minus-decoder
residual contains both biology omitted by that low-rank mean and sampling
noise. For each gene, estimate the residual condition coefficient and its
standard error across independent samples (controlling additive batch), then
retain a reliability-weighted residual. DE truth labels are used only for
scoring, never to form the gate.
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
TAUS = (0.5, 1.0, 2.0, 4.0, 8.0)


def profiles_by_sample(expression: np.ndarray, adata):
    obs = adata.obs
    samples = obs["sample"].astype(str).to_numpy()
    rows, profiles = [], []
    for sample in pd.unique(samples):
        mask = samples == sample
        row = {k: str(obs[k].astype(str).to_numpy()[np.flatnonzero(mask)[0]])
               for k in ("condition", "batch", "age_group") if k in obs}
        row["sample"] = sample
        rows.append(row)
        profiles.append(expression[mask].mean(axis=0))
    return pd.DataFrame(rows), np.stack(profiles)


def reliability_gate(residual_profiles: np.ndarray, sample_obs: pd.DataFrame,
                     tau: float):
    conditions = sample_obs["condition"].astype(str).to_numpy()
    condition_levels = sorted(np.unique(conditions))
    if len(condition_levels) != 2:
        return np.ones(residual_profiles.shape[1], dtype=np.float64), np.nan
    batches = sample_obs["batch"].astype(str).to_numpy()
    batch_levels = sorted(np.unique(batches))
    columns = [np.ones(len(sample_obs), dtype=np.float64)]
    names = ["intercept"]
    condition_indicator = (conditions == condition_levels[1]).astype(np.float64)
    columns.append(condition_indicator)
    names.append("condition")
    for batch in batch_levels[1:]:
        columns.append((batches == batch).astype(np.float64))
        names.append(f"batch={batch}")
    X = np.stack(columns, axis=1)
    y = residual_profiles.astype(np.float64)
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    fitted = X @ beta
    errors = y - fitted
    rank = np.linalg.matrix_rank(X)
    dof = max(1, len(sample_obs) - rank)
    sigma2 = np.sum(errors ** 2, axis=0) / dof
    cov = np.linalg.pinv(X.T @ X)
    j = names.index("condition")
    se2 = np.maximum(cov[j, j] * sigma2, 0)
    signal2 = beta[j] ** 2
    gate = signal2 / (signal2 + tau * se2 + 1e-12)
    return np.clip(gate, 0, 1), float(np.mean(gate))


def main():
    from scdistill import Distiller

    rows, genes = [], []
    for scenario in range(1, 17):
        directory = SCENARIO7 if scenario == 7 else SIM / f"scenario{scenario}"
        adata = sc.read_h5ad(directory / "data.h5ad")
        raw = log_cpm(adata.layers["counts"])
        model = Distiller.load(str(MODELS / f"scenario{scenario}" / "scdistill" / "model"), adata=adata)
        codes = np.asarray(model._batch_labels, dtype=np.int64)
        actual = decode_log_expression(model, codes)
        batch_profiles = []
        for batch in range(int(codes.max()) + 1):
            log_profile = decode_log_expression(
                model, np.full(len(codes), batch, dtype=np.int64)
            )
            batch_profiles.append(np.maximum(np.exp2(log_profile.astype(np.float64)) - 1, 0))
        neutral_cpm = np.mean(batch_profiles, axis=0)
        neutral = np.log2(neutral_cpm + 1).astype(np.float32)
        residual = raw - actual
        sample_obs, residual_profiles = profiles_by_sample(residual, adata)
        for tau in TAUS:
            gate, mean_gate = reliability_gate(residual_profiles, sample_obs, tau)
            expression = neutral + residual * gate[None, :].astype(np.float32)
            variant = f"reliable_residual_tau_{tau:g}"
            row = evaluate_expression(scenario, variant, expression.astype(np.float32),
                                      log_cpm(adata.layers["counts_no_batch"]), adata)
            row["mean_gene_gate"] = mean_gate
            row["mean_de_gene_gate"] = float(gate[adata.var["is_de_gene"].to_numpy(bool)].mean())
            row["mean_null_gene_gate"] = float(gate[~adata.var["is_de_gene"].to_numpy(bool)].mean())
            rows.append(row)
            genes.append(pd.DataFrame({
                "scenario": scenario, "variant": variant,
                "gene": adata.var_names.astype(str),
                "truth": adata.var["is_de_gene"].to_numpy(bool),
                "gate": gate,
            }))
        del adata, model, raw, actual, batch_profiles, neutral_cpm, neutral, residual, residual_profiles
        gc.collect()
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "gene_reliability_residual_gate_by_scenario.csv", index=False)
    pd.concat(genes, ignore_index=True).to_csv(
        OUT / "gene_reliability_residual_gate_weights.csv.gz",
        index=False, compression="gzip",
    )
    print(result.groupby("variant", sort=False).agg(
        mean_f1=("f1", "mean"), mean_precision=("precision", "mean"),
        mean_recall=("recall", "mean"), mean_gate=("mean_gene_gate", "mean"),
        mean_de_gate=("mean_de_gene_gate", "mean"),
        mean_null_gate=("mean_null_gene_gate", "mean"),
    ).to_string(float_format=lambda x: f"{x:.3f}"))
    raw_f1 = pd.read_csv(OUT / "residual_preservation_by_scenario.csv")
    raw_f1 = raw_f1[raw_f1.variant == "Raw"].set_index("scenario").f1
    for variant in result.variant.unique():
        values = result[result.variant == variant].set_index("scenario").f1
        print(f"{variant}: wins={(values > raw_f1).sum()}/16; "
              f"nonwins={[s for s in raw_f1.index if values[s] <= raw_f1[s]]}")


if __name__ == "__main__":
    main()
