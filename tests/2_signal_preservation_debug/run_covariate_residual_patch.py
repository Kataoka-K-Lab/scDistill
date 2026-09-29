"""Test a simple batch-residual correction anchored to observed expression.

This is a diagnostic bound, not a proposal to use condition labels to erase
condition effects. It asks whether the poor cases are due to the decoder's
gene-space prediction or whether any batch correction harms an already strong
Raw DE estimate. The model is additive logCPM ~ biology covariates + batch;
the patch keeps the observed gene residual and shifts only the fitted batch
component to reference batch 0.
"""

from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc

from run_residual_preservation import (
    SIM, SCENARIO7, log_cpm, de_statistics, evaluate_expression,
    condition_centered_delta,
)

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(parents=True, exist_ok=True)


def design_matrix(obs: pd.DataFrame, batch_key: str, reference: str, interactions: bool):
    pieces = [np.ones((len(obs), 1), dtype=np.float64)]
    names = ["intercept"]
    batch = obs[batch_key].astype(str)
    batch_levels = [reference] + sorted(set(batch) - {reference})
    for key in ["condition", "celltype", "age_group"]:
        if key not in obs:
            continue
        values = obs[key].astype(str)
        levels = sorted(values.unique())
        for level in levels[1:]:
            pieces.append((values.to_numpy() == level).astype(np.float64)[:, None])
            names.append(f"{key}={level}")
    bio_columns = []
    for key in ["condition", "celltype", "age_group"]:
        if key not in obs:
            continue
        values = obs[key].astype(str)
        levels = sorted(values.unique())
        for level in levels[1:]:
            bio_columns.append((key, level, (values.to_numpy() == level).astype(np.float64)))
    batch_column_names = {}
    for level in batch_levels[1:]:
        pieces.append((batch.to_numpy() == level).astype(np.float64)[:, None])
        names.append(f"batch={level}")
        batch_column_names[(level, None, None)] = names[-1]
        if interactions:
            for key, bio_level, indicator in bio_columns:
                pieces.append(((batch.to_numpy() == level) * indicator).astype(np.float64)[:, None])
                names.append(f"batch={level}:{key}={bio_level}")
                batch_column_names[(level, key, bio_level)] = names[-1]
    return np.concatenate(pieces, axis=1), names, batch_levels, batch_column_names, bio_columns


def main():
    summaries = []
    genes = []
    for scenario in range(1, 17):
        directory = SCENARIO7 if scenario == 7 else SIM / f"scenario{scenario}"
        adata = sc.read_h5ad(directory / "data.h5ad")
        raw = log_cpm(adata.layers["counts"])
        reference = log_cpm(adata.layers["counts_no_batch"])
        batch = adata.obs["batch"].astype(str)
        # Keep correction on a fixed reference level for consistency with the
        # trained model's category order, which puts the first category at 0.
        ref_batch = str(pd.Categorical(batch).categories[0])
        for interactions in [False, True]:
            X, names, batch_levels, batch_column_names, bio_columns = design_matrix(
                adata.obs, "batch", ref_batch, interactions
            )
        # Least squares is calculated over all genes at once. The design has
        # only a handful of columns compared with the expression matrix.
            coef = np.linalg.lstsq(X, raw.astype(np.float64), rcond=None)[0]
            # In reference coding, target batch 0 has no fitted batch term.
            # For interactions, the fitted offset depends on the biology stratum.
            obs_batch_values = batch.to_numpy()
            observed_effect = np.zeros_like(raw, dtype=np.float64)
            for level in batch_levels[1:]:
                mask = obs_batch_values == level
                if not mask.any():
                    continue
                effect = np.broadcast_to(
                    coef[names.index(batch_column_names[(level, None, None)])],
                    (int(mask.sum()), raw.shape[1]),
                ).copy()
                if interactions:
                    for key, bio_level, indicator in bio_columns:
                        if indicator[mask].any():
                            effect += (indicator[mask, None] *
                                       coef[names.index(batch_column_names[(level, key, bio_level)])][None, :])
                observed_effect[mask] = effect
            shift = -observed_effect
            suffix = "interact" if interactions else "additive"
            for alpha in [0.25, 0.5, 0.75, 1.0]:
                corrected = np.maximum(raw + alpha * shift, 0).astype(np.float32)
                variant = f"observed_batch_{suffix}_{alpha:g}"
                summaries.append(evaluate_expression(scenario, variant, corrected,
                                                     reference, adata))
                effect, pval, qval, _ = de_statistics(corrected, adata)
                genes.append(pd.DataFrame({
                    "scenario": scenario, "variant": variant,
                    "gene": adata.var_names.astype(str),
                    "truth": adata.var["is_de_gene"].to_numpy(bool),
                    "effect": effect, "pval": pval, "fdr": qval,
                }))
                centered_shift = condition_centered_delta(shift.astype(np.float32), adata)
                centered = (raw + alpha * centered_shift).astype(np.float32)
                centered_variant = f"observed_batch_{suffix}_condition_centered_{alpha:g}"
                summaries.append(evaluate_expression(scenario, centered_variant,
                                                     centered, reference, adata))
                effect, pval, qval, _ = de_statistics(centered, adata)
                genes.append(pd.DataFrame({
                    "scenario": scenario, "variant": centered_variant,
                    "gene": adata.var_names.astype(str),
                    "truth": adata.var["is_de_gene"].to_numpy(bool),
                    "effect": effect, "pval": pval, "fdr": qval,
                }))
        del adata, raw, reference, X, coef, shift
        gc.collect()
    pd.DataFrame(summaries).to_csv(OUT / "observed_batch_regression_by_scenario.csv", index=False)
    gene_frame = pd.concat(genes, ignore_index=True)
    gene_frame.to_csv(OUT / "observed_batch_regression_gene_effects.csv.gz",
                      index=False, compression="gzip")
    print(pd.DataFrame(summaries).pivot(index="scenario", columns="variant", values="f1").to_string(float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
