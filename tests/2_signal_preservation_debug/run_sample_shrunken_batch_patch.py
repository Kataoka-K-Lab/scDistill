"""Sample-replicate-level shrinkage of an additive batch correction.

This monkey-patch diagnostic asks whether the failures of a global correction
dose can be reduced by estimating batch effects at the independent-sample
level and shrinking uncertain gene-wise effects toward zero. It uses no DE
truth labels for choosing shrinkage. Biology covariates enter only as nuisance
terms in the batch-effect fit. No model is retrained or package source edited.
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
    SIM, SCENARIO7, log_cpm, evaluate_expression, de_statistics,
)

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(parents=True, exist_ok=True)
TAUS = (0.5, 1.0, 2.0)


def sample_matrix(raw: np.ndarray, adata):
    rows = []
    for sample in pd.unique(adata.obs["sample"].astype(str)):
        mask = adata.obs["sample"].astype(str).to_numpy() == sample
        row = {key: str(adata.obs[key].astype(str).iloc[np.flatnonzero(mask)[0]])
               for key in ("condition", "batch", "age_group") if key in adata.obs}
        row["sample"] = sample
        row["profile"] = raw[mask].mean(axis=0)
        rows.append(row)
    sample_obs = pd.DataFrame([{k: v for k, v in row.items() if k != "profile"}
                               for row in rows])
    profiles = np.stack([row["profile"] for row in rows])
    return sample_obs, profiles


def fit_design(sample_obs: pd.DataFrame):
    batch = sample_obs["batch"].astype(str)
    batch_levels = sorted(batch.unique())
    biological = [k for k in ("condition", "age_group") if k in sample_obs]
    pieces = [np.ones((len(sample_obs), 1), dtype=np.float64)]
    names = ["intercept"]
    bio_indicators = []
    for key in biological:
        values = sample_obs[key].astype(str)
        levels = sorted(values.unique())
        for level in levels[1:]:
            indicator = (values.to_numpy() == level).astype(np.float64)
            pieces.append(indicator[:, None])
            names.append(f"{key}={level}")
            bio_indicators.append((key, level, indicator))
    batch_names = {}
    ref_batch = batch_levels[0]
    for level in batch_levels[1:]:
        indicator = (batch.to_numpy() == level).astype(np.float64)
        pieces.append(indicator[:, None])
        names.append(f"batch={level}")
        batch_names[(level, None, None)] = names[-1]
        for key, bio_level, bio_indicator in bio_indicators:
            pieces.append((indicator * bio_indicator)[:, None])
            names.append(f"batch={level}:{key}={bio_level}")
            batch_names[(level, key, bio_level)] = names[-1]
    design = np.concatenate(pieces, axis=1)
    return design, names, batch_levels, batch_names, bio_indicators, ref_batch


def main():
    summary = []
    gene_outputs = []
    raw_f1 = {}
    for scenario in range(1, 17):
        directory = SCENARIO7 if scenario == 7 else SIM / f"scenario{scenario}"
        adata = sc.read_h5ad(directory / "data.h5ad")
        raw = log_cpm(adata.layers["counts"])
        reference = log_cpm(adata.layers["counts_no_batch"])
        _, _, _, raw_metrics = de_statistics(raw, adata)
        raw_f1[scenario] = raw_metrics["f1"]
        sample_obs, sample_y = sample_matrix(raw, adata)
        X, names, batch_levels, batch_names, bio_indicators, ref_batch = fit_design(sample_obs)
        beta = np.linalg.lstsq(X, sample_y.astype(np.float64), rcond=None)[0]
        residual = sample_y.astype(np.float64) - X @ beta
        dof = max(1, len(sample_obs) - np.linalg.matrix_rank(X))
        sigma2 = np.sum(residual ** 2, axis=0) / dof
        covariance = np.linalg.pinv(X.T @ X)
        sample_batch = sample_obs["batch"].astype(str).to_numpy()

        for tau in TAUS:
            # Use a soft-threshold shrinker. The batch coefficient is only
            # retained to the extent that it exceeds tau standard errors.
            shrunk = beta.copy()
            for (level, key, bio_level), name in batch_names.items():
                j = names.index(name)
                se = np.sqrt(np.maximum(covariance[j, j] * sigma2, 0))
                coef = beta[j]
                lam = np.maximum(0.0, 1.0 - tau * se / (np.abs(coef) + 1e-12))
                shrunk[j] = coef * lam
            fitted_shift = np.zeros_like(sample_y, dtype=np.float64)
            for i, row in sample_obs.iterrows():
                level = str(row["batch"])
                if level == ref_batch:
                    continue
                effect = shrunk[names.index(batch_names[(level, None, None)])].copy()
                for key, bio_level, _ in bio_indicators:
                    if str(row[key]) == bio_level:
                        effect += shrunk[names.index(batch_names[(level, key, bio_level)])]
                fitted_shift[i] = -effect
            # Repeat each sample's estimated offset over its cells so the
            # common evaluator computes exactly the adjusted sample profiles.
            corrected = raw.copy()
            sample_lookup = {str(r["sample"]): i for i, r in sample_obs.iterrows()}
            obs_samples = adata.obs["sample"].astype(str).to_numpy()
            for sample, i in sample_lookup.items():
                corrected[obs_samples == sample] += fitted_shift[i].astype(np.float32)
            corrected = np.maximum(corrected, 0).astype(np.float32)
            variant = f"sample_shrink_tau_{tau:g}"
            summary.append(evaluate_expression(scenario, variant, corrected,
                                               reference, adata))
            effect, pval, qval, _ = de_statistics(corrected, adata)
            gene_outputs.append(pd.DataFrame({
                "scenario": scenario, "variant": variant,
                "gene": adata.var_names.astype(str),
                "truth": adata.var["is_de_gene"].to_numpy(bool),
                "effect": effect, "pval": pval, "fdr": qval,
            }))
        del adata, raw, reference, sample_y, beta, residual, corrected
        gc.collect()

    result = pd.DataFrame(summary)
    result.to_csv(OUT / "sample_shrunken_batch_by_scenario.csv", index=False)
    pd.concat(gene_outputs, ignore_index=True).to_csv(
        OUT / "sample_shrunken_batch_gene_effects.csv.gz", index=False, compression="gzip"
    )
    f1 = result.pivot(index="scenario", columns="variant", values="f1")
    f1["Raw"] = pd.Series(raw_f1)
    print(f1.to_string(float_format=lambda x: f"{x:.3f}"))
    for variant in f1.columns.drop("Raw"):
        print(f"{variant}: wins={(f1[variant] > f1.Raw).sum()}/16; "
              f"mean F1={f1[variant].mean():.3f}")


if __name__ == "__main__":
    main()
