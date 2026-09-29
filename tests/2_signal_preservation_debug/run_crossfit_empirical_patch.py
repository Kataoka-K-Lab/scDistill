"""Cross-fit an additive batch correction across independent samples.

For each sample, estimate gene-wise batch offsets from all other sample
profiles, then apply only that held-out offset to its cells. This avoids using a
sample's own profile to estimate its correction and tests whether the
in-sample batch regression was overconfident. No DE labels choose offsets.
"""

from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc

from run_residual_preservation import (
    SIM, SCENARIO7, log_cpm, de_statistics, evaluate_expression,
)

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(parents=True, exist_ok=True)
ALPHAS = (0.1, 0.25, 0.5, 0.75, 1.0)


def make_sample_profiles(raw: np.ndarray, adata):
    obs = adata.obs
    samples = obs["sample"].astype(str).to_numpy()
    rows, profiles = [], []
    for sample in pd.unique(samples):
        mask = samples == sample
        row = {k: str(obs[k].astype(str).to_numpy()[np.flatnonzero(mask)[0]])
               for k in ("condition", "batch", "age_group") if k in obs}
        row["sample"] = sample
        rows.append(row)
        profiles.append(raw[mask].mean(axis=0))
    return pd.DataFrame(rows), np.stack(profiles)


def design(sample_obs: pd.DataFrame):
    batch = sample_obs.batch.astype(str).to_numpy()
    batches = sorted(np.unique(batch))
    pieces = [np.ones((len(sample_obs), 1), dtype=float)]
    names = ["intercept"]
    for key in ("condition", "age_group"):
        if key not in sample_obs:
            continue
        values = sample_obs[key].astype(str).to_numpy()
        levels = sorted(np.unique(values))
        for level in levels[1:]:
            pieces.append((values == level).astype(float)[:, None])
            names.append(f"{key}={level}")
    batch_names = {}
    for level in batches[1:]:
        pieces.append((batch == level).astype(float)[:, None])
        names.append(f"batch={level}")
        batch_names[level] = names[-1]
    return np.concatenate(pieces, axis=1), names, batches, batch_names


def crossfit_shift(sample_obs: pd.DataFrame, profiles: np.ndarray):
    X, names, batches, batch_names = design(sample_obs)
    shift = np.zeros_like(profiles, dtype=np.float64)
    for heldout in range(len(sample_obs)):
        train = np.arange(len(sample_obs)) != heldout
        beta = np.linalg.lstsq(X[train], profiles[train].astype(np.float64), rcond=None)[0]
        batch = str(sample_obs.iloc[heldout].batch)
        if batch != batches[0]:
            j = names.index(batch_names[batch])
            shift[heldout] = -beta[j]
    return shift


def main():
    rows, genes = [], []
    for scenario in range(1, 17):
        directory = SCENARIO7 if scenario == 7 else SIM / f"scenario{scenario}"
        adata = sc.read_h5ad(directory / "data.h5ad")
        raw = log_cpm(adata.layers["counts"])
        reference = log_cpm(adata.layers["counts_no_batch"])
        sample_obs, profiles = make_sample_profiles(raw, adata)
        shifts = crossfit_shift(sample_obs, profiles)
        obs_samples = adata.obs["sample"].astype(str).to_numpy()
        sample_ids = sample_obs["sample"].astype(str).to_numpy()
        for alpha in ALPHAS:
            for normalized in (False, True):
                corrected = raw.copy()
                for i, sample in enumerate(sample_ids):
                    mask = obs_samples == sample
                    corrected[mask] += (alpha * shifts[i]).astype(np.float32)
                if normalized:
                    cpm = np.maximum(np.exp2(corrected.astype(np.float64)) - 1, 0)
                    total = cpm.sum(axis=1, keepdims=True)
                    cpm = np.divide(cpm * 1e6, total, out=np.zeros_like(cpm), where=total > 0)
                    corrected = np.log2(cpm + 1).astype(np.float32)
                mode = "simplex" if normalized else "log_add"
                variant = f"crossfit_{mode}_{alpha:g}"
                rows.append(evaluate_expression(scenario, variant, corrected,
                                                reference, adata))
                effect, pval, fdr, _ = de_statistics(corrected, adata)
                genes.append(pd.DataFrame({
                    "scenario": scenario, "variant": variant,
                    "gene": adata.var_names.astype(str),
                    "truth": adata.var["is_de_gene"].to_numpy(bool),
                    "effect": effect, "pval": pval, "fdr": fdr,
                }))
        del adata, raw, reference, profiles, shifts, corrected
        gc.collect()
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "crossfit_empirical_by_scenario.csv", index=False)
    pd.concat(genes, ignore_index=True).to_csv(
        OUT / "crossfit_empirical_gene_effects.csv.gz", index=False, compression="gzip"
    )
    print(result.groupby("variant", sort=False).agg(
        mean_f1=("f1", "mean"), mean_precision=("precision", "mean"),
        mean_recall=("recall", "mean")).to_string(float_format=lambda x: f"{x:.3f}"))
    raw_f1 = pd.read_csv(OUT / "residual_preservation_by_scenario.csv")
    raw_f1 = raw_f1[raw_f1.variant == "Raw"].set_index("scenario").f1
    for variant in result.variant.unique():
        vals = result[result.variant == variant].set_index("scenario").f1
        print(f"{variant}: wins={(vals > raw_f1).sum()}/16; "
              f"losses={[s for s in raw_f1.index if vals[s] <= raw_f1[s]]}")


if __name__ == "__main__":
    main()
