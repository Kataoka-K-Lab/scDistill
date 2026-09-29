"""Compare sample-bootstrap stability of candidate patches on hard cases."""

from __future__ import annotations

import gc
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_residual_preservation import (  # noqa: E402
    SIM, SCENARIO7, MODELS, log_cpm, decode_log_expression,
    simplex_normalize_log_cpm, de_statistics,
)
from run_crossfit_empirical_patch import crossfit_shift  # noqa: E402
from run_gene_reliability_residual_gate import (  # noqa: E402
    profiles_by_sample, reliability_gate,
)
from run_adaptive_source_gate import (  # noqa: E402
    sample_expression_profiles, bootstrap_f1_pair,
)

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(parents=True, exist_ok=True)
SCENARIOS = (7, 11, 15, 16)
ALPHAS = (0.05, 0.125, 0.25, 0.5, 0.75, 1.0)
N_BOOTSTRAP = 100
warnings.filterwarnings("ignore", category=RuntimeWarning, module="scipy.stats")


def make_profiles(raw, adata):
    obs = adata.obs
    samples = obs["sample"].astype(str).to_numpy()
    rows, profiles = [], []
    for sample in pd.unique(samples):
        mask = samples == sample
        rows.append({
            "sample": sample,
            "condition": str(obs["condition"].astype(str).to_numpy()[np.flatnonzero(mask)[0]]),
            "batch": str(obs["batch"].astype(str).to_numpy()[np.flatnonzero(mask)[0]]),
        })
        profiles.append(raw[mask].mean(axis=0))
    return pd.DataFrame(rows), np.stack(profiles)


def main():
    from scdistill import Distiller

    all_rows = []
    for scenario in SCENARIOS:
        directory = SCENARIO7 if scenario == 7 else SIM / f"scenario{scenario}"
        adata = sc.read_h5ad(directory / "data.h5ad")
        raw = log_cpm(adata.layers["counts"])
        model = Distiller.load(str(MODELS / f"scenario{scenario}" / "scdistill" / "model"), adata=adata)
        codes = np.asarray(model._batch_labels, dtype=np.int64)
        actual = decode_log_expression(model, codes)
        all_batch_cpm = []
        for batch in range(int(codes.max()) + 1):
            pred = decode_log_expression(model, np.full(len(codes), batch, dtype=np.int64))
            all_batch_cpm.append(np.maximum(np.exp2(pred.astype(np.float64)) - 1, 0))
        neutral = np.log2(np.mean(all_batch_cpm, axis=0) + 1).astype(np.float32)
        delta = neutral - actual
        sample_obs, raw_sample_profiles = make_profiles(raw, adata)
        empirical_shift = crossfit_shift(sample_obs, raw_sample_profiles)
        obs_samples = adata.obs["sample"].astype(str).to_numpy()
        sample_ids = sample_obs["sample"].astype(str).to_numpy()
        residual = raw - actual
        residual_meta, residual_profiles = profiles_by_sample(residual, adata)
        reliability, _ = reliability_gate(residual_profiles, residual_meta, 8.0)

        candidates = {"Raw": raw}
        for alpha in ALPHAS:
            candidates[f"neutral_add_{alpha:g}"] = (raw + alpha * delta).astype(np.float32)
            candidates[f"neutral_simplex_{alpha:g}"] = simplex_normalize_log_cpm(raw + alpha * delta)
            empirical = raw.copy()
            for i, sample in enumerate(sample_ids):
                empirical[obs_samples == sample] += (alpha * empirical_shift[i]).astype(np.float32)
            candidates[f"crossfit_add_{alpha:g}"] = empirical
            candidates[f"crossfit_simplex_{alpha:g}"] = simplex_normalize_log_cpm(empirical)
        candidates["reliability_residual_tau8"] = neutral + residual * reliability[None, :].astype(np.float32)

        raw_groups = sample_expression_profiles(raw, adata)
        truth = adata.var["is_de_gene"].to_numpy(bool)
        raw_f1 = de_statistics(raw, adata)[3]["f1"]
        for name, expression in candidates.items():
            groups = sample_expression_profiles(expression, adata)
            boot = bootstrap_f1_pair(raw_groups, groups, truth,
                                     np.random.default_rng(9000 + scenario),
                                     n_bootstrap=N_BOOTSTRAP)
            _, _, _, metric = de_statistics(expression, adata)
            row = {"scenario": scenario, "variant": name,
                   "point_f1": metric["f1"], "raw_point_f1": raw_f1,
                   **boot}
            all_rows.append(row)
        del adata, raw, model, codes, actual, all_batch_cpm, neutral, delta
        del sample_obs, raw_sample_profiles, empirical_shift, residual, residual_profiles
        gc.collect()
    result = pd.DataFrame(all_rows)
    result.to_csv(OUT / "bootstrap_candidate_stability.csv", index=False)
    for scenario in SCENARIOS:
        part = result[result.scenario == scenario].sort_values("bootstrap_mean_delta", ascending=False)
        print(f"\nscenario {scenario}")
        print(part[["variant", "point_f1", "bootstrap_mean_delta",
                    "bootstrap_win_probability", "bootstrap_delta_q025",
                    "bootstrap_delta_q975"]].head(12).to_string(
                        index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
