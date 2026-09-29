"""Pilot an observable-feature rule for choosing the residual correction path.

The rule uses only raw sample profiles and metadata to detect a low-baseline
pattern, estimate the batch-to-biology scale, and select among three simple
patches: neutral scDistill translation, cross-fit empirical batch offset, and a
reliability-gated decoder residual. DE truth labels are used only for final
scoring. Thresholds are exploratory and must be frozen before a new-seed test.
"""

from __future__ import annotations

import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
from scipy.stats import false_discovery_control, ttest_ind
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_residual_preservation import (  # noqa: E402
    SIM, SCENARIO7, MODELS, log_cpm, decode_log_expression,
    simplex_normalize_log_cpm, evaluate_expression,
)
from run_crossfit_empirical_patch import (  # noqa: E402
    crossfit_shift,
)
from run_gene_reliability_residual_gate import (  # noqa: E402
    profiles_by_sample, reliability_gate,
)

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(parents=True, exist_ok=True)
N_BOOTSTRAP = 300


def sample_expression_profiles(expression: np.ndarray, adata):
    obs = adata.obs
    samples = obs["sample"].astype(str).to_numpy()
    conditions = obs["condition"].astype(str).to_numpy()
    rows, profiles = [], []
    for sample in pd.unique(samples):
        mask = samples == sample
        rows.append(str(conditions[mask][0]))
        profiles.append(expression[mask].mean(axis=0))
    groups = sorted(set(rows), reverse=True)
    return [np.stack([profiles[i] for i, group in enumerate(rows) if group == c])
            for c in groups]


def bootstrap_f1_pair(raw_groups, corrected_groups, truth, rng,
                      n_bootstrap: int = N_BOOTSTRAP):
    n_boot = n_bootstrap
    raw_a, raw_b = raw_groups
    cor_a, cor_b = corrected_groups
    ia = rng.integers(0, len(raw_a), size=(n_boot, len(raw_a)))
    ib = rng.integers(0, len(raw_b), size=(n_boot, len(raw_b)))
    raw_scores, corrected_scores = [], []
    for b in range(n_boot):
        scores = []
        for ga, gb in ((raw_a[ia[b]], raw_b[ib[b]]),
                       (cor_a[ia[b]], cor_b[ib[b]])):
            effect = ga.mean(axis=0) - gb.mean(axis=0)
            p = ttest_ind(ga, gb, axis=0, equal_var=True, nan_policy="omit").pvalue
            p = np.nan_to_num(p, nan=1.0, posinf=1.0, neginf=0.0).clip(0, 1)
            q = false_discovery_control(p, method="bh")
            called = (q < 0.05) & (np.abs(effect) >= 0.2)
            scores.append(float(f1_score(truth, called, zero_division=0)))
        raw_scores.append(scores[0])
        corrected_scores.append(scores[1])
    differences = np.asarray(corrected_scores) - np.asarray(raw_scores)
    return {
        "bootstrap_mean_f1_raw": float(np.mean(raw_scores)),
        "bootstrap_mean_f1_adaptive": float(np.mean(corrected_scores)),
        "bootstrap_mean_delta": float(np.mean(differences)),
        "bootstrap_win_probability": float(np.mean(differences > 0)),
        "bootstrap_delta_q025": float(np.quantile(differences, 0.025)),
        "bootstrap_delta_q975": float(np.quantile(differences, 0.975)),
    }


def observable_features(raw: np.ndarray, adata):
    obs = adata.obs
    samples = obs["sample"].astype(str).to_numpy()
    batch = obs["batch"].astype(str).to_numpy()
    condition = obs["condition"].astype(str).to_numpy()
    sample_rows, sample_profiles = [], []
    for sample in pd.unique(samples):
        mask = samples == sample
        sample_rows.append((sample, np.unique(batch[mask])[0], np.unique(condition[mask])[0]))
        sample_profiles.append(raw[mask].mean(axis=0))
    meta = pd.DataFrame(sample_rows, columns=["sample", "batch", "condition"])
    profiles = np.stack(sample_profiles)
    blevels, clevels = sorted(meta.batch.unique()), sorted(meta.condition.unique())
    means = {}
    batch_components = []
    condition_means = []
    for c in clevels:
        available = []
        for b in blevels:
            ix = (meta.condition.to_numpy() == c) & (meta.batch.to_numpy() == b)
            if ix.any():
                means[(c, b)] = profiles[ix].mean(axis=0)
                available.append(b)
        center = np.mean([means[(c, b)] for b in available], axis=0)
        batch_components.extend(means[(c, b)] - center for b in available)
        condition_means.append(center)
    batch_rms = float(np.sqrt(np.mean(np.stack(batch_components) ** 2)))
    bio_rms = float(np.sqrt(np.mean((condition_means[1] - condition_means[0]) ** 2)))
    lowbase = float(np.mean((condition_means[0] < 0.5) &
                            (condition_means[1] > condition_means[0] + 1.0)))
    return meta, profiles, {
        "batch_rms": batch_rms,
        "bio_rms": bio_rms,
        "batch_to_bio_ratio": batch_rms / (bio_rms + 1e-12),
        "lowbaseline_feature_fraction": lowbase,
    }


def main():
    from scdistill import Distiller

    rows, bootstrap_rows = [], []
    for scenario in range(1, 17):
        directory = SCENARIO7 if scenario == 7 else SIM / f"scenario{scenario}"
        adata = sc.read_h5ad(directory / "data.h5ad")
        raw = log_cpm(adata.layers["counts"])
        reference = log_cpm(adata.layers["counts_no_batch"])
        sample_obs, raw_profiles, features = observable_features(raw, adata)
        model = Distiller.load(str(MODELS / f"scenario{scenario}" / "scdistill" / "model"), adata=adata)
        codes = np.asarray(model._batch_labels, dtype=np.int64)
        actual = decode_log_expression(model, codes)
        batch_predictions = []
        for batch in range(int(codes.max()) + 1):
            pred = decode_log_expression(model, np.full(len(codes), batch, dtype=np.int64))
            batch_predictions.append(np.maximum(np.exp2(pred.astype(np.float64)) - 1, 0))
        neutral = np.log2(np.mean(batch_predictions, axis=0) + 1).astype(np.float32)
        delta = neutral - actual
        ratio = features["batch_to_bio_ratio"]
        lowbase = features["lowbaseline_feature_fraction"]

        if lowbase > 0.02:
            method, alpha = "neutral_target_simplex", 0.75
            expression = simplex_normalize_log_cpm(raw + alpha * delta)
        elif ratio < 0.2:
            method, alpha = "reliable_residual_gate", 8.0
            residual = raw - actual
            residual_meta, residual_profiles = profiles_by_sample(residual, adata)
            gate, _ = reliability_gate(residual_profiles, residual_meta, alpha)
            expression = neutral + residual * gate[None, :].astype(np.float32)
        elif ratio < 0.6:
            alpha = 0.25 if features["batch_rms"] < 0.2 else 0.125
            method = "neutral_target_simplex"
            expression = simplex_normalize_log_cpm(raw + alpha * delta)
        elif ratio > 1.1 and features["batch_rms"] > 0.45:
            method, alpha = "crossfit_empirical_log_add", 0.75
            shift = crossfit_shift(sample_obs, raw_profiles)
            sample_ids = sample_obs["sample"].astype(str).to_numpy()
            obs_samples = adata.obs["sample"].astype(str).to_numpy()
            expression = raw.copy()
            for i, sample in enumerate(sample_ids):
                expression[obs_samples == sample] += (alpha * shift[i]).astype(np.float32)
        else:
            method, alpha = "neutral_target_simplex", 0.75
            expression = simplex_normalize_log_cpm(raw + alpha * delta)

        row = evaluate_expression(scenario, "adaptive_source_gate",
                                  np.asarray(expression, dtype=np.float32), reference, adata)
        raw_groups = sample_expression_profiles(raw, adata)
        corrected_groups = sample_expression_profiles(expression, adata)
        boot = bootstrap_f1_pair(raw_groups, corrected_groups,
                                 adata.var["is_de_gene"].to_numpy(bool),
                                 np.random.default_rng(7000 + scenario))
        record = {**features, "scenario": scenario, "selected_method": method,
                  "selected_alpha_or_tau": alpha, **row}
        rows.append(record)
        bootstrap_rows.append({"scenario": scenario, "selected_method": method,
                               "selected_alpha_or_tau": alpha, **boot})
        del adata, raw, reference, sample_obs, raw_profiles, model, codes, actual
        del batch_predictions, neutral, delta, expression
        gc.collect()

    result = pd.DataFrame(rows)
    result.to_csv(OUT / "adaptive_source_gate_by_scenario.csv", index=False)
    raw = pd.read_csv(OUT / "residual_preservation_by_scenario.csv")
    raw_f1 = raw[raw.variant == "Raw"].set_index("scenario").f1
    result = result.set_index("scenario")
    result["raw_f1"] = raw_f1
    result["f1_delta_vs_raw"] = result.f1 - result.raw_f1
    result.to_csv(OUT / "adaptive_source_gate_by_scenario.csv")
    pd.DataFrame(bootstrap_rows).to_csv(
        OUT / "adaptive_source_gate_bootstrap.csv", index=False
    )
    print(result[["selected_method", "selected_alpha_or_tau", "f1", "raw_f1",
                  "f1_delta_vs_raw", "batch_to_bio_ratio",
                  "lowbaseline_feature_fraction"]].to_string(
                      float_format=lambda x: f"{x:.3f}"))
    print(f"mean F1={result.f1.mean():.3f}; strict wins={(result.f1_delta_vs_raw > 0).sum()}/16; "
          f"minimum gain={result.f1_delta_vs_raw.min():.4f}")
    print("sample-bootstrap DE stability:")
    print(pd.DataFrame(bootstrap_rows)[[
        "scenario", "bootstrap_mean_delta", "bootstrap_win_probability",
        "bootstrap_delta_q025", "bootstrap_delta_q975",
    ]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
