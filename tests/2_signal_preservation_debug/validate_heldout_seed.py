"""Train scDistill on an independent simulated seed and test frozen patches.

Generate the data in an isolated directory first with a copied
``simulation/generate_data.R`` and a changed ``random_seed`` in its copied YAML.
This script then trains a fresh scDistill model and compares fixed diagnostic
patches without using DE truth for method or dose selection.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_residual_preservation import (  # noqa: E402
    log_cpm, decode_log_expression, simplex_normalize_log_cpm,
    evaluate_expression, sample_profiles,
)
from run_crossfit_empirical_patch import (  # noqa: E402
    make_sample_profiles, crossfit_shift,
)
from run_gene_reliability_residual_gate import (  # noqa: E402
    profiles_by_sample, reliability_gate,
)
from run_adaptive_source_gate import observable_features  # noqa: E402
from run_pseudobulk_sizefactor_diagnostic import (  # noqa: E402
    median_ratio_size_factors, sample_sums, score as score_pseudobulk,
)

DOSES = (0.05, 0.125, 0.25, 0.5, 0.75, 1.0)


class SharedGeneOffsetDecoder:
    """Test decoder: biological MLP plus a shared gene-wise batch log offset."""

    def __new__(cls, *args, **kwargs):
        from scdistill.nn.decoder import Decoder

        class _Impl(Decoder):
            def __init__(self, *init_args, **init_kwargs):
                n_batches = init_kwargs.get("n_batches", 1)
                n_output = init_kwargs.get("n_output")
                init_kwargs["use_batch_conditioning"] = False
                super().__init__(*init_args, **init_kwargs)
                self.use_batch_conditioning = True
                self.batch_gene_offset = torch.nn.Parameter(
                    torch.zeros(n_batches, n_output)
                )

            def get_rho(self, z, batch=None):
                logits = self.decoder(z)
                if batch is not None:
                    offsets = self.batch_gene_offset[batch.long()]
                    offsets = offsets - offsets.mean(dim=-1, keepdim=True)
                    logits = logits + offsets
                return F.softmax(logits, dim=-1)

            def forward_nb(self, z, library_size, batch=None):
                rho = self.get_rho(z, batch=batch)
                mu = library_size.unsqueeze(-1) * rho
                return mu, torch.exp(self.log_theta)

            def forward(self, z, library_size=None, batch=None):
                rho = self.get_rho(z, batch=batch)
                return torch.log2(rho * 1e6 + 1)

        return _Impl(*args, **kwargs)


def close_simplex(cpm: np.ndarray) -> np.ndarray:
    cpm = np.maximum(cpm, 0)
    total = cpm.sum(axis=1, keepdims=True)
    return np.divide(cpm * 1e6, total, out=np.zeros_like(cpm), where=total > 0)


def empirical_corrected(raw, adata, alpha):
    meta, profiles = make_sample_profiles(raw, adata)
    shift = crossfit_shift(meta, profiles)
    sample_ids = meta["sample"].astype(str).to_numpy()
    obs_ids = adata.obs["sample"].astype(str).to_numpy()
    corrected = raw.copy()
    for i, sample in enumerate(sample_ids):
        corrected[obs_ids == sample] += (alpha * shift[i]).astype(np.float32)
    return corrected


def adaptive_frozen(raw, adata, actual, neutral, batch_cpm):
    meta, profiles, features = observable_features(raw, adata)
    ratio = features["batch_to_bio_ratio"]
    lowbase = features["lowbaseline_feature_fraction"]
    if lowbase > 0.02:
        expression = simplex_normalize_log_cpm(raw + 0.75 * (neutral - actual))
        method = "neutral_simplex_0.75_lowbaseline"
    elif ratio < 0.2:
        residual = raw - actual
        residual_meta, residual_profiles = profiles_by_sample(residual, adata)
        gate, _ = reliability_gate(residual_profiles, residual_meta, 8.0)
        expression = neutral + residual * gate[None, :].astype(np.float32)
        method = "reliability_gate_tau8"
    elif ratio < 0.6:
        alpha = 0.25 if features["batch_rms"] < 0.2 else 0.125
        expression = simplex_normalize_log_cpm(raw + alpha * (neutral - actual))
        method = f"neutral_simplex_{alpha:g}"
    elif ratio > 1.1 and features["batch_rms"] > 0.45:
        expression = empirical_corrected(raw, adata, 0.75)
        method = "crossfit_empirical_0.75"
    else:
        expression = simplex_normalize_log_cpm(raw + 0.75 * (neutral - actual))
        method = "neutral_simplex_0.75"
    return np.asarray(expression, dtype=np.float32), method, features


def adaptive_v2_frozen(raw, adata, actual, neutral):
    """Second rule, frozen from seed-42/43 diagnostics for seed-44 validation."""
    meta, profiles, features = observable_features(raw, adata)
    ratio = features["batch_to_bio_ratio"]
    if features["lowbaseline_feature_fraction"] > 0.02:
        expression = simplex_normalize_log_cpm(raw + 0.75 * (neutral - actual))
        method = "neutral_simplex_0.75_lowbaseline"
    elif ratio < 0.2:
        residual = raw - actual
        residual_meta, residual_profiles = profiles_by_sample(residual, adata)
        gate, _ = reliability_gate(residual_profiles, residual_meta, 8.0)
        expression = neutral + residual * gate[None, :].astype(np.float32)
        method = "reliability_gate_tau8"
    elif features["batch_rms"] > 0.45 and ratio > 1.1:
        expression = empirical_corrected(raw, adata, 0.75)
        method = "crossfit_empirical_0.75_high_batch_high_ratio"
    elif features["batch_rms"] > 0.45:
        expression = simplex_normalize_log_cpm(raw + 0.5 * (neutral - actual))
        method = "neutral_simplex_0.5_high_batch"
    elif ratio < 0.6:
        alpha = 0.25 if features["batch_rms"] < 0.2 else 0.125
        expression = simplex_normalize_log_cpm(raw + alpha * (neutral - actual))
        method = f"neutral_simplex_{alpha:g}_moderate_batch"
    else:
        expression = simplex_normalize_log_cpm(raw + 0.75 * (neutral - actual))
        method = "neutral_simplex_0.75_default"
    return np.asarray(expression, dtype=np.float32), method, features


def adaptive_v3_frozen(raw, adata, actual, neutral):
    """V2 with a smaller low-baseline dose, frozen for seed-45 validation."""
    expression, method, features = adaptive_v2_frozen(raw, adata, actual, neutral)
    if method == "neutral_simplex_0.75_lowbaseline":
        expression = simplex_normalize_log_cpm(raw + 0.5 * (neutral - actual))
        method = "neutral_simplex_0.5_lowbaseline"
    return np.asarray(expression, dtype=np.float32), method, features


def condition_batch_overlap(adata):
    """Fraction of batches containing samples from every condition."""
    sample_meta = adata.obs.drop_duplicates("sample")
    table = pd.crosstab(
        sample_meta["batch"].astype(str),
        sample_meta["condition"].astype(str),
    )
    return float((table > 0).all(axis=1).mean())


def adaptive_v4_frozen(raw, adata, actual, neutral):
    """Full model correction when design overlap is complete; shrink otherwise."""
    overlap = condition_batch_overlap(adata)
    alpha = 1.0 if overlap >= 1.0 else 0.75
    expression = simplex_normalize_log_cpm(raw + alpha * (neutral - actual))
    return (np.asarray(expression, dtype=np.float32),
            f"neutral_simplex_{alpha:g}_overlap_{overlap:.3f}", overlap)


def adaptive_v5_frozen(raw, actual, neutral, constant_by_batch, overlap):
    """Use shared batch offsets, conservatively, when design overlap is incomplete.

    With complete condition-by-batch overlap, use the full residual-preserving
    student translation. With incomplete overlap, first average the student's
    translation within each observed batch and apply a small fixed dose. The
    branch depends only on the experimental design, never on DE truth.
    """
    if overlap >= 1.0:
        alpha = 1.0
        expression = simplex_normalize_log_cpm(raw + alpha * (neutral - actual))
        method = "neutral_student_translation_alpha1_full_overlap"
    else:
        alpha = 0.125
        expression = simplex_normalize_log_cpm(raw + alpha * constant_by_batch)
        method = "shared_batch_offset_alpha0.125_incomplete_overlap"
    return np.asarray(expression, dtype=np.float32), method


def median_centered_de_metrics(expression, adata):
    """Diagnostic DE scores after robust common-shift centering.

    The shift is estimated from the median gene-wise condition effect, without
    using DE labels. This approximates a majority-non-DE scale normalization;
    p-values are unchanged because it subtracts one common contrast.
    """
    from scipy.stats import false_discovery_control, mannwhitneyu, ttest_ind
    from sklearn.metrics import f1_score, precision_score, recall_score

    group1, group2 = sample_profiles(expression, adata)
    effect = group1.mean(axis=0) - group2.mean(axis=0)
    pvalue = ttest_ind(group1, group2, axis=0, equal_var=True,
                       nan_policy="omit").pvalue
    pvalue = np.nan_to_num(pvalue, nan=1.0, posinf=1.0, neginf=0.0).clip(0, 1)
    qvalue = false_discovery_control(pvalue, method="bh")
    shift = float(np.median(effect))
    centered_effect = effect - shift
    called = (qvalue < 0.05) & (np.abs(centered_effect) >= 0.2)
    truth = adata.var["is_de_gene"].to_numpy(bool)
    result = {
        "median_gene_effect_shift": shift,
        "median_centered_precision": precision_score(truth, called, zero_division=0),
        "median_centered_recall": recall_score(truth, called, zero_division=0),
        "median_centered_f1": f1_score(truth, called, zero_division=0),
        "median_centered_n_called": int(called.sum()),
    }
    wilcoxon_p = mannwhitneyu(
        group1, group2, axis=0, alternative="two-sided", method="asymptotic",
        use_continuity=True,
    ).pvalue
    wilcoxon_p = np.nan_to_num(wilcoxon_p, nan=1.0, posinf=1.0,
                               neginf=0.0).clip(0, 1)
    wilcoxon_q = false_discovery_control(wilcoxon_p, method="bh")
    wilcoxon_called = (wilcoxon_q < 0.05) & (np.abs(centered_effect) >= 0.2)
    result.update({
        "median_centered_wilcoxon_precision": precision_score(
            truth, wilcoxon_called, zero_division=0
        ),
        "median_centered_wilcoxon_recall": recall_score(
            truth, wilcoxon_called, zero_division=0
        ),
        "median_centered_wilcoxon_f1": f1_score(
            truth, wilcoxon_called, zero_division=0
        ),
        "median_centered_wilcoxon_n_called": int(wilcoxon_called.sum()),
    })
    return result


def pseudobulk_expected_count_metrics(expression, adata, variant, scenario, seed):
    """Apply corrected composition to observed depth, then sum by sample."""
    raw_counts = adata.layers["counts"]
    library_size = np.asarray(raw_counts.sum(axis=1)).reshape(-1).astype(float)
    corrected_cpm = np.maximum(np.exp2(np.asarray(expression, dtype=float)) - 1, 0)
    expected_counts = corrected_cpm * library_size[:, None] / 1e6
    sums, groups = sample_sums(expected_counts, adata.obs)
    size_factors = median_ratio_size_factors(sums)
    normalized = np.log2(sums / size_factors[:, None] + 1)
    truth = adata.var["is_de_gene"].to_numpy(bool)
    result = {}
    for test in ("student_t", "wilcoxon"):
        metrics = score_pseudobulk(normalized, groups, truth, test, variant,
                                   seed=seed, scenario=scenario)
        result[f"pseudobulk_{test}_f1"] = metrics["f1"]
        result[f"pseudobulk_{test}_precision"] = metrics["precision"]
        result[f"pseudobulk_{test}_recall"] = metrics["recall"]
    return result


def expected_count_pseudobulk_sums(expression, adata):
    """Return sample-level expected-count sums for paired bootstrap analysis."""
    raw_counts = adata.layers["counts"]
    library_size = np.asarray(raw_counts.sum(axis=1)).reshape(-1).astype(float)
    corrected_cpm = np.maximum(np.exp2(np.asarray(expression, dtype=float)) - 1, 0)
    expected_counts = corrected_cpm * library_size[:, None] / 1e6
    sums, groups = sample_sums(expected_counts, adata.obs)
    sample_ids = pd.unique(adata.obs["sample"].astype(str).to_numpy())
    return sums, groups, sample_ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path, help="Path to independent-seed data.h5ad")
    parser.add_argument("scenario", type=int)
    parser.add_argument("seed", type=int)
    parser.add_argument("--model-seed", type=int, default=None,
                        help="Optional RNG seed for model fitting; defaults to data seed")
    parser.add_argument("--decoder", choices=("current", "shared_gene_offset"),
                        default="current")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profiles-output", type=Path,
                        help="Optional NPZ of Raw/V3 pseudobulk sums for paired bootstrap")
    args = parser.parse_args()

    model_seed = args.seed if args.model_seed is None else args.model_seed
    random.seed(model_seed)
    np.random.seed(model_seed)
    torch.manual_seed(model_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(model_seed)

    adata = sc.read_h5ad(args.data)
    raw = log_cpm(adata.layers["counts"])
    reference = log_cpm(adata.layers["counts_no_batch"])

    from scdistill import Distiller
    import scdistill.distiller as distiller_module

    original_decoder = distiller_module.Decoder
    if args.decoder == "shared_gene_offset":
        distiller_module.Decoder = SharedGeneOffsetDecoder

    model = Distiller(
        adata=adata,
        batch_key="batch",
        n_latent=50,
        n_hidden=128,
        n_layers=2,
        dropout=0.1,
        device="auto",
        pca_method="standard",
        use_batch_conditioning=True,
        n_batch_embedding=10,
    )
    model.train(
        n_epochs_encoder=100,
        n_epochs_decoder=100,
        lr=1e-3,
        batch_size=512,
        early_stopping=True,
        patience=10,
        verbose=True,
    )
    distiller_module.Decoder = original_decoder

    codes = np.asarray(model._batch_labels, dtype=np.int64)
    actual = decode_log_expression(model, codes)
    batch_predictions = []
    for batch in range(int(codes.max()) + 1):
        pred = decode_log_expression(model, np.full(len(codes), batch, dtype=np.int64))
        batch_predictions.append(np.maximum(np.exp2(pred.astype(np.float64)) - 1, 0))
    neutral_cpm = np.mean(batch_predictions, axis=0)
    neutral = np.log2(neutral_cpm + 1).astype(np.float32)
    current = model.corrected_expression(target_batch=0)

    raw_cpm = np.maximum(np.exp2(raw.astype(np.float64)) - 1, 0)
    source_cpm = np.stack(batch_predictions, axis=0)[codes, np.arange(len(codes))]
    ratio_neutral = (neutral_cpm + 1e-3) / (source_cpm + 1e-3)

    constant_delta = neutral - actual
    constant_by_batch = np.zeros_like(constant_delta)
    for batch in np.unique(codes):
        mask = codes == batch
        constant_by_batch[mask] = constant_delta[mask].mean(axis=0)
    adaptive, adaptive_name, features = adaptive_frozen(
        raw, adata, actual, neutral, batch_predictions
    )
    adaptive_v2, adaptive_v2_name, _ = adaptive_v2_frozen(
        raw, adata, actual, neutral
    )
    adaptive_v3, adaptive_v3_name, _ = adaptive_v3_frozen(
        raw, adata, actual, neutral
    )
    adaptive_v4, adaptive_v4_name, overlap_fraction = adaptive_v4_frozen(
        raw, adata, actual, neutral
    )
    adaptive_v5, adaptive_v5_name = adaptive_v5_frozen(
        raw, actual, neutral, constant_by_batch, overlap_fraction
    )

    candidates = {
        "Raw": raw,
        "current_direct_target0": current,
        f"frozen_adaptive_{adaptive_name}": adaptive,
        f"frozen_adaptive_v2_{adaptive_v2_name}": adaptive_v2,
        f"frozen_adaptive_v3_{adaptive_v3_name}": adaptive_v3,
        f"frozen_adaptive_v4_{adaptive_v4_name}": adaptive_v4,
        f"frozen_adaptive_v5_{adaptive_v5_name}": adaptive_v5,
    }
    v3_name = f"frozen_adaptive_v3_{adaptive_v3_name}"
    v4_name = f"frozen_adaptive_v4_{adaptive_v4_name}"
    v5_name = f"frozen_adaptive_v5_{adaptive_v5_name}"
    if args.profiles_output is not None:
        raw_sums, groups, sample_ids = expected_count_pseudobulk_sums(raw, adata)
        v3_sums, v3_groups, v3_sample_ids = expected_count_pseudobulk_sums(
            candidates[v3_name], adata
        )
        v4_sums, v4_groups, v4_sample_ids = expected_count_pseudobulk_sums(
            candidates[v4_name], adata
        )
        v5_sums, v5_groups, v5_sample_ids = expected_count_pseudobulk_sums(
            candidates[v5_name], adata
        )
        if not (np.array_equal(groups, v3_groups)
                and np.array_equal(sample_ids, v3_sample_ids)
                and np.array_equal(groups, v4_groups)
                and np.array_equal(sample_ids, v4_sample_ids)):
            raise RuntimeError("Raw and V3 pseudobulk sample orders differ")
        if not (np.array_equal(groups, v5_groups)
                and np.array_equal(sample_ids, v5_sample_ids)):
            raise RuntimeError("Raw and V5 pseudobulk sample orders differ")
        args.profiles_output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.profiles_output,
            raw_sums=raw_sums,
            v3_sums=v3_sums,
            v4_sums=v4_sums,
            v5_sums=v5_sums,
            groups=groups,
            sample_ids=sample_ids,
            truth=adata.var["is_de_gene"].to_numpy(bool),
        )
    for alpha in DOSES:
        candidates[f"neutral_add_simplex_alpha{alpha:g}"] = simplex_normalize_log_cpm(
            raw + alpha * (neutral - actual)
        )
        ratio_cpm = close_simplex(raw_cpm * np.power(ratio_neutral, alpha))
        candidates[f"neutral_ratio_alpha{alpha:g}"] = np.log2(ratio_cpm + 1).astype(np.float32)
        candidates[f"constant_neutral_offset_simplex_alpha{alpha:g}"] = (
            simplex_normalize_log_cpm(raw + alpha * constant_by_batch)
        )
        candidates[f"crossfit_empirical_alpha{alpha:g}"] = empirical_corrected(raw, adata, alpha)

    rows = []
    for name, expression in candidates.items():
        row = evaluate_expression(
            args.scenario, name, np.asarray(expression, dtype=np.float32), reference, adata
        )
        row.update(median_centered_de_metrics(expression, adata))
        row.update(pseudobulk_expected_count_metrics(
            expression, adata, name, args.scenario, args.seed
        ))
        row.update({"seed": args.seed, "decoder_architecture": args.decoder,
                    "model_seed": model_seed,
                    "selected_method": adaptive_name,
                    "selected_method_v2": adaptive_v2_name,
                    "selected_method_v3": adaptive_v3_name,
                    "selected_method_v4": adaptive_v4_name,
                    "selected_method_v5": adaptive_v5_name,
                    "condition_batch_overlap_fraction": overlap_fraction,
                    **features})
        rows.append(row)
    result = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(result[["variant", "f1", "precision", "recall",
                  "counterfactual_rmse_all"]].to_string(
                      index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"Frozen selector: {adaptive_name}; observed features: {features}")
    print(f"Frozen selector v2: {adaptive_v2_name}")


if __name__ == "__main__":
    main()
