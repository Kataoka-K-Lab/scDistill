"""Debug lost DE signal with inference-only residual-preserving patches.

The patch is deliberately simple and interpretable. The student/decoder
predicts the expression change associated with translating a cell from its
observed batch to the target batch. Instead of replacing observed gene values
with the low-rank decoder reconstruction, this script adds only that predicted
batch contrast to the observed log2(CPM+1) values.

No model is retrained and no library or benchmark code is changed. Results are
diagnostic: one fixed simulation draw per scenario, evaluated using sample
means and a common Student t-test/BH/|effect| cutoff.
"""

from __future__ import annotations

import gc
import json
import logging
from pathlib import Path
from types import MethodType

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import torch
from scipy.stats import false_discovery_control, ttest_ind
from sklearn.metrics import f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[2]
SIM = ROOT / "simulation" / "results"
SCENARIO7 = ROOT / "simulation" / "results_backup_strong_bio" / "__depr" / "scenario7"
MODELS = ROOT / "benchmarks" / "1_Method_Comparison" / "results"
OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(parents=True, exist_ok=True)

TARGET_BATCH = 0
ALPHAS = (0.25, 0.5, 0.75, 1.0)
SKIP_WEIGHTS = (0.25, 0.5, 0.75, 1.0)
MIN_CELLS_PER_SAMPLE = 10
FDR_THRESHOLD = 0.05
EFFECT_THRESHOLD = 0.2
BATCH_SIZE = 1024

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOG = logging.getLogger("signal_preservation")


def dense(x) -> np.ndarray:
    return x.toarray() if sp.issparse(x) else np.asarray(x)


def log_cpm(counts) -> np.ndarray:
    x = dense(counts).astype(np.float64, copy=False)
    library = x.sum(axis=1, keepdims=True)
    cpm = np.divide(x * 1e6, library, out=np.zeros_like(x), where=library > 0)
    return np.log2(cpm + 1).astype(np.float32)


def simplex_normalize_log_cpm(expression: np.ndarray) -> np.ndarray:
    """Return log2(CPM+1) after restoring each cell to a 1e6 CPM simplex."""
    cpm = np.maximum(np.exp2(expression.astype(np.float64)) - 1, 0)
    totals = cpm.sum(axis=1, keepdims=True)
    normalized = np.divide(cpm * 1e6, totals, out=np.zeros_like(cpm), where=totals > 0)
    return np.log2(normalized + 1).astype(np.float32)


def load_scenario(scenario: int):
    directory = SCENARIO7 if scenario == 7 else SIM / f"scenario{scenario}"
    return sc.read_h5ad(directory / "data.h5ad")


def decode_log_expression(model, target_codes: np.ndarray) -> np.ndarray:
    """Decode cells with supplied batch codes, returning log2(CPM+1)."""
    x = model._X_input
    n_cells, n_genes = x.shape
    result = np.empty((n_cells, n_genes), dtype=np.float32)
    encoder, decoder = model.encoder, model.decoder
    encoder.to(model.device).eval()
    decoder.to(model.device).eval()
    with torch.inference_mode():
        for start in range(0, n_cells, BATCH_SIZE):
            stop = min(start + BATCH_SIZE, n_cells)
            xb = x[start:stop]
            if sp.issparse(xb):
                xb = xb.toarray()
            xt = torch.as_tensor(np.asarray(xb, dtype=np.float32), device=model.device)
            z = encoder(xt)
            batches = torch.as_tensor(target_codes[start:stop], dtype=torch.long, device=model.device)
            rho = decoder.get_rho(z, batch=batches)
            result[start:stop] = torch.log2(rho * 1e6 + 1).cpu().numpy()
    return result


def install_residual_monkeypatch(model, raw_log: np.ndarray, delta: np.ndarray, alpha: float):
    """Patch this instance's public correction method for one alpha value."""
    def patched(self, *args, **kwargs):
        return np.maximum(raw_log + alpha * delta, 0).astype(np.float32, copy=False)

    model.corrected_expression = MethodType(patched, model)


def condition_centered_delta(delta: np.ndarray, adata) -> np.ndarray:
    """Remove the sample-average correction within each known condition.

    This diagnostic constraint prevents a batch correction from changing the
    condition contrast used by the downstream DE test. Centering is performed
    over independent samples, so every sample contributes equally.
    """
    samples = adata.obs["sample"].astype(str).to_numpy()
    conditions = adata.obs["condition"].astype(str).to_numpy()
    sample_rows = []
    for sample in pd.unique(samples):
        mask = samples == sample
        condition_set = np.unique(conditions[mask])
        if len(condition_set) != 1:
            raise ValueError(f"Sample {sample!r} spans conditions {condition_set.tolist()}")
        sample_rows.append((sample, condition_set[0], mask, delta[mask].mean(axis=0)))
    condition_mean = {}
    for condition in pd.unique(conditions):
        profile_shifts = [row[3] for row in sample_rows if row[1] == condition]
        condition_mean[condition] = np.mean(profile_shifts, axis=0)
    centered = delta.copy()
    for _, condition, mask, _ in sample_rows:
        centered[mask] -= condition_mean[condition].astype(centered.dtype)
    return centered


def sample_profiles(expression: np.ndarray, adata) -> tuple[np.ndarray, np.ndarray]:
    obs = adata.obs
    samples: list[tuple[str, str, np.ndarray]] = []
    sample_ids = obs["sample"].astype(str).to_numpy()
    conditions = obs["condition"].astype(str).to_numpy()
    for sample in pd.unique(sample_ids):
        mask = sample_ids == sample
        present = np.unique(conditions[mask])
        if len(present) != 1:
            raise ValueError(f"Sample {sample!r} spans conditions {present.tolist()}")
        if int(mask.sum()) >= MIN_CELLS_PER_SAMPLE:
            samples.append((sample, present[0], expression[mask].mean(axis=0)))
    ordered_conditions = sorted({row[1] for row in samples}, reverse=True)
    if len(ordered_conditions) != 2:
        raise ValueError(f"Expected two conditions; got {ordered_conditions}")
    groups = [np.stack([row[2] for row in samples if row[1] == condition])
              for condition in ordered_conditions]
    if min(map(len, groups)) < 2:
        raise ValueError("Need at least two independent samples in each group")
    return groups[0], groups[1]


def de_statistics(expression: np.ndarray, adata):
    g1, g2 = sample_profiles(expression, adata)
    effect = g1.mean(axis=0) - g2.mean(axis=0)
    p = ttest_ind(g1, g2, axis=0, equal_var=True, nan_policy="omit").pvalue
    p = np.nan_to_num(p, nan=1.0, posinf=1.0, neginf=0.0).clip(0, 1)
    q = false_discovery_control(p, method="bh")
    called = (q < FDR_THRESHOLD) & (np.abs(effect) >= EFFECT_THRESHOLD)
    truth = adata.var["is_de_gene"].to_numpy(bool)
    metrics = {
        "precision": precision_score(truth, called, zero_division=0),
        "recall": recall_score(truth, called, zero_division=0),
        "f1": f1_score(truth, called, zero_division=0),
        "n_called": int(called.sum()),
        "n_true": int(truth.sum()),
        "n_tp": int((truth & called).sum()),
    }
    return effect, p, q, metrics


def paired_reference_metrics(expression: np.ndarray, reference: np.ndarray, adata):
    mse = float(np.mean((expression.astype(np.float64) - reference.astype(np.float64)) ** 2))
    gene_rmse = np.sqrt(np.mean((expression - reference) ** 2, axis=0))
    de = adata.var["is_de_gene"].to_numpy(bool)
    null = ~de
    return {
        "counterfactual_rmse_all": float(np.sqrt(mse)),
        "counterfactual_rmse_de": float(np.sqrt(np.mean(gene_rmse[de] ** 2))),
        "counterfactual_rmse_null": float(np.sqrt(np.mean(gene_rmse[null] ** 2))),
    }


def evaluate_expression(scenario: int, name: str, expression: np.ndarray,
                        reference: np.ndarray, adata,
                        predicted_delta: np.ndarray | None = None) -> dict:
    effect, _, _, de = de_statistics(expression, adata)
    ref_effect, _, _, _ = de_statistics(reference, adata)
    truth_effect = adata.var["de_log2fc"].to_numpy(float)
    is_de = adata.var["is_de_gene"].to_numpy(bool)
    valid = is_de & np.isfinite(effect) & np.isfinite(truth_effect)
    correlation = float(np.corrcoef(effect[valid], ref_effect[valid])[0, 1]) if valid.sum() > 1 else np.nan
    truth_corr = float(np.corrcoef(effect[valid], truth_effect[valid])[0, 1]) if valid.sum() > 1 else np.nan
    effect_error = effect - ref_effect
    null = ~is_de
    row = {"scenario": scenario, "variant": name, **de,
           "lfc_corr_vs_no_batch": correlation,
           "lfc_corr_vs_injected_log2fc": truth_corr,
           "effect_rmse_vs_no_batch_de": float(np.sqrt(np.mean(effect_error[is_de] ** 2))),
           "effect_rmse_vs_no_batch_null": float(np.sqrt(np.mean(effect_error[null] ** 2))),
           **paired_reference_metrics(expression, reference, adata)}
    if predicted_delta is not None:
        true_delta = reference - log_cpm(adata.layers["counts"])
        for label, mask in (("all", np.ones(len(is_de), dtype=bool)), ("de", is_de), ("null", null)):
            a, b = predicted_delta[:, mask].ravel(), true_delta[:, mask].ravel()
            row[f"delta_corr_vs_counterfactual_{label}"] = float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else np.nan
            row[f"delta_rmse_vs_counterfactual_{label}"] = float(np.sqrt(np.mean((a - b) ** 2)))
    return row
    return row


def main():
    rows = []
    gene_rows = []
    for scenario in range(1, 17):
        LOG.info("Scenario %d", scenario)
        adata = load_scenario(scenario)
        model_path = MODELS / f"scenario{scenario}" / "scdistill" / "model"
        from scdistill import Distiller

        model = Distiller.load(str(model_path), adata=adata)
        raw = log_cpm(adata.layers["counts"])
        reference = log_cpm(adata.layers["counts_no_batch"])
        batch_codes = np.asarray(model._batch_labels, dtype=np.int64)
        actual = decode_log_expression(model, batch_codes)
        target = decode_log_expression(
            model, np.full(len(batch_codes), TARGET_BATCH, dtype=np.int64)
        )
        delta = target - actual
        direct = model.corrected_expression(target_batch=TARGET_BATCH)

        variants = {"Raw": raw, "current_direct_decoder": direct}
        for alpha in ALPHAS:
            install_residual_monkeypatch(model, raw, delta, alpha)
            variants[f"correction_dose_{alpha:g}"] = model.corrected_expression()
            variants[f"simplex_dose_{alpha:g}"] = simplex_normalize_log_cpm(
                raw + alpha * delta
            )
        centered_delta = condition_centered_delta(delta, adata)
        for alpha in ALPHAS:
            variants[f"condition_centered_dose_{alpha:g}"] = (
                raw + alpha * centered_delta
            ).astype(np.float32)
        for weight in SKIP_WEIGHTS:
            # A gene-space identity skip with a tunable residual gate:
            # decoder(target) + weight * (observed - decoder(observed batch)).
            # 0 is the current full decoder reconstruction; 1 preserves the
            # entire observation residual and transfers only batch-specific
            # prediction differences.
            expression = target + weight * (raw - actual)
            variants[f"residual_gate_{weight:g}"] = np.maximum(expression, 0).astype(np.float32)

        for name, expression in variants.items():
            if name.startswith("correction_dose_"):
                candidate_delta = float(name.rsplit("_", 1)[1]) * delta
            elif name.startswith("condition_centered_dose_"):
                candidate_delta = float(name.rsplit("_", 1)[1]) * centered_delta
            else:
                candidate_delta = None
            rows.append(evaluate_expression(scenario, name, expression, reference, adata,
                                            predicted_delta=candidate_delta))
            effect, pval, fdr, _ = de_statistics(expression, adata)
            gene_rows.append(pd.DataFrame({
                "scenario": scenario,
                "variant": name,
                "gene": adata.var_names.astype(str),
                "truth": adata.var["is_de_gene"].to_numpy(bool),
                "injected_log2fc": adata.var["de_log2fc"].to_numpy(float),
                "estimated_effect": effect,
                "pval": pval,
                "fdr": fdr,
            }))

        del model, adata, raw, reference, actual, target, direct, delta, centered_delta, variants
        gc.collect()

    per_scenario = pd.DataFrame(rows)
    per_scenario.to_csv(OUT / "residual_preservation_by_scenario.csv", index=False)
    pd.concat(gene_rows, ignore_index=True).to_csv(
        OUT / "residual_preservation_gene_effects.csv.gz", index=False, compression="gzip"
    )
    summary = per_scenario.groupby("variant", sort=False).agg(
        n_scenarios=("scenario", "nunique"),
        mean_precision=("precision", "mean"),
        mean_recall=("recall", "mean"),
        mean_f1=("f1", "mean"),
        mean_counterfactual_rmse=("counterfactual_rmse_all", "mean"),
        mean_de_rmse=("counterfactual_rmse_de", "mean"),
        mean_null_rmse=("counterfactual_rmse_null", "mean"),
    ).reset_index()
    summary.to_csv(OUT / "residual_preservation_summary.csv", index=False)
    LOG.info("Summary:\n%s", summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    wins = per_scenario.pivot(index="scenario", columns="variant", values="f1")
    for variant in wins.columns:
        if variant != "Raw":
            LOG.info("%s F1 wins vs Raw: %d/%d; all strict wins: %s",
                     variant, int((wins[variant] > wins["Raw"]).sum()), len(wins),
                     bool((wins[variant] > wins["Raw"]).all()))


if __name__ == "__main__":
    main()
