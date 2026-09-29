"""Select correction dose using held-out matched-sample batch agreement.

For each non-reference-batch sample, hold its sample profile out and compare
its corrected expression with reference-batch samples of the same known
condition (and age group where available). Correction dose is selected from
this integration loss only; DE truth labels are used only after selection to
score DE F1. This tests whether sample-level reproducibility can choose a
useful correction strength without optimizing on DE labels.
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
    simplex_normalize_log_cpm, de_statistics,
)

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(parents=True, exist_ok=True)
ALPHAS = np.round(np.linspace(0, 1, 21), 3)


def sample_profiles(expression: np.ndarray, adata, batch_codes: np.ndarray):
    obs = adata.obs
    sample_ids = obs["sample"].astype(str).to_numpy()
    conditions = obs["condition"].astype(str).to_numpy()
    batches = np.asarray(batch_codes)
    covariates = [k for k in ("condition", "age_group") if k in obs]
    metadata, profiles = [], []
    for sample in pd.unique(sample_ids):
        mask = sample_ids == sample
        if len(np.unique(batches[mask])) != 1:
            raise ValueError(f"Sample {sample!r} spans batches")
        if len(np.unique(conditions[mask])) != 1:
            raise ValueError(f"Sample {sample!r} spans conditions")
        row = {k: str(obs[k].astype(str).to_numpy()[np.flatnonzero(mask)[0]])
               for k in covariates}
        row["sample"] = sample
        row["batch_code"] = int(batches[mask][0])
        metadata.append(row)
        profiles.append(expression[mask].mean(axis=0))
    return pd.DataFrame(metadata), np.stack(profiles)


def fold_losses(profiles: np.ndarray, metadata: pd.DataFrame, target_code: int = 0):
    losses = []
    supported = 0
    reference = metadata.batch_code.to_numpy() == target_code
    biological_keys = [k for k in ("condition", "age_group") if k in metadata]
    for i, row in metadata.iterrows():
        if int(row.batch_code) == target_code:
            continue
        matched = reference.copy()
        for key in biological_keys:
            matched &= metadata[key].to_numpy() == row[key]
        if not matched.any():
            continue
        ref_profile = profiles[matched].mean(axis=0)
        losses.append(float(np.mean((profiles[i] - ref_profile) ** 2)))
        supported += 1
    return losses


def main():
    from scdistill import Distiller

    records, fold_records = [], []
    for scenario in range(1, 17):
        directory = SCENARIO7 if scenario == 7 else SIM / f"scenario{scenario}"
        adata = sc.read_h5ad(directory / "data.h5ad")
        raw = log_cpm(adata.layers["counts"])
        model = Distiller.load(str(MODELS / f"scenario{scenario}" / "scdistill" / "model"), adata=adata)
        codes = np.asarray(model._batch_labels, dtype=np.int64)
        actual = decode_log_expression(model, codes)
        target = decode_log_expression(model, np.zeros(len(codes), dtype=np.int64))
        delta = target - actual

        alpha_losses = {}
        alpha_f1 = {}
        for mode in ("log_add", "simplex"):
            for alpha in ALPHAS:
                expression = raw + alpha * delta
                if mode == "simplex":
                    expression = simplex_normalize_log_cpm(expression)
                metadata, profiles = sample_profiles(expression, adata, codes)
                losses = fold_losses(profiles, metadata)
                alpha_losses[(mode, alpha)] = losses
                _, _, _, metric = de_statistics(expression, adata)
                alpha_f1[(mode, alpha)] = metric["f1"]
                for fold_id, loss in enumerate(losses):
                    fold_records.append({"scenario": scenario, "mode": mode,
                                         "alpha": alpha, "fold": fold_id,
                                         "matched_cv_mse": loss})
        for mode in ("log_add", "simplex"):
            valid = []
            for (m, alpha), fold_loss in alpha_losses.items():
                if m == mode and fold_loss:
                    valid.append((alpha, float(np.mean(fold_loss)), fold_loss))
            if valid:
                best_alpha, min_loss, best_folds = min(valid, key=lambda x: x[1])
                one_se = (float(np.std(best_folds, ddof=1) / np.sqrt(len(best_folds)))
                          if len(best_folds) > 1 else 0.0)
                eligible = [entry for entry in valid if entry[1] <= min_loss + one_se]
                selected, selected_loss, selected_folds = min(eligible, key=lambda x: x[0])
                selected_support = len(selected_folds)
            else:
                best_alpha, selected, selected_loss = 0.0, 0.0, np.nan
                min_loss, one_se, selected_support = np.nan, np.nan, 0
            records.append({
                "scenario": scenario, "mode": mode,
                "selected_alpha_one_se": selected,
                "selected_cv_mse_one_se": selected_loss,
                "n_heldout_samples": selected_support,
                "min_cv_alpha": best_alpha,
                "min_cv_mse": min_loss,
                "one_se": one_se,
                "f1_one_se": alpha_f1[(mode, selected)],
                "f1_min_cv": alpha_f1[(mode, best_alpha)],
                "f1_raw": alpha_f1[(mode, 0.0)],
                "strict_win_one_se": alpha_f1[(mode, selected)] > alpha_f1[(mode, 0.0)],
            })
        del adata, model, raw, actual, target, delta
        gc.collect()

    pd.DataFrame(records).to_csv(OUT / "matched_sample_cv_selected.csv", index=False)
    pd.DataFrame(fold_records).to_csv(OUT / "matched_sample_cv_dose_grid.csv", index=False)
    print(pd.DataFrame(records).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    for mode, group in pd.DataFrame(records).groupby("mode"):
        print(f"{mode}: mean one-SE F1={group.f1_one_se.mean():.3f}; "
              f"wins={group.strict_win_one_se.sum()}/16")


if __name__ == "__main__":
    main()
