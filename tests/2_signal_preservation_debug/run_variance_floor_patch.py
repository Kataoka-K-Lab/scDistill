"""Check whether deterministic correction makes the sample t-test overconfident.

For each corrected matrix, calculate the usual sample-level Student test and a
diagnostic version whose pooled variance cannot fall below Raw's pooled
variance. The latter asks whether gains survive a conservative floor on
replicate-level uncertainty; it is not a replacement DE method.
"""

from __future__ import annotations

import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
from scipy.stats import t as student_t
from scipy.stats import false_discovery_control
from sklearn.metrics import f1_score, precision_score, recall_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_residual_preservation import (  # noqa: E402
    SIM, SCENARIO7, MODELS, log_cpm, decode_log_expression,
    de_statistics,
)

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(parents=True, exist_ok=True)
ALPHAS = (0.05, 0.1, 0.15, 0.2, 0.25, 0.5, 0.75)


def sample_profiles(expression: np.ndarray, adata):
    obs = adata.obs
    sample_ids = obs["sample"].astype(str).to_numpy()
    conditions = obs["condition"].astype(str).to_numpy()
    rows = []
    for sample in pd.unique(sample_ids):
        mask = sample_ids == sample
        present = np.unique(conditions[mask])
        if len(present) != 1:
            raise ValueError(f"Sample {sample!r} spans condition {present.tolist()}")
        rows.append((sample, present[0], expression[mask].mean(axis=0)))
    conds = sorted({x[1] for x in rows}, reverse=True)
    return [np.stack([x[2] for x in rows if x[1] == c]) for c in conds]


def student_metrics(expression: np.ndarray, raw: np.ndarray, adata,
                    variance_floor: bool):
    groups = sample_profiles(expression, adata)
    raw_groups = sample_profiles(raw, adata)
    a, b = groups
    ar, br = raw_groups
    effect = a.mean(axis=0) - b.mean(axis=0)
    va, vb = a.var(axis=0, ddof=1), b.var(axis=0, ddof=1)
    pooled = ((len(a) - 1) * va + (len(b) - 1) * vb) / (len(a) + len(b) - 2)
    if variance_floor:
        raw_va, raw_vb = ar.var(axis=0, ddof=1), br.var(axis=0, ddof=1)
        raw_pooled = ((len(ar) - 1) * raw_va + (len(br) - 1) * raw_vb) / (len(ar) + len(br) - 2)
        pooled = np.maximum(pooled, raw_pooled)
    se = np.sqrt(np.maximum(pooled, 0) * (1 / len(a) + 1 / len(b)))
    stat = np.divide(effect, se, out=np.zeros_like(effect), where=se > 0)
    df = len(a) + len(b) - 2
    p = 2 * student_t.sf(np.abs(stat), df=df)
    p = np.nan_to_num(p, nan=1.0, posinf=1.0, neginf=0.0).clip(0, 1)
    q = false_discovery_control(p, method="bh")
    truth = adata.var["is_de_gene"].to_numpy(bool)
    called = (q < 0.05) & (np.abs(effect) >= 0.2)
    return effect, p, q, {
        "precision": precision_score(truth, called, zero_division=0),
        "recall": recall_score(truth, called, zero_division=0),
        "f1": f1_score(truth, called, zero_division=0),
        "n_called": int(called.sum()), "n_true": int(truth.sum()),
        "n_tp": int((truth & called).sum()),
    }


def main():
    from scdistill import Distiller

    rows, gene_rows = [], []
    for scenario in range(1, 17):
        directory = SCENARIO7 if scenario == 7 else SIM / f"scenario{scenario}"
        adata = sc.read_h5ad(directory / "data.h5ad")
        raw = log_cpm(adata.layers["counts"])
        model = Distiller.load(str(MODELS / f"scenario{scenario}" / "scdistill" / "model"), adata=adata)
        batch_codes = np.asarray(model._batch_labels, dtype=np.int64)
        actual = decode_log_expression(model, batch_codes)
        target = decode_log_expression(model, np.zeros(len(batch_codes), dtype=np.int64))
        delta = target - actual
        _, _, _, raw_metric = student_metrics(raw, raw, adata, False)
        rows.append({"scenario": scenario, "variant": "Raw", "test": "Student", **raw_metric})
        for alpha in ALPHAS:
            corrected = (raw + alpha * delta).astype(np.float32)
            for floor in (False, True):
                method = "variance_floor" if floor else "ordinary_student"
                effect, p, q, metric = student_metrics(corrected, raw, adata, floor)
                variant = f"dose_{alpha:g}_{method}"
                rows.append({"scenario": scenario, "variant": variant,
                             "test": method, **metric})
                gene_rows.append(pd.DataFrame({
                    "scenario": scenario, "variant": variant,
                    "gene": adata.var_names.astype(str),
                    "truth": adata.var["is_de_gene"].to_numpy(bool),
                    "effect": effect, "pval": p, "fdr": q,
                }))
        del adata, model, raw, actual, target, delta
        gc.collect()
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "variance_floor_by_scenario.csv", index=False)
    pd.concat(gene_rows, ignore_index=True).to_csv(
        OUT / "variance_floor_gene_effects.csv.gz", index=False, compression="gzip"
    )
    print(result.groupby("variant", sort=False).agg(
        mean_f1=("f1", "mean"), mean_precision=("precision", "mean"),
        mean_recall=("recall", "mean")).to_string(float_format=lambda x: f"{x:.3f}"))
    pivot = result.pivot(index="scenario", columns="variant", values="f1")
    for method in [c for c in pivot if c != "Raw"]:
        print(f"{method}: wins={(pivot[method] > pivot.Raw).sum()}/16")


if __name__ == "__main__":
    main()
