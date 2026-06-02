"""
Compare scDistill in MSE vs NB reconstruction modes.

Runs scDistill on the simulation scenarios that ship with this repository
(simulation/results/scenario{1..6}/data.h5ad) with both reconstruction
losses, and records:

  - de_f1   (against the simulation ground truth DE list)
  - batch_correction summary (scib-metrics)
  - bio_conservation summary (scib-metrics)

Writes the result to benchmarks/6_Scalability/results/nb_vs_mse.csv.
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src"))

import anndata as ad
import torch

SIM_DIR = REPO_ROOT / "simulation/results"
OUT_CSV = REPO_ROOT / "benchmarks/6_Scalability/results/nb_vs_mse.csv"
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)


def reset_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def fit_distiller(adata: ad.AnnData, recon: str, max_epochs: int = 80):
    """Train scDistill with explicit preprocessing for each loss mode."""
    import scanpy as sc
    from scdistill import Distiller

    a = adata.copy()
    if "counts" not in a.layers:
        a.layers["counts"] = a.X.copy()

    if recon == "mse":
        # MSE expects log-normalized expression in adata.X
        a.X = a.layers["counts"].astype("float32").copy()
        sc.pp.normalize_total(a, target_sum=1e4)
        sc.pp.log1p(a)
    elif recon == "nb":
        # NB expects raw counts in adata.X
        a.X = a.layers["counts"].astype("float32").copy()

    model = Distiller(a, batch_key="batch",
                      reconstruction_loss=recon)
    model.train(max_epochs=max_epochs, verbose=False)
    return model, a


def compute_de_f1(model, adata: ad.AnnData) -> dict:
    """DE F1 against simulated ground truth (var column 'is_de_gene')."""
    truth_col = "is_de_gene" if "is_de_gene" in adata.var else "is_de"
    if truth_col not in adata.var:
        return {"de_f1": float("nan"), "de_precision": float("nan"),
                "de_recall": float("nan")}

    cond_key = "condition" if "condition" in adata.obs else "covariate"
    levels = sorted(adata.obs[cond_key].astype(str).unique())
    g1, g2 = levels[1], levels[0]

    try:
        de_df = model.differential_expression(
            groupby=cond_key,
            group1=g1,
            group2=g2,
            sample_key="sample" if "sample" in adata.obs else None,
            how="pseudobulk",
            method="wilcox",
            lfc_threshold=0.01,
        )
    except Exception as e:
        print(f"     [DE failed] {e}", flush=True)
        return {"de_f1": float("nan"), "de_precision": float("nan"),
                "de_recall": float("nan")}

    de_df = de_df.set_index("gene").reindex(adata.var_names)
    truth = adata.var[truth_col].astype(bool).values
    abs_lfc = de_df["lfc"].abs().fillna(0).values

    # ---- Threshold-free AUROC ----
    from sklearn.metrics import roc_auc_score, average_precision_score
    if truth.sum() > 0 and truth.sum() < len(truth):
        auroc = float(roc_auc_score(truth, abs_lfc))
        auprc = float(average_precision_score(truth, abs_lfc))
    else:
        auroc, auprc = float("nan"), float("nan")

    # ---- Youden-optimal F1 ----
    from sklearn.metrics import f1_score
    thresholds = np.quantile(abs_lfc, np.linspace(0.5, 0.99, 50))
    best_f1, best_thr = 0.0, 0.0
    for thr in thresholds:
        pred = abs_lfc >= thr
        if pred.sum() == 0:
            continue
        f1 = f1_score(truth, pred, zero_division=0)
        if f1 > best_f1:
            best_f1, best_thr = float(f1), float(thr)

    # Precision/recall at best F1
    pred_best = abs_lfc >= best_thr
    tp = int((pred_best & truth).sum())
    fp = int((pred_best & ~truth).sum())
    fn = int((~pred_best & truth).sum())
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec  = tp / (tp + fn) if (tp + fn) else 0.0

    return {"de_f1": best_f1,
            "de_precision": prec, "de_recall": rec,
            "auroc": auroc, "auprc": auprc,
            "best_lfc_thr": best_thr}


def main() -> None:
    # NOTE: This NB-vs-MSE comparison is obsolete under the current architecture.
    # The package converged on a single NB decoder and removed the
    # `reconstruction_loss` constructor argument and the MSE/ZINB decoder
    # variants. Running this script as-is will fail in fit_distiller() at
    # `Distiller(..., reconstruction_loss=recon)`. It is kept (rather than
    # deleted) pending a decision on whether to (a) drop the sweep and its
    # figure S02_nb_vs_mse.R, or (b) reintroduce an MSE decoder option.
    raise NotImplementedError(
        "run_nb_vs_mse.py is incompatible with the NB-only architecture: the "
        "Distiller no longer accepts reconstruction_loss=. Decide whether to "
        "drop this sweep (and figS S02_nb_vs_mse.R) or reintroduce an MSE decoder."
    )

    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    ap.add_argument("--max-epochs", type=int, default=80)
    args = ap.parse_args()

    rows = []
    for s in args.scenarios:
        p = SIM_DIR / f"scenario{s}" / "data.h5ad"
        if not p.exists():
            print(f"[SKIP] {p} not found", flush=True)
            continue
        print(f"\n=== Scenario {s} ===", flush=True)
        adata_base = ad.read_h5ad(p)
        print(f"  shape={adata_base.shape}", flush=True)

        for recon in ["mse", "nb"]:
            ad_in = adata_base.copy()
            print(f"  -> recon={recon} ...", flush=True)
            reset_memory()
            t0 = time.perf_counter()
            try:
                model, ad_proc = fit_distiller(ad_in, recon, max_epochs=args.max_epochs)
                dt = time.perf_counter() - t0
                m = compute_de_f1(model, ad_proc)
            except Exception as e:
                dt = float("nan")
                m = {"de_f1": float("nan"), "de_precision": float("nan"),
                     "de_recall": float("nan"), "auroc": float("nan"),
                     "auprc": float("nan"), "best_lfc_thr": float("nan")}
                print(f"     [FAIL] {e}", flush=True)
            row = {"scenario": s, "reconstruction_loss": recon,
                   "runtime_s": dt, **m}
            rows.append(row)
            print(f"     runtime={dt:.1f}s  F1={m['de_f1']:.3f}  "
                  f"AUROC={m['auroc']:.3f}  AUPRC={m['auprc']:.3f}", flush=True)
            del model, ad_in
            reset_memory()

        df = pd.DataFrame(rows)
        df.to_csv(OUT_CSV, index=False)
        print(f"  [checkpoint] saved -> {OUT_CSV}", flush=True)

    print(f"\nDone -> {OUT_CSV}", flush=True)


if __name__ == "__main__":
    main()
