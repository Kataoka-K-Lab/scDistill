"""Score a design-overlap-gated residual-preserving correction on seeds 45–47.

This is development analysis: the correction dose is alpha=1 when every
batch contains samples from every condition, and alpha=0.75 otherwise. It
uses no simulated DE labels when choosing the dose.
"""

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
SEED_DATA = {
    45: Path("/tmp/scdistill_signal_seed45/generator/results"),
    46: Path("/tmp/scdistill_signal_seed46/generator/results"),
    47: Path("/tmp/scdistill_signal_seed47/generator/results"),
}


def overlap_fraction(path: Path) -> float:
    data = ad.read_h5ad(path, backed="r")
    sample_meta = data.obs.drop_duplicates("sample")
    table = pd.crosstab(sample_meta["batch"].astype(str),
                        sample_meta["condition"].astype(str))
    value = float((table > 0).all(axis=1).mean())
    data.file.close()
    return value


def main() -> None:
    rows = []
    for seed, data_root in SEED_DATA.items():
        for scenario in range(1, 17):
            if seed == 45:
                source = ROOT / "output" / f"heldout_seed45_scenario{scenario}_current.csv"
            else:
                source = Path(f"/tmp/scdistill_signal_seed{seed}/scenario{scenario}_full_v3.csv")
            data = pd.read_csv(source)
            overlap = overlap_fraction(data_root / f"scenario{scenario}/data.h5ad")
            dose = 1.0 if overlap >= 1.0 else 0.75
            variant = f"neutral_add_simplex_alpha{dose:g}"
            for name in ("Raw", "V3", "overlap_gated_full_dose"):
                if name == "Raw":
                    row = data[data.variant == "Raw"].iloc[0]
                elif name == "V3":
                    if "selected_method_v3" in data:
                        method = str(data["selected_method_v3"].iloc[0])
                        row = data[data.variant == f"frozen_adaptive_v3_{method}"].iloc[0]
                    else:
                        v3_method = data[data.variant.str.startswith("frozen_adaptive_v2_")].variant
                        # For seed 45, the archived candidate table has the
                        # V3 branch in the appended full-scenario summary.
                        v3_table = pd.read_csv(ROOT / "output/heldout_seed45_all_scenarios_v3.csv")
                        row = v3_table[(v3_table.scenario == scenario)
                                       & (v3_table.variant == "V3")].iloc[0]
                else:
                    row = data[data.variant == variant].iloc[0]
                values = {
                    "seed": seed,
                    "scenario": scenario,
                    "variant": name,
                    "selected_dose": dose if name == "overlap_gated_full_dose" else np.nan,
                    "condition_batch_overlap_fraction": overlap,
                }
                for col in data.columns:
                    if col.startswith("pseudobulk_") or col in {
                        "f1", "precision", "recall", "lfc_corr_vs_no_batch",
                        "effect_rmse_vs_no_batch_de", "effect_rmse_vs_no_batch_null",
                        "counterfactual_rmse_de", "counterfactual_rmse_null",
                    }:
                        if col in row.index:
                            values[col] = row[col]
                rows.append(values)
    result = pd.DataFrame(rows)
    out = ROOT / "output/overlap_gated_dose_development.csv"
    result.to_csv(out, index=False)
    for test in ("student_t", "wilcoxon"):
        metric = f"pseudobulk_{test}_f1"
        pivot = result.pivot(index=["seed", "scenario"], columns="variant", values=metric)
        delta = pivot["overlap_gated_full_dose"] - pivot.Raw
        print(f"{test}: overlap-gated dose strict wins {int((delta > 0).sum())}/{len(delta)}, "
              f"ties {int((delta == 0).sum())}, mean Raw={pivot.Raw.mean():.3f}, "
              f"candidate={pivot['overlap_gated_full_dose'].mean():.3f}, "
              f"min delta={delta.min():.3f}")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
