"""Summarize a frozen V3 candidate on fresh independent-seed simulations."""

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=46)
    parser.add_argument("--workdir", type=Path)
    parser.add_argument("--suffix", default="full_v3",
                        help="Per-scenario CSV suffix, e.g. full_v4")
    args = parser.parse_args()
    work = args.workdir or Path(f"/tmp/scdistill_signal_seed{args.seed}")
    rows = []
    for scenario in range(1, 17):
        data = pd.read_csv(work / f"scenario{scenario}_{args.suffix}.csv")
        v3_method = str(data["selected_method_v3"].iloc[0])
        candidates = {
            "Raw": data[data.variant == "Raw"].iloc[0],
            "current_direct": data[data.variant == "current_direct_target0"].iloc[0],
            "V3": data[data.variant == f"frozen_adaptive_v3_{v3_method}"].iloc[0],
        }
        if "selected_method_v4" in data.columns:
            v4_method = str(data["selected_method_v4"].iloc[0])
            candidates["V4"] = data[
                data.variant == f"frozen_adaptive_v4_{v4_method}"
            ].iloc[0]
        if "selected_method_v5" in data.columns:
            v5_method = str(data["selected_method_v5"].iloc[0])
            candidates["V5"] = data[
                data.variant == f"frozen_adaptive_v5_{v5_method}"
            ].iloc[0]
        for name, row in candidates.items():
            rows.append({
                "seed": args.seed,
                "scenario": scenario,
                "variant": name,
                "selected_branch": row.variant,
                **{
                    col: row[col]
                    for col in data.columns
                    if (col.startswith("pseudobulk_")
                        or col in {
                            "f1", "precision", "recall",
                            "lfc_corr_vs_no_batch",
                            "lfc_corr_vs_injected_log2fc",
                            "effect_rmse_vs_no_batch_de",
                            "effect_rmse_vs_no_batch_null",
                            "counterfactual_rmse_all",
                            "counterfactual_rmse_de",
                            "counterfactual_rmse_null",
                        })
                },
            })
    result = pd.DataFrame(rows)
    out = Path(__file__).resolve().parent / f"output/heldout_seed{args.seed}_v3_v5_comparison.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out, index=False)
    for test in ("student_t", "wilcoxon"):
        metric = f"pseudobulk_{test}_f1"
        wide = result.pivot(index="scenario", columns="variant", values=metric)
        for candidate in [name for name in ("V3", "V4", "V5") if name in wide]:
            delta = wide[candidate] - wide.Raw
            print(
                f"\n{test}: {candidate} wins/ties/losses "
                f"{int((delta > 0).sum())}/{int((delta == 0).sum())}/{int((delta < 0).sum())}; "
                f"mean F1 Raw={wide.Raw.mean():.3f}, {candidate}={wide[candidate].mean():.3f}; "
                f"minimum delta={delta.min():.4f}"
            )
            print(pd.DataFrame({"Raw": wide.Raw, candidate: wide[candidate],
                                "delta": delta})
                  .to_string(float_format=lambda x: f"{x:.3f}"))
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
