"""Combine the independently trained seed-45 full-scenario V3 results."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def main() -> None:
    work = Path("/tmp/scdistill_signal_seed45")
    rows = []
    for scenario in range(1, 17):
        if scenario in (1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12):
            path = work / f"scenario{scenario}_full_v3.csv"
            v3_prefix = "frozen_adaptive_v3_"
        elif scenario == 7:
            path = work / "scenario7_pseudobulk.csv"
            v3_prefix = "neutral_add_simplex_alpha0.5"
        else:
            path = work / f"scenario{scenario}_pseudobulk.csv"
            # V3 only differs from V2 on the low-baseline branch.
            v3_prefix = "frozen_adaptive_v2_"
        data = pd.read_csv(path)
        candidates = {
            "Raw": data[data.variant == "Raw"].iloc[0],
            "current_direct": data[data.variant == "current_direct_target0"].iloc[0],
            "V3": data[data.variant.str.startswith(v3_prefix)].iloc[0],
        }
        for name, row in candidates.items():
            rows.append({
                "seed": 45,
                "scenario": scenario,
                "variant": name,
                "selected_branch": row.variant,
                "pseudobulk_student_t_f1": row.pseudobulk_student_t_f1,
                "pseudobulk_student_t_precision": row.pseudobulk_student_t_precision,
                "pseudobulk_student_t_recall": row.pseudobulk_student_t_recall,
                "pseudobulk_wilcoxon_f1": row.pseudobulk_wilcoxon_f1,
                "pseudobulk_wilcoxon_precision": row.pseudobulk_wilcoxon_precision,
                "pseudobulk_wilcoxon_recall": row.pseudobulk_wilcoxon_recall,
            })
    result = pd.DataFrame(rows)
    out = Path(__file__).resolve().parent / "output/heldout_seed45_all_scenarios_v3.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out, index=False)
    for test in ("student_t", "wilcoxon"):
        metric = f"pseudobulk_{test}_f1"
        wide = result.pivot(index="scenario", columns="variant", values=metric)
        delta = wide.V3 - wide.Raw
        print(f"\n{test}: V3 wins/ties/losses "
              f"{int((delta > 0).sum())}/{int((delta == 0).sum())}/{int((delta < 0).sum())}; "
              f"mean F1 Raw={wide.Raw.mean():.3f}, V3={wide.V3.mean():.3f}")
        print(pd.DataFrame({"Raw": wide.Raw, "V3": wide.V3, "delta": delta})
              .to_string(float_format=lambda x: f"{x:.3f}"))
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
