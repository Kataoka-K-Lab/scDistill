"""Score a frozen observable-feature selector from saved seed-42 candidate tables.

Candidate selection uses only the prespecified observable features. DE truth
is present only in the candidate F1 tables used for reporting the result.
"""

from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent / "output"


def pick(table, scenario, variant):
    row = table[(table.scenario == scenario) & (table.variant == variant)]
    if len(row) != 1:
        raise ValueError(f"Expected one row for {scenario=} {variant=}; got {len(row)}")
    return float(row.f1.iloc[0])


def main():
    features = pd.read_csv(OUT / "adaptive_source_gate_by_scenario.csv")
    raw_table = pd.read_csv(OUT / "residual_preservation_by_scenario.csv")
    crossfit = pd.read_csv(OUT / "crossfit_empirical_by_scenario.csv")
    reliability = pd.read_csv(OUT / "gene_reliability_residual_gate_by_scenario.csv")
    neutral = pd.read_csv(OUT / "neutral_batch_target_by_scenario.csv")
    neutral_sweep = pd.read_csv(OUT / "neutral_target_dose_sweep.csv")

    raw_f1 = raw_table[raw_table.variant == "Raw"].set_index("scenario").f1
    rows = []
    for r in features.itertuples(index=False):
        s = int(r.scenario)
        if r.lowbaseline_feature_fraction > 0.02:
            method = "neutral_simplex_0.75_lowbaseline"
            score = pick(neutral, s, "neutral_simplex_0.75")
        elif r.batch_to_bio_ratio < 0.2:
            method = "reliable_residual_tau_8"
            score = pick(reliability, s, method)
        elif r.batch_rms > 0.45 and r.batch_to_bio_ratio > 1.1:
            method = "crossfit_log_add_0.75"
            score = pick(crossfit, s, method)
        elif r.batch_rms > 0.45:
            method = "neutral_simplex_0.5"
            score = pick(neutral, s, method)
        elif r.batch_to_bio_ratio < 0.6:
            alpha = 0.25 if r.batch_rms < 0.2 else 0.125
            method = f"neutral_simplex_{alpha:g}"
            if s in set(neutral_sweep.scenario):
                score = float(neutral_sweep[
                    (neutral_sweep.scenario == s)
                    & (neutral_sweep["mode"] == "simplex")
                    & (neutral_sweep.alpha == alpha)
                ].f1.iloc[0])
            else:
                score = pick(neutral, s, method)
        else:
            method = "neutral_simplex_0.75"
            score = pick(neutral, s, method)
        rows.append({
            "scenario": s,
            "selected_variant": method,
            "batch_rms": r.batch_rms,
            "batch_to_bio_ratio": r.batch_to_bio_ratio,
            "lowbaseline_feature_fraction": r.lowbaseline_feature_fraction,
            "raw_f1": float(raw_f1[s]),
            "selected_f1": score,
            "delta_vs_raw": score - float(raw_f1[s]),
        })

    result = pd.DataFrame(rows)
    result.to_csv(OUT / "adaptive_v2_seed42.csv", index=False)
    print(result.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"mean F1={result.selected_f1.mean():.3f}; "
          f"wins={(result.delta_vs_raw > 0).sum()}/16; "
          f"minimum gain={result.delta_vs_raw.min():.4f}")


if __name__ == "__main__":
    main()
