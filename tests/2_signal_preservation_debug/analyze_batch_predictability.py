"""Summarize observable batch/bio geometry for designing an adaptive patch."""

from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc

from run_residual_preservation import SIM, SCENARIO7, log_cpm

OUT = Path(__file__).resolve().parent / "output"


def main():
    records = []
    for scenario in range(1, 17):
        directory = SCENARIO7 if scenario == 7 else SIM / f"scenario{scenario}"
        adata = sc.read_h5ad(directory / "data.h5ad")
        raw = log_cpm(adata.layers["counts"])
        obs = adata.obs
        sample_ids = obs["sample"].astype(str).to_numpy()
        batches = obs["batch"].astype(str).to_numpy()
        conditions = obs["condition"].astype(str).to_numpy()
        sample_rows, sample_profiles = [], []
        for sample in pd.unique(sample_ids):
            mask = sample_ids == sample
            sample_rows.append((sample, np.unique(batches[mask])[0],
                                np.unique(conditions[mask])[0]))
            sample_profiles.append(raw[mask].mean(axis=0))
        meta = pd.DataFrame(sample_rows, columns=["sample", "batch", "condition"])
        profiles = np.stack(sample_profiles)
        b_levels, c_levels = sorted(meta.batch.unique()), sorted(meta.condition.unique())
        means, supports = {}, {}
        within_var = []
        for condition in c_levels:
            for batch in b_levels:
                ix = (meta.condition.to_numpy() == condition) & (meta.batch.to_numpy() == batch)
                if ix.any():
                    means[(condition, batch)] = profiles[ix].mean(axis=0)
                    supports[(condition, batch)] = int(ix.sum())
                    if ix.sum() > 1:
                        within_var.append(profiles[ix].var(axis=0, ddof=1))
        batch_components = []
        for condition in c_levels:
            available = [b for b in b_levels if (condition, b) in means]
            center = np.mean([means[(condition, b)] for b in available], axis=0)
            batch_components.extend([means[(condition, b)] - center for b in available])
        batch_rms = float(np.sqrt(np.mean(np.stack(batch_components) ** 2))) if batch_components else np.nan
        condition_means = []
        for condition in c_levels:
            available = [b for b in b_levels if (condition, b) in means]
            condition_means.append(np.mean([means[(condition, b)] for b in available], axis=0))
        bio_rms = float(np.sqrt(np.mean((condition_means[1] - condition_means[0]) ** 2))) if len(condition_means) == 2 else np.nan
        if len(condition_means) == 2:
            control_mean, treated_mean = condition_means
            lowbase_fraction = float(np.mean((control_mean < 0.5) & (treated_mean > control_mean + 1.0)))
        else:
            lowbase_fraction = np.nan
        common_batches = [b for b in b_levels if all((c, b) in means for c in c_levels)]
        if len(c_levels) == 2 and len(common_batches) >= 2:
            ref = common_batches[0]
            contrasts = [means[(c_levels[i], b)] - means[(c_levels[i], ref)]
                         for i in range(2) for b in common_batches[1:]]
            if len(contrasts) >= 2:
                c0 = np.concatenate([contrasts[i].ravel() for i in range(len(common_batches) - 1)])
                c1 = np.concatenate([contrasts[i].ravel() for i in range(len(common_batches) - 1, 2 * (len(common_batches) - 1))])
                consistency = float(np.corrcoef(c0, c1)[0, 1]) if np.std(c0) and np.std(c1) else np.nan
            else:
                consistency = np.nan
        else:
            consistency = np.nan
        records.append({
            "scenario": scenario,
            "n_samples": len(meta),
            "batch_condition_support": sum(supports.values()) / (len(c_levels) * len(b_levels) * 3),
            "batch_rms": batch_rms,
            "bio_rms": bio_rms,
            "batch_to_bio_ratio": batch_rms / (bio_rms + 1e-12),
            "lowbaseline_feature_fraction": lowbase_fraction,
            "condition_batch_consistency": consistency,
            "within_replicate_sd_rms": float(np.sqrt(np.mean(np.concatenate(within_var)))) if within_var else np.nan,
        })
        del adata, raw
    result = pd.DataFrame(records)
    result.to_csv(OUT / "batch_predictability_features.csv", index=False)
    print(result.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
