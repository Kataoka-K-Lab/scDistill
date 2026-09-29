# scDistill signal-preservation experiments

This directory contains isolated diagnostic experiments for locating signal
loss in the existing PCA/Harmony → student encoder → conditional decoder
pipeline. They load the already-trained benchmark models and monkey-patch only
the inference-time expression correction; no package source, benchmark result,
or trained model is overwritten.

The first hypothesis tested is that decoding every cell from the low-dimensional
student representation discards gene-level biological residuals that the
representation cannot encode. Two equivalent endpoints and two interpolation
families are compared. A conservative correction-dose patch keeps the observed
expression and applies only a fraction of the decoder's estimated batch contrast:

`corrected = observed + alpha * (decode(target_batch) - decode(observed_batch))`

A second family tests an explicit gene-space residual skip:

`corrected = decode(target_batch) + kappa * (observed - decode(observed_batch))`

The experiment compares these patches with Raw and the current direct
target-batch decoder output. It also compares every result with the simulator's paired
`counts_no_batch` counterfactual, which retains the injected condition biology
while omitting the simulated batch effect. Scenario 7 is loaded from the
archived source described in its `SCENARIO7_SOURCE_RESOLUTION.txt` record.

Run from the repository root with:

```bash
MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/run_residual_preservation.py
```

Outputs are written beneath `tests/2_signal_preservation_debug/output/`.

See [REPORT.md](REPORT.md) for the current results, failure-mode analysis, and
the architecture direction supported by these experiments. A second diagnostic
patch compares the model translation with an observed-data batch regression:

```bash
MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/run_covariate_residual_patch.py
MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/run_sample_shrunken_batch_patch.py
MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/run_model_dose_sweep.py
MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/run_variance_floor_patch.py
MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/run_variance_floor_sweep.py
MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/run_matched_sample_cv.py
MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/run_neutral_batch_target.py
MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/run_neutral_target_sweep.py
MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/run_gene_reliability_residual_gate.py
MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/run_crossfit_empirical_patch.py
MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/analyze_batch_predictability.py
MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/run_adaptive_source_gate.py
MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/summarize_adaptive_v2_seed42.py
MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/bootstrap_candidate_stability.py
MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/run_crossfit_reliability_gate.py
MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/run_compositional_ratio_patch.py
MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/run_constant_decoder_shift.py
```

For a new simulated seed, generate data without touching the repository's
benchmark data and train fresh models for selected scenarios:

```bash
MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/generate_independent_seed.py 44 13 14 15 16 --workdir /tmp/scdistill_signal_seed44
MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/validate_heldout_seed.py /tmp/scdistill_signal_seed44/generator/results/scenario13/data.h5ad 13 44 --output /tmp/scdistill_signal_seed44/scenario13.csv
MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/generate_independent_seed.py 45 13 14 15 16 --workdir /tmp/scdistill_signal_seed45
for s in 13 14 15 16; do
  MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/validate_heldout_seed.py "/tmp/scdistill_signal_seed45/generator/results/scenario${s}/data.h5ad" "$s" 45 --output "/tmp/scdistill_signal_seed45/scenario${s}_current.csv"
done
MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/compare_raw_to_no_batch.py
MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/inspect_compositional_bias.py
MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/compare_raw_to_no_batch.py --seed45 /tmp/scdistill_signal_seed45/generator/results
MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/inspect_compositional_bias.py --seed45 /tmp/scdistill_signal_seed45/generator/results
MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/score_direct_median_centered.py
```

The fresh-model runner also accepts `--decoder shared_gene_offset` to test a
monkey-patched gene-wise batch-offset decoder. Independent-seed results and
their current limitations are in [REPORT.md](REPORT.md). It reports ordinary
CPM DE scores and a separate exploratory score after robust median condition-
effect centering under both Student t and Wilcoxon tests; the latter tests a
possible scale-normalization fix and is not treated as an established
benchmark result.

The adaptive selector is an inference-time candidate validated on one fresh
seed, not yet a production replacement. The decoder ablation is a targeted
initial test; both limitations and reproduction steps are documented in
[REPORT.md](REPORT.md).

The frozen V5 design-overlap candidate is implemented in
`validate_heldout_seed.py`. It was evaluated on all 16 scenarios for seeds
46–48 and on scenarios 5 and 11 for seed 49. The seed-49 score tables, paired
bootstraps, and pseudobulk profile sums are stored
under `output/`; the 459 MB source simulation remains in `/tmp` and is not
copied into this test directory. Re-run the focused validation with:

```bash
MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/validate_heldout_seed.py /tmp/scdistill_signal_seed49/generator/results/scenario5/data.h5ad 5 49 --output /tmp/scdistill_signal_seed49/scenario5_full_v5.csv --profiles-output /tmp/scdistill_signal_seed49/profiles/scenario5.npz
MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/bootstrap_seed46_v3.py --profiles-dir tests/2_signal_preservation_debug/output/seed49_profiles --candidate-key v5_sums --candidate-name V5 --data-seed 49 --scenarios 5 --n-boot 2000 --output tests/2_signal_preservation_debug/output/seed49_scenario5_v5_paired_bootstrap.csv
MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/validate_heldout_seed.py /tmp/scdistill_signal_seed49/generator/results/scenario11/data.h5ad 11 49 --decoder current --output /tmp/scdistill_signal_seed49/scenario11_current_v5.csv --profiles-output /tmp/scdistill_signal_seed49/profiles/scenario11_current_v5.npz
MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/bootstrap_seed46_v3.py --profiles-dir tests/2_signal_preservation_debug/output/seed49_profiles --candidate-key v5_sums --candidate-name V5 --data-seed 49 --scenarios 11 --n-boot 2000 --output tests/2_signal_preservation_debug/output/seed49_scenario11_v5_paired_bootstrap.csv
MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/validate_heldout_seed.py /tmp/scdistill_signal_seed49/generator/results/scenario11/data.h5ad 11 49 --decoder shared_gene_offset --output /tmp/scdistill_signal_seed49/scenario11_shared_offset_v5.csv --profiles-output /tmp/scdistill_signal_seed49/profiles/scenario11_shared_offset_v5.npz
MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/validate_heldout_seed.py /tmp/scdistill_signal_seed49/generator/results/scenario5/data.h5ad 5 49 --decoder shared_gene_offset --output /tmp/scdistill_signal_seed49/scenario5_shared_offset_v5.csv --profiles-output /tmp/scdistill_signal_seed49/profiles/scenario5_shared_offset_v5.npz
MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/bootstrap_seed46_v3.py --profiles-dir tests/2_signal_preservation_debug/output/seed49_profiles_shared_offset --candidate-key v5_sums --candidate-name SharedOffsetV5 --data-seed 49 --scenarios 5 --n-boot 2000 --output tests/2_signal_preservation_debug/output/seed49_scenario5_shared_offset_v5_paired_bootstrap.csv
for s in 5 11; do
  MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/validate_heldout_seed.py "/tmp/scdistill_signal_seed49/generator/results/scenario${s}/data.h5ad" "$s" 49 --model-seed 50 --decoder current --output "/tmp/scdistill_signal_seed49/scenario${s}_current_v5_model50.csv" --profiles-output "/tmp/scdistill_signal_seed49/profiles/scenario${s}_current_v5_model50.npz"
done
MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/bootstrap_seed46_v3.py --profiles-dir tests/2_signal_preservation_debug/output/seed49_model50_profiles --candidate-key v5_sums --candidate-name V5-model50 --data-seed 49 --scenarios 5 11 --n-boot 1000 --output tests/2_signal_preservation_debug/output/seed49_model50_scenario5_11_v5_paired_bootstrap.csv
```

The fresh full-scenario shared-offset decoder ablation used the same seed-46
data and training settings, changing only the test-time `Decoder` class:

```bash
for s in $(seq 1 16); do
  MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/validate_heldout_seed.py "/tmp/scdistill_signal_seed46/generator/results/scenario${s}/data.h5ad" "$s" 46 --decoder shared_gene_offset --output "/tmp/scdistill_signal_seed46/scenario${s}_shared_offset_v5.csv" --profiles-output "/tmp/scdistill_signal_seed46/profiles/scenario${s}_shared_offset_v5.npz"
done
mkdir -p /tmp/scdistill_signal_seed46/profiles_shared_offset_v5
for s in $(seq 1 16); do
  cp "/tmp/scdistill_signal_seed46/profiles/scenario${s}_shared_offset_v5.npz" "/tmp/scdistill_signal_seed46/profiles_shared_offset_v5/scenario${s}.npz"
done
MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/bootstrap_seed46_v3.py --profiles-dir /tmp/scdistill_signal_seed46/profiles_shared_offset_v5 --candidate-key v5_sums --candidate-name SharedOffsetV5 --data-seed 46 --n-boot 1000 --output tests/2_signal_preservation_debug/output/seed46_shared_offset_v5_paired_bootstrap.csv
```

The frozen V3 rule has now also been evaluated on a fresh seed-46 simulation
for all 16 scenarios with new Harmony/student fits. Recreate its summary with
`summarize_seed46_v3.py` after running the generation and per-scenario
`validate_heldout_seed.py` commands listed in `REPORT.md`.
