# scDistill DE signal-preservation debugging

## What was tested

These experiments load the already-trained models and patch only inference-time
`corrected_expression`; they do not modify library code or retrain a model. Each
scenario uses one stored simulation realization. DE calls use the same test for
all candidates: independent sample means, equal-variance Student t-test, BH
FDR < 0.05, and absolute mean log2(CPM+1) difference >= 0.2. The test is a
diagnostic benchmark, not a claim that this is the final DE protocol.

The first patch retains the observed per-gene expression and adds a fraction of
scDistill's predicted batch translation:

```text
x_corrected = x_observed + alpha * (decode(z, target_batch) - decode(z, observed_batch))
```

The second diagnostic estimates an additive batch effect from the observed
logCPM matrix with a least-squares model that includes condition, cell type, and
age group where available. It shifts the observed values by a fraction of that
estimated effect. A variant also includes batch-by-biology interactions. This
second patch is a diagnostic for the source of error; it is not a scDistill
result and uses observed biological covariates.

## Results

Mean F1 is averaged equally across the 16 scenarios. “Wins” counts scenarios
where candidate F1 is strictly above Raw at the same test and thresholds.

| Candidate | Mean F1 | Wins over Raw |
|---|---:|---:|
| Raw | 0.732 | — |
| Current full decoder output | 0.714 | 9/16 |
| Residual-preserving correction, alpha=0.50 | 0.788 | 12/16 |
| Residual-preserving correction, alpha=0.75 | 0.792 | 12/16 |
| Observed batch regression, additive, alpha=0.50 | 0.811 | 13/16 |
| Observed batch regression, additive, alpha=1.00 | 0.851 | 12/16 |
| Observed batch regression, batch-by-biology, alpha=0.50 | 0.801 | 12/16 |
| Sample-level batch regression with gene-wise uncertainty shrinkage, tau=1 | 0.828 | 12/16 |
| Condition-centered scDistill correction, alpha=0.75 | 0.791 | 12/16 |
| Correction dose=0.25 with Raw-variance floor | 0.733 | 9/16 |
| Residual correction, then restore 1e6-CPM simplex, alpha=0.25 | 0.766 | 13/16 |
| Mean predicted CPM over all batches as target, simplex, alpha=0.75 | 0.808 | 12/16 |

The scDistill residual-preserving patch improves on Raw in scenarios 1–10,
12, and 15. It loses in 11, 13, 14, and 16. The additive observed-data
regression at half strength loses in 7, 11, and 16; at full strength it loses
in 7, 11, 15, and 16. No tested patch beats Raw in every scenario.

The sample-level shrinkage patch lost in 7, 11, 15, and 16. The
condition-centered model patch lost in 5, 11, 13, and 16; it helped scenario
14 slightly but cut scenario 5 F1 to 0.448. Centering the batch correction
within condition cannot be used safely where batch and condition overlap
poorly.

A finer 0.025-spaced alpha sweep on the four failing cases was run as an
explicit oracle diagnostic. It uses DE truth labels only to describe the
upper bound of this scalar-patch family; the selected dose is not deployable.
With ordinary model delta, no alpha in [0, 1] strictly beat Raw in scenario
11; its best was Raw itself (F1 0.870). The best values for scenarios 13, 14,
and 16 were only 0.364, 0.630, and 0.918, versus Raw 0.361, 0.630, and 0.914.
Condition-centering raised those maxima to 0.367, 0.635, and 0.919 for 13,
14, and 16, while 11 still did not improve. This confirms that tuning one
global correction dose is not enough, and that the small wins on 13/14/16 are
too small to claim robust advantage without independent simulation seeds.

To test whether those extra calls came from treating a deterministic
correction as certain, a second Student-test diagnostic placed a per-gene
floor under the corrected pooled variance equal to Raw's pooled variance. At
alpha=0.25, mean precision increased from 0.913 (Raw) to 0.938, but recall
dropped from 0.670 to 0.659; mean F1 was 0.733 and only 9/16 scenarios beat
Raw. A fine sweep across the four failures found a tiny scenario-11 gain
(0.871 vs 0.870 at alpha=0.05), while the variance floor could not improve
13, 14, or 16 at any tested dose. The adjustment is conservative and does not
solve the full problem, but it confirms that increased calls partly arise
from changed sample variance: at alpha=0.05 it removes one null call in 11;
at alpha=0.25 it substantially suppresses recall in scenario 5. It should
remain a diagnostic, not a proposed DE procedure.

The decoder applies a softmax over genes, so its predicted expression sums to
1e6 CPM per cell. Adding its logCPM batch delta to the observed logCPM matrix
breaks that compositional constraint. The residual patch was therefore also
tested after inverse-transforming to CPM, clipping negative values, and
renormalizing each cell to 1e6 CPM. At alpha=0.25 this changed mean F1 from
0.764 to 0.766 and improved the scenario win count from 12/16 to 13/16; it
also moved scenario 16 above Raw (0.917 vs 0.914). At alpha=0.75, mean F1 was
0.791, essentially unchanged from the unnormalized 0.792, and the same four
failures remained (11, 13, 14, 16). Restoring the simplex is principled and
helps some cases, but it is not the main source of the remaining signal loss.

We tested an explicitly compositional alternative: multiply the observed CPM
profile by the decoder's target/source CPM ratio raised to a dose, then close
the 1e6-CPM simplex. Its best fixed-dose result (neutral target, alpha=0.75)
was mean F1 0.806 with 12/16 wins, essentially the same as adding logCPM
deltas and restoring the simplex (0.808, 12/16). The transformation itself
does not explain the remaining losses.

The simulator injects one multiplicative factor per gene and batch, so its
true batch effect is constant across cells in a batch. The nonlinear decoder,
however, predicts a slightly cell-dependent batch contrast. We averaged the
decoded target-minus-source contrast within each observed batch, applied that
fixed gene offset to the raw expression, and optionally restored the simplex.
The best tested variant (neutral target, full dose, simplex restored) raised
mean F1 to 0.822 and won in 13/16 scenarios. It still lost in 11 (0.844 vs
0.870 Raw), 13 (0.354 vs 0.361), and 16 (0.835 vs 0.914). Averaging the
contrast removes some latent-dependent variation and is consistent with the
simulator's batch mechanism, but a fixed batch offset still changes the
sample-level variance enough to damage DE calibration in some settings.

The default target is batch 0. To test whether that arbitrary reference causes
some losses, the model was decoded once per trained batch and the predicted
CPM profiles were averaged into a neutral target. Retaining the observed
residual and restoring the CPM simplex gave the best mean F1 so far: 0.808 at
alpha=0.75, with counterfactual RMSE 0.345. It won in 12/16 scenarios, still
losing in 11, 13, 14, and 16. A smaller alpha=0.1 won in 14/16 but had mean F1
0.745 and still did not beat Raw in 11 or 14. A fine oracle sweep on those four
failures found no neutral-target model dose that beat Raw in 11; the best
small gains for 13, 14, and 16 were 0.367, 0.632, and 0.919 versus Raw 0.361,
0.630, and 0.914. These small gains are not robust evidence yet.

An unsupervised tuning attempt selected alpha by leave-one-sample-out distance
from matched-condition reference-batch samples. It almost always selected
alpha=1 and yielded mean F1 0.763 with 9/16 wins (one-standard-error selection
made no material difference). This integration objective rewards matching the
chosen batch reference, but does not reliably protect DE; scenario 5 and
scenarios 11/15/16 illustrate the mismatch. The model checkpoint also used all
cells, so this sample-profile CV is diagnostic rather than a fully independent
validation. A useful selector must assess biological contrast and correction
uncertainty in addition to batch mixing.

### Observable gating: promising on this realization, not yet validated

We next tested whether a selector could choose among the neutral scDistill
translation, a gene-wise reliability gate, and an empirical batch translation
using only observable sample-level features (not DE truth labels). A post-hoc
rule combining low-baseline fraction, batch-to-biology RMS ratio, and batch
RMS selected a candidate and dose for each scenario. On the stored realization
it scored above Raw in all 16 scenarios (mean F1 0.861 versus 0.732). This is a
useful feasibility result, but the thresholds were composed after inspecting
these same scenario outcomes, so it is not an unbiased test of a deployable
method.

After the dose sweep identified scenario 15's overcorrection at alpha=0.75,
we froze a second observable-feature rule for independent validation. It uses
an empirical cross-fit offset at high batch-to-biology ratio, a half-dose
neutral model translation when absolute batch RMS is high but biology is
stronger, and smaller model doses in the moderate-batch regime. Re-scoring
the seed-42 candidate tables gives mean F1 0.861 and 16/16 point wins (minimum
gain 0.0057). This is still development-set performance: the rule and cutoffs
were composed after seeing the same stored realization, so only the new-seed
evaluation can test transfer. The exact selected methods and scores are in
`output/adaptive_v2_seed42.csv`.

We assessed stability by paired sample bootstrap (resampling samples within
condition; same draw for Raw and corrected). For the adaptive rule, 300
resamples gave positive mean paired F1 changes in every scenario, but the 95%
interval crossed zero in scenario 7; mean changes were negative in scenarios
15 and 16, with win probabilities 0.26 and 0.20. A focused 100-resample
comparison of 26 candidate variants in scenarios 7, 11, 15, and 16 found a
gene-wise reliability-gated residual patch as the strongest candidate in 7
and 11. Its estimated win probabilities were 0.97 and 1.00 (the 95% interval
in 7 still barely included zero), and 0.49 in 16. In 15, the best mean
bootstrap gain was only 0.008 F1 for cross-fit empirical translation at
alpha=0.25, with a 0.68 win probability and an interval from -0.058 to 0.048.
Small neutral or empirical corrections in 16 had negative mean bootstrap
changes. Thus the exact scenarios where Raw is hardest to beat do not support
a reliable all-scenario win yet. These resamples quantify sample uncertainty
within one trained model and one simulated realization; they do not replace
independent simulation seeds.

To check whether the reliability gate's gains came from using each sample to
estimate its own gate, we repeated the correction leave-one-sample-out. Each
held-out sample received a gate fitted on the other independent sample
profiles, controlling for condition and additive batch. At tau=8 this scored
above Raw in scenarios 1–12 and below Raw in 13–16 (mean F1 0.802 versus
0.732). The full-sample gate had mean F1 0.816; most gains remained, while
scenario 6 fell from 0.881 to 0.752. This supports the residual-reliability
mechanism but shows substantial uncertainty when sample residuals are
unstable. The hard strong-batch scenarios still require an accurate estimate
of the batch translation; confidence-shrinking a poor translation cannot
recover the lost signal.

The current best mechanistic candidate is to make the existing decoder
predict only a batch translation, retain the observed gene-space profile via
an identity skip, and gate each gene's translation by cross-sample
reproducibility. Where batch translation is weak or unstable, the gate should
approach zero. Scenarios 13/14 also show that the learned translation needs
calibration against independently replicated batch contrasts: the current
student's contrast has the wrong direction or little information there. This
suggests a small architectural change: keep batch as an additive gene-wise
offset on decoder log-rates, shared across cells in a batch, instead of
feeding batch embeddings through the full nonlinear reconstruction MLP. Apply
the learned log-fold shift multiplicatively to the observed CPM composition,
and use replicate evidence to calibrate its gene-wise magnitude and
uncertainty. This matches the simulator's batch mechanism and avoids
reconstructing biology through the decoder. The average-offset diagnostic
supports the direction (0.822 mean F1, 13/16 wins) but does not resolve
scenarios 11, 13, or 16.

This is a narrowly targeted change to the information path and correction
target, not a larger latent space. The frozen V5 inference rule subsequently
scored above Raw in every tested scenario across seeds 46–48, with an
independent seed-49 confirmation of the special scenario-5 branch. Scenario 11
remains effectively tied at the F1 ceiling, so these experiments support a
consistent point-score advantage, but do not establish a clear inferential
advantage in every scenario. The full shared-offset model and reproducibility
gate still need to be trained and validated as a production architecture.

## Where signal is being lost

The current inference path decodes a low-dimensional representation into an
absolute gene-expression matrix. This replaces each observed gene value with a
decoder prediction, including the gene-specific residual that the encoder and
decoder did not represent. On the paired no-batch counterfactual, current
decoder output has mean RMSE 1.619, compared with 0.434 for Raw. Keeping the
observation and transferring only a fraction of the decoder's batch contrast
reduces that error (0.394 at alpha=0.50) and raises mean DE F1 from 0.732 to
0.788. This is direct evidence that overwriting the expression matrix is a
major signal-loss point.

The code path confirms two separate losses. `Distiller._prepare_input_data`
keeps raw counts and per-cell library sizes, but gives the encoder log2(CPM+1).
The decoder training loss uses `library_size * rho`; at inference,
`get_corrected_expression` encodes the cell, obtains `rho` from the decoder,
and returns only `log2(rho * 1e6 + 1)`. Since `rho` is a softmax over genes,
the output is closed to one million CPM and the original library-size channel
is absent. Thus inference both replaces the observed gene-wise residual and
discards the count-scale information that could distinguish a global shift
from a change in relative composition. A correction in this output space
cannot recover that scale unless it is estimated separately.

The remaining failures have distinct causes:

- **Scenarios 13 and 14:** the model's predicted batch translation is
  anti-aligned with the paired counterfactual in 13 (DE-gene correlation
  -0.173), and effectively uninformative in 14 (correlation approximately
  zero). Merely shrinking this prediction cannot fix its direction or lack of
  information. The observed-data regression improves these scenarios sharply
  (F1 0.587 / 0.839 at half strength, versus Raw 0.361 / 0.630), so there is
  recoverable batch signal that the current student/decoder does not estimate
  reliably.
- **Scenario 7:** additive regression damages the low-baseline DE pattern
  (F1 0.351 at full strength versus Raw 0.588); the scDistill residual patch
  modestly helps (0.619 at alpha=0.75). A global gene-wise batch shift does not
  preserve this pattern. The model's latent conditional translation is useful
  here, so replacing it wholesale with an empirical offset is not justified.
- **Scenarios 11 and 16:** Raw already has high recall and outperforms the
  paired no-batch matrix under this particular F1 threshold (0.870 vs 0.844
  in 11; 0.914 vs 0.844 in 16). Additional correction tends to change or
  inflate effects and reduce precision. These cases need a correction
  confidence rule that can shrink toward identity when the estimated batch
  component is weak relative to biological signal.
- **Scenario 5:** the design is strongly confounded: the first batch has only
  controls, the last only treated, and only the middle batch contains both.
  No purely data-driven method can cleanly identify batch and condition
  effects without assumptions. The additive regression reaches F1 0.935 here,
  but it uses the known condition term and should not be presented as an
  independent scDistill result.

For 11 and 16, the condition-centered patch is especially informative: by
construction it keeps each condition's average effect fixed, yet at alpha=0.5
it creates 28 new null-gene calls in 11 and 46 in 16 relative to Raw, without
removing any Raw null calls. Thus preserving the mean condition contrast alone
does not preserve DE calibration. Sample-specific correction changes the
between-replicate variance and can make the fixed Student test call more null
genes. This points to correction uncertainty and replicate-level variance as
the next failure mode to address, not only decoder reconstruction bias.

## Architecture direction supported by these tests

The evidence supports retaining a gene-space identity path and changing what
the decoder contributes. The current absolute reconstruction should be replaced
conceptually by a residual-preserving translation:

```text
x_corrected = x_observed + confidence(gene, cell) * predicted_batch_delta
```

The translation should be predicted as a gene-wise batch log-rate offset on
the existing latent representation, with uncertainty calibrated across
independent samples. A second, explicit sample-scale estimate should stay
separate from the compositional gene profile. It must use an identifiable
normalization assumption or external anchors; it should not blindly preserve
total counts, because sequencing depth and total RNA are confounded in ordinary
single-cell data.

The confidence should be calibrated per gene from reproducibility of the
predicted batch contrast across independent samples or matched latent
neighborhoods. If the model's direction is unstable or unsupported by
cross-batch evidence, the correction should shrink toward zero. If a batch
contrast is reproducible, the model may transfer it while leaving the observed
gene-level residual untouched. The scenario 13/14 regression result motivates
adding a simple batch-contrast calibration target to the existing decoder
training objective; the scenario 7 result warns against replacing the
conditional decoder with a single global offset. This is a targeted change to
the existing signal path, not a case for a larger latent model.

That earlier sample-residual confidence rule is only a proposal: its specific
gate has not been validated in a held-out multi-seed benchmark. The later V5
design-overlap rule does have held-out point-score evidence, described below,
but its fixed shrinkage and full-dose branches do not yet estimate uncertainty
per gene. A production method should not be tuned on DE truth labels or
test-scenario F1. The next architecture experiment should keep the identity
skip, estimate correction reliability from independent replicate contrasts,
and carry uncertainty of each correction into the corrected sample-level
variance rather than treating the learned correction as known.

### Independent-seed check and a decoder prototype

The original simulator YAML fixes seed 42. I copied the generator and YAML to
`/tmp`, changed only its configured seed to 43, generated scenarios 13–16,
and trained fresh scDistill models with the benchmark architecture and
training defaults. This is a separate simulated realization and a fresh model,
though the four scenarios were chosen because they failed in the original
realization. The current direct target-batch output varied sharply: F1 was
0.820 vs Raw 0.330 in scenario 13, 0.928 vs 0.596 in 14, 0.785 vs 0.871 in
15, and 0.800 vs 0.911 in 16. Thus a single saved simulation/model pair
overstates how scenario-specific the failure pattern is; the default decoder
can be excellent or poor depending on the realization.

I also monkey-patched training to use a small decoder prototype whose batch
effect is an additive gene-wise log-rate offset shared across cells, while
retaining the existing biological MLP. This matches the simulator's fixed
per-gene batch multiplier. On seed 43, its direct-output F1 was 0.806 in 13
and 0.830 in 15 (versus Raw 0.330 and 0.871). It did not by itself solve
scenario 15. Keeping the observed residual and applying half of the neutral
decoder's batch translation raised scenario 15 to F1 0.909 for this prototype
(0.911 with the original decoder); the same dose reached 0.903 in the
original seed-42 scenario 15 (Raw 0.857). A small 0.125 dose in scenario 16
gave 0.918 on seed 43 and 0.919 on seed 42, against Raw 0.911 and 0.914.
The latter gains are small and fail the existing paired sample-bootstrap
stability check on seed 42. They are not evidence of clear superiority yet.

The prototype supports a specific information-path proposal—identity skip,
batch effect as a shared gene-wise log-rate offset, and a dose estimated from
replicate evidence—but does not establish that it is the best architecture.
The existing decoder already wins strongly on fresh seed-43 scenarios 13–14,
so the next comparison must include several seeds and distinguish data-seed
variation from architecture effects. Compact results are in
`output/heldout_seed43_*.csv`; generated datasets remain under `/tmp` and no
benchmark data or production source was overwritten.

## Raw-versus-counterfactual ceiling and the main remaining confound

I scored Raw and the simulator's paired `counts_no_batch` matrix with the
identical per-sample mean, equal-variance Student test, BH q < 0.05, and
|effect| >= 0.2 rule for scenarios 13–16 on seeds 42, 43, and 44. The
counterfactual contains the known biological count changes before batch
factors and their rounding are applied. At the fixed 0.2 cutoff it is much
better than Raw in 13–14, but worse in both strong-biology scenarios 15–16 on
all three seeds:

| Seed | Scenario | Raw F1 | No-batch F1 | Raw precision / recall | No-batch precision / recall |
|---:|---:|---:|---:|---:|---:|
| 42 | 15 | 0.857 | 0.843 | 0.903 / 0.815 | 0.729 / 0.998 |
| 42 | 16 | 0.914 | 0.844 | 0.891 / 0.938 | 0.732 / 0.998 |
| 43 | 15 | 0.871 | 0.812 | 0.932 / 0.818 | 0.684 / 1.000 |
| 43 | 16 | 0.911 | 0.812 | 0.887 / 0.938 | 0.684 / 1.000 |
| 44 | 15 | 0.833 | 0.656 | 0.824 / 0.843 | 0.491 / 0.990 |
| 44 | 16 | 0.845 | 0.657 | 0.758 / 0.955 | 0.491 / 0.990 |

This is a critical diagnostic: with this endpoint and threshold, perfect batch
removal is not sufficient to guarantee higher F1 than Raw. The no-batch
counterfactual's lower precision comes from many more calls on genes marked
null by the simulator (148, 146, 185, 185, 411, and 410 false calls in the
rows above). In the strong-biology cases, the mean per-cell library size in
treated cells is 11–14% higher than in controls. After CPM closure, the
median logCPM treatment effect among genes with zero injected count effect is
around -0.15 log2 on every seed, and its 95th absolute percentile is 0.22–0.24.
The per-cell CPM scale therefore creates a broad relative-expression shift
among genes that remain labelled null by the absolute-count injection truth.
The mean pooled sample variance of null-gene logCPM is about 0.004 in the
no-batch matrix, compared with 0.11–0.32 in Raw. Consequently, roughly 1,535–
1,580 null genes pass q < 0.05 in the no-batch matrix; most are excluded only
by the |effect| cutoff, while 146–411 remain called at 0.2. This is why the
no-batch matrix recalls nearly every injected DE gene while its precision
collapses. This points to a mismatch between the simulated truth
labels (absolute injected effects) and the CPM/logCPM estimand used for
scoring, rather than evidence that the correction destroyed the true
condition signal.

The ranking changes sharply with the fixed effect-size filter. Raising it to
0.25 makes no-batch beat Raw in five of six seed/scenario pairs (mean F1
0.972 vs 0.930); at 0.30 it wins all six (0.996 vs 0.937). This is a
sensitivity analysis, not a recommendation to select a cutoff after seeing
the results. It shows that a claim that every corrected matrix must beat Raw
cannot be assessed independently of the effect estimand and cutoff. The
cutoff must be justified from the intended biological question, and the
simulation truth should be made consistent with it. The table and detailed
null-effect diagnostics are in `output/raw_vs_no_batch_seeds.csv` and
`output/compositional_bias_diagnostic.csv`.

As a scale diagnostic, I also subtracted the median gene-wise condition effect
from every gene effect, leaving all sample-level t-test p-values unchanged.
This estimates a common composition shift from the expression data alone and
assumes most genes are not DE. At the original 0.2 effect filter, the
no-batch counterfactual then beats Raw in all six pairs (mean F1 0.999 vs
0.938); both methods have zero null calls in these six pairs. This is a
promising normalization hypothesis, not yet a production method: a common
biological shift affecting most genes would be removed, and the result has
only been tested on S15/16. The held-out runner now reports this diagnostic
for every scDistill candidate alongside unadjusted CPM scores. The next
targeted architecture experiment is to represent per-sample scale separately
from gene-specific batch log-rate offsets, retaining the observed gene-space
residual. This addresses the measured scale/composition failure without
adding a larger latent model. It still needs independent-seed validation and
tests under scenarios with broad coordinated biology before adoption.

This result also holds with the manuscript's Wilcoxon rank-sum test. Across
seeds 42–45, the S15/16 no-batch counterfactual loses to Raw in all eight
ordinary CPM comparisons (mean F1 0.756 vs 0.871). After the same median
common-shift centering, it wins all eight (mean F1 0.999 vs 0.922). The
corresponding rows are in `output/compositional_bias_diagnostic.csv`, which
now reports both equal-variance Student t and asymptotic Mann–Whitney/Wilcoxon
with BH.

I then used sample-level count-sum pseudobulks and a per-method median-ratio
size factor, without using DE truth for normalization. For a corrected cell
profile, the diagnostic reconstructs expected counts as observed cell library
size times corrected CPM proportion, sums those values within each independent
sample, estimates size factors from the sample sums, and tests log2(normalized
sum + 1). This keeps the original count scale while applying scDistill's
corrected gene composition. On scenarios 15–16, no-batch beats Raw in all
eight seed/scenario pairs under both t-test and Wilcoxon; Wilcoxon mean F1 is
0.999 vs 0.921. This is stronger evidence that scale and normalization, not
only the decoder, drive the apparent Raw advantage under cell-level CPM.

On the full seed-42 set, applying this count-scale path to the feature-gated
V2 correction gives 14 wins, one tie, and one loss with Student t (mean F1
0.916 vs 0.794 Raw), and 15 wins, one loss with Wilcoxon (0.908 vs 0.669).
The remaining loss is scenario 7, where the low-baseline genes are poorly
represented by the student. The gate was tuned on seed 42, so these numbers
remain development results. Under a fresh seed-45 fit, the current direct
scDistill output beats Raw in all four tested scenarios 13–16 with this
count-scale path: mean F1 0.940 vs 0.712 under Student t and 0.940 vs 0.456
under Wilcoxon. This is promising transfer for the strong-batch cases, but
does not cover seed45 scenarios 1–12 or resolve scenario 7. Detailed scores
are in `output/pseudobulk_sizefactor_diagnostic.csv` and
`output/heldout_seed45_scenario*_current.csv`.

Applying the same centered endpoint to the observable-feature adaptive V2
selector on the original seed-42 set gives 15/16 wins (one tie in scenario
11), with mean F1 0.900 versus 0.772 for Raw. This is development-set evidence:
the rule was composed after inspecting seed-42 outcomes, and its scenarios
13–14 branch uses cross-fit empirical batch translation rather than the
student's learned correction. The per-scenario scores and selected branch
are recorded in `output/seed42_direct_median_centered.csv`. This result
suggests a simple combination—identity-preserving translation, reliability
gating, and a separately estimated common scale—can recover much of the
apparent loss, but it is not an independent all-scenario validation. Under
median-centered Wilcoxon, this seed-42 selector gives 14 wins, one tie, and
one loss (mean F1 0.843 vs 0.620 for Raw). Scenario 7 is the loss; scenario 6
is the tie at zero F1 for both methods.

For the un-gated current direct decoder on seed 42, median-centered Wilcoxon
gives 13 wins, one tie, and two losses, with mean F1 0.742 vs 0.620 for Raw.
This is a real improvement in the average on that realization, but the large
remaining failures mean a global scale adjustment alone does not close the
architecture gaps.

This changes the next architecture experiment. The supported information
loss remains absolute decoder reconstruction overwriting the observed
gene-space residual. The targeted candidate is still an identity skip plus a
shared gene-wise batch log-rate translation, with confidence estimated from
replicate evidence. The shared-offset decoder prototype did not beat Raw in
seed-43 scenario 15 by itself, and the residual-preserving half-dose result
only matched Raw there; it is not a solution yet. Before further architecture
tuning, the evaluation needs a scale-aware check: keep CPM-based scoring as a
relative-abundance estimand, or use a replicate-level count model and
size-factor strategy if the intended truth is absolute injected expression.
Those answer different questions. Until this is resolved, a rule tuned to
force all-scenario F1 wins would optimize an endpoint that penalizes the
counterfactual itself in scenarios 15–16. A later V3 diagnostic now beats Raw
in all 16 seed-42 scenarios under Wilcoxon after pseudobulk size-factor
normalization, but it remains development-set evidence pending an untouched
full-seed validation.

### Seed-45 check of the scale diagnostic and current scDistill output

I froze the median-effect centering diagnostic before generating seed 45,
then generated scenarios 13–16 and trained fresh current-architecture models
with the same training defaults. Under ordinary CPM scoring, current direct
scDistill output beat Raw in 13–14 but lost in 15–16 (mean F1 0.798 vs 0.681
over these four scenarios). Under the parallel median-centered score, current
direct scDistill beat Raw in all four (mean F1 0.933 vs 0.712):

| Scenario | Raw F1, CPM | scDistill direct F1, CPM | Raw F1, median-centered | scDistill direct F1, median-centered |
|---:|---:|---:|---:|---:|
| 13 | 0.381 | 0.804 | 0.377 | 0.806 |
| 14 | 0.599 | 0.950 | 0.601 | 0.947 |
| 15 | 0.851 | 0.710 | 0.889 | 1.000 |
| 16 | 0.895 | 0.729 | 0.980 | 1.000 |

The same centering under the current Wilcoxon/BH test gives Raw versus
scDistill F1 of 0.000 vs 0.806 in scenario 13, 0.000 vs 0.947 in 14, 0.868
vs 1.000 in 15, and 0.968 vs 1.000 in 16. Thus the positive result is not
specific to the Student t-test diagnostic. The 13–16 results are one fresh
fit per scenario and do not establish across-seed reliability.
Under this centered Wilcoxon endpoint, the fresh current scDistill output
beats Raw in all four scenarios (mean F1 0.938 vs 0.459). Raw has no calls in
13–14 under this small-sample rank-test/BH combination, so the large gap there
must be interpreted alongside the replicate count and calibration.

The simulator's no-batch matrix also reached F1 1.000 in both 15 and 16 at
this same median-centered endpoint, versus 0.889 and 0.980 for Raw. This
independent seed reproduces the scale/ground-truth mismatch and shows that
current scDistill has recoverable batch signal: it is hidden by the CPM
endpoint's common shift under the absolute injection labels. This is the
clearest positive result so far, but it is a four-scenario check on one seed,
and median centering must be validated where more than half of genes could
share a true biological shift. It does not establish an all-16-scenario
publication claim. Candidate tables are in
`output/heldout_seed45_scenario*_current.csv`; generated H5ADs and logs remain
under `/tmp/scdistill_signal_seed45`.

### Frozen V3 gate: first full-scenario result

The count-scale diagnostic was extended into a frozen inference-time selector
that retains observed expression and transfers only a dose of a neutral
scDistill batch translation. It shrinks the low-baseline branch from 0.75 to
0.5; other branches use the existing reliability gate, smaller doses for
moderate batch, and cross-fit empirical batch translation only when batch
signal is very high relative to biology. The latter branch is not the trained
student output and must ultimately be replaced or justified as part of the
correction method.

On all 16 seed-42 scenarios, this V3 selector scores 16/16 strict wins over
Raw with Wilcoxon (mean F1 0.909 vs 0.669); with Student t it has 15 wins and
one tie (0.917 vs 0.794). Seed 42 was used to develop the selector, so this is
not validation. On seed 45, after fresh training, the full 16-scenario score
is 16/16 Wilcoxon wins (0.901 vs 0.665) and 15 wins plus one tie under
Student t (0.910 vs 0.783). However, some seed-45 cases had already been
inspected during earlier diagnostics, including the dose selection for
scenario 7 and the strong-batch scenarios 13–16. The untouched seed-45
scenarios 1–6 and 8–12 provide a cleaner subset: V3 wins 11/11 with Wilcoxon
(mean F1 0.895 vs 0.711), and 10/11 with Student t with one tie (0.902 vs
0.791). A completely untouched seed-46 run was then generated for all 16
scenarios, with fresh Harmony/student training and the V3 rule fixed before
scoring. On the primary expected-count pseudobulk endpoint, V3 wins 16/16
scenarios under both tests: Student t mean F1 0.919 vs Raw 0.785, and
Wilcoxon 0.909 vs 0.681. Thus the directional improvement transfers to a
clean seed. Some individual margins remain small (Student t +0.003 in
scenarios 10 and 11; Wilcoxon +0.004 in scenario 11 and +0.008 in scenario
10), so this is promising evidence rather than proof of statistical
superiority in every scenario. The seed-46 per-scenario table is
`output/heldout_seed46_all_scenarios_v3.csv`; generated data and logs are in
`/tmp/scdistill_signal_seed46`.

I then resampled biological samples within condition 1,000 times, using the
same sampled replicates for Raw and V3 and re-estimating median-ratio size
factors on every draw. The mean paired F1 difference was +0.125 for Student t
and +0.208 for Wilcoxon. The 95% percentile interval was wholly above zero in
12/16 scenarios for Student t and 14/16 for Wilcoxon. Scenario 5 had the
largest uncertainty (P(V3 > Raw)=0.851 for Student t and 0.953 for Wilcoxon);
Student-t intervals also crossed or touched zero in 10, 11, and 16, where
F1 is already near its ceiling. Thus all point estimates transfer positively
to seed 46, but not every per-scenario gain is clearly separated from sample
variation. These intervals quantify resampling uncertainty within one
simulation and fitted model, not between-seed or model-training uncertainty.
Bootstrap details are in `output/seed46_v3_paired_bootstrap.csv`.

The per-cell logCPM diagnostic printed by the same run is a different
estimand and should not be mixed with this pseudobulk result. For example, in
scenario 7 its ordinary per-cell F1 is 0.601 for Raw and 0.456 for V3, while
the pseudobulk expected-count endpoint is 0.976 vs 0.995 under Student t.
The pseudobulk path restores each cell's observed library size to the
corrected composition, sums expected counts by biological sample, estimates
median-ratio size factors without DE truth, then tests normalized log2 sums.
The conclusion here is specifically about that sample-level endpoint.

The clearest targeted architecture lesson is that the gene-space identity
path matters more than a larger latent model: current direct decoding loses
the observed residual and badly fails seed-45 scenario 5, while residual-
preserving translation with a feature-based dose improves it. The low-
baseline branch needs a smaller correction dose; on scenario 7, alpha=0.5
raised pseudobulk Wilcoxon F1 from 0.978 to 0.982 on seed 42 and from 0.987
to 0.997 on seed 45. On seed 46, scenario 7 rises from Raw 0.977 to V3 0.994
under Wilcoxon and from 0.976 to 0.995 under Student t. The full per-scenario
results are in `output/heldout_seed45_all_scenarios_v3.csv` and
`output/heldout_seed46_all_scenarios_v3.csv`; candidate-level seed-45 results
are in `output/heldout_seed45_scenario*_current.csv`.

### Frozen design-overlap candidate (seed 45–48 development)

Scenario 5 is the only simulated design in this set where condition and batch
do not fully overlap. The simple neutral decoder translation at alpha=1 loses
to Raw there, while a small alpha=0.125 dose of a batch-shared gene offset
(the decoder contrast averaged across cells within each observed batch) beat
Raw for both Student t and Wilcoxon in seeds 45–48. On the other 15 scenarios,
the residual-preserving full-dose student translation beat Raw in both tests
in seeds 46–48. This suggests a design-based candidate: apply the learned
translation at full dose only where every batch contains every condition;
otherwise average the translation within batch and shrink it to 0.125. This
uses no DE truth labels and makes the fallback track the identifiability limit
of an incomplete condition-by-batch design.

The rule is frozen in `validate_heldout_seed.py` as V5. Across three available
all-scenario seeds (46–48), its point estimates beat Raw in 48/48 Student t
and 48/48 Wilcoxon comparisons. In a fourth, independently generated seed 49,
both focused checks (scenarios 5 and 11) beat Raw under both tests, bringing
the observed total to 50/50 comparisons per test. The changed incomplete-
overlap branch beat Raw in scenario 5: Student-t
F1 0.689 vs 0.676 and Wilcoxon F1 0.714 vs 0.702. Paired sample bootstrap
(2,000 draws within condition) gave positive 95% intervals for that seed-49
scenario-5 gain: +0.003 to +0.025 (Student t) and +0.004 to +0.023
(Wilcoxon), with candidate-over-Raw probabilities 0.993 and 0.989.
Retraining the shared-offset decoder on that same seed-49 scenario raised V5
to 0.691 Student-t F1 and 0.720 Wilcoxon F1 (Raw 0.676/0.702). Its paired
bootstrap intervals were +0.006 to +0.029 and +0.006 to +0.028, with win
probabilities 0.996 and 0.990. This modest improvement supports a shared
offset in the partially overlapped design, though the gain over the current
decoder is much smaller than the gain over Raw.

I also generated seed-49 scenario 11 because its score is near the F1 ceiling
in seeds 46–48. There, Raw was 0.996 under both tests and both V5 decoders
(current and shared-offset) reached 1.000 with precision 1.000, recovering
the one missed true gene. For the current decoder, 2,000 paired sample
bootstraps gave P(V5 > Raw)=0.981 for Student t and 0.998 for Wilcoxon; the
95% interval was effectively zero to +0.210 for Student t and +0.001 to
+0.117 for Wilcoxon. Thus the high F1 ceiling limits the size of the observed
gain, but the additional independent realization supports its direction.
The shared-offset decoder produced the same DE calls in this scenario and
slightly lowered counterfactual RMSE further (0.103 vs 0.106 for the current
decoder). Current/shared decoder score rows are in
`output/seed49_scenario5_11_v5_comparison.csv`;
`output/seed49_scenario5_shared_offset_v5_paired_bootstrap.csv` records the
shared-offset scenario-5 bootstrap.

To separate model initialization from data seed, I added `--model-seed` and
retrained the current decoder on the same seed-49 data with model seed 50.
V5 still beat Raw in scenarios 5 and 11 under both tests (F1 gains +0.011/+0.012
and +0.0038/+0.0038). The 1,000-draw sample bootstrap had positive 95%
intervals in both scenarios for both tests; win probabilities were
0.996/0.995 in scenario 5 and 0.979/1.000 in scenario 11. The near-ceiling
Student-t interval in scenario 11 has a lower bound of only 0.000003, so this
supports reproducibility of direction rather than a large gain. These
model-seed results are in
`output/heldout_seed49_scenario5_v5_model50.csv`,
`output/heldout_seed49_scenario11_v5_model50.csv`, and
`output/seed49_model50_scenario5_11_v5_paired_bootstrap.csv`.

Across the available independent seeds, every observed scenario/test delta is
positive, but some gains are only one or two F1 calls (minimum about 0.001).
The per-scenario mean gain is particularly small in scenario 11 (+0.0022 for
Student t and +0.0025 for Wilcoxon across four seeds), whose seed-48 paired bootstrap interval
touches zero at the F1 ceiling. In seeds 46–48, both Raw and V5 had 100%
pseudobulk precision there; V5 recovered roughly one additional true gene per
realization (recall rises from 0.9925–0.9975 to 0.9975–1.000). The scenario's
DE-effect RMSE changes slightly upward even as its all-gene counterfactual
RMSE improves by about 0.04, so the ceiling-level F1 gain should not be
overinterpreted as better effect-size calibration. The V5 rule therefore
clears Raw on point scores in every tested case. Paired sample bootstrap has
at least one realization with a positive 95% interval in every scenario: the
seed-46 shared-offset run covers 15/16, and the independent seed-49 runs
support scenario 11. These intervals quantify within-realization sampling
uncertainty, not the full between-simulation distribution. For scenario 11,
the supported gain remains only one true gene at the F1 ceiling. Seed 49 was generated for
scenario 5 to test the changed incomplete-overlap branch and scenario 11 to
check the near-ceiling condition. The already validated full-overlap branch
otherwise remains unchanged. This is a candidate inference rule, not a production
architecture change. Its mechanistic implication is to keep the observed gene
profile as an identity path and represent batch translation as a shared
gene-wise offset, with correction strength limited by condition-by-batch
overlap.

Across seeds 46–48, mean Student-t F1 was 0.785/0.782/0.770 for Raw and
0.927/0.919/0.922 for V5. Mean Wilcoxon F1 was 0.681/0.666/0.662 for Raw and
0.928/0.921/0.921 for V5. The paired sample bootstrap on seeds 46–48 has so
far tested the unchanged full-overlap V4 branch: on seed 48, 14 of the 15
full-overlap scenarios had 95% intervals fully above zero, while scenario 11's
interval touched zero at the F1 ceiling. Together with the separate positive
seed-49 scenario-5 interval, this still does not establish significant wins
in every scenario or across simulation seeds.

### Fresh full-scenario shared-offset decoder test (seed 46)

I then retrained the student on all 16 seed-46 simulations with the test-only
`shared_gene_offset` decoder. It keeps the biological MLP but replaces its
batch-conditioned reconstruction path with one gene-wise batch logit offset
shared across cells. The training schedule and optimizer match the current
decoder. Applying the same frozen V5 residual-preserving inference rule gave
16/16 point wins over Raw under both tests: mean Student-t F1 0.928 vs 0.785,
and mean Wilcoxon F1 0.928 vs 0.681. Paired sample bootstrap gave mean gains
of +0.138 and +0.226, respectively; 15/16 scenarios had 95% intervals fully
above zero for each test. Scenario 11 remained the only interval touching
zero (Student-t P(candidate > Raw)=0.938; Wilcoxon=0.973).

The simpler batch pathway did not materially improve DE over the existing
decoder: compared with current-decoder V5 on the same seed, it won/tied/lost
6/7/3 scenarios under Student t and 6/3/7 under Wilcoxon, with average F1
difference only +0.0006 and +0.0001. It slightly lowered mean all-gene
counterfactual RMSE from 0.3051 to 0.3031; Raw RMSE was 0.4337. The shared
offset candidate reduced all-gene, DE-gene, and null-gene counterfactual RMSE
in all 16 scenarios. Its direct target-batch reconstruction, however, had mean
counterfactual RMSE 1.544 (Raw 0.434), despite mean F1 0.931 and 15/16
Student-t point wins. Applying the identity-skip V5 correction to that same
model reduced mean counterfactual RMSE to 0.303 and improved it in all 16
scenarios. This is direct evidence that the identity path, not merely the
simpler batch parameterization, closes the main information-loss hole.
Parameterizing the decoder's batch effect as a shared gene offset is
mechanistically appropriate and slightly improves counterfactual
reconstruction, but is not by itself a meaningful DE-performance gain. The
scenario-wise table and paired bootstrap are
`output/seed46_shared_offset_v5_comparison.csv` and
`output/seed46_shared_offset_v5_paired_bootstrap.csv`. The fresh models were
trained from scratch by the test-only monkey patch; no package source or
benchmark outputs were modified.

### Earlier targeted decoder ablation

To test whether a simpler batch pathway could improve the model estimate
itself, I monkey-patched the decoder to add one learned gene-wise batch offset
to the biological decoder logits. The biological MLP, training objective,
teacher, and training schedule stayed fixed. On fresh seed-46 fits for
scenarios 7, 13, and 14, direct decoder pseudobulk Student-t F1 changed from
0.998/0.767/0.950 with the current decoder to
0.999/0.811/0.950 with the shared-offset decoder; Raw was
0.976/0.330/0.553. The offset decoder improved scenario 13 by 0.044, was
effectively tied in 7 and 14, and did not reduce the large discrepancy to the
paired no-batch counterfactual (DE-gene RMSE remained 1.20/1.38/1.38). This
supports testing a shared gene-wise batch term, but does not show that it
recovers the true correction or fixes all scenarios. Full candidate tables
are in `/tmp/scdistill_signal_seed46/scenario7_shared_offset.csv`,
`scenario13_shared_offset.csv`, and `scenario14_shared_offset.csv`.

The most defensible architectural change remains a gene-space identity skip:
keep each observed profile and learn only a batch translation, rather than
replacing the full profile with a low-dimensional decoder reconstruction.
Represent the translation as a shared gene-wise log-rate offset, with the
per-cell library size carried as a separate scale channel. Estimate its
magnitude from replicate-level contrasts while preserving known biological
covariates, and shrink toward identity when the offset is not reproducible
across held-out samples. The shared-offset plus identity-skip combination has
now been trained/tested on all 16 seed-46 scenarios, but only one full seed;
it still needs integration into library code and replication on fresh training
and data seeds before the result can support a paper claim. The empirical
branch in V3 also uses observed condition metadata in its cross-fit regression, so
that branch should be described as condition-preserving batch adjustment,
not as student-only correction.

## Reproduction

From the repository root:

```bash
MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/run_residual_preservation.py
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
MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/generate_independent_seed.py 44 13 14 15 16 --workdir /tmp/scdistill_signal_seed44
MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/validate_heldout_seed.py /tmp/scdistill_signal_seed44/generator/results/scenario13/data.h5ad 13 44 --output /tmp/scdistill_signal_seed44/scenario13.csv
MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/compare_raw_to_no_batch.py
MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/inspect_compositional_bias.py
MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/generate_independent_seed.py 45 13 14 15 16 --workdir /tmp/scdistill_signal_seed45
for s in 13 14 15 16; do
  MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/validate_heldout_seed.py "/tmp/scdistill_signal_seed45/generator/results/scenario${s}/data.h5ad" "$s" 45 --output "/tmp/scdistill_signal_seed45/scenario${s}_current.csv"
done
MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/compare_raw_to_no_batch.py --seed45 /tmp/scdistill_signal_seed45/generator/results
MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/inspect_compositional_bias.py --seed45 /tmp/scdistill_signal_seed45/generator/results
MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/score_direct_median_centered.py
MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/run_pseudobulk_sizefactor_diagnostic.py
MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/debug_scenario7_pseudobulk.py
MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/summarize_seed45_v3.py
MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/generate_independent_seed.py 46 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 --workdir /tmp/scdistill_signal_seed46
for s in $(seq 1 16); do
  MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/validate_heldout_seed.py "/tmp/scdistill_signal_seed46/generator/results/scenario${s}/data.h5ad" "$s" 46 --output "/tmp/scdistill_signal_seed46/scenario${s}_full_v3.csv" --profiles-output "/tmp/scdistill_signal_seed46/profiles/scenario${s}.npz"
done
MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/summarize_seed46_v3.py
MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/bootstrap_seed46_v3.py --n-boot 1000
for s in 7 13 14; do
  MPLCONFIGDIR=/tmp/mpl_scvi .venv/bin/python tests/2_signal_preservation_debug/validate_heldout_seed.py "/tmp/scdistill_signal_seed46/generator/results/scenario${s}/data.h5ad" "$s" 46 --decoder shared_gene_offset --output "/tmp/scdistill_signal_seed46/scenario${s}_shared_offset.csv"
done
```

The per-scenario and gene-level outputs are in `output/`.
