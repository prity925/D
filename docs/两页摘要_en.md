# Two-Page Summary
Based on the Dual-Mechanism Report (2026-12-16)

## Question
Deployed systems can fail while their own observations still report normal. Using a bounded-agent model, this study asks three questions: when degradation occurs, what distribution failure times follow, and whether the system can detect failure from its own signals.

## Model and data
**Simulation.** A 20×20 grid of 400 cells, each a mine, number or empty cell; initial mine probability b1=0.03. The agent estimates the global mutation rate b4 from sparse probes and decides whether to attempt a defusal; cost d1=0.5·N·b3²/b4, and failure is the first time this exceeds 3% of N (12). Two processes raise b2: failed defusal of a non-mine cell adds +h1 to its 3×3 neighbourhood; and conduction, triggered when the current number-cell ratio a3 exceeds the initial ratio a2·c1, selects each mine with probability a2·c2 and updates floor(n/2) cells drawn from the mine plus its 8 neighbours by +h1 with probability 0.7 and −h1 with 0.3. The main configuration is c1=2.0, c2=0.1 (dual mechanism); the control c1=10 prevents conduction (single mechanism). The main scan covers nine h1 levels from 0.008 to 0.040, 130 seeds each (7–136), 10000 steps, 1170 samples per group, with zero censoring and zero dead samples.

**Real data.** A public gas-sensor array dataset (16 sensors, 6 gases, 36 months, 10 chronological batches): a multinomial logistic regression is trained on the earliest batch and evaluated in time order on later batches. SDSS photometry from six observation batches spanning eight years provides a contrast. The SDSS Data Release and specific photometric-calibration version used here were not recorded, so it cannot be confirmed that this extract used the ubercalibration procedure of the cited calibration paper.

**Statistics.** Weibull maximum likelihood for the main scan (no censoring); log–log OLS over nine level means for scaling exponents (df 7, t intervals); bootstrap 95% intervals for per-level k (400 resamples), slope difference (600) and real-data metrics (1000 test-sample resamples). Censoring and time-window robustness were tested in separate runs.

## Main results
**1. Dual versus single mechanism.** Mean failure time falls from 3400 to 858 steps (single: 5780→1410), about 40% shorter overall. Per-level k is 3.61–5.31 under the dual mechanism and 4.97–5.91 under the single mechanism; point estimates are lower, but per-level bootstrap intervals overlap heavily, so this is a directional trend only—neither a significant difference nor evidence of equivalence. The dual scaling exponent is −0.855 (SE 0.008, t interval [−0.873, −0.836]) and the single is −0.874 (SE 0.013, t interval [−0.905, −0.844]); the bootstrap 95% interval for their difference is [−0.014, 0.050], containing zero: no significant difference is detected, but equivalence is not claimed. The dual growth-rate exponent is η=0.820; against the conditional reference h^−0.82 the measured slope is steeper by only 0.035.

**2. Isolation experiment.** At h1=0.015 with 130 seeds: original mean 1957, k=5.31; deterministic_up 1968, k=4.93; zero_mean 3335, k=4.82; no conduction 3369, k=5.89. Acceleration is mainly due to net heating (directional evidence, no confidence interval); the change in k is not additive and its interaction remains unresolved.

**3. Distribution and censoring.** Log-likelihoods: Weibull −8606, lognormal −8343, inverse Gaussian −8345, Gamma −8380; Weibull is only a descriptive fit, not the preferred family. Window scan at h1=0.015: at budget 2000, 35% are censored and k=9.19; at budgets 5000/10000 there is no censoring and k=5.24; at h1=0.001 all runs are censored; at h1=0.1 the mean is 471 and k=4.29. The direction of censoring bias depends on the configuration and is not a universal lower bound; conclusions are scoped to h1=0.008–0.040.

**4. Estimation bias.** Under the dual mechanism b4/b3 is 2.38–3.20 (6 seeds), and 2.08–3.07 under the single mechanism; systematic overestimation persists but is smaller than the earlier 3.4–4.0 range.

**5. Real data and monitoring.** For the gas sensor, the holdout baseline is accuracy 0.9925, confidence 0.951, gap −0.041; batch 10 gives accuracy 0.363 (0.348–0.378), confidence 0.849, gap 0.486 (0.471–0.502). Accuracy drops by about 63 percentage points while confidence drops by only about 10. The feature-level KS distance crosses its noise threshold at batch 2, whereas confidence falls clearly only at batch 8 (accuracy 0.316 by then); KS detects a change in the input distribution, not performance failure. Under concept shift (unchanged inputs, swapped class labels), accuracy collapses from 0.993 to 0.002 and confidence stays at 0.951, with KS identically zero.

**6. Calibration-feedback control.** Holding data and model fixed and varying only the number of labels available per batch, final-batch gaps are 0.528, 0.197, 0.089 and 0.048 (the four bootstrap intervals are pairwise disjoint); each strategy was run once, and bootstrap covers only test-sample sampling, so this is directional evidence rather than strict causal identification. The finer gradient is non-monotone after 5 labels and supports only a step between zero and non-zero labels.

**7. SDSS contrast.** Across six batches spanning eight years the gap peaks at 0.129 and does not accumulate afterwards; the interpretation is a hypothesis, and the data-release and calibration versions are unrecorded.

## Interpretation and limitations
The simulation rules are self-defined: this is a self-consistent model, not a validation of real failure laws, and the mechanism behind k remains undetermined. Dual and single configurations differ only in c1, but they consume random numbers differently, so they form a shared-seed-set comparison rather than trajectory-wise pairing. Real data cover one domain and are entirely offline; each calibration strategy was run once; SDSS data version and calibration pipeline are unrecorded. No predictions were registered before the experiments, and all conclusions are post-hoc; statistical claims strictly distinguish directional trends, significant differences and equivalence.

## Materials
Full technical report (the Dual-Mechanism Report), data registry `docs/DATA_REGISTRY.md`, and code repository `prity925/D`; actual run commits for the main data are recorded per Run ID in DATA_REGISTRY.
