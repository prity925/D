# Silent Failure of a Bounded Agent: A Computational Study

Technical summary, for discussion

## The question

Deployed machine-learning systems degrade, and they usually do not know it. The issue is not model capacity but structure: the signals a system uses to judge its own health often travel the same path as its degradation. This study asks three measurable questions — when does degradation begin, what distribution do failure times follow, and can a system detect failure from its own signals.

## Methods

**Simulation.** A 20×20 dynamic environment (400 cells, three states) and one observation-limited agent. The agent estimates the global mutation rate from sparse probes and decides whether to attempt a costly action. The cost of that action is proportional to the square of the true mutation rate and inversely proportional to the agent's own estimate; crossing a threshold removes the ability to act. Two environment channels raise the mutation rate: a failed defusal raises the 3×3 neighbourhood by one step h1; a propagation mechanism (triggered by the current number-cell ratio) also fires through the run, updating selected neighbours by +h1 with probability 0.7 and −h1 with 0.3. Under the dual mechanism the expected increment is positive (0.4·h1) but individual trajectories are not monotone.

**Real data.** A public chemical-sensor array dataset (16 sensors, 6 gases, 36 months, 10 chronological batches). A multinomial logistic regression is trained on the earliest batch and evaluated in time order on later ones, recording accuracy and the model's own confidence (maximum class probability). A second dataset from the Sloan Digital Sky Survey provides a contrast: the same evaluation pipeline, but on a system that is continuously photometrically calibrated.

**Statistics.** Weibull maximum likelihood with censoring and likelihood-profile intervals for simulation; for real data, all classifier training is deterministic (zero initialisation, full-batch gradient descent), so rerunning produces identical numbers and repeated execution yields no spread. Uncertainty is therefore reported as bootstrap 95% intervals over 1000 resamples.

## Results

**1. Degradation trends upward but is not monotone per trajectory.** Under the single mechanism only failed-defusal heating acts (always +h1), so the mutation rate never decreases; under the dual mechanism propagation mixes +h1 and −h1, expectation positive but single updates can decrease it. Cost d1 is also not strictly monotone (its denominator is an estimate). Failure occurs nearly always within the tested parameters — an empirical fact, not a mathematical theorem.

**2. Shape parameters of failure times.** Under the dual mechanism, 130 seeds on each of nine driving levels (1170 samples, 10000 steps, zero censoring and zero dead samples) give per-level Weibull shape parameters 3.61 to 5.31; the single-mechanism control (c1 = 10) gives 4.97 to 5.91. Per-level bootstrap intervals overlap heavily, so the between-mechanism difference is directional only. Weibull is a descriptive fit: in the distribution comparison its log-likelihood falls below lognormal, inverse Gaussian and Gamma.

**3. Scaling of failure time with driving strength.** Under the dual mechanism the log–log slope is −0.855 (OLS over nine level means, df 7, t-based interval [−0.873, −0.836]). The dual growth-rate exponent is 0.820, giving a conditional reference h^−0.82; the measured slope is steeper by only 0.035. The single-mechanism control gives −0.874 (interval [−0.905, −0.844]); the bootstrap interval of the difference contains zero — not significant, but not evidence of equivalence either.

**4. Error is bias-dominated, not variance-dominated.** Under the dual parameters (6 seeds) the ratio b4/b3 runs 2.38 to 3.20; raising the sampling rate reduces dispersion without measurably reducing the mean bias. The system cannot be fixed by sampling harder; the bias is structural.

**5. Real data reproduce the pattern.** On the chemical sensors, accuracy falls from the holdout baseline 0.9925 to 0.363 (interval 0.348 to 0.378) while mean confidence falls only from 0.951 to 0.849. The gap moves from −0.041 to 0.486 (interval 0.471 to 0.502), disjoint from the baseline −0.041.

**6. A controlled experiment gives causal evidence.** On the same data and model, changing only how many labels arrive per batch, the final-batch gap falls monotonically: no calibration 0.528 (0.512 to 0.543); twenty labels every third batch 0.197 (0.183 to 0.213); twenty per batch 0.089 (0.075 to 0.104); full relabelling 0.048 (0.034 to 0.062). All four intervals are pairwise disjoint.

**7. Continuously calibrated systems do not accumulate the gap.** Across six SDSS batches spanning eight years, the gap peaks at 0.129 in a single night with anomalous conditions and does not accumulate — in contrast to the monotone accumulation on the chemical sensors.

**8. Monitoring the input distribution fires earlier than monitoring confidence (covariate shift only).** On the sensor data, feature-level KS distance crosses its noise threshold at the second batch, whereas mean confidence does not fall clearly until the eighth, by which point accuracy is 0.316. Note that KS detects a change in the input distribution, not performance failure — the ordering is a finding, but KS cannot be called a reliable failure alarm.

**9. Input monitoring has a hard blind spot.** Swapping class labels on byte-identical inputs (KS identically zero) drops accuracy from 0.993 to 0.002 while confidence stays at 0.951. This kind of concept shift is invisible to label-free input monitoring and requires labels or external knowledge of task semantics.

**10. Degradation is partly self-caused.** Recording per-cell heating and reveal counts gives a spatial correlation of 0.26 to 0.45 (always positive, 6 seeds, dual mechanism): places the agent visits become hotter. The spatial coefficient of variation of the mutation rate is 0.58 to 0.81, so an agent probing locally carries a fixed gap between its local reading and the global mean.

## Implications for deployment

Two operational conclusions, neither depending on the specific model. First, under covariate shift, monitoring the input distribution gives an earlier abnormal signal than monitoring the model's own confidence — but input monitoring is not a universal failure alarm: under concept shift (inputs unchanged, labels remapped) it is completely blind to failure. Second, the presence or absence of a calibration loop determines the failure mode: continuously calibrated systems show occasional batch effects, while uncalibrated ones accumulate monotonically to collapse.

## Limitations

The simulation rules are set by the researcher, so it is a self-consistent model rather than a validation of any real failure law; the mechanism behind the shape parameter is undetermined.

The real data cover one domain and are entirely offline; label delay and policy feedback in deployment are not addressed.

No predictions were registered before the experiments; all conclusions are post-hoc observations and no claim of anticipation is made.

Simulation conclusions are confined to driving strength between 0.008 and 0.04 — below that the mechanism barely starts, above it failure is too fast for the distribution to behave. At a fixed driving strength, changing only the budget moves the shape parameter from 0.86 to 1.75 (with half the samples censored at a 2000-step budget), so censoring fraction must always accompany any shape estimate.

## Materials

Full technical report (all data, quantified impact of seven analytical choices, and a five-level classification of conclusions) plus a public, reproducible code repository. All simulation and real-data scripts are public; scan jobs run in continuous integration and identical seeds reproduce identical results.
