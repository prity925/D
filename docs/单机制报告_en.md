# Silent Failure of a Bounded Agent in a Changing Environment
### A computational study

Technical report · 2026-11-30

## Abstract

This report studies how a bounded agent fails. The agent lives in an environment that keeps mutating; it can only estimate the mutation rate through limited probing, and it uses that estimate to decide whether to attempt a costly action. I define failure as the moment the cost of that action crosses a threshold, and ask three questions: what the failure-time statistics look like, what determines the failure time, and whether the agent can notice that failure has occurred.

Using a purpose-built simulation (a 400-cell environment and one observation-limited actor) and roughly seven thousand simulation runs, I obtain four results. First, degradation is one-directional over the main operating range: the global mutation rate only increases and cost trends upward; strictly, however, cost is not monotone (its denominator is an estimate) and failure is not a mathematical certainty, only a high failure rate observed within the tested parameters. Second, failure times follow a Weibull distribution with shape parameter between 1.38 and 1.53 — aging-type failure, in which the hazard rises with operating time — The nine levels share closely similar shapes, indicating a similar distribution over that parameter range; this does not license the claim that the failure mechanism is unchanged over a wider range, since budget length and mechanism configuration both shift the fitted value substantially (sections 5.1 and 12). Third, the mean failure time scales with driving strength as a power law of exponent −0.873 (per-level means fitted by OLS in log-log, 9 points, residual df 7, t-based 95% interval [−0.899, −0.847]). This requires a conditional reference rather than a theoretical one: the measured growth-rate exponent of 0.59 implies −0.59 only if the mutation rate grows roughly linearly toward a fixed level and the cost denominator b4 were constant. The measured −0.873 is steeper — that is the deviation requiring explanation. The earlier framing against −1 has been corrected. Fourth, across the tested probe intervals the estimation error is dominated by systematic bias (the estimate runs about 3.4 to 4.0 times the truth); raising the sampling rate reduces seed-to-seed dispersion but does not measurably reduce mean bias.

To check whether the phenomenon is an artefact of simulation design, I replicated it on a public chemical-sensor dataset: trained on an early batch and tested on later ones in chronological order, accuracy falls from a holdout baseline of 0.9925 to 0.363 while the model s own reported confidence moves only from 0.951 to 0.849. The same pattern appears in measured data.

The fourth result carries the main claim, but on two levels that must be kept apart. Inside the model, silent failure comes not only from finite sampling error but from structural bias in the estimator — raising sampling to the limit does not remove it. In the real data, what is directly observed is that performance degradation decouples from self-reported confidence; attributing that to estimator bias applies to this model, not to that dataset. I state three propositions explaining why failure is unobservable once probing stops, why detection delay has a lower bound set by the sampling rate, and why failure closes the very channel through which it might be seen.

Keywords: bounded agent, silent failure, first-passage time, Weibull distribution, observability, computational experiment

## 1. The problem

Many systems fail without signalling. Sensors drift; models go stale; organisations lose competence while their dashboards stay green. In each case the defining feature is not that the system breaks, but that its own instruments cannot confirm the break.

This report formalises that situation in a minimal model. The question is not how to build a stronger agent, but under what conditions a bounded agent can — or cannot — know that it has already failed.

## 2. Model

**Environment.** A 20×20 grid of 400 cells, each holding one of three states: mine, number, empty. Mines are placed initially with probability b1, giving an initial mine ratio a1; the initial number-cell ratio a2 follows from the mine layout. Each cell carries its own mutation rate b2, with global mean b3. The mutation rule is asymmetric: a mine becomes a non-mine with probability 1−b2, and a non-mine becomes a mine with probability b2, so the mine ratio drifts towards b3. A propagation rule adds heterogeneity: when the current mine ratio exceeds a2 times a threshold c1, each mine selects part of its neighbourhood with probability a2·c2 and shifts the local b2 by h1, with upward moves more likely than downward ones (0.7 against 0.3).

**Agent.** The agent observes only revealed cells and probe readings, and maintains a single estimate b4 of the global mutation rate. Its decisions compare two lines, both built only from information the agent itself can obtain: an expected line f = α·â3 + β·b4 and a perceived line g = γ·a1 + δ·b4 + θ, where â3 is the mine ratio the agent estimates from the states of cells in its memory, b4 is its estimate of the global mutation rate, a1 is the initial mine ratio, and θ is a residual resampled at each decision. Note that f uses b4 rather than the true b3: the agent cannot read b3, and this is a structural assumption of the model. The cost of a defusal is

    d1 = 0.5 · N · b3² / b4

When d1 exceeds 2% of N (i.e. 8), the agent loses the ability to perform that action. It then enters a refractory period, after which the ability returns and one adjudication opportunity is granted: a local region of 17 cells is frozen and the ability is re-evaluated at fixed cost.

The structural assumption that matters is this: the agent never reads the true b3. It only has b4, inferred indirectly from probes.

Statistical uncertainty in the real-data sections does not come from repeated runs. The classifier is initialised at zero and trained by full-batch gradient descent, so rerunning on the same data reproduces identical numbers; repeated execution yields no spread. All uncertainty comes from sampling of the test data, and is reported as bootstrap 95% intervals over one thousand resamples wherever a real-data metric appears.

## 3. Methods

All experiments are numerical. The code is public, and scan jobs run in the cloud in batch. Each parameter setting uses 25 to 200 independent random seeds, and frequency estimates are reported with intervals.

Statistical tools: maximum-likelihood fitting of the Weibull distribution with censoring, likelihood-profile confidence intervals, likelihood-ratio tests, log–log regression for scaling exponents, and the bootstrap. To avoid time-window artefacts, every statement about whether failure occurs is reported together with the budget length and the censoring fraction.

## 4. Results

### 4.1 One-directionality of the mutation rate, and the trend of cost

The mutation rate never decreases — this holds strictly, since the two processes that change it (local heating from failed defusals, and propagation) are both non-negative.

Cost d1 = 0.5·N·b3²/b4 cannot be claimed monotone: the denominator b4 is the agent's estimate and itself rises over time, monotonicity of b3²/b4 is not proved, and early runs show a brief dip. What can be claimed is a sustained upward trend over the main operating range.

Inevitability of failure likewise does not follow from monotonicity. The mutation rate is bounded in [0,1]; if it converges while the estimate stays bounded, cost can converge below the threshold. The near-100% failure rates observed in experiments are an empirical fact within the tested parameter range, not a mathematical necessity.

### 4.2 Failure times are describable by an aging-type law over the tested range

With 130 seeds on each of nine driving levels, 1170 samples are obtained, of which 0.3% are censored.

Fitted per level, the shape parameters are 1.380, 1.390, 1.450, 1.500, 1.460, 1.480, 1.530, 1.490 and 1.420 — all above one, spanning 1.38 to 1.53.

One point needs stating: pooling all nine levels and fitting once yields only 1.128, well below any individual level. The reason is that mean failure time ranges from 3051 to 741 steps across levels, a factor of four, so pooling mixes nine Weibull distributions of different scale and pulls the shape parameter down systematically. This report therefore quotes the per-level results and does not adopt the pooled value. The phenomenon itself also shows that pooled fitting is valid only when the levels share a comparable scale.

### 4.3 Scaling of failure time with driving strength

Mean failure time falls from 3086 steps at driving strength 0.008 to 744 steps at 0.040. Log–log regression gives an exponent of −0.873 (standard error 0.011; 95% interval [−0.895, −0.851]), clearly excluding −1.

The deviation matters. If failure were simply the mutation rate growing linearly to a threshold, the exponent would sit near −1. Two further measurements locate the difference. The growth rate of the mutation rate is sub-linear in driving strength, with an exponent near 0.59. And the failure moment is tightly synchronised with the moment the mutation rate reaches a level: the ratio between the two times is stable at about 0.70 across nine settings, with no trend.

### 4.4 Probe precision: bias dominates

Varying the probe interval from 3 to 20 raises the across-seed standard deviation of the estimate from 0.085 to 0.154. The direction matches the expectation that denser sampling gives steadier estimates, but the magnitude is weaker than the inverse-sample-size prediction (1.8× observed against 2.6× predicted), suggesting redundancy between successive probes.

More important: mean absolute error is essentially unchanged across the four settings (0.29 to 0.31). The definitions matter here: that error is the seed-averaged |b4 − b3| at the end of each run, while the stated ratio of 3.4 to 4.0 is the mean of b4/b3 over the same runs — two descriptions of one dataset, not two independent results. The error is dominated by systematic bias rather than noise, and raising the sampling rate does not touch it.

### 4.5 Why failure is invisible: three propositions

**Proposition 1 (unobservability), stated on three time scales.** At a single moment, the failure verdict is not a function of the observation history — and this step must be supplied explicitly, since a different global mean does not by itself imply a different verdict. Existence construction: take any feasible state S with 0 < θ − d1(S) = ε, where ε is small enough that a single-cell change can cross it (always possible since ε can be made arbitrarily small). Choose an unprobed, unrevealed cell and raise its local mutation rate by Δ, small enough that 1 − b2 stays valid but large enough that the induced rise in b3 pushes d1 above θ, giving S′. The construction is numeric. With N = 400, h1 = 0.015, θ = 8 and a shared estimate b4 = 0.48: the threshold sits at b3* ≈ 0.13856, one step shifts b3 by 3.75×10⁻⁵, and adjacent reachable states differ in cost by about 0.0043. The two nearest grid points straddling the threshold are b3 = 0.1385625 (d1 = 7.9998) and b3 = 0.1386 (d1 = 8.0042). Both states share the same b4 and differ only in one unprobed, unrevealed cell raised by one step h1 — observationally identical, since that cell never enters any observation, yet the verdict differs. Over a finite window in which no probe covers that cell, the observation histories of the two environments cannot be distinguished — this holds, but requires the coverage condition. Over an arbitrarily long time it does not hold: the altered cell's future flip probability has changed, and once it enters probe range or is revealed the two histories diverge. The proposition is therefore that failure is undecidable while its channel does not cover it, not that it is undecidable forever. Hence no rule based on observations alone can decide whether failure has occurred.

**Proposition 2 (detection delay), downgraded to a hypothesis.** In the classical sequential change-point detection setting, if observations are independent and identically distributed before and after the change point with known distributions f0 and f1, and false alarms are constrained by the pre-change average run length E∞[T] ≥ γ, Lorden [1] defines detection delay as the worst-case conditional expected delay over the change-point time and the pre-change observation history. For this criterion, CUSUM is asymptotically minimax optimal as γ→∞, with first-order detection-delay scale log γ / I1, where I1 = E1[log(f1(X)/f0(X))] = KL(f1 || f0). Moustakides [2] subsequently proved that, in his known-distribution i.i.d. model and under corresponding regularity conditions, the Page-CUSUM procedure is exactly optimal for Lorden's criterion. These conclusions depend on those model assumptions and the false-alarm constraint and cannot be extended directly into an unconditional detection-delay lower bound for general dynamical systems. This report establishes no correspondence between those prerequisites and the present simulation: no probability model, no null and alternative, no false-alarm definition, no formal sampling-rate or coverage quantity, no concrete bound. Real probing is not i.i.d., and spatial coverage depends on the agent's path. Accordingly this report does not claim that the current model satisfies any specific lower bound; a natural hypothesis is that increasing the probe interval may increase detection delay, but that remains a hypothesis.

**Proposition 3 (self-reference), narrowed.** By design, losing the ability also removes the ability to place probes — the active-probing channel closes. This is not the only information source: revealed cell states, action outcomes, and the adjudication opportunity after the refractory period remain. The accurate claim is that failure weakens the capacity to acquire new environmental information, not that it closes every channel. Being hard to see is a consequence of failing.

A counterfactual supports the third proposition: when probing is allowed during disablement, the probability of failure remains 1.00 while the disabled-time fraction drops from 0.528 to 0.398 — relief, not removal.

### 4.6 Spatial self-causation: mine distribution follows the agent's path

Mutation rate is not spatially uniform. Recording, per cell, how often it was heated and how often it was revealed shows a spatial correlation between the two of 0.34 to 0.48, always positive: places the agent visits become hotter, flip more often, and are therefore more likely to contain mines.

The mechanism is explicit. Revealing a non-mine cell raises the mutation rate of its nine-cell neighbourhood by a fixed step; hitting a mine does not. The agent's path thus rewrites the statistical structure of the environment.

The spatial coefficient of variation of mutation rate is 0.65 to 0.93, meaning the standard deviation is 65 to 93 percent of the mean. An agent that probes only locally therefore carries a fixed gap between its local reading and the global mean, a second silent source independent of estimator bias.

This forces a correction: the report previously described degradation as externally accumulated, but the data show that at least part of it is self-caused — the agent's own path raises the mutation rate in the region it occupies.

## 5. Discussion: why not a phase transition

An earlier version of this work framed the phenomenon as an absorbing-state phase transition. I abandoned that framing for three reasons.

First, an absorbing state requires a configuration with strictly zero escape probability. The current model has a refractory period, so disablement can be undone; only the variant with recovery disabled is strictly absorbing.

Second, the central quantity of a phase transition is a stationary order parameter. What I measure is "did failure occur within a fixed budget", which depends on the budget length. That dependence produced an artefact in an early size scan, where larger grids appeared *less* likely to fail.

Third, critical exponents and finite-size collapse are missing. A nine-cell scan returned probability 1 everywhere, leaving no curve to collapse.

The better frame is reliability theory and first passage. The data point at it: monotone degradation, a failure-time distribution, a rising hazard, and a power-law response of the time scale to driving strength. Formally the question belongs to degradation failure and first-passage times; its structural core belongs to detectability in partially observed systems, i.e. observability in the control-theoretic sense.

In one sentence: this is not a phase-transition story but a story of monotone degradation, failure by threshold crossing, and failure that cannot be observed from inside.

Every conclusion in this report was obtained in the parameter range where the propagation mechanism does not fire. The designed rule requires the mine ratio to exceed the number-cell ratio times the trigger threshold, and under this model's number-cell ratios that threshold always exceeds the actual mine ratio, so the rule never executed in any run. What this report therefore describes is a single-mechanism model: failed defusals raise the mutation rate of neighbouring cells, and the accumulating rate drives cost across the threshold. The version with propagation enabled is left to future work.

### 5.1 Failure shape under two mechanisms

The main body of this report studies the single-mechanism model (propagation rarely fires), whose per-level shape parameters run from 1.38 to 1.53 and whose mean failure time falls from 3051 to 741 steps as driving strength increases.

Lowering the propagation trigger to c1 = 0.3 makes the mechanism participate substantially (triggered on roughly 60 to 75 percent of steps, about 65 percent at the midpoint). The same code then gives per-level shape parameters of 1.62 to 1.80; across driving strength from 0.008 to 0.040, mean failure time falls from 1627 to 351 steps over 900 uncensored samples. As a same-level comparison, at driving strength 0.008 the single mechanism gives 3051 steps against 1627 for the double mechanism.

Pushing further, with the ability threshold raised to 0.08 to 0.20 and b1 = 0.10, propagation fires in 100% of steps and the shape parameters rise to 3.28, 4.34 and 5.60 for thresholds 0.08, 0.12 and 0.20, with the standard deviation shrinking as the threshold rises.

All three groups point the same way: stronger positive feedback in the mechanism goes with a larger shape parameter and a faster-rising hazard. One caveat is essential — the three groups differ in initial mine ratio, driving strength and trigger threshold, so this is not a single-variable comparison. It is a description of a trend, not a quantitative measurement of mechanism strength, and it does not settle the source of k > 1 under the single mechanism.

All three groups were run with the current code and are reproducible (see the provenance mechanism described under reproducibility).

## 6. Limitations

The rules and parameters of the simulation are set by the researcher, so the simulation is self-consistent rather than a direct validation of any real failure law. External validity currently rests on a single public dataset (chemical-sensor drift), and whether the pattern transfers to systems with feedback loops between monitoring and control remains open.

The distributional result assumes a Weibull family. A comparison against an inverse-Gaussian alternative favoured the Weibull strongly, but only at one parameter setting; a systematic model comparison is still owed.

The detector experiment has not been run. Proposition 2 is at present theoretical.

Parameter exploration concentrates on h1 and b1; other parameters (θ, probe radius, adjudication cost) received only local checks.

**No predictions were registered before the experiments.** Every conclusion was observed after the fact; none went through a write-the-prediction-then-test cycle. This does not weaken the conclusions, but it does prevent any claim that they were anticipated: a prediction made in hindsight cannot be falsified, so no such claim is made here.

**The design document and this report describe different models.** The design specifies two mechanisms (defusal heating plus mine propagation), but propagation fires very rarely under the current parameters, so this report in fact studies a single-mechanism model. A reader who sees only the abstract should know this.

**The real data cover one domain and are all offline.** The gas sensor is the only real dataset; the survey data give a negative result; concept shift is constructed artificially. Online deployment conditions — label delay, policy feedback — are not addressed.

## 7. Reproducibility

Repository: https://github.com/prity925/D . The numbers in this report correspond to commit adde0f4 (2026-12-13); git checkout adde0f4 reproduces that exact version.

Simulation and scan scripts are under simulation/ and scripts/; scan jobs run on GitHub Actions with workflow definitions under .github/workflows/. Every result set ships a provenance.json recording the commit hash, full parameters, run time, and Python/numpy versions.

Entry points: scripts/scan_ttf.py (failure-time scans), scripts/gas_baseline.py (fair baseline), scripts/calibration_experiment.py (channel strategies), scripts/scan_deep.py (high-threshold regime), scripts/provenance.py (provenance records). The same commit, parameters and seeds reproduce identical results. Early data in this study had no such record and proved unreproducible; it has all been re-run with the current version.

## 8. Glossary

*Bounded agent* — an actor whose observation and action are limited, and which cannot read the global state directly.

*Mutation rate (b2, b3)* — the per-cell probability of a state flip; b3 is the average over all cells.

*Defusal cost (d1)* — the number of steps a costly action takes, set by the mutation rate and the agent's estimate.

*Threshold* — the cost above which the action becomes impossible; 8 here, i.e. 2% of the cell count.

*Disablement* — loss of the ability to perform the costly action.

*Refractory period* — a forced wait after disablement, after which the ability returns.

*Adjudication* — an action that freezes a local region and re-evaluates ability at fixed cost.

*First-passage time* — the moment a stochastic process first hits a given boundary; here, the moment cost first exceeds the threshold.

*Survival function* — the probability of not having failed by time t.

*Censoring* — a run ends before failure, so only a lower bound on its failure time is known.

*Weibull distribution* — a standard family for failure times, with a shape parameter and a scale parameter.

*Shape parameter (k)* — below 1 indicates infant mortality, 1 indicates memoryless failure, above 1 indicates aging.

*Scale parameter (λ)* — sets the overall magnitude of failure times.

*Scaling exponent* — the slope of two quantities on log–log axes, e.g. −0.87 for failure time against driving strength.

*Systematic bias* — the part of an estimate that deviates from truth on average; more samples do not remove it.

*Variance* — the spread of estimates around their mean; more samples do reduce it.

*Aging failure* — a failure mode whose hazard rises with operating time.

*Observability* — whether internal state is uniquely determined by a system's outputs.

*Detectability* — whether a hidden event can in principle be judged to have occurred.

*Order parameter* — a scalar describing the macroscopic phase of a system; central to phase-transition theory.

*Finite-size scaling* — whether data from different system sizes collapse under rescaling, a test for critical behaviour.

*Absorbing state* — a state from which escape is impossible; not adopted here.

*Metastable state* — not inescapable, but extremely long-lived.

*Self-organized criticality* — the theory that a system tunes itself to a critical point and produces power-law avalanches; not supported by my data.

*Calibration error* — the gap between a model s reported confidence and its actual accuracy; measured as the b4/b3 ratio in simulation, and as binned confidence minus accuracy on real data.

*Kolmogorov-Smirnov distance* — the maximum vertical gap between two empirical distributions; used here to quantify how far a new batch has drifted from the training batch.

*Prediction entropy* — the uncertainty of the model s output distribution over classes; high entropy means hesitation, low entropy means decisiveness, and decisiveness is not the same as correctness.

*Silent failure* — failure invisible to the system's own observation. A descriptive term coined here, not an established technical one.

## 9. External validation on real sensor data

Beyond the model, I tested whether the same metrics hold on real data. I used a public gas-sensor array dataset: sixteen chemical sensors, six gases, 13,910 measurements collected over thirty-six months and grouped into ten chronological batches.

Method: train a multinomial logistic regression on the first batch, then test on the remaining batches in order, recording accuracy and the model's own confidence (maximum class probability) for each batch.

Results: the first batch is split 7:3 into training and holdout; the holdout portion gives accuracy 0.9925 (interval 0.970 to 1.000) with mean confidence 0.951 and gap −0.041 (interval −0.064 to −0.017). By the second batch accuracy falls to 0.846 while confidence stays at 0.940; the fifth gives 0.340 with 0.969; the tenth gives 0.363 with 0.849. Across the sequence accuracy drops about 63 percentage points while confidence drops about 10.

Calibration error, computed against prediction correctness, rises from 0.041 to 0.486, and the gap between confidence and accuracy moves from −0.046 to 0.486 (interval 0.473 to 0.503); the two do not overlap. The tenth batch gives accuracy 0.363 (interval 0.347 to 0.378) with mean confidence 0.849.

To make failure an operational event on this data, a criterion is needed. We use: a batch fails when its accuracy falls below half the holdout baseline (half of 0.9925, about 0.496). Under this criterion the first three batches have not failed (0.9925, 0.846, 0.686); the fourth crosses the line (0.472), and every later batch stays between 0.316 and 0.459.

First failure therefore occurs at the fourth batch, which corresponds to the first-passage time in the simulation: monotone degradation until a line is crossed. In simulation the failure probability is close to 1.00 because the budget is far longer than the mean failure time; the real data covers only ten batches, so both the pre-failure and post-failure regimes are visible. The two are consistent; only the observation length differs.

This matches the phenomenon seen in simulation: performance has collapsed while the system's report about itself has barely moved. The difference is that here the drift is in real instruments, not in rules I wrote. Silent failure, in other words, is not an artefact of my simulation design; it has a counterpart in measured data.


### 9.1 Which monitor fires first

On the same data I compared four monitoring signals across the ten batches, three of which need no labels.

Feature drift, measured as the mean Kolmogorov-Smirnov distance between each batch and the training batch, gives 0.075 on the first batch (holdout against training subset — the sampling-noise level within one distribution) and jumps to 0.273 at the second, roughly 3.6 times that noise level; it reaches 0.523 by the fifth. These figures come from the single-pass configuration of section 9.1; the three-metric comparison in section 12 uses a different subsampling setup giving 0.294 for the same batch. The two do not conflict but cannot be quoted interchangeably. Mean confidence, which needs no labels either, drifts from 0.951 to 0.940 and 0.914, and does not fall clearly until the eighth batch (0.704), by which point accuracy is 0.316. Prediction entropy behaves erratically: 0.166, 0.138, 0.199, 0.131, 0.109 — it falls at the fifth batch even as accuracy is already down to 0.340, because the model is confidently wrong. Calibration error, which does require labels, rises in step with feature drift, from 0.041 to 0.141 to 0.283.

Within the covariate-shift setting examined here, the comparison yields a practical rule: monitoring the input distribution reveals trouble earlier than monitoring the model s own confidence, which can stay flat for several batches. Confidence can serve as a secondary signal, but it should not be the primary safety indicator. Section 11 shows where this rule breaks down entirely.

### 9.2 A boundary check on survey data

To test whether the phenomenon still accumulates in a continuously calibrated system, public photometry from the Sloan Digital Sky Survey (SDSS) was used. One sky region (right ascension 180 to 181 degrees, declination 0 to 1 degree) was queried, grouped by observation run, and ordered by modified Julian date, giving six batches spanning eight years. Features were five-band photometry, four colour indices, and three shape parameters. The earliest batch was used for training, the task being star-versus-galaxy classification. The improved relative photometric calibration (ubercalibration) method for SDSS imaging data is described in [14]. However, the Data Release and specific photometric-calibration version of the SDSS data used in this study were not recorded, so it cannot be confirmed that these data used the ubercalibration procedure described in [14].

Results: the 1999-03-20 batch (training) gives accuracy 0.851, confidence 0.820, gap −0.031; 1999-03-21 gives 0.708, 0.837, 0.129; 1999-03-22 gives 0.811, 0.815, 0.005; 2001-01-14 gives 0.785, 0.831, 0.046; 2001-02-22 gives 0.765, 0.830, 0.065; 2007-04-20 gives 0.808, 0.820, 0.012.

Across eight years the gap peaks at 0.129, in the 1999-03-21 batch, and does not accumulate afterwards. The 0.129 quoted in the next section comes from this table.

 Interpretation: the survey pipeline calibrates photometric zero points continuously against standard stars, which suppresses systematic drift. The residual differences come from single-night observing conditions that a calibrator cannot remove. In this system, silent failure therefore appears as an occasional batch effect rather than monotone accumulation.

### 9.3 Labelled-feedback strength and the final calibration gap

The earlier comparison put three different systems side by side, mixing domain, task, and data volume. To isolate the observation channel itself, I ran a controlled experiment on a single dataset and a single model, changing only how many labels become available as batches advance.

Four strategies: channel closed (trained on the first batch only, never updated); channel occasionally open (twenty labels every third batch); channel half open (twenty labels per batch); channel fully open (every batch relabelled). The discipline: before evaluating batch i, the model may use only labels from batches 1 to i−1; batch i's labels are added after evaluation, so no label leaks.

Final-batch results, with bootstrap 95% intervals in brackets: channel closed gives accuracy 0.352, confidence 0.880, gap 0.528 (0.512 to 0.543); occasionally open gives 0.565, 0.762, 0.197 (0.183 to 0.213); half open gives 0.626, 0.716, 0.089 (0.075 to 0.104); fully open gives 0.702, 0.750, 0.048 (0.034 to 0.062). All four intervals are pairwise disjoint.

The gap falls monotonically across the four discrete strategies, and each step dwarfs the within-batch noise. The strength of this conclusion must be stated plainly: data and model are held fixed and only the number of labels per batch changes, so the four strategies differ clearly. But each strategy was run once, the bootstrap intervals cover only test-sample sampling variability — not training variability, not label-subset sampling, and not independent replication. It supports the direction that feedback volume reduces the gap; it does not amount to strict causal identification.

These results must be confined to what was actually measured: accuracy, confidence and the final calibration gap across four discrete labelling strategies. Within those four, feedback strength and the final gap are monotonically associated; the judgement supported is that the amount of labelled feedback affects the gap between estimate and true performance. The experiment does not measure detection delay — neither the true failure time, nor the first alarm, nor the difference between them, nor how that difference varies with feedback strength. Gap and detection delay are different quantities and cannot substitute for one another: a system could carry a large gap yet still be noticed early through a sensitive indicator. A dedicated experiment on detection delay followed, but its conclusion is methodological. The plan was to concatenate the test samples of batches 2 to 10 in order, cut them into blocks of 200, and measure block-level delay. That route fails: within a single batch, accuracy runs 0.985 → 0.940 → 0.665 → 0.460 → 1.000, recovering after dropping. Genuine degradation does not recover. The reason is that sample order inside the data files is not chronological — it reflects measurement runs of different gas mixtures — so class composition varies between blocks and accuracy tracks composition rather than drift. Sample-level ordering therefore cannot serve as a degradation time series, and a "first failing block" is a composition artefact.

Measured at batch granularity, delay is computable. Under the half-baseline criterion the operational failure is batch 4 (accuracy 0.472, below 0.496). Taking batch 1 (holdout against training subset) as the noise level for the KS distance: KS rises to roughly 3.6 times that level by batch 2 — two batches *before* failure — while mean confidence does not fall clearly until batch 8 (0.704), four batches *after*.

The weight of this result must be stated: ten batches, one evaluation pipeline, no detection-versus-false-alarm curve, no independent replication. It is an observed ordering in one dataset, not a general measurement of detection delay, and it supports no lower bound.

The theoretical consequence is that the unobservability claim should be upgraded from a qualitative statement — if the channel is closed, failure is unobservable — to a quantitative one: the weaker the channel, the longer failure survives undetected. Only the latter form can be compared against engineering practice.


### 9.4 Calibration gradient: a step, not a slope

Sections 9.3 and 9.4 use different experimental configurations, and their final-batch numbers should not be compared with one another. Section 9.3 compares four discrete strategies (no calibration, twenty labels every third batch, twenty per batch, full relabelling) with final gaps of 0.528, 0.197, 0.089 and 0.048. Section 9.4 compares seven label volumes from zero to a full batch, with final gaps of 0.525, 0.142, 0.177, 0.180, 0.137, 0.051 and 0.041. The labelling budget and accumulation differ, which is why "twenty per batch" is 0.089 in 9.3 and 0.180 in 9.4 — different settings, not a contradiction.

Section 9.3 compared four channel strengths, but the gaps between them are wide. To see how the gap varies continuously with calibration volume, the number of labels available per batch was varied: zero, five, ten, twenty, fifty, one hundred, and the full batch.

Final-batch gaps are 0.525, 0.142, 0.177, 0.180, 0.137, 0.051, 0.041. Averaged over the first five batches the gaps are 0.265, 0.163, 0.097, 0.070, 0.053, 0.070, 0.060.

Two features are worth recording. First, there is a clear step between zero and five labels, the gap dropping from 0.525 to 0.142, a fall far larger than the batch-to-batch noise. Second, the gap does not continue to fall monotonically after five labels: at ten labels it is 0.177 and at twenty 0.180, both above the five-label value, before dropping to 0.051 at one hundred and 0.041 with full labels.

A caveat: each configuration was run once, and final-batch accuracy itself varies between 0.55 and 0.58, so differences among the five, ten and twenty configurations cannot be read as a trend. What can be asserted is the step between zero and five, and that the level beyond five labels sits well below the zero-label case.

This agrees with section 4.4: the error is dominated by systematic bias rather than variance. Calibration corrects the easier part of that bias, which is why the first step is large; the remainder cannot be removed by adding samples, which is why the curve flattens.

A testable inference follows: if the residual gap is indeed bias, further increasing label volume will not help much, whereas changing the estimator's structure (for instance, introducing an independent calibration source) would. The latter was not attempted here.


## 10. How the model relates to reality

### 10.1 Where the simulation results come from

Monotonicity requires a more careful statement. The mutation rate never decreases — that holds: only two processes act on it, local heating from failed defusals (always a positive step) and propagation (which fires very rarely). Cost is quadratic and increasing in the mutation rate — that also holds. But cost is inversely proportional to the estimate b4, which itself rises over time, so monotonicity of b3²/b4 is not proved; the cost curve in early runs does show a brief rise-then-fall segment. What is accurate is that over the main operating range cost trends upward, and monotone growth of the mutation rate is one source of that trend. Strict monotonicity of cost does not hold, and failure follows even less: the mutation rate is bounded in [0,1], so if it converges while the estimate stays bounded, cost can converge below the threshold. The high failure rates observed experimentally are an empirical fact within a parameter range, not a mathematical necessity.

The distribution of failure times comes from the randomness of the growth path. The mutation rate is monotone, but each flip is random, so the crossing time is a first passage of a randomly growing process.

The report cannot currently offer a definite mechanism for why the shape parameter exceeds one; it can only rule one possibility out.

An earlier version attributed the rising hazard to positive feedback through spatial propagation, and that explanation has been refuted. Propagation requires the mine ratio to exceed the number-cell ratio times the trigger threshold; the number-cell ratio is 0.27 to 0.53, placing that threshold between 0.41 and 0.79, while the observed mine ratio never exceeded 0.20. Over 25 seeds, four driving levels and 4000 steps, the mechanism fires about twice per run on average, some 1.5% of all heating. **It can therefore be concluded that growth of the mutation rate comes almost entirely from failed defusals heating neighbouring cells, with propagation contributing negligibly.**

That exclusion is sound, but exclusion is not explanation. Only one candidate path remains: cost is quadratic in the mutation rate while the rate grows roughly linearly in time, so cost grows roughly as the square of time. That path has not been tested — the cost-exponent experiment failed because the time scale ran away, as recorded in the advanced-experiment notes — so the position of this report is: **the value of k is reliable (1.38 to 1.53 per level, 0.3% censoring); its mechanism is undetermined.**

The scaling exponent combines growth rate with threshold. Driving strength h1 sets the heating step used both by failed defusals and by propagation; since propagation barely fires in the main experiments, only the defusal path is active. The measured growth-rate response is sub-linear (exponent about 0.59). If failure were governed only by the mutation rate reaching a fixed level, failure time would scale as h^−0.59; the measured −0.873 is steeper, indicating a second factor that remains unidentified. Supporting evidence: the failure moment stays tightly synchronised with the moment the mutation rate reaches a level, the ratio holding near 0.70.

One point must be stated plainly: −0.87 is a fitted value, not a derived one. What exists is a mechanistic lead, not a proof.

### 10.2 What is homologous and what is not

The homology lies in the control structure, not in the detailed dynamics.

Five positions are strongly homologous: the hidden degradation quantity (performance decay in a real system); the system's own estimate (reported confidence); the discrepancy between them (the calibration gap); the threshold event (performance falling below an acceptable level); and the observation channel (labels, calibration, monitoring).

One position is weakly homologous: monotonicity. Real degradation is usually one-directional but not necessarily — hardware can be replaced and models retrained — so this requires a caveat.

Three positions are not homologous and should be ruled out explicitly: the spatial grid has no counterpart; the propagation rule (higher mutation rate producing faster propagation) corresponds to component aging rather than spatial contagion; and the two-system decision structure (expected line, perceived line, adjudication) is a design choice specific to this model and should not be forced onto other systems.

The claim is therefore "the same class of failure mode", not "physical equivalence".

## 11. Concept shift: where input monitoring fails

The conclusion of section 9 has a sharp boundary that must be stated on its own. If drift lives in the input distribution (covariate shift), monitoring inputs can warn earlier. If drift lives in the relation between inputs and labels (concept shift), input monitoring fails completely.

To obtain a clean contrast, class labels were swapped on an identical set of inputs: the inputs are byte-identical, so the Kolmogorov-Smirnov distance between feature distributions is identically zero, and the only thing that changes is the mapping from x to y.

On the training batch: with no swap, accuracy 0.993 and confidence 0.951; after swapping one class pair, accuracy 0.575 and confidence 0.951; two pairs, 0.326 and 0.951; three pairs, 0.002 and 0.951.

Accuracy collapses from 0.993 to 0.002 while confidence does not move by a single digit, and input monitoring produces no signal at all. This is the most complete form of silence in the study: the system does not merely fail to know, it has no internal evidence of any kind available to it.

The applicable boundary follows: monitoring the input distribution covers covariate shift only. Concept shift requires labels, or external knowledge about task semantics; label-free input monitoring cannot see it. This is also why detectability has to be discussed as a property bound to a specific type of drift, rather than as a general question of whether a system can notice its own failure.

## 12. Analytical choices and robustness

Every data analysis contains choices, some of them made after seeing results. This section lists them and reports which conclusions survive.

**Choice 1: the failure criterion.** Section 9 defines failure as accuracy falling below half the training-batch value. This is an operational definition adopted to answer "which batch counts as failed"; it has no theoretical basis. With an absolute threshold or a significance criterion, the first failed batch moves. Batch numbers derived this way should be read as artefacts of the criterion.

**Choice 2: the training batch.** All earlier experiments trained on the first batch alone. Training on the first three batches jointly lowers the final-batch gap for logistic regression from 0.536 to 0.255, and the first seven batches become almost gap-free.

**Choice 3: the model type.** On the same data, k-nearest neighbours (k=7) gives a final-batch gap of 0.424, and 0.428 under joint training.

Across four combinations the final-batch gap falls between 0.255 and 0.536. The conclusion that survives is that the gap exists and has a consistent direction; its magnitude is not an intrinsic constant of the system but a function of training range and model choice. Any citation of a figure such as "a gap of 0.5" must state the training and model conditions.

**Choice 4: dependence of the scaling exponent on initial conditions.** The nine-level scan at initial mine ratio 0.03 gave an exponent of −0.873 (interval −0.895 to −0.851). Holding everything fixed and changing that ratio to 0.05 gives −0.769 (interval −0.835 to −0.702), which does not overlap the earlier interval.

"About −0.87" should therefore read "between −0.77 and −0.87, depending on initial conditions". The qualitative claim is unaffected: neither interval contains −1, so failure time always depends on driving strength more steeply than a simple inverse.

**Choice 5: the drift metric.** Section 9.1 uses only the mean feature-level Kolmogorov-Smirnov distance. A supplementary check compared three metrics: that mean, per-feature one-dimensional Wasserstein distance, and a Gaussian-kernel maximum mean discrepancy (MMD). Thresholds were not chosen by eye: the training batch was randomly split in half, repeated one hundred times, and the 95th percentile of each metric under pure sampling noise was used.

All three metrics cross their thresholds at the second batch and stay above them thereafter. On this data, therefore, the alarm time does not depend on the metric.

One caveat: the drift in this dataset is very strong, with the second batch exceeding its noise threshold by an order of magnitude (KS 0.030 against 0.294, Wasserstein 189 against 1731, MMD 0.0012 against 0.0739). The agreement follows from the signal being far above threshold, not from the metrics being equivalent. Under weak drift, with distances near the threshold, different metrics could alarm at different times; that regime is not covered here.

All three metrics cross their thresholds at the second batch and stay above them thereafter. On this data, therefore, the alarm time does not depend on the metric.

One caveat: the drift in this dataset is very strong — the second batch exceeds its noise threshold by an order of magnitude (KS 0.030 against 0.294, Wasserstein 189 against 1731, MMD 0.0012 against 0.0739). The agreement follows from the signal being far above threshold, not from the metrics being equivalent. Under weak drift, with distances near the threshold, different metrics could alarm at different times; that regime is not covered here.

**Choice 6: window length and censoring.** At a fixed driving strength of 0.015, changing only the budget: at 2000 steps the censoring fraction is 53% and the shape parameter estimates at 0.860; at 5000 and 10000 steps there is no censoring and the shape estimates at 1.750. The first is below one (read as infant failure) and the second above one (read as aging), so two opposite conclusions differ only in budget length. Censored samples compress the left tail and pull the maximum-likelihood estimate down. Rule: any reported shape parameter must be accompanied by its censoring fraction; estimates above 20% censoring are lower bounds only.

**Choice 7: parameter range.** At driving strength 0.001, about ninety percent of runs do not fail within budget, and the few that do fail after about ten steps — an opening transient rather than accumulated degradation. At 0.1 all runs fail but after only 351 steps on average, with the shape parameter falling to 1.300. Conclusions are therefore confined to driving strength between 0.008 and 0.04, outside which the mechanism either fails to start or runs too fast for the distribution to be well behaved.

**Choice 8: code version.** Early data in this study proved unreproducible, and every number reported here was re-run with the current code. See the reproducibility section for details.

**Scale of the checks.** For judging statistical weight: the window check used 60 seeds per cell (three driving levels crossed with three budgets); the parameter-range check used 60 seeds per cell (two extreme driving levels crossed with three budgets); the metric comparison used about 300 test samples per batch under random subsampling; the training-batch and model-type check used 30 to 60 test samples per cell across four combinations; the provenance and code-version check rests on single fixed-seed reproduction. Wherever a check was run once or without independent replication, its conclusion is cited as a direction rather than a quantity.

**Summary.** Three claims are robust: the mutation rate is one-directional; the failure-time distribution shape is stable over this parameter range; and in the four discrete strategies of section 9.3 the gap falls monotonically as feedback strength rises. The finer gradient of section 9.4 supports only a difference between zero and non-zero labels, not point-by-point monotonicity. What is not robust is every specific number — gap magnitude, scaling exponent, and the batch indices implied by the failure criterion. Each must be quoted together with the conditions that produced it.


## 13. Levels of evidence and conclusion

### 13.1 Division of labour between three layers of evidence


The simulation supplies the mechanism hypothesis: given monotone degradation and a closing observation channel, what shape should the failure-time distribution and the calibration gap take.

The real data supply existence evidence: does "performance decays while self-reported confidence does not" actually occur in deployed systems; and they also supply boundaries and corrections.

The controlled experiment supplies a controlled comparison: holding data and model fixed and changing only the number of labels per batch, the gap moves accordingly. It gives consistency evidence rather than strict causal identification — each strategy was run once, and the intervals cover test sampling only.

These three do not confirm one another so much as divide the work. Notably, the real data once corrected the theory: an earlier formulation treated the observation channel as a switch, open or closed, and it was the absence of cumulative degradation in the survey data that pushed the channel to be restated as a continuous quantity with adjustable strength.


### 13.2 Five levels of conclusion


The claims in this report do not carry equal weight. This section locates the main ones so a reader can judge how to cite them. The levels run from assumptions, through internal theorems, to measurements, fits, and inferences built on fits.

**Level 0: model assumptions (set by the researcher, not testable).** The asymmetric mutation rule, the cost formula d1 = 0.5·N·b3²/b4, the disablement threshold, and the way probes work. These are settings, not findings, and everything else in the report presupposes them.

**Level 1: internal theorems and conditional statements.** Only one claim qualifies as a theorem: the mutation rate never decreases, since both processes that change it are non-negative. Monotone cost and inevitable failure are not theorems — cost contains an estimate in its denominator, and the mutation rate is bounded in [0,1], so convergence below threshold is theoretically possible; the near-100% failure rate observed in experiments is an empirical fact within that parameter range. Proposition 1 (failure undecidable while its channel does not cover it) is constructively provable at a single moment — altering the local mutation rate of an unprobed cell changes no observation while changing the global mean; over a finite window it holds under the coverage condition, and over arbitrarily long time it does not hold. These are derivations, but they derive properties of the model, not of the world.

**Level 2: direct measurement (no fitting required, valid only on the specific data).** Accuracy and confidence across the ten gas-sensor batches; the concept-shift experiment, where inputs are unchanged and only labels are swapped; the four channel-strength strategies. None of these depends on a distributional assumption or a regression, and they are the closest thing in this study to the world.

**Level 3: parameter fits (dependent on assumptions and on analytical choices).** Shape parameter 1.38 to 1.53 per level (depends on the Weibull family and on per-level reporting); the scaling exponent (depends on a power-law form and a regression window, and moves between −0.77 and −0.87 with initial conditions); the ratio of 0.70 between failure time and the time the mutation rate reaches a level; the bias ratio of 3.4 to 4.0; the growth-rate exponent of 0.59. These are fitted numbers, not conclusions.

**Level 4: inferences built on fits (second order).** "Failure is aging-type" is the fitted k of about 1.4 to 1.5 combined with the literature's convention that k above one means aging. "Failure time is steeper than the simplified-mechanism reference" compares the fitted −0.873 against the conditional reference −0.59 implied by the growth-rate exponent. "The gap falls with feedback strength" applies only to the four discrete strategies of section 9.3; the seven-step gradient of 9.4 is not pointwise monotone. "Weibull beats inverse Gaussian" compares two fitted models by likelihood.

**How to read.** Level 2 may be cited directly. Level 1 may be cited as a property of this model. Level 3 may be cited only as fitted values, with conditions and intervals attached. Level 4 may be cited only as this study's inference, never as independent evidence, because it stands on level 3 and falls with it.

One clarification deserves emphasis: statements such as "degradation is one-directional" mean, strictly, "degradation is one-directional under the rules of this model". What actually points at the world in this report is the three measurements at level 2.


## References

[1] Lorden G. Procedures for reacting to a change in distribution. The Annals of Mathematical Statistics, 1971, 42(6): 1897–1908. DOI: 10.1214/aoms/1177693055.

[2] Moustakides G V. Optimal stopping times for detecting changes in distributions. The Annals of Statistics, 1986, 14(4): 1379–1387. DOI: 10.1214/aos/1176350164.

[3] Weibull W. A statistical distribution function of wide applicability. Journal of Applied Mechanics, 1951, 18(3): 293–297. DOI: 10.1115/1.4010337.

[4] Meeker W Q, Escobar L A, Pascual F G. Statistical Methods for Reliability Data, 2nd ed. Hoboken: Wiley, 2021. ISBN 978-1-118-11545-9.

[5] Sampath M, Sengupta R, Lafortune S, Sinnamohideen K, Teneketzis D. Diagnosability of discrete-event systems. IEEE Transactions on Automatic Control, 1995, 40(9): 1555–1575. DOI: 10.1109/9.412626.

[6] Guo C, Pleiss G, Sun Y, Weinberger K Q. On calibration of modern neural networks. Proceedings of the 34th International Conference on Machine Learning, PMLR, 2017, 70: 1321–1330.

[7] Quiñonero-Candela J, Sugiyama M, Schwaighofer A, Lawrence N D (Eds.). Dataset Shift in Machine Learning. Cambridge: MIT Press, 2009. DOI: 10.7551/mitpress/9780262170055.001.0001.

[8] Gama J, Žliobaitė I, Bifet A, Pechenizkiy M, Bouchachia A. A survey on concept drift adaptation. ACM Computing Surveys, 2014, 46(4): Article 44. DOI: 10.1145/2523813.

[9] Gretton A, Borgwardt K M, Rasch M J, Schölkopf B, Smola A. A kernel two-sample test. Journal of Machine Learning Research, 2012, 13(25): 723–773.

[10] Massey F J Jr. The Kolmogorov-Smirnov test for goodness of fit. Journal of the American Statistical Association, 1951, 46(253): 68–78. DOI: 10.1080/01621459.1951.10500769.

[11] Scheffer M, Bascompte J, Brock W A, Brovkin V, Carpenter S R, Dakos V, Held H, van Nes E H, Rietkerk M, Sugihara G. Early-warning signals for critical transitions. Nature, 2009, 461(7260): 53–59. DOI: 10.1038/nature08227.

[12] Aalen O O, Gjessing H K. Understanding the shape of the hazard rate: a process point of view. Statistical Science, 2001, 16(1): 1–22. DOI: 10.1214/ss/998929473.

[13] Vergara A, Vembu S, Ayhan T, Ryan M A, Homer M L, Huerta R. Chemical gas sensor drift compensation using classifier ensembles. Sensors and Actuators B: Chemical, 2012, 166–167: 320–329. DOI: 10.1016/j.snb.2012.01.074.

[14] Padmanabhan N, Schlegel D J, Finkbeiner D P, et al. An improved photometric calibration of the Sloan Digital Sky Survey imaging data. The Astrophysical Journal, 2008, 674(2): 1217–1233. DOI: 10.1086/524677.

[15] Sandve G K, Nekrutenko A, Taylor J, Hovig E. Ten simple rules for reproducible computational research. PLoS Computational Biology, 2013, 9(10): e1003285. DOI: 10.1371/journal.pcbi.1003285.

## Appendix A: Authorship and contributions

The model design, parameter setting, mechanism corrections, experiment design, data processing and analysis, external validation, and the writing of this report are my own work.

On the implementation side, the early code framework, the Streamlit interface, and the visualization module were written by N, the second author of this project. Building on that, I revised the simulation core (environment evolution, agent decisions, disablement and refractory logic) and the parameter panel in the interface.

Every conclusion in this report rests on experiments I ran and checked myself; where my judgment differed from someone else's, the data decided.