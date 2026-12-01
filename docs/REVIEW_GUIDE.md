# Reconstructing and reviewing the certification results

The manuscript makes two deadline claims. The first-order theorem treats multiple failed and restored states and a policy that continually revises its leading restored type. The second-order theorem treats a known pair and actions tied on mean information per unit time. Its falsifiable claim is that unequal duration-adjusted variances improve the optimal error exponent at order $\sqrt n$ through feedback. The effect changes the lifetime deadline at order $\sqrt{\log r}$. [First-order theorem](MANUSCRIPT.md#3-uniform-deadline-theorem) · [Second-order theorem](MANUSCRIPT.md#31-optimal-second-order-deadline-for-a-known-pair)

## Rebuild from a clean checkout

Use Python 3.12 and run from the repository root. The first command uses only the standard library. It checks the exact finite likelihood tables by separately propagating rational probabilities through the physical clock and recomputes the recorded plant summary statistics from committed counts and probabilities. The line reporting exact second-order controls should end in 512, representing all 256 preassigned sequences on each of two models. The simulator commands build plant trajectories from the pinned model implementations.

~~~bash
python -m local_self_modeling.manuscript_audit
python -m pip install numpy==2.3.5 scipy==1.17.0 gymnasium==1.2.1 'jax[cpu]==0.4.38'
OPENBLAS_NUM_THREADS=1 python -m local_self_modeling.second_order_controlled_certification_study verify
curl -fsSL https://raw.githubusercontent.com/MaximilianB2/pc-gym/f78d195162ad6056ab1d047d3b6ac53d78b2f13b/src/pcgym/model_classes.py -o /tmp/pc-gym-models.py
OPENBLAS_NUM_THREADS=1 python -m local_self_modeling.external_revisable_certification_study verify --pc-gym-source /tmp/pc-gym-models.py
OPENBLAS_NUM_THREADS=1 python -m local_self_modeling.external_equal_rate_certification_study verify --pc-gym-source /tmp/pc-gym-models.py
OPENBLAS_NUM_THREADS=1 python -m local_self_modeling.external_random_clock_equal_rate_study verify --pc-gym-source /tmp/pc-gym-models.py
OPENBLAS_NUM_THREADS=1 python -m local_self_modeling.external_shared_disturbance_certification_study verify --pc-gym-source /tmp/pc-gym-models.py
OPENBLAS_NUM_THREADS=1 python -m local_self_modeling.external_shared_disturbance_preassigned_study verify --pc-gym-source /tmp/pc-gym-models.py
OPENBLAS_NUM_THREADS=1 python -m local_self_modeling.external_action_clock_certification_study verify --pc-gym-source /tmp/pc-gym-models.py
OPENBLAS_NUM_THREADS=1 python -m local_self_modeling.external_persistent_bias_certification_study verify --pc-gym-source /tmp/pc-gym-models.py
OPENBLAS_NUM_THREADS=1 python -m local_self_modeling.external_bias_amplitude_range_study verify --pc-gym-source /tmp/pc-gym-models.py
OPENBLAS_NUM_THREADS=1 python -m local_self_modeling.external_adaptive_reference_range_study verify --pc-gym-source /tmp/pc-gym-models.py
OPENBLAS_NUM_THREADS=1 python -m local_self_modeling.external_drift_tracking_certification_study verify --pc-gym-source /tmp/pc-gym-models.py
OPENBLAS_NUM_THREADS=1 python -m local_self_modeling.external_event_time_study verify --pc-gym-source /tmp/pc-gym-models.py
OPENBLAS_NUM_THREADS=1 python -m local_self_modeling.external_event_time_study verify --pc-gym-source /tmp/pc-gym-models.py \
  --protocol experiments/external-event-time-cartpole-followup.json \
  --calibration results/external-event-time-cartpole-calibration.json \
  --report results/external-event-time-cartpole-followup.json
~~~

The two exact likelihood tables were registered before the numerical run. At clock eight and the same two-bit cutoff, the return-dependent duration model should give $4864/6561$ for the best preassigned sequence and $7498932027983896928/9073861266125232027$ for the best causal rule. The fixed-duration plant study reproduces at least a seven-percentage-point power advantage at matched false risk in both CartPole and nonlinear four tanks. The standard-library audit independently sums the preassigned likelihoods and dual envelopes for 454 choices of high-variance block count across three horizons and two plants. The original event-time replay preserves CartPole's registered termination failure. The last command replays its separately registered follow-up. The random-clock study verifies matched-risk gain of at least 6.79 percentage points against a bound that gives the preassigned comparator the full terminal timing record in advance. The standard-library audit separately reconstructs 396 terminal clock groups and both upper bounds. [Random-clock registration and results](EXTERNAL_RANDOM_CLOCK_EQUAL_RATE.md) [Second-order registration](https://github.com/zhixuanlyu-beep/Local-Self-Modeling/commit/f264f47) · [Equal-rate preregistration and results](EXTERNAL_EQUAL_RATE_CERTIFICATION.md) · [Event-time registration and results](EXTERNAL_EVENT_TIME_CERTIFICATION.md)

## Independent review targets

- Check the random-time argument with an adversarial joint law of the return and the duration. In particular, allow completion itself to reveal information and allow a visible prefix to carry evidence before completion. The proof uses bounded overshoot and the prefix likelihood factor, and computes variance from the centered reward $\ell-\rho T$.
- Compare the causal and preassigned classes with the same observations at the same physical deadline and required restored-state power. A preassigned sequence may depend on the deadline and independent randomness. An observed-duration-dependent choice of the next action belongs to the causal class.
- For the shared-disturbance study, verify the conditional KL release probabilities and the sign of the variance difference. The finite comparator claim covers six preregistered schedules. The perfect-copy and three-outcome controls test whether matched receipt counts or finer readout suffice on their own. [Shared-disturbance proof and results](EXTERNAL_SHARED_DISTURBANCE_CERTIFICATION.md)
- The follow-up covers every preassigned schedule using conditional clock exchangeability and a prefix-count support function. The standard-library audit reconstructs the 56 upper bounds by enumerating each feasible earliest count and all suffixes. Consider action-dependent clocks as a counterexample to the hypergeometric step. [Proof and prospective follow-up](EXTERNAL_SHARED_DISTURBANCE_PREASSIGNED.md)
- The action-clock study replaces the hypergeometric step with joint time-and-score convolution for completed probes and edge rewards for the next action. Check the one-tick case where the pending action's survival probability changes the support function. The standard-library audit reconstructs 56 bounds from archived edge rewards. [Finite formula and further holdouts](EXTERNAL_ACTION_CLOCK_CERTIFICATION.md)
- For persistent bias, check the trajectory mixture-weight bound and the conditional invariance of the sum of paired opposing readouts. The standard-library audit independently computes 48 combinations from hidden-state occupation counts and multinomial pair laws. The within-pair reversal is a negative control for the required shared nuisance. [Proof, controls, and two external models](EXTERNAL_PERSISTENT_BIAS_CERTIFICATION.md)
- For continuous amplitudes, distinguish the uniform bound over all causal bias schedules from the exact risk of the 64-pair rule at a fixed cap. Check the quadratic-versus-linear Gaussian tail mechanisms with and without a probability floor. The audit uses high-precision decimal KL and independent multinomial sums for 36 combinations. [Saturation proof and holdout](EXTERNAL_BIAS_AMPLITUDE_RANGE.md)
- For movable thresholds, check the fixed-offset condition across search and confirmation, query counting, and the threshold-neighborhood and integrated-envelope lower bounds. The standard-library audit checks 216 calibration or validation cases and independently reconstructs both search and confirmation tail budgets. [Active reference construction and limits](EXTERNAL_ADAPTIVE_REFERENCE_RANGE.md)
- For drift tracking, check that the within-pair shared offset gives the signed null contrast even if the next offset reacts to the updated reference. Verify the negative radial drift margin and occupation inequality at the stated slew limit. The standard-library audit checks the constants and 384 archived cases. [Tracking proof and overload controls](EXTERNAL_DRIFT_TRACKING_CERTIFICATION.md)
- Check whether a prior theorem already implies the same optimal error expansion and lifetime threshold under these assumptions. The controlled-diffusion envelope and the unit-step feedback coding quantile have established precedents. [Primary literature comparison](MANUSCRIPT.md#4-prior-theorems-and-the-proposed-contribution)
