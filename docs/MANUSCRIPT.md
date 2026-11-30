# Self-certification under revisable active sensing

*Working manuscript for technical review*

## Abstract

A controller can maintain usable knowledge of its own operational condition by retaining evidence that can overturn its current estimate and by choosing actions that generate new evidence. We study a precise version of this mechanism. A controller must repeatedly certify that it has recovered, under a single lifetime bound on false certificates and a deterministic physical deadline with prescribed detection probability in every round. Probe times are random, the true recovered type is unknown, and the configuration may change between rounds. In a finite model with a stable configuration within each round, the optimal uniform leading deadline is the logarithm of the round index divided by the worst recovered type's attainable information per unit time. A maximum-likelihood probe rule attains this bound without scheduled exploratory actions. Estimates that prescribe observably different probes are selected only an exponentially tailed number of times. Persistent ambiguity is compatible with the deadline when the prescribed probes preserve the required evidence. Exact counterexamples distinguish this guarantee from permanent commitment after calibration, identification of the exact type, and robustness to changes within a round. Two preregistered studies with externally authored dynamics test finite-deadline predictions in simulation.

## 1. What the system needs to know

We consider knowledge of a system's own operational condition in the form needed for a decision. A reliable certificate says an internal capability has recovered. It may be valid while the specific recovery mechanism remains ambiguous. The internal state that makes this possible is a record of likelihoods computed from completed actions and their consequences. Those likelihoods affect subsequent probe choices and can overturn earlier estimates. Certification uses a separate comparison against all admissible failed configurations.

This formulation starts from a known repertoire of operating laws. The question is what the running controller can form and maintain from its own observations when the active law is hidden. Good-regulator results already connect successful regulation to a model, and experiments with robots have demonstrated recovery driven by revised body models. We ask for a deadline guarantee, its limits, and a matching lower bound over causal controllers. [Conant and Ashby 1970](https://doi.org/10.1080/00207727008920220) · [Bongard, Zykov, and Lipson 2006](https://pubmed.ncbi.nlm.nih.gov/17110570/)

## 2. Model

Let $A$ be a nonempty finite action set, and let $\Theta_0$ and $\Theta_1$ be nonempty finite disjoint sets of failed and restored configurations. At the start of each round $r$, a configuration may be selected as a function of the past. It stays fixed throughout the round. The controller knows the candidate probe laws and observes the round boundary. Given action $a$ and configuration $\theta$, each complete probe transcript has law $P_\theta^a$ independently of earlier outcomes conditional on the chosen action and configuration. The transcript includes its integer duration $T\in[1,M]$ and any observations made before completion. Its alphabet is finite and has common support across configurations for each action. An unfinished probe can expose a prefix of this transcript. Actions are chosen causally, and a new probe can start only after the previous one completes. The controller may use private randomization with a law independent of the configuration.

For fixed $0<\alpha<1$, $0<\beta<1$, and deterministic positive integer deadlines $n_r$, require

1. Over the lifetime, the probability of any certificate issued in a failed round is at most $\alpha$, for every admissible configuration-selection rule.
2. In every restored round, conditionally on each admissible entry history and each restored type, a certificate is issued by time $n_r$ with probability at least $1-\beta$.

The second requirement makes the same deadline available after any observed past. The bound is probabilistic within a round even after fixing this past. Let $d_{ki}(a)=D(P_k^a\Vert P_i^a)$ for $k\in\Theta_1,\ i\in\Theta_0$, and $t_k(a)=\mathbb E_k^a T$. Define

$$
\rho_k=\max_{\lambda\in\Delta(A)}\min_{i\in\Theta_0}
\frac{\sum_a \lambda_a d_{ki}(a)}{\sum_a\lambda_a t_k(a)},
\qquad \rho=\min_{k\in\Theta_1}\rho_k.
$$

Here $\lambda$ specifies fractions of probes. Fractions of physical time are $w_a=\lambda_a t_k(a)/\sum_b\lambda_b t_k(b)$; this change of variables reduces the optimization to a finite zero-sum game with payoffs $d_{ki}(a)/t_k(a)$. In this model $\rho>0$ exactly when every restored–failed pair differs on some action. If a pair agrees on every action, it induces identical distributions for every causal policy, including any observed prefixes.

## 3. Uniform deadline theorem

**Theorem.** If $\rho>0$, every controller meeting both requirements satisfies

$$
\sum_{r\ge1} e^{-\rho n_r-C\sqrt{n_r}}<\infty
\quad\text{for a model- and power-dependent constant } C,
\qquad
\limsup_{r\to\infty}\frac{\rho n_r}{\log r}\ge1.
$$

There is a controller with no scheduled exploration whose action rule is independent of the deadline and that meets both requirements with

$$
n_r=\frac{\log r}{\rho}+O\!\left(\sqrt{\log r}+\log\log r\right).
$$

If $\rho=0$ and $\alpha<1-\beta$, the two requirements are incompatible already in the first round.

### Physical-time concentration

Fix a restored type $k$, an entry history, a horizon $n\ge1$, and any causal probing rule. Write $a_s,X_s,T_s$ for the action, transcript and duration of the $s$th probe, and $\ell_{ki}(a_s,X_s)=\log(P_k^{a_s}(X_s)/P_i^{a_s}(X_s))$. Extend the process after the horizon or declaration as needed by continuing any immediate causal probes. Let $J$ be the first index with $\sum_{s=1}^J T_s\ge n$. For each $s\le n$, the indicator of $s\le J$ is known before the $s$th outcome, and $J\le n$. The stopped sums of $\ell_{ki}-d_{ki}(a_s)$ and $T_s-t_k(a_s)$ are sums of bounded martingale differences. The same is true when an action is randomized since the increment has conditional mean zero given the chosen action. For any fixed $\eta>0$, Azuma's inequality and a union bound over all $i$ give joint fluctuations bounded by $C_\eta\sqrt n$, with probability at least $1-\eta$. If a controller may idle, include a one-tick action with an uninformative transcript for each tick spent idling. It does not increase $\rho_k$.

The sum of durations at $J$ lies in $[n,n+M-1]$. A controller's decision by time $n$ is an event on the extended record containing the $J$ complete transcripts and its causal randomization. On this extended record, the likelihood ratio is the product of the completed-transcript factors because the same policy and stopping rule operate in both laws. The physical-time likelihood can also be obtained by replacing the final factor by the likelihood of the observed prefix when the last probe is incomplete. The prefix factor is a conditional average of the corresponding full-transcript factors under the failed law and hence lies between their minimum and maximum. The record's likelihoods at these two resolutions differ by at most a model-dependent constant.

### Converse

Take a restored type $k$ attaining $\rho$ and fix an admissible entry history. On the high-probability concentration event, let $N_a$ be the number of times each action was taken in the extended record through $J$. The mean costs obey $\sum_aN_at_k(a)\le n+M-1+C_\eta\sqrt n$. The definition of $\rho_k$ applied to the realized action frequencies gives, for at least one failed type $i$,

$$
\sum_a N_a d_{ki}(a)\le \rho \sum_a N_a t_k(a).
$$

Thus for that $i$ the record's log likelihood ratio is at most $\rho n+C'\sqrt n+C_0$. Choose $\eta=(1-\beta)/2$. Under the restored law, the intersection of the concentration event and the deadline certificate event has probability at least $(1-\beta)/2$. Partition this intersection using a fixed tie break for the selected $i$. Some part has restored probability at least $(1-\beta)/(2|\Theta_0|)$. Change measure to its fixed failed type on the extended record. The corresponding failed type therefore assigns probability at least $q(n)=c\exp(-\rho n-C'\sqrt n)$ to the deadline certificate, for a uniform $c>0$.

An adversary can at each round entry pick a failed type with maximal conditional false-certificate probability. The probability of survival through round $R$ is at most $\prod_{r\le R}(1-q(n_r))$. A positive lifetime survival bound implies $\sum_r q(n_r)<\infty$. If eventually $\rho n_r\le (1-\varepsilon)\log r$ for $\varepsilon>0$, these lower bounds dominate a constant times $r^{-1+\varepsilon/2}$ for large $r$ and cannot be summable. An indistinguishable restored–failed pair gives the claimed impossibility at zero rate by comparing first-round deadline probabilities.

### Attaining the deadline without scheduled exploration

At the start of each probe, choose a maximum-likelihood type $k$ among $\Theta_1$ from the completed transcripts of this round, with a deterministic tie break. Draw its next action from $\lambda^k$, an optimizer in the definition of $\rho_k$. For the certification test, keep cumulative likelihood ratios for all restored–failed pairs. At any probe completion, issue a certificate when some single restored type's likelihood exceeds each failed likelihood by a factor of at least $|\Theta_1|/\alpha_r$. Under any fixed failed type $i$, the complete-probe likelihood ratio for each restored candidate against $i$ is a nonnegative martingale starting at one. Ville's inequality and the union bound over candidates bound the conditional false-certificate probability by $\alpha_r$. This argument uses the complete-probe time index. The event of crossing by any physical horizon is a subset of the event of crossing at a completed probe. Summable $\alpha_r$ with sum at most $\alpha$ control failed certificates across arbitrary round histories. [Ville bound and time-uniform martingale concentration](https://doi.org/10.1214/20-AOS1991) · [Online familywise error](https://doi.org/10.1177/0962280220983381)

To analyze power, fix the true restored type $h$. For any restored candidate $k$, set $D_{hk}=\{a:P_h^a\ne P_k^a\}$ and $\delta_{hk}=\lambda^k(D_{hk})$. When $\delta_{hk}>0$, define $\gamma_{hk}$ as the maximum over $D_{hk}$ of the affinities $\sum_x\sqrt{P_h^a(x)P_k^a(x)}$. It lies strictly below one. Let $L_{hk}(s)$ be the log likelihood ratio after $s$ completed probes, and $Q_{hk}(s)$ the number of actions in $D_{hk}$ taken by then, under any selected candidate. Under $h$ the process

$$
W_s=\exp[-L_{hk}(s)/2]\,\gamma_{hk}^{-Q_{hk}(s)}
$$

is a nonnegative supermartingale. Its expected step factor conditional on the chosen action is at most one by the affinity formula. By Ville's inequality, the probability of any time with $Q_{hk}(s)\ge m$ and $L_{hk}(s)\le0$ is at most $\gamma_{hk}^m$. At every time the rule selects $k$, it must have $L_{hk}(s)\le0$. Preassign an independent infinite sequence of draws from $\lambda^k$ to selections of each candidate. If $k$ is selected more than $b$ times and at least $m$ of its first $b$ assigned actions belong to $D_{hk}$, the $(b+1)$st selection implies the preceding Ville event. Consequently

$$
\Pr_h\{\#\text{selections of }k>b\}
 \le \gamma_{hk}^{m}+\Pr\{\operatorname{Bin}(b,\delta_{hk})<m\}.
$$

Taking $m=\lfloor b\delta_{hk}/2\rfloor$ gives an exponential tail. A union bound covers the finite set of candidates with $\delta_{hk}>0$. This bound applies to the entire conceptual round, including if it continues after certification.

When $\delta_{hk}=0$, all actions prescribed by $\lambda^k$ share their joint outcome and time laws under $h$ and $k$. For each failed type $i$, the conditional mean of $\ell_{hi}(a_s,X_s)-\rho T_s$, taken before the action draw when $k$ is selected, is nonnegative. Indeed, it equals $\sum_a\lambda^k_a[d_{ki}(a)-\rho t_k(a)]\ge0$. For the other choices the same conditional mean is bounded below by a fixed negative constant. With probability at least $1-\eta$ the number of those choices is bounded by a model-dependent multiple of $1+\log(1/\eta)$. Center the increments $\ell_{hi}-\rho T_s$ by their conditional means before the action draws and apply bounded martingale concentration through $J$. If the last probe is incomplete, discard it and charge a bounded loss. Taking fixed error probabilities whose sum is at most $\beta$, uniformly over each entry and $h$,

$$
\Pr_h\!\left\{\min_{i\in\Theta_0}L_{hi}^{\rm completed}(n)
                 \ge \rho n-C_1\sqrt n-C_2\right\}\ge 1-\beta .
$$

Constants can be chosen for all types because the lists are finite. Use $\alpha_r$ proportional to $1/[r\log^2(r+1)]$, normalized to sum to $\alpha$. The threshold in log units is $\log r+O(\log\log r)$, giving the displayed deadlines. This construction requires continued revision. Its proof allows two types to remain indistinguishable under the actions actually chosen.

## 4. Prior theorems and the proposed contribution

**The fixed-horizon special case follows from earlier work.** Kartik, Nayyar and Mitra's asymmetric fixed-horizon active testing theorem identifies the maximin KL exponent for a known positive hypothesis and equal-duration observations. Their Theorem 1 uses a miss bound tending to zero subexponentially. Its achievable tests are eventually feasible at any fixed miss bound $\beta>0$. For the reverse direction at fixed $\beta<1$, use their Lemma 6 with $\epsilon_N=\beta$. Their dual-weighted log likelihood minus $ND^*$ has conditional drift at most zero and bounded increments. Centering the increments and taking the upper quantile at $O(\sqrt N)$ yields a probability in the lemma's logarithm bounded away from zero. Their fixed full-support mixture probability of false declaration and our maximum over failed types differ by factors bounded by constants, so the exponents coincide. Let $\omega_N$ denote that minimax per-round error at fixed power. A deadline certificate is a fixed-horizon declaration with early decisions retained and unused steps padded. In the repeated model a necessary condition is $\sum_r\omega_{n_r}<\infty$ by conditional survival, and an achievable schedule follows by assigning a summable sequence of risks. Thus even the leading repeated logarithmic deadline for this special case follows from their single-round work and risk accounting. [Kartik, Nayyar and Mitra, Theorem 1 and Lemma 6](https://arxiv.org/abs/1911.06912)

**The sensing policy belongs to the Chernoff family.** Nitinawarat, Atia and Veeravalli already choose sensing distributions from a current maximum-likelihood estimate. Their Section IV addresses hypothesis-specific expected stopping performance, and their modified policy adds scheduled exploration to accommodate modes that do not individually distinguish every pair. Nonuniform-cost and composite controlled testing also have established optimality results. The proposed increment here is the uniform physical-deadline guarantee with random durations under a lifetime error constraint, combined with the explicit exclusion bound for estimates whose chosen actions are informative about their error. Agreement on those actions suffices for a common deadline and can leave pointwise optimality unattained. The proof uses standard likelihood and concentration methods. Whether earlier results imply the entire combined claim is an open question for technical review. [Nitinawarat, Atia and Veeravalli, Section IV](https://arxiv.org/abs/1205.0858) · [Nonuniform cost](https://doi.org/10.1080/07474946.2014.961864) · [Composite controlled testing](https://doi.org/10.1080/07474946.2021.1912525)

Logarithmic delay bounds also occur in high-probability online change detection. The likelihood and survival argument here uses known round boundaries, strategic probe choice, and roundwise stable nuisance types. Controlled quickest-change detection uses different false-alarm criteria, such as mean time to false alarm. [Huang and Veeravalli, high-probability change detection](https://arxiv.org/abs/2408.05817) · [Veeravalli, Fellouris and Moustakides, controlled quickest change](https://doi.org/10.1109/JSAIT.2024.3362324)

## 5. Counterexamples

**Changing a condition within a round.** With two Bernoulli probes let the failed laws be $(1/4,3/4)$ and $(3/4,1/4)$, and the restored law $(3/4,3/4)$. Each probe by itself agrees with one failed law. For fixed failed configurations and probe durations 1 and 2, the common lower divergence is maximized by equal probe counts, yielding $\rho=(\log3)/9$ per tick. If failure can choose a new configuration after seeing each selected action, it can match the restored law on every probe, so their entire records have identical distributions. [Exact fixed-nuisance experiment and switching control](COUPLED_NUISANCE_CERTIFICATION.md)

**Permanent commitment after a finite prefix.** With probe times 1 and 2, one failed law $(1/4,1/4)$, and two restored laws $(3/4,1/4)$ and $(1/4,3/4)$, a controller that alternates four probes of each kind and then permanently follows the leading restored type can miss the 90% uniform power target indefinitely. In the incorrectly selected mode the true type's score stops moving, while the wrong type's score follows a negative-drift walk. Conditioning on the prefix and computing the probability of reaching threshold from each score gives worst-type infinite-deadline power of 88.71%. [Infinite-deadline calculation](COUPLED_NUISANCE_CERTIFICATION.md#精确核验与有限探索的失败)

**An individually better action can remain unseen.** Let the failed law be $(1/4,1/4)$, the restored laws $k=(3/4,1/4)$ and $h=(3/4,3/4)$, and probe times 2 and 1. A tie break favoring $k$ always chooses the first probe, since this probe cannot separate $h$ from $k$. This attains the common rate $(\log3)/4$, consistently with the theorem. Under $h$ the second probe would achieve $(\log3)/2$. The same realized probing behavior can suffice for the group's evidence target and attain only half of one type's own optimum. [Exact statement and recorded distributions](REVISABLE_CERTIFICATION.md#个别类型最快期限的反例)

**A hidden revocation changes the deadline order.** Even an announced opportunity can contain a hidden transition from restored to failed. Require power on paths that stay restored and count a certificate as false if the state has failed at issuance. For distinct known laws on a finite common support, put $b=\min_x P_F(x)/P_R(x)>0$. On the sustained restored path some tick has first-declaration probability at least $(1-\beta)/H$. A switch immediately before that tick changes only the last sample in this event, giving worst false risk at least $b(1-\beta)/H$. Episodewise adaptive choice and the product of conditional survival probabilities then require $\sum_r1/H_r<\infty$.

This order is attainable when each opportunity allows one irreversible revocation. Sample a private check time uniformly from $m,\ldots,H$, independently of the observation process, and require a nonnegative restored-versus-failed log likelihood on every suffix of length at least $m$. Under sustained recovery, the total miss risk is at most $\gamma^m/(1-\gamma)$ for affinity $\gamma=\sum_x\sqrt{P_F(x)P_R(x)}$. On a counterfactual trajectory with declarations suppressed, the adaptive revocation is independent of the private time. After revocation at most $m-1$ check times can lack a long enough failed suffix, and the remaining false probabilities are bounded by a geometric tail in the suffix length. This gives a uniform $O(1/H)$ bound for fixed $m$. The same order holds for finite active sensing with a positive likelihood floor in every mode and at least one separating mode. Revealing the check time allows a last-sample attack with constant error. A forced stable final interval or a perfectly discriminating last sample changes the guarantee. We check the construction with preregistered exact comparisons, an exhaustive short adaptive control, and a separate transfer to dynamics with revocation at probe boundaries. [Full proof and literature comparison](HIDDEN_REVOCATION.md) · [Transfer to external dynamics](EXTERNAL_HIDDEN_REVOCATION.md)

**Repeated interruptions give a crossover.** With up to $K$ failed runs, the minimax false probability at fixed sustained-recovery power is $\Theta(\min\{K/H,H^{-1/2}\})$. A private time in the second half of the opportunity provides one upper bound by summing failed suffix lengths separately in each run. A second check restricts the cumulative shortfall from the restored mean to order $\sqrt H$. Because each accepted failed tick has a distinct cumulative failure count, the maximum of a centered observation martingale bounds the expected number of accepted failed ticks by $O(\sqrt H)$. The lower bound proposes independent single-tick failures at rate proportional to $\min\{K/H,H^{-1/2}\}$. The resulting transcript is close to the all-restored law even for adaptive actions. Conditioning on a transcript identifies a positive failure posterior at the declaration tick. A conditional count bound shows that a constant fraction of this false risk uses only budgeted paths; the adversary can truncate further failures. The lifetime criterion becomes summability of those rates, with achievability up to a common horizon stretch. A periodic interruption check confirms that adding the full-history shortfall test can suppress a failure mode of suffix-only certification. This guarantee requires power on a completely restored opportunity. The new rate is awaiting independent novelty review and external repeated-switching experiments. [Proof, alternatives and preregistered checks](REPEATED_HIDDEN_REVOCATION.md)

**An unknown restored reference can impose a risk floor.** For one Bernoulli channel with restored-probability interval width $w$, known separated failed law, and $M$ independent verified restored samples, the order becomes $\min\{K/H,H^{-1/2}+\min(w,(M+1)^{-1/2})\}$. Power and risk include the randomness of the reference samples. The lower bound matches the runtime law exactly by mixing failures into the higher restored probability, leaving only the verified reference samples to separate the two programs. A two-mode construction avoids this additional term when both modes have the same unknown restored law but distinct failed laws. A privately assigned probe after the configuration is fixed gives a centered contrast under recovery and a drift under failure. With the assignment revealed before the state is selected, mode-specific contamination restores the observational ambiguity. These results have exact finite-model controls. The external simulators use a supplied sensing repertoire. [Proof, design assumptions and exact checks](CALIBRATED_HIDDEN_REVOCATION.md)

**Separation of a restored family determines the error order.** Let $\mathcal R$ be a compact family of restored Bernoulli probe vectors and $q$ a known failed vector outside it. Define $D(\lambda)=\inf_{p,r\in\mathcal R}\|(1-\lambda)p+\lambda q-r\|_{\infty}$. With unrestricted hidden switches and privately assigned probes, minimax false risk vanishes exactly when $D(\lambda)>0$ at every positive $\lambda$. If $D(\lambda)$ has order $\lambda^m$ near zero and no exact collision, the error order is $\min\{K/H,H^{-1/(2m)}\}$. The upper bound uses a martingale estimate of the action-resolved law and a private publication time. Nearby contaminated and pure laws give the adaptive testing lower bound. A convex family gives linear separation when $q$ is outside its affine span and exact contamination overlap when $q$ is inside the span. Explicit nonconvex curves give quarter-root and sixth-root rates. Allowing the restored vector to be selected anew on each step realizes the convex hull and may introduce a constant risk floor. The curved-family predictions have exact model checks. The physical simulations currently test the affine-invariance case. [Proof, rate examples and first-party comparison](RADIAL_REFERENCE_GEOMETRY.md)

## 6. Exact numerical check

For the permanent-commitment example, use single-round risk $1/240$, a common threshold of six in base-three log likelihood units, and the first clock time at which either restored candidate crosses it. Exact first-crossing probabilities use only completed probes. A separate forward calculation transports integer probability mass by physical arrival time and absorbs it at first crossing. This reproduces the previously recorded backward-recursion probabilities for all three types and four policies at four recorded horizons. It also checks the first deadline at the 90% uniform power target across every tick up to 128.

| Probe rule | Worst power at 32 | Worst power at 64 | First clock with 90% uniform power |
| --- | ---: | ---: | ---: |
| Alternate | 54.75% | 91.98% | 60 |
| Alternate four per mode and lock | 71.45% | 87.77% | Beyond 128 |
| Revise from the first probe | 73.77% | 97.94% | 45 |
| Alternate four per mode and then revise | 74.68% | 97.94% | 44 |

[Protocol](../experiments/revisable-certification.json) · [Exact record](../results/revisable-certification.json.gz) · [Forward calculation](../local_self_modeling/manuscript_audit.py)

We preregistered a separate model with observable stochastic duration. Both probes return independent fair bits. The only evidence is whether a probe completes early or late. The durations are 1 or 3 for the first mode and 2 or 4 for the second. Early completion has probability $1/4$ in a failed mode and $3/4$ in the mode matched to the restored type. The corresponding optimal rates are $(\log 3)/3$ and $(\log 3)/5$ per tick. Forward and backward calculations agree exactly for all four policies, three types and 160 horizons. Both revisable policies first attain 90% uniform power at tick 66. Alternation requires 104 ticks and locking remains below 90% through tick 160. Removing access to time makes the completion-indexed records identical under a shared bit-and-randomness coupling. Every policy using this restricted interface has first-round deadline power at most its lifetime false budget. The same example gives an expected score factor of $3/2$ at tick 1 under failure when pending probes are assigned factor one. The true physical-time likelihood includes the survival probability of an unfinished probe and has expectation one. [Registered protocol](../experiments/stochastic-duration-certification.json) · [Proof and model checks](STOCHASTIC_DURATION_CERTIFICATION.md)

## 7. Preregistered checks on two external dynamical models

We tested whether action choice that remains revisable improves finite-deadline certification and recovers from genuinely misleading initial evidence. The independently authored dynamics are Gymnasium CartPole and the nonlinear PC-Gym four-tank process. In each, a mode-dependent intervention reduces actuation in both probe modes when failed and restores it in one mode for each recovered type. Each probe independently starts from an initial offset. Delayed one-bit readouts use simulated endpoint velocity for CartPole or the highest upper-tank level for four tanks, calibrated thresholds and added Gaussian readout noise. The second mode incurs an extra unit of waiting. The finite readout laws were computed from the simulators. The reported 20,000 calibration and 32,000 validation rounds per type are Monte Carlo draws from those simulator-derived laws. Calibration and validation offsets and seeds were disjoint. The tank computations used DOP853 in calibration and independently implemented RK4 stepping in validation. [CartPole source](https://gymnasium.farama.org/environments/classic_control/cart_pole/) · [Pinned PC-Gym equations](https://github.com/MaximilianB2/pc-gym/blob/f78d195162ad6056ab1d047d3b6ac53d78b2f13b/src/pcgym/model_classes.py) · [Full protocol and results](EXTERNAL_REVISABLE_CERTIFICATION.md)

All strategies share the same initial four probes per mode, certified score, risk allowance and seeded draws. They then alternate, permanently follow the initial estimate, or revise after each observation. Before validation, we locked the first clock tick when the worst recovered type's marginal Wilson lower bound on calibration power exceeded the 92% threshold. Validation tested 90% power by this frozen deadline, prediction accuracy, improvement over alternation, recovery after natural misclassification by the initial prefix, and containment of every failed offset's success probability in the calibration envelope. The frozen-time Wilson lower bounds are marginal for each type. The first 90% deadlines in the curves serve as descriptive comparisons. [Registration](https://github.com/zhixuanlyu-beep/Local-Self-Modeling/commit/54872e4) · [Calibration lock](https://github.com/zhixuanlyu-beep/Local-Self-Modeling/commit/3a804d6)

| Dynamics | Frozen deadline | Worst lower bound at frozen deadline | Revise 90% | Lock 90% | Alternate 90% |
| --- | ---: | ---: | ---: | ---: | ---: |
| CartPole | 58 | 92.40% | 55 | 58 | 75 |
| Four tanks | 66 | 91.66% | 63 | 66 | 84 |

Both plants passed all five registered gates. Across the two restored types, each model yielded 3,492 naturally misleading prefixes. By tick 160 the revisable policy certified 3,491 of these in each model. Locking certified two in CartPole and one in four tanks. The registered comparisons were computed separately within each true restored type. The forward-checking script recomputes the recorded Wilson summaries and all five gates from the counts and offset-level probabilities. The primary numerical replay regenerates the physical trajectories used to calculate those probabilities. [Calibration counts](../results/external-revisable-certification-calibration.json) · [Validation counts](../results/external-revisable-certification.json)

### Completion time generated by the dynamics

A separate registration used no informative payload. The probe ended on the first noisy checkpoint where signed cart velocity progress or upper-tank height increase reached a calibrated threshold, with a fixed cap. Completion time was the observed variable. The first CartPole design triggered the simulator's termination condition during calibration at step nine and was excluded by its prespecified domain rule. Its failure remains archived. A six-step follow-up with separate offsets and seeds was registered and calibrated before computing its holdout. Tank dynamics were integrated by DOP853 for calibration and RK4 for holdout. [Registration sequence and methods](EXTERNAL_EVENT_TIME_CERTIFICATION.md)

| Dynamics | Frozen limit | Lower power bound at frozen limit | Revise 90% | Lock 90% | Alternate 90% |
| --- | ---: | ---: | ---: | ---: | ---: |
| CartPole follow-up | 50 | 92.73% | 48 | 48 | 68 |
| Four tanks | 43 | 92.10% | 42 | 42 | 59 |

Both retained designs passed six registered gates. The calibration predictions for the first 90% deadline matched the holdout exactly. Revision and locking tied at the 90% cutoff. Among naturally misleading prefixes, revision certified all 475 CartPole and all 153 tank rounds by tick 440, compared with 20 and 18 under locking. These are totals across two restored-type strata, each subject to its own registered minimum count and bound on recovery gain. Independent recalculation from archived trajectories and counts reproduced the completion distributions and gates. The full simulator replay verifies the upstream-derived progress values. [Four-tank archive](../results/external-event-time-certification.json) · [CartPole follow-up archive](../results/external-event-time-cartpole-followup.json) · [Verification commands](EXTERNAL_EVENT_TIME_CERTIFICATION.md#复现)

### Hidden revocation at probe boundaries

A separate registration imposed a persistent gain reduction at an unannounced probe boundary. We retained the earlier frozen sensors, used separate reset offsets and evaluated both fixed probe modes in each plant. A binary score records completion by the second scheduled reading. Calibration provided upper and lower conditional early-completion bounds and chose the minimum suffix length from a geometric power bound. The calibration and held-out observation laws induce finite risk calculations for all fixed revocation times. All four modes passed eight registered forecast and control gates. At 256 completed probes, worst fixed-time risk ranged from 2.04% to 3.73% for the private suffix rule. The accumulated-history control miscertified in 50.02% to 52.24% of episodes when failure occurred halfway through. Announcing the private check time gave at least 99.48% error when failure occurred in the check probe. Sustained recovery power exceeded 99.85% throughout the registered horizons. These predictions use model-derived probabilities. Revocation during a probe, and adaptive revocation on hardware, remain outside this transfer. [Calibration lock](https://github.com/zhixuanlyu-beep/Local-Self-Modeling/commit/9eacb1f) · [Held-out report and mode-level results](EXTERNAL_HIDDEN_REVOCATION.md)

### Active reference without trusted runtime labels

The two-mode contrast used reflected CartPole trajectories and two simulated command routes to the same four-tank pump. At either restored gain, each plant's two modes shared its early-completion law. The contrast rule uses only the mode, the completion bit and a fixed zero-centered threshold. It receives no restored labels or restored probability estimates. The comparators were inherited from earlier calibration. Both plants passed eight registered holdout gates under disjoint offsets. At 16,384 probes the minimum sustained-recovery power was 99.58% across plants and gains. When state was fixed before the mode draw, the registered independent-failure mixture gave false risks below archived precision. When failure could use the current mode, calibration-frozen proposals produced false risks of 55.80% and 36.68%. An exact-law control restored observational equivalence to the lower-gain recovered program. These are simulator-derived forecasts for declared schedules. The hypothesis that independent physical routes share this invariant remains open. [Registration](https://github.com/zhixuanlyu-beep/Local-Self-Modeling/commit/16620b6) · [Held-out timing and causal contrast](EXTERNAL_PRIVATE_REFERENCE.md)

## 8. Relation to the origin of usable self-knowledge

A law of motion can make facts about a system observable through action. In this model, stable differences between restored and failed action consequences yield a positive information rate. A controller turns those differences into knowledge by retaining evidence, letting that evidence change future choices, and requiring any certificate to survive comparison with failed alternatives. Merely having stable laws does not imply that an arbitrary controller will come to know them. When all accessible probes, including their observed timing, agree under a restored and a failed law, even the best causal controller cannot certify recovery at the required reliability. Permanent commitment can defeat learning despite the presence of usable evidence.

The law guarantees a rate for a specified task and access to inputs and observations. The mathematical result applies independently of the implementation. A bijective relabeling that preserves observation timing preserves the likelihood ratios and the theorem. Losing access to a discriminating measurement can change the guarantee. This supplies a mechanism for maintaining usable knowledge about a hidden operating condition. The repertoire, stable round boundaries, sensing interface and certificate semantics are supplied by the model. Their origin, emergence of novel hypotheses, and application to conscious experience lie outside these results. The preregistered simulations test interventions and revision at both fixed and stochastic probe durations. Their stochastic durations depend on simulated dynamics, hidden resets and a designed comparator. An empirical asymptotic constant and hardware generalization remain to be established. Earlier hardware benchmark failures and exclusions remain part of the evidence record. [Broader experimental scope and hardware limits](RESEARCH_PROGRAM.md)

## 9. Reproduction and review

From the repository root, run

~~~bash
python -m local_self_modeling.manuscript_audit
python -m local_self_modeling.revisable_certification_study verify
~~~

The first command uses the standard library and an independent algorithm for the discrete clock calculation. It recomputes simulator summary statistics from archived counts and probabilities. The full simulator replay requires the pinned dependencies and numerical source listed in the experiment report. Repository history preserves both the original registration and the frozen calibration. This package enables external verification, with independent authorship, equivalent-theorem review and hardware validation still open. In particular, a prior theorem implying the group-wide, deadline-independent construction under the same assumptions would change the novelty assessment. [Simulator reconstruction](EXTERNAL_REVISABLE_CERTIFICATION.md#复现) · [Research acceptance criteria](RESEARCH_PROGRAM.md#研究完成条件)
