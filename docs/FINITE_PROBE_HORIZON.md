# Finite probe horizon for indistinguishable feedback logs

Frozen question: for the two plants in [the feedback alias](FEEDBACK_POLICY_ALIAS.md), start at observed state zero, allow only commands ±1/2, and observe each state exactly after independently unconstrained (possibly adversarial) process disturbances of magnitude at most e. No reset after the first observation and no prior on the plant. Determine whether each finite budget suffices for uniform identification, allowing adaptive probes. Compare fixed positive commands against all open-loop words with exact reachable intervals, and supply an adaptive lower-bound proof rather than inferring it from open-loop enumeration. Preserve threshold equality and report this as a synthetic support certificate, not hardware verification.

## Result

With at most H ≥ 1 commands, uniform identification is possible exactly when

`e < (4 − 3r)/(8(2 − r)), where r = (7/8)^(H−1)`.

At equality there is a shared observation tape. The boundary rises from 1/8
(one command) to 109/632 (three commands), and approaches 1/4 from below.
For this model class, adapting the commands to observations does not beat
the fixed all-positive sequence in worst-case command budget.

### Upper bound: execute the same positive command

As long as the observations have not excluded either plant, every common
next state is at least `(7/8)y + 3/8 − e`, the lower endpoint from plant B.
For e ≤ 1/4 this makes the state nonnegative and at step n at least
`z_n = (3−8e)(1−(7/8)^n)`. At the next probe the two disturbance bands
cannot intersect if `y > 8e−1`. Thus `z_(H−1) > 8e−1` suffices, and
rearranging gives the stated threshold.

### Lower bound: construct a shared tape online

For any command selected after a shared history, the centers differ by
`|y+2u|/4`. If `|y| ≤ z_n ≤ 8e−1`, the closed bands overlap for either
command. Choose the point of that intersection closest to zero. Each
center has magnitude at most `(7/8)|y|+3/8`, so the selected absolute
value is at most `max(0, (7/8)|y|+3/8−e) ≤ z_(n+1)`. If
`z_(H−1) ≤ 8e−1`, this constructs a shared tape for all H adaptive
commands at e ≤ 1/4, including equality. The same tape remains feasible at
larger disturbance radii by nesting. At e = 1/4 the argument applies to
every horizon. This also rules out a pathwise guarantee from randomizing
the decisions; it is not a bound on Bayesian error under a noise law.

### Replay and limits

The [exact interval audit](../scripts/finite_probe_horizon.py) propagates
all common-state supports for 2,040 word/radius pairs (all open-loop
words for H = 1 through 8, at, just below, just above the bound, and
at 1/4). At all eight tested horizons, all-positive and all-negative
are the only winners just below the bound. No word wins at equality.
Replay with `python scripts/finite_probe_horizon.py` and compare to
[the result](../results/finite-probe-horizon.json). The enumeration
checks the open-loop threshold; the adaptive claim follows from the
constructive shared tape, not the enumeration.

The model assumes known candidates, exact observation, and no limit on
the disturbance sequence beyond its per-step magnitude. The radius is
not a measured sensor tolerance. A recorded trajectory under a fixed
policy, or a high predictive score on that trajectory, does not provide
this certificate for a physical system.
