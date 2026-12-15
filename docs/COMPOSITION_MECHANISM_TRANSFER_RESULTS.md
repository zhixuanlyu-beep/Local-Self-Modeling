# Exact limit: complete short calibration does not guarantee control

The [fixed-capacity protocol](COMPOSITION_MECHANISM_CAPACITY_PROTOCOL.md) and
[larger-capacity holdout](COMPOSITION_MECHANISM_SIZE_HOLDOUT_PROTOCOL.md) were
committed before their respective runs. The work targets a narrow version of
the original self-modeling question: when do records from a system's own
actions justify choosing new actions? It neither requires nor identifies a
particular internal representation.

## The calibration is sufficient, conditional on a state bound

For 512 labeled two-state binary-input/binary-output laws, all traces to depths
1/2/3/4 induce 4/40/148/148 behavioral classes. An independent product-state
check over all 130,816 law pairs agrees with the depth-three partition. At depth
two, 168 class/menu pairs (two distinct three-command words, terminal goal 1)
still have compatible mechanisms with opposite uniquely successful choices.
Those conflicts disappear at depth three **within the class**.

For exact behavior identification with a trusted reset between trials and
complete output traces for probes of length at most three, the optimal
nonadaptive batch needs 8 resets and 24 total commands. Optimal adaptive
worst-case costs are 4 resets and 11 commands (separate optimizations). These
are calibration budgets for this finite class, not generic learning bounds.
A second algorithm rejects adaptive solutions at one lower than either
reported budget.

## The same calibration is insufficient after changing the state bound

Enumerating 46,656 three-state tables gives 11,500 observationally distinct
behaviors, counted once each. Of these, 148 match the frozen model class,
8,988 are rejected by the original calibration, and 2,364 pass calibration but
disagree on at least one four-command prediction. In 714 of the latter, at
least one two-option menu requires the opposite choice; there are 3,480 such
behavior/menu pairs. These counts are not estimates of prevalence in nature.

**Smallest separating length in the saved witness: four commands.** Both worlds
agree on full traces for all 14 shorter words. For terminal goal 1, the two-state
world must choose BBBB rather than BBAB. The withheld three-state world must
choose BBAB rather than BBBB. Even the strongest direct policy receiving only
the identical calibration and menu has worst-case success at most 1/2 if
randomized; no deterministic policy guarantees success. The lower bound
does not depend on which of these worlds is common. It says that ruling out
hidden memory is an assumption requiring evidence rather than an inference from
short-trace fit.

This is a synthetic structural holdout (models with a larger state bound),
not an independent blind physical test. The assumed trusted repeatable reset,
complete noiseless trace, fixed mechanism and finite state ceiling all matter.
The next useful comparison is whether controls that do **not** expose reset
or all emissions can still separate a particular pair under matched budgets.
A full behavioral quotient is unnecessary if all admissible worlds agree on
the particular choice.

Reproduce using:
```sh
python -m local_self_modeling.composition_mechanism_capacity --verify
python -m local_self_modeling.composition_mechanism_size_holdout --verify
```
