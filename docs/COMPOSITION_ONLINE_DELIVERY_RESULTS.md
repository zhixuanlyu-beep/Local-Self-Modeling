# The probe/commit boundary changes the negative result

Allow an observed 1 to deliver the goal whenever the last four commands
are either menu word, even if the sequence began as a diagnostic probe.
No reset, hidden-state access, law labels or new physical actions are added.

The exact search finds a successful adaptive policy in all 3,480 cases.
Worst-case commands: 5 in 2,516 instances; 6 in 702; 7 in 216; and 8 in 46.
All 44 previously impossible cases are rescued: 22 need 7 commands, 22 need
8, with an independent bounded command-tree check at the reported budgets
and one less. In the witness, BAAB diagnoses the mechanism and already
delivers the goal if the observed bit is 1. Otherwise the history and an
additional ABB end in BABB, delivering in the other world.

The original 44 counterexamples remain valid if probing is only allowed to
gather data and a subsequent separately authorized commitment is mandatory.
They are not counterexamples when a successful probe can itself count as
delivery. This distinction should be fixed before evaluating a physical
system, not chosen from successful runs. Unrestricted A/B probing and an
exact observable success flag remain prerequisites; unsafe probes and
ambiguous or noisy delivery were not studied.

```sh
python -m local_self_modeling.composition_online_delivery --verify
```
