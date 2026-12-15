# Diagnosing the mechanism can destroy a feasible control

Start with the two-law ambiguity from the prior transfer study, just after
calibration. Give the decision-maker both possible laws, but no identifier.
Let it perform A/B probes before committing to one of the two offered
four-command choices. The probe changes the state, and there is no reset.
All 3,480 distinct behavior/menu pairs had a unique successful commitment
for each law at the initial state, with opposite choices.

- With every probe output visible, 3,436 pairs admit guaranteed control and
  44 do not. These are exact reachability results, with no horizon cutoff:
  the reachable belief graph has at most 11 nodes; a second bounded-policy
  computation independently agrees.
- **All 3,480 can diagnose the current law in four probes.** This includes
  the 44 impossible-control pairs. Observing outputs rescues 340 pairs that
  are impossible with the same actions but masked outputs. A common plan
  works without reading outcomes in 3,096 pairs.
- Some control tasks need fewer probes than mechanism identification. In the
  saved positive example, BBA followed by BBBB succeeds in both worlds, with
  no probe outputs needed; diagnosis requires four. In 16 cases probing for
  guaranteed control takes six actions although diagnosis takes four.

**Why the hard counterexample fails.** The menu is BABB vs BAAB. In the
two-state world BABB works everywhere. In the three-state world, only BAAB
works initially (state 0), and neither works in states 1 or 2. Probing A at
the initial states leaves both worlds unchanged and returns 0. The first B
takes the three-state world permanently into the closed set {1, 2}. At that
point no admissible sequence of probes can make either menu choice feasible.
The diagnostic sequence BAAB does distinguish the two laws after four steps,
but does not act as a *separate* committed execution. The experiment scores
only a subsequent commitment, not the diagnostic actions themselves. With a
trusted reset after diagnosis the planner could return to the initial state and
choose the known correct menu word. Removing reset changes the task.

Counts describe exhaustively enumerated synthetic ambiguity pairs, not a
frequency estimate for physical systems. A planner granted both possible laws
is stronger than a learner with additional model uncertainty. For this reason
its negative result still applies to a learner with that extra uncertainty;
its positive result does not necessarily generalize.

```sh
python -m local_self_modeling.composition_no_reset --verify
```
