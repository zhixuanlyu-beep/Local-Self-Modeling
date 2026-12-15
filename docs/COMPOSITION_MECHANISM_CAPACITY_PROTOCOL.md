# Frozen protocol: when can local records distinguish unseen mechanism laws?

**Question.** Prior composition experiments fixed the hidden action laws before
training. How far do low-depth records generalize when the whole transition and
emission tables, rather than their parameters in a fixed rule, are unknown?

Use a development benchmark of deterministic two-state transducers. The lab
exposes two commands, A and B. Each trial has an exact reset to the same hidden
initial state; a command emits the old state/command table entry and then
updates the state. Enumerate all 512 labeled worlds (four transition bits, four
emission bits, one initial-state bit). The learner gets no state reads. A
calibration word gives its entire output trace, not just its final bit. The
choice of probe acts on the system; distinct trials reset. Reset cost, noise,
nonstationarity, and additional hidden states are out of scope.

1. Build observation partitions after revealing all words up to depths 1, 2, 3,
   and verify depth 4 adds no partition refinement if observed. Independently
   check functional equivalence of each pair by reachability in their product
   state graph. Distinct worlds with identical behaviors are not distinguished.
2. For each equal-length menu of two command words of length 2 through 4,
   give the learner only the calibration class, the menu, and a goal ("last
   emission = 1"). Count class/menu conflicts: some compatible world requires
   the first word uniquely and another requires the second uniquely. Record a
   concrete conflicting pair and its common calibration observations. Also
   count what remains after depth two. An unreachable goal is not a conflict.
3. Find the exact worst-case cost to identify externally observable behavior,
   not internal states, when probe words have length 1 through 3. Compute the
   best fixed subset and an optimal adaptive decision tree, first by number
   of reset trials, then separately by total command count. Confirm adaptive
   positive and negative budget bounds by a separate Boolean feasibility check.
4. Record deterministic replay and regression tests. These are exhaustive
   synthetic unknown-law controls, not independent blind evidence, a natural
   mechanism, causal interpretation of internal states, or spontaneous
   formation of a self-model. A physical follow-on must freeze its admissible
   control interface and score sealed mechanisms before examining their traces.
