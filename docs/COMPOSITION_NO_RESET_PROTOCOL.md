# Frozen protocol: calibration does not buy a free repeatable reset

Use the same two-state/three-state pairs and four-command menus from
[structural transfer](COMPOSITION_MECHANISM_TRANSFER_RESULTS.md). Include
all pairs and menus where the two-state prediction and the opposite
unique control are both demonstrated. The initial *belief* for each
instance contains the two possible laws and their calibrated start
states; grant the planner both candidate transition tables as an
optimistic upper bound, without revealing which law is current. There is
no local-state read.

Remove reset **after** that start. A probe is one A or B command that
emits a bit and updates the live state. A commitment executes one complete
menu word, without branching, from the live state. Only the final emission
of that commitment counts. No probe is itself a commitment. Compare:

1. Full observation: observe each probe bit. Solve the least fixed point
   of winning finite-depth strategies (must succeed on both laws).
2. Masked observation: the same probes but no emissions before commitment,
   so only open-loop preconditioning is possible.
3. Pure diagnosis: observe each probe bit and distinguish the two laws,
   without requiring control afterwards. Keep it separate from (1).

Classify cases into finite minimum depths and impossible, and report
whether diagnosis can succeed but control cannot, or vice versa. For a
pair, a post-history belief is either a joint pair of current states or
a singleton; there are at most 11 nonempty belief states. A separate
forward enumeration of reachable beliefs and increasing-budget policy
trees checks the fixed-point solution and smallest witnesses. Finite
bounds require the known reset start, deterministic stationary transition
law, two candidate laws, exact observations when enabled, unrestricted
legal A/B probe count, and success on final emission only. No reachability
claim carries over to arbitrary hardware, or to a learner uncertain among
more than two candidate laws.
