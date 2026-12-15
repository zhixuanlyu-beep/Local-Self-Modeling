# Native transfer of the paired no-reset controls

Pin the same reducer used by the earlier native composition campaign. Freeze
the three paired witnesses from composition-no-reset.json, one for each
diagnosis/control classification. Encode transition and emission separately
as IC ordinal lookup tables; a common width of four pads unused state rows,
which may not be reached. Replicate the state wire inside the net, with one
copy feeding the emission lookup and the other feeding the next-state lookup.
Expose an ordinal output per probe/command and a separate final state for audit
only; the planner never sees that state. Require an exact terminal graph.

For each witness and both candidate laws, exhaust all starting states and all
command words of lengths one through four using first- and last-pair scheduler
choices. Compare complete output traces and final states with an independent
plain table evaluator. This covers every individual reachable belief edge and
the results of either menu choice from any possible state, so it is sufficient
to substitute native traces for the transition/commit oracle in the existing
belief-game verification. It does not run a learning algorithm inside an IC
net and does not test physical hardware or every native reduction schedule.
