# Frozen archived physical evidence: separate measured quantities versus copies

Source: Helwig, Pignanelli and Schütze's
[UCI Hydraulic Systems](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems)
test rig. Inputs are the published PS1 pressure, FS1 flow, EPS1 motor power,
and profile files. A row is a 60-second load cycle; join by published row index,
not by inferring a new synchronization scheme. This tests **diagnosis**, not
online control, reset, autonomous self-model formation or a natural sensor
failure. Distinct quantities do not prove independent failure paths.

Binary target uses only normal valve (100%) and most severe valve state
(73%), including only rows marked stable (profile flag zero). Leave out a
whole non-valve context (cooler condition, pump leakage, accumulator pressure)
per fold. Score only contexts with both endpoint labels and where training
also has both. No tuning on the excluded rows or intermediate valve states.
Fit per-channel nearest class mean of the cycle average. Select the best
training-balanced-accuracy single channel per fold, ties in fixed PS1/FS1/EPS1
order; use it three times as the equivalent-copy baseline. Use three
individual channel predictions for the distinct-measurement policy. Compare
clean majority, unanimous-only (otherwise abstain), and a controlled one-bit
flip of each of the three reports (sampled separately). This is synthetic
corruption of scored reports imposed on genuine archived physical traces.

Report pooled confusion and class-balanced accuracy, counts for each context,
and incorrect decisions even with clean unanimous agreement. Preserve sparse
contexts and false results; no claim of iid cycles, scoring on unseen rigs or
fault-proof sensor hardware. Record archive digest; do not redistribute the
bulk measurements. Source rows and training splits are reconstructible.
