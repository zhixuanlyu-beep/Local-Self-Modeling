# Confirming the same event: two reports are not always enough

With at most one wrong bit in the entire run, two simultaneous reports
reduce worst-case commands on the soluble cases (maximum 11 instead of 14).
They cannot rescue any of the 44 one-shot cases: observed 01 can represent
true 0 with the second report wrong, or true 1 with the first report wrong.
No future read recreates a spent chance.

Three reports restore the entire noiseless per-instance cost curve (5–8
commands, respectively 15–24 report bits), without imposing reset or adding
control commands. A majority proof gives the upper bound: at least two
match the bit actually emitted at the event. An adversary can choose never to
corrupt an output, under which the three identical reports carry no more
information than the single noiseless bit; this gives the matching lower
bound. The paired finite-state solver agrees for all 3,480 cases.
These are explicit, independent **fault opportunities at one event**, not a
claim that three channels fed by the same upstream faulty value create
independent evidence. Common-cause errors remain outside the guarantee.

```sh
python -m local_self_modeling.composition_redundant_feedback --verify
```
