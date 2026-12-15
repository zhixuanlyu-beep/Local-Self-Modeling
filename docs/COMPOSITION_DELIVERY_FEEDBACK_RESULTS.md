# One wrong report can eliminate guaranteed delivery

When successful probes can count as delivery and reports are correct, every
paired no-reset instance is solvable. With at most one adversarial flip of a
reported bit, 3,436 of 3,480 remain solvable. Finite worst-case command counts
range from 5 to 14; 44 pairs have no guaranteed policy, exactly the same instances as under the separate-commit boundary. The zero-error variant
of the expanded belief graph agrees with the earlier online solver on every
case. The 14-command witness is replay-tested under each possible error
position, including no error and flips of the apparent success bit.

**Why one error can be enough.** In the saved BAAB/BABB pair, the three-state
world can deliver only through BAAB started from state 0. Its first B leaves
state 0 forever. Any strategy that could win there therefore has to run BAAB
at that first B. The two worlds agree on the preceding reports and then disagree
at BAAB's last bit. An adversary can make either observed bit consistent with
both worlds using at most one error. The lower-capacity world did not deliver;
the higher-capacity one has already exhausted its only delivery opportunity.
No safe later stopping decision exists. This is a conditional impossibility,
not a prevalence estimate or a claim that all imperfect sensors break control.

This result changes the proposed physical acceptance rule: if an outcome can
only be reached once, a single untrusted success report is not a certificate.
One alternative is an independent observation of the same event; another is a
testable, repeatable recovery path. Neither is assumed in this experiment.

```sh
python -m local_self_modeling.composition_delivery_feedback --verify
```
