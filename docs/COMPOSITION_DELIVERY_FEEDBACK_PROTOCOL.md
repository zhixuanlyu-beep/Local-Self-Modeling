# Frozen feedback ablation: can the delivery indicator be wrong?

Reuse the 3,480 paired online-delivery instances. The same action changes state
and emits a true output bit; an adversary can flip at most one of the observed
bits over the full run, with no reset. This includes the apparent success bit.
An admissible policy may stop only when every law and fault history compatible
with its observations guarantees that the last four commands form an offered
word and the *true* final bit is 1. Merely receiving a 1 is not enough. Probe
and delivery commands are still allowed to coincide. Test fault budgets zero
and one, precompute all reachable states (compatible law, physical state,
remaining bit errors, suffix), and solve finite worst-case cost by least
fixed point. Retain tie-free success and recheck the zero-fault scores. This
is an adversarial finite-error budget, not independent noise on each command
and not an assumption of a permanently malicious observation channel.
