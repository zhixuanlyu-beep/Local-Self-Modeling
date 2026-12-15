"""Exact certificate and recovery tests for trusted, already-bound binary reports."""

from dataclasses import dataclass
from itertools import combinations, product


def subsets(values):
    values = tuple(values)
    return (frozenset(p) for k in range(len(values) + 1) for p in combinations(values, k))


@dataclass(frozen=True)
class FaultDomainModel:
    """Healthy tapes by outcome; one allowed set may corrupt any of its positions."""

    failure: tuple[tuple[int, ...], ...]
    success: tuple[tuple[int, ...], ...]
    faults: tuple[frozenset[int], ...]

    def __post_init__(self):
        if not self.failure or not self.success or not self.failure[0]:
            raise ValueError("both outcomes need nonempty, fixed-width healthy tapes")
        if any(len(t) != self.width or any(b not in (0, 1) for b in t)
               for t in self.failure + self.success):
            raise ValueError("invalid healthy tape")
        if frozenset() not in self.faults or any(
                not f <= frozenset(range(self.width)) for f in self.faults):
            raise ValueError("fault family must include no fault and only tape positions")

    @property
    def width(self):
        return len(self.failure[0])

    def minimum_margin(self, *, recover):
        """Min surviving healthy disagreements before additional coordinate losses."""
        fault_pairs = product(self.faults if recover else (frozenset(),), self.faults)
        disagreement = [
            frozenset(i for i, (a, b) in enumerate(zip(s, f)) if a != b)
            for s, f in product(self.success, self.failure)
        ]
        return min(len(d - (a | b)) for a, b in fault_pairs for d in disagreement)

    def capabilities(self, visible):
        """Return (accept every clean success soundly, recover every admissible tape)."""
        visible = frozenset(visible)
        if not visible <= frozenset(range(self.width)):
            raise ValueError("invalid visibility")
        supports = [
            frozenset(i for i in visible if s[i] != f[i])
            for s, f in product(self.success, self.failure)
        ]
        certifies = all(d - f for d, f in product(supports, self.faults))
        recovers = all(d - (a | b) for d, a, b in product(supports, self.faults, self.faults))
        return certifies, recovers

    def compatible_outcomes(self, tape):
        if len(tape) != self.width or any(b not in (0, 1, None) for b in tape):
            raise ValueError("invalid observed tape")
        return frozenset(
            outcome for outcome, clean in enumerate((self.failure, self.success))
            if any(all(bit is None or bit == base[i] or i in f for i, bit in enumerate(tape))
                   for base, f in product(clean, self.faults))
        )

    def decide(self, tape):
        """Return 'success', 'failure', or 'abstain' (ambiguous or out of model)."""
        outcomes = self.compatible_outcomes(tape)
        if outcomes == {1}:
            return "success"
        if outcomes == {0}:
            return "failure"
        return "abstain"


def enumerate_small():
    """Independent tape-enumeration oracle; check every family on 1–3 readouts."""
    checked = distinct = 0
    for n in range(1, 4):
        all_positions = tuple(range(n))
        all_faults = tuple(subsets(all_positions))
        empty, nonempty = all_faults[0], all_faults[1:]
        failure, success = (0,) * n, (1,) * n
        for included in subsets(nonempty):
            faults = (empty, *sorted(included, key=lambda f: tuple(sorted(f))))
            model = FaultDomainModel((failure,), (success,), faults)
            def reachable(base, positions):
                return {tuple(bits) for bits in product((0, 1), repeat=len(positions))
                        if any(all(bit == base[i] or i in f for i, bit in zip(positions, bits))
                               for f in faults)}
            for v in all_faults:
                positions = sorted(v)
                zero, one = reachable(failure, positions), reachable(success, positions)
                expected = ((1,) * len(v) not in zero, not (zero & one))
                if model.capabilities(v) != expected:
                    raise AssertionError((n, faults, v, expected))
                for bits in zero | one:
                    observation = [None] * n
                    for i, b in zip(positions, bits):
                        observation[i] = b
                    expected_bits = ({0} if bits in zero else set()) | ({1} if bits in one else set())
                    if model.compatible_outcomes(observation) != expected_bits:
                        raise AssertionError((n, faults, observation, expected_bits))
                checked += 1
                distinct += expected[0] and not expected[1]
            for loss in range(n + 1):
                admissible = [v for v in all_faults if len(v) >= n - loss]
                for index in range(2):
                    if all(model.capabilities(v)[index] for v in admissible) != (
                            model.minimum_margin(recover=bool(index)) > loss):
                        raise AssertionError((n, faults, loss, index))
    # All nonempty healthy support sets for each outcome, including overlap.
    proxies_checked = 0
    positions = (0, 1)
    views = tuple(subsets(positions))
    support_sets = [tuple(sorted(h)) for h in subsets(product((0, 1), repeat=2)) if h]
    for zero, one in product(support_sets, repeat=2):
        for included in subsets(views[1:]):
            faults = (frozenset(), *included)
            model = FaultDomainModel(zero, one, faults)
            for visible in views:
                v = sorted(visible)
                def expand(support, family):
                    # Materialize every fault value on full tapes, then erase.
                    outputs = set()
                    for healthy, affected in product(support, family):
                        for assignments in product((0, 1), repeat=len(affected)):
                            tape = list(healthy)
                            for i, b in zip(sorted(affected), assignments):
                                tape[i] = b
                            outputs.add(tuple(tape[i] for i in v))
                    return outputs
                failures = expand(zero, faults)
                noisy_successes = expand(one, faults)
                clean_successes = {tuple(t[i] for i in v) for t in one}
                expected = (not bool(clean_successes & failures), not bool(noisy_successes & failures))
                if model.capabilities(v) != expected:
                    raise AssertionError((zero, one, faults, v, expected))
                proxies_checked += 1
    return {"visibility_family_checks": checked, "certifies_without_recovering": distinct,
            "heterogeneous_support_checks": proxies_checked}


if __name__ == "__main__":
    import json
    print(json.dumps(enumerate_small(), indent=2, sort_keys=True))
