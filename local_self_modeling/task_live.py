"""Form a model of the current body along a single uninterrupted trajectory."""

from dataclasses import dataclass

from .evidence import EvidenceError
from .task_discovery import ReceiptModel, labeled_tables
from .task_transfer import refine_receipt_classes, shortest_receipt_difference


@dataclass(frozen=True)
class BehaviorFamily:
    commands: tuple[str, ...]
    transitions: tuple[tuple[tuple[int, int], ...], ...]
    starts: frozenset[int]

    def branches(self, current, command):
        index = self.commands.index(command)
        branches = {}
        for state in current:
            signal, after = self.transitions[state][index]
            branches.setdefault(signal, set()).add(after)
        return {signal: frozenset(states) for signal, states in branches.items()}

    def separating_word(self, current):
        left, right = sorted(current)[:2]
        word = shortest_receipt_difference(self.commands, self.transitions, left, self.transitions, right)
        if word is None:
            raise EvidenceError("distinct compiled classes have the same future receipts")
        return word

    def model_at(self, state):
        states, labels, rows = [state], {state: 0}, []
        for current in states:
            row = []
            for signal, after in self.transitions[current]:
                if after not in labels:
                    labels[after] = len(states)
                    states.append(after)
                row.append((signal, labels[after]))
            rows.append(tuple(row))
        return ReceiptModel(self.commands, tuple(rows))


def compile_family(commands, candidate_tables):
    """Merge only states having the same receipts on every possible future word."""
    rows, starts = [], []
    for table in candidate_tables:
        offset = len(rows)
        starts.append(offset)
        rows.extend(tuple((signal, offset + after) for signal, after in row) for row in table)
    if not starts:
        raise ValueError("a live model needs at least one candidate body")

    classes = dict.fromkeys(range(len(rows)), 0)
    while True:
        refined = refine_receipt_classes(enumerate(rows), classes)
        if refined == classes:
            break
        classes = refined
    quotient = [()] * len(set(classes.values()))
    for state, row in enumerate(rows):
        quotient[classes[state]] = tuple((signal, classes[after]) for signal, after in row)
    return BehaviorFamily(commands, tuple(quotient), frozenset(classes[state] for state in starts))


def bounded_family(commands, alphabet, state_bound):
    """Generate the hypothesis family from interface constraints alone."""
    commands, alphabet = tuple(commands), tuple(alphabet)
    if not commands or any(type(command) is not str for command in commands) or len(set(commands)) != len(commands):
        raise ValueError("commands must be a nonempty menu of distinct strings")
    if not alphabet or any(type(signal) is not int for signal in alphabet) or len(set(alphabet)) != len(alphabet):
        raise ValueError("receipts must have a nonempty alphabet of distinct integers")
    if type(state_bound) is not int or state_bound < 1:
        raise ValueError("state bound must be a positive integer")
    tables = (table for size in range(1, state_bound + 1) for table in labeled_tables(len(commands), alphabet, size))
    return compile_family(commands, tables)


class LiveLearner:
    def __init__(self, family):
        self.family = family
        self._witnesses = {}
        self._branches = {}

    def advance(self, current, command, signal):
        if type(signal) is int:
            key = (current, command)
            branches = self._branches.get(key)
            if branches is None:
                branches = self.family.branches(current, command)
                self._branches[key] = branches
            after = branches.get(signal)
            if after is not None:
                return after
        raise EvidenceError("live receipt contradicts every candidate body")

    def adapt(self, interact):
        """Use only the physical receipts of commands sent during this run."""
        current = self.family.starts
        trace, rounds = [], []
        while len(current) > 1:
            word = self._witnesses.get(current)
            if word is None:
                word = self.family.separating_word(current)
                self._witnesses[current] = word
            before = len(current)
            for command in word:
                signal = interact(command)
                current = self.advance(current, command, signal)
                trace.append((command, signal, len(current)))
                if len(current) == 1:
                    break
            if len(current) >= before:
                raise EvidenceError("a separating word failed to reduce live uncertainty")
            rounds.append((word, before, len(current)))
        return self.family.model_at(next(iter(current))), trace, rounds

    def follow_preset(self, word, interact):
        current = self.family.starts
        trace = []
        for command in word:
            signal = interact(command)
            current = self.advance(current, command, signal)
            trace.append((command, signal, len(current)))
        if len(current) != 1:
            raise EvidenceError("preset word ended with distinct possible behaviors")
        return self.family.model_at(next(iter(current))), trace, []


def pair_count(groups):
    return sum(len(group) * (len(group) - 1) // 2 for group in groups)


def preset_word(family):
    """Plan one word that works on every receipt branch without observing any of them."""
    groups = {family.starts}
    word, potential = [], [pair_count(groups)]
    while potential[-1]:
        unresolved = min((group for group in groups if len(group) > 1), key=sorted)
        witness = family.separating_word(unresolved)
        for command in witness:
            groups = {after for group in groups for after in family.branches(group, command).values()}
        word.extend(witness)
        remaining = pair_count(groups)
        if remaining >= potential[-1]:
            raise EvidenceError("preset word did not reduce unresolved pairs")
        potential.append(remaining)
    return tuple(word), potential
