"""Recover a finite body's predictive behavior from reset receipt queries."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from itertools import product

from .evidence import EvidenceError
from .task_transfer import predict_receipts


Word = tuple[str, ...]
Receipt = tuple[int, ...]
Row = tuple[Receipt, ...]


@dataclass(frozen=True)
class ReceiptModel:
    commands: tuple[str, ...]
    transitions: tuple[tuple[tuple[int, int], ...], ...]

    def predict(self, word: Iterable[str]) -> Receipt:
        return tuple(predict_receipts(self.commands, self.transitions, 0, word))


def labeled_tables(command_count, alphabet, size):
    """Enumerate all complete labeled tables with state zero as the initial state."""
    moves = tuple(product(alphabet, range(size)))
    for cells in product(moves, repeat=command_count * size):
        yield tuple(cells[i * command_count:(i + 1) * command_count] for i in range(size))


def collect_receipts(commands, depth, query):
    """Collect all maximal words and reconcile their overlapping prefixes."""
    receipts = {(): ()}
    for word in product(commands, repeat=depth):
        measured = tuple(query(word))
        if len(measured) != depth or any(type(signal) is not int for signal in measured):
            raise EvidenceError("one integer receipt is required per command")
        for length in range(1, depth + 1):
            prefix, prefix_receipt = word[:length], measured[:length]
            if receipts.setdefault(prefix, prefix_receipt) != prefix_receipt:
                raise EvidenceError("queries disagree on a shared prefix after reset")
    return receipts


def discover_model(commands: Iterable[str], state_bound: int, query: Callable[[Word], Iterable[int]]) -> ReceiptModel:
    """Use only a state bound and reproducible queries from one reference start."""
    commands = tuple(commands)
    if any(type(command) is not str for command in commands) or len(set(commands)) != len(commands):
        raise ValueError("commands must be distinct strings")
    if type(state_bound) is not int or state_bound < 1:
        raise ValueError("state bound must be a positive integer")
    if not commands:
        return ReceiptModel(commands, ((),))

    depth = 2 * state_bound - 1
    receipts = collect_receipts(commands, depth, query)
    suffixes = tuple(product(commands, repeat=state_bound - 1))

    def signature(access: Word) -> Row:
        return tuple(receipts[access + suffix][len(access):] for suffix in suffixes)

    classes, representatives = {}, []
    for length in range(state_bound):
        for access in product(commands, repeat=length):
            row = signature(access)
            if row not in classes:
                classes[row] = len(representatives)
                representatives.append(access)
    if len(classes) > state_bound:
        raise EvidenceError("observed signatures exceed the declared state bound")

    transitions = []
    for access in representatives:
        row = []
        for command in commands:
            extended = (*access, command)
            successor = classes.get(signature(extended))
            if successor is None:
                raise EvidenceError("an observed successor has no reachable representative within the declared bound")
            row.append((receipts[extended][-1], successor))
        transitions.append(tuple(row))
    model = ReceiptModel(commands, tuple(transitions))
    if any(model.predict(word) != receipts[word] for word in product(commands, repeat=depth)):
        raise EvidenceError("the recovered model contradicts a measured receipt word")
    return model
