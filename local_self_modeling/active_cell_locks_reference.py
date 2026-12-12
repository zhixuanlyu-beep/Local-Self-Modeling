"""Check protection witnesses independently, including all boundary edges."""

from hashlib import sha256

from .active_cell_components_reference import closed_component, receipt_mask
from .active_cells import variant
from .active_cells_reference import ACT, PULSES, WORD, tick
from .evidence import EvidenceError, check_replay
from .joint_emergence import ROOT, protocol
from .validation import read_validation


def advance(state, move):
    if type(move) is not int or not 0 <= move < 116:
        raise EvidenceError("invalid local choice")
    return variant(*state, move)


def enter(path, row):
    state = ((0, 0, 0),)*5, (0,)*4
    for move in path:
        check_replay(receipt_mask(*state), 0, "blank construction receipts")
        state = advance(state, move)
    check_replay(state, (tuple(map(tuple, row["cells"])), tuple(row["outputs"])), "entry")
    return state


def selection(nodes, ports):
    socket, command, release, _ = ports
    first, second = PULSES["standard"]
    state = tick(nodes, (0,)*5, WORD - first, 0, 0)
    effect = first ^ ((first ^ second) & state[socket])
    after = tick(nodes, state, WORD - (state[command] ^ effect), 0, 0)
    frozen = [(x & state[release]) | (y & ~state[release])
              for x, y in zip(state, after)]
    return tick(nodes, tick(nodes, frozen, 0, ACT, 0), 0, ACT, 0)[socket]


def verify(report):
    groups = read_validation(ROOT / "results/active-cell-receipts.json.gz")["groups"]
    gate_source = next(r for r in groups[1]["runs"] if r["score"] == 14)
    prefix_source = next(r for r in groups[2]["runs"] if r["score"] == 14
                         and receipt_mask(r["cells"], r["outputs"]) == 16383)
    check_replay(len(report["prefix"]), 1, "prefix closure")
    path = report["prefix"][0]["from_blank"]
    prefix = enter(path, prefix_source)
    check_replay(receipt_mask(*prefix), 16383, "initial prefix")
    component = closed_component(prefix, 16383)
    digest = sha256(b"".join(bytes(sum(cells, ()) + outputs) for cells, outputs in sorted(component)))
    certificate = dict(seed=prefix_source["seed"], rule="prefix", mask=16383, outcome="closed",
                       size=len(component), sha256=digest.hexdigest(), from_blank=path)
    entry = enter(report["entry"], gate_source)
    required = receipt_mask(*entry)
    check_replay(required.bit_count(), 14, "gate start")
    plateau = closed_component(entry, required)
    selected = {p: selection(*p) for p in plateau}
    records = []
    check_replay(len(report["selections"]), 2, "polarities")
    for inverse, row in zip((False, True), report["selections"]):
        def latch(state):
            signal = selected[state]
            return required & (WORD-signal if inverse else signal)

        union = 0
        for program in plateau:
            union |= latch(program)
        state = entry
        protected = latch(entry)
        for edit in row["edits"]:
            state = advance(state, edit)
            if state not in plateau:
                raise EvidenceError("left plateau")
            protected |= latch(state)
        check_replay(protected, union, "cumulative protection")
        records.append(dict(inverted=inverse, available=union, edits=row["edits"]))
    check_replay(report, dict(protocol("active-cell-locks"), selections=records,
                              entry=report["entry"], prefix=[certificate]), "locks")
    return (len(plateau) + len(component))*116
