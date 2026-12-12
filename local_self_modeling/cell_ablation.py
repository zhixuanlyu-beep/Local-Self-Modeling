"""Matched interventions on the complete frozen homogeneous winner set."""

from hashlib import sha256
from itertools import product

from .evidence import check_replay
from .joint_emergence import ROOT, protocol
from .undifferentiated_cells import ACTUATOR, FULL, GOAL, outcome
from .undifferentiated_cells_formation import prepare, tick
from .validation import read_validation

STUDY = "cell-ablation"


def population(spec):
    path = ROOT / "results" / "undifferentiated-cells-formation.json.gz"
    check_replay(sha256(path.read_bytes()).hexdigest(), spec["plan"]["archive_sha256"], "frozen winners")
    source = read_validation(path)
    for group in ("general", "topology_control"):
        for index, winner in enumerate(source[group]["winners"]):
            yield group, index, winner["cells"], winner["output"]


def interventions(cells, output):
    frozen = prepare(cells, tick)
    flips, deletions, delays = [], [], []
    for mask in range(16):
        altered = tuple(value ^ (FULL if mask >> i & 1 else 0) for i, value in enumerate(frozen))
        flips.append(outcome(tick(cells, altered, 0, ACTUATOR, 0, GOAL)[output]))
        if mask >> output & 1:
            deletions.append(None)
        else:
            # A constant zero at every tick is equivalent to a missing source.
            reduced = [(0, 0, 0) if mask >> i & 1 else cell for i, cell in enumerate(cells)]
            state = prepare(reduced, tick)
            deletions.append(outcome(tick(reduced, state, 0, ACTUATOR, 0, GOAL)[output]))
    for _ in range(4):
        delays.append(outcome(tick(cells, frozen, 0, ACTUATOR, 0, GOAL)[output]))
        frozen = tick(cells, frozen, 0, ACTUATOR, 0, 0)
    return dict(flips=flips, deletions=deletions, delays=delays)


def reference(cells, output):
    def receipts(deleted=0, flipped=0, delay=0):
        live = {i: cell for i, cell in enumerate(cells) if not deleted & 2**i}
        if output not in live:
            return None
        result = 0
        for case, (a, b, actuator, goal) in enumerate(product(range(2), repeat=4)):
            state = {}
            for time, pulse in enumerate([0, a, b, 0, 0] + [0] * delay):
                ports = dict(enumerate((0, pulse, actuator, int(time == 1), 0)))
                ports.update(state)
                state = {5 + i: lut // 2**(2 * ports.get(x, 0) + ports.get(y, 0)) % 2
                         for i, (x, y, lut) in live.items()}
            ports = dict(enumerate((0, 0, actuator, 0, goal)))
            for k, value in state.items():
                ports[k] = (value + (flipped >> (k - 5))) % 2
            x, y, lut = live[output]
            route = lut >> (2 * ports.get(x, 0) + ports.get(y, 0)) & 1
            if (route + (a, b)[actuator]) % 2 == goal:
                result |= 1 << case
        return result

    return dict(flips=[receipts(flipped=i) for i in range(16)],
                deletions=[receipts(deleted=i) for i in range(16)],
                delays=[receipts(delay=i) for i in range(4)])


def evidence():
    spec = protocol(STUDY)
    spec["rows"] = [dict(group=group, index=i, **interventions(cells, output))
                    for group, i, cells, output in population(spec)]
    return spec


def verify(report):
    spec = protocol(STUDY)
    expected = []
    for group, i, cells, output in population(spec):
        row = reference(cells, output)
        check_replay(row["delays"][0], 65535, "unmodified frozen control")
        expected.append(dict(group=group, index=i, **row))
    check_replay(report, dict(spec, rows=expected), STUDY)
    return len(expected) * 36
