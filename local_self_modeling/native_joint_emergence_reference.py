"""Independent finite-state and native normal-form oracle."""

from . import framework_reference as ref
from .evidence import EvidenceError, check_replay
from .framework_native_exploration_study import add_reference_ordinal

MASKS = [delta * 2**shift for shift in (16, 14, 12) for delta in range(1, 4)]
MASKS.extend(2**place for place in range(12))


def port_rows(structure, invert):
    wiring, table = divmod(structure, 16)
    rows = []
    for first, second, actuator, goal in ref.CONTEXTS:
        signal, _ = ref.course("standard", wiring, (first, second, actuator, goal))
        command = table // (2**(2 * signal + goal)) % 2
        effect = (first, second)[actuator]
        success = (effect + command + invert) % 2 == goal
        rows.append([signal, command, int(success)])
    return rows


def verify_rows(spec, rows):
    structure, score = spec["start"], 0
    check_replay(len(rows), len(spec["stream"]), "complete native stream")
    for (proposal, invert), row in zip(spec["stream"], rows):
        candidate = structure if proposal is None or score == 16 else structure ^ MASKS[proposal]
        cases = port_rows(candidate, invert)
        value = sum(record[-1] for record in cases)
        accept = (proposal is not None and score != 16
                  and (value > score or spec["rule"] == "neutral" and value == score))
        if proposal is None or score == 16:
            score = value
        elif accept:
            structure, score = candidate, value
        check_replay([row["structure"], row["retained_score"], row["tested_score"], row["accepted"], row["trials"]],
                     [structure, score, value, int(accept), cases], "native transition and physical receipts")
        if "terminal_cells" in row and (row["terminal_cells"] != 69 or not 0 < row["steps"] < 500000
                                        or row["peak_cells"] < 69):
            raise EvidenceError("invalid native action-block resource accounting")
    return structure, score


def terminal(Net, structure, score):
    target = Net()
    for name, value, width in (("state", structure, 18), ("score", score, 5)):
        for index in range(width):
            add_reference_ordinal(target, f"{name}.{index}", value // 2**index % 2, 2)
    target.check()
    return target
