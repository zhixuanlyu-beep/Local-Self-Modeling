"""Reconstruct the entire register screen without the joint archive or native generator."""

from .evidence import check_replay
from .joint_emergence_reference import score_table
from .native_joint_emergence_reference import MASKS, port_rows


def stride(register):
    # Five shifts inject feedback from the initial five low bits only.
    result = register // 32
    for offset in range(5):
        if register & (1 << offset):
            for tap in (10, 12, 13, 15):
                result ^= 2**(tap - 4 + offset)
    return result


def audit(report):
    scores = score_table("standard")
    jumps = [stride(i) for i in range(65536)]
    masks = [MASKS[(i & 31) % 21] for i in range(65536)]
    screen = []
    for seed in range(1, 65536):
        reg = jumps[seed]
        word = 0
        hits = [None, None]
        for phase, target in enumerate((16, 0)):
            for attempt in range(256):
                word ^= masks[reg]
                reg = jumps[reg]
                if scores[word] == target:
                    hits[phase] = attempt + 1
                    break
            else:
                break
            reg = jumps[jumps[reg]]
        screen.append(hits)
    check_replay(report["screen"], screen, "independent full-width screen")
    for run in report["runs"]:
        for rows in run["orders"].values():
            seed, state, value = run["seed"], 0, 0
            for i, (row, inverse) in enumerate(zip(rows, run["schedule"])):
                if i and value < 16:
                    state ^= masks[seed]
                seed = jumps[seed]
                tasks = port_rows(state, inverse)
                value = sum(case[2] for case in tasks)
                check_replay([row["register"], row["structure"], row["trials"], row["retained_score"]],
                             [seed, state, tasks, value], "independent wide native transition")
