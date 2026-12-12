"""Repeated native scans across loss and restoration of observations."""

from functools import partial

from .evidence import check_replay
from .formation_barriers import source_archive
from .joint_emergence import EDITS, protocol
from .native_autonomous_choice import (
    begin_scan, check_terminal, initialize, physical_reference, registers,
)
from .native_joint_emergence import read_word, run_block
from .native_validation import modules

STUDY = "native-cyclic-scan"


def reference(rows, width, start, cursor, cyclic, inputs):
    site = start
    value = 0
    limit = (1 << width) - 1
    check_replay(len(rows), len(inputs), "complete task stream")
    for t, (row, (profile, invert)) in enumerate(zip(rows, inputs)):
        moved = False
        if value == 16:
            cursor = 0
        elif t and (cyclic or cursor < limit):
            cursor = (cursor + 1) & limit
            site ^= (cursor & -cursor) if cursor else 1 << (width - 1)
            moved = True
        trials = physical_reference(profile, site, invert)
        value = sum(trial[2] for trial in trials)
        keys = ("structure", "clock", "accepted", "trials", "tested_score", "retained_score", "terminal_cells")
        check_replay([row[key] for key in keys], [site, cursor, int(moved), trials, value, value, 3 * (24 + width)],
                     f"native cycle step {t}")
    return site, value, cursor


def cycle_edges():
    previous = 1 << 17
    seen = set()
    for counter in range(1 << 18):
        current = counter ^ (counter >> 1)
        check_replay(previous ^ current in EDITS, True, "local cyclic edit")
        seen.add(current)
        previous = current
    check_replay(len(seen), 1 << 18, "cyclic coverage")
    return len(seen)


def evidence(upstream):
    report = protocol(STUDY)
    primitive, _, _, macros, fast = modules(upstream, report["plan"]["revision"],
                                            extra=("lafont_ic_macro_builder", "ic_fast_reducer"))
    source, report["joint_archive_sha256"] = source_archive()
    anchor = source["profiles"]["standard"]["winners"][0]["structure"] & ~15
    report["edges"] = cycle_edges()
    report["runs"] = []
    schedules = [(4, anchor, 0, [["blocked", 0]] * 16 + [["standard", 0]] * 17 + [["standard", 1]] * 17),
                 (18, 0, (1 << 18) - 2, [["blocked", 0]] * 4)]
    for width, start, cursor, inputs in schedules:
        for cyclic in (False, True):
            orders = {}
            for order in ("fifo", "lifo"):
                net = initialize(fast.FastNet, macros, start, width, cursor)
                starter = partial(begin_scan, width=width, cyclic=cyclic)
                rows = []
                for profile, invert in inputs:
                    row = run_block(net, macros, profile, (None, invert), "scan", order, starter=starter)
                    row["clock"] = read_word(net, registers(width))
                    rows.append(row)
                final = reference(rows, width, start, cursor, cyclic, inputs)
                check_terminal(primitive.Net, net, width, *final)
                orders[order] = rows
            report["runs"].append(dict(width=width, start=start, cursor=cursor, cyclic=cyclic,
                                       inputs=inputs, orders=orders))
    return report


def verify(report, upstream):
    check_replay(report, evidence(upstream), STUDY)
    return sum(len(run["inputs"]) for run in report["runs"])
