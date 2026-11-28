"""Small native IC witness using the pinned upstream primitive reducer."""

from importlib import import_module
from pathlib import Path
import subprocess
import sys

from .evidence import EvidenceError, check_replay


def modules(upstream, revision, *, extra=()):
    root = str(Path(upstream).resolve())
    actual = subprocess.check_output(
        ["git", "-C", root, "rev-parse", "HEAD"], text=True
    ).strip()
    if actual != revision or subprocess.run(
        ["git", "-C", root, "diff", "--quiet", "HEAD", "--", "*.py", "requirements.txt"]
    ).returncode:
        raise EvidenceError("the native witness requires the pinned, clean upstream sources")
    sys.path.insert(0, root)
    try:
        return tuple(import_module(name) for name in (
            "ic_primitive_port_verifier", "ic_three_way_selector", "ic_bounded_execution", *extra,
        ))
    finally:
        sys.path.remove(root)


def witness(Net, equality_channel, value, cut):
    net = Net()
    split, copy, gate = (net.cell(kind) for kind in ("g", "d", "g"))
    net.link((split, 1), net.boundary("FLAG"))
    net.link((split, 2), (copy, 0))
    net.link((copy, 1), net.boundary("MODEL"))
    if cut:
        net.link((copy, 2), (net.cell("e"), 0))
        net.link((net.cell("e"), 0), (gate, 0))
    else:
        net.link((copy, 2), (gate, 0))
    payload = net.cell("g")
    net.link((payload, 1), (net.cell("e"), 0))
    net.link((payload, 2), (net.cell("e"), 0))
    net.link((payload, 0), (gate, 1))
    net.link((gate, 2), net.boundary("CONTROL"))
    equality_channel(net, value, 1, (("g", "H", "H"), ((0, 1),)), (split, 0))
    net.check()
    return net


def expected(Net, value, cut):
    net = Net()
    for label in ("FLAG", "MODEL", "CONTROL"):
        present = value and (label != "CONTROL" or not cut)
        root = net.cell("g" if present else "e")
        net.link(net.boundary(label), (root, 0))
        if present:
            if label == "CONTROL":
                for port in (1, 2):
                    net.link((root, port), (net.cell("e"), 0))
            else:
                net.link((root, 1), (root, 2))
    net.check()
    return net


def native_cases(upstream, plan, evidence=None):
    primitive, selector, execution = modules(upstream, plan["revision"])
    limits = {key: plan[key] for key in ("max_states", "max_transitions", "max_cells")}
    cases = []
    for value in plan["values"]:
        for cut in plan["feedback_cut"]:
            initial = witness(primitive.Net, selector.equality_channel, value, cut)
            target = expected(primitive.Net, value, cut)
            explored = execution.explore(initial, **limits)
            summary = explored.summary()
            matching = all(
                primitive.isomorphic(explored.states[index], target) for index in explored.terminal_ids
            )
            entry = {
                "value": value, "cut": cut, "summary": summary,
                "status": (
                    "incomplete" if not summary["complete"]
                    else "verified" if matching and summary["all_executions_terminate"]
                    and explored.terminal_ids else "counterexample"
                ),
                "example": (
                    [list(pair) for pair in explored.trace_to(explored.terminal_ids[0])]
                    if explored.terminal_ids else None
                ),
            }
            if evidence is not None:
                example = evidence[len(cases)]["example"]
                if example is not None:
                    for pair in example:
                        if tuple(pair) not in initial.active():
                            raise EvidenceError("native replay selected an inactive pair")
                        initial.reduce(*pair)
                    if initial.active() or not primitive.isomorphic(initial, target):
                        raise EvidenceError("native terminal differs from the independent port graph")
                check_replay(evidence[len(cases)], entry, "native case")
            cases.append(entry)
    return cases
