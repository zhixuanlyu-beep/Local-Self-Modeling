"""Stream native cycles through a bounded window without global phase barriers."""

from hashlib import sha256
from pathlib import Path

from . import native_cycle_closure as closure
from .evidence import check_replay
from .framework_native import packet
from .framework_native_control import expose, supply
from .framework_native_exploration_study import add_reference_ordinal, read_ordinal
from .framework_native_noise_study import assert_terminal
from .native_cycle import attach, reference
from .native_validation import modules
from .validation import canonical_json, read_json

PLAN = Path(__file__).resolve().parents[1] / "experiments/native-overlap.json"
OUTPUTS = (("pair", 6), ("model", 3), ("command", 3), ("outcome", 3))


def start(Net, macros):
    net = Net()
    expose(net, macros, packet(net, macros, 0, 3), "state")
    return net


def append(net, macros, t, event):
    attach(net, macros, t, *event[:4], goal_port=f"{t}.goal")
    net.check()


def stream(Net, macros, events, window, order):
    if window < 1 or order not in ("first", "last") or not events:
        raise ValueError("invalid stream parameters")
    net = start(Net, macros)
    admitted = supplied = retired = steps = 0
    releases, completions, rows, admissions = [], [], [], []
    second_cells = set()
    overlap = crossing = None
    while True:
        # The oldest complete record releases a slot even while other pairs are live.
        while retired < supplied:
            row = [read_ordinal(net, f"{retired}.{name}", size) for name, size in OUTPUTS]
            if None in row:
                break
            rows.append(row)
            completions.append(steps)
            retired += 1
        while admitted < len(events) and admitted - retired < window:
            old = set(net.nodes) if admitted == 1 else None
            append(net, macros, admitted, events[admitted])
            if admitted == 1:
                second_cells = set(net.nodes) - old
            admissions.append(steps)
            admitted += 1
        for pending in range(supplied, admitted):
            if read_ordinal(net, f"{pending}.command", 3) in (1, 2):
                raise ValueError("physical command before local goal")
        while supplied < admitted:
            model = read_ordinal(net, f"{supplied}.model", 3)
            if model is None:
                break
            releases.append([steps, model, len(net.active())])
            supply(net, macros, f"{supplied}.goal", events[supplied][-1])
            supplied += 1
        choices = net.active()
        if not choices:
            if retired != len(events):
                raise ValueError("stalled native stream")
            break
        pair = choices[0 if order == "first" else -1]
        if crossing is None and second_cells.intersection(pair):
            crossing = [steps + 1, len(choices) - 1, retired]
        if not retired and overlap is None and second_cells.issuperset(pair):
            overlap = steps + 1
        net.reduce(*pair)
        steps += 1

    expected = Net()
    serial = list(reference(events))
    for t, row in enumerate(serial):
        check_replay(rows[t], row[:4], "retired packet")
        check_replay(releases[t][1], row[1], "pre-goal model")
        for (name, size), value in zip(OUTPUTS, row):
            add_reference_ordinal(expected, f"{t}.{name}", value, size)
    add_reference_ordinal(expected, "state", serial[-1][-1], 3)
    net.check()
    expected.check()
    assert_terminal(net, expected)
    return {"window": window, "order": order, "admissions": admissions, "releases": releases,
            "completions": completions, "second_before_first": overlap, "crossing": crossing, "steps": steps,
            "rows": rows, "state": read_ordinal(net, "state", 3)}


def controls(Net, macros, events):
    """Retain the failed private-work conjecture and a blocked input trace."""
    net = start(Net, macros)
    append(net, macros, 0, events[0])
    waiting = net.active()
    witness = []
    for t, event in enumerate(events, 1):
        old = set(net.nodes)
        append(net, macros, t, event)
        private = [p for p in net.active() if old.isdisjoint(p)]
        check_replay(net.active(), waiting, "appending alone leaves the same active pairs")
        check_replay(read_ordinal(net, "0.model", 3), None, "old prediction still pending")
        witness.append([t, len(private), len(net.nodes)])
    # Now allow every internal reduction but withhold the first external goal.
    steps = 0
    while choices := net.active():
        net.reduce(*choices[0])
        steps += 1
    models = [read_ordinal(net, f"{t}.model", 3) for t in range(len(events) + 1)]
    check_replay(models, [1] + [None] * len(events), "first goal blocks later models")
    return {"waiting": [list(pair) for pair in waiting], "extensions": witness,
            "withheld_steps": steps, "models": models}


def evidence(upstream):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    base = closure.evidence(upstream)
    previous = PLAN.with_name(plan["previous"]).read_bytes()
    closure.audit(base)
    check_replay(base["plan"]["revision"], plan["revision"], "same upstream")
    primitive, _, _, macros = modules(upstream, plan["revision"], extra=("lafont_ic_macro_builder",))
    runs = []
    for invert in (0, 1):
        events = [row.copy() for row in plan["events"]]
        events[plan["intervention_round"]][3] = invert
        for window in plan["windows"]:
            for order in plan["orders"]:
                runs.append({"events": events, **stream(primitive.Net, macros, events, window, order)})
    report = {"plan": plan, "sha256": sha256(raw).hexdigest(),
              "previous_sha256": sha256(previous).hexdigest(),
              "closure_sha256": sha256(canonical_json(base)).hexdigest(),
              "runs": runs, "controls": controls(primitive.Net, macros, plan["events"])}
    audit(report)
    return report


def audit(report):
    runs = report["runs"]
    if not any(r["crossing"] and r["crossing"][0] < 556 and r["crossing"][1] > 0 for r in runs):
        raise ValueError("missing overlapping execution")
    if not any(live for r in runs for _, _, live in r["releases"]):
        raise ValueError("all releases waited for quiescence")
    for run in runs:
        n = len(run["events"])
        for key in ("admissions", "completions", "releases", "rows"):
            check_replay(len(run[key]), n, key)
        for times in (run["completions"], [r[0] for r in run["releases"]]):
            check_replay(times, sorted(times), "FIFO")
        if run["crossing"]:
            step, _, count = run["crossing"]
            check_replay(count, sum(t < step for t in run["completions"]), "crossing")
        state = 0
        for i, event in enumerate(run["events"]):
            row = closure.physical((state, *event))
            check_replay(run["rows"][i], row[:4], "independent physics")
            state = row[-1]
            step, model, _ = run["releases"][i]
            check_replay(model, row[1], "goal gate")
            expected = 0 if i < run["window"] else run["completions"][i - run["window"]]
            check_replay(run["admissions"][i], expected, "bounded admission")
            if not expected <= step <= run["completions"][i] <= run["steps"]:
                raise ValueError("invalid release or completion order")
        check_replay(run["state"], state, "persistent record")
        check_replay(run["steps"], 556 * len(run["events"]), "serial reduction length")


def verify(report, upstream):
    audit(report)
    check_replay(report, evidence(upstream), "native overlap")
    return len(report["runs"])
