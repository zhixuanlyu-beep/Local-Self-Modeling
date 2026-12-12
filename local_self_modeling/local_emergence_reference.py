"""Independent physical replay and local verification of graph certificates."""

from . import framework_reference as ref
from .evidence import check_replay
from .local_emergence import protocol


def neighbors(i):
    for unit in (256, 1024, 4096):
        old = i // unit % 4
        for value in range(4):
            if value != old:
                yield i + unit * (value - old)
    for k in range(8):
        unit = 2**k
        yield i - unit if i // unit % 2 else i + unit


def scores_and_routers(profile):
    scores, routers = [], {}
    for i in range(16384):
        commands = [[] for _ in range(4)]
        for context in ref.CONTEXTS:
            bit, _ = ref.course(profile, i, context)
            target = context[-1]
            commands[bit * 2 + target].append(int(context[context[2]] != target))
        errors = sum(min(row.count(0), row.count(1)) for row in commands)
        scores.append(16 - errors)
        if not errors:
            routers[i] = [row[0] for row in commands]
    return scores, routers


def check_rule(data, scores, rule):
    # A finite rank must descend to a root. Checking both directions of
    # each recurrence also excludes spurious -1 regions (cycles included).
    short, worst, trap = (data[key] for key in ("shortest", "worst", "to_trap"))
    dead, cycle, edges = [], None, 0
    for i, score in enumerate(scores):
        row = [] if score == 16 else [
            j for j in neighbors(i) if rule == "random" or scores[j] > score
            or (rule == "neutral" and score == scores[j])]
        edges += len(row)
        if score < 16 and not row:
            dead.append(i)
        if cycle is None:
            cycle = next(([i, j, i] for j in sorted(row) if scores[j] < 16 and
                          (rule == "random" or scores[j] == score)), None)

        def shortest(values):
            return 1 + min((values[j] for j in row if values[j] >= 0), default=-2)

        maximum = -1
        if row and all(worst[j] >= 0 for j in row):
            maximum = 1 + max(worst[j] for j in row)
        expected = [0 if score == 16 else shortest(short),
                    0 if score == 16 else maximum,
                    0 if short[i] == -1 else shortest(trap)]
        check_replay([short[i], worst[i], trap[i]], expected, f"{rule} ranks at {i}")
    for values in (short, worst, trap):
        check_replay(len(values), 16384, "all starts")
    check_replay(data, {"shortest": short, "worst": worst, "to_trap": trap,
                        "dead": dead, "cycle": cycle, "edge_count": edges,
                        "counts": [sum(x >= 0 for x in short), sum(x >= 0 for x in worst),
                                   trap.count(-1)]}, rule)


def verify(report):
    expected = protocol()
    expected["alias"] = [{"context": [b, 0, 0, 0], "required": b,
                          "samples": [[0, 0], [1, 1], [0, 1], [0, 0]]} for b in (0, 1)]
    profiles = {}
    for p in ("standard", "repaired", "blocked"):
        data = report["profiles"][p]
        scores, routers = scores_and_routers(p)
        winners = []
        for index, (i, router) in enumerate(routers.items()):
            entry = data["winners"][index]["deployment"]
            check_replay(entry["candidate"], i, "winner")
            cases = []
            for row in entry["cases"]:
                case = dict(row)
                prediction = case.pop("prediction")
                check_replay(prediction, router[2 * case["frozen_signal"]], "before reveal")
                cases.append(case)
            ref.check_deployment(p, {**entry, "cases": cases}, router)
            winners.append({"deployment": {"candidate": i, "cases": entry["cases"],
                                           "topology": entry["topology"]}, "router": router})
        rules = {}
        for rule in ("strict", "neutral", "random"):
            rules[rule] = data["rules"][rule]
            check_rule(rules[rule], scores, rule)
        profiles[p] = {"scores": scores, "winners": winners, "ring": ref.all_offsets(16384, routers),
                       "rules": rules}
    check_replay(report, {**expected, "profiles": profiles}, "local emergence")
    return 3 * 16384
