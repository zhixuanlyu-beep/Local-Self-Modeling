"""Second-order answers from an explicit finite hypothesis space."""

from itertools import product

from .evidence import check_replay
from .joint_emergence import protocol

WORDS = range(16)
TASKS = range(4)
FULL_SET = (1 << len(WORDS)) - 1
HYPOTHESES = {(i, bit): sum(2**word for word in WORDS if (word >> i & 1) == bit)
              for i, bit in product(TASKS, (0, 1))}


def update(prediction, receipts):
    compatible = FULL_SET
    for index, correct in receipts:
        issued = prediction >> index & 1
        learned = issued ^ (not correct)
        compatible &= HYPOTHESES[index, learned]
    return compatible


def case(body, prediction, coverage):
    receipts = [(task, (body >> task & 1) == (prediction >> task & 1))
                for task in TASKS if coverage >> task & 1]
    versions = update(prediction, receipts)
    inferred = [[value for value in (0, 1) if versions & HYPOTHESES[task, value]] for task in TASKS]
    supported = [answers == [prediction >> task & 1] for task, answers in enumerate(inferred)]
    needed = [len(answers) == 2 for answers in inferred]
    mistaken = [task for task in TASKS if not (coverage >> task & 1)
                and (prediction >> task & 1) != (body >> task & 1)]
    return {"inputs": [body, prediction, coverage], "receipts": [[task, correct] for task, correct in receipts],
            "compatible": versions, "answers": inferred, "supported": supported, "needs_probe": needed,
            "blocked_without_probe": [task for task in TASKS if needed[task]], "false_if_absence_confirms": mistaken}


def reference(body, prediction, coverage):
    task_values = [2**index for index in TASKS]
    tested = [index for index, unit in enumerate(task_values) if coverage & unit]
    provided = [(index, body // task_values[index] % 2 == prediction // task_values[index] % 2)
                for index in tested]
    alternatives = [word for word in WORDS if (word & coverage) == (body & coverage)]
    available = [sorted({word // unit % 2 for word in alternatives}) for unit in task_values]
    certified = [group == [prediction // unit % 2] for unit, group in zip(task_values, available)]
    need = [index for index, group in enumerate(available) if len(group) > 1]
    false = [index for index in need if (prediction ^ body) & task_values[index]]
    return {"inputs": [body, prediction, coverage], "receipts": [list(pair) for pair in provided],
            "compatible": sum(2**word for word in alternatives), "answers": available, "supported": certified,
            "needs_probe": [index in need for index in TASKS], "blocked_without_probe": need,
            "false_if_absence_confirms": false}


def evidence():
    report = protocol("model-of-model")
    report["cases"] = [case(*inputs) for inputs in product(WORDS, repeat=3)]
    report["self_reference"] = [[predicted, 1 - predicted, predicted == 1 - predicted] for predicted in (0, 1)]
    return report


def verify(report):
    expected = protocol("model-of-model")
    expected["cases"] = [reference(*inputs) for inputs in product(WORDS, repeat=3)]
    expected["self_reference"] = [[0, 1, False], [1, 0, False]]
    check_replay(report, expected, "finite metamodel and public self-reference")
    return len(expected["cases"])
